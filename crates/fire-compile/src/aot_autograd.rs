//! Ahead-of-Time (AOT) joint forward+backward graph compiler and executor.
//!
//! Takes a traced or manually constructed forward [`IrGraph`], applies full operator fusion
//! (`MatmulEpilogue` + `FusedChain`), performs differentiability and minimal saved-activation
//! analysis, lowers explicit reverse-mode backward rules for every supported [`IrOp`], and
//! computes joint forward+backward linear-scan memory planning statistics.

use fire_backend::cpu::spatial_ext::Conv3dParams;
use fire_backend::{
    BinaryOp, Conv1dParams, Conv2dParams, CrossEntropyOpts, FusedStep, Pool2dParams, ReduceOp,
    SdpaOpts, UnaryOp,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::executor::{
    build_adaptive_pool_1d_matrix, build_pad_axis_indices, cast_if_needed, coerce_indices_to_i32,
    decode_grid_sample_mode, decode_grid_sample_padding_mode, decode_interpolate_mode,
    dim_usize_to_isize, exec_ir_op, get_env, run_binary_op, run_matmul_any,
    run_matmul_epilogue_parts, run_softplus_fwd, run_unary_op, scalar_const_like,
    with_tensor_views, SELU_ALPHA, SELU_SCALE,
};
use crate::fusion::optimize_graph;
use crate::ir::{
    infer_reduce_shape, infer_sdpa_shape, norm_acc_dtype, validate_sym_binding, IrGraph, IrOp,
    IrPadMode, ValueId,
};
use crate::liveness::{plan_joint_intervals, JointInterval};

#[path = "aot_wave14.rs"]
mod aot_wave14;

/// Compilation and joint forward+backward memory telemetry for [`CompiledTrainingGraph`].
#[derive(Debug, Clone)]
pub struct TrainingStepReport {
    pub fwd_nodes: usize,
    pub bwd_nodes: usize,
    pub fused_ops: usize,
    pub peak_planned_bytes: usize,
    pub naive_bytes: usize,
    pub saved_activation_count: usize,
}

/// One lowered reverse-mode step in the AOT backward schedule.
#[derive(Debug, Clone)]
struct BwdStep {
    /// Forward SSA node being differentiated in this step.
    fwd_id: ValueId,
    /// Saved forward SSA value ids whose final backward consumer is this step
    /// (dropped immediately after this step completes).
    release_fwd_ids: Vec<ValueId>,
}

/// Precompiled joint forward+backward training graph with minimal activation saving and
/// eager liveness-driven release of dead activations and intermediate gradients.
#[derive(Debug, Clone)]
pub struct CompiledTrainingGraph {
    fwd_graph: IrGraph,
    /// Boolean mask of length `fwd_graph.num_inputs()` marking requested parameter/input gradients.
    needs_input_grad: Vec<bool>,
    /// Boolean mask of length `fwd_graph.nodes.len()` marking values that depend on any grad input.
    val_needs_grad: Vec<bool>,
    /// Boolean mask of length `fwd_graph.nodes.len()` marking nodes that must save an auxiliary
    /// forward buffer (`z` pre-activation for `MatmulEpilogue`, or `lse` for `Sdpa`).
    save_aux: Vec<bool>,
    /// Ordered list of non-input forward SSA value ids retained across the fwd->bwd boundary.
    saved_activation_ids: Vec<ValueId>,
    /// Forward intermediates released immediately after forward step `i` (never saved for bwd).
    fwd_release_after_step: Vec<Vec<ValueId>>,
    /// Reverse-topological backward steps lowered from active differentiable forward nodes.
    bwd_steps: Vec<BwdStep>,
    report: TrainingStepReport,
}

/// Compiles a forward [`IrGraph`] and list of differentiable positional input indices
/// (`grad_input_indices`) into an optimized joint forward+backward [`CompiledTrainingGraph`].
pub fn compile_training_graph(
    fwd_graph: IrGraph,
    grad_input_indices: Vec<usize>,
) -> FireResult<CompiledTrainingGraph> {
    CompiledTrainingGraph::compile(fwd_graph, grad_input_indices)
}

impl CompiledTrainingGraph {
    /// Compiles a forward [`IrGraph`] and `grad_input_indices` into an AOT training plan.
    pub fn compile(fwd_graph: IrGraph, grad_input_indices: Vec<usize>) -> FireResult<Self> {
        let num_inputs = fwd_graph.num_inputs();
        let mut needs_input_grad = vec![false; num_inputs];
        for &idx in &grad_input_indices {
            if idx >= num_inputs {
                return Err(FireError::OutOfBounds(format!(
                    "grad_input_indices contains {idx}, but graph only has {num_inputs} inputs"
                )));
            }
            needs_input_grad[idx] = true;
        }

        // 1. Run full forward fusion (`MatmulEpilogue` + `FusedChain`).
        let (opt_graph, fused_ops) = optimize_graph(fwd_graph);
        let fwd_n = opt_graph.nodes.len();
        let loss_id = opt_graph.output();
        let loss_node = opt_graph.node(loss_id).ok_or_else(|| {
            FireError::InvalidArgument(format!("Loss ValueId {loss_id} out of bounds"))
        })?;
        if loss_node.shape.numel() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "compile_training_graph requires a scalar (1-element) loss output, got shape {}",
                loss_node.shape
            )));
        }
        if !loss_node.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "compile_training_graph requires a floating-point loss output, got {}",
                loss_node.dtype
            )));
        }

        // Precompile any FusedChain kernels eagerly if input device metadata was recorded.
        if let Some(dev) = opt_graph.input_device(0) {
            for node in &opt_graph.nodes {
                if let IrOp::FusedChain { steps, inputs } = &node.op {
                    let _ = fire_backend::precompile_fused_pointwise(steps, inputs.len(), dev)?;
                }
            }
        }

        // 2. Forward differentiability propagation (`val_needs_grad`).
        let mut val_needs_grad = vec![false; fwd_n];
        for node in &opt_graph.nodes {
            val_needs_grad[node.id] = match &node.op {
                IrOp::Input(slot) => needs_input_grad[*slot] && node.dtype.is_floating_point(),
                IrOp::Embedding { weight, .. } => {
                    val_needs_grad[*weight] && node.dtype.is_floating_point()
                }
                IrOp::CrossEntropy { logits, .. } => {
                    val_needs_grad[*logits] && node.dtype.is_floating_point()
                }
                IrOp::BatchNorm2d {
                    input,
                    weight,
                    bias,
                    ..
                } => {
                    (val_needs_grad[*input]
                        || weight.is_some_and(|w| val_needs_grad[w])
                        || bias.is_some_and(|b| val_needs_grad[b]))
                        && node.dtype.is_floating_point()
                }
                IrOp::Where { x, y, .. } => {
                    (val_needs_grad[*x] || val_needs_grad[*y]) && node.dtype.is_floating_point()
                }
                IrOp::Gather { input, .. } | IrOp::IndexSelect { input, .. } => {
                    val_needs_grad[*input] && node.dtype.is_floating_point()
                }
                _ => {
                    if let Some(wave14_need) =
                        aot_wave14::wave14_val_needs_grad(node, &val_needs_grad)
                    {
                        wave14_need
                    } else {
                        let mut any_diff = false;
                        node.for_each_operand(|dep| {
                            if dep < fwd_n && val_needs_grad[dep] {
                                any_diff = true;
                            }
                        });
                        any_diff && node.dtype.is_floating_point()
                    }
                }
            };
        }

        // 3. Backward reachability from `loss_id` to find active backward nodes.
        let mut reaches_loss = vec![false; fwd_n];
        reaches_loss[loss_id] = true;
        for id in (0..fwd_n).rev() {
            if !reaches_loss[id] {
                continue;
            }
            opt_graph.nodes[id].for_each_operand(|dep| {
                if dep < fwd_n {
                    reaches_loss[dep] = true;
                }
            });
        }

        // Collect lowered backward steps in reverse topological order (excluding leaf inputs).
        let mut bwd_fwd_ids: Vec<ValueId> = Vec::new();
        let mut bwd_step_of: Vec<Option<usize>> = vec![None; fwd_n];
        for id in (0..fwd_n).rev() {
            if reaches_loss[id] && val_needs_grad[id] && !opt_graph.nodes[id].is_input() {
                let bwd_idx = bwd_fwd_ids.len();
                bwd_step_of[id] = Some(bwd_idx);
                bwd_fwd_ids.push(id);
            }
        }
        let bwd_n = bwd_fwd_ids.len();

        // 4. Determine minimal saved forward activations and auxiliary buffers per backward step.
        let mut save_aux = vec![false; fwd_n];
        let mut bwd_reads: Vec<Vec<ValueId>> = Vec::with_capacity(bwd_n);
        let mut is_saved_for_bwd = vec![false; fwd_n];

        for &fwd_id in &bwd_fwd_ids {
            let (reads, needs_aux) =
                required_saved_for_op(fwd_id, &opt_graph.nodes[fwd_id].op, &val_needs_grad);
            if needs_aux {
                save_aux[fwd_id] = true;
            }
            for &r in &reads {
                if r < fwd_n {
                    is_saved_for_bwd[r] = true;
                }
            }
            bwd_reads.push(reads);
        }

        // 5. Compute unified forward+backward last-use timeline (`0..fwd_n` forward, `fwd_n..fwd_n+bwd_n` bwd).
        let total_steps = fwd_n + bwd_n;
        let mut last_use = vec![0usize; fwd_n];
        for node in &opt_graph.nodes {
            last_use[node.id] = node.id;
        }
        for node in &opt_graph.nodes {
            let step = node.id;
            node.for_each_operand(|dep| {
                if dep < fwd_n && step > last_use[dep] {
                    last_use[dep] = step;
                }
            });
        }
        for (bwd_idx, reads) in bwd_reads.iter().enumerate() {
            let step = fwd_n + bwd_idx;
            for &dep in reads {
                if dep < fwd_n && step > last_use[dep] {
                    last_use[dep] = step;
                }
            }
        }
        // Keep scalar loss alive until the end so `run_step` returns it.
        last_use[loss_id] = total_steps;

        // Partition releases into forward-only early drops vs backward post-step drops.
        let mut fwd_release_after_step = vec![Vec::new(); fwd_n];
        let mut bwd_release_lists = vec![Vec::new(); bwd_n];
        let mut saved_activation_ids = Vec::new();
        let mut saved_aux_count = 0usize;

        for node in &opt_graph.nodes {
            if save_aux[node.id] {
                saved_aux_count += 1;
            }
            if node.is_input() {
                continue;
            }
            if is_saved_for_bwd[node.id] {
                saved_activation_ids.push(node.id);
            }
            let end = last_use[node.id];
            if node.id != loss_id {
                if end < fwd_n {
                    fwd_release_after_step[end].push(node.id);
                } else if end < total_steps {
                    bwd_release_lists[end - fwd_n].push(node.id);
                }
            }
        }

        let bwd_steps: Vec<BwdStep> = bwd_fwd_ids
            .iter()
            .zip(bwd_release_lists)
            .map(|(&fwd_id, release_fwd_ids)| BwdStep {
                fwd_id,
                release_fwd_ids,
            })
            .collect();

        // 6. Joint forward+backward linear-scan memory planning over exact activation + grad intervals.
        let mut joint_intervals = Vec::new();

        // Forward non-input intermediate intervals + saved aux buffers (`z` or `lse`).
        for node in &opt_graph.nodes {
            if !node.is_input() {
                joint_intervals.push(JointInterval {
                    birth_idx: node.id,
                    last_use_idx: last_use[node.id],
                    shape: node.shape.clone(),
                    dtype: node.dtype,
                });
            }
            if save_aux[node.id] {
                let aux_end = bwd_step_of[node.id].map_or(total_steps, |b_idx| fwd_n + b_idx);
                let (aux_shape, aux_dtype) = aux_buffer_spec(node);
                joint_intervals.push(JointInterval {
                    birth_idx: node.id,
                    last_use_idx: aux_end,
                    shape: aux_shape,
                    dtype: aux_dtype,
                });
            }
        }

        // Backward gradient intervals: for every differentiable forward node `dep`, its gradient
        // is born at the earliest backward step that writes into `grad_env[dep]` and lives until
        // either `bwd_step_of[dep]` consumes it (intermediate) or `total_steps` (input leaf).
        let mut grad_birth: Vec<Option<usize>> = vec![None; fwd_n];
        if val_needs_grad[loss_id] {
            grad_birth[loss_id] = Some(fwd_n);
        }
        for (bwd_idx, &fwd_id) in bwd_fwd_ids.iter().enumerate() {
            let step = fwd_n + bwd_idx;
            opt_graph.nodes[fwd_id].for_each_operand(|dep| {
                if dep < fwd_n && val_needs_grad[dep] {
                    match grad_birth[dep] {
                        Some(prev) if prev <= step => {}
                        _ => grad_birth[dep] = Some(step),
                    }
                }
            });
        }
        for (id, &maybe_birth) in grad_birth.iter().enumerate() {
            let Some(birth) = maybe_birth else {
                continue;
            };
            let end = if opt_graph.nodes[id].is_input() {
                total_steps
            } else {
                bwd_step_of[id].map_or(total_steps, |b_idx| fwd_n + b_idx)
            };
            joint_intervals.push(JointInterval {
                birth_idx: birth,
                last_use_idx: end.max(birth),
                shape: opt_graph.nodes[id].shape.clone(),
                dtype: opt_graph.nodes[id].dtype,
            });
        }

        let mem_stats = plan_joint_intervals(&joint_intervals);
        let fwd_op_count = opt_graph.nodes.iter().filter(|n| !n.is_input()).count();
        let report = TrainingStepReport {
            fwd_nodes: fwd_op_count,
            bwd_nodes: bwd_n,
            fused_ops,
            peak_planned_bytes: mem_stats.planned_peak_bytes,
            naive_bytes: mem_stats.unplanned_bytes,
            saved_activation_count: saved_activation_ids.len() + saved_aux_count,
        };

        Ok(Self {
            fwd_graph: opt_graph,
            needs_input_grad,
            val_needs_grad,
            save_aux,
            saved_activation_ids,
            fwd_release_after_step,
            bwd_steps,
            report,
        })
    }

    /// Returns static compilation, fusion, saved-activation, and joint memory planning telemetry.
    #[inline]
    pub fn report(&self) -> &TrainingStepReport {
        &self.report
    }

    /// Returns the optimized forward SSA graph executed during training steps.
    #[inline]
    pub fn forward_graph(&self) -> &IrGraph {
        &self.fwd_graph
    }

    /// Returns non-input forward SSA value ids retained across the forward-to-backward boundary.
    #[inline]
    pub fn saved_activation_ids(&self) -> &[ValueId] {
        &self.saved_activation_ids
    }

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
            // === Forward pass (reusing fused kernels & releasing dead intermediates early) ===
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
                        if let Some((val, aux)) =
                            aot_wave14::exec_wave14_fwd_with_aux(other, &fwd_env)?
                        {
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

            // === Seed scalar loss gradient = 1.0 on target device ===
            if self.val_needs_grad[loss_id] {
                let loss_ref = get_env(&fwd_env, loss_id)?;
                let seed = Tensor::ones(loss_ref.dims(), loss_ref.dtype(), device)?;
                grad_env[loss_id] = Some(seed);
            }

            // === Lowered reverse-mode backward pass ===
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
        let node = &self.fwd_graph.nodes[fwd_id];
        match &node.op {
            IrOp::Input(_) => Ok(()),

            IrOp::Unary { op, x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let saved = if unary_saves_output(*op) {
                    Some(get_env(fwd_env, fwd_id)?)
                } else if unary_saves_input(*op) {
                    Some(get_env(fwd_env, *x)?)
                } else {
                    None
                };
                let gx = unary_backward(*op, grad_out, saved)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Binary { op, a, b } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let ta = if binary_needs_a(*op, need_a, need_b) {
                    Some(get_env(fwd_env, *a)?)
                } else {
                    None
                };
                let tb = if binary_needs_b(*op, need_a, need_b) {
                    Some(get_env(fwd_env, *b)?)
                } else {
                    None
                };
                let (ga, gb) = binary_backward(
                    *op,
                    grad_out,
                    ta,
                    tb,
                    &runtime_shapes[*a],
                    &runtime_shapes[*b],
                    need_a,
                    need_b,
                )?;
                if let Some(g) = ga {
                    self.accumulate_grad(grad_env, *a, g)?;
                }
                if let Some(g) = gb {
                    self.accumulate_grad(grad_env, *b, g)?;
                }
                Ok(())
            }

            IrOp::FusedChain { steps, inputs } => {
                let mut inp_tensors = Vec::with_capacity(inputs.len());
                for &inp_id in inputs {
                    inp_tensors.push(get_env(fwd_env, inp_id)?);
                }
                // Replay the pointwise chain locally on device to obtain pre/post step states.
                let mut pre_states: Vec<Option<Tensor>> = Vec::with_capacity(steps.len());
                let mut post_states: Vec<Tensor> = Vec::with_capacity(steps.len());
                let mut acc: Option<Tensor> = None;

                for &step in steps {
                    let prev = acc.clone();
                    let next = match step {
                        FusedStep::LoadInput(idx) => inp_tensors[idx].clone(),
                        FusedStep::AddConst(c) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain AddConst without prior LoadInput".into(),
                                )
                            })?;
                            let c_t = scalar_const_like(f64::from(c), cur)?;
                            run_binary_op(BinaryOp::Add, cur, &c_t)?
                        }
                        FusedStep::MulConst(c) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain MulConst without prior LoadInput".into(),
                                )
                            })?;
                            let c_t = scalar_const_like(f64::from(c), cur)?;
                            run_binary_op(BinaryOp::Mul, cur, &c_t)?
                        }
                        FusedStep::Unary(uop) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain Unary without prior LoadInput".into(),
                                )
                            })?;
                            run_unary_op(uop, cur)?
                        }
                        FusedStep::BinaryWithInput(bop, idx) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain BinaryWithInput without prior LoadInput".into(),
                                )
                            })?;
                            run_binary_op(bop, cur, inp_tensors[idx])?
                        }
                    };
                    pre_states.push(prev);
                    post_states.push(next.clone());
                    acc = Some(next);
                }
                drop(acc);

                let mut cur_grad: Option<Tensor> = Some(grad_out.clone());
                for idx in (0..steps.len()).rev() {
                    let Some(g) = cur_grad.take() else {
                        break;
                    };
                    match steps[idx] {
                        FusedStep::LoadInput(slot) => {
                            let inp_id = inputs[slot];
                            if self.val_needs_grad[inp_id] {
                                let reduced = reduce_grad_to_shape(&g, &runtime_shapes[inp_id])?;
                                self.accumulate_grad(grad_env, inp_id, reduced)?;
                            }
                            cur_grad = None;
                        }
                        FusedStep::AddConst(_) => {
                            cur_grad = Some(g);
                        }
                        FusedStep::MulConst(c) => {
                            let c_t = scalar_const_like(f64::from(c), &g)?;
                            cur_grad = Some(run_binary_op(BinaryOp::Mul, &g, &c_t)?);
                        }
                        FusedStep::Unary(uop) => {
                            let saved = if unary_saves_output(uop) {
                                Some(&post_states[idx])
                            } else if unary_saves_input(uop) {
                                pre_states[idx].as_ref()
                            } else {
                                None
                            };
                            cur_grad = Some(unary_backward(uop, &g, saved)?);
                        }
                        FusedStep::BinaryWithInput(bop, slot) => {
                            let inp_id = inputs[slot];
                            let need_inp = self.val_needs_grad[inp_id];
                            let prev_acc = pre_states[idx].as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "Missing pre-state for FusedChain BinaryWithInput".into(),
                                )
                            })?;
                            let (d_acc, d_inp) = binary_backward(
                                bop,
                                &g,
                                Some(prev_acc),
                                Some(inp_tensors[slot]),
                                prev_acc.shape(),
                                &runtime_shapes[inp_id],
                                true,
                                need_inp,
                            )?;
                            if let Some(di) = d_inp {
                                self.accumulate_grad(grad_env, inp_id, di)?;
                            }
                            cur_grad = match d_acc {
                                Some(da) if da.dtype() != prev_acc.dtype() => {
                                    Some(da.to_dtype(prev_acc.dtype())?)
                                }
                                other => other,
                            };
                        }
                    }
                }
                Ok(())
            }

            IrOp::Matmul { a, b } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let ta = need_b.then(|| get_env(fwd_env, *a)).transpose()?;
                let tb = need_a.then(|| get_env(fwd_env, *b)).transpose()?;
                let (ga, gb) = matmul_backward(
                    grad_out,
                    ta,
                    tb,
                    &runtime_shapes[*a],
                    &runtime_shapes[*b],
                    need_a,
                    need_b,
                )?;
                if let Some(g) = ga {
                    self.accumulate_grad(grad_env, *a, g)?;
                }
                if let Some(g) = gb {
                    self.accumulate_grad(grad_env, *b, g)?;
                }
                Ok(())
            }

            IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            } => {
                let dz = match activation {
                    Some(act) => {
                        let saved = if unary_saves_output(*act) {
                            Some(get_env(fwd_env, fwd_id)?)
                        } else if unary_saves_input(*act) {
                            aux_saved
                        } else {
                            None
                        };
                        unary_backward(*act, grad_out, saved)?
                    }
                    None => grad_out.clone(),
                };

                if let Some(b_id) = bias {
                    if self.val_needs_grad[*b_id] {
                        let gb = reduce_grad_to_shape(&dz, &runtime_shapes[*b_id])?;
                        self.accumulate_grad(grad_env, *b_id, gb)?;
                    }
                }

                let need_lhs = self.val_needs_grad[*lhs];
                let need_rhs = self.val_needs_grad[*rhs];
                let tl = need_rhs.then(|| get_env(fwd_env, *lhs)).transpose()?;
                let tr = need_lhs.then(|| get_env(fwd_env, *rhs)).transpose()?;
                let (gl, gr) = matmul_backward(
                    &dz,
                    tl,
                    tr,
                    &runtime_shapes[*lhs],
                    &runtime_shapes[*rhs],
                    need_lhs,
                    need_rhs,
                )?;
                if let Some(g) = gl {
                    self.accumulate_grad(grad_env, *lhs, g)?;
                }
                if let Some(g) = gr {
                    self.accumulate_grad(grad_env, *rhs, g)?;
                }
                Ok(())
            }

            IrOp::RmsNorm { x, weight, eps } => {
                let need_x = self.val_needs_grad[*x];
                let need_w = self.val_needs_grad[*weight];
                if !need_x && !need_w {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let tw = get_env(fwd_env, *weight)?;
                let (gx_buf, gw_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_rms_norm_backward(vs[0], vs[1], Some(vs[2]), *eps)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *x, gx)?;
                }
                if need_w {
                    if let Some(gb) = gw_buf {
                        let gw = Tensor::from_storage_buffer(gb, tw.shape().clone(), tw.dtype());
                        self.accumulate_grad(grad_env, *weight, gw)?;
                    }
                }
                Ok(())
            }

            IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = self.val_needs_grad[*bias];
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_layer_norm_backward(vs[0], vs[1], vs[2], *eps)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if need_b {
                    let gb = Tensor::from_storage_buffer(
                        gb_buf,
                        runtime_shapes[*bias].clone(),
                        tw.dtype(),
                    );
                    self.accumulate_grad(grad_env, *bias, gb)?;
                }
                Ok(())
            }

            IrOp::Softmax { x, dim } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let y = get_env(fwd_env, fwd_id)?;
                let d = y.shape().resolve_dim(*dim)?;
                let gy = run_binary_op(BinaryOp::Mul, grad_out, y)?;
                let (dot_shape, dot_buf) =
                    gy.with_view(|v| fire_backend::run_reduce(ReduceOp::Sum, v, d, true))?;
                let dot = Tensor::from_storage_buffer(dot_buf, dot_shape, y.dtype());
                let diff = run_binary_op(BinaryOp::Sub, grad_out, &dot)?;
                let gx = run_binary_op(BinaryOp::Mul, y, &diff)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Reshape { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let gx = grad_out.reshape(runtime_shapes[*input].dims())?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Transpose { input, dim0, dim1 } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let gx = grad_out.transpose(*dim0, *dim1)?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let (_, resolved) = infer_reduce_shape(in_shape, dims, *keepdim, *op)?;
                let g_restored = restore_reduced_shape(grad_out, in_shape, &resolved, *keepdim)?;
                let gx = match op {
                    ReduceOp::Sum => g_restored.expand(in_shape.dims())?.contiguous()?,
                    ReduceOp::Mean => {
                        let count: usize = resolved
                            .iter()
                            .map(|&d| in_shape.dims()[d])
                            .fold(1usize, usize::saturating_mul);
                        if count == 0 {
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                        } else {
                            let expanded = g_restored.expand(in_shape.dims())?;
                            let scale = scalar_const_like(1.0 / count as f64, &expanded)?;
                            run_binary_op(BinaryOp::Mul, &expanded, &scale)?
                        }
                    }
                    ReduceOp::Var => {
                        let tx = get_env(fwd_env, *input)?;
                        let count: usize = resolved
                            .iter()
                            .map(|&d| in_shape.dims()[d])
                            .fold(1usize, usize::saturating_mul);
                        if count == 0 {
                            Tensor::zeros(in_shape.dims(), tx.dtype(), tx.device())?
                        } else {
                            let (m_shape, m_buf) = if dims.is_empty() {
                                tx.with_view(|vx| {
                                    fire_backend::run_reduce_dims(ReduceOp::Mean, vx, &[], true)
                                })?
                            } else {
                                tx.with_view(|vx| {
                                    fire_backend::run_reduce_dims(
                                        ReduceOp::Mean,
                                        vx,
                                        &resolved,
                                        true,
                                    )
                                })?
                            };
                            let mean = Tensor::from_storage_buffer(m_buf, m_shape, tx.dtype());
                            let centered = run_binary_op(BinaryOp::Sub, tx, &mean)?;
                            let scaled_g = run_binary_op(BinaryOp::Mul, &g_restored, &centered)?;
                            let factor = scalar_const_like(2.0 / count as f64, tx)?;
                            run_binary_op(BinaryOp::Mul, &scaled_g, &factor)?
                        }
                    }
                    ReduceOp::Max => {
                        let tx = get_env(fwd_env, *input)?;
                        let ty = get_env(fwd_env, fwd_id)?;
                        extrema_reduce_backward(
                            tx,
                            ty,
                            grad_out,
                            in_shape,
                            dims.is_empty(),
                            &resolved,
                            *keepdim,
                        )?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Embedding { weight, indices } => {
                if !self.val_needs_grad[*weight] {
                    return Ok(());
                }
                let w_shape = &runtime_shapes[*weight];
                if w_shape.rank() != 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Embedding weight must be 2D [V, D], got {w_shape}"
                    )));
                }
                let (vocab_size, embed_dim) = (w_shape.dims()[0], w_shape.dims()[1]);
                let ti = coerce_indices_to_i32(get_env(fwd_env, *indices)?, "embedding_backward")?;
                let gw_buf = with_tensor_views(&[grad_out, &ti], |vs| {
                    fire_backend::run_embedding_backward(vs[0], vs[1], vocab_size, embed_dim)
                })?;
                let gw = Tensor::from_storage_buffer(gw_buf, w_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *weight, gw)
            }

            IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
                enable_gqa,
            } => {
                let need_q = self.val_needs_grad[*q];
                let need_k = self.val_needs_grad[*k];
                let need_v = self.val_needs_grad[*v];
                if !need_q && !need_k && !need_v {
                    return Ok(());
                }
                let tq = get_env(fwd_env, *q)?;
                let tk = get_env(fwd_env, *k)?;
                let tv = get_env(fwd_env, *v)?;
                let tout = get_env(fwd_env, fwd_id)?;
                let tlse = aux_saved.ok_or_else(|| {
                    FireError::BackendError("Missing saved LSE tensor for SDPA backward".into())
                })?;
                let opts = SdpaOpts {
                    is_causal: *is_causal,
                    enable_gqa: *enable_gqa,
                    window_size: None,
                    scale: None,
                };
                let (dq_buf, dk_buf, dv_buf) =
                    with_tensor_views(&[grad_out, tq, tk, tv, tout, tlse], |vs| {
                        fire_backend::run_sdpa_ext_backward(
                            vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], opts,
                        )
                    })?;
                if need_q {
                    let dq = Tensor::from_storage_buffer(dq_buf, tq.shape().clone(), tq.dtype());
                    self.accumulate_grad(grad_env, *q, dq)?;
                }
                if need_k {
                    let dk = Tensor::from_storage_buffer(dk_buf, tk.shape().clone(), tk.dtype());
                    self.accumulate_grad(grad_env, *k, dk)?;
                }
                if need_v {
                    let dv = Tensor::from_storage_buffer(dv_buf, tv.shape().clone(), tv.dtype());
                    self.accumulate_grad(grad_env, *v, dv)?;
                }
                Ok(())
            }

            IrOp::CrossEntropy { logits, targets } => {
                if !self.val_needs_grad[*logits] {
                    return Ok(());
                }
                let tl = get_env(fwd_env, *logits)?;
                let tt = coerce_indices_to_i32(get_env(fwd_env, *targets)?, "cross_entropy_bwd")?;
                let gl_buf = with_tensor_views(&[grad_out, tl, &tt], |vs| {
                    fire_backend::run_cross_entropy_ext_backward(
                        vs[0],
                        vs[1],
                        vs[2],
                        CrossEntropyOpts::default(),
                    )
                })?;
                let gl = Tensor::from_storage_buffer(gl_buf, tl.shape().clone(), tl.dtype());
                self.accumulate_grad(grad_env, *logits, gl)
            }

            IrOp::Conv1d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv1dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_conv1d_backward(vs[0], vs[1], vs[2], need_b, params)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv1d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(())
            }

            IrOp::Conv2d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv2dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_conv2d_backward(vs[0], vs[1], vs[2], need_b, params)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv2d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(())
            }

            IrOp::MaxPool2d { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let indices = aux_saved.ok_or_else(|| {
                    FireError::BackendError(
                        "Missing saved argmax indices for MaxPool2d backward".into(),
                    )
                })?;
                let in_shape = &runtime_shapes[*input];
                let gx_buf = with_tensor_views(&[grad_out, indices], |vs| {
                    fire_backend::run_max_pool2d_backward(vs[0], vs[1], in_shape)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::AvgPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let params = Pool2dParams {
                    kernel_size: *kernel_size,
                    stride: *stride,
                    padding: *padding,
                    count_include_pad: true,
                };
                let gx_buf = grad_out.with_view(|vgo| {
                    fire_backend::run_avg_pool2d_backward(vgo, in_shape, params)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::AdaptiveAvgPool2d { input, output_size } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let rank = in_shape.rank();
                let (h_in, w_in) = (in_shape.dims()[rank - 2], in_shape.dims()[rank - 1]);
                let [oh, ow] = *output_size;
                let gx = if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else if oh == 1 && ow == 1 {
                    let expanded = grad_out.expand(in_shape.dims())?;
                    let scale = scalar_const_like(1.0 / (h_in * w_in) as f64, grad_out)?;
                    run_binary_op(BinaryOp::Mul, &expanded, &scale)?
                } else if h_in == oh && w_in == ow {
                    grad_out.clone()
                } else if rank == 4 && h_in.is_multiple_of(oh) && w_in.is_multiple_of(ow) {
                    let params = Pool2dParams {
                        kernel_size: [h_in / oh, w_in / ow],
                        stride: [h_in / oh, w_in / ow],
                        padding: [0, 0],
                        count_include_pad: true,
                    };
                    let gx_buf = grad_out.with_view(|vgo| {
                        fire_backend::run_avg_pool2d_backward(vgo, in_shape, params)
                    })?;
                    Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype())
                } else {
                    let m_w_t = build_adaptive_pool_1d_matrix(
                        w_in,
                        ow,
                        false,
                        grad_out.dtype(),
                        grad_out.device(),
                    )?;
                    let m_h_t = build_adaptive_pool_1d_matrix(
                        h_in,
                        oh,
                        true,
                        grad_out.dtype(),
                        grad_out.device(),
                    )?;
                    let tmp = run_matmul_any(grad_out, &m_w_t)?;
                    run_matmul_any(&m_h_t, &tmp)?
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                eps,
                ..
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = weight.is_some_and(|w| self.val_needs_grad[w]);
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 {
                    if need_x {
                        let z =
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if let (Some(w_id), true) = (*weight, need_w) {
                        let z = Tensor::zeros(
                            runtime_shapes[w_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, w_id, z)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        let z = Tensor::zeros(
                            runtime_shapes[b_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, b_id, z)?;
                    }
                    return Ok(());
                }

                let (n, c, h, w) = (
                    in_shape.dims()[0],
                    in_shape.dims()[1],
                    in_shape.dims()[2],
                    in_shape.dims()[3],
                );
                let m = n.saturating_mul(h).saturating_mul(w);
                let acc_dtype = norm_acc_dtype(grad_out.dtype());
                let g_acc = cast_if_needed(grad_out, acc_dtype)?;
                let g_ch = g_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;

                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = g_ch.sum_dim(1, false)?;
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }

                if need_x || need_w {
                    let tx = get_env(fwd_env, *input)?;
                    let x_acc = cast_if_needed(tx, acc_dtype)?;
                    let x_ch = x_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;
                    let eps_t =
                        Tensor::full_with_dtype(&[1], f64::from(*eps), acc_dtype, tx.device())?;

                    let (invstd_c, x_hat) = if *training {
                        let mean_c = x_ch.mean_dim(1, true)?;
                        let centered = x_ch.sub(&mean_c)?;
                        let var_c = centered.mul(&centered)?.mean_dim(1, true)?;
                        let invstd = var_c.add(&eps_t)?.rsqrt()?;
                        let x_hat = centered.mul(&invstd)?;
                        (invstd, x_hat)
                    } else {
                        let rm_id = running_mean.ok_or_else(|| {
                            FireError::BackendError(
                                "Missing running_mean for eval BatchNorm2d backward".into(),
                            )
                        })?;
                        let rv_id = running_var.ok_or_else(|| {
                            FireError::BackendError(
                                "Missing running_var for eval BatchNorm2d backward".into(),
                            )
                        })?;
                        let rm = cast_if_needed(get_env(fwd_env, rm_id)?, acc_dtype)?
                            .reshape(&[c, 1])?;
                        let rv = cast_if_needed(get_env(fwd_env, rv_id)?, acc_dtype)?
                            .reshape(&[c, 1])?;
                        let invstd = rv.add(&eps_t)?.rsqrt()?;
                        let x_hat = x_ch.sub(&rm)?.mul(&invstd)?;
                        (invstd, x_hat)
                    };

                    if let (Some(w_id), true) = (*weight, need_w) {
                        let gw = g_ch.mul(&x_hat)?.sum_dim(1, false)?;
                        self.accumulate_grad(grad_env, w_id, gw)?;
                    }

                    if need_x {
                        let dy = match weight {
                            Some(w_id) => {
                                let w_acc = cast_if_needed(get_env(fwd_env, *w_id)?, acc_dtype)?
                                    .reshape(&[c, 1])?;
                                g_ch.mul(&w_acc)?
                            }
                            None => g_ch,
                        };
                        let dx_ch = if *training {
                            let dy_mean = dy.mean_dim(1, true)?;
                            let dy_xhat_mean = dy.mul(&x_hat)?.mean_dim(1, true)?;
                            invstd_c.mul(&dy.sub(&dy_mean)?.sub(&x_hat.mul(&dy_xhat_mean)?)?)?
                        } else {
                            dy.mul(&invstd_c)?
                        };
                        let dx = dx_ch
                            .reshape(&[c, n, h, w])?
                            .permute(&[1, 0, 2, 3])?
                            .contiguous()?;
                        self.accumulate_grad(grad_env, *input, dx)?;
                    }
                }
                Ok(())
            }

            IrOp::GroupNorm {
                input,
                weight,
                bias,
                num_groups,
                eps,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = weight.is_some_and(|w| self.val_needs_grad[w]);
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 {
                    if need_x {
                        let z =
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if let (Some(w_id), true) = (*weight, need_w) {
                        let z = Tensor::zeros(
                            runtime_shapes[w_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, w_id, z)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        let z = Tensor::zeros(
                            runtime_shapes[b_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, b_id, z)?;
                    }
                    return Ok(());
                }

                let rank = in_shape.rank();
                let (n, c) = (in_shape.dims()[0], in_shape.dims()[1]);
                let spatial: usize = in_shape.dims()[2..].iter().copied().product();
                let group_elems = (c / *num_groups) * spatial;
                let acc_dtype = norm_acc_dtype(grad_out.dtype());
                let g_acc = cast_if_needed(grad_out, acc_dtype)?;
                let reduce_axes: Vec<usize> = (0..rank).filter(|&ax| ax != 1).collect();

                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = reduce_sum_axes(&g_acc, &reduce_axes)?;
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }

                if need_x || need_w {
                    let tx = get_env(fwd_env, *input)?;
                    let x_acc = cast_if_needed(tx, acc_dtype)?;
                    let x_grouped = x_acc.reshape(&[n, *num_groups, group_elems])?;
                    let mean = x_grouped.mean_dim(2, true)?;
                    let centered = x_grouped.sub(&mean)?;
                    let var = centered.mul(&centered)?.mean_dim(2, true)?;
                    let eps_t =
                        Tensor::full_with_dtype(&[1], f64::from(*eps), acc_dtype, tx.device())?;
                    let invstd = var.add(&eps_t)?.rsqrt()?;
                    let x_hat_g = centered.mul(&invstd)?;

                    if let (Some(w_id), true) = (*weight, need_w) {
                        let x_hat_nd = x_hat_g.reshape(in_shape.dims())?;
                        let gw = reduce_sum_axes(&g_acc.mul(&x_hat_nd)?, &reduce_axes)?;
                        self.accumulate_grad(grad_env, w_id, gw)?;
                    }

                    if need_x {
                        let dy_nd = match weight {
                            Some(w_id) => {
                                let mut aff = vec![1usize; rank];
                                aff[1] = c;
                                let w_acc = cast_if_needed(get_env(fwd_env, *w_id)?, acc_dtype)?
                                    .reshape(&aff)?;
                                g_acc.mul(&w_acc)?
                            }
                            None => g_acc,
                        };
                        let dy_g = dy_nd.reshape(&[n, *num_groups, group_elems])?;
                        let dy_mean = dy_g.mean_dim(2, true)?;
                        let dy_xhat_mean = dy_g.mul(&x_hat_g)?.mean_dim(2, true)?;
                        let dx_g =
                            invstd.mul(&dy_g.sub(&dy_mean)?.sub(&x_hat_g.mul(&dy_xhat_mean)?)?)?;
                        let dx = dx_g.reshape(in_shape.dims())?;
                        self.accumulate_grad(grad_env, *input, dx)?;
                    }
                }
                Ok(())
            }

            IrOp::Pad {
                input, pad, mode, ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if *mode == IrPadMode::Constant {
                    let pad_neg: Vec<isize> = pad
                        .iter()
                        .map(|&p| {
                            p.checked_neg().ok_or_else(|| {
                                FireError::InvalidArgument(format!(
                                    "pad backward negation overflow for {p}"
                                ))
                            })
                        })
                        .collect::<FireResult<_>>()?;
                    let (out_shape, buf) =
                        grad_out.with_view(|vg| fire_backend::run_pad(vg, &pad_neg, 0.0))?;
                    Tensor::from_storage_buffer(buf, out_shape, grad_out.dtype())
                } else if in_shape.numel() == 0
                    || grad_out.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    let l_pad = pad.len() / 2;
                    let mut cur = grad_out.clone();
                    for k in (0..l_pad).rev() {
                        let left = pad[2 * k];
                        let right = pad[2 * k + 1];
                        if left == 0 && right == 0 {
                            continue;
                        }
                        let axis = rank - 1 - k;
                        let in_len = in_shape.dims()[axis];
                        let idx_vals = build_pad_axis_indices(in_len, left, right, *mode)?;
                        let mut next_dims = cur.dims().to_vec();
                        next_dims[axis] = in_len;
                        let mut idx_shape = vec![1usize; rank];
                        idx_shape[axis] = idx_vals.len();
                        let idx_t = Tensor::from_i32(&idx_vals, &idx_shape, cur.device())?
                            .expand(cur.dims())?;
                        let zeros = Tensor::zeros(&next_dims, cur.dtype(), cur.device())?;
                        cur = zeros.scatter_add(axis as isize, &idx_t, &cur)?;
                    }
                    cur
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Clamp { input, min, max } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let gx_buf = with_tensor_views(&[grad_out, tx], |vs| {
                    fire_backend::run_clamp_backward(vs[0], vs[1], *min, *max)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Where { condition, x, y } => {
                let need_x = self.val_needs_grad[*x];
                let need_y = self.val_needs_grad[*y];
                if !need_x && !need_y {
                    return Ok(());
                }
                let cond = get_env(fwd_env, *condition)?;
                let zeros = Tensor::zeros(grad_out.dims(), grad_out.dtype(), grad_out.device())?;
                if need_x {
                    let gx = reduce_grad_to_shape(
                        &Tensor::where_cond(cond, grad_out, &zeros)?,
                        &runtime_shapes[*x],
                    )?;
                    self.accumulate_grad(grad_env, *x, gx)?;
                }
                if need_y {
                    let gy = reduce_grad_to_shape(
                        &Tensor::where_cond(cond, &zeros, grad_out)?,
                        &runtime_shapes[*y],
                    )?;
                    self.accumulate_grad(grad_env, *y, gy)?;
                }
                Ok(())
            }

            IrOp::Gather { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    grad_out.clone()
                } else if in_shape.numel() == 0 || grad_out.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let d = in_shape.resolve_dim(*dim)?;
                    let ti = get_env(fwd_env, *index)?;
                    let zeros =
                        Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    zeros.scatter_add(d as isize, ti, grad_out)?
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::IndexSelect { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    reduce_grad_to_shape(grad_out, in_shape)?
                } else if in_shape.numel() == 0 || grad_out.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let d = in_shape.resolve_dim(*dim)?;
                    let ti = get_env(fwd_env, *index)?;
                    let mut idx_shape = vec![1usize; in_shape.rank()];
                    idx_shape[d] = ti.dims()[0];
                    let idx_exp = ti.reshape(&idx_shape)?.expand(grad_out.dims())?;
                    let zeros =
                        Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    zeros.scatter_add(d as isize, &idx_exp, grad_out)?
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::LeakyRelu { x, negative_slope } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let slope = scalar_const_like(*negative_slope, grad_out)?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &slope)?;
                let gx = Tensor::where_cond(&pos, grad_out, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Elu { x, alpha } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let zero = scalar_const_like(0.0, tx)?;
                let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
                let alpha_t = scalar_const_like(*alpha, tx)?;
                let neg_deriv = run_binary_op(
                    BinaryOp::Mul,
                    &alpha_t,
                    &run_unary_op(UnaryOp::Exp, &x_neg)?,
                )?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &neg_deriv)?;
                let gx = Tensor::where_cond(&pos, grad_out, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Selu { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let zero = scalar_const_like(0.0, tx)?;
                let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
                let scale_t = scalar_const_like(SELU_SCALE, grad_out)?;
                let sa_t = scalar_const_like(SELU_SCALE * SELU_ALPHA, tx)?;
                let pos_g = run_binary_op(BinaryOp::Mul, grad_out, &scale_t)?;
                let neg_deriv =
                    run_binary_op(BinaryOp::Mul, &sa_t, &run_unary_op(UnaryOp::Exp, &x_neg)?)?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &neg_deriv)?;
                let gx = Tensor::where_cond(&pos, &pos_g, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Mish { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let sp = run_softplus_fwd(tx, 1.0, 20.0)?;
                let t = run_unary_op(UnaryOp::Tanh, &sp)?;
                let s = run_unary_op(UnaryOp::Sigmoid, tx)?;
                let one = scalar_const_like(1.0, tx)?;
                let sech2 =
                    run_binary_op(BinaryOp::Sub, &one, &run_unary_op(UnaryOp::Square, &t)?)?;
                let x_sech2 = run_binary_op(BinaryOp::Mul, tx, &sech2)?;
                let deriv = run_binary_op(
                    BinaryOp::Add,
                    &t,
                    &run_binary_op(BinaryOp::Mul, &x_sech2, &s)?,
                )?;
                let gx = run_binary_op(BinaryOp::Mul, grad_out, &deriv)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Hardswish { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let le_neg3 = tx.le_scalar(-3.0)?;
                let ge_pos3 = tx.ge_scalar(3.0)?;
                let zero = scalar_const_like(0.0, grad_out)?;
                let two = scalar_const_like(2.0, tx)?;
                let three = scalar_const_like(3.0, tx)?;
                let inv6 = scalar_const_like(1.0 / 6.0, tx)?;
                let two_x_p3 = run_binary_op(
                    BinaryOp::Add,
                    &run_binary_op(BinaryOp::Mul, &two, tx)?,
                    &three,
                )?;
                let mid_deriv = run_binary_op(BinaryOp::Mul, &two_x_p3, &inv6)?;
                let mid_g = run_binary_op(BinaryOp::Mul, grad_out, &mid_deriv)?;
                let hi_or_mid = Tensor::where_cond(&ge_pos3, grad_out, &mid_g)?;
                let gx = Tensor::where_cond(&le_neg3, &zero, &hi_or_mid)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Hardsigmoid { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let in_range = tx.gt_scalar(-3.0)?.logical_and(&tx.lt_scalar(3.0)?)?;
                let zero = scalar_const_like(0.0, grad_out)?;
                let inv6 = scalar_const_like(1.0 / 6.0, grad_out)?;
                let mid_g = run_binary_op(BinaryOp::Mul, grad_out, &inv6)?;
                let gx = Tensor::where_cond(&in_range, &mid_g, &zero)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::Softplus { x, beta, threshold } => {
                if !self.val_needs_grad[*x] {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *x)?;
                let beta_t = scalar_const_like(*beta, tx)?;
                let bx = run_binary_op(BinaryOp::Mul, tx, &beta_t)?;
                let above = bx.gt_scalar(*threshold)?;
                let sig_bx = run_unary_op(UnaryOp::Sigmoid, &bx)?;
                let below_g = run_binary_op(BinaryOp::Mul, grad_out, &sig_bx)?;
                let gx = Tensor::where_cond(&above, grad_out, &below_g)?;
                self.accumulate_grad(grad_env, *x, gx)
            }

            IrOp::MseLoss { input, target } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(());
                }
                let ti = get_env(fwd_env, *input)?;
                let tt = get_env(fwd_env, *target)?;
                let diff = run_binary_op(BinaryOp::Sub, ti, tt)?;
                let numel = diff.numel();
                if numel == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(());
                }
                let scale = scalar_const_like(2.0 / numel as f64, &diff)?;
                let g_scaled = run_binary_op(BinaryOp::Mul, grad_out, &scale)?;
                let d_diff = run_binary_op(BinaryOp::Mul, &g_scaled, &diff)?;
                if need_i {
                    let gi = reduce_grad_to_shape(&d_diff, &runtime_shapes[*input])?;
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_t {
                    let neg_d = run_unary_op(UnaryOp::Neg, &d_diff)?;
                    let gt = reduce_grad_to_shape(&neg_d, &runtime_shapes[*target])?;
                    self.accumulate_grad(grad_env, *target, gt)?;
                }
                Ok(())
            }

            IrOp::BceWithLogitsLoss { input, target } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(());
                }
                let bcast_shape =
                    Shape::broadcast(&runtime_shapes[*input], &runtime_shapes[*target])?;
                let numel = bcast_shape.numel();
                if numel == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(());
                }
                let dt = grad_out.dtype();
                let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                let inv_n = scalar_const_like(1.0 / numel as f64, grad_out)?;
                let g_scaled = run_binary_op(BinaryOp::Mul, grad_out, &inv_n)?;
                if need_i {
                    let tt = cast_if_needed(get_env(fwd_env, *target)?, dt)?;
                    let sig = run_unary_op(UnaryOp::Sigmoid, &tx)?;
                    let diff = run_binary_op(BinaryOp::Sub, &sig, &tt)?;
                    let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &diff)?;
                    let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_t {
                    let neg_x = run_unary_op(UnaryOp::Neg, &tx)?.expand(bcast_shape.dims())?;
                    let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &neg_x)?;
                    let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                    self.accumulate_grad(grad_env, *target, gt)?;
                }
                Ok(())
            }

            IrOp::KlDivLoss {
                input,
                target,
                batchmean,
                log_target,
            } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(());
                }
                let bcast_shape =
                    Shape::broadcast(&runtime_shapes[*input], &runtime_shapes[*target])?;
                let denom = if *batchmean {
                    let Some(&batch) = runtime_shapes[*input].dims().first() else {
                        return Err(FireError::InvalidArgument(
                            "KlDivLoss with batchmean=true requires input rank >= 1".into(),
                        ));
                    };
                    batch
                } else {
                    bcast_shape.numel()
                };
                if denom == 0 || bcast_shape.numel() == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(());
                }
                let dt = grad_out.dtype();
                let denom_t = scalar_const_like(denom as f64, grad_out)?;
                let g_scaled = run_binary_op(BinaryOp::Div, grad_out, &denom_t)?;
                let tt = cast_if_needed(get_env(fwd_env, *target)?, dt)?;

                if *log_target {
                    let exp_t = run_unary_op(UnaryOp::Exp, &tt)?;
                    if need_i {
                        let neg_exp =
                            run_unary_op(UnaryOp::Neg, &exp_t)?.expand(bcast_shape.dims())?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &neg_exp)?;
                        let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                        self.accumulate_grad(grad_env, *input, gi)?;
                    }
                    if need_t {
                        let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                        let one = scalar_const_like(1.0, &tt)?;
                        let inner = run_binary_op(
                            BinaryOp::Add,
                            &run_binary_op(BinaryOp::Sub, &tt, &tx)?,
                            &one,
                        )?;
                        let deriv = run_binary_op(BinaryOp::Mul, &exp_t, &inner)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &deriv)?;
                        let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                        self.accumulate_grad(grad_env, *target, gt)?;
                    }
                } else {
                    let is_zero = tt.eq_scalar(0.0)?;
                    let zero = scalar_const_like(0.0, &tt)?;
                    if need_i {
                        let neg_t = run_unary_op(UnaryOp::Neg, &tt)?;
                        let masked = Tensor::where_cond(&is_zero, &zero, &neg_t)?
                            .expand(bcast_shape.dims())?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &masked)?;
                        let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                        self.accumulate_grad(grad_env, *input, gi)?;
                    }
                    if need_t {
                        let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                        let one = scalar_const_like(1.0, &tt)?;
                        let safe_t = Tensor::where_cond(&is_zero, &one, &tt)?;
                        let log_t = run_unary_op(UnaryOp::Log, &safe_t)?;
                        let deriv = run_binary_op(
                            BinaryOp::Sub,
                            &run_binary_op(BinaryOp::Add, &log_t, &one)?,
                            &tx,
                        )?;
                        let masked = Tensor::where_cond(&is_zero, &zero, &deriv)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &masked)?;
                        let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                        self.accumulate_grad(grad_env, *target, gt)?;
                    }
                }
                Ok(())
            }

            IrOp::Permute { input, dims } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let rank = dims.len();
                let mut seen = vec![false; rank];
                let mut inv_dims = vec![0usize; rank];
                for (out_idx, &src_dim) in dims.iter().enumerate() {
                    if src_dim >= rank || seen[src_dim] {
                        return Err(FireError::InvalidArgument(format!(
                            "Permute backward: invalid permutation {dims:?} for rank {rank}"
                        )));
                    }
                    seen[src_dim] = true;
                    inv_dims[src_dim] = out_idx;
                }
                let gx = grad_out.permute(&inv_dims)?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Slice {
                input,
                dim,
                start,
                step,
                ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if grad_out.numel() == 0
                    || in_shape.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    if *dim >= rank {
                        return Err(FireError::InvalidArgument(format!(
                            "Slice backward: dim {dim} out of range for shape {in_shape}"
                        )));
                    }
                    if *step == 0 {
                        return Err(FireError::InvalidArgument(
                            "Slice backward: step must be positive".into(),
                        ));
                    }
                    let dim_size = in_shape.dims()[*dim];
                    let start_val = (*start).min(dim_size);
                    let out_len = grad_out.dims()[*dim];
                    let mut cur = if *step == 1 || out_len <= 1 {
                        grad_out.clone()
                    } else {
                        let expanded =
                            grad_out.unsqueeze(dim_usize_to_isize(*dim + 1, "Slice backward")?)?;
                        let mut step_pad = vec![0isize; 2 * (rank - *dim)];
                        let step_pair = step_pad.len() - 2;
                        step_pad[step_pair + 1] = isize::try_from(*step - 1).map_err(|_| {
                            FireError::InvalidArgument(
                                "Slice backward: step exceeds isize::MAX".into(),
                            )
                        })?;
                        let dilated = expanded.pad(&step_pad, 0.0)?;
                        let mut flat_dims = grad_out.dims().to_vec();
                        flat_dims[*dim] = out_len.checked_mul(*step).ok_or_else(|| {
                            FireError::InvalidArgument(
                                "Slice backward: dilated size overflow".into(),
                            )
                        })?;
                        dilated.reshape(&flat_dims)?
                    };
                    let avail = dim_size.saturating_sub(start_val);
                    if cur.dims()[*dim] > avail {
                        cur = cur.narrow(dim_usize_to_isize(*dim, "Slice backward")?, 0, avail)?;
                    }
                    let right = avail.saturating_sub(cur.dims()[*dim]);
                    if start_val == 0 && right == 0 {
                        cur
                    } else {
                        let mut pad_pairs = vec![0isize; 2 * (rank - *dim)];
                        let pair_start = pad_pairs.len() - 2;
                        pad_pairs[pair_start] = start_val as isize;
                        pad_pairs[pair_start + 1] = right as isize;
                        cur.pad(&pad_pairs, 0.0)?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Select { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if grad_out.numel() == 0
                    || in_shape.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    if *dim >= rank {
                        return Err(FireError::InvalidArgument(format!(
                            "Select backward: dim {dim} out of range for shape {in_shape}"
                        )));
                    }
                    let dim_size = in_shape.dims()[*dim];
                    if *index >= dim_size {
                        return Err(FireError::OutOfBounds(format!(
                            "Select backward: index {index} out of range for dim {dim} of size {dim_size}"
                        )));
                    }
                    let unsqueezed =
                        grad_out.unsqueeze(dim_usize_to_isize(*dim, "Select backward")?)?;
                    let left = *index;
                    let right = dim_size - *index - 1;
                    if left == 0 && right == 0 {
                        unsqueezed
                    } else {
                        let mut pad_pairs = vec![0isize; 2 * (rank - *dim)];
                        let pair_start = pad_pairs.len() - 2;
                        pad_pairs[pair_start] = left as isize;
                        pad_pairs[pair_start + 1] = right as isize;
                        unsqueezed.pad(&pad_pairs, 0.0)?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Unsqueeze { input, dim } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let d = dim_usize_to_isize(*dim, "Unsqueeze backward")?;
                let gx = grad_out.squeeze_dim(d)?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Squeeze { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let gx = grad_out.reshape(runtime_shapes[*input].dims())?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Cat { inputs, dim } => {
                let d = dim_usize_to_isize(*dim, "Cat backward")?;
                let mut offset = 0usize;
                for &inp_id in inputs {
                    let inp_shape = &runtime_shapes[inp_id];
                    if *dim >= inp_shape.rank() {
                        return Err(FireError::InvalidArgument(format!(
                            "Cat backward: dim {dim} out of range for shape {inp_shape}"
                        )));
                    }
                    let len = inp_shape.dims()[*dim];
                    if self.val_needs_grad[inp_id] {
                        let slice = grad_out.narrow(d, offset, len)?;
                        self.accumulate_grad(grad_env, inp_id, slice)?;
                    }
                    offset = offset.checked_add(len).ok_or_else(|| {
                        FireError::InvalidArgument("Cat backward: offset overflow".into())
                    })?;
                }
                Ok(())
            }

            IrOp::Stack { inputs, dim } => {
                let d = dim_usize_to_isize(*dim, "Stack backward")?;
                for (i, &inp_id) in inputs.iter().enumerate() {
                    if self.val_needs_grad[inp_id] {
                        let idx = isize::try_from(i).map_err(|_| {
                            FireError::InvalidArgument(format!(
                                "Stack backward: index {i} exceeds isize::MAX"
                            ))
                        })?;
                        let gi = grad_out.select(d, idx)?;
                        self.accumulate_grad(grad_env, inp_id, gi)?;
                    }
                }
                Ok(())
            }

            IrOp::LogSoftmax { input, dim } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let y = get_env(fwd_env, fwd_id)?;
                if y.numel() == 0 || grad_out.device() == Device::Meta {
                    let z = Tensor::zeros(y.dims(), y.dtype(), y.device())?;
                    return self.accumulate_grad(grad_env, *input, z);
                }
                let d = y
                    .shape()
                    .resolve_dim(dim_usize_to_isize(*dim, "LogSoftmax backward")?)?;
                let (sum_shape, sum_buf) = grad_out
                    .with_view(|vg| fire_backend::run_reduce(ReduceOp::Sum, vg, d, true))?;
                let sum_g = Tensor::from_storage_buffer(sum_buf, sum_shape, grad_out.dtype());
                let probs = run_unary_op(UnaryOp::Exp, y)?;
                let prod = run_binary_op(BinaryOp::Mul, &probs, &sum_g)?;
                let gx = run_binary_op(BinaryOp::Sub, grad_out, &prod)?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
                    let z = Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    return self.accumulate_grad(grad_env, *input, z);
                }
                if in_shape.rank() == 0 {
                    let gx = grad_out.reshape(&[])?;
                    return self.accumulate_grad(grad_env, *input, gx);
                }
                let resolved = resolve_usize_reduce_dims(in_shape, dims, "LogSumExp backward")?;
                let tx = get_env(fwd_env, *input)?;
                let lse = get_env(fwd_env, fwd_id)?;
                let g_restored = restore_reduced_shape(grad_out, in_shape, &resolved, *keepdim)?;
                let lse_restored = restore_reduced_shape(lse, in_shape, &resolved, *keepdim)?;
                let diff = run_binary_op(BinaryOp::Sub, tx, &lse_restored)?;
                let prob = run_unary_op(UnaryOp::Exp, &diff)?;
                let gx = run_binary_op(BinaryOp::Mul, &g_restored, &prob)?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Amax {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amin {
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let resolved = resolve_usize_reduce_dims(in_shape, dims, "Amax/Amin backward")?;
                let tx = get_env(fwd_env, *input)?;
                let ty = get_env(fwd_env, fwd_id)?;
                let gx = extrema_reduce_backward(
                    tx,
                    ty,
                    grad_out,
                    in_shape,
                    dims.is_empty(),
                    &resolved,
                    *keepdim,
                )?;
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::Conv3d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv3dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv3d_backward(
                        vs[0], vs[1], vs[2], need_b, params,
                    )
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv3d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(())
            }

            IrOp::Interpolate {
                input,
                mode,
                align_corners,
                ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(());
                }
                let in_shape = &runtime_shapes[*input];
                let interp_mode = decode_interpolate_mode(*mode)?;
                let gx_buf = grad_out.with_view(|vgo| {
                    fire_backend::cpu::spatial_ext::run_interpolate_backward(
                        vgo,
                        in_shape,
                        interp_mode,
                        *align_corners,
                    )
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)
            }

            IrOp::GridSample {
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            } => {
                let need_input = self.val_needs_grad[*input];
                let need_grid = self.val_needs_grad[*grid];
                if !need_input && !need_grid {
                    return Ok(());
                }
                let tx = get_env(fwd_env, *input)?;
                let tg = get_env(fwd_env, *grid)?;
                let gs_mode = decode_grid_sample_mode(*mode)?;
                let gs_pad = decode_grid_sample_padding_mode(*padding_mode)?;
                let (gi_buf, gg_buf) = with_tensor_views(&[grad_out, tx, tg], |vs| {
                    fire_backend::run_grid_sample_backward(
                        vs[0],
                        vs[1],
                        vs[2],
                        gs_mode,
                        gs_pad,
                        *align_corners,
                        need_input,
                        need_grid,
                    )
                })?;
                if need_input {
                    let buf = gi_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grid_sample_backward omitted required input gradient".into(),
                        )
                    })?;
                    let gi = Tensor::from_storage_buffer(buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_grid {
                    let buf = gg_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grid_sample_backward omitted required grid gradient".into(),
                        )
                    })?;
                    let gg = Tensor::from_storage_buffer(buf, tg.shape().clone(), tg.dtype());
                    self.accumulate_grad(grad_env, *grid, gg)?;
                }
                Ok(())
            }

            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                value,
            } => {
                let need_in = self.val_needs_grad[*input];
                let need_t1 = self.val_needs_grad[*tensor1];
                let need_t2 = self.val_needs_grad[*tensor2];
                if !need_in && !need_t1 && !need_t2 {
                    return Ok(());
                }
                let promoted_dt = node.dtype;
                let g = cast_if_needed(grad_out, promoted_dt)?;
                if need_in {
                    let gi = reduce_grad_to_shape(&g, &runtime_shapes[*input])?;
                    let grad_input = cast_if_needed(&gi, self.fwd_graph.nodes[*input].dtype)?;
                    self.accumulate_grad(grad_env, *input, grad_input)?;
                }
                if need_t1 || need_t2 {
                    let val_t = scalar_const_like(*value, &g)?;
                    let g_scaled = run_binary_op(BinaryOp::Mul, &g, &val_t)?;
                    if need_t1 {
                        let t2 = cast_if_needed(get_env(fwd_env, *tensor2)?, promoted_dt)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &t2)?;
                        let gt1 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor1])?;
                        let grad_t1 = cast_if_needed(&gt1, self.fwd_graph.nodes[*tensor1].dtype)?;
                        self.accumulate_grad(grad_env, *tensor1, grad_t1)?;
                    }
                    if need_t2 {
                        let t1 = cast_if_needed(get_env(fwd_env, *tensor1)?, promoted_dt)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &t1)?;
                        let gt2 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor2])?;
                        let grad_t2 = cast_if_needed(&gt2, self.fwd_graph.nodes[*tensor2].dtype)?;
                        self.accumulate_grad(grad_env, *tensor2, grad_t2)?;
                    }
                }
                Ok(())
            }

            _ => {
                if self.execute_wave14_backward_step(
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
                        node.op
                    )))
                }
            }
        }
    }

    /// Accumulates `grad` into `grad_env[id]` in the exact dtype of forward node `id`,
    /// summing in-device if a gradient was already present.
    fn accumulate_grad(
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

/// Returns `(forward_ids_to_save, needs_auxiliary_saved_tensor)` for one active backward node.
fn required_saved_for_op(
    node_id: ValueId,
    op: &IrOp,
    val_needs_grad: &[bool],
) -> (Vec<ValueId>, bool) {
    match op {
        IrOp::Input(_)
        | IrOp::Reshape { .. }
        | IrOp::Transpose { .. }
        | IrOp::Permute { .. }
        | IrOp::Slice { .. }
        | IrOp::Select { .. }
        | IrOp::Unsqueeze { .. }
        | IrOp::Squeeze { .. }
        | IrOp::Cat { .. }
        | IrOp::Stack { .. }
        | IrOp::Interpolate { .. } => (Vec::new(), false),
        IrOp::Unary { op, x } => {
            if unary_saves_output(*op) {
                (vec![node_id], false)
            } else if unary_saves_input(*op) {
                (vec![*x], false)
            } else {
                (Vec::new(), false)
            }
        }
        IrOp::Binary { op, a, b } => {
            let need_a = val_needs_grad[*a];
            let need_b = val_needs_grad[*b];
            let mut saved = Vec::new();
            if binary_needs_a(*op, need_a, need_b) {
                saved.push(*a);
            }
            if binary_needs_b(*op, need_a, need_b) && !saved.contains(b) {
                saved.push(*b);
            }
            (saved, false)
        }
        IrOp::FusedChain { inputs, .. } => {
            let mut saved = Vec::with_capacity(inputs.len());
            for &id in inputs {
                if !saved.contains(&id) {
                    saved.push(id);
                }
            }
            (saved, false)
        }
        IrOp::Matmul { a, b } => {
            let mut saved = Vec::new();
            if val_needs_grad[*b] {
                saved.push(*a);
            }
            if val_needs_grad[*a] && !saved.contains(b) {
                saved.push(*b);
            }
            (saved, false)
        }
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            activation,
            ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*rhs] {
                saved.push(*lhs);
            }
            if val_needs_grad[*lhs] && !saved.contains(rhs) {
                saved.push(*rhs);
            }
            let mut need_aux = false;
            if let Some(act) = activation {
                if unary_saves_output(*act) {
                    saved.push(node_id);
                } else if unary_saves_input(*act) {
                    need_aux = true;
                }
            }
            (saved, need_aux)
        }
        IrOp::RmsNorm { x, weight, .. } => {
            let mut saved = vec![*x];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::LayerNorm { input, weight, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::Softmax { .. } => (vec![node_id], false),
        IrOp::Reduce { op, input, .. } => match op {
            ReduceOp::Sum | ReduceOp::Mean => (Vec::new(), false),
            ReduceOp::Var => (vec![*input], false),
            ReduceOp::Max => (vec![*input, node_id], false),
        },
        IrOp::Embedding { indices, .. } => (vec![*indices], false),
        IrOp::Sdpa { q, k, v, .. } => {
            let mut saved = vec![*q];
            for &id in &[*k, *v, node_id] {
                if !saved.contains(&id) {
                    saved.push(id);
                }
            }
            (saved, true)
        }
        IrOp::CrossEntropy { logits, targets } => {
            let mut saved = vec![*logits];
            if !saved.contains(targets) {
                saved.push(*targets);
            }
            (saved, false)
        }
        IrOp::Conv1d { input, weight, .. }
        | IrOp::Conv2d { input, weight, .. }
        | IrOp::Conv3d { input, weight, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(weight) {
                saved.push(*weight);
            }
            (saved, false)
        }
        IrOp::MaxPool2d { .. } => (Vec::new(), true),
        IrOp::AvgPool2d { .. } | IrOp::AdaptiveAvgPool2d { .. } | IrOp::Pad { .. } => {
            (Vec::new(), false)
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            running_mean,
            running_var,
            training,
            ..
        } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        if !saved.contains(&w) {
                            saved.push(w);
                        }
                    }
                }
                if !*training {
                    if let Some(rm) = *running_mean {
                        if !saved.contains(&rm) {
                            saved.push(rm);
                        }
                    }
                    if let Some(rv) = *running_var {
                        if !saved.contains(&rv) {
                            saved.push(rv);
                        }
                    }
                }
            }
            (saved, false)
        }
        IrOp::GroupNorm { input, weight, .. } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        if !saved.contains(&w) {
                            saved.push(w);
                        }
                    }
                }
            }
            (saved, false)
        }
        IrOp::Clamp { input, .. } => (vec![*input], false),
        IrOp::Where { condition, .. } => (vec![*condition], false),
        IrOp::Gather { index, .. } | IrOp::IndexSelect { index, .. } => (vec![*index], false),
        IrOp::LeakyRelu { x, .. }
        | IrOp::Elu { x, .. }
        | IrOp::Selu { x }
        | IrOp::Mish { x }
        | IrOp::Hardswish { x }
        | IrOp::Hardsigmoid { x }
        | IrOp::Softplus { x, .. } => (vec![*x], false),
        IrOp::MseLoss { input, target } => {
            let mut saved = vec![*input];
            if !saved.contains(target) {
                saved.push(*target);
            }
            (saved, false)
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            let mut saved = vec![*input];
            if val_needs_grad[*input] && !saved.contains(target) {
                saved.push(*target);
            }
            (saved, false)
        }
        IrOp::KlDivLoss { input, target, .. } => {
            let mut saved = vec![*target];
            if val_needs_grad[*target] && !saved.contains(input) {
                saved.push(*input);
            }
            (saved, false)
        }
        IrOp::LogSoftmax { .. } => (vec![node_id], false),
        IrOp::LogSumExp { input, .. } | IrOp::Amax { input, .. } | IrOp::Amin { input, .. } => {
            (vec![*input, node_id], false)
        }
        IrOp::GridSample { input, grid, .. } => {
            let mut saved = vec![*input];
            if !saved.contains(grid) {
                saved.push(*grid);
            }
            (saved, false)
        }
        IrOp::Addcmul {
            tensor1, tensor2, ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*tensor2] {
                saved.push(*tensor1);
            }
            if val_needs_grad[*tensor1] && !saved.contains(tensor2) {
                saved.push(*tensor2);
            }
            (saved, false)
        }
        other => aot_wave14::required_saved_for_wave14_op(node_id, other, val_needs_grad)
            .unwrap_or_else(|| (Vec::new(), false)),
    }
}

/// Computes `(shape, dtype)` for an auxiliary forward buffer saved for backward.
fn aux_buffer_spec(node: &crate::ir::IrNode) -> (Shape, DType) {
    if let Some(spec) = aot_wave14::wave14_aux_buffer_spec(node) {
        return spec;
    }
    match &node.op {
        IrOp::Sdpa { .. } if node.shape.rank() == 4 => (
            Shape::new(&[
                node.shape.dims()[0],
                node.shape.dims()[1],
                node.shape.dims()[2],
            ]),
            DType::F32,
        ),
        IrOp::MaxPool2d { .. } => (node.shape.clone(), DType::I32),
        _ => (node.shape.clone(), node.dtype),
    }
}

#[inline]
fn unary_saves_output(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Exp
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Tanh
            | UnaryOp::Sigmoid
            | UnaryOp::Reciprocal
            | UnaryOp::Relu
    )
}

#[inline]
fn unary_saves_input(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Abs
            | UnaryOp::Log
            | UnaryOp::Silu
            | UnaryOp::Gelu
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Square
            | UnaryOp::Asin
            | UnaryOp::Acos
            | UnaryOp::Atan
            | UnaryOp::Sinh
            | UnaryOp::Cosh
            | UnaryOp::Erf
            | UnaryOp::Erfc
            | UnaryOp::Expm1
            | UnaryOp::Log1p
            | UnaryOp::Acosh
            | UnaryOp::Asinh
            | UnaryOp::Atanh
    )
}

#[inline]
fn binary_needs_a(op: BinaryOp, _need_a: bool, need_b: bool) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub => false,
        BinaryOp::Mul | BinaryOp::Div => need_b,
        BinaryOp::Maximum | BinaryOp::Minimum => true,
    }
}

#[inline]
fn binary_needs_b(op: BinaryOp, need_a: bool, need_b: bool) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub => false,
        BinaryOp::Mul => need_a,
        BinaryOp::Div => need_a || need_b,
        BinaryOp::Maximum | BinaryOp::Minimum => true,
    }
}

fn reduce_sum_axes(t: &Tensor, axes: &[usize]) -> FireResult<Tensor> {
    if axes.is_empty() {
        return Ok(t.clone());
    }
    let (out_shape, buf) = if axes.len() == 1 {
        t.with_view(|vt| fire_backend::run_reduce(ReduceOp::Sum, vt, axes[0], false))?
    } else {
        t.with_view(|vt| fire_backend::run_reduce_dims(ReduceOp::Sum, vt, axes, false))?
    };
    Ok(Tensor::from_storage_buffer(buf, out_shape, t.dtype()))
}

/// 100% device-native reverse-mode VJP for all 32 `UnaryOp` variants (zero CPU fallback on iGPU).
fn unary_backward(op: UnaryOp, grad_out: &Tensor, saved: Option<&Tensor>) -> FireResult<Tensor> {
    let req = || {
        saved.ok_or_else(|| {
            FireError::BackendError(format!("Missing saved tensor for {op:?} backward"))
        })
    };

    match op {
        UnaryOp::Neg => run_unary_op(UnaryOp::Neg, grad_out),
        UnaryOp::Exp => run_binary_op(BinaryOp::Mul, grad_out, req()?),
        UnaryOp::Log => run_binary_op(BinaryOp::Div, grad_out, req()?),
        UnaryOp::Sqrt => {
            let y = req()?;
            let two = scalar_const_like(2.0, y)?;
            let denom = run_binary_op(BinaryOp::Mul, y, &two)?;
            run_binary_op(BinaryOp::Div, grad_out, &denom)
        }
        UnaryOp::Rsqrt => {
            let y = req()?;
            let y2 = run_unary_op(UnaryOp::Square, y)?;
            let y3 = run_binary_op(BinaryOp::Mul, &y2, y)?;
            let neg_half = scalar_const_like(-0.5, y)?;
            let scaled = run_binary_op(BinaryOp::Mul, &y3, &neg_half)?;
            run_binary_op(BinaryOp::Mul, grad_out, &scaled)
        }
        UnaryOp::Tanh => {
            let y = req()?;
            let one = scalar_const_like(1.0, y)?;
            let y2 = run_unary_op(UnaryOp::Square, y)?;
            let deriv = run_binary_op(BinaryOp::Sub, &one, &y2)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Sigmoid => {
            let y = req()?;
            let one = scalar_const_like(1.0, y)?;
            let one_minus_y = run_binary_op(BinaryOp::Sub, &one, y)?;
            let deriv = run_binary_op(BinaryOp::Mul, y, &one_minus_y)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Silu => {
            let x = req()?;
            let s = run_unary_op(UnaryOp::Sigmoid, x)?;
            let one = scalar_const_like(1.0, x)?;
            let one_minus_s = run_binary_op(BinaryOp::Sub, &one, &s)?;
            let x_oms = run_binary_op(BinaryOp::Mul, x, &one_minus_s)?;
            let inner = run_binary_op(BinaryOp::Add, &one, &x_oms)?;
            let deriv = run_binary_op(BinaryOp::Mul, &s, &inner)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu => {
            // Exact device-native unary backward (handles F16 subnormals, ±Inf, and NaN with 0 host fallback).
            let x = req()?;
            let buf = with_tensor_views(&[grad_out, x], |vs| {
                fire_backend::run_unary_backward(op, vs[0], vs[1])
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                x.shape().clone(),
                x.dtype(),
            ))
        }
        UnaryOp::Sin => {
            let x = req()?;
            let c = run_unary_op(UnaryOp::Cos, x)?;
            run_binary_op(BinaryOp::Mul, grad_out, &c)
        }
        UnaryOp::Cos => {
            let x = req()?;
            let s = run_unary_op(UnaryOp::Sin, x)?;
            let prod = run_binary_op(BinaryOp::Mul, grad_out, &s)?;
            run_unary_op(UnaryOp::Neg, &prod)
        }
        UnaryOp::Square => {
            let x = req()?;
            let two = scalar_const_like(2.0, x)?;
            let two_x = run_binary_op(BinaryOp::Mul, &two, x)?;
            run_binary_op(BinaryOp::Mul, grad_out, &two_x)
        }
        UnaryOp::Reciprocal => {
            let y = req()?;
            let neg_y2 = run_unary_op(UnaryOp::Neg, &run_unary_op(UnaryOp::Square, y)?)?;
            run_binary_op(BinaryOp::Mul, grad_out, &neg_y2)
        }
        UnaryOp::Asin
        | UnaryOp::Acos
        | UnaryOp::Atan
        | UnaryOp::Sinh
        | UnaryOp::Cosh
        | UnaryOp::Erf
        | UnaryOp::Erfc
        | UnaryOp::Expm1
        | UnaryOp::Log1p
        | UnaryOp::Acosh
        | UnaryOp::Asinh
        | UnaryOp::Atanh => {
            let x = req()?;
            let buf = with_tensor_views(&[grad_out, x], |vs| {
                fire_backend::run_unary_backward_hp(op, vs[0], vs[1])
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                x.shape().clone(),
                x.dtype(),
            ))
        }
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => {
            Tensor::zeros(grad_out.dims(), grad_out.dtype(), grad_out.device())
        }
    }
}

/// 100% device-native reverse-mode VJP for all 6 `BinaryOp` variants with broadcast reduction.
#[allow(clippy::too_many_arguments)]
fn binary_backward(
    op: BinaryOp,
    grad_out: &Tensor,
    a: Option<&Tensor>,
    b: Option<&Tensor>,
    shape_a: &Shape,
    shape_b: &Shape,
    need_a: bool,
    need_b: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
    let req_a =
        || a.ok_or_else(|| FireError::BackendError(format!("Missing LHS for {op:?} backward")));
    let req_b =
        || b.ok_or_else(|| FireError::BackendError(format!("Missing RHS for {op:?} backward")));

    match op {
        BinaryOp::Add => {
            let ga = need_a
                .then(|| reduce_grad_to_shape(grad_out, shape_a))
                .transpose()?;
            let gb = need_b
                .then(|| reduce_grad_to_shape(grad_out, shape_b))
                .transpose()?;
            Ok((ga, gb))
        }
        BinaryOp::Sub => {
            let ga = need_a
                .then(|| reduce_grad_to_shape(grad_out, shape_a))
                .transpose()?;
            let gb = if need_b {
                let neg_g = run_unary_op(UnaryOp::Neg, grad_out)?;
                Some(reduce_grad_to_shape(&neg_g, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Mul => {
            let ga = if need_a {
                let raw = run_binary_op(BinaryOp::Mul, grad_out, req_b()?)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let raw = run_binary_op(BinaryOp::Mul, grad_out, req_a()?)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Div => {
            let ga = if need_a {
                let raw = run_binary_op(BinaryOp::Div, grad_out, req_b()?)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let ta = req_a()?;
                let tb = req_b()?;
                let tb_prom = if tb.dtype() == grad_out.dtype() {
                    tb.clone()
                } else {
                    tb.to_dtype(grad_out.dtype())?
                };
                let b_sq = run_unary_op(UnaryOp::Square, &tb_prom)?;
                let num = run_unary_op(UnaryOp::Neg, &run_binary_op(BinaryOp::Mul, grad_out, ta)?)?;
                let raw = run_binary_op(BinaryOp::Div, &num, &b_sq)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Maximum | BinaryOp::Minimum => {
            if !need_a && !need_b {
                return Ok((None, None));
            }
            let ta_raw = req_a()?;
            let tb_raw = req_b()?;
            let dt = grad_out.dtype();
            let ta = if ta_raw.dtype() == dt {
                ta_raw.clone()
            } else {
                ta_raw.to_dtype(dt)?
            };
            let tb = if tb_raw.dtype() == dt {
                tb_raw.clone()
            } else {
                tb_raw.to_dtype(dt)?
            };
            let zeros = scalar_const_like(0.0, grad_out)?;
            let half = scalar_const_like(0.5, grad_out)?;
            let half_g = run_binary_op(BinaryOp::Mul, grad_out, &half)?;
            let eq_ab = ta.eq_tensor(&tb)?;
            let tie_or_zero = Tensor::where_cond(&eq_ab, &half_g, &zeros)?;
            let ga = if need_a {
                let a_wins = if matches!(op, BinaryOp::Maximum) {
                    ta.gt_tensor(&tb)?
                } else {
                    ta.lt_tensor(&tb)?
                };
                let raw = Tensor::where_cond(&a_wins, grad_out, &tie_or_zero)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let b_wins = if matches!(op, BinaryOp::Maximum) {
                    ta.lt_tensor(&tb)?
                } else {
                    ta.gt_tensor(&tb)?
                };
                let raw = Tensor::where_cond(&b_wins, grad_out, &tie_or_zero)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
    }
}

/// 100% device-native reverse-mode VJP for general 1D..N-D broadcasting `matmul`.
fn matmul_backward(
    grad_out: &Tensor,
    a: Option<&Tensor>,
    b: Option<&Tensor>,
    shape_a: &Shape,
    shape_b: &Shape,
    need_a: bool,
    need_b: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
    let ra = shape_a.rank();
    let rb = shape_b.rank();
    let req_a = || {
        a.ok_or_else(|| FireError::BackendError("Missing LHS tensor for Matmul backward".into()))
    };
    let req_b = || {
        b.ok_or_else(|| FireError::BackendError("Missing RHS tensor for Matmul backward".into()))
    };

    match (ra, rb) {
        (1, 1) => {
            let ga = if need_a {
                Some(run_binary_op(BinaryOp::Mul, grad_out, req_b()?)?)
            } else {
                None
            };
            let gb = if need_b {
                Some(run_binary_op(BinaryOp::Mul, grad_out, req_a()?)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        (1, _) => {
            let g_unsq = grad_out.unsqueeze(-2)?;
            let ga = if need_a {
                let bt = req_b()?.transpose(-2, -1)?;
                let full = run_matmul_any(&g_unsq, &bt)?.squeeze_dim(-2)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let a_col = req_a()?.unsqueeze(-1)?;
                let full = run_matmul_any(&a_col, &g_unsq)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        (_, 1) => {
            let g_unsq = grad_out.unsqueeze(-1)?;
            let ga = if need_a {
                let b_row = req_b()?.unsqueeze(0)?;
                let full = run_matmul_any(&g_unsq, &b_row)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let at = req_a()?.transpose(-2, -1)?;
                let full = run_matmul_any(&at, &g_unsq)?.squeeze_dim(-1)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        _ => {
            let ga = if need_a {
                let bt = req_b()?.transpose(-2, -1)?;
                let full = run_matmul_any(grad_out, &bt)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let at = req_a()?.transpose(-2, -1)?;
                let full = run_matmul_any(&at, grad_out)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
    }
}

/// Resolves `usize` reduction axes into a sorted, deduplicated axis list.
///
/// An empty `dims` slice represents global reduction over all axes `0..in_shape.rank()`.
fn resolve_usize_reduce_dims(in_shape: &Shape, dims: &[usize], op: &str) -> FireResult<Vec<usize>> {
    let rank = in_shape.rank();
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }
    if rank == 0 {
        if dims.len() == 1 && dims[0] == 0 {
            return Ok(Vec::new());
        }
        return Err(FireError::InvalidArgument(format!(
            "{op}: reduction dims {dims:?} invalid for 0-D shape {in_shape}"
        )));
    }
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{op}: reduction dim {d} out of range for shape {in_shape}"
            )));
        }
        if resolved.contains(&d) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: duplicate reduction dim {d} for shape {in_shape}"
            )));
        }
        resolved.push(d);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

/// Device-native even tie-splitting reverse-mode VJP shared by `Reduce(Max)`, `Amax`, and `Amin`,
/// aligned with PyTorch 2.14.1 `value_selecting_reduction_backward` (`g_exp * mask / counts`).
fn extrema_reduce_backward(
    tx: &Tensor,
    ty: &Tensor,
    grad_out: &Tensor,
    in_shape: &Shape,
    is_global: bool,
    resolved: &[usize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
        return Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device());
    }
    if in_shape.rank() == 0 {
        return grad_out.reshape(&[]);
    }
    let g_restored = restore_reduced_shape(grad_out, in_shape, resolved, keepdim)?;
    let y_restored = restore_reduced_shape(ty, in_shape, resolved, keepdim)?;
    let mask = tx.eq_tensor(&y_restored)?.to_dtype(tx.dtype())?;
    let norm_dims: Vec<isize> = if is_global {
        Vec::new()
    } else {
        resolved
            .iter()
            .map(|&d| dim_usize_to_isize(d, "extrema_reduce_backward"))
            .collect::<FireResult<_>>()?
    };
    let counts = mask.sum_dims(&norm_dims, true)?;
    let g_exp = g_restored.expand(in_shape.dims())?;
    g_exp.mul(&mask)?.div(&counts)
}

/// Restores singleton dimensions of size `1` at every reduced axis when `keepdim == false`.
fn restore_reduced_shape(
    t: &Tensor,
    in_shape: &Shape,
    resolved_dims: &[usize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if keepdim {
        return Ok(t.clone());
    }
    let mut unsqueezed = Vec::with_capacity(in_shape.rank());
    for (axis, &sz) in in_shape.dims().iter().enumerate() {
        if resolved_dims.binary_search(&axis).is_ok() {
            unsqueezed.push(1);
        } else {
            unsqueezed.push(sz);
        }
    }
    t.reshape(&unsqueezed)
}

/// Reduces a broadcasted gradient tensor back to `target_shape` in a single native reduction call.
fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if grad.numel() == 0 {
        return Tensor::zeros(target_shape.dims(), grad.dtype(), grad.device());
    }
    let grad_rank = grad.rank();
    let target_dims = target_shape.dims();
    let target_rank = target_dims.len();
    if grad_rank < target_rank {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    if target_rank == 0 {
        let (out_shape, buf) =
            grad.with_view(|vg| fire_backend::run_reduce_dims(ReduceOp::Sum, vg, &[], false))?;
        return Ok(Tensor::from_storage_buffer(buf, out_shape, grad.dtype()));
    }

    let leading = grad_rank - target_rank;
    let mut reduce_axes: Vec<usize> = (0..leading).collect();
    for (i, &target_sz) in target_dims.iter().enumerate() {
        let cur_sz = grad.dims()[leading + i];
        if target_sz == 1 && cur_sz != 1 {
            reduce_axes.push(leading + i);
        } else if target_sz != cur_sz {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }

    let reduced = if reduce_axes.is_empty() {
        grad.clone()
    } else if reduce_axes.len() == 1 {
        let d = reduce_axes[0];
        let (out_shape, buf) =
            grad.with_view(|vg| fire_backend::run_reduce(ReduceOp::Sum, vg, d, false))?;
        Tensor::from_storage_buffer(buf, out_shape, grad.dtype())
    } else {
        let (out_shape, buf) = grad.with_view(|vg| {
            fire_backend::run_reduce_dims(ReduceOp::Sum, vg, &reduce_axes, false)
        })?;
        Tensor::from_storage_buffer(buf, out_shape, grad.dtype())
    };
    if reduced.shape() == target_shape {
        Ok(reduced)
    } else {
        reduced.reshape(target_dims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::CompiledGraph;
    use crate::ir::{GraphBuilder, SymDim};
    use crate::liveness::{plan_joint_memory, plan_memory};
    use crate::trace::{trace_fn, trace_fn_sym, TracedTensor};

    fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}]: got {g}, want {w}, diff {}",
                (g - w).abs()
            );
        }
    }

    #[test]
    fn compiled_joint_bwd_matches_eager_autograd_and_fuses_epilogue() {
        let x = Tensor::deterministic_sin(&[3, 4], 330.0, 0.7, Device::Cpu).unwrap();
        let w1 = Tensor::deterministic_sin(&[6, 4], 331.0, 0.5, Device::Cpu).unwrap();
        let b1 = Tensor::deterministic_sin(&[6], 332.0, 0.2, Device::Cpu).unwrap();
        let w2 = Tensor::deterministic_sin(&[5, 6], 333.0, 0.5, Device::Cpu).unwrap();
        let targets = Tensor::from_i32(&[1, 4, 2], &[3], Device::Cpu).unwrap();

        // Eager reference.
        let ex = x.with_requires_grad(true);
        let ew1 = w1.with_requires_grad(true);
        let eb1 = b1.with_requires_grad(true);
        let ew2 = w2.with_requires_grad(true);
        let eh = ex
            .matmul(&ew1.transpose(0, 1).unwrap())
            .unwrap()
            .add(&eb1)
            .unwrap()
            .silu()
            .unwrap();
        let elogits = eh.matmul(&ew2.transpose(0, 1).unwrap()).unwrap();
        let eloss = elogits.cross_entropy(&targets).unwrap();
        eloss.backward().unwrap();

        // Traced + AOT compiled training graph.
        let ir = trace_fn(&[&x, &w1, &b1, &w2, &targets], |ins| {
            let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
            let logits = h.linear(&ins[3], None)?;
            let loss = logits.cross_entropy(&ins[4])?;
            Ok(vec![loss])
        })
        .unwrap();

        let compiled = compile_training_graph(ir, vec![0, 1, 2, 3]).unwrap();
        let rep = compiled.report();
        assert!(
            rep.fused_ops >= 1,
            "expected MatmulEpilogue fusion: {rep:?}"
        );
        assert!(rep.bwd_nodes >= 4, "expected lowered bwd nodes: {rep:?}");
        assert!(rep.peak_planned_bytes <= rep.naive_bytes);

        let (loss, grads, _) = compiled.run_step(&[&x, &w1, &b1, &w2, &targets]).unwrap();
        assert_eq!(grads.len(), 5);
        assert!(grads[4].is_none());

        assert_close(
            "loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "grad_x",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "grad_w1",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew1.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "grad_b1",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &eb1.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "grad_w2",
            &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew2.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
    }

    #[test]
    fn symbolic_dynamic_rebind_and_multi_output_liveness() {
        let x_ex = Tensor::deterministic_sin(&[2, 4], 1.0, 0.5, Device::Cpu).unwrap();
        let w = Tensor::deterministic_sin(&[6, 4], 2.0, 0.5, Device::Cpu).unwrap();
        let b = Tensor::deterministic_sin(&[6], 3.0, 0.2, Device::Cpu).unwrap();

        let sym_b = vec![SymDim::Symbolic("B".into()), SymDim::Static(4)];
        let ir = trace_fn_sym(&[(&x_ex, Some(&sym_b)), (&w, None), (&b, None)], |ins| {
            let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
            let s = h.sum_dims(&[-1], false)?;
            Ok(vec![h, s])
        })
        .unwrap();

        let plan = plan_memory(&ir);
        assert!(plan.stats.num_allocated_slots <= plan.stats.num_ssa_intermediates);
        let joint = plan_joint_memory(&ir, &[ir.output()], 2);
        assert!(joint.planned_peak_bytes <= joint.unplanned_bytes);

        let compiled = CompiledGraph::compile(ir, Device::Cpu).unwrap();
        assert!(compiled.report().fused_groups >= 1);

        // Rebind B from 2 -> 5 without recompiling.
        let x_b5 = Tensor::deterministic_sin(&[5, 4], 4.0, 0.5, Device::Cpu).unwrap();
        let outs = compiled.run_dynamic(&[&x_b5, &w, &b]).unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].dims(), &[5, 6]);
        assert_eq!(outs[1].dims(), &[5]);

        let expected_h = x_b5
            .matmul(&w.transpose(0, 1).unwrap())
            .unwrap()
            .add(&b)
            .unwrap()
            .silu()
            .unwrap();
        let expected_s = expected_h.sum_dim(-1, false).unwrap();
        assert_close(
            "dynamic_h",
            &outs[0].to_f32_vec().unwrap(),
            &expected_h.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "dynamic_s",
            &outs[1].to_f32_vec().unwrap(),
            &expected_s.to_f32_vec().unwrap(),
            1e-5,
        );

        // Static dimension mismatch (4 -> 5) must be rejected.
        let bad_x = Tensor::zeros(&[5, 5], DType::F32, Device::Cpu).unwrap();
        assert_eq!(
            compiled
                .run_dynamic(&[&bad_x, &w, &b])
                .unwrap_err()
                .error_code(),
            "SHAPE_MISMATCH"
        );
    }

    #[test]
    fn fused_chain_norm_and_embedding_aot_backward_parity() {
        let w_emb = Tensor::deterministic_sin(&[8, 4], 10.0, 0.5, Device::Cpu).unwrap();
        let idx = Tensor::from_i32(&[1, 3, 1], &[3], Device::Cpu).unwrap();
        let scale = Tensor::deterministic_sin(&[3, 4], 11.0, 0.6, Device::Cpu).unwrap();
        let ln_w = Tensor::deterministic_sin(&[4], 12.0, 0.8, Device::Cpu).unwrap();
        let ln_b = Tensor::deterministic_sin(&[4], 13.0, 0.2, Device::Cpu).unwrap();

        let ew = w_emb.with_requires_grad(true);
        let es = scale.with_requires_grad(true);
        let elnw = ln_w.with_requires_grad(true);
        let elnb = ln_b.with_requires_grad(true);

        let e_out = ew
            .embedding(&idx)
            .unwrap()
            .mul(&es)
            .unwrap()
            .gelu()
            .unwrap()
            .layer_norm(&elnw, &elnb, 1e-5)
            .unwrap()
            .softmax(-1)
            .unwrap()
            .mul(&es)
            .unwrap()
            .sum_dim(0, false)
            .unwrap()
            .sum_dim(0, false)
            .unwrap();
        e_out.backward().unwrap();

        let ir = trace_fn(&[&w_emb, &idx, &scale, &ln_w, &ln_b], |ins| {
            let e = ins[0].embedding(&ins[1])?;
            let h = e.mul(&ins[2])?.gelu()?;
            let n = h.layer_norm(&ins[3], &ins[4], 1e-5)?;
            let p = n.softmax(-1)?.mul(&ins[2])?;
            let loss = p.sum_dims(&[], false)?;
            Ok(vec![loss])
        })
        .unwrap();

        let compiled = compile_training_graph(ir, vec![0, 2, 3, 4]).unwrap();
        assert!(compiled.report().fused_ops >= 1);
        let (loss, grads, _) = compiled
            .run_step(&[&w_emb, &idx, &scale, &ln_w, &ln_b])
            .unwrap();

        assert_close(
            "loss",
            &[loss.item_f32().unwrap()],
            &[e_out.item_f32().unwrap()],
            1e-4,
        );
        assert_close(
            "grad_emb",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "grad_scale",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &es.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "grad_ln_w",
            &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &elnw.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "grad_ln_b",
            &grads[4].as_ref().unwrap().to_f32_vec().unwrap(),
            &elnb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // Verify GraphBuilder direct construction backward-compatibility (`build` alias).
        let mut gb = GraphBuilder::new();
        let gx = gb.input(Shape::new(&[2, 4]), DType::F32);
        let gy = gb.unary(UnaryOp::Relu, gx);
        let built = gb.build(gy).unwrap();
        assert_eq!(built.outputs(), &[gy]);
    }

    #[allow(clippy::too_many_arguments)]
    fn eager_batch_norm2d(
        x: &Tensor,
        w: Option<&Tensor>,
        b: Option<&Tensor>,
        rm: Option<&Tensor>,
        rv: Option<&Tensor>,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Tensor {
        let (n, c, h, wd) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
        let m = n * h * wd;
        let eps_t = Tensor::full(&[1], eps, x.device()).unwrap();
        let (mean_4d, invstd_4d) = if training {
            let x_ch = x.permute(&[1, 0, 2, 3]).unwrap().reshape(&[c, m]).unwrap();
            let mean_c = x_ch.mean_dim(1, false).unwrap();
            let centered = x_ch.sub(&mean_c.unsqueeze(1).unwrap()).unwrap();
            let var_c = centered.mul(&centered).unwrap().mean_dim(1, false).unwrap();
            no_grad(|| {
                let mom = Tensor::full(&[1], momentum, x.device()).unwrap();
                let keep = Tensor::full(&[1], 1.0 - momentum, x.device()).unwrap();
                if let Some(rm_t) = rm {
                    let next = rm_t
                        .detach()
                        .mul(&keep)
                        .unwrap()
                        .add(&mean_c.detach().mul(&mom).unwrap())
                        .unwrap();
                    rm_t.copy_(&next).unwrap();
                }
                if let Some(rv_t) = rv {
                    let bessel = Tensor::full(&[1], m as f32 / (m - 1) as f32, x.device()).unwrap();
                    let unb = var_c.detach().mul(&bessel).unwrap();
                    let next = rv_t
                        .detach()
                        .mul(&keep)
                        .unwrap()
                        .add(&unb.mul(&mom).unwrap())
                        .unwrap();
                    rv_t.copy_(&next).unwrap();
                }
            });
            let invstd_c = var_c.add(&eps_t).unwrap().rsqrt().unwrap();
            (
                mean_c.reshape(&[1, c, 1, 1]).unwrap(),
                invstd_c.reshape(&[1, c, 1, 1]).unwrap(),
            )
        } else {
            let rm_t = rm.unwrap().detach();
            let rv_t = rv.unwrap().detach();
            (
                rm_t.reshape(&[1, c, 1, 1]).unwrap(),
                rv_t.add(&eps_t)
                    .unwrap()
                    .rsqrt()
                    .unwrap()
                    .reshape(&[1, c, 1, 1])
                    .unwrap(),
            )
        };
        let mut out = x.sub(&mean_4d).unwrap().mul(&invstd_4d).unwrap();
        if let Some(wt) = w {
            out = out.mul(&wt.reshape(&[1, c, 1, 1]).unwrap()).unwrap();
        }
        if let Some(bi) = b {
            out = out.add(&bi.reshape(&[1, c, 1, 1]).unwrap()).unwrap();
        }
        out
    }

    fn eager_leaky_relu(x: &Tensor, negative_slope: f64) -> Tensor {
        let pos = x.gt_scalar(0.0).unwrap();
        let slope = Tensor::full_with_dtype(&[1], negative_slope, x.dtype(), x.device()).unwrap();
        let neg_part = x.mul(&slope).unwrap();
        Tensor::where_cond(&pos, x, &neg_part).unwrap()
    }

    fn eager_softplus(x: &Tensor, beta: f64, threshold: f64) -> Tensor {
        let beta_t = Tensor::full_with_dtype(&[1], beta, x.dtype(), x.device()).unwrap();
        let bx = x.mul(&beta_t).unwrap();
        let above = bx.gt_scalar(threshold).unwrap();
        let zero = Tensor::full_with_dtype(&[1], 0.0, x.dtype(), x.device()).unwrap();
        let safe_bx = Tensor::where_cond(&above, &zero, &bx).unwrap();
        let sp = safe_bx
            .exp()
            .unwrap()
            .log1p()
            .unwrap()
            .div(&beta_t)
            .unwrap();
        Tensor::where_cond(&above, x, &sp).unwrap()
    }

    fn eager_pad_reflect_2d(x: &Tensor, pad: &[isize]) -> Tensor {
        let rank = x.rank();
        let l_pad = pad.len() / 2;
        let mut cur = x.clone();
        for k in 0..l_pad {
            let left = pad[2 * k];
            let right = pad[2 * k + 1];
            if left == 0 && right == 0 {
                continue;
            }
            let axis = rank - 1 - k;
            let idxs =
                build_pad_axis_indices(cur.dims()[axis], left, right, IrPadMode::Reflect).unwrap();
            let idx_t = Tensor::from_i32(&idxs, &[idxs.len()], cur.device()).unwrap();
            cur = cur.index_select(axis as isize, &idx_t).unwrap();
        }
        cur
    }

    fn eager_mse_loss(input: &Tensor, target: &Tensor) -> Tensor {
        let diff = input.sub(target).unwrap();
        diff.square().unwrap().mean_dims(&[], false).unwrap()
    }

    #[test]
    fn cnn_conv2d_bn_leaky_relu_maxpool_clamp_mse_fwd_and_bwd_parity() {
        let x = Tensor::deterministic_sin(&[2, 3, 6, 6], 101.0, 0.8, Device::Cpu).unwrap();
        let w = Tensor::deterministic_sin(&[4, 3, 3, 3], 102.0, 0.4, Device::Cpu).unwrap();
        let b = Tensor::deterministic_sin(&[4], 103.0, 0.2, Device::Cpu).unwrap();
        let bn_w = Tensor::deterministic_sin(&[4], 104.0, 0.5, Device::Cpu)
            .unwrap()
            .add(&Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap())
            .unwrap();
        let bn_b = Tensor::deterministic_sin(&[4], 105.0, 0.2, Device::Cpu).unwrap();
        let target = Tensor::deterministic_sin(&[2, 4, 3, 3], 106.0, 0.5, Device::Cpu).unwrap();

        let rm_eager = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
        let rv_eager = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
        let rm_fwd = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
        let rv_fwd = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
        let rm_train = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
        let rv_train = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();

        // Eager forward + backward reference.
        let ex = x.with_requires_grad(true);
        let ew = w.with_requires_grad(true);
        let eb = b.with_requires_grad(true);
        let ebn_w = bn_w.with_requires_grad(true);
        let ebn_b = bn_b.with_requires_grad(true);

        let ec = ex
            .conv2d(&ew, Some(&eb), [1, 1], [1, 1], [1, 1], 1)
            .unwrap();
        let ebn = eager_batch_norm2d(
            &ec,
            Some(&ebn_w),
            Some(&ebn_b),
            Some(&rm_eager),
            Some(&rv_eager),
            true,
            0.1,
            1e-5,
        );
        let eact = eager_leaky_relu(&ebn, 0.2);
        let (epool, _) = eact.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
        let eclamped = epool.clamp(Some(-1.25), Some(1.25)).unwrap();
        let eloss = eager_mse_loss(&eclamped, &target);
        eloss.backward().unwrap();

        // Traced IR graph.
        let ir = trace_fn(
            &[&x, &w, &b, &bn_w, &bn_b, &rm_train, &rv_train, &target],
            |ins| {
                let c = ins[0].conv2d(&ins[1], Some(&ins[2]), [1, 1], [1, 1], [1, 1], 1)?;
                let bn = c.batch_norm2d(
                    Some(&ins[3]),
                    Some(&ins[4]),
                    Some(&ins[5]),
                    Some(&ins[6]),
                    true,
                    0.1,
                    1e-5,
                )?;
                let act = bn.leaky_relu(0.2)?;
                let pool = act.max_pool2d([2, 2], [2, 2], [0, 0])?;
                let clamped = pool.clamp(Some(-1.25), Some(1.25))?;
                let loss = clamped.mse_loss(&ins[7])?;
                Ok(vec![loss])
            },
        )
        .unwrap();

        // 1. CompiledGraph forward parity + liveness stats.
        let compiled_fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
        assert!(
            compiled_fwd.report().memory_plan.planned_peak_bytes
                < compiled_fwd.report().memory_plan.unplanned_bytes
        );
        let fwd_loss = compiled_fwd
            .run(&[&x, &w, &b, &bn_w, &bn_b, &rm_fwd, &rv_fwd, &target])
            .unwrap();
        assert_close(
            "cnn_fwd_loss",
            &[fwd_loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );

        // 2. CompiledTrainingGraph forward + backward parity.
        let compiled_train = compile_training_graph(ir, vec![0, 1, 2, 3, 4]).unwrap();
        assert!(compiled_train.report().bwd_nodes >= 6);
        assert!(compiled_train.report().peak_planned_bytes <= compiled_train.report().naive_bytes);
        let (loss, grads, _) = compiled_train
            .run_step(&[&x, &w, &b, &bn_w, &bn_b, &rm_train, &rv_train, &target])
            .unwrap();
        assert!(grads[5].is_none());
        assert!(grads[6].is_none());
        assert!(grads[7].is_none());

        assert_close(
            "cnn_train_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "cnn_running_mean",
            &rm_train.to_f32_vec().unwrap(),
            &rm_eager.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "cnn_running_var",
            &rv_train.to_f32_vec().unwrap(),
            &rv_eager.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "cnn_grad_x",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "cnn_grad_w",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "cnn_grad_b",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &eb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "cnn_grad_bn_w",
            &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebn_w.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "cnn_grad_bn_b",
            &grads[4].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebn_b.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // 3. BatchNorm2d eval mode (`training=false`) forward + backward parity.
        let ex_ev = x.with_requires_grad(true);
        let ew_ev = w.with_requires_grad(true);
        let ebn_w_ev = bn_w.with_requires_grad(true);
        let ebn_b_ev = bn_b.with_requires_grad(true);
        let ec_ev = ex_ev
            .conv2d(&ew_ev, None, [1, 1], [1, 1], [1, 1], 1)
            .unwrap();
        let ebn_ev = eager_batch_norm2d(
            &ec_ev,
            Some(&ebn_w_ev),
            Some(&ebn_b_ev),
            Some(&rm_eager),
            Some(&rv_eager),
            false,
            0.1,
            1e-5,
        );
        let eloss_ev = ebn_ev.mean_dims(&[], false).unwrap();
        eloss_ev.backward().unwrap();

        let ir_ev = trace_fn(&[&x, &w, &bn_w, &bn_b, &rm_eager, &rv_eager], |ins| {
            let c = ins[0].conv2d(&ins[1], None, [1, 1], [1, 1], [1, 1], 1)?;
            let bn = c.batch_norm2d(
                Some(&ins[2]),
                Some(&ins[3]),
                Some(&ins[4]),
                Some(&ins[5]),
                false,
                0.1,
                1e-5,
            )?;
            Ok(vec![bn.mean_dims(&[], false)?])
        })
        .unwrap();
        let compiled_ev = compile_training_graph(ir_ev, vec![0, 1, 2, 3]).unwrap();
        let (loss_ev, grads_ev, _) = compiled_ev
            .run_step(&[&x, &w, &bn_w, &bn_b, &rm_eager, &rv_eager])
            .unwrap();
        assert_close(
            "bn_eval_loss",
            &[loss_ev.item_f32().unwrap()],
            &[eloss_ev.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "bn_eval_grad_x",
            &grads_ev[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex_ev.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "bn_eval_grad_bn_w",
            &grads_ev[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebn_w_ev.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "bn_eval_grad_bn_b",
            &grads_ev[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebn_b_ev.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
    }

    #[test]
    fn pad_reflect_where_index_select_softplus_fwd_and_bwd_parity() {
        let x = Tensor::deterministic_sin(&[2, 4, 4], 201.0, 1.2, Device::Cpu).unwrap();
        let alt = Tensor::deterministic_sin(&[2, 6, 6], 202.0, 0.9, Device::Cpu).unwrap();
        let cond = alt.gt_scalar(0.0).unwrap();
        let idx = Tensor::from_i32(&[0, 2, 5, 2], &[4], Device::Cpu).unwrap();

        // Eager reference.
        let ex = x.with_requires_grad(true);
        let ealt = alt.with_requires_grad(true);
        let epadded = eager_pad_reflect_2d(&ex, &[1, 1, 1, 1]);
        let ewhere = Tensor::where_cond(&cond, &epadded, &ealt).unwrap();
        let esel = ewhere.index_select(1, &idx).unwrap();
        let esp = eager_softplus(&esel, 1.5, 20.0);
        let eloss = esp.mean_dims(&[], false).unwrap();
        eloss.backward().unwrap();

        // Traced + CompiledGraph + CompiledTrainingGraph.
        let ir = trace_fn(&[&x, &alt, &cond, &idx], |ins| {
            let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
            let w = ins[2].where_cond(&p, &ins[1])?;
            let s = w.index_select(1, &ins[3])?;
            let sp = s.softplus(1.5, 20.0)?;
            Ok(vec![sp.mean_dims(&[], false)?])
        })
        .unwrap();

        let compiled_fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
        let fwd_out = compiled_fwd.run(&[&x, &alt, &cond, &idx]).unwrap();
        assert_close(
            "pad_where_sel_sp_fwd",
            &[fwd_out.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );

        let compiled_train = compile_training_graph(ir, vec![0, 1]).unwrap();
        let (loss, grads, _) = compiled_train.run_step(&[&x, &alt, &cond, &idx]).unwrap();
        assert!(grads[2].is_none());
        assert!(grads[3].is_none());

        assert_close(
            "pad_where_sel_sp_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "pad_where_sel_sp_grad_x",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "pad_where_sel_sp_grad_alt",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ealt.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
    }

    #[test]
    fn symbolic_batch_resizing_for_cnn_and_pad_where_index_select_softplus() {
        // 1. Symbolic CNN (`B` traced at 2, executed dynamically at B=4).
        let x2 = Tensor::deterministic_sin(&[2, 3, 6, 6], 301.0, 0.7, Device::Cpu).unwrap();
        let w = Tensor::deterministic_sin(&[4, 3, 3, 3], 302.0, 0.4, Device::Cpu).unwrap();
        let b = Tensor::deterministic_sin(&[4], 303.0, 0.2, Device::Cpu).unwrap();
        let bn_w = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
        let bn_b = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
        let t2 = Tensor::deterministic_sin(&[2, 4, 3, 3], 304.0, 0.5, Device::Cpu).unwrap();

        let sym_x = vec![
            SymDim::Symbolic("B".into()),
            SymDim::Static(3),
            SymDim::Static(6),
            SymDim::Static(6),
        ];
        let sym_t = vec![
            SymDim::Symbolic("B".into()),
            SymDim::Static(4),
            SymDim::Static(3),
            SymDim::Static(3),
        ];

        let cnn_ir = trace_fn_sym(
            &[
                (&x2, Some(&sym_x)),
                (&w, None),
                (&b, None),
                (&bn_w, None),
                (&bn_b, None),
                (&t2, Some(&sym_t)),
            ],
            |ins| {
                let c = ins[0].conv2d(&ins[1], Some(&ins[2]), [1, 1], [1, 1], [1, 1], 1)?;
                let bn =
                    c.batch_norm2d(Some(&ins[3]), Some(&ins[4]), None, None, true, 0.1, 1e-5)?;
                let act = bn.leaky_relu(0.1)?;
                let pool = act.max_pool2d([2, 2], [2, 2], [0, 0])?;
                let cl = pool.clamp(Some(-1.0), Some(1.0))?;
                Ok(vec![cl.mse_loss(&ins[5])?])
            },
        )
        .unwrap();

        let compiled_cnn_fwd = CompiledGraph::compile(cnn_ir.clone(), Device::Cpu).unwrap();
        let compiled_cnn_train = compile_training_graph(cnn_ir, vec![0, 1, 2, 3, 4]).unwrap();

        // Resize batch B: 2 -> 4 without recompiling.
        let x4 = Tensor::deterministic_sin(&[4, 3, 6, 6], 311.0, 0.7, Device::Cpu).unwrap();
        let t4 = Tensor::deterministic_sin(&[4, 4, 3, 3], 312.0, 0.5, Device::Cpu).unwrap();

        let ex4 = x4.with_requires_grad(true);
        let ew = w.with_requires_grad(true);
        let eb = b.with_requires_grad(true);
        let ebn_w = bn_w.with_requires_grad(true);
        let ebn_b = bn_b.with_requires_grad(true);
        let ec = ex4
            .conv2d(&ew, Some(&eb), [1, 1], [1, 1], [1, 1], 1)
            .unwrap();
        let ebn = eager_batch_norm2d(&ec, Some(&ebn_w), Some(&ebn_b), None, None, true, 0.1, 1e-5);
        let (epool, _) = eager_leaky_relu(&ebn, 0.1)
            .max_pool2d([2, 2], [2, 2], [0, 0])
            .unwrap();
        let eloss = eager_mse_loss(&epool.clamp(Some(-1.0), Some(1.0)).unwrap(), &t4);
        eloss.backward().unwrap();

        let dyn_outs = compiled_cnn_fwd
            .run_dynamic(&[&x4, &w, &b, &bn_w, &bn_b, &t4])
            .unwrap();
        assert_close(
            "sym_cnn_fwd",
            &[dyn_outs[0].item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );

        let (loss4, grads4, _) = compiled_cnn_train
            .run_step(&[&x4, &w, &b, &bn_w, &bn_b, &t4])
            .unwrap();
        assert_close(
            "sym_cnn_loss",
            &[loss4.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "sym_cnn_grad_x4",
            &grads4[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex4.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "sym_cnn_grad_w",
            &grads4[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // 2. Symbolic `Pad(Reflect) -> Where -> IndexSelect -> Softplus` resized B: 2 -> 5.
        let px2 = Tensor::deterministic_sin(&[2, 4, 4], 320.0, 1.0, Device::Cpu).unwrap();
        let palt2 = Tensor::deterministic_sin(&[2, 6, 6], 321.0, 1.0, Device::Cpu).unwrap();
        let pcond2 = palt2.gt_scalar(0.0).unwrap();
        let pidx = Tensor::from_i32(&[1, 4, 2], &[3], Device::Cpu).unwrap();
        let sym_px = vec![
            SymDim::Symbolic("B".into()),
            SymDim::Static(4),
            SymDim::Static(4),
        ];
        let sym_pa = vec![
            SymDim::Symbolic("B".into()),
            SymDim::Static(6),
            SymDim::Static(6),
        ];

        let pad_ir = trace_fn_sym(
            &[
                (&px2, Some(&sym_px)),
                (&palt2, Some(&sym_pa)),
                (&pcond2, Some(&sym_pa)),
                (&pidx, None),
            ],
            |ins| {
                let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
                let wh = ins[2].where_cond(&p, &ins[1])?;
                let sel = wh.index_select(1, &ins[3])?;
                Ok(vec![sel.softplus(1.0, 20.0)?.mean_dims(&[], false)?])
            },
        )
        .unwrap();

        let compiled_pad_fwd = CompiledGraph::compile(pad_ir.clone(), Device::Cpu).unwrap();
        let compiled_pad_train = compile_training_graph(pad_ir, vec![0, 1]).unwrap();

        let px5 = Tensor::deterministic_sin(&[5, 4, 4], 330.0, 1.0, Device::Cpu).unwrap();
        let palt5 = Tensor::deterministic_sin(&[5, 6, 6], 331.0, 1.0, Device::Cpu).unwrap();
        let pcond5 = palt5.gt_scalar(0.0).unwrap();

        let epx5 = px5.with_requires_grad(true);
        let epalt5 = palt5.with_requires_grad(true);
        let ep_loss = eager_softplus(
            &Tensor::where_cond(
                &pcond5,
                &eager_pad_reflect_2d(&epx5, &[1, 1, 1, 1]),
                &epalt5,
            )
            .unwrap()
            .index_select(1, &pidx)
            .unwrap(),
            1.0,
            20.0,
        )
        .mean_dims(&[], false)
        .unwrap();
        ep_loss.backward().unwrap();

        let dyn_pad = compiled_pad_fwd
            .run_dynamic(&[&px5, &palt5, &pcond5, &pidx])
            .unwrap();
        assert_close(
            "sym_pad_fwd",
            &[dyn_pad[0].item_f32().unwrap()],
            &[ep_loss.item_f32().unwrap()],
            1e-5,
        );
        let (ploss5, pgrads5, _) = compiled_pad_train
            .run_step(&[&px5, &palt5, &pcond5, &pidx])
            .unwrap();
        assert_close(
            "sym_pad_loss",
            &[ploss5.item_f32().unwrap()],
            &[ep_loss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "sym_pad_grad_x5",
            &pgrads5[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &epx5.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "sym_pad_grad_alt5",
            &pgrads5[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &epalt5.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
    }

    #[test]
    fn conv1d_avg_adaptive_pool_group_norm_pad_modes_and_gather_parity() {
        // 1. Conv1d (groups=2, dilation=2) + GroupNorm + Gather.
        let x1 = Tensor::deterministic_sin(&[2, 4, 10], 401.0, 0.7, Device::Cpu).unwrap();
        let w1 = Tensor::deterministic_sin(&[6, 2, 3], 402.0, 0.4, Device::Cpu).unwrap();
        let b1 = Tensor::deterministic_sin(&[6], 403.0, 0.2, Device::Cpu).unwrap();
        let gn_w = Tensor::deterministic_sin(&[6], 404.0, 0.5, Device::Cpu)
            .unwrap()
            .add(&Tensor::ones(&[6], DType::F32, Device::Cpu).unwrap())
            .unwrap();
        let gn_b = Tensor::deterministic_sin(&[6], 405.0, 0.2, Device::Cpu).unwrap();
        let g_idx = Tensor::from_i32(
            &[
                0, 2, 1, 3, 2, 0, 1, 2, 0, 3, 1, 0, 2, 1, 3, 0, 1, 2, 0, 1, 3, 2, 0, 1,
            ],
            &[2, 6, 2],
            Device::Cpu,
        )
        .unwrap();

        let ex1 = x1.with_requires_grad(true);
        let ew1 = w1.with_requires_grad(true);
        let eb1 = b1.with_requires_grad(true);
        let egn_w = gn_w.with_requires_grad(true);
        let egn_b = gn_b.with_requires_grad(true);
        let ec1 = ex1.conv1d(&ew1, Some(&eb1), 2, 1, 2, 2).unwrap();
        // Eager GroupNorm (2 groups over 6 channels).
        let (n, c, l) = (ec1.dims()[0], ec1.dims()[1], ec1.dims()[2]);
        let g_t = ec1.reshape(&[n, 2, (c / 2) * l]).unwrap();
        let gm = g_t.mean_dim(2, true).unwrap();
        let gc = g_t.sub(&gm).unwrap();
        let gv = gc.mul(&gc).unwrap().mean_dim(2, true).unwrap();
        let eps_t = Tensor::full(&[1], 1e-5, Device::Cpu).unwrap();
        let egn = gc
            .mul(&gv.add(&eps_t).unwrap().rsqrt().unwrap())
            .unwrap()
            .reshape(&[n, c, l])
            .unwrap()
            .mul(&egn_w.reshape(&[1, c, 1]).unwrap())
            .unwrap()
            .add(&egn_b.reshape(&[1, c, 1]).unwrap())
            .unwrap();
        let egath = egn.gather(2, &g_idx).unwrap();
        let eloss1 = egath.sum_dims(&[], false).unwrap();
        eloss1.backward().unwrap();

        let ir1 = trace_fn(&[&x1, &w1, &b1, &gn_w, &gn_b, &g_idx], |ins| {
            let c = ins[0].conv1d(&ins[1], Some(&ins[2]), 2, 1, 2, 2)?;
            let gn = c.group_norm(2, Some(&ins[3]), Some(&ins[4]), 1e-5)?;
            let g = gn.gather(2, &ins[5])?;
            Ok(vec![g.sum_dims(&[], false)?])
        })
        .unwrap();
        let compiled1 = compile_training_graph(ir1, vec![0, 1, 2, 3, 4]).unwrap();
        let (loss1, grads1, _) = compiled1
            .run_step(&[&x1, &w1, &b1, &gn_w, &gn_b, &g_idx])
            .unwrap();
        assert_close(
            "conv1d_gn_gather_loss",
            &[loss1.item_f32().unwrap()],
            &[eloss1.item_f32().unwrap()],
            1e-4,
        );
        assert_close(
            "conv1d_grad_x",
            &grads1[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "conv1d_grad_w",
            &grads1[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ew1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "conv1d_grad_b",
            &grads1[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &eb1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gn_grad_w",
            &grads1[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &egn_w.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gn_grad_b",
            &grads1[4].as_ref().unwrap().to_f32_vec().unwrap(),
            &egn_b.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // 2. AvgPool2d + AdaptiveAvgPool2d (non-divisible [5,5] -> [2,3] + global [1,1]) + Pad (Constant/Replicate/Circular).
        let x2 = Tensor::deterministic_sin(&[2, 2, 5, 5], 410.0, 0.8, Device::Cpu).unwrap();
        let wt2 = Tensor::deterministic_sin(&[2, 2, 2, 3], 411.0, 0.6, Device::Cpu).unwrap();

        let ir_adapt = trace_fn(&[&x2, &wt2], |ins| {
            let p1 = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Replicate, 0.0)?;
            let p2 = p1.pad_with_mode(&[-1, -1, -1, -1], IrPadMode::Constant, 0.0)?;
            let p3 = p2.pad_with_mode(&[1, 0, 0, 1], IrPadMode::Circular, 0.0)?;
            let ap = p3.avg_pool2d([2, 2], [1, 1], [0, 0])?;
            let ad = ap.adaptive_avg_pool2d([2, 3])?;
            let weighted = ad.mul(&ins[1])?;
            let gpool = weighted.adaptive_avg_pool2d([1, 1])?;
            Ok(vec![gpool.sum_dims(&[], false)?])
        })
        .unwrap();
        let compiled_adapt = compile_training_graph(ir_adapt.clone(), vec![0]).unwrap();
        let (loss_a, grads_a, _) = compiled_adapt.run_step(&[&x2, &wt2]).unwrap();
        let gx_a = grads_a[0].as_ref().unwrap().to_f32_vec().unwrap();

        // Finite-difference check against compiled forward graph (f64-like precision at eps=1e-3).
        let compiled_adapt_fwd = CompiledGraph::compile(ir_adapt, Device::Cpu).unwrap();
        let fwd_base = compiled_adapt_fwd
            .run(&[&x2, &wt2])
            .unwrap()
            .item_f32()
            .unwrap();
        assert_close(
            "adapt_loss_fwd_match",
            &[loss_a.item_f32().unwrap()],
            &[fwd_base],
            1e-5,
        );
        let x2_data = x2.to_f32_vec().unwrap();
        let eps = 1e-3_f32;
        for idx_i in [0usize, 7, 19, 31, 49] {
            let mut plus = x2_data.clone();
            let mut minus = x2_data.clone();
            plus[idx_i] += eps;
            minus[idx_i] -= eps;
            let tp = Tensor::from_f32(&plus, x2.dims(), Device::Cpu).unwrap();
            let tm = Tensor::from_f32(&minus, x2.dims(), Device::Cpu).unwrap();
            let lp = compiled_adapt_fwd
                .run(&[&tp, &wt2])
                .unwrap()
                .item_f32()
                .unwrap();
            let lm = compiled_adapt_fwd
                .run(&[&tm, &wt2])
                .unwrap()
                .item_f32()
                .unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (gx_a[idx_i] - fd).abs() < 2e-3,
                "finite-diff mismatch at idx {idx_i}: aot={}, fd={fd}",
                gx_a[idx_i]
            );
        }
    }

    #[test]
    fn extended_activations_losses_fusion_remapping_and_meta_parity() {
        let x = Tensor::from_f32(&[-4.0, -1.5, -0.2, 0.3, 1.8, 4.2], &[2, 3], Device::Cpu).unwrap();
        let w = Tensor::deterministic_sin(&[2, 3], 501.0, 0.7, Device::Cpu).unwrap();

        // Verify all 7 extended activations via finite-diff on AOT gradients.
        type ActBuilder = fn(&TracedTensor) -> FireResult<TracedTensor>;
        let cases: &[(&str, ActBuilder)] = &[
            ("leaky_relu", |t| t.leaky_relu(0.15)),
            ("elu", |t| t.elu(1.2)),
            ("selu", |t| t.selu()),
            ("mish", |t| t.mish()),
            ("hardswish", |t| t.hardswish()),
            ("hardsigmoid", |t| t.hardsigmoid()),
            ("softplus", |t| t.softplus(1.3, 20.0)),
        ];
        let x_vec = x.to_f32_vec().unwrap();
        let eps = 1e-3_f32;
        for &(name, act_fn) in cases {
            let ir = trace_fn(&[&x, &w], |ins| {
                let y = act_fn(&ins[0])?;
                Ok(vec![y.mul(&ins[1])?.sum_dims(&[], false)?])
            })
            .unwrap();
            let fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
            let train = compile_training_graph(ir, vec![0]).unwrap();
            let (loss, grads, _) = train.run_step(&[&x, &w]).unwrap();
            let fwd_val = fwd.run(&[&x, &w]).unwrap().item_f32().unwrap();
            assert_close(name, &[loss.item_f32().unwrap()], &[fwd_val], 1e-5);
            let gx = grads[0].as_ref().unwrap().to_f32_vec().unwrap();
            for i in 0..x_vec.len() {
                let mut plus = x_vec.clone();
                let mut minus = x_vec.clone();
                plus[i] += eps;
                minus[i] -= eps;
                let tp = Tensor::from_f32(&plus, x.dims(), Device::Cpu).unwrap();
                let tm = Tensor::from_f32(&minus, x.dims(), Device::Cpu).unwrap();
                let lp = fwd.run(&[&tp, &w]).unwrap().item_f32().unwrap();
                let lm = fwd.run(&[&tm, &w]).unwrap().item_f32().unwrap();
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (gx[i] - fd).abs() < 3e-3,
                    "{name}[{i}] grad mismatch: aot={}, fd={fd}",
                    gx[i]
                );
            }
        }

        // Verify BceWithLogitsLoss & KlDivLoss (both batchmean/mean and log_target=false/true, including target==0).
        let logits =
            Tensor::from_f32(&[-2.0, -0.3, 0.7, 2.5, -0.8, 1.1], &[2, 3], Device::Cpu).unwrap();
        let probs_t =
            Tensor::from_f32(&[0.0, 0.3, 0.7, 0.2, 0.5, 0.3], &[2, 3], Device::Cpu).unwrap();
        let log_q = logits.log_softmax(-1).unwrap();
        let log_p =
            Tensor::from_f32(&[-1.2, -0.9, -1.3, -0.5, -1.5, -1.6], &[2, 3], Device::Cpu).unwrap();

        // 1) BCE with logits (both input and target grads).
        let el = logits.with_requires_grad(true);
        let et = probs_t.with_requires_grad(true);
        let e_bce = el
            .relu()
            .unwrap()
            .sub(&el.mul(&et).unwrap())
            .unwrap()
            .add(
                &el.abs()
                    .unwrap()
                    .neg()
                    .unwrap()
                    .exp()
                    .unwrap()
                    .log1p()
                    .unwrap(),
            )
            .unwrap()
            .mean_dims(&[], false)
            .unwrap();
        e_bce.backward().unwrap();

        let bce_ir = trace_fn(&[&logits, &probs_t], |ins| {
            Ok(vec![ins[0].bce_with_logits_loss(&ins[1])?])
        })
        .unwrap();
        let bce_train = compile_training_graph(bce_ir, vec![0, 1]).unwrap();
        let (bce_loss, bce_grads, _) = bce_train.run_step(&[&logits, &probs_t]).unwrap();
        assert_close(
            "bce_loss",
            &[bce_loss.item_f32().unwrap()],
            &[e_bce.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "bce_grad_input",
            &bce_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &el.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "bce_grad_target",
            &bce_grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &et.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );

        // 2) KL Div (batchmean=true, log_target=false with zero target entries) + (batchmean=false, log_target=true).
        let kl_ir_prob = trace_fn(&[&log_q, &probs_t], |ins| {
            Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
        })
        .unwrap();
        let kl_train_prob = compile_training_graph(kl_ir_prob, vec![0]).unwrap();
        let (kl_loss_p, kl_grads_p, _) = kl_train_prob.run_step(&[&log_q, &probs_t]).unwrap();
        let expected_kl_gi: Vec<f32> = probs_t
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|&p| -p / 2.0)
            .collect();
        assert!(kl_loss_p.item_f32().unwrap().is_finite());
        assert_close(
            "kl_prob_batchmean_grad_input",
            &kl_grads_p[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &expected_kl_gi,
            1e-5,
        );

        let elq = log_q.with_requires_grad(true);
        let elp = log_p.with_requires_grad(true);
        let e_kl_log = elp
            .exp()
            .unwrap()
            .mul(&elp.sub(&elq).unwrap())
            .unwrap()
            .mean_dims(&[], false)
            .unwrap();
        e_kl_log.backward().unwrap();
        let kl_ir_log = trace_fn(&[&log_q, &log_p], |ins| {
            Ok(vec![ins[0].kl_div_loss(&ins[1], false, true)?])
        })
        .unwrap();
        let kl_train_log = compile_training_graph(kl_ir_log, vec![0, 1]).unwrap();
        let (kl_loss_l, kl_grads_l, _) = kl_train_log.run_step(&[&log_q, &log_p]).unwrap();
        assert_close(
            "kl_log_target_loss",
            &[kl_loss_l.item_f32().unwrap()],
            &[e_kl_log.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "kl_log_target_grad_input",
            &kl_grads_l[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &elq.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "kl_log_target_grad_target",
            &kl_grads_l[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &elp.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );

        // 3) Fusion remapping: MatmulEpilogue + FusedChain feeding into Clamp -> Softplus -> MseLoss.
        let fx = Tensor::deterministic_sin(&[3, 4], 510.0, 0.7, Device::Cpu).unwrap();
        let fw = Tensor::deterministic_sin(&[5, 4], 511.0, 0.5, Device::Cpu).unwrap();
        let fb = Tensor::deterministic_sin(&[5], 512.0, 0.2, Device::Cpu).unwrap();
        let fres = Tensor::deterministic_sin(&[3, 5], 513.0, 0.4, Device::Cpu).unwrap();
        let ftgt = Tensor::deterministic_sin(&[3, 5], 514.0, 0.4, Device::Cpu).unwrap();

        let efx = fx.with_requires_grad(true);
        let efw = fw.with_requires_grad(true);
        let efb = fb.with_requires_grad(true);
        let efres = fres.with_requires_grad(true);
        let eh = efx
            .matmul(&efw.transpose(0, 1).unwrap())
            .unwrap()
            .add(&efb)
            .unwrap()
            .silu()
            .unwrap();
        let echain = eh.add(&efres).unwrap().relu().unwrap();
        let eout = eager_mse_loss(
            &eager_softplus(&echain.clamp(Some(-2.0), Some(2.0)).unwrap(), 1.0, 20.0),
            &ftgt,
        );
        eout.backward().unwrap();

        let fuse_ir = trace_fn(&[&fx, &fw, &fb, &fres, &ftgt], |ins| {
            let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
            let c = h.add(&ins[3])?.relu()?;
            let cl = c.clamp(Some(-2.0), Some(2.0))?.softplus(1.0, 20.0)?;
            Ok(vec![cl.mse_loss(&ins[4])?])
        })
        .unwrap();
        let fuse_train = compile_training_graph(fuse_ir, vec![0, 1, 2, 3]).unwrap();
        assert!(
            fuse_train.report().fused_ops >= 2,
            "expected both MatmulEpilogue and FusedChain fusions: {:?}",
            fuse_train.report()
        );
        let (floss, fgrads, _) = fuse_train.run_step(&[&fx, &fw, &fb, &fres, &ftgt]).unwrap();
        assert_close(
            "fusion_remap_loss",
            &[floss.item_f32().unwrap()],
            &[eout.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "fusion_remap_grad_x",
            &fgrads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &efx.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "fusion_remap_grad_res",
            &fgrads[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &efres.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );

        // 4) Zero-byte Device::Meta dry-run through expanded IR ops.
        let mx = Tensor::zeros(&[2, 3, 6, 6], DType::F32, Device::Meta).unwrap();
        let mw = Tensor::zeros(&[4, 3, 3, 3], DType::F32, Device::Meta).unwrap();
        let mt = Tensor::zeros(&[2, 4, 3, 3], DType::F32, Device::Meta).unwrap();
        let meta_ir = trace_fn(&[&mx, &mw, &mt], |ins| {
            let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
            let c = p.conv2d(&ins[1], None, [1, 1], [0, 0], [1, 1], 1)?;
            let mp = c.max_pool2d([2, 2], [2, 2], [0, 0])?;
            let sp = mp.softplus(1.0, 20.0)?;
            Ok(vec![sp.mse_loss(&ins[2])?])
        })
        .unwrap();
        let meta_train = compile_training_graph(meta_ir, vec![0, 1]).unwrap();
        let (mloss, mgrads, _) = meta_train.run_step(&[&mx, &mw, &mt]).unwrap();
        assert_eq!(mloss.device(), Device::Meta);
        assert_eq!(mloss.dims(), &[] as &[usize]);
        assert_eq!(mgrads[0].as_ref().unwrap().dims(), &[2, 3, 6, 6]);
        assert_eq!(mgrads[1].as_ref().unwrap().dims(), &[4, 3, 3, 3]);
    }

    #[test]
    fn softplus_and_mish_f16_high_x_no_overflow() {
        let x_f32 = Tensor::from_f32(&[-15.0, -1.5, 0.5, 15.0], &[4], Device::Cpu).unwrap();
        let x_f16 = x_f32.to_dtype(DType::F16).unwrap();

        // 1) Softplus forward + AOT backward on F16 with x = 15.0 (beta=1.0, threshold=20.0)
        let ex_sp = x_f16.with_requires_grad(true);
        let eager_sp = ex_sp.softplus(1.0, 20.0).unwrap();
        let eager_sp_loss = eager_sp.sum_dims(&[], false).unwrap();
        eager_sp_loss.backward().unwrap();

        let sp_ir = trace_fn(&[&x_f16], |ins| Ok(vec![ins[0].softplus(1.0, 20.0)?])).unwrap();
        let sp_compiled = CompiledGraph::compile(sp_ir, Device::Cpu).unwrap();
        let sp_out = sp_compiled.run(&[&x_f16]).unwrap();
        let sp_vals = sp_out.to_f32_vec().unwrap();
        assert!(
            sp_vals.iter().all(|v| v.is_finite()),
            "compiled F16 softplus overflowed: {sp_vals:?}"
        );
        assert_close(
            "f16_softplus_fwd",
            &sp_vals,
            &eager_sp.to_f32_vec().unwrap(),
            2e-2,
        );

        let sp_train_ir = trace_fn(&[&x_f16], |ins| {
            Ok(vec![ins[0].softplus(1.0, 20.0)?.sum_dims(&[], false)?])
        })
        .unwrap();
        let sp_train = compile_training_graph(sp_train_ir, vec![0]).unwrap();
        let (sp_loss, sp_grads, _) = sp_train.run_step(&[&x_f16]).unwrap();
        assert!(sp_loss.item_f32().unwrap().is_finite());
        let sp_gx = sp_grads[0].as_ref().unwrap().to_f32_vec().unwrap();
        assert!(
            sp_gx.iter().all(|v| v.is_finite()),
            "compiled F16 softplus grad overflowed: {sp_gx:?}"
        );
        assert_close(
            "f16_softplus_grad",
            &sp_gx,
            &ex_sp.grad().unwrap().to_f32_vec().unwrap(),
            2e-2,
        );

        // 2) Mish forward + AOT backward on F16 with x = 15.0
        let ex_mish = x_f16.with_requires_grad(true);
        let eager_mish = ex_mish.mish().unwrap();
        let eager_mish_loss = eager_mish.sum_dims(&[], false).unwrap();
        eager_mish_loss.backward().unwrap();

        let mish_ir = trace_fn(&[&x_f16], |ins| Ok(vec![ins[0].mish()?])).unwrap();
        let mish_compiled = CompiledGraph::compile(mish_ir, Device::Cpu).unwrap();
        let mish_out = mish_compiled.run(&[&x_f16]).unwrap();
        let mish_vals = mish_out.to_f32_vec().unwrap();
        assert!(
            mish_vals.iter().all(|v| v.is_finite()),
            "compiled F16 mish overflowed: {mish_vals:?}"
        );
        assert_close(
            "f16_mish_fwd",
            &mish_vals,
            &eager_mish.to_f32_vec().unwrap(),
            2e-2,
        );

        let mish_train_ir = trace_fn(&[&x_f16], |ins| {
            Ok(vec![ins[0].mish()?.sum_dims(&[], false)?])
        })
        .unwrap();
        let mish_train = compile_training_graph(mish_train_ir, vec![0]).unwrap();
        let (mish_loss, mish_grads, _) = mish_train.run_step(&[&x_f16]).unwrap();
        assert!(mish_loss.item_f32().unwrap().is_finite());
        let mish_gx = mish_grads[0].as_ref().unwrap().to_f32_vec().unwrap();
        assert!(
            mish_gx.iter().all(|v| v.is_finite()),
            "compiled F16 mish grad overflowed: {mish_gx:?}"
        );
        assert_close(
            "f16_mish_grad",
            &mish_gx,
            &ex_mish.grad().unwrap().to_f32_vec().unwrap(),
            2e-2,
        );
    }

    #[test]
    fn kl_div_batchmean_broadcast_zero_batch_0d_and_neg_target() {
        use fire_tensor::ops::losses_ext::{kl_div, LossReduction};

        // 1) Broadcast case: input [1, 4], target [3, 4] -> BatchMean divides by input.dims()[0] == 1!
        let inp = Tensor::from_f32(&[-1.2, -0.7, -1.8, -0.5], &[1, 4], Device::Cpu).unwrap();
        let tgt = Tensor::from_f32(
            &[
                0.2, 0.3, 0.0, 0.5, //
                0.1, 0.4, 0.3, 0.2, //
                0.25, 0.25, 0.25, 0.25,
            ],
            &[3, 4],
            Device::Cpu,
        )
        .unwrap();

        let ei = inp.with_requires_grad(true);
        let et = tgt.with_requires_grad(true);
        let eager_loss = kl_div(&ei, &et, LossReduction::BatchMean, false).unwrap();
        eager_loss.backward().unwrap();

        let ir = trace_fn(&[&inp, &tgt], |ins| {
            Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
        })
        .unwrap();
        let train = compile_training_graph(ir, vec![0, 1]).unwrap();
        let (c_loss, c_grads, _) = train.run_step(&[&inp, &tgt]).unwrap();

        assert_close(
            "kl_bcast_batchmean_loss",
            &[c_loss.item_f32().unwrap()],
            &[eager_loss.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            "kl_bcast_batchmean_gi",
            &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ei.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            "kl_bcast_batchmean_gt",
            &c_grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &et.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );

        // 2) Reject 0-D input with batchmean=true.
        let mut gb = GraphBuilder::new();
        let s0 = gb.input(Shape::scalar(), DType::F32);
        let s1 = gb.input(Shape::scalar(), DType::F32);
        assert!(matches!(
            gb.kl_div_loss(s0, s1, true, false),
            Err(FireError::InvalidArgument(_))
        ));

        // 3) Empty batch [0, 4] with batchmean=true produces NaN (0.0 / 0.0), matching eager & PyTorch.
        let empty_in = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu).unwrap();
        let empty_t = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu).unwrap();
        let empty_ir = trace_fn(&[&empty_in, &empty_t], |ins| {
            Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
        })
        .unwrap();
        let empty_compiled = CompiledGraph::compile(empty_ir, Device::Cpu).unwrap();
        let empty_out = empty_compiled.run(&[&empty_in, &empty_t]).unwrap();
        assert!(empty_out.item_f32().unwrap().is_nan());

        // 4) Negative target (log_target=false) yields NaN in forward and grad_target.
        let x_neg = Tensor::from_f32(&[-1.0, -0.5], &[1, 2], Device::Cpu).unwrap();
        let t_neg = Tensor::from_f32(&[0.0, -0.2], &[1, 2], Device::Cpu).unwrap();
        let neg_ir = trace_fn(&[&x_neg, &t_neg], |ins| {
            Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
        })
        .unwrap();
        let neg_train = compile_training_graph(neg_ir, vec![0, 1]).unwrap();
        let (neg_loss, neg_grads, _) = neg_train.run_step(&[&x_neg, &t_neg]).unwrap();
        assert!(neg_loss.item_f32().unwrap().is_nan());
        let neg_gt = neg_grads[1].as_ref().unwrap().to_f32_vec().unwrap();
        assert_eq!(neg_gt[0], 0.0);
        assert!(neg_gt[1].is_nan());
    }

    #[test]
    fn pad_validation_parity_and_remaining_14_unary_aot_backwards() {
        // 1) IrOp::Pad validation parity: float dtype for all modes, ndim_pad in 1..=3, Circular <= in_sz.
        for mode in [
            IrPadMode::Reflect,
            IrPadMode::Replicate,
            IrPadMode::Circular,
        ] {
            let mut gb_int = GraphBuilder::new();
            let xi = gb_int.input(Shape::new(&[2, 4]), DType::I32);
            assert!(
                matches!(
                    gb_int.pad(xi, vec![1, 1], mode, 0.0),
                    Err(FireError::DTypeMismatch(_))
                ),
                "Pad({mode:?}) must reject integer dtype"
            );

            let mut gb_empty_pad = GraphBuilder::new();
            let xf = gb_empty_pad.input(Shape::new(&[2, 4]), DType::F32);
            assert!(
                matches!(
                    gb_empty_pad.pad(xf, vec![], mode, 0.0),
                    Err(FireError::InvalidArgument(_))
                ),
                "Pad({mode:?}) must reject 0-dim pad"
            );

            let mut gb_4d_pad = GraphBuilder::new();
            let x4 = gb_4d_pad.input(Shape::new(&[2, 3, 4, 5]), DType::F32);
            assert!(
                matches!(
                    gb_4d_pad.pad(x4, vec![1, 1, 1, 1, 1, 1, 1, 1], mode, 0.0),
                    Err(FireError::InvalidArgument(_))
                ),
                "Pad({mode:?}) must reject 4D pad"
            );
        }

        let mut gb_circ = GraphBuilder::new();
        let xc = gb_circ.input(Shape::new(&[1, 3]), DType::F32);
        assert!(matches!(
            gb_circ.pad(xc, vec![4, 0], IrPadMode::Circular, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            gb_circ.pad(xc, vec![0, 4], IrPadMode::Circular, 0.0),
            Err(FireError::InvalidArgument(_))
        ));

        // 2) All 14 remaining UnaryOp variants compile and match eager autograd in AOT backward.
        let x = Tensor::from_f32(&[-0.6, -0.25, 0.15, 0.7], &[4], Device::Cpu).unwrap();
        type EagerUnaryFn = fn(&Tensor) -> FireResult<Tensor>;
        let ops: [(UnaryOp, EagerUnaryFn); 14] = [
            (UnaryOp::Asin, Tensor::asin),
            (UnaryOp::Acos, Tensor::acos),
            (UnaryOp::Atan, Tensor::atan),
            (UnaryOp::Sinh, Tensor::sinh),
            (UnaryOp::Cosh, Tensor::cosh),
            (UnaryOp::Erf, Tensor::erf),
            (UnaryOp::Erfc, Tensor::erfc),
            (UnaryOp::Expm1, Tensor::expm1),
            (UnaryOp::Log1p, Tensor::log1p),
            (UnaryOp::Floor, Tensor::floor),
            (UnaryOp::Ceil, Tensor::ceil),
            (UnaryOp::Round, Tensor::round),
            (UnaryOp::Trunc, Tensor::trunc),
            (UnaryOp::Sign, Tensor::sign),
        ];

        for (uop, eager_fn) in ops {
            let ex = x.with_requires_grad(true);
            let ey = eager_fn(&ex).unwrap().sum_dims(&[], false).unwrap();
            ey.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), x.dtype());
            let uy = gb.unary(uop, ix);
            let loss = gb.reduce(ReduceOp::Sum, uy, vec![], false).unwrap();
            let ir = gb.finish(loss).unwrap();
            let train = compile_training_graph(ir, vec![0]).unwrap();
            let (c_loss, c_grads, _) = train.run_step(&[&x]).unwrap();

            assert_close(
                &format!("aot_unary_{uop:?}_loss"),
                &[c_loss.item_f32().unwrap()],
                &[ey.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                &format!("aot_unary_{uop:?}_grad"),
                &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }
    }

    #[test]
    fn wave12_inverse_hyperbolic_unary_aot_backward() {
        type InvHypCase = (UnaryOp, [f32; 4], fn(f32) -> f32, fn(f32) -> f32);
        let cases: [InvHypCase; 3] = [
            (UnaryOp::Acosh, [1.25, 1.6, 2.2, 3.5], f32::acosh, |v| {
                1.0 / (v * v - 1.0).sqrt()
            }),
            (UnaryOp::Asinh, [-1.4, -0.3, 0.45, 2.1], f32::asinh, |v| {
                1.0 / (v * v + 1.0).sqrt()
            }),
            (UnaryOp::Atanh, [-0.65, -0.2, 0.15, 0.7], f32::atanh, |v| {
                1.0 / (1.0 - v * v)
            }),
        ];

        for (uop, vals, fwd_fn, deriv_fn) in cases {
            let x = Tensor::from_f32(&vals, &[4], Device::Cpu).unwrap();
            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), x.dtype());
            let uy = gb.unary(uop, ix);
            let loss = gb.reduce(ReduceOp::Sum, uy, vec![], false).unwrap();
            let ir = gb.finish(loss).unwrap();

            let train = compile_training_graph(ir, vec![0]).unwrap();
            let (c_loss, c_grads, _) = train.run_step(&[&x]).unwrap();

            let want_loss: f32 = vals.iter().copied().map(fwd_fn).sum();
            let want_grad: Vec<f32> = vals.iter().copied().map(deriv_fn).collect();
            assert_close(
                &format!("aot_unary_{uop:?}_loss"),
                &[c_loss.item_f32().unwrap()],
                &[want_loss],
                1e-5,
            );
            assert_close(
                &format!("aot_unary_{uop:?}_grad"),
                &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &want_grad,
                1e-5,
            );
        }
    }

    #[test]
    fn wave12_all_15_new_irops_forward_and_aot_backward_match_eager() {
        use crate::ir::IrNode;
        use fire_backend::cpu::spatial_ext::InterpolateMode;
        use fire_backend::{GridSampleMode, GridSamplePaddingMode};

        fn build_ir_graph(inputs: &[&Tensor], extra_nodes: Vec<(IrOp, Shape, DType)>) -> IrGraph {
            let mut nodes = Vec::with_capacity(inputs.len() + extra_nodes.len());
            let mut input_ids = Vec::with_capacity(inputs.len());
            let mut input_sym_shapes = Vec::with_capacity(inputs.len());
            let mut input_devices = Vec::with_capacity(inputs.len());
            for (slot, t) in inputs.iter().enumerate() {
                nodes.push(IrNode {
                    id: slot,
                    op: IrOp::Input(slot),
                    shape: t.shape().clone(),
                    dtype: t.dtype(),
                });
                input_ids.push(slot);
                input_sym_shapes.push(None);
                input_devices.push(Some(t.device()));
            }
            for (op, shape, dtype) in extra_nodes {
                let id = nodes.len();
                nodes.push(IrNode {
                    id,
                    op,
                    shape,
                    dtype,
                });
            }
            let output = nodes.len() - 1;
            IrGraph {
                nodes,
                input_ids,
                input_sym_shapes,
                input_devices,
                output,
                outputs: vec![output],
            }
        }

        fn check_op_fwd_and_bwd(
            inputs: &[&Tensor],
            op: IrOp,
            eager_fn: impl FnOnce(&[Tensor]) -> Tensor,
            tol: f32,
            label: &str,
        ) {
            let eager_ins: Vec<Tensor> =
                inputs.iter().map(|t| t.with_requires_grad(true)).collect();
            let eager_out = eager_fn(&eager_ins);
            let out_shape = eager_out.shape().clone();
            let out_dtype = eager_out.dtype();
            let weights = if out_shape.rank() == 0 {
                Tensor::from_f32(&[1.37], &[], Device::Cpu).unwrap()
            } else {
                Tensor::deterministic_sin(out_shape.dims(), 912.0, 0.9, Device::Cpu).unwrap()
            };
            let eager_loss = eager_out
                .mul(&weights)
                .unwrap()
                .sum_dims(&[], false)
                .unwrap();
            eager_loss.backward().unwrap();

            // 1) Forward-only CompiledGraph parity.
            let fwd_ir = build_ir_graph(inputs, vec![(op.clone(), out_shape.clone(), out_dtype)]);
            let compiled = CompiledGraph::compile(fwd_ir, Device::Cpu).unwrap();
            let c_out = compiled.run(inputs).unwrap();
            assert_eq!(c_out.dims(), eager_out.dims(), "{label}: fwd shape");
            assert_close(
                &format!("{label}_fwd"),
                &c_out.to_f32_vec().unwrap(),
                &eager_out.to_f32_vec().unwrap(),
                tol,
            );

            // 2) Joint AOT forward+backward parity.
            let w_slot = inputs.len();
            let op_id = w_slot + 1;
            let mul_id = w_slot + 2;
            let mut train_inputs: Vec<&Tensor> = inputs.to_vec();
            train_inputs.push(&weights);
            let train_ir = build_ir_graph(
                &train_inputs,
                vec![
                    (op, out_shape.clone(), out_dtype),
                    (
                        IrOp::Binary {
                            op: BinaryOp::Mul,
                            a: op_id,
                            b: w_slot,
                        },
                        out_shape,
                        out_dtype,
                    ),
                    (
                        IrOp::Reduce {
                            op: ReduceOp::Sum,
                            input: mul_id,
                            dims: vec![],
                            keepdim: false,
                        },
                        Shape::scalar(),
                        out_dtype,
                    ),
                ],
            );
            let grad_indices: Vec<usize> = (0..inputs.len()).collect();
            let train = compile_training_graph(train_ir, grad_indices).unwrap();
            let (c_loss, c_grads, _) = train.run_step(&train_inputs).unwrap();

            assert_close(
                &format!("{label}_loss"),
                &[c_loss.item_f32().unwrap()],
                &[eager_loss.item_f32().unwrap()],
                tol,
            );
            for (i, ein) in eager_ins.iter().enumerate() {
                let want = ein.grad().unwrap().to_f32_vec().unwrap();
                let got = c_grads[i].as_ref().unwrap().to_f32_vec().unwrap();
                assert_close(&format!("{label}_grad_{i}"), &got, &want, tol);
            }
        }

        // 1) Permute
        let x3 = Tensor::deterministic_sin(&[2, 3, 4], 1201.0, 0.8, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&x3],
            IrOp::Permute {
                input: 0,
                dims: vec![2, 0, 1],
            },
            |ins| ins[0].permute(&[2, 0, 1]).unwrap(),
            1e-5,
            "permute",
        );

        // 2) Slice (step=1 and step=2)
        let xs = Tensor::deterministic_sin(&[2, 7, 3], 1202.0, 0.7, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xs],
            IrOp::Slice {
                input: 0,
                dim: 1,
                start: 2,
                end: 5,
                step: 1,
            },
            |ins| ins[0].slice(1, Some(2), Some(5), 1).unwrap(),
            1e-5,
            "slice_step1",
        );
        check_op_fwd_and_bwd(
            &[&xs],
            IrOp::Slice {
                input: 0,
                dim: 1,
                start: 1,
                end: 6,
                step: 2,
            },
            |ins| ins[0].slice(1, Some(1), Some(6), 2).unwrap(),
            1e-5,
            "slice_step2",
        );

        // 3) Select
        let xsel = Tensor::deterministic_sin(&[2, 4, 3], 1203.0, 0.6, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xsel],
            IrOp::Select {
                input: 0,
                dim: 1,
                index: 2,
            },
            |ins| ins[0].select(1, 2).unwrap(),
            1e-5,
            "select",
        );

        // 4) Unsqueeze
        let x2 = Tensor::deterministic_sin(&[2, 3], 1204.0, 0.9, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&x2],
            IrOp::Unsqueeze { input: 0, dim: 1 },
            |ins| ins[0].unsqueeze(1).unwrap(),
            1e-5,
            "unsqueeze",
        );

        // 5) Squeeze (dim=None and dim=Some)
        let xsq = Tensor::deterministic_sin(&[1, 3, 1, 2], 1205.0, 0.8, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xsq],
            IrOp::Squeeze {
                input: 0,
                dim: None,
            },
            |ins| ins[0].squeeze().unwrap(),
            1e-5,
            "squeeze_all",
        );
        check_op_fwd_and_bwd(
            &[&xsq],
            IrOp::Squeeze {
                input: 0,
                dim: Some(2),
            },
            |ins| ins[0].squeeze_dim(2).unwrap(),
            1e-5,
            "squeeze_dim",
        );

        // 6) Cat
        let ca = Tensor::deterministic_sin(&[2, 2, 3], 1206.0, 0.7, Device::Cpu).unwrap();
        let cb = Tensor::deterministic_sin(&[2, 4, 3], 1207.0, 0.7, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&ca, &cb],
            IrOp::Cat {
                inputs: vec![0, 1],
                dim: 1,
            },
            |ins| Tensor::cat(&[&ins[0], &ins[1]], 1).unwrap(),
            1e-5,
            "cat",
        );

        // 7) Stack
        let sa = Tensor::deterministic_sin(&[2, 3], 1208.0, 0.6, Device::Cpu).unwrap();
        let sb = Tensor::deterministic_sin(&[2, 3], 1209.0, 0.6, Device::Cpu).unwrap();
        let sc = Tensor::deterministic_sin(&[2, 3], 1210.0, 0.6, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&sa, &sb, &sc],
            IrOp::Stack {
                inputs: vec![0, 1, 2],
                dim: 1,
            },
            |ins| Tensor::stack(&[&ins[0], &ins[1], &ins[2]], 1).unwrap(),
            1e-5,
            "stack",
        );

        // 8) LogSoftmax
        let xlsm = Tensor::deterministic_sin(&[3, 5], 1211.0, 1.2, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xlsm],
            IrOp::LogSoftmax { input: 0, dim: 1 },
            |ins| ins[0].log_softmax(1).unwrap(),
            1e-5,
            "log_softmax",
        );

        // 9) LogSumExp (single-dim keepdim=false and multi-dim keepdim=true)
        check_op_fwd_and_bwd(
            &[&x3],
            IrOp::LogSumExp {
                input: 0,
                dims: vec![1],
                keepdim: false,
            },
            |ins| ins[0].logsumexp(&[1], false).unwrap(),
            1e-5,
            "logsumexp_1d",
        );
        check_op_fwd_and_bwd(
            &[&x3],
            IrOp::LogSumExp {
                input: 0,
                dims: vec![0, 2],
                keepdim: true,
            },
            |ins| ins[0].logsumexp(&[0, 2], true).unwrap(),
            1e-5,
            "logsumexp_2d_keepdim",
        );

        // 10 & 11) Amax & Amin (including exact even tie-splitting and multi-dim)
        let xtie_max =
            Tensor::from_f32(&[2.0, 2.0, 1.0, 3.0, 1.0, 3.0], &[2, 3], Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xtie_max],
            IrOp::Amax {
                input: 0,
                dims: vec![1],
                keepdim: false,
            },
            |ins| ins[0].amax(&[1], false).unwrap(),
            1e-5,
            "amax_ties",
        );
        check_op_fwd_and_bwd(
            &[&x3],
            IrOp::Amax {
                input: 0,
                dims: vec![0, 2],
                keepdim: true,
            },
            |ins| ins[0].amax(&[0, 2], true).unwrap(),
            1e-5,
            "amax_2d_keepdim",
        );

        let xtie_min =
            Tensor::from_f32(&[1.0, 1.0, 4.0, 2.0, 5.0, 2.0], &[2, 3], Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&xtie_min],
            IrOp::Amin {
                input: 0,
                dims: vec![1],
                keepdim: false,
            },
            |ins| ins[0].amin(&[1], false).unwrap(),
            1e-5,
            "amin_ties",
        );
        check_op_fwd_and_bwd(
            &[&x3],
            IrOp::Amin {
                input: 0,
                dims: vec![0, 2],
                keepdim: true,
            },
            |ins| ins[0].amin(&[0, 2], true).unwrap(),
            1e-5,
            "amin_2d_keepdim",
        );

        // 12) Conv3d
        let c3x = Tensor::deterministic_sin(&[1, 2, 3, 4, 4], 1212.0, 0.5, Device::Cpu).unwrap();
        let c3w = Tensor::deterministic_sin(&[3, 2, 2, 2, 2], 1213.0, 0.4, Device::Cpu).unwrap();
        let c3b = Tensor::deterministic_sin(&[3], 1214.0, 0.3, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&c3x, &c3w, &c3b],
            IrOp::Conv3d {
                input: 0,
                weight: 1,
                bias: Some(2),
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups: 1,
            },
            |ins| {
                ins[0]
                    .conv3d(&ins[1], Some(&ins[2]), Conv3dParams::default())
                    .unwrap()
            },
            1e-4,
            "conv3d",
        );

        // 13) Interpolate (Nearest, Bilinear, Bicubic)
        let ximg = Tensor::deterministic_sin(&[1, 2, 3, 4], 1215.0, 0.7, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&ximg],
            IrOp::Interpolate {
                input: 0,
                out_h: 5,
                out_w: 6,
                mode: 0,
                align_corners: false,
            },
            |ins| {
                ins[0]
                    .interpolate(Some(&[5, 6]), None, InterpolateMode::Nearest, None)
                    .unwrap()
            },
            1e-5,
            "interpolate_nearest",
        );
        check_op_fwd_and_bwd(
            &[&ximg],
            IrOp::Interpolate {
                input: 0,
                out_h: 5,
                out_w: 6,
                mode: 1,
                align_corners: true,
            },
            |ins| {
                ins[0]
                    .interpolate(Some(&[5, 6]), None, InterpolateMode::Bilinear, Some(true))
                    .unwrap()
            },
            1e-5,
            "interpolate_bilinear",
        );
        check_op_fwd_and_bwd(
            &[&ximg],
            IrOp::Interpolate {
                input: 0,
                out_h: 5,
                out_w: 6,
                mode: 2,
                align_corners: false,
            },
            |ins| {
                ins[0]
                    .interpolate(Some(&[5, 6]), None, InterpolateMode::Bicubic, Some(false))
                    .unwrap()
            },
            1e-4,
            "interpolate_bicubic",
        );

        // 14) GridSample (Bilinear+Zeros and Nearest+Border, wrt both input and grid)
        let gsx = Tensor::deterministic_sin(&[1, 2, 4, 4], 1216.0, 0.7, Device::Cpu).unwrap();
        let gsg = Tensor::from_f32(
            &[-0.63, -0.41, 0.37, -0.52, -0.29, 0.48, 0.61, 0.27],
            &[1, 2, 2, 2],
            Device::Cpu,
        )
        .unwrap();
        check_op_fwd_and_bwd(
            &[&gsx, &gsg],
            IrOp::GridSample {
                input: 0,
                grid: 1,
                mode: 0,
                padding_mode: 0,
                align_corners: false,
            },
            |ins| {
                ins[0]
                    .grid_sample(
                        &ins[1],
                        GridSampleMode::Bilinear,
                        GridSamplePaddingMode::Zeros,
                        false,
                    )
                    .unwrap()
            },
            1e-5,
            "grid_sample_bilinear",
        );
        check_op_fwd_and_bwd(
            &[&gsx, &gsg],
            IrOp::GridSample {
                input: 0,
                grid: 1,
                mode: 1,
                padding_mode: 1,
                align_corners: true,
            },
            |ins| {
                ins[0]
                    .grid_sample(
                        &ins[1],
                        GridSampleMode::Nearest,
                        GridSamplePaddingMode::Border,
                        true,
                    )
                    .unwrap()
            },
            1e-5,
            "grid_sample_nearest",
        );

        // 15) Addcmul (with broadcasting)
        let ac_in = Tensor::deterministic_sin(&[2, 3], 1217.0, 0.8, Device::Cpu).unwrap();
        let ac_t1 = Tensor::deterministic_sin(&[2, 1], 1218.0, 0.7, Device::Cpu).unwrap();
        let ac_t2 = Tensor::deterministic_sin(&[1, 3], 1219.0, 0.6, Device::Cpu).unwrap();
        check_op_fwd_and_bwd(
            &[&ac_in, &ac_t1, &ac_t2],
            IrOp::Addcmul {
                input: 0,
                tensor1: 1,
                tensor2: 2,
                value: 0.75,
            },
            |ins| ins[0].addcmul(&ins[1], &ins[2], 0.75).unwrap(),
            1e-5,
            "addcmul_bcast",
        );
    }

    #[test]
    fn addcmul_mixed_dtype_f16_f32_forward_and_backward() {
        let inp_f16 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0, -0.5, 2.0], &[2, 3], Device::Cpu)
            .expect("inp")
            .to_dtype(DType::F16)
            .expect("inp_f16");
        let t1_f32 = Tensor::from_f32(&[2.0, -1.5], &[2, 1], Device::Cpu).expect("t1");
        let t2_f32 = Tensor::from_f32(&[0.5, 1.5, -2.0], &[1, 3], Device::Cpu).expect("t2");
        let w_f32 = Tensor::from_f32(&[0.25, -0.5, 1.0, 0.75, -1.25, 0.5], &[2, 3], Device::Cpu)
            .expect("weights");

        // Eager reference in promoted F32.
        let einp = inp_f16
            .to_dtype(DType::F32)
            .expect("cast inp")
            .with_requires_grad(true);
        let et1 = t1_f32.with_requires_grad(true);
        let et2 = t2_f32.with_requires_grad(true);
        let eloss = einp
            .addcmul(&et1, &et2, 0.75)
            .expect("eager addcmul")
            .mul(&w_f32)
            .expect("mul")
            .sum_dims(&[], false)
            .expect("sum");
        eloss.backward().expect("eager bwd");

        // AOT compiled training graph with F16 input + F32 tensor1 + F32 tensor2.
        let mut gb = GraphBuilder::new();
        let i0 = gb.input(inp_f16.shape().clone(), DType::F16);
        let i1 = gb.input(t1_f32.shape().clone(), DType::F32);
        let i2 = gb.input(t2_f32.shape().clone(), DType::F32);
        let iw = gb.input(w_f32.shape().clone(), DType::F32);
        let ac = gb.addcmul(i0, i1, i2, 0.75).expect("ir addcmul");
        let prod = gb.binary(BinaryOp::Mul, ac, iw).expect("ir mul");
        let loss_id = gb
            .reduce(ReduceOp::Sum, prod, vec![], false)
            .expect("ir sum");
        let graph = gb.finish(loss_id).expect("finish");

        let train = compile_training_graph(graph, vec![0, 1, 2]).expect("compile");
        let (c_loss, c_grads, _) = train
            .run_step(&[&inp_f16, &t1_f32, &t2_f32, &w_f32])
            .expect("run_step");

        assert_eq!(c_loss.dtype(), DType::F32);
        assert_close(
            "mixed_addcmul_loss",
            &[c_loss.item_f32().expect("loss")],
            &[eloss.item_f32().expect("eloss")],
            1e-4,
        );
        let g0 = c_grads[0].as_ref().expect("g0");
        let g1 = c_grads[1].as_ref().expect("g1");
        let g2 = c_grads[2].as_ref().expect("g2");
        assert_eq!(
            g0.dtype(),
            DType::F16,
            "grad_input must be cast back to F16"
        );
        assert_eq!(g1.dtype(), DType::F32);
        assert_eq!(g2.dtype(), DType::F32);

        assert_close(
            "mixed_addcmul_g0",
            &g0.to_f32_vec().expect("g0 vec"),
            &einp.grad().expect("einp grad").to_f32_vec().expect("want"),
            1e-2,
        );
        assert_close(
            "mixed_addcmul_g1",
            &g1.to_f32_vec().expect("g1 vec"),
            &et1.grad().expect("et1 grad").to_f32_vec().expect("want"),
            1e-4,
        );
        assert_close(
            "mixed_addcmul_g2",
            &g2.to_f32_vec().expect("g2 vec"),
            &et2.grad().expect("et2 grad").to_f32_vec().expect("want"),
            1e-4,
        );
    }

    #[test]
    fn amax_amin_aot_backward_propagates_nan_on_nan_slices() {
        // Row 0 contains NaN -> entire row gradient must be NaN (0.0 / 0.0), not 0.0.
        // Row 1 is clean with a 2-way tie -> even split [0.0, 0.5, 0.5].
        let x_max = Tensor::from_f32(&[f32::NAN, 1.0, 2.0, 3.0, 5.0, 5.0], &[2, 3], Device::Cpu)
            .expect("x_max");
        let mut gb_max = GraphBuilder::new();
        let ix = gb_max.input(x_max.shape().clone(), DType::F32);
        let am = gb_max.amax(ix, vec![1], false).expect("amax");
        let loss_max = gb_max
            .reduce(ReduceOp::Sum, am, vec![], false)
            .expect("sum");
        let train_max = compile_training_graph(gb_max.finish(loss_max).expect("finish"), vec![0])
            .expect("compile amax");
        let (_, grads_max, _) = train_max.run_step(&[&x_max]).expect("run amax");
        let gx_max = grads_max[0]
            .as_ref()
            .expect("amax grad")
            .to_f32_vec()
            .expect("vec");
        assert!(
            gx_max[0].is_nan(),
            "amax row 0[0] should be NaN: {gx_max:?}"
        );
        assert!(
            gx_max[1].is_nan(),
            "amax row 0[1] should be NaN: {gx_max:?}"
        );
        assert!(
            gx_max[2].is_nan(),
            "amax row 0[2] should be NaN: {gx_max:?}"
        );
        assert_close("amax_clean_row", &gx_max[3..6], &[0.0, 0.5, 0.5], 1e-6);

        let x_min = Tensor::from_f32(&[f32::NAN, 1.0, 2.0, 3.0, 1.0, 1.0], &[2, 3], Device::Cpu)
            .expect("x_min");
        let mut gb_min = GraphBuilder::new();
        let ix2 = gb_min.input(x_min.shape().clone(), DType::F32);
        let an = gb_min.amin(ix2, vec![1], false).expect("amin");
        let loss_min = gb_min
            .reduce(ReduceOp::Sum, an, vec![], false)
            .expect("sum");
        let train_min = compile_training_graph(gb_min.finish(loss_min).expect("finish"), vec![0])
            .expect("compile amin");
        let (_, grads_min, _) = train_min.run_step(&[&x_min]).expect("run amin");
        let gx_min = grads_min[0]
            .as_ref()
            .expect("amin grad")
            .to_f32_vec()
            .expect("vec");
        assert!(
            gx_min[0].is_nan(),
            "amin row 0[0] should be NaN: {gx_min:?}"
        );
        assert!(
            gx_min[1].is_nan(),
            "amin row 0[1] should be NaN: {gx_min:?}"
        );
        assert!(
            gx_min[2].is_nan(),
            "amin row 0[2] should be NaN: {gx_min:?}"
        );
        assert_close("amin_clean_row", &gx_min[3..6], &[0.0, 0.5, 0.5], 1e-6);

        // Global Amax over a NaN-contaminated tensor -> every gradient entry is NaN.
        let x_glob = Tensor::from_f32(&[f32::NAN, 1.0, 2.0], &[3], Device::Cpu).expect("x_glob");
        let mut gb_g = GraphBuilder::new();
        let ig = gb_g.input(x_glob.shape().clone(), DType::F32);
        let ag = gb_g.amax(ig, vec![], false).expect("global amax");
        let train_g =
            compile_training_graph(gb_g.finish(ag).expect("finish"), vec![0]).expect("compile g");
        let (_, grads_g, _) = train_g.run_step(&[&x_glob]).expect("run g");
        let gx_g = grads_g[0]
            .as_ref()
            .expect("global amax grad")
            .to_f32_vec()
            .expect("vec");
        assert!(
            gx_g.iter().all(|v| v.is_nan()),
            "global amax on NaN input should produce all NaNs: {gx_g:?}"
        );
    }

    #[test]
    fn slice_backward_single_element_huge_step_avoids_dilation() {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu).expect("x");
        let mut gb = GraphBuilder::new();
        let ix = gb.input(x.shape().clone(), DType::F32);
        // 1-element slice at index 2 with huge step (would OOM or overflow if dilated).
        let sl = gb.slice(ix, 0, 2, 5, 1_000_000_000).expect("slice");
        let loss = gb.reduce(ReduceOp::Sum, sl, vec![], false).expect("sum");
        let train =
            compile_training_graph(gb.finish(loss).expect("finish"), vec![0]).expect("compile");
        let (out_loss, grads, _) = train.run_step(&[&x]).expect("run_step");
        assert_close(
            "slice_huge_step_loss",
            &[out_loss.item_f32().expect("loss")],
            &[3.0],
            1e-6,
        );
        let gx = grads[0].as_ref().expect("grad").to_f32_vec().expect("vec");
        assert_close(
            "slice_huge_step_grad",
            &gx,
            &[0.0, 0.0, 1.0, 0.0, 0.0],
            1e-6,
        );
    }
}
