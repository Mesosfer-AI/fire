//! Ahead-of-Time (AOT) joint forward+backward graph compiler and executor.
//!
//! Takes a traced or manually constructed forward [`IrGraph`], applies full operator fusion
//! (`MatmulEpilogue` + `FusedChain`), performs differentiability and minimal saved-activation
//! analysis, lowers explicit reverse-mode backward rules for every supported [`IrOp`], and
//! computes joint forward+backward linear-scan memory planning statistics.

use fire_backend::{BinaryOp, CrossEntropyOpts, FusedStep, ReduceOp, SdpaOpts, UnaryOp};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::executor::{
    coerce_indices_to_i32, exec_ir_op, get_env, run_binary_op, run_matmul_any,
    run_matmul_epilogue_parts, run_unary_op, with_tensor_views,
};
use crate::fusion::optimize_graph;
use crate::ir::{
    infer_reduce_shape, infer_sdpa_shape, validate_sym_binding, IrGraph, IrOp, ValueId,
};
use crate::liveness::{plan_joint_intervals, JointInterval};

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
                _ => {
                    let mut any_diff = false;
                    node.for_each_operand(|dep| {
                        if dep < fwd_n && val_needs_grad[dep] {
                            any_diff = true;
                        }
                    });
                    any_diff && node.dtype.is_floating_point()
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
                        let y_restored = restore_reduced_shape(ty, in_shape, &resolved, *keepdim)?;
                        let eq_bool = tx.eq_tensor(&y_restored)?;
                        let one = scalar_const_like(1.0, tx)?;
                        let zero = scalar_const_like(0.0, tx)?;
                        let eq_mask = Tensor::where_cond(&eq_bool, &one, &zero)?;
                        let (cnt_shape, cnt_buf) = if dims.is_empty() {
                            eq_mask.with_view(|vm| {
                                fire_backend::run_reduce_dims(ReduceOp::Sum, vm, &[], true)
                            })?
                        } else {
                            eq_mask.with_view(|vm| {
                                fire_backend::run_reduce_dims(ReduceOp::Sum, vm, &resolved, true)
                            })?
                        };
                        let tie_count = Tensor::from_storage_buffer(cnt_buf, cnt_shape, tx.dtype());
                        let safe_cnt = run_clamp_op(&tie_count, Some(1.0), None)?;
                        let scaled_g = run_binary_op(BinaryOp::Div, &g_restored, &safe_cnt)?;
                        Tensor::where_cond(&eq_bool, &scaled_g, &zero)?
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
        IrOp::Input(_) | IrOp::Reshape { .. } | IrOp::Transpose { .. } => (Vec::new(), false),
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
    }
}

/// Computes `(shape, dtype)` for an auxiliary forward buffer saved for backward.
fn aux_buffer_spec(node: &crate::ir::IrNode) -> (Shape, DType) {
    match &node.op {
        IrOp::Sdpa { .. } if node.shape.rank() == 4 => (
            Shape::new(&[
                node.shape.dims()[0],
                node.shape.dims()[1],
                node.shape.dims()[2],
            ]),
            DType::F32,
        ),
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

fn scalar_const_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

fn run_clamp_op(x: &Tensor, min: Option<f64>, max: Option<f64>) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| fire_backend::run_clamp(vx, min, max))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        x.dtype(),
    ))
}

/// 100% device-native reverse-mode VJP for all 15 `UnaryOp` variants (zero CPU fallback on iGPU).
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
        other => Err(FireError::BackendError(format!(
            "AOT unary_backward not implemented for {other:?}"
        ))),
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
    use crate::trace::{trace_fn, trace_fn_sym};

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
}
