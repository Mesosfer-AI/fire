//! Graph compilation driver, kernel precompilation telemetry, and liveness-guided executor
//! supporting static, multi-output, and symbolic dynamic-shape execution.

use std::time::Instant;

use fire_backend::cpu::spatial_ext::{Conv3dParams, InterpolateMode};
use fire_backend::{
    BinaryOp, Conv1dParams, Conv2dParams, CrossEntropyOpts, GridSampleMode, GridSamplePaddingMode,
    Pool2dParams, ReduceOp, SdpaOpts, StorageBuffer, TensorView, UnaryOp,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::fusion::optimize_graph;
use crate::ir::{
    infer_adaptive_avg_pool2d_shape, infer_pad_shape, infer_reduce_shape, infer_sdpa_shape,
    norm_acc_dtype, validate_sym_binding, IrGraph, IrOp, IrPadMode, ValueId,
};
use crate::liveness::{plan_memory, MemoryPlan, MemoryPlanStats};

/// Telemetry captured during [`CompiledGraph::compile`].
#[derive(Debug, Clone)]
pub struct CompileReport {
    pub compile_phase_ms: f64,
    pub kernel_compile_ms: f64,
    pub kernel_cache_hit: bool,
    pub fused_groups: usize,
    pub memory_plan: MemoryPlanStats,
    pub device: Device,
}

/// Optimized, precompiled SSA computation graph ready for repeated low-overhead execution.
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    graph: IrGraph,
    plan: MemoryPlan,
    report: CompileReport,
    device: Device,
}

impl CompiledGraph {
    /// Optimizes `graph` (epilogue fusion + pointwise fusion + static liveness planning) and
    /// precompiles all fused kernels for `device`.
    pub fn compile(graph: IrGraph, device: Device) -> FireResult<Self> {
        let compile_start = Instant::now();
        let (opt_graph, fused_groups) = optimize_graph(graph);
        let plan = plan_memory(&opt_graph);

        let mut total_kernel_us = 0u64;
        let mut any_fused = false;
        let mut all_cache_hits = true;

        for node in &opt_graph.nodes {
            if let IrOp::FusedChain { steps, inputs } = &node.op {
                let (compile_us, cache_hit) =
                    fire_backend::precompile_fused_pointwise(steps, inputs.len(), device)?;
                total_kernel_us = total_kernel_us.saturating_add(compile_us);
                any_fused = true;
                all_cache_hits &= cache_hit;
            }
        }

        let kernel_compile_ms = total_kernel_us as f64 / 1000.0;
        let compile_phase_ms = compile_start.elapsed().as_secs_f64() * 1000.0;

        let report = CompileReport {
            compile_phase_ms,
            kernel_compile_ms,
            kernel_cache_hit: any_fused && all_cache_hits,
            fused_groups,
            memory_plan: plan.stats.clone(),
            device,
        };

        Ok(Self {
            graph: opt_graph,
            plan,
            report,
            device,
        })
    }

    /// Returns compilation timing, fusion count, kernel cache status, and memory plan stats.
    #[inline]
    pub fn report(&self) -> &CompileReport {
        &self.report
    }

    /// Returns the optimized SSA graph executed by this compiled plan.
    #[inline]
    pub fn optimized_graph(&self) -> &IrGraph {
        &self.graph
    }

    /// Returns the static liveness memory plan.
    #[inline]
    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.plan
    }

    /// Executes the compiled graph against positional `inputs` and returns its primary output.
    pub fn run(&self, inputs: &[&Tensor]) -> FireResult<Tensor> {
        let outs = self.run_multi(inputs)?;
        outs.into_iter().next().ok_or_else(|| {
            FireError::BackendError(format!(
                "CompiledGraph output ValueId {} was not materialized",
                self.graph.output
            ))
        })
    }

    /// Executes the compiled graph against statically matching `inputs`, releasing dead
    /// intermediates at their exact `last_use` step and returning all graph outputs.
    pub fn run_multi(&self, inputs: &[&Tensor]) -> FireResult<Vec<Tensor>> {
        if inputs.len() != self.graph.input_ids.len() {
            return Err(FireError::InvalidArgument(format!(
                "CompiledGraph expected {} inputs, got {}",
                self.graph.input_ids.len(),
                inputs.len()
            )));
        }

        let mut env: Vec<Option<Tensor>> = vec![None; self.graph.nodes.len()];
        for (slot, &val_id) in self.graph.input_ids.iter().enumerate() {
            let expected = &self.graph.nodes[val_id];
            let inp = inputs[slot];
            if inp.shape() != &expected.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "Graph input {slot} expected shape {}, got {}",
                    expected.shape,
                    inp.shape()
                )));
            }
            if inp.dtype() != expected.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Graph input {slot} expected dtype {}, got {}",
                    expected.dtype,
                    inp.dtype()
                )));
            }
            env[val_id] = Some(place_on_device(inp, self.device)?);
        }

        self.execute_env(&mut env, false)
    }

    /// Executes the compiled graph with runtime-rebound dynamic/symbolic input shapes while
    /// preserving the exact compiled topology, fused kernels, and static liveness schedule.
    pub fn run_dynamic(&self, inputs: &[&Tensor]) -> FireResult<Vec<Tensor>> {
        if inputs.len() != self.graph.input_ids.len() {
            return Err(FireError::InvalidArgument(format!(
                "CompiledGraph expected {} inputs, got {}",
                self.graph.input_ids.len(),
                inputs.len()
            )));
        }

        let input_shapes: Vec<&Shape> = inputs.iter().map(|t| t.shape()).collect();
        let _bindings = validate_sym_binding(&self.graph, &input_shapes)?;

        let mut env: Vec<Option<Tensor>> = vec![None; self.graph.nodes.len()];
        for (slot, &val_id) in self.graph.input_ids.iter().enumerate() {
            let expected = &self.graph.nodes[val_id];
            let inp = inputs[slot];
            if inp.dtype() != expected.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Graph input {slot} expected dtype {}, got {}",
                    expected.dtype,
                    inp.dtype()
                )));
            }
            env[val_id] = Some(place_on_device(inp, self.device)?);
        }

        self.execute_env(&mut env, true)
    }

    fn execute_env(&self, env: &mut [Option<Tensor>], dynamic: bool) -> FireResult<Vec<Tensor>> {
        // Disable autograd inside compiled forward execution so dead intermediates are never
        // retained by saved backward edges and return to the slab pool immediately on drop.
        no_grad(|| -> FireResult<()> {
            for (step_idx, node) in self.graph.nodes.iter().enumerate() {
                if matches!(node.op, IrOp::Input(_)) {
                    continue;
                }
                let target_shape = (!dynamic).then_some(&node.shape);
                let out = exec_ir_op(&node.op, env, target_shape, self.device)?;
                env[step_idx] = Some(out);
                for &dead_id in &self.plan.release_after_step[step_idx] {
                    env[dead_id] = None;
                }
            }
            Ok(())
        })?;

        fire_backend::synchronize(self.device)?;

        let out_ids = self.graph.outputs();
        let mut results = Vec::with_capacity(out_ids.len());
        for &out_id in out_ids {
            let t = env
                .get(out_id)
                .and_then(Option::as_ref)
                .cloned()
                .ok_or_else(|| {
                    FireError::BackendError(format!(
                        "CompiledGraph output ValueId {out_id} was not materialized"
                    ))
                })?;
            results.push(t);
        }
        Ok(results)
    }
}

#[inline]
fn place_on_device(t: &Tensor, device: Device) -> FireResult<Tensor> {
    if t.device() != device {
        t.to_device(device)
    } else {
        Ok(t.clone())
    }
}

pub(crate) fn get_env(env: &[Option<Tensor>], id: ValueId) -> FireResult<&Tensor> {
    env.get(id)
        .and_then(Option::as_ref)
        .ok_or_else(|| FireError::BackendError(format!("SSA ValueId {id} is not live")))
}

/// Executes a single SSA [`IrOp`] against live tensors in `env` on `device`.
///
/// When `target_shape` is `None`, output shapes are inferred dynamically from live operands.
pub(crate) fn exec_ir_op(
    op: &IrOp,
    env: &[Option<Tensor>],
    target_shape: Option<&Shape>,
    device: Device,
) -> FireResult<Tensor> {
    match op {
        IrOp::Input(slot) => Err(FireError::BackendError(format!(
            "Cannot execute IrOp::Input({slot}) as a compute op"
        ))),
        IrOp::Unary { op, x } => run_unary_op(*op, get_env(env, *x)?),
        IrOp::Binary { op, a, b } => {
            let ta = get_env(env, *a)?;
            let tb = get_env(env, *b)?;
            run_binary_op_with_shape(*op, ta, tb, target_shape)
        }
        IrOp::FusedChain {
            steps,
            inputs: inp_ids,
        } => {
            let mut owned_inputs = Vec::with_capacity(inp_ids.len());
            for &inp_id in inp_ids {
                owned_inputs.push(get_env(env, inp_id)?.contiguous()?);
            }
            let out_shape = match target_shape {
                Some(s) => s.clone(),
                None => {
                    let Some(first) = owned_inputs.first() else {
                        return Err(FireError::InvalidArgument(
                            "FusedChain must reference at least one input".into(),
                        ));
                    };
                    let mut shape = first.shape().clone();
                    for inp in &owned_inputs[1..] {
                        shape = Shape::broadcast(&shape, inp.shape())?;
                    }
                    shape
                }
            };
            let dtype = owned_inputs.first().map_or(DType::F32, Tensor::dtype);
            let refs: Vec<&Tensor> = owned_inputs.iter().collect();
            let (buf, _, _) = with_tensor_views(&refs, |views| {
                fire_backend::run_fused_pointwise(steps, views, &out_shape, device)
            })?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, dtype))
        }
        IrOp::Matmul { a, b } => run_matmul_any(get_env(env, *a)?, get_env(env, *b)?),
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            bias,
            activation,
        } => {
            let tl = get_env(env, *lhs)?;
            let tr = get_env(env, *rhs)?;
            let tb = match bias {
                Some(b_id) => Some(get_env(env, *b_id)?),
                None => None,
            };
            let (out, _) = run_matmul_epilogue_parts(tl, tr, tb, *activation, false)?;
            Ok(out)
        }
        IrOp::RmsNorm { x, weight, eps } => {
            let tx = get_env(env, *x)?;
            let tw = get_env(env, *weight)?;
            let buf = with_tensor_views(&[tx, tw], |vs| {
                fire_backend::run_rms_norm(vs[0], vs[1], *eps)
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                tx.shape().clone(),
                tx.dtype(),
            ))
        }
        IrOp::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let tb = get_env(env, *bias)?;
            let buf = with_tensor_views(&[tx, tw, tb], |vs| {
                fire_backend::run_layer_norm(vs[0], vs[1], vs[2], *eps)
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                tx.shape().clone(),
                tx.dtype(),
            ))
        }
        IrOp::Softmax { x, dim } => {
            let tx = get_env(env, *x)?;
            let d = tx.shape().resolve_dim(*dim)?;
            let buf = tx.with_view(|vx| fire_backend::run_softmax(vx, d, false))?;
            Ok(Tensor::from_storage_buffer(
                buf,
                tx.shape().clone(),
                tx.dtype(),
            ))
        }
        IrOp::Reshape {
            input,
            target_shape: spec,
        } => get_env(env, *input)?.reshape_signed(spec),
        IrOp::Transpose { input, dim0, dim1 } => get_env(env, *input)?.transpose(*dim0, *dim1),
        IrOp::Reduce {
            op,
            input,
            dims,
            keepdim,
        } => {
            let tx = get_env(env, *input)?;
            let (_, resolved) = infer_reduce_shape(tx.shape(), dims, *keepdim, *op)?;
            let (out_shape, buf) = if dims.is_empty() {
                tx.with_view(|vx| fire_backend::run_reduce_dims(*op, vx, &[], *keepdim))?
            } else if resolved.len() == 1 {
                let d = resolved[0];
                tx.with_view(|vx| fire_backend::run_reduce(*op, vx, d, *keepdim))?
            } else {
                tx.with_view(|vx| fire_backend::run_reduce_dims(*op, vx, &resolved, *keepdim))?
            };
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::Embedding { weight, indices } => {
            let tw = get_env(env, *weight)?;
            let ti = coerce_indices_to_i32(get_env(env, *indices)?, "embedding")?;
            let (out_shape, buf) =
                with_tensor_views(&[tw, &ti], |vs| fire_backend::run_embedding(vs[0], vs[1]))?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, tw.dtype()))
        }
        IrOp::Sdpa {
            q,
            k,
            v,
            is_causal,
            enable_gqa,
        } => {
            let tq = get_env(env, *q)?;
            let tk = get_env(env, *k)?;
            let tv = get_env(env, *v)?;
            let out_shape = infer_sdpa_shape(tq.shape(), tk.shape(), tv.shape(), *enable_gqa)?;
            let buf = if *enable_gqa {
                let opts = SdpaOpts {
                    is_causal: *is_causal,
                    enable_gqa: true,
                    window_size: None,
                    scale: None,
                };
                let (out_buf, _lse) = with_tensor_views(&[tq, tk, tv], |vs| {
                    fire_backend::run_sdpa_ext(vs[0], vs[1], vs[2], opts)
                })?;
                out_buf
            } else {
                with_tensor_views(&[tq, tk, tv], |vs| {
                    fire_backend::run_sdpa(vs[0], vs[1], vs[2], *is_causal)
                })?
            };
            Ok(Tensor::from_storage_buffer(buf, out_shape, tq.dtype()))
        }
        IrOp::CrossEntropy { logits, targets } => {
            let tl = get_env(env, *logits)?;
            let tt = coerce_indices_to_i32(get_env(env, *targets)?, "cross_entropy")?;
            let (out_shape, buf) = with_tensor_views(&[tl, &tt], |vs| {
                fire_backend::run_cross_entropy_ext(vs[0], vs[1], CrossEntropyOpts::default())
            })?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, tl.dtype()))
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
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let params = Conv1dParams {
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            };
            let (out_shape, buf) = match bias {
                Some(b_id) => {
                    let tb = get_env(env, *b_id)?;
                    with_tensor_views(&[tx, tw, tb], |vs| {
                        fire_backend::run_conv1d(vs[0], vs[1], Some(vs[2]), params)
                    })?
                }
                None => with_tensor_views(&[tx, tw], |vs| {
                    fire_backend::run_conv1d(vs[0], vs[1], None, params)
                })?,
            };
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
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
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let params = Conv2dParams {
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            };
            let (out_shape, buf) = match bias {
                Some(b_id) => {
                    let tb = get_env(env, *b_id)?;
                    with_tensor_views(&[tx, tw, tb], |vs| {
                        fire_backend::run_conv2d(vs[0], vs[1], Some(vs[2]), params)
                    })?
                }
                None => with_tensor_views(&[tx, tw], |vs| {
                    fire_backend::run_conv2d(vs[0], vs[1], None, params)
                })?,
            };
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::MaxPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            let tx = get_env(env, *input)?;
            let params = Pool2dParams {
                kernel_size: *kernel_size,
                stride: *stride,
                padding: *padding,
                count_include_pad: false,
            };
            let (out_shape, val_buf, _idx_buf) =
                tx.with_view(|vx| fire_backend::run_max_pool2d(vx, params))?;
            Ok(Tensor::from_storage_buffer(val_buf, out_shape, tx.dtype()))
        }
        IrOp::AvgPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            let tx = get_env(env, *input)?;
            let params = Pool2dParams {
                kernel_size: *kernel_size,
                stride: *stride,
                padding: *padding,
                count_include_pad: true,
            };
            let (out_shape, buf) = tx.with_view(|vx| fire_backend::run_avg_pool2d(vx, params))?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::AdaptiveAvgPool2d { input, output_size } => {
            run_adaptive_avg_pool2d_fwd(get_env(env, *input)?, *output_size)
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        } => {
            let tx = get_env(env, *input)?;
            let tw = weight.map(|id| get_env(env, id)).transpose()?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            let trm = running_mean.map(|id| get_env(env, id)).transpose()?;
            let trv = running_var.map(|id| get_env(env, id)).transpose()?;
            run_batch_norm2d_fwd(tx, tw, tb, trm, trv, *training, *momentum, *eps)
        }
        IrOp::GroupNorm {
            input,
            weight,
            bias,
            num_groups,
            eps,
        } => {
            let tx = get_env(env, *input)?;
            let tw = weight.map(|id| get_env(env, id)).transpose()?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            run_group_norm_fwd(tx, tw, tb, *num_groups, *eps)
        }
        IrOp::Pad {
            input,
            pad,
            mode,
            value,
        } => run_pad_fwd(get_env(env, *input)?, pad, *mode, *value),
        IrOp::Clamp { input, min, max } => run_clamp_op(get_env(env, *input)?, *min, *max),
        IrOp::Where { condition, x, y } => Tensor::where_cond(
            get_env(env, *condition)?,
            get_env(env, *x)?,
            get_env(env, *y)?,
        ),
        IrOp::Gather { input, dim, index } => {
            get_env(env, *input)?.gather(*dim, get_env(env, *index)?)
        }
        IrOp::IndexSelect { input, dim, index } => {
            get_env(env, *input)?.index_select(*dim, get_env(env, *index)?)
        }
        IrOp::LeakyRelu { x, negative_slope } => {
            let tx = get_env(env, *x)?;
            let pos = tx.gt_scalar(0.0)?;
            let slope = scalar_const_like(*negative_slope, tx)?;
            let neg_part = run_binary_op(BinaryOp::Mul, tx, &slope)?;
            Tensor::where_cond(&pos, tx, &neg_part)
        }
        IrOp::Elu { x, alpha } => {
            let tx = get_env(env, *x)?;
            let pos = tx.gt_scalar(0.0)?;
            let zero = scalar_const_like(0.0, tx)?;
            let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
            let alpha_t = scalar_const_like(*alpha, tx)?;
            let expm1_neg = run_unary_op(UnaryOp::Expm1, &x_neg)?;
            let neg_part = run_binary_op(BinaryOp::Mul, &alpha_t, &expm1_neg)?;
            Tensor::where_cond(&pos, tx, &neg_part)
        }
        IrOp::Selu { x } => {
            let tx = get_env(env, *x)?;
            let pos = tx.gt_scalar(0.0)?;
            let zero = scalar_const_like(0.0, tx)?;
            let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
            let scale_t = scalar_const_like(SELU_SCALE, tx)?;
            let sa_t = scalar_const_like(SELU_SCALE * SELU_ALPHA, tx)?;
            let pos_part = run_binary_op(BinaryOp::Mul, tx, &scale_t)?;
            let expm1_neg = run_unary_op(UnaryOp::Expm1, &x_neg)?;
            let neg_part = run_binary_op(BinaryOp::Mul, &sa_t, &expm1_neg)?;
            Tensor::where_cond(&pos, &pos_part, &neg_part)
        }
        IrOp::Mish { x } => {
            let tx = get_env(env, *x)?;
            let sp = run_softplus_fwd(tx, 1.0, 20.0)?;
            let t = run_unary_op(UnaryOp::Tanh, &sp)?;
            run_binary_op(BinaryOp::Mul, tx, &t)
        }
        IrOp::Hardswish { x } => {
            let tx = get_env(env, *x)?;
            let le_neg3 = tx.le_scalar(-3.0)?;
            let ge_pos3 = tx.ge_scalar(3.0)?;
            let zero = scalar_const_like(0.0, tx)?;
            let three = scalar_const_like(3.0, tx)?;
            let inv6 = scalar_const_like(1.0 / 6.0, tx)?;
            let xp3 = run_binary_op(BinaryOp::Add, tx, &three)?;
            let mid = run_binary_op(
                BinaryOp::Mul,
                &run_binary_op(BinaryOp::Mul, tx, &xp3)?,
                &inv6,
            )?;
            let hi_or_mid = Tensor::where_cond(&ge_pos3, tx, &mid)?;
            Tensor::where_cond(&le_neg3, &zero, &hi_or_mid)
        }
        IrOp::Hardsigmoid { x } => {
            let tx = get_env(env, *x)?;
            let le_neg3 = tx.le_scalar(-3.0)?;
            let ge_pos3 = tx.ge_scalar(3.0)?;
            let zero = scalar_const_like(0.0, tx)?;
            let one = scalar_const_like(1.0, tx)?;
            let three = scalar_const_like(3.0, tx)?;
            let inv6 = scalar_const_like(1.0 / 6.0, tx)?;
            let mid = run_binary_op(
                BinaryOp::Mul,
                &run_binary_op(BinaryOp::Add, tx, &three)?,
                &inv6,
            )?;
            let hi_or_mid = Tensor::where_cond(&ge_pos3, &one, &mid)?;
            Tensor::where_cond(&le_neg3, &zero, &hi_or_mid)
        }
        IrOp::Softplus { x, beta, threshold } => {
            run_softplus_fwd(get_env(env, *x)?, *beta, *threshold)
        }
        IrOp::MseLoss { input, target } => {
            let diff = run_binary_op(BinaryOp::Sub, get_env(env, *input)?, get_env(env, *target)?)?;
            let sq = run_unary_op(UnaryOp::Square, &diff)?;
            run_global_reduce(&sq, ReduceOp::Mean)
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            let ti = get_env(env, *input)?;
            let tt = get_env(env, *target)?;
            let dt = DType::promote(ti.dtype(), tt.dtype());
            let x = cast_if_needed(ti, dt)?;
            let t = cast_if_needed(tt, dt)?;
            let relu_x = run_unary_op(UnaryOp::Relu, &x)?;
            let xt = run_binary_op(BinaryOp::Mul, &x, &t)?;
            let neg_abs_x = run_unary_op(UnaryOp::Neg, &run_unary_op(UnaryOp::Abs, &x)?)?;
            let log_term = run_unary_op(UnaryOp::Log1p, &run_unary_op(UnaryOp::Exp, &neg_abs_x)?)?;
            let elem = run_binary_op(
                BinaryOp::Add,
                &run_binary_op(BinaryOp::Sub, &relu_x, &xt)?,
                &log_term,
            )?;
            run_global_reduce(&elem, ReduceOp::Mean)
        }
        IrOp::KlDivLoss {
            input,
            target,
            batchmean,
            log_target,
        } => {
            let ti = get_env(env, *input)?;
            let tt = get_env(env, *target)?;
            let dt = DType::promote(ti.dtype(), tt.dtype());
            let x = cast_if_needed(ti, dt)?;
            let t = cast_if_needed(tt, dt)?;
            let elem = if *log_target {
                let exp_t = run_unary_op(UnaryOp::Exp, &t)?;
                let diff = run_binary_op(BinaryOp::Sub, &t, &x)?;
                run_binary_op(BinaryOp::Mul, &exp_t, &diff)?
            } else {
                let is_zero = t.eq_scalar(0.0)?;
                let one = scalar_const_like(1.0, &t)?;
                let zero = scalar_const_like(0.0, &t)?;
                let safe_t = Tensor::where_cond(&is_zero, &one, &t)?;
                let log_t = run_unary_op(UnaryOp::Log, &safe_t)?;
                let diff = run_binary_op(BinaryOp::Sub, &log_t, &x)?;
                let prod = run_binary_op(BinaryOp::Mul, &t, &diff)?;
                Tensor::where_cond(&is_zero, &zero, &prod)?
            };
            if *batchmean {
                let Some(&batch) = ti.dims().first() else {
                    return Err(FireError::InvalidArgument(
                        "KlDivLoss with batchmean=true requires input rank >= 1".into(),
                    ));
                };
                let total = run_global_reduce(&elem, ReduceOp::Sum)?;
                let batch_t = scalar_const_like(batch as f64, &total)?;
                run_binary_op(BinaryOp::Div, &total, &batch_t)
            } else {
                run_global_reduce(&elem, ReduceOp::Mean)
            }
        }
        IrOp::Permute { input, dims } => get_env(env, *input)?.permute(dims),
        IrOp::Slice {
            input,
            dim,
            start,
            end,
            step,
        } => {
            let d = dim_usize_to_isize(*dim, "Slice")?;
            let s = (*start).min(isize::MAX as usize) as isize;
            let e = (*end).min(isize::MAX as usize) as isize;
            get_env(env, *input)?.slice(d, Some(s), Some(e), *step)
        }
        IrOp::Select { input, dim, index } => {
            let d = dim_usize_to_isize(*dim, "Select")?;
            let idx = isize::try_from(*index).map_err(|_| {
                FireError::InvalidArgument(format!("Select: index {index} exceeds isize::MAX"))
            })?;
            get_env(env, *input)?.select(d, idx)
        }
        IrOp::Unsqueeze { input, dim } => {
            let d = dim_usize_to_isize(*dim, "Unsqueeze")?;
            get_env(env, *input)?.unsqueeze(d)
        }
        IrOp::Squeeze { input, dim } => {
            let tx = get_env(env, *input)?;
            match dim {
                Some(d) => tx.squeeze_dim(dim_usize_to_isize(*d, "Squeeze")?),
                None => tx.squeeze(),
            }
        }
        IrOp::Cat { inputs, dim } => {
            let d = dim_usize_to_isize(*dim, "Cat")?;
            let mut refs = Vec::with_capacity(inputs.len());
            for &id in inputs {
                refs.push(get_env(env, id)?);
            }
            Tensor::cat(&refs, d)
        }
        IrOp::Stack { inputs, dim } => {
            let d = dim_usize_to_isize(*dim, "Stack")?;
            let mut refs = Vec::with_capacity(inputs.len());
            for &id in inputs {
                refs.push(get_env(env, id)?);
            }
            Tensor::stack(&refs, d)
        }
        IrOp::LogSoftmax { input, dim } => {
            let tx = get_env(env, *input)?;
            let d = tx
                .shape()
                .resolve_dim(dim_usize_to_isize(*dim, "LogSoftmax")?)?;
            let buf = tx.with_view(|vx| fire_backend::run_softmax(vx, d, true))?;
            Ok(Tensor::from_storage_buffer(
                buf,
                tx.shape().clone(),
                tx.dtype(),
            ))
        }
        IrOp::LogSumExp {
            input,
            dims,
            keepdim,
        } => {
            let dims_isize = dims_usize_to_isize(dims, "LogSumExp")?;
            get_env(env, *input)?.logsumexp(&dims_isize, *keepdim)
        }
        IrOp::Amax {
            input,
            dims,
            keepdim,
        } => {
            let dims_isize = dims_usize_to_isize(dims, "Amax")?;
            get_env(env, *input)?.amax(&dims_isize, *keepdim)
        }
        IrOp::Amin {
            input,
            dims,
            keepdim,
        } => {
            let dims_isize = dims_usize_to_isize(dims, "Amin")?;
            get_env(env, *input)?.amin(&dims_isize, *keepdim)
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
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let params = Conv3dParams {
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            };
            let (out_shape, buf) = match bias {
                Some(b_id) => {
                    let tb = get_env(env, *b_id)?;
                    with_tensor_views(&[tx, tw, tb], |vs| {
                        fire_backend::cpu::spatial_ext::run_conv3d(
                            vs[0],
                            vs[1],
                            Some(vs[2]),
                            params,
                        )
                    })?
                }
                None => with_tensor_views(&[tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv3d(vs[0], vs[1], None, params)
                })?,
            };
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::Interpolate {
            input,
            out_h,
            out_w,
            mode,
            align_corners,
        } => {
            let tx = get_env(env, *input)?;
            let interp_mode = decode_interpolate_mode(*mode)?;
            let (out_shape, buf) = tx.with_view(|vx| {
                fire_backend::cpu::spatial_ext::run_interpolate(
                    vx,
                    &[*out_h, *out_w],
                    interp_mode,
                    *align_corners,
                )
            })?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::GridSample {
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
        } => {
            let tx = get_env(env, *input)?;
            let tg = get_env(env, *grid)?;
            let gs_mode = decode_grid_sample_mode(*mode)?;
            let gs_pad = decode_grid_sample_padding_mode(*padding_mode)?;
            let (out_shape, buf) = with_tensor_views(&[tx, tg], |vs| {
                fire_backend::run_grid_sample(vs[0], vs[1], gs_mode, gs_pad, *align_corners)
            })?;
            Ok(Tensor::from_storage_buffer(buf, out_shape, tx.dtype()))
        }
        IrOp::Addcmul {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            let ti = get_env(env, *input)?;
            let t1 = get_env(env, *tensor1)?;
            let t2 = get_env(env, *tensor2)?;
            let dt = DType::promote(ti.dtype(), DType::promote(t1.dtype(), t2.dtype()));
            let ti_c = cast_if_needed(ti, dt)?;
            let t1_c = cast_if_needed(t1, dt)?;
            let t2_c = cast_if_needed(t2, dt)?;
            ti_c.addcmul(&t1_c, &t2_c, *value)
        }
        IrOp::GroupedMm { .. }
        | IrOp::ScaledGroupedMm { .. }
        | IrOp::RoPE { .. }
        | IrOp::LinearCrossEntropy { .. }
        | IrOp::FlexAttention { .. }
        | IrOp::ConvTranspose1d { .. }
        | IrOp::ConvTranspose2d { .. }
        | IrOp::ConvTranspose3d { .. }
        | IrOp::InstanceNorm { .. }
        | IrOp::AdaptiveMaxPool2d { .. }
        | IrOp::AffineGrid { .. }
        | IrOp::Cdist { .. }
        | IrOp::Kron { .. }
        | IrOp::Unfold { .. }
        | IrOp::Cumsum { .. }
        | IrOp::Topk { .. }
        | IrOp::ScatterAdd { .. }
        | IrOp::Triu { .. }
        | IrOp::Tril { .. }
        | IrOp::MaskedFill { .. }
        | IrOp::Roll { .. }
        | IrOp::Flip { .. }
        | IrOp::RepeatInterleave { .. }
        | IrOp::Addcdiv { .. } => crate::executor_wave14::exec_wave14_op(op, env),
    }
}

/// Runs a native device unary op without autograd tracking.
pub(crate) fn run_unary_op(op: UnaryOp, x: &Tensor) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| fire_backend::run_unary(op, vx))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        x.dtype(),
    ))
}

/// Runs a native device binary op with automatic broadcasting and dtype promotion.
pub(crate) fn run_binary_op(op: BinaryOp, a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    run_binary_op_with_shape(op, a, b, None)
}

fn run_binary_op_with_shape(
    op: BinaryOp,
    a: &Tensor,
    b: &Tensor,
    target_shape: Option<&Shape>,
) -> FireResult<Tensor> {
    let out_shape = match target_shape {
        Some(s) => s.clone(),
        None => Shape::broadcast(a.shape(), b.shape())?,
    };
    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let a_cast = if a.dtype() == out_dtype {
        a.clone()
    } else {
        a.to_dtype(out_dtype)?
    };
    let b_cast = if b.dtype() == out_dtype {
        b.clone()
    } else {
        b.to_dtype(out_dtype)?
    };
    let buf = with_tensor_views(&[&a_cast, &b_cast], |vs| {
        fire_backend::run_binary(op, vs[0], vs[1], &out_shape)
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, out_dtype))
}

/// Runs 2D/3D tiled `run_matmul` or general N-D broadcast `run_matmul_nd` on `a.device()`.
pub(crate) fn run_matmul_any(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let a_cast = if a.dtype() == out_dtype {
        a.clone()
    } else {
        a.to_dtype(out_dtype)?
    };
    let b_cast = if b.dtype() == out_dtype {
        b.clone()
    } else {
        b.to_dtype(out_dtype)?
    };
    let fast_2d3d = a_cast.rank() == b_cast.rank()
        && (a_cast.rank() == 2 || (a_cast.rank() == 3 && a_cast.dims()[0] == b_cast.dims()[0]));
    let (out_shape, buf) = with_tensor_views(&[&a_cast, &b_cast], |vs| {
        if fast_2d3d {
            fire_backend::run_matmul(vs[0], vs[1])
        } else {
            fire_backend::run_matmul_nd(vs[0], vs[1])
        }
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, out_dtype))
}

/// Executes `MatmulEpilogue` (`lhs @ rhs (+ bias) -> optional activation`), optionally
/// returning the pre-activation `z` tensor for AOT backward rules.
pub(crate) fn run_matmul_epilogue_parts(
    lhs: &Tensor,
    rhs: &Tensor,
    bias: Option<&Tensor>,
    activation: Option<UnaryOp>,
    keep_pre_act: bool,
) -> FireResult<(Tensor, Option<Tensor>)> {
    let pre_act = match bias {
        Some(b) => {
            let can_use_addmm = lhs.rank() == 2
                && rhs.rank() == 2
                && b.rank() <= 2
                && lhs.dtype() == rhs.dtype()
                && lhs.dtype() == b.dtype()
                && Shape::broadcast(&Shape::new(&[lhs.dims()[0], rhs.dims()[1]]), b.shape())
                    .is_ok_and(|s| s.dims() == [lhs.dims()[0], rhs.dims()[1]]);
            if can_use_addmm {
                let (out_shape, buf) = with_tensor_views(&[b, lhs, rhs], |vs| {
                    fire_backend::run_addmm(vs[0], vs[1], vs[2], 1.0, 1.0)
                })?;
                Tensor::from_storage_buffer(buf, out_shape, lhs.dtype())
            } else {
                let mm = run_matmul_any(lhs, rhs)?;
                run_binary_op(BinaryOp::Add, &mm, b)?
            }
        }
        None => run_matmul_any(lhs, rhs)?,
    };

    if let Some(act) = activation {
        let out = run_unary_op(act, &pre_act)?;
        let saved = keep_pre_act.then_some(pre_act);
        Ok((out, saved))
    } else {
        Ok((pre_act, None))
    }
}

/// Exact PyTorch SELU constants (`Klambauer et al. 2017`).
pub(crate) const SELU_ALPHA: f64 = 1.673_263_242_354_377_3;
pub(crate) const SELU_SCALE: f64 = 1.050_700_987_355_480_5;

#[inline]
pub(crate) fn cast_if_needed(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(target_dtype)
    }
}

pub(crate) fn scalar_const_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

pub(crate) fn run_clamp_op(x: &Tensor, min: Option<f64>, max: Option<f64>) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| fire_backend::run_clamp(vx, min, max))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        x.dtype(),
    ))
}

pub(crate) fn run_global_reduce(x: &Tensor, op: ReduceOp) -> FireResult<Tensor> {
    let (out_shape, buf) = x.with_view(|vx| fire_backend::run_reduce_dims(op, vx, &[], false))?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, x.dtype()))
}

pub(crate) fn run_softplus_fwd(x: &Tensor, beta: f64, threshold: f64) -> FireResult<Tensor> {
    let beta_t = scalar_const_like(beta, x)?;
    let bx = run_binary_op(BinaryOp::Mul, x, &beta_t)?;
    let above = bx.gt_scalar(threshold)?;
    let zero = scalar_const_like(0.0, x)?;
    let safe_bx = Tensor::where_cond(&above, &zero, &bx)?;
    let relu_bx = run_unary_op(UnaryOp::Relu, &safe_bx)?;
    let neg_abs_bx = run_unary_op(UnaryOp::Neg, &run_unary_op(UnaryOp::Abs, &safe_bx)?)?;
    let exp_neg_abs = run_unary_op(UnaryOp::Exp, &neg_abs_bx)?;
    let log1p_exp = run_unary_op(UnaryOp::Log1p, &exp_neg_abs)?;
    let numer = run_binary_op(BinaryOp::Add, &relu_bx, &log1p_exp)?;
    let sp = run_binary_op(BinaryOp::Div, &numer, &beta_t)?;
    Tensor::where_cond(&above, x, &sp)
}

/// Builds the 1D separable adaptive average pooling matrix matching PyTorch `adaptive_avg_pool2d`.
///
/// When `transpose == false`, returns `[out_size, in_size]` (`M_h`);
/// when `transpose == true`, returns `[in_size, out_size]` (`M_w`).
pub(crate) fn build_adaptive_pool_1d_matrix(
    in_size: usize,
    out_size: usize,
    transpose: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let (rows, cols) = if transpose {
        (in_size, out_size)
    } else {
        (out_size, in_size)
    };
    if device == Device::Meta {
        return Tensor::zeros(&[rows, cols], dtype, Device::Meta);
    }
    let mut vals = vec![0.0f64; rows * cols];
    for o in 0..out_size {
        let start = (o * in_size) / out_size;
        let end = ((o + 1) * in_size).div_ceil(out_size);
        let len = end.saturating_sub(start).max(1);
        let w = 1.0 / len as f64;
        for i in start..end {
            if transpose {
                vals[i * out_size + o] = w;
            } else {
                vals[o * in_size + i] = w;
            }
        }
    }
    if dtype == DType::F64 {
        Tensor::from_f64(&vals, &[rows, cols], device)
    } else {
        let f32_vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32_vals, &[rows, cols], device)?;
        cast_if_needed(&t, dtype)
    }
}

/// Executes 3D/4D `AdaptiveAvgPool2d` forward matching PyTorch `torch.nn.functional.adaptive_avg_pool2d`.
pub(crate) fn run_adaptive_avg_pool2d_fwd(
    x: &Tensor,
    output_size: [usize; 2],
) -> FireResult<Tensor> {
    let out_shape = infer_adaptive_avg_pool2d_shape(x.shape(), output_size)?;
    let rank = x.rank();
    let dims = x.dims();
    let (h_in, w_in) = (dims[rank - 2], dims[rank - 1]);
    let [oh, ow] = output_size;

    if out_shape.numel() == 0 || x.device() == Device::Meta {
        return Tensor::zeros(out_shape.dims(), x.dtype(), x.device());
    }
    if oh == 1 && ow == 1 {
        let (r_shape, buf) = x.with_view(|vx| {
            fire_backend::run_reduce_dims(ReduceOp::Mean, vx, &[rank - 2, rank - 1], true)
        })?;
        return Ok(Tensor::from_storage_buffer(buf, r_shape, x.dtype()));
    }
    if h_in == oh && w_in == ow {
        return x.contiguous();
    }
    if rank == 4 && h_in.is_multiple_of(oh) && w_in.is_multiple_of(ow) {
        let params = Pool2dParams {
            kernel_size: [h_in / oh, w_in / ow],
            stride: [h_in / oh, w_in / ow],
            padding: [0, 0],
            count_include_pad: true,
        };
        let (p_shape, buf) = x.with_view(|vx| fire_backend::run_avg_pool2d(vx, params))?;
        return Ok(Tensor::from_storage_buffer(buf, p_shape, x.dtype()));
    }

    let m_w = build_adaptive_pool_1d_matrix(w_in, ow, true, x.dtype(), x.device())?;
    let m_h = build_adaptive_pool_1d_matrix(h_in, oh, false, x.dtype(), x.device())?;
    let tmp = run_matmul_any(x, &m_w)?;
    run_matmul_any(&m_h, &tmp)
}

/// Executes `BatchNorm2d` forward matching `torch.nn.functional.batch_norm`, updating optional
/// `running_mean` and `running_var` in place when `training == true`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batch_norm2d_fwd(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "BatchNorm2d expects 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let m = n.saturating_mul(h).saturating_mul(w);
    if training && (c == 0 || m == 0 || (m <= 1 && running_var.is_some())) {
        return Err(FireError::InvalidArgument(format!(
            "BatchNorm2d requires C > 0 and N*H*W > 1 during training, got {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let x_acc = cast_if_needed(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;

    let (mean_4d, invstd_4d) = if training {
        let x_ch = x_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;
        let mean_c = x_ch.mean_dim(1, false)?;
        let centered = x_ch.sub(&mean_c.unsqueeze(1)?)?;
        let biased_var_c = centered.mul(&centered)?.mean_dim(1, false)?;

        if running_mean.is_some() || running_var.is_some() {
            let mom_t = Tensor::full_with_dtype(&[1], f64::from(momentum), acc_dtype, x.device())?;
            let keep_t =
                Tensor::full_with_dtype(&[1], 1.0 - f64::from(momentum), acc_dtype, x.device())?;
            if let Some(rm) = running_mean {
                let rm_acc = cast_if_needed(&rm.detach(), acc_dtype)?;
                let next_mean = rm_acc.mul(&keep_t)?.add(&mean_c.mul(&mom_t)?)?;
                rm.copy_(&cast_if_needed(&next_mean, rm.dtype())?)?;
            }
            if let Some(rv) = running_var {
                let bessel = (m as f64) / ((m - 1) as f64);
                let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                let unbiased_var = biased_var_c.mul(&bessel_t)?;
                let rv_acc = cast_if_needed(&rv.detach(), acc_dtype)?;
                let next_var = rv_acc.mul(&keep_t)?.add(&unbiased_var.mul(&mom_t)?)?;
                rv.copy_(&cast_if_needed(&next_var, rv.dtype())?)?;
            }
        }

        let invstd_c = biased_var_c.add(&eps_t)?.rsqrt()?;
        (
            mean_c.reshape(&[1, c, 1, 1])?,
            invstd_c.reshape(&[1, c, 1, 1])?,
        )
    } else {
        let rm = running_mean.ok_or_else(|| {
            FireError::InvalidArgument(
                "BatchNorm2d in eval mode (training=false) requires running_mean".into(),
            )
        })?;
        let rv = running_var.ok_or_else(|| {
            FireError::InvalidArgument(
                "BatchNorm2d in eval mode (training=false) requires running_var".into(),
            )
        })?;
        let rm_acc = cast_if_needed(&rm.detach(), acc_dtype)?;
        let rv_acc = cast_if_needed(&rv.detach(), acc_dtype)?;
        (
            rm_acc.reshape(&[1, c, 1, 1])?,
            rv_acc.add(&eps_t)?.rsqrt()?.reshape(&[1, c, 1, 1])?,
        )
    };

    let mut out = x_acc.sub(&mean_4d)?.mul(&invstd_4d)?;
    if let Some(wt) = weight {
        let wt_acc = cast_if_needed(wt, acc_dtype)?;
        out = out.mul(&wt_acc.reshape(&[1, c, 1, 1])?)?;
    }
    if let Some(bi) = bias {
        let bi_acc = cast_if_needed(bi, acc_dtype)?;
        out = out.add(&bi_acc.reshape(&[1, c, 1, 1])?)?;
    }
    cast_if_needed(&out, x_dtype)
}

/// Executes `GroupNorm` forward matching `torch.nn.functional.group_norm`.
pub(crate) fn run_group_norm_fwd(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    num_groups: usize,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "GroupNorm expects rank >= 2 [N, C, ...], got {}",
            x.shape()
        )));
    }
    let (n, c) = (x.dims()[0], x.dims()[1]);
    if num_groups == 0 || c == 0 || !c.is_multiple_of(num_groups) {
        return Err(FireError::InvalidArgument(format!(
            "GroupNorm requires C ({c}) > 0 divisible by num_groups ({num_groups}) > 0"
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let spatial: usize = x.dims()[2..].iter().copied().product();
    let group_elems = (c / num_groups) * spatial;

    let x_acc = cast_if_needed(x, acc_dtype)?;
    let x_grouped = x_acc.reshape(&[n, num_groups, group_elems])?;
    let mean = x_grouped.mean_dim(2, true)?;
    let centered = x_grouped.sub(&mean)?;
    let var = centered.mul(&centered)?.mean_dim(2, true)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;
    let invstd = var.add(&eps_t)?.rsqrt()?;
    let mut out = centered.mul(&invstd)?.reshape(x.dims())?;

    if weight.is_some() || bias.is_some() {
        let mut affine_dims = vec![1usize; x.rank()];
        affine_dims[1] = c;
        if let Some(wt) = weight {
            let wt_acc = cast_if_needed(wt, acc_dtype)?;
            out = out.mul(&wt_acc.reshape(&affine_dims)?)?;
        }
        if let Some(bi) = bias {
            let bi_acc = cast_if_needed(bi, acc_dtype)?;
            out = out.add(&bi_acc.reshape(&affine_dims)?)?;
        }
    }
    cast_if_needed(&out, x_dtype)
}

/// Builds the 1D source-index map for one axis padded with `Reflect`, `Replicate`, or `Circular`.
pub(crate) fn build_pad_axis_indices(
    in_len: usize,
    left: isize,
    right: isize,
    mode: IrPadMode,
) -> FireResult<Vec<i32>> {
    let in_sz = in_len as i128;
    let l = left as i128;
    let r = right as i128;
    let out_len_i = in_sz + l + r;
    if out_len_i < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Pad ({left}, {right}) produces negative size for dim length {in_len}"
        )));
    }
    let out_len = out_len_i as usize;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    if in_len == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{mode:?} padding requires non-empty input dimension"
        )));
    }
    let mut out = Vec::with_capacity(out_len);
    for j in 0..out_len {
        let s = j as i128 - l;
        let mapped = match mode {
            IrPadMode::Reflect => {
                if s < 0 {
                    -s
                } else if s >= in_sz {
                    2 * (in_sz - 1) - s
                } else {
                    s
                }
            }
            IrPadMode::Replicate => s.clamp(0, in_sz - 1),
            IrPadMode::Circular => s.rem_euclid(in_sz),
            IrPadMode::Constant => {
                return Err(FireError::InvalidArgument(
                    "build_pad_axis_indices called for IrPadMode::Constant".into(),
                ));
            }
        };
        if mapped < 0 || mapped >= in_sz {
            return Err(FireError::OutOfBounds(format!(
                "{mode:?} pad index {mapped} out of bounds for dim length {in_len}"
            )));
        }
        let idx_i32 = i32::try_from(mapped)
            .map_err(|_| FireError::OutOfBounds(format!("Pad index {mapped} exceeds I32 range")))?;
        out.push(idx_i32);
    }
    Ok(out)
}

/// Executes N-D padding for all four [`IrPadMode`] variants (`Constant`, `Reflect`, `Replicate`, `Circular`).
pub(crate) fn run_pad_fwd(
    x: &Tensor,
    pad: &[isize],
    mode: IrPadMode,
    value: f64,
) -> FireResult<Tensor> {
    let out_shape = infer_pad_shape(x.shape(), pad, mode)?;
    if mode == IrPadMode::Constant {
        let (p_shape, buf) = x.with_view(|vx| fire_backend::run_pad(vx, pad, value))?;
        return Ok(Tensor::from_storage_buffer(buf, p_shape, x.dtype()));
    }
    if out_shape.numel() == 0 || x.device() == Device::Meta {
        return Tensor::zeros(out_shape.dims(), x.dtype(), x.device());
    }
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
        let idx_vals = build_pad_axis_indices(cur.dims()[axis], left, right, mode)?;
        let mut idx_shape = vec![1usize; rank];
        idx_shape[axis] = idx_vals.len();
        let idx_t = Tensor::from_i32(&idx_vals, &idx_shape, cur.device())?;
        cur = cur.take_along_dim(&idx_t, axis as isize)?;
    }
    Ok(cur)
}

/// Converts a `usize` axis index to `isize` without wrapping overflow.
#[inline]
pub(crate) fn dim_usize_to_isize(dim: usize, op: &str) -> FireResult<isize> {
    isize::try_from(dim)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: dim {dim} exceeds isize::MAX")))
}

fn dims_usize_to_isize(dims: &[usize], op: &str) -> FireResult<Vec<isize>> {
    dims.iter().map(|&d| dim_usize_to_isize(d, op)).collect()
}

/// Decodes an [`IrOp::Interpolate`] mode byte (`0=Nearest, 1=Bilinear, 2=Bicubic`).
pub(crate) fn decode_interpolate_mode(mode: u8) -> FireResult<InterpolateMode> {
    match mode {
        0 => Ok(InterpolateMode::Nearest),
        1 => Ok(InterpolateMode::Bilinear),
        2 => Ok(InterpolateMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::Interpolate mode code {other} (expected 0=Nearest, 1=Bilinear, 2=Bicubic)"
        ))),
    }
}

/// Decodes an [`IrOp::GridSample`] interpolation mode byte (`0=Bilinear, 1=Nearest, 2=Bicubic`).
pub(crate) fn decode_grid_sample_mode(mode: u8) -> FireResult<GridSampleMode> {
    match mode {
        0 => Ok(GridSampleMode::Bilinear),
        1 => Ok(GridSampleMode::Nearest),
        2 => Ok(GridSampleMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::GridSample mode code {other} (expected 0=Bilinear, 1=Nearest, 2=Bicubic)"
        ))),
    }
}

/// Decodes an [`IrOp::GridSample`] padding mode byte (`0=Zeros, 1=Border, 2=Reflection`).
pub(crate) fn decode_grid_sample_padding_mode(
    padding_mode: u8,
) -> FireResult<GridSamplePaddingMode> {
    match padding_mode {
        0 => Ok(GridSamplePaddingMode::Zeros),
        1 => Ok(GridSamplePaddingMode::Border),
        2 => Ok(GridSamplePaddingMode::Reflection),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::GridSample padding_mode code {other} (expected 0=Zeros, 1=Border, 2=Reflection)"
        ))),
    }
}

/// Coerces `I32` or `I64` index tensors to `I32` with strict bounds validation.
pub(crate) fn coerce_indices_to_i32(indices: &Tensor, op: &str) -> FireResult<Tensor> {
    match indices.dtype() {
        DType::I32 => Ok(indices.clone()),
        DType::I64 => {
            if indices.device() == Device::Meta {
                return Tensor::zeros(indices.dims(), DType::I32, Device::Meta);
            }
            if indices.numel() == 0 {
                return Tensor::from_i32(&[], indices.dims(), indices.device());
            }
            let raw = indices.to_i64_vec()?;
            let mut vals = Vec::with_capacity(raw.len());
            for v in raw {
                let idx = i32::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: index {v} out of I32 bounds"))
                })?;
                vals.push(idx);
            }
            Tensor::from_i32(&vals, indices.dims(), indices.device())
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: indices must be I32 or I64, got {other}"
        ))),
    }
}

/// Acquires `TensorView`s for an arbitrary slice of tensors in canonical ascending `storage_id`
/// order, acquiring each distinct storage lock at most once (deadlock-free for aliased views).
pub(crate) fn with_tensor_views<F, R>(tensors: &[&Tensor], f: F) -> FireResult<R>
where
    F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
{
    let mut unique: Vec<&Tensor> = Vec::with_capacity(tensors.len());
    for &t in tensors {
        if !unique.iter().any(|u| u.storage_id() == t.storage_id()) {
            unique.push(t);
        }
    }
    unique.sort_by_key(|t| t.storage_id());

    fn recurse<F, R>(
        tensors: &[&Tensor],
        unique: &[&Tensor],
        locked: &[(u64, &StorageBuffer)],
        f: F,
    ) -> FireResult<R>
    where
        F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
    {
        let Some((first, rest)) = unique.split_first() else {
            let mut views = Vec::with_capacity(tensors.len());
            for &t in tensors {
                let sid = t.storage_id();
                let buf = locked
                    .iter()
                    .find(|(id, _)| *id == sid)
                    .map(|(_, b)| *b)
                    .ok_or_else(|| {
                        FireError::BackendError(
                            "Missing locked storage in with_tensor_views".into(),
                        )
                    })?;
                views.push(TensorView {
                    buf,
                    shape: t.shape(),
                    strides: t.strides(),
                    offset: t.storage_offset(),
                    dtype: t.dtype(),
                });
            }
            return f(&views);
        };

        let sid = first.storage_id();
        first.with_view(|v| {
            let mut next: Vec<(u64, &StorageBuffer)> = Vec::with_capacity(locked.len() + 1);
            for &(id, b) in locked {
                next.push((id, b));
            }
            next.push((sid, v.buf));
            recurse(tensors, rest, &next, f)
        })
    }

    recurse(tensors, &unique, &[], f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::GraphBuilder;

    #[test]
    fn compiled_addcmul_promotes_mixed_f16_and_f32_operands() {
        let inp_f16 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0, -0.5, 2.0], &[2, 3], Device::Cpu)
            .expect("inp_f32")
            .to_dtype(DType::F16)
            .expect("inp_f16");
        let t1_f32 = Tensor::from_f32(&[2.0, -1.5], &[2, 1], Device::Cpu).expect("t1_f32");
        let t2_f32 = Tensor::from_f32(&[0.5, 1.5, -2.0], &[1, 3], Device::Cpu).expect("t2_f32");

        let mut gb = GraphBuilder::new();
        let i0 = gb.input(inp_f16.shape().clone(), DType::F16);
        let i1 = gb.input(t1_f32.shape().clone(), DType::F32);
        let i2 = gb.input(t2_f32.shape().clone(), DType::F32);
        let out_id = gb.addcmul(i0, i1, i2, 0.75).expect("ir addcmul");
        let graph = gb.finish(out_id).expect("finish");

        let compiled = CompiledGraph::compile(graph, Device::Cpu).expect("compile");
        let got = compiled
            .run(&[&inp_f16, &t1_f32, &t2_f32])
            .expect("run mixed addcmul");
        assert_eq!(got.dtype(), DType::F32);
        assert_eq!(got.dims(), &[2, 3]);

        let expected = inp_f16
            .to_dtype(DType::F32)
            .expect("cast inp")
            .addcmul(&t1_f32, &t2_f32, 0.75)
            .expect("eager addcmul");
        let got_v = got.to_f32_vec().expect("got vec");
        let exp_v = expected.to_f32_vec().expect("exp vec");
        assert_eq!(got_v.len(), exp_v.len());
        for (a, b) in got_v.iter().zip(&exp_v) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }
    }
}
