//! Graph compilation driver, kernel precompilation telemetry, and liveness-guided SSA executor.

use std::time::Instant;

use fire_backend::cpu::spatial_ext::Conv3dParams;
use fire_backend::{
    BinaryOp, Conv1dParams, Conv2dParams, CrossEntropyOpts, Pool2dParams, ReduceOp, SdpaOpts,
    UnaryOp,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::op_kernels::{
    cast_if_needed, coerce_indices_to_i32, decode_grid_sample_mode,
    decode_grid_sample_padding_mode, decode_interpolate_mode, dim_usize_to_isize,
    dims_usize_to_isize, run_adaptive_avg_pool2d_fwd, run_batch_norm2d_fwd, run_binary_op,
    run_binary_op_with_shape, run_clamp_op, run_global_reduce, run_group_norm_fwd, run_matmul_any,
    run_matmul_epilogue_parts, run_pad_fwd, run_softplus_fwd, run_unary_op, scalar_const_like,
    with_tensor_views, SELU_ALPHA, SELU_SCALE,
};
use crate::fusion::optimize_graph;
use crate::ir::{
    infer_reduce_shape, infer_sdpa_shape, validate_sym_binding, IrGraph, IrOp, ValueId,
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
