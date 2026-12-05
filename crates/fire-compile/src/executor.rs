//! Graph compilation driver, kernel precompilation telemetry, and liveness-guided executor
//! supporting static, multi-output, and symbolic dynamic-shape execution.

use std::time::Instant;

use fire_backend::{BinaryOp, CrossEntropyOpts, SdpaOpts, StorageBuffer, TensorView, UnaryOp};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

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
