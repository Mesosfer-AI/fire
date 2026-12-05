//! Graph compilation driver, kernel precompilation telemetry, and liveness-guided executor.

use std::time::Instant;

use fire_backend::{FusedStep, StorageBuffer, TensorView};
use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult, Shape};

use crate::fusion::optimize_graph;
use crate::ir::{IrGraph, IrOp, ValueId};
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
    /// Optimizes `graph` (pointwise fusion + static liveness planning) and precompiles all
    /// fused kernels for `device`.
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

    /// Executes the compiled graph against positional `inputs`, releasing dead intermediates
    /// at their exact static `last_use` step and synchronizing `self.device` before returning.
    pub fn run(&self, inputs: &[&Tensor]) -> FireResult<Tensor> {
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
            let placed = if inp.device() != self.device {
                inp.to_device(self.device)?
            } else {
                inp.clone()
            };
            env[val_id] = Some(placed);
        }

        // Disable autograd inside compiled forward execution so dead intermediates are never
        // retained by saved backward edges and return to the slab pool immediately on drop.
        no_grad(|| -> FireResult<()> {
            for (step_idx, node) in self.graph.nodes.iter().enumerate() {
                let out = match &node.op {
                    IrOp::Input(_) => continue,
                    IrOp::Unary { op, x } => {
                        let tx = get_env(&env, *x)?;
                        let buf = tx.with_view(|xv| fire_backend::run_unary(*op, xv))?;
                        Tensor::from_storage_buffer(buf, node.shape.clone(), node.dtype)
                    }
                    IrOp::Binary { op, a, b } => {
                        let ta = get_env(&env, *a)?;
                        let tb = get_env(&env, *b)?;
                        let buf = dispatch_binary(*op, ta, tb, &node.shape)?;
                        Tensor::from_storage_buffer(buf, node.shape.clone(), node.dtype)
                    }
                    IrOp::FusedChain {
                        steps,
                        inputs: inp_ids,
                    } => {
                        let mut owned_inputs = Vec::with_capacity(inp_ids.len());
                        for &inp_id in inp_ids {
                            owned_inputs.push(get_env(&env, inp_id)?.contiguous()?);
                        }
                        let refs: Vec<&Tensor> = owned_inputs.iter().collect();
                        let (buf, _, _) = dispatch_fused_with_views(
                            steps,
                            &refs,
                            &[],
                            &[],
                            &node.shape,
                            self.device,
                        )?;
                        Tensor::from_storage_buffer(buf, node.shape.clone(), node.dtype)
                    }
                    IrOp::Matmul { a, b } => {
                        let ta = get_env(&env, *a)?;
                        let tb = get_env(&env, *b)?;
                        ta.matmul(tb)?
                    }
                    IrOp::RmsNorm { x, weight, eps } => {
                        let tx = get_env(&env, *x)?;
                        let tw = get_env(&env, *weight)?;
                        tx.rms_norm(tw, *eps)?
                    }
                    IrOp::Softmax { x, dim } => {
                        let tx = get_env(&env, *x)?;
                        tx.softmax(*dim)?
                    }
                };

                env[step_idx] = Some(out);
                for &dead_id in &self.plan.release_after_step[step_idx] {
                    env[dead_id] = None;
                }
            }
            Ok(())
        })?;

        fire_backend::synchronize(self.device)?;

        env.get_mut(self.graph.output)
            .and_then(Option::take)
            .ok_or_else(|| {
                FireError::BackendError(format!(
                    "CompiledGraph output ValueId {} was not materialized",
                    self.graph.output
                ))
            })
    }
}

fn get_env(env: &[Option<Tensor>], id: ValueId) -> FireResult<&Tensor> {
    env.get(id)
        .and_then(Option::as_ref)
        .ok_or_else(|| FireError::BackendError(format!("SSA ValueId {id} is not live")))
}

#[inline]
fn reborrow_view<'a>(v: &'a TensorView<'_>) -> TensorView<'a> {
    TensorView {
        buf: v.buf,
        shape: v.shape,
        strides: v.strides,
        offset: v.offset,
        dtype: v.dtype,
    }
}

fn dispatch_binary(
    op: fire_backend::BinaryOp,
    a: &Tensor,
    b: &Tensor,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.storage_id() == b.storage_id() {
        a.with_view(|av| {
            let bv = TensorView {
                buf: av.buf,
                shape: b.shape(),
                strides: b.strides(),
                offset: b.storage_offset(),
                dtype: b.dtype(),
            };
            fire_backend::run_binary(op, av, bv, out_shape)
        })
    } else {
        a.with_view(|av| b.with_view(|bv| fire_backend::run_binary(op, av, bv, out_shape)))
    }
}

/// Acquires `TensorView`s for an arbitrary number of fused inputs without double-locking
/// shared underlying storage buffers.
fn dispatch_fused_with_views(
    steps: &[FusedStep],
    tensors: &[&Tensor],
    views: &[TensorView<'_>],
    locked_storage_ids: &[u64],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    match tensors.split_first() {
        None => fire_backend::run_fused_pointwise(steps, views, out_shape, device),
        Some((first, rest)) => {
            let sid = first.storage_id();
            if let Some(existing_idx) = locked_storage_ids.iter().position(|&id| id == sid) {
                let mut next_views = Vec::with_capacity(views.len() + 1);
                for prev in views {
                    next_views.push(reborrow_view(prev));
                }
                next_views.push(TensorView {
                    buf: views[existing_idx].buf,
                    shape: first.shape(),
                    strides: first.strides(),
                    offset: first.storage_offset(),
                    dtype: first.dtype(),
                });
                let mut next_ids = Vec::with_capacity(locked_storage_ids.len() + 1);
                next_ids.extend_from_slice(locked_storage_ids);
                next_ids.push(sid);
                dispatch_fused_with_views(steps, rest, &next_views, &next_ids, out_shape, device)
            } else {
                first.with_view(|v| {
                    let mut next_views = Vec::with_capacity(views.len() + 1);
                    for prev in views {
                        next_views.push(reborrow_view(prev));
                    }
                    next_views.push(reborrow_view(&v));
                    let mut next_ids = Vec::with_capacity(locked_storage_ids.len() + 1);
                    next_ids.extend_from_slice(locked_storage_ids);
                    next_ids.push(sid);
                    dispatch_fused_with_views(
                        steps,
                        rest,
                        &next_views,
                        &next_ids,
                        out_shape,
                        device,
                    )
                })
            }
        }
    }
}
