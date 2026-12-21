//! Interleaved 1F1B and zero-bubble virtual-stage pipeline schedules and tagged P2P helpers.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use fire_nn::Module;
use fire_tensor::{grad, no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::group::{ProcessGroup, WorkHandle};
use crate::moe_subgroups::P2POp;
use crate::pipeline_ckpt::{PipelineStage, PipelineStepOutput};

/// Round-robin collection of virtual pipeline stages owned by a single rank.
///
/// With `P = pg.world_size()` ranks and `V = num_virtual_stages` chunks per rank, there are
/// `total_stages = P * V` global pipeline stages. Rank `r` owns global stages
/// `r, r + P, r + 2 * P, ..., r + (V - 1) * P`.
#[derive(Debug)]
pub struct InterleavedStage<M: Module> {
    stages: Vec<PipelineStage<M>>,
    stage_indices: Vec<usize>,
    total_stages: usize,
    pg: Arc<ProcessGroup>,
}

impl<M: Module> InterleavedStage<M> {
    /// Creates an [`InterleavedStage`] wrapping `modules` as round-robin virtual stages on `pg`.
    ///
    /// Requires `modules.len() >= 1`. Each module `v` is wrapped in a [`PipelineStage`] bound to
    /// `pg` and assigned global stage index `pg.rank() + v * pg.world_size()`.
    pub fn new(modules: Vec<M>, pg: Arc<ProcessGroup>) -> FireResult<Self> {
        if modules.is_empty() {
            return Err(FireError::InvalidArgument(
                "InterleavedStage requires at least 1 virtual stage module".into(),
            ));
        }
        let world_size = pg.world_size();
        let rank = pg.rank();
        let num_virtual = modules.len();
        let total_stages = world_size.checked_mul(num_virtual).ok_or_else(|| {
            FireError::InvalidArgument("InterleavedStage total_stages overflowed usize".into())
        })?;

        let mut stages = Vec::with_capacity(num_virtual);
        let mut stage_indices = Vec::with_capacity(num_virtual);
        for (v, module) in modules.into_iter().enumerate() {
            let ps = PipelineStage::new(rank, world_size, module, Arc::clone(&pg))?;
            stages.push(ps);
            stage_indices.push(rank + v * world_size);
        }

        Ok(Self {
            stages,
            stage_indices,
            total_stages,
            pg,
        })
    }

    /// Creates an [`InterleavedStage`] from pre-constructed [`PipelineStage`]s belonging to the
    /// same rank and [`ProcessGroup`], assigning global indices `rank + v * world_size`.
    pub fn from_stages(stages: Vec<PipelineStage<M>>) -> FireResult<Self> {
        let Some(first) = stages.first() else {
            return Err(FireError::InvalidArgument(
                "InterleavedStage::from_stages requires at least 1 PipelineStage".into(),
            ));
        };
        let pg = Arc::clone(first.pg());
        let world_size = pg.world_size();
        let rank = pg.rank();
        for (idx, st) in stages.iter().enumerate().skip(1) {
            if st.pg().rank() != rank || st.pg().world_size() != world_size {
                return Err(FireError::InvalidArgument(format!(
                    "InterleavedStage::from_stages: stage[{idx}] rank/world_size ({}/{}) does not match stage[0] ({rank}/{world_size})",
                    st.pg().rank(),
                    st.pg().world_size()
                )));
            }
            if !Arc::ptr_eq(st.pg(), &pg) {
                return Err(FireError::InvalidArgument(format!(
                    "InterleavedStage::from_stages: stage[{idx}] does not share the same ProcessGroup as stage[0]"
                )));
            }
        }
        let num_virtual = stages.len();
        let total_stages = world_size.checked_mul(num_virtual).ok_or_else(|| {
            FireError::InvalidArgument("InterleavedStage total_stages overflowed usize".into())
        })?;
        let stage_indices = (0..num_virtual).map(|v| rank + v * world_size).collect();
        Ok(Self {
            stages,
            stage_indices,
            total_stages,
            pg,
        })
    }

    /// Number of virtual stages hosted on this rank (`V`).
    #[inline]
    pub fn num_virtual_stages(&self) -> usize {
        self.stages.len()
    }

    /// Total number of global pipeline stages across all ranks (`world_size * num_virtual_stages`).
    #[inline]
    pub fn total_stages(&self) -> usize {
        self.total_stages
    }

    /// Number of ranks in the pipeline process group (`P`).
    #[inline]
    pub fn world_size(&self) -> usize {
        self.pg.world_size()
    }

    /// Rank of this worker within the pipeline process group.
    #[inline]
    pub fn rank(&self) -> usize {
        self.pg.rank()
    }

    /// Global pipeline stage indices owned by this rank in virtual-chunk order.
    #[inline]
    pub fn stage_indices(&self) -> &[usize] {
        &self.stage_indices
    }

    /// Global pipeline stage index for local virtual chunk `virtual_idx`.
    #[inline]
    pub fn global_stage_index(&self, virtual_idx: usize) -> Option<usize> {
        self.stage_indices.get(virtual_idx).copied()
    }

    /// Returns `true` if this rank owns global stage `0`.
    #[inline]
    pub fn has_first_stage(&self) -> bool {
        self.stage_indices.first().copied() == Some(0)
    }

    /// Returns `true` if this rank owns global stage `total_stages - 1`.
    #[inline]
    pub fn has_last_stage(&self) -> bool {
        self.stage_indices.last().copied() == Some(self.total_stages - 1)
    }

    /// Immutable slice of wrapped [`PipelineStage`]s in virtual-chunk order.
    #[inline]
    pub fn stages(&self) -> &[PipelineStage<M>] {
        &self.stages
    }

    /// Mutable slice of wrapped [`PipelineStage`]s in virtual-chunk order.
    #[inline]
    pub fn stages_mut(&mut self) -> &mut [PipelineStage<M>] {
        &mut self.stages
    }

    /// Returns the wrapped [`PipelineStage`] for local virtual chunk `virtual_idx`.
    #[inline]
    pub fn stage(&self, virtual_idx: usize) -> Option<&PipelineStage<M>> {
        self.stages.get(virtual_idx)
    }

    /// Mutable reference to the wrapped [`PipelineStage`] for local virtual chunk `virtual_idx`.
    #[inline]
    pub fn stage_mut(&mut self, virtual_idx: usize) -> Option<&mut PipelineStage<M>> {
        self.stages.get_mut(virtual_idx)
    }

    /// Looks up a local virtual stage by its global stage index.
    pub fn stage_by_global_index(&self, global_stage: usize) -> Option<&PipelineStage<M>> {
        let pos = self.stage_indices.iter().position(|&s| s == global_stage)?;
        self.stages.get(pos)
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Collects all parameters across all local virtual stages in stage order.
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::new();
        for st in &self.stages {
            params.extend(st.module().parameters());
        }
        params
    }

    /// Clears gradients on all parameters across all local virtual stages.
    pub fn zero_grad(&self) {
        for st in &self.stages {
            st.module().zero_grad();
        }
    }
}

/// Execution event recorded on a rank during [`ScheduleInterleavedZeroBubble::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZeroBubbleEvent {
    /// Forward pass `F` for microbatch `mb` on global stage `stage`.
    Forward { mb: usize, stage: usize },
    /// Activation-input gradient pass `B` (`dX`) for microbatch `mb` on global stage `stage`.
    BackwardInput { mb: usize, stage: usize },
    /// Deferred parameter-weight gradient pass `W` (`dW`) for microbatch `mb` on global stage `stage`.
    BackwardWeight { mb: usize, stage: usize },
}

/// Ordered schedule trace captured during [`ScheduleInterleavedZeroBubble::step`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ZeroBubbleScheduleTrace {
    pub events: Vec<ZeroBubbleEvent>,
}

impl ZeroBubbleScheduleTrace {
    /// Creates an empty trace.
    pub fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Recorded events in execution order.
    #[inline]
    pub fn events(&self) -> &[ZeroBubbleEvent] {
        &self.events
    }

    /// Total number of recorded events.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` if no events have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Number of recorded `Forward` (`F`) events.
    pub fn count_forward(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, ZeroBubbleEvent::Forward { .. }))
            .count()
    }

    /// Number of recorded `BackwardInput` (`B`) events.
    pub fn count_backward_input(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, ZeroBubbleEvent::BackwardInput { .. }))
            .count()
    }

    /// Number of recorded `BackwardWeight` (`W`) events.
    pub fn count_backward_weight(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, ZeroBubbleEvent::BackwardWeight { .. }))
            .count()
    }

    /// Verifies that every `(mb, stage)` executes `Forward` strictly before `BackwardInput`
    /// and `BackwardInput` strictly before `BackwardWeight`, with matching event counts.
    pub fn verify_b_before_w(&self) -> bool {
        let mut f_pos: HashMap<(usize, usize), usize> = HashMap::new();
        let mut b_pos: HashMap<(usize, usize), usize> = HashMap::new();
        let mut w_pos: HashMap<(usize, usize), usize> = HashMap::new();

        for (idx, &ev) in self.events.iter().enumerate() {
            match ev {
                ZeroBubbleEvent::Forward { mb, stage } => {
                    if f_pos.insert((mb, stage), idx).is_some() {
                        return false;
                    }
                }
                ZeroBubbleEvent::BackwardInput { mb, stage } => {
                    if b_pos.insert((mb, stage), idx).is_some() {
                        return false;
                    }
                }
                ZeroBubbleEvent::BackwardWeight { mb, stage } => {
                    if w_pos.insert((mb, stage), idx).is_some() {
                        return false;
                    }
                }
            }
        }

        if f_pos.len() != b_pos.len() || b_pos.len() != w_pos.len() {
            return false;
        }
        for (&key, &fi) in &f_pos {
            let (Some(&bi), Some(&wi)) = (b_pos.get(&key), w_pos.get(&key)) else {
                return false;
            };
            if !(fi < bi && bi < wi) {
                return false;
            }
        }
        true
    }

    /// Returns `true` if at least one `BackwardWeight` (`W`) event was genuinely deferred behind
    /// another `Forward` or `BackwardInput` task after its corresponding `BackwardInput` (`B`).
    pub fn has_deferred_weights(&self) -> bool {
        let mut b_pos: HashMap<(usize, usize), usize> = HashMap::new();
        for (idx, &ev) in self.events.iter().enumerate() {
            match ev {
                ZeroBubbleEvent::BackwardInput { mb, stage } => {
                    b_pos.insert((mb, stage), idx);
                }
                ZeroBubbleEvent::BackwardWeight { mb, stage } => {
                    if let Some(&bi) = b_pos.get(&(mb, stage)) {
                        if idx > bi + 1 {
                            return true;
                        }
                    }
                }
                ZeroBubbleEvent::Forward { .. } => {}
            }
        }
        false
    }
}

/// Output summary produced by [`ScheduleInterleavedZeroBubble::step`].
#[derive(Debug, Clone)]
pub struct ZeroBubbleStepOutput {
    pub loss: Option<f32>,
    pub microbatch_outputs: Vec<Tensor>,
    pub trace: ZeroBubbleScheduleTrace,
}

impl ZeroBubbleStepOutput {
    /// Converts this result into a standard [`PipelineStepOutput`], dropping the trace.
    pub fn into_step_output(self) -> PipelineStepOutput {
        PipelineStepOutput {
            loss: self.loss,
            microbatch_outputs: self.microbatch_outputs,
        }
    }
}

/// Interleaved 1F1B pipeline schedule across virtual stages (Megatron-LM interleaved schedule).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleInterleaved1F1B {
    pub num_microbatches: usize,
}

impl ScheduleInterleaved1F1B {
    /// Creates an interleaved 1F1B schedule for `num_microbatches` (`>= 1`).
    pub fn new(num_microbatches: usize) -> FireResult<Self> {
        if num_microbatches == 0 {
            return Err(FireError::InvalidArgument(
                "ScheduleInterleaved1F1B requires num_microbatches >= 1".into(),
            ));
        }
        Ok(Self { num_microbatches })
    }

    /// Configured number of microbatches per step.
    #[inline]
    pub fn num_microbatches(&self) -> usize {
        self.num_microbatches
    }

    /// Executes one interleaved 1F1B training step across all virtual stages owned by `stage`.
    ///
    /// `act_shapes` may have length `1` (uniform activation shape shared by all virtual stages)
    /// or length `stage.num_virtual_stages()` (per-virtual-stage input activation shapes).
    #[allow(clippy::too_many_arguments)]
    pub fn step<M, L>(
        &self,
        stage: &InterleavedStage<M>,
        input_microbatches: Option<&[Tensor]>,
        targets: Option<&[Tensor]>,
        act_shapes: &[&[usize]],
        act_dtype: DType,
        act_device: Device,
        loss_fn: L,
    ) -> FireResult<PipelineStepOutput>
    where
        M: Module,
        L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    {
        validate_interleaved_inputs(
            stage,
            input_microbatches,
            targets,
            self.num_microbatches,
            act_shapes,
            "ScheduleInterleaved1F1B",
        )?;

        let p = stage.world_size();
        let v_count = stage.num_virtual_stages();
        let rank = stage.rank();
        let total_stages = stage.total_stages();
        let num_mb = self.num_microbatches;

        let plan = build_interleaved_plan(p, v_count, rank, num_mb)?;
        let total_steps = plan.fwd_order.len();
        let num_warmup = plan.num_warmup;
        let num_steady = total_steps - num_warmup;

        let mut transport = TaggedP2pState::new(Arc::clone(stage.pg()));
        let mut saved: HashMap<(usize, usize), (Tensor, Tensor)> =
            HashMap::with_capacity(num_warmup + 2);
        let mut mb_outputs: Vec<Option<Tensor>> = if stage.has_last_stage() {
            vec![None; num_mb]
        } else {
            Vec::new()
        };
        let mut loss_acc = 0.0_f64;

        let mut run_fwd = |mb: usize,
                           v: usize,
                           transport: &mut TaggedP2pState,
                           saved: &mut HashMap<(usize, usize), (Tensor, Tensor)>|
         -> FireResult<()> {
            let global_s = stage.stage_indices[v];
            let inp = if global_s == 0 {
                let inps = input_microbatches.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "ScheduleInterleaved1F1B: missing first-stage inputs".into(),
                    )
                })?;
                inps[mb].clone()
            } else {
                let prev_stage = global_s - 1;
                let src_rank = prev_stage % p;
                let tag = p2p_tag(false, prev_stage, mb)?;
                let shape = resolve_act_shape(act_shapes, v);
                transport
                    .recv_tensor(src_rank, tag, shape, act_dtype, act_device)?
                    .with_requires_grad(true)
            };

            let out = stage.stages[v].module().forward(&inp)?;
            if global_s + 1 < total_stages {
                let dst_rank = (global_s + 1) % p;
                let tag = p2p_tag(false, global_s, mb)?;
                transport.send_tensor(dst_rank, tag, &out)?;
            } else {
                mb_outputs[mb] = Some(out.detach());
            }
            saved.insert((mb, v), (inp, out));
            Ok(())
        };

        let mut run_bwd = |mb: usize,
                           v: usize,
                           transport: &mut TaggedP2pState,
                           saved: &mut HashMap<(usize, usize), (Tensor, Tensor)>|
         -> FireResult<()> {
            let global_s = stage.stage_indices[v];
            let (inp, out) = saved.remove(&(mb, v)).ok_or_else(|| {
                FireError::BackendError(format!(
                    "ScheduleInterleaved1F1B: missing saved activations for mb={mb}, stage={global_s}"
                ))
            })?;

            let maybe_grad_in = if global_s + 1 == total_stages {
                let tgts = targets.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "ScheduleInterleaved1F1B: missing last-stage targets".into(),
                    )
                })?;
                let (loss_contrib, grad_in) = run_last_stage_full_backward(
                    &inp,
                    &out,
                    &tgts[mb],
                    num_mb,
                    &loss_fn,
                    global_s == 0,
                )?;
                loss_acc += loss_contrib;
                grad_in
            } else {
                let next_stage = global_s + 1;
                let src_rank = next_stage % p;
                let tag = p2p_tag(true, next_stage, mb)?;
                let grad_out =
                    transport.recv_tensor(src_rank, tag, out.dims(), out.dtype(), out.device())?;
                if out.requires_grad() {
                    out.backward_with_grad(grad_out)?;
                }
                if global_s > 0 {
                    Some(extract_input_grad(&inp)?)
                } else {
                    None
                }
            };

            if let Some(grad_in) = maybe_grad_in {
                let dst_rank = (global_s - 1) % p;
                let tag = p2p_tag(true, global_s, mb)?;
                transport.send_tensor(dst_rank, tag, &grad_in)?;
            }
            Ok(())
        };

        // Phase 1: Warmup forwards.
        for &(mb, v) in &plan.fwd_order[..num_warmup] {
            run_fwd(mb, v, &mut transport, &mut saved)?;
        }

        // Phase 2: Steady-state interleaved 1F1B.
        for i in 0..num_steady {
            let (f_mb, f_v) = plan.fwd_order[num_warmup + i];
            run_fwd(f_mb, f_v, &mut transport, &mut saved)?;
            let (b_mb, b_v) = plan.bwd_order[i];
            run_bwd(b_mb, b_v, &mut transport, &mut saved)?;
        }

        // Phase 3: Cooldown backwards.
        for &(b_mb, b_v) in &plan.bwd_order[num_steady..] {
            run_bwd(b_mb, b_v, &mut transport, &mut saved)?;
        }

        transport.finish_sends()?;

        let microbatch_outputs = if stage.has_last_stage() {
            mb_outputs
                .into_iter()
                .enumerate()
                .map(|(mb, opt)| {
                    opt.ok_or_else(|| {
                        FireError::BackendError(format!(
                            "ScheduleInterleaved1F1B: missing final output for microbatch {mb}"
                        ))
                    })
                })
                .collect::<FireResult<Vec<Tensor>>>()?
        } else {
            Vec::new()
        };

        Ok(PipelineStepOutput {
            loss: if stage.has_last_stage() {
                Some(loss_acc as f32)
            } else {
                None
            },
            microbatch_outputs,
        })
    }
}

/// Deferred parameter-weight gradient task (`W`) queued after `B` (`dX`) finishes.
struct PendingWeightTask {
    mb: usize,
    virtual_idx: usize,
    global_stage: usize,
    output: Tensor,
    grad_output: Tensor,
}

/// Zero-Bubble interleaved pipeline schedule (ZB-H1/ZB-V style) that splits backward passes into
/// immediate activation-input gradients (`B`, unblocking upstream stages) and deferred
/// parameter-weight gradients (`W`, executed in pipeline bubble slots and cooldown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleInterleavedZeroBubble {
    pub num_microbatches: usize,
}

impl ScheduleInterleavedZeroBubble {
    /// Creates an interleaved zero-bubble schedule for `num_microbatches` (`>= 1`).
    pub fn new(num_microbatches: usize) -> FireResult<Self> {
        if num_microbatches == 0 {
            return Err(FireError::InvalidArgument(
                "ScheduleInterleavedZeroBubble requires num_microbatches >= 1".into(),
            ));
        }
        Ok(Self { num_microbatches })
    }

    /// Configured number of microbatches per step.
    #[inline]
    pub fn num_microbatches(&self) -> usize {
        self.num_microbatches
    }

    /// Executes one zero-bubble interleaved training step across all virtual stages owned by
    /// `stage`, returning outputs/loss alongside the recorded [`ZeroBubbleScheduleTrace`].
    #[allow(clippy::too_many_arguments)]
    pub fn step<M, L>(
        &self,
        stage: &InterleavedStage<M>,
        input_microbatches: Option<&[Tensor]>,
        targets: Option<&[Tensor]>,
        act_shapes: &[&[usize]],
        act_dtype: DType,
        act_device: Device,
        loss_fn: L,
    ) -> FireResult<ZeroBubbleStepOutput>
    where
        M: Module,
        L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    {
        validate_interleaved_inputs(
            stage,
            input_microbatches,
            targets,
            self.num_microbatches,
            act_shapes,
            "ScheduleInterleavedZeroBubble",
        )?;

        let p = stage.world_size();
        let v_count = stage.num_virtual_stages();
        let rank = stage.rank();
        let total_stages = stage.total_stages();
        let num_mb = self.num_microbatches;

        let plan = build_interleaved_plan(p, v_count, rank, num_mb)?;
        let total_steps = plan.fwd_order.len();
        let num_warmup = plan.num_warmup;
        let num_steady = total_steps - num_warmup;
        // Reserve deferred W tasks to fill cooldown bubble slots while keeping retained-graph
        // memory bounded proportionally to warmup depth (ZB-H1 invariant).
        let w_reserve = num_warmup.max(1);

        // Precompute deduplicated trainable parameters per local virtual stage once per step.
        let stage_trainable_params: Vec<Vec<Tensor>> = stage
            .stages
            .iter()
            .map(|st| unique_trainable_params(&st.module().parameters()))
            .collect();

        let mut transport = TaggedP2pState::new(Arc::clone(stage.pg()));
        let mut saved: HashMap<(usize, usize), (Tensor, Tensor)> =
            HashMap::with_capacity(num_warmup + 2);
        let mut w_queue: VecDeque<PendingWeightTask> = VecDeque::with_capacity(w_reserve + 2);
        let mut trace = ZeroBubbleScheduleTrace::new();
        let mut mb_outputs: Vec<Option<Tensor>> = if stage.has_last_stage() {
            vec![None; num_mb]
        } else {
            Vec::new()
        };
        let mut loss_acc = 0.0_f64;

        let run_weight_task =
            |task: PendingWeightTask, trace: &mut ZeroBubbleScheduleTrace| -> FireResult<()> {
                let params = &stage_trainable_params[task.virtual_idx];
                if !params.is_empty() && task.output.requires_grad() {
                    let param_refs: Vec<&Tensor> = params.iter().collect();
                    let grads = grad(
                        &[&task.output],
                        &param_refs,
                        Some(std::slice::from_ref(&task.grad_output)),
                        false, // Release retained forward activations now that dW is computed.
                        true,
                    )?;
                    for (param, maybe_g) in params.iter().zip(grads) {
                        if let Some(g) = maybe_g {
                            accumulate_grad(param, g)?;
                        }
                    }
                }
                trace.events.push(ZeroBubbleEvent::BackwardWeight {
                    mb: task.mb,
                    stage: task.global_stage,
                });
                Ok(())
            };

        let mut run_fwd = |mb: usize,
                           v: usize,
                           transport: &mut TaggedP2pState,
                           saved: &mut HashMap<(usize, usize), (Tensor, Tensor)>,
                           trace: &mut ZeroBubbleScheduleTrace|
         -> FireResult<()> {
            let global_s = stage.stage_indices[v];
            let inp = if global_s == 0 {
                let inps = input_microbatches.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "ScheduleInterleavedZeroBubble: missing first-stage inputs".into(),
                    )
                })?;
                inps[mb].clone()
            } else {
                let prev_stage = global_s - 1;
                let src_rank = prev_stage % p;
                let tag = p2p_tag(false, prev_stage, mb)?;
                let shape = resolve_act_shape(act_shapes, v);
                transport
                    .recv_tensor(src_rank, tag, shape, act_dtype, act_device)?
                    .with_requires_grad(true)
            };

            let out = stage.stages[v].module().forward(&inp)?;
            if global_s + 1 < total_stages {
                let dst_rank = (global_s + 1) % p;
                let tag = p2p_tag(false, global_s, mb)?;
                transport.send_tensor(dst_rank, tag, &out)?;
            } else {
                mb_outputs[mb] = Some(out.detach());
            }
            saved.insert((mb, v), (inp, out));
            trace.events.push(ZeroBubbleEvent::Forward {
                mb,
                stage: global_s,
            });
            Ok(())
        };

        let mut run_bwd_input = |mb: usize,
                                 v: usize,
                                 transport: &mut TaggedP2pState,
                                 saved: &mut HashMap<(usize, usize), (Tensor, Tensor)>,
                                 w_queue: &mut VecDeque<PendingWeightTask>,
                                 trace: &mut ZeroBubbleScheduleTrace|
         -> FireResult<()> {
            let global_s = stage.stage_indices[v];
            let (inp, out) = saved.remove(&(mb, v)).ok_or_else(|| {
                FireError::BackendError(format!(
                    "ScheduleInterleavedZeroBubble: missing saved activations for mb={mb}, stage={global_s}"
                ))
            })?;

            let (out_for_w, grad_out_for_w) = if global_s + 1 == total_stages {
                let tgts = targets.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "ScheduleInterleavedZeroBubble: missing last-stage targets".into(),
                    )
                })?;
                let loss = loss_fn(&out, &tgts[mb])?;
                if loss.numel() != 1 {
                    return Err(FireError::InvalidArgument(format!(
                        "ScheduleInterleavedZeroBubble loss_fn must return a scalar (1-element) tensor, got shape {}",
                        loss.shape()
                    )));
                }
                let loss_vals = loss.to_f64_vec()?;
                let loss_scalar = *loss_vals.first().ok_or_else(|| {
                    FireError::InvalidArgument("Pipeline loss scalar has no data".into())
                })?;
                let inv_mb = 1.0 / (num_mb as f64);
                loss_acc += loss_scalar * inv_mb;
                let seed =
                    Tensor::full_with_dtype(loss.dims(), inv_mb, loss.dtype(), loss.device())?;
                (loss, seed)
            } else {
                let next_stage = global_s + 1;
                let src_rank = next_stage % p;
                let tag = p2p_tag(true, next_stage, mb)?;
                let grad_out =
                    transport.recv_tensor(src_rank, tag, out.dims(), out.dtype(), out.device())?;
                (out, grad_out)
            };

            // Compute activation-input gradient `dX` ONLY (retaining graph for deferred `W`).
            let grad_in = if out_for_w.requires_grad() && inp.requires_grad() {
                let dx_vec = grad(
                    &[&out_for_w],
                    &[&inp],
                    Some(std::slice::from_ref(&grad_out_for_w)),
                    true, // retain_graph = true so deferred W can run later
                    true,
                )?;
                match dx_vec.into_iter().next().flatten() {
                    Some(g) => Some(g),
                    None if global_s > 0 => {
                        Some(Tensor::zeros(inp.dims(), inp.dtype(), inp.device())?)
                    }
                    None => None,
                }
            } else if global_s > 0 {
                Some(Tensor::zeros(inp.dims(), inp.dtype(), inp.device())?)
            } else {
                None
            };

            if global_s > 0 {
                if let Some(dx) = grad_in {
                    let dst_rank = (global_s - 1) % p;
                    let tag = p2p_tag(true, global_s, mb)?;
                    transport.send_tensor(dst_rank, tag, &dx)?;
                }
            } else if let Some(dx) = grad_in {
                // Stage 0 with differentiable input: accumulate dX into input's `.grad` slot.
                accumulate_grad(&inp, dx)?;
            }

            trace.events.push(ZeroBubbleEvent::BackwardInput {
                mb,
                stage: global_s,
            });
            w_queue.push_back(PendingWeightTask {
                mb,
                virtual_idx: v,
                global_stage: global_s,
                output: out_for_w,
                grad_output: grad_out_for_w,
            });
            Ok(())
        };

        // Phase 1: Warmup forwards.
        for &(mb, v) in &plan.fwd_order[..num_warmup] {
            run_fwd(mb, v, &mut transport, &mut saved, &mut trace)?;
        }

        // Phase 2: Steady-state F -> B (deferring W into `w_queue` and popping the oldest W once
        // the deferred queue exceeds `w_reserve`).
        let mut last_bwd_v: Option<usize> = None;
        for i in 0..num_steady {
            let (f_mb, f_v) = plan.fwd_order[num_warmup + i];
            run_fwd(f_mb, f_v, &mut transport, &mut saved, &mut trace)?;

            let (b_mb, b_v) = plan.bwd_order[i];
            run_bwd_input(
                b_mb,
                b_v,
                &mut transport,
                &mut saved,
                &mut w_queue,
                &mut trace,
            )?;
            last_bwd_v = Some(b_v);

            if w_queue.len() > w_reserve {
                if let Some(task) = w_queue.pop_front() {
                    run_weight_task(task, &mut trace)?;
                }
            }
        }

        // Phase 3: Cooldown B passes, filling inter-stage transition bubble slots with deferred W
        // tasks and draining all remaining W tasks in the tail cooldown bubble.
        for &(b_mb, b_v) in &plan.bwd_order[num_steady..] {
            if let Some(prev_v) = last_bwd_v {
                if prev_v != b_v {
                    if let Some(task) = w_queue.pop_front() {
                        run_weight_task(task, &mut trace)?;
                    }
                }
            }
            run_bwd_input(
                b_mb,
                b_v,
                &mut transport,
                &mut saved,
                &mut w_queue,
                &mut trace,
            )?;
            last_bwd_v = Some(b_v);
        }

        while let Some(task) = w_queue.pop_front() {
            run_weight_task(task, &mut trace)?;
        }

        transport.finish_sends()?;

        let microbatch_outputs = if stage.has_last_stage() {
            mb_outputs
                .into_iter()
                .enumerate()
                .map(|(mb, opt)| {
                    opt.ok_or_else(|| {
                        FireError::BackendError(format!(
                            "ScheduleInterleavedZeroBubble: missing final output for microbatch {mb}"
                        ))
                    })
                })
                .collect::<FireResult<Vec<Tensor>>>()?
        } else {
            Vec::new()
        };

        Ok(ZeroBubbleStepOutput {
            loss: if stage.has_last_stage() {
                Some(loss_acc as f32)
            } else {
                None
            },
            microbatch_outputs,
            trace,
        })
    }
}

/// Rank-local forward/backward task order and warmup depth for interleaved schedules.
pub(crate) struct InterleavedPlan {
    pub(crate) fwd_order: Vec<(usize, usize)>,
    pub(crate) bwd_order: Vec<(usize, usize)>,
    pub(crate) num_warmup: usize,
}

/// Builds the rank-local [`InterleavedPlan`] for interleaved 1F1B and zero-bubble schedules.
///
/// Microbatches are partitioned into consecutive groups of at most `world_size` microbatches.
/// Within each group, forwards sweep virtual stages `0..num_virtual_stages` and backwards sweep
/// virtual stages `(num_virtual_stages - 1)..=0`, matching Megatron-LM's deadlock-free
/// interleaved schedule.
pub(crate) fn build_interleaved_plan(
    world_size: usize,
    num_virtual_stages: usize,
    rank: usize,
    num_microbatches: usize,
) -> FireResult<InterleavedPlan> {
    if world_size == 0 || num_virtual_stages == 0 || num_microbatches == 0 {
        return Err(FireError::InvalidArgument(
            "build_interleaved_plan requires world_size, num_virtual_stages, and num_microbatches >= 1"
                .into(),
        ));
    }
    if rank >= world_size {
        return Err(FireError::OutOfBounds(format!(
            "build_interleaved_plan: rank ({rank}) must be < world_size ({world_size})"
        )));
    }
    let total_steps = num_microbatches
        .checked_mul(num_virtual_stages)
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "build_interleaved_plan: num_microbatches * num_virtual_stages overflowed usize"
                    .into(),
            )
        })?;
    let mut fwd_order = Vec::with_capacity(total_steps);
    let mut bwd_order = Vec::with_capacity(total_steps);

    let group_size = world_size;
    let mut mb_start = 0usize;
    while mb_start < num_microbatches {
        let mb_end = mb_start
            .checked_add(group_size)
            .map_or(num_microbatches, |end| end.min(num_microbatches));
        for v in 0..num_virtual_stages {
            for mb in mb_start..mb_end {
                fwd_order.push((mb, v));
            }
        }
        for v in (0..num_virtual_stages).rev() {
            for mb in mb_start..mb_end {
                bwd_order.push((mb, v));
            }
        }
        mb_start = mb_end;
    }

    let first_group_size = num_microbatches.min(group_size);
    let virtual_warmup = (num_virtual_stages - 1)
        .checked_mul(first_group_size)
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "build_interleaved_plan: warmup depth multiplication overflowed usize".into(),
            )
        })?;
    let raw_warmup = virtual_warmup
        .checked_add(world_size - 1 - rank)
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "build_interleaved_plan: warmup depth addition overflowed usize".into(),
            )
        })?;
    let num_warmup = raw_warmup.min(total_steps);
    Ok(InterleavedPlan {
        fwd_order,
        bwd_order,
        num_warmup,
    })
}

fn validate_interleaved_inputs<M: Module>(
    stage: &InterleavedStage<M>,
    input_microbatches: Option<&[Tensor]>,
    targets: Option<&[Tensor]>,
    num_microbatches: usize,
    act_shapes: &[&[usize]],
    op_name: &str,
) -> FireResult<()> {
    if num_microbatches == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: num_microbatches must be >= 1"
        )));
    }
    if stage.total_stages() >= (1 << 15) {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: total_stages ({}) must be < {}",
            stage.total_stages(),
            1usize << 15
        )));
    }
    if num_microbatches >= (1 << 16) {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: num_microbatches ({num_microbatches}) must be < {}",
            1usize << 16
        )));
    }
    let v_count = stage.num_virtual_stages();
    if act_shapes.is_empty() || (act_shapes.len() != 1 && act_shapes.len() != v_count) {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: act_shapes length ({}) must be 1 or equal to num_virtual_stages ({v_count})",
            act_shapes.len()
        )));
    }
    if stage.has_first_stage() {
        let Some(inps) = input_microbatches else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: rank with first stage requires input_microbatches of length {num_microbatches}"
            )));
        };
        if inps.len() != num_microbatches {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: input_microbatches length ({}) must equal num_microbatches ({num_microbatches})",
                inps.len()
            )));
        }
    }
    if stage.has_last_stage() {
        let Some(tgts) = targets else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: rank with last stage requires targets of length {num_microbatches}"
            )));
        };
        if tgts.len() != num_microbatches {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: targets length ({}) must equal num_microbatches ({num_microbatches})",
                tgts.len()
            )));
        }
    }
    Ok(())
}

#[inline]
fn resolve_act_shape<'a>(act_shapes: &'a [&'a [usize]], virtual_idx: usize) -> &'a [usize] {
    if act_shapes.len() == 1 {
        act_shapes[0]
    } else {
        act_shapes[virtual_idx]
    }
}

fn p2p_tag(is_bwd: bool, stage: usize, mb: usize) -> FireResult<u32> {
    if stage >= (1 << 15) {
        return Err(FireError::InvalidArgument(format!(
            "Pipeline P2P stage index {stage} exceeds maximum tag range (32767)"
        )));
    }
    if mb >= (1 << 16) {
        return Err(FireError::InvalidArgument(format!(
            "Pipeline P2P microbatch index {mb} exceeds maximum tag range (65535)"
        )));
    }
    let dir_bit = u32::from(is_bwd) << 31;
    Ok(dir_bit | ((stage as u32) << 16) | (mb as u32))
}

struct TaggedP2pState {
    pg: Arc<ProcessGroup>,
    my_rank: usize,
    local_mailboxes: HashMap<u32, Tensor>,
    in_flight_sends: Vec<Arc<WorkHandle>>,
}

impl TaggedP2pState {
    fn new(pg: Arc<ProcessGroup>) -> Self {
        let my_rank = pg.rank();
        Self {
            pg,
            my_rank,
            local_mailboxes: HashMap::new(),
            in_flight_sends: Vec::new(),
        }
    }

    fn send_tensor(&mut self, dst_rank: usize, tag: u32, tensor: &Tensor) -> FireResult<()> {
        if dst_rank == self.my_rank {
            let copy = no_grad(|| tensor.detach().clone_tensor())?;
            self.local_mailboxes.insert(tag, copy);
            return Ok(());
        }
        let op = P2POp::isend(tensor.detach(), dst_rank).with_tag(tag);
        let handles = self.pg.batch_isend_irecv(&[op])?;
        self.in_flight_sends.extend(handles);
        Ok(())
    }

    fn recv_tensor(
        &mut self,
        src_rank: usize,
        tag: u32,
        shape: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Tensor> {
        if src_rank == self.my_rank {
            let received = self.local_mailboxes.remove(&tag).ok_or_else(|| {
                FireError::BackendError(format!(
                    "Pipeline same-rank mailbox missing message for tag {tag:#x}"
                ))
            })?;
            if received.dims() != shape {
                return Err(FireError::ShapeMismatch(format!(
                    "Pipeline same-rank recv shape mismatch: expected {shape:?}, got {:?}",
                    received.dims()
                )));
            }
            if received.dtype() != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Pipeline same-rank recv dtype mismatch: expected {dtype}, got {}",
                    received.dtype()
                )));
            }
            if received.device() != device {
                return no_grad(|| received.to_device(device));
            }
            return Ok(received);
        }
        let buf = Tensor::zeros(shape, dtype, device)?;
        let op = P2POp::irecv(buf.clone(), src_rank).with_tag(tag);
        let handles = self.pg.batch_isend_irecv(&[op])?;
        for h in handles {
            h.wait()?;
        }
        Ok(buf)
    }

    fn finish_sends(&mut self) -> FireResult<()> {
        for h in self.in_flight_sends.drain(..) {
            h.wait()?;
        }
        Ok(())
    }
}

fn unique_trainable_params(params: &[Tensor]) -> Vec<Tensor> {
    let mut seen = HashSet::with_capacity(params.len());
    let mut out = Vec::with_capacity(params.len());
    for p in params {
        if p.requires_grad() && seen.insert(p.id()) {
            out.push(p.clone());
        }
    }
    out
}

fn accumulate_grad(target: &Tensor, grad_tensor: Tensor) -> FireResult<()> {
    let detached = grad_tensor.detach();
    let next = match target.grad() {
        Some(prev) => no_grad(|| prev.add(&detached))?,
        None => detached,
    };
    target.set_grad(Some(next));
    Ok(())
}

fn extract_input_grad(inp: &Tensor) -> FireResult<Tensor> {
    match inp.grad() {
        Some(g) => Ok(g),
        None => Tensor::zeros(inp.dims(), inp.dtype(), inp.device()),
    }
}

fn run_last_stage_full_backward<L>(
    inp: &Tensor,
    out: &Tensor,
    target: &Tensor,
    num_microbatches: usize,
    loss_fn: &L,
    is_first: bool,
) -> FireResult<(f64, Option<Tensor>)>
where
    L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
{
    let loss = loss_fn(out, target)?;
    if loss.numel() != 1 {
        return Err(FireError::InvalidArgument(format!(
            "Pipeline loss_fn must return a scalar (1-element) tensor, got shape {}",
            loss.shape()
        )));
    }
    let loss_vals = loss.to_f64_vec()?;
    let loss_scalar = *loss_vals
        .first()
        .ok_or_else(|| FireError::InvalidArgument("Pipeline loss scalar has no data".into()))?;
    let inv_mb = 1.0 / (num_microbatches as f64);

    if loss.requires_grad() {
        if num_microbatches == 1 {
            loss.backward()?;
        } else {
            let scale = Tensor::full_with_dtype(loss.dims(), inv_mb, loss.dtype(), loss.device())?;
            let scaled_loss = loss.mul(&scale)?;
            scaled_loss.backward()?;
        }
    }

    let grad_in = if !is_first {
        Some(extract_input_grad(inp)?)
    } else {
        None
    };
    Ok((loss_scalar * inv_mb, grad_in))
}
