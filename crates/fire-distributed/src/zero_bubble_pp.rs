//! Interleaved 1F1B (`ScheduleInterleaved1F1B`) and Zero-Bubble Pipeline Parallelism
//! (`ScheduleInterleavedZeroBubble`, ZB-H1/ZB-V style) over round-robin virtual stages
//! (`InterleavedStage`).
//!
//! - [`InterleavedStage`] wraps `V` virtual [`PipelineStage`]s assigned round-robin to each
//!   rank (`global_stage = rank + v * world_size`, `total_stages = world_size * V`).
//! - [`ScheduleInterleaved1F1B`] executes warmup forwards, steady-state interleaved 1F1B, and
//!   cooldown backwards across all virtual stages using tagged full-duplex P2P communication.
//! - [`ScheduleInterleavedZeroBubble`] splits each microbatch backward pass into:
//!   1. **`B` (`BackwardInput`)**: computes activation-input gradient `dX` via
//!      `fire_tensor::grad(..., retain_graph = true)` and immediately forwards `dX` to the
//!      previous stage to unblock upstream ranks with zero weight-gradient wait.
//!   2. **`W` (`BackwardWeight`)**: enqueues deferred parameter-gradient work into a local
//!      FIFO `w_queue` and drains it during pipeline bubble slots and cooldown via
//!      `fire_tensor::grad(..., retain_graph = false)`, accumulating exact gradients into
//!      every stage parameter's `.grad` slot.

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

// =============================================================================
// Internal Schedule Plan, Autograd, and Tagged P2P Helpers
// =============================================================================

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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::thread;

    use fire_nn::{Linear, Module};
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::group::DistBackend;

    fn mse_mean(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
        let diff = pred.sub(target)?;
        diff.mul(&diff)?.mean_dims(&[], false)
    }

    fn make_groups(backend: DistBackend, world_size: usize) -> Vec<Arc<ProcessGroup>> {
        match backend {
            DistBackend::InProc => ProcessGroup::init_inproc(world_size).expect("init_inproc"),
            DistBackend::Tcp => {
                ProcessGroup::init_tcp_ephemeral(world_size).expect("init_tcp_ephemeral")
            }
        }
    }

    fn run_ranks<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(Arc<ProcessGroup>) -> T + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let handles: Vec<_> = groups
            .into_iter()
            .map(|pg| {
                let f = Arc::clone(&f);
                thread::spawn(move || f(pg))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread panicked"))
            .collect()
    }

    fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: actual={a}, expected={e}, diff={} (tol={tol})",
                (a - e).abs()
            );
        }
    }

    fn split_dim0(t: &Tensor, num_chunks: usize) -> Vec<Tensor> {
        let total = t.dims()[0];
        assert_eq!(total % num_chunks, 0);
        let chunk = total / num_chunks;
        (0..num_chunks)
            .map(|i| {
                t.narrow(0, i * chunk, chunk)
                    .expect("narrow")
                    .clone_tensor()
                    .expect("clone")
            })
            .collect()
    }

    struct MlpLayer {
        linear: Linear,
        apply_relu: bool,
    }

    impl MlpLayer {
        fn new(w: Tensor, b: Tensor, apply_relu: bool) -> FireResult<Self> {
            Ok(Self {
                linear: Linear::from_tensors(w, Some(b))?,
                apply_relu,
            })
        }
    }

    impl Module for MlpLayer {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            let y = self.linear.forward(x)?;
            if self.apply_relu {
                y.relu()
            } else {
                Ok(y)
            }
        }

        fn parameters(&self) -> Vec<Tensor> {
            self.linear.parameters()
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            self.linear.named_parameters()
        }
    }

    #[test]
    fn interleaved_1f1b_and_zero_bubble_4stage_2rank_match_sequential_mlp() -> FireResult<()> {
        // 4-layer MLP with heterogeneous hidden widths: 4 -> 8 -> 6 -> 5 -> 3.
        let batch = 8usize;
        let num_mb = 4usize;
        let mb_batch = batch / num_mb;

        let x = Tensor::deterministic_sin(&[batch, 4], 1401.0, 0.8, Device::Cpu)?;
        let y = Tensor::deterministic_sin(&[batch, 3], 1402.0, 0.6, Device::Cpu)?;

        let w0_i = Tensor::deterministic_sin(&[8, 4], 1410.0, 0.4, Device::Cpu)?;
        let b0_i = Tensor::deterministic_sin(&[8], 1411.0, 0.1, Device::Cpu)?;
        let w1_i = Tensor::deterministic_sin(&[6, 8], 1412.0, 0.4, Device::Cpu)?;
        let b1_i = Tensor::deterministic_sin(&[6], 1413.0, 0.1, Device::Cpu)?;
        let w2_i = Tensor::deterministic_sin(&[5, 6], 1414.0, 0.4, Device::Cpu)?;
        let b2_i = Tensor::deterministic_sin(&[5], 1415.0, 0.1, Device::Cpu)?;
        let w3_i = Tensor::deterministic_sin(&[3, 5], 1416.0, 0.4, Device::Cpu)?;
        let b3_i = Tensor::deterministic_sin(&[3], 1417.0, 0.1, Device::Cpu)?;

        // Sequential un-pipelined full-batch reference across all 4 layers.
        let w0_r = w0_i.clone_tensor()?.with_requires_grad(true);
        let b0_r = b0_i.clone_tensor()?.with_requires_grad(true);
        let w1_r = w1_i.clone_tensor()?.with_requires_grad(true);
        let b1_r = b1_i.clone_tensor()?.with_requires_grad(true);
        let w2_r = w2_i.clone_tensor()?.with_requires_grad(true);
        let b2_r = b2_i.clone_tensor()?.with_requires_grad(true);
        let w3_r = w3_i.clone_tensor()?.with_requires_grad(true);
        let b3_r = b3_i.clone_tensor()?.with_requires_grad(true);

        let l0 = MlpLayer::new(w0_r.clone(), b0_r.clone(), true)?;
        let l1 = MlpLayer::new(w1_r.clone(), b1_r.clone(), true)?;
        let l2 = MlpLayer::new(w2_r.clone(), b2_r.clone(), true)?;
        let l3 = MlpLayer::new(w3_r.clone(), b3_r.clone(), false)?;

        let pred_ref = l3.forward(&l2.forward(&l1.forward(&l0.forward(&x)?)?)?)?;
        let loss_ref = mse_mean(&pred_ref, &y)?;
        loss_ref.backward()?;

        let ref_loss = loss_ref.item_f32()?;
        let ref_pred = pred_ref.to_f32_vec()?;
        let ref_grads = [
            w0_r.grad().expect("gw0").to_f32_vec()?,
            b0_r.grad().expect("gb0").to_f32_vec()?,
            w1_r.grad().expect("gw1").to_f32_vec()?,
            b1_r.grad().expect("gb1").to_f32_vec()?,
            w2_r.grad().expect("gw2").to_f32_vec()?,
            b2_r.grad().expect("gb2").to_f32_vec()?,
            w3_r.grad().expect("gw3").to_f32_vec()?,
            b3_r.grad().expect("gb3").to_f32_vec()?,
        ];

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            for use_zero_bubble in [false, true] {
                let groups = make_groups(backend, 2);
                let x_mbs = Arc::new(split_dim0(&x, num_mb));
                let y_mbs = Arc::new(split_dim0(&y, num_mb));
                let weights = Arc::new(vec![
                    w0_i.clone_tensor()?,
                    b0_i.clone_tensor()?,
                    w1_i.clone_tensor()?,
                    b1_i.clone_tensor()?,
                    w2_i.clone_tensor()?,
                    b2_i.clone_tensor()?,
                    w3_i.clone_tensor()?,
                    b3_i.clone_tensor()?,
                ]);

                let res = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    if r == 0 {
                        // Rank 0 owns global stages 0 (4->8) and 2 (6->5).
                        let w0 = weights[0].clone_tensor().unwrap().with_requires_grad(true);
                        let b0 = weights[1].clone_tensor().unwrap().with_requires_grad(true);
                        let w2 = weights[4].clone_tensor().unwrap().with_requires_grad(true);
                        let b2 = weights[5].clone_tensor().unwrap().with_requires_grad(true);
                        let s0 = MlpLayer::new(w0.clone(), b0.clone(), true).unwrap();
                        let s2 = MlpLayer::new(w2.clone(), b2.clone(), true).unwrap();
                        let istage = InterleavedStage::new(vec![s0, s2], pg).unwrap();
                        assert_eq!(istage.stage_indices(), &[0, 2]);
                        assert_eq!(istage.total_stages(), 4);
                        assert!(istage.has_first_stage());
                        assert!(!istage.has_last_stage());

                        let act_shapes: [&[usize]; 2] = [&[mb_batch, 4], &[mb_batch, 6]];
                        let maybe_trace = if use_zero_bubble {
                            let zb = ScheduleInterleavedZeroBubble::new(num_mb)
                                .unwrap()
                                .step(
                                    &istage,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    &act_shapes,
                                    DType::F32,
                                    Device::Cpu,
                                    mse_mean,
                                )
                                .unwrap();
                            assert!(zb.loss.is_none());
                            assert!(zb.microbatch_outputs.is_empty());
                            Some(zb.trace)
                        } else {
                            let out = ScheduleInterleaved1F1B::new(num_mb)
                                .unwrap()
                                .step(
                                    &istage,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    &act_shapes,
                                    DType::F32,
                                    Device::Cpu,
                                    mse_mean,
                                )
                                .unwrap();
                            assert!(out.loss.is_none());
                            assert!(out.microbatch_outputs.is_empty());
                            None
                        };

                        (
                            None,
                            Vec::new(),
                            vec![
                                w0.grad().expect("gw0").to_f32_vec().unwrap(),
                                b0.grad().expect("gb0").to_f32_vec().unwrap(),
                                w2.grad().expect("gw2").to_f32_vec().unwrap(),
                                b2.grad().expect("gb2").to_f32_vec().unwrap(),
                            ],
                            maybe_trace,
                        )
                    } else {
                        // Rank 1 owns global stages 1 (8->6) and 3 (5->3).
                        let w1 = weights[2].clone_tensor().unwrap().with_requires_grad(true);
                        let b1 = weights[3].clone_tensor().unwrap().with_requires_grad(true);
                        let w3 = weights[6].clone_tensor().unwrap().with_requires_grad(true);
                        let b3 = weights[7].clone_tensor().unwrap().with_requires_grad(true);
                        let s1 = MlpLayer::new(w1.clone(), b1.clone(), true).unwrap();
                        let s3 = MlpLayer::new(w3.clone(), b3.clone(), false).unwrap();
                        let istage = InterleavedStage::new(vec![s1, s3], pg).unwrap();
                        assert_eq!(istage.stage_indices(), &[1, 3]);
                        assert_eq!(istage.total_stages(), 4);
                        assert!(!istage.has_first_stage());
                        assert!(istage.has_last_stage());

                        let act_shapes: [&[usize]; 2] = [&[mb_batch, 8], &[mb_batch, 5]];
                        let (loss, outputs, maybe_trace) = if use_zero_bubble {
                            let zb = ScheduleInterleavedZeroBubble::new(num_mb)
                                .unwrap()
                                .step(
                                    &istage,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    &act_shapes,
                                    DType::F32,
                                    Device::Cpu,
                                    mse_mean,
                                )
                                .unwrap();
                            (zb.loss, zb.microbatch_outputs, Some(zb.trace))
                        } else {
                            let out = ScheduleInterleaved1F1B::new(num_mb)
                                .unwrap()
                                .step(
                                    &istage,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    &act_shapes,
                                    DType::F32,
                                    Device::Cpu,
                                    mse_mean,
                                )
                                .unwrap();
                            (out.loss, out.microbatch_outputs, None)
                        };

                        let refs: Vec<&Tensor> = outputs.iter().collect();
                        let full_pred = Tensor::cat(&refs, 0).unwrap().to_f32_vec().unwrap();
                        (
                            loss,
                            full_pred,
                            vec![
                                w1.grad().expect("gw1").to_f32_vec().unwrap(),
                                b1.grad().expect("gb1").to_f32_vec().unwrap(),
                                w3.grad().expect("gw3").to_f32_vec().unwrap(),
                                b3.grad().expect("gb3").to_f32_vec().unwrap(),
                            ],
                            maybe_trace,
                        )
                    }
                });

                let label = format!("{backend:?}/zb={use_zero_bubble}");
                let got_loss = res[1].0.expect("last stage loss");
                assert!(
                    (got_loss - ref_loss).abs() <= 1e-4,
                    "{label}: loss {got_loss} vs ref {ref_loss}"
                );
                assert_close(&format!("{label} pred"), &res[1].1, &ref_pred, 1e-4);

                // Stage 0 & 2 grads from rank 0; stage 1 & 3 grads from rank 1.
                assert_close(&format!("{label} gw0"), &res[0].2[0], &ref_grads[0], 1e-4);
                assert_close(&format!("{label} gb0"), &res[0].2[1], &ref_grads[1], 1e-4);
                assert_close(&format!("{label} gw1"), &res[1].2[0], &ref_grads[2], 1e-4);
                assert_close(&format!("{label} gb1"), &res[1].2[1], &ref_grads[3], 1e-4);
                assert_close(&format!("{label} gw2"), &res[0].2[2], &ref_grads[4], 1e-4);
                assert_close(&format!("{label} gb2"), &res[0].2[3], &ref_grads[5], 1e-4);
                assert_close(&format!("{label} gw3"), &res[1].2[2], &ref_grads[6], 1e-4);
                assert_close(&format!("{label} gb3"), &res[1].2[3], &ref_grads[7], 1e-4);

                if use_zero_bubble {
                    for (rank_idx, rank_out) in res.iter().enumerate() {
                        let trace = rank_out.3.as_ref().expect("zero-bubble trace");
                        assert_eq!(trace.count_forward(), num_mb * 2);
                        assert_eq!(trace.count_backward_input(), num_mb * 2);
                        assert_eq!(trace.count_backward_weight(), num_mb * 2);
                        assert!(
                            trace.verify_b_before_w(),
                            "{label} rank {rank_idx}: invalid F < B < W ordering: {:?}",
                            trace.events
                        );
                        assert!(
                            trace.has_deferred_weights(),
                            "{label} rank {rank_idx}: expected deferred W tasks: {:?}",
                            trace.events
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn interleaved_schedule_plan_is_deadlock_free_across_topologies() {
        // Discrete-event dependency simulator verifying deadlock freedom for every (P, V, M)
        // across 1..=5 ranks, 1..=4 virtual stages, and 1..=12 microbatches.
        #[derive(Clone, Copy)]
        enum Op {
            Fwd(usize, usize), // (mb, global_stage)
            Bwd(usize, usize), // (mb, global_stage)
        }

        for p in 1..=6usize {
            for v in 1..=5usize {
                let total_stages = p * v;
                for m in 1..=16usize {
                    let mut rank_ops: Vec<Vec<Op>> = Vec::with_capacity(p);
                    for r in 0..p {
                        let plan = build_interleaved_plan(p, v, r, m).expect("valid plan");
                        let warmup = plan.num_warmup;
                        let steady = plan.fwd_order.len() - warmup;
                        let mut ops = Vec::with_capacity(plan.fwd_order.len() * 2);
                        for &(mb, vi) in &plan.fwd_order[..warmup] {
                            ops.push(Op::Fwd(mb, r + vi * p));
                        }
                        for i in 0..steady {
                            let (f_mb, f_v) = plan.fwd_order[warmup + i];
                            ops.push(Op::Fwd(f_mb, r + f_v * p));
                            let (b_mb, b_v) = plan.bwd_order[i];
                            ops.push(Op::Bwd(b_mb, r + b_v * p));
                        }
                        for &(b_mb, b_v) in &plan.bwd_order[steady..] {
                            ops.push(Op::Bwd(b_mb, r + b_v * p));
                        }
                        rank_ops.push(ops);
                    }

                    let mut pcs = vec![0usize; p];
                    let mut fwd_done: HashSet<(usize, usize)> = HashSet::new();
                    let mut bwd_done: HashSet<(usize, usize)> = HashSet::new();

                    loop {
                        let mut progressed = false;
                        for r in 0..p {
                            if pcs[r] >= rank_ops[r].len() {
                                continue;
                            }
                            let ready = match rank_ops[r][pcs[r]] {
                                Op::Fwd(mb, s) => s == 0 || fwd_done.contains(&(mb, s - 1)),
                                Op::Bwd(mb, s) => {
                                    fwd_done.contains(&(mb, s))
                                        && (s + 1 == total_stages
                                            || bwd_done.contains(&(mb, s + 1)))
                                }
                            };
                            if ready {
                                match rank_ops[r][pcs[r]] {
                                    Op::Fwd(mb, s) => {
                                        fwd_done.insert((mb, s));
                                    }
                                    Op::Bwd(mb, s) => {
                                        bwd_done.insert((mb, s));
                                    }
                                }
                                pcs[r] += 1;
                                progressed = true;
                            }
                        }
                        if !progressed {
                            break;
                        }
                    }

                    for r in 0..p {
                        assert_eq!(
                            pcs[r],
                            rank_ops[r].len(),
                            "deadlock detected for P={p}, V={v}, M={m} at rank {r} (pc={}, total={})",
                            pcs[r],
                            rank_ops[r].len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn zero_bubble_single_rank_multi_vstage_and_validation_errors() -> FireResult<()> {
        let pg = ProcessGroup::init_inproc(1)?.remove(0);

        // Validation guards.
        assert!(matches!(
            InterleavedStage::<Linear>::new(vec![], Arc::clone(&pg)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ScheduleInterleaved1F1B::new(0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ScheduleInterleavedZeroBubble::new(0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            build_interleaved_plan(2, 2, 0, usize::MAX),
            Err(FireError::InvalidArgument(_))
        ));
        // Distinct ProcessGroups with identical rank/world_size must be rejected by from_stages.
        let pg_other = ProcessGroup::init_inproc(1)?.remove(0);
        let mismatch_a = PipelineStage::new(
            0,
            1,
            Linear::new(2, 2, false, 1, Device::Cpu)?,
            Arc::clone(&pg),
        )?;
        let mismatch_b =
            PipelineStage::new(0, 1, Linear::new(2, 2, false, 2, Device::Cpu)?, pg_other)?;
        assert!(matches!(
            InterleavedStage::from_stages(vec![mismatch_a, mismatch_b]),
            Err(FireError::InvalidArgument(_))
        ));
        // Tag-range overflow guard on num_microbatches >= (1 << 16).
        let tag_stage = InterleavedStage::new(
            vec![Linear::new(2, 2, false, 3, Device::Cpu)?],
            Arc::clone(&pg),
        )?;
        assert!(matches!(
            ScheduleInterleaved1F1B::new(1 << 16)?.step(
                &tag_stage,
                None,
                None,
                &[&[1, 2]],
                DType::F32,
                Device::Cpu,
                mse_mean,
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // Single-rank 2-virtual-stage parity test exercising same-rank local mailbox transfer.
        let x =
            Tensor::deterministic_sin(&[6, 4], 1430.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::deterministic_sin(&[6, 4], 1431.0, 0.5, Device::Cpu)?;
        let w0 = Tensor::deterministic_sin(&[4, 4], 1432.0, 0.4, Device::Cpu)?;
        let b0 = Tensor::deterministic_sin(&[4], 1433.0, 0.1, Device::Cpu)?;
        let w1 = Tensor::deterministic_sin(&[4, 4], 1434.0, 0.4, Device::Cpu)?;
        let b1 = Tensor::deterministic_sin(&[4], 1435.0, 0.1, Device::Cpu)?;

        // Reference.
        let w0_r = w0.clone_tensor()?.with_requires_grad(true);
        let b0_r = b0.clone_tensor()?.with_requires_grad(true);
        let w1_r = w1.clone_tensor()?.with_requires_grad(true);
        let b1_r = b1.clone_tensor()?.with_requires_grad(true);
        let x_r = x.clone_tensor()?.with_requires_grad(true);
        let pred_r = MlpLayer::new(w1_r.clone(), b1_r.clone(), false)?
            .forward(&MlpLayer::new(w0_r.clone(), b0_r.clone(), true)?.forward(&x_r)?)?;
        mse_mean(&pred_r, &y)?.backward()?;

        // Zero-bubble on 1 rank with 2 virtual stages & uniform act_shapes of length 1.
        let w0_z = w0.clone_tensor()?.with_requires_grad(true);
        let b0_z = b0.clone_tensor()?.with_requires_grad(true);
        let w1_z = w1.clone_tensor()?.with_requires_grad(true);
        let b1_z = b1.clone_tensor()?.with_requires_grad(true);
        let ps0 = PipelineStage::new(
            0,
            1,
            MlpLayer::new(w0_z.clone(), b0_z.clone(), true)?,
            Arc::clone(&pg),
        )?;
        let ps1 = PipelineStage::new(
            0,
            1,
            MlpLayer::new(w1_z.clone(), b1_z.clone(), false)?,
            Arc::clone(&pg),
        )?;
        let istage = InterleavedStage::from_stages(vec![ps0, ps1])?;
        assert!(istage.has_first_stage() && istage.has_last_stage());

        let x_mbs: Vec<Tensor> = split_dim0(&x, 3)
            .into_iter()
            .map(|t| t.with_requires_grad(true))
            .collect();
        let y_mbs = split_dim0(&y, 3);
        let zb_out = ScheduleInterleavedZeroBubble::new(3)?.step(
            &istage,
            Some(&x_mbs),
            Some(&y_mbs),
            &[&[2, 4]],
            DType::F32,
            Device::Cpu,
            mse_mean,
        )?;

        assert!(zb_out.trace.verify_b_before_w());
        assert!(zb_out.trace.has_deferred_weights());
        assert_close(
            "single-rank gw0",
            &w0_z.grad().expect("gw0").to_f32_vec()?,
            &w0_r.grad().expect("ref gw0").to_f32_vec()?,
            1e-4,
        );
        assert_close(
            "single-rank gw1",
            &w1_z.grad().expect("gw1").to_f32_vec()?,
            &w1_r.grad().expect("ref gw1").to_f32_vec()?,
            1e-4,
        );
        let gx_mbs: Vec<Tensor> = x_mbs
            .iter()
            .map(|mb| mb.grad().expect("stage-0 input grad"))
            .collect();
        let gx_refs: Vec<&Tensor> = gx_mbs.iter().collect();
        let gx_full = Tensor::cat(&gx_refs, 0)?.to_f32_vec()?;
        assert_close(
            "single-rank gx",
            &gx_full,
            &x_r.grad().expect("ref gx").to_f32_vec()?,
            1e-4,
        );
        Ok(())
    }

    #[test]
    fn zero_bubble_3rank_6stage_uneven_microbatches_and_frozen_param() -> FireResult<()> {
        // 3 ranks x 2 virtual stages = 6 stages, M = 5 microbatches (not divisible by P = 3),
        // with stage-2 bias frozen (`requires_grad = false`).
        let num_mb = 5usize;
        let x = Tensor::deterministic_sin(&[num_mb, 4], 1450.0, 0.7, Device::Cpu)?;
        let y = Tensor::deterministic_sin(&[num_mb, 4], 1451.0, 0.6, Device::Cpu)?;

        let mut ws = Vec::with_capacity(6);
        let mut bs = Vec::with_capacity(6);
        for s in 0..6usize {
            ws.push(Tensor::deterministic_sin(
                &[4, 4],
                1460.0 + s as f64 * 2.0,
                0.35,
                Device::Cpu,
            )?);
            bs.push(Tensor::deterministic_sin(
                &[4],
                1461.0 + s as f64 * 2.0,
                0.1,
                Device::Cpu,
            )?);
        }

        // Sequential 6-layer reference.
        let mut ref_w = Vec::with_capacity(6);
        let mut ref_b = Vec::with_capacity(6);
        let mut cur = x.clone_tensor()?;
        for s in 0..6usize {
            let w = ws[s].clone_tensor()?.with_requires_grad(true);
            let b = bs[s].clone_tensor()?.with_requires_grad(s != 2);
            let layer = MlpLayer::new(w.clone(), b.clone(), s < 5)?;
            cur = layer.forward(&cur)?;
            ref_w.push(w);
            ref_b.push(b);
        }
        let ref_loss = mse_mean(&cur, &y)?;
        ref_loss.backward()?;
        let ref_gw: Vec<Vec<f32>> = ref_w
            .iter()
            .map(|w| w.grad().expect("gw").to_f32_vec().expect("v"))
            .collect();

        let groups = make_groups(DistBackend::InProc, 3);
        let x_mbs = Arc::new(split_dim0(&x, num_mb));
        let y_mbs = Arc::new(split_dim0(&y, num_mb));
        let ws_arc = Arc::new(ws);
        let bs_arc = Arc::new(bs);

        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let s0 = r;
            let s1 = r + 3;
            let w0 = ws_arc[s0].clone_tensor().unwrap().with_requires_grad(true);
            let b0 = bs_arc[s0]
                .clone_tensor()
                .unwrap()
                .with_requires_grad(s0 != 2);
            let w1 = ws_arc[s1].clone_tensor().unwrap().with_requires_grad(true);
            let b1 = bs_arc[s1].clone_tensor().unwrap().with_requires_grad(true);
            let m0 = MlpLayer::new(w0.clone(), b0.clone(), true).unwrap();
            let m1 = MlpLayer::new(w1.clone(), b1, s1 < 5).unwrap();
            let istage = InterleavedStage::new(vec![m0, m1], pg).unwrap();

            let zb = ScheduleInterleavedZeroBubble::new(num_mb)
                .unwrap()
                .step(
                    &istage,
                    if r == 0 { Some(x_mbs.as_slice()) } else { None },
                    if r == 2 { Some(y_mbs.as_slice()) } else { None },
                    &[&[1, 4]],
                    DType::F32,
                    Device::Cpu,
                    mse_mean,
                )
                .unwrap();

            assert!(zb.trace.verify_b_before_w());
            assert!(zb.trace.has_deferred_weights());
            if s0 == 2 {
                assert!(b0.grad().is_none(), "frozen stage-2 bias must have no grad");
            }
            (
                zb.loss,
                w0.grad().expect("gw0").to_f32_vec().unwrap(),
                w1.grad().expect("gw1").to_f32_vec().unwrap(),
            )
        });

        assert!((res[2].0.expect("loss") - ref_loss.item_f32()?).abs() <= 1e-4);
        for r in 0..3usize {
            assert_close(&format!("6stage gw{}", r), &res[r].1, &ref_gw[r], 1e-4);
            assert_close(
                &format!("6stage gw{}", r + 3),
                &res[r].2,
                &ref_gw[r + 3],
                1e-4,
            );
        }
        Ok(())
    }
}
