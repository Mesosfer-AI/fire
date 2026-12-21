//! Pipeline parallelism (`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`).

use std::collections::VecDeque;
use std::sync::Arc;

use fire_nn::Module;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::collectives::{recv, send};
use crate::group::ProcessGroup;

/// A single stage within a `num_stages`-stage pipeline-parallel model partition.
///
/// Each rank `r` in `0..num_stages` owns one `PipelineStage` wrapping its local submodule `M`
/// and bound to the process group `pg` (`pg.world_size() == num_stages` and `pg.rank() == r`).
#[derive(Debug)]
pub struct PipelineStage<M: Module> {
    stage_index: usize,
    num_stages: usize,
    module: M,
    pg: Arc<ProcessGroup>,
}

impl<M: Module> PipelineStage<M> {
    /// Creates a validated pipeline stage bound to rank `stage_index` of `num_stages`.
    pub fn new(
        stage_index: usize,
        num_stages: usize,
        module: M,
        pg: Arc<ProcessGroup>,
    ) -> FireResult<Self> {
        if num_stages == 0 {
            return Err(FireError::InvalidArgument(
                "PipelineStage requires num_stages >= 1".into(),
            ));
        }
        if stage_index >= num_stages {
            return Err(FireError::InvalidArgument(format!(
                "PipelineStage stage_index ({stage_index}) must be < num_stages ({num_stages})"
            )));
        }
        if pg.world_size() != num_stages {
            return Err(FireError::InvalidArgument(format!(
                "PipelineStage pg.world_size() ({}) must match num_stages ({num_stages})",
                pg.world_size()
            )));
        }
        if pg.rank() != stage_index {
            return Err(FireError::InvalidArgument(format!(
                "PipelineStage pg.rank() ({}) must match stage_index ({stage_index})",
                pg.rank()
            )));
        }
        Ok(Self {
            stage_index,
            num_stages,
            module,
            pg,
        })
    }

    /// Zero-based index of this stage (`0..num_stages`).
    #[inline]
    pub fn stage_index(&self) -> usize {
        self.stage_index
    }

    /// Total number of stages in the pipeline.
    #[inline]
    pub fn num_stages(&self) -> usize {
        self.num_stages
    }

    /// Returns `true` if this is the first pipeline stage (`stage_index == 0`).
    #[inline]
    pub fn is_first(&self) -> bool {
        self.stage_index == 0
    }

    /// Returns `true` if this is the final pipeline stage (`stage_index + 1 == num_stages`).
    #[inline]
    pub fn is_last(&self) -> bool {
        self.stage_index + 1 == self.num_stages
    }

    /// Immutable reference to the stage's local submodule.
    #[inline]
    pub fn module(&self) -> &M {
        &self.module
    }

    /// Mutable reference to the stage's local submodule.
    #[inline]
    pub fn module_mut(&mut self) -> &mut M {
        &mut self.module
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }
}

/// Output summary produced by a pipeline schedule step (`GPipe` or `1F1B`).
///
/// - On the final stage (`stage.is_last()`), `loss` is `Some(mean_loss)` averaged across all
///   microbatches and `microbatch_outputs` holds the detached outputs in microbatch order `0..M`.
/// - On non-final stages, `loss` is `None` and `microbatch_outputs` is empty so intermediate
///   activations can be released immediately during 1F1B backward execution.
#[derive(Debug, Clone)]
pub struct PipelineStepOutput {
    pub loss: Option<f32>,
    pub microbatch_outputs: Vec<Tensor>,
}

/// All-forward then all-backward GPipe pipeline schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleGPipe {
    pub num_microbatches: usize,
}

impl ScheduleGPipe {
    /// Creates a GPipe schedule for `num_microbatches` (`>= 1`).
    pub fn new(num_microbatches: usize) -> FireResult<Self> {
        if num_microbatches == 0 {
            return Err(FireError::InvalidArgument(
                "ScheduleGPipe requires num_microbatches >= 1".into(),
            ));
        }
        Ok(Self { num_microbatches })
    }

    /// Configured number of microbatches per step.
    #[inline]
    pub fn num_microbatches(&self) -> usize {
        self.num_microbatches
    }

    /// Executes one full forward + backward GPipe training step on `stage`.
    #[allow(clippy::too_many_arguments)]
    pub fn step<M, L>(
        &self,
        stage: &PipelineStage<M>,
        input_microbatches: Option<&[Tensor]>,
        targets: Option<&[Tensor]>,
        act_shape: &[usize],
        act_dtype: DType,
        act_device: Device,
        loss_fn: L,
    ) -> FireResult<PipelineStepOutput>
    where
        M: Module,
        L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    {
        run_gpipe_step(
            stage,
            input_microbatches,
            targets,
            self.num_microbatches,
            act_shape,
            act_dtype,
            act_device,
            loss_fn,
        )
    }
}

/// Memory-efficient One-Forward-One-Backward (1F1B) pipeline schedule bounding peak live
/// activations per stage to `<= num_stages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Schedule1F1B {
    pub num_microbatches: usize,
}

impl Schedule1F1B {
    /// Creates a 1F1B schedule for `num_microbatches` (`>= 1`).
    pub fn new(num_microbatches: usize) -> FireResult<Self> {
        if num_microbatches == 0 {
            return Err(FireError::InvalidArgument(
                "Schedule1F1B requires num_microbatches >= 1".into(),
            ));
        }
        Ok(Self { num_microbatches })
    }

    /// Configured number of microbatches per step.
    #[inline]
    pub fn num_microbatches(&self) -> usize {
        self.num_microbatches
    }

    /// Executes one full forward + backward 1F1B training step on `stage`.
    #[allow(clippy::too_many_arguments)]
    pub fn step<M, L>(
        &self,
        stage: &PipelineStage<M>,
        input_microbatches: Option<&[Tensor]>,
        targets: Option<&[Tensor]>,
        act_shape: &[usize],
        act_dtype: DType,
        act_device: Device,
        loss_fn: L,
    ) -> FireResult<PipelineStepOutput>
    where
        M: Module,
        L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    {
        run_1f1b_step(
            stage,
            input_microbatches,
            targets,
            self.num_microbatches,
            act_shape,
            act_dtype,
            act_device,
            loss_fn,
        )
    }
}

fn validate_pipeline_inputs<M: Module>(
    stage: &PipelineStage<M>,
    input_microbatches: Option<&[Tensor]>,
    targets: Option<&[Tensor]>,
    num_microbatches: usize,
    op_name: &str,
) -> FireResult<()> {
    if num_microbatches == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: num_microbatches must be >= 1"
        )));
    }
    if stage.is_first() {
        let Some(inps) = input_microbatches else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: first stage requires input_microbatches of length {num_microbatches}"
            )));
        };
        if inps.len() != num_microbatches {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: first stage input_microbatches length ({}) must equal num_microbatches ({num_microbatches})",
                inps.len()
            )));
        }
    }
    if stage.is_last() {
        let Some(tgts) = targets else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: last stage requires targets of length {num_microbatches}"
            )));
        };
        if tgts.len() != num_microbatches {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: last stage targets length ({}) must equal num_microbatches ({num_microbatches})",
                tgts.len()
            )));
        }
    }
    Ok(())
}

fn recv_activation(
    pg: &Arc<ProcessGroup>,
    src_rank: usize,
    act_shape: &[usize],
    act_dtype: DType,
    act_device: Device,
) -> FireResult<Tensor> {
    let buf = Tensor::zeros(act_shape, act_dtype, act_device)?;
    recv(pg, &buf, src_rank)?;
    Ok(buf.with_requires_grad(true))
}

fn recv_grad_output(
    pg: &Arc<ProcessGroup>,
    src_rank: usize,
    out_tensor: &Tensor,
) -> FireResult<Tensor> {
    let buf = Tensor::zeros(out_tensor.dims(), out_tensor.dtype(), out_tensor.device())?;
    recv(pg, &buf, src_rank)?;
    Ok(buf)
}

fn extract_input_grad(inp: &Tensor) -> FireResult<Tensor> {
    match inp.grad() {
        Some(g) => Ok(g),
        None => Tensor::zeros(inp.dims(), inp.dtype(), inp.device()),
    }
}

fn run_last_stage_backward<L>(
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

fn run_non_last_stage_backward(
    inp: &Tensor,
    out: &Tensor,
    grad_out: Tensor,
    is_first: bool,
) -> FireResult<Option<Tensor>> {
    if out.requires_grad() {
        out.backward_with_grad(grad_out)?;
    }
    if !is_first {
        Ok(Some(extract_input_grad(inp)?))
    } else {
        Ok(None)
    }
}

/// Deadlock-free paired exchange between stage `s` and `s + 1` in 1F1B steady state:
/// sends `out_fwd` to `s + 1` and receives `grad_bwd` matching `out_bwd_ref` from `s + 1`.
///
/// Even stages send before receiving; odd stages receive before sending. Since adjacent stages
/// always have opposite parity, every boundary pair matches in strict lockstep without relying
/// on OS socket buffer capacity.
fn send_fwd_recv_bwd(
    stage_index: usize,
    pg: &Arc<ProcessGroup>,
    out_fwd: &Tensor,
    out_bwd_ref: &Tensor,
) -> FireResult<Tensor> {
    let next_rank = stage_index + 1;
    if stage_index.is_multiple_of(2) {
        send(pg, out_fwd, next_rank)?;
        recv_grad_output(pg, next_rank, out_bwd_ref)
    } else {
        let grad_out = recv_grad_output(pg, next_rank, out_bwd_ref)?;
        send(pg, out_fwd, next_rank)?;
        Ok(grad_out)
    }
}

/// Deadlock-free paired exchange between stage `s` and `s - 1` in 1F1B steady state:
/// sends `grad_bwd` to `s - 1` and receives the next microbatch activation from `s - 1`.
///
/// Even stages send before receiving; odd stages receive before sending (exact dual of
/// [`send_fwd_recv_bwd`] on stage `s - 1`).
fn send_bwd_recv_fwd(
    stage_index: usize,
    pg: &Arc<ProcessGroup>,
    grad_bwd: &Tensor,
    act_shape: &[usize],
    act_dtype: DType,
    act_device: Device,
) -> FireResult<Tensor> {
    let prev_rank = stage_index - 1;
    if stage_index.is_multiple_of(2) {
        send(pg, grad_bwd, prev_rank)?;
        recv_activation(pg, prev_rank, act_shape, act_dtype, act_device)
    } else {
        let next_inp = recv_activation(pg, prev_rank, act_shape, act_dtype, act_device)?;
        send(pg, grad_bwd, prev_rank)?;
        Ok(next_inp)
    }
}

/// Runs one complete GPipe microbatch step (all `M` forwards, then all `M` backwards in reverse)
/// on `stage`, accumulating full-batch-equivalent gradients into `stage.module().parameters()`.
#[allow(clippy::too_many_arguments)]
pub fn run_gpipe_step<M, L>(
    stage: &PipelineStage<M>,
    input_microbatches: Option<&[Tensor]>,
    targets: Option<&[Tensor]>,
    num_microbatches: usize,
    act_shape: &[usize],
    act_dtype: DType,
    act_device: Device,
    loss_fn: L,
) -> FireResult<PipelineStepOutput>
where
    M: Module,
    L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
{
    validate_pipeline_inputs(
        stage,
        input_microbatches,
        targets,
        num_microbatches,
        "run_gpipe_step",
    )?;

    let pg = stage.pg();
    let s = stage.stage_index();
    let mut saved: Vec<(usize, Tensor, Tensor)> = Vec::with_capacity(num_microbatches);
    let mut microbatch_outputs: Vec<Tensor> = if stage.is_last() {
        Vec::with_capacity(num_microbatches)
    } else {
        Vec::new()
    };

    // Phase 1: Forward all M microbatches in order 0..M.
    for mb in 0..num_microbatches {
        let inp = if stage.is_first() {
            let inps = input_microbatches.ok_or_else(|| {
                FireError::InvalidArgument("run_gpipe_step: missing first-stage inputs".into())
            })?;
            inps[mb].clone()
        } else {
            recv_activation(pg, s - 1, act_shape, act_dtype, act_device)?
        };

        let out = stage.module().forward(&inp)?;
        if !stage.is_last() {
            send(pg, &out, s + 1)?;
        } else {
            microbatch_outputs.push(out.detach());
        }
        saved.push((mb, inp, out));
    }

    // Phase 2: Backward all M microbatches in reverse order (M-1)..=0.
    let mut loss_acc = 0.0_f64;
    while let Some((mb, inp, out)) = saved.pop() {
        let maybe_grad_in = if stage.is_last() {
            let tgts = targets.ok_or_else(|| {
                FireError::InvalidArgument("run_gpipe_step: missing last-stage targets".into())
            })?;
            let (contrib, grad_in) = run_last_stage_backward(
                &inp,
                &out,
                &tgts[mb],
                num_microbatches,
                &loss_fn,
                stage.is_first(),
            )?;
            loss_acc += contrib;
            grad_in
        } else {
            let grad_out = recv_grad_output(pg, s + 1, &out)?;
            run_non_last_stage_backward(&inp, &out, grad_out, stage.is_first())?
        };

        if let Some(grad_in) = maybe_grad_in {
            send(pg, &grad_in, s - 1)?;
        }
    }

    Ok(PipelineStepOutput {
        loss: if stage.is_last() {
            Some(loss_acc as f32)
        } else {
            None
        },
        microbatch_outputs,
    })
}

/// Runs one complete One-Forward-One-Backward (1F1B) microbatch step on `stage`, keeping at most
/// `num_stages` activations in flight per stage while accumulating exact full-batch-equivalent
/// gradients into `stage.module().parameters()`.
///
/// Uses even/odd stage communication ordering for steady-state bidirectional exchanges so all
/// stage counts `S >= 1` and microbatch counts `M >= 1` execute deadlock-free on both
/// `DistBackend::InProc` and `DistBackend::Tcp`.
#[allow(clippy::too_many_arguments)]
pub fn run_1f1b_step<M, L>(
    stage: &PipelineStage<M>,
    input_microbatches: Option<&[Tensor]>,
    targets: Option<&[Tensor]>,
    num_microbatches: usize,
    act_shape: &[usize],
    act_dtype: DType,
    act_device: Device,
    loss_fn: L,
) -> FireResult<PipelineStepOutput>
where
    M: Module,
    L: Fn(&Tensor, &Tensor) -> FireResult<Tensor>,
{
    validate_pipeline_inputs(
        stage,
        input_microbatches,
        targets,
        num_microbatches,
        "run_1f1b_step",
    )?;

    let pg = stage.pg();
    let s = stage.stage_index();
    let num_stages = stage.num_stages();
    let num_warmup = (num_stages - 1 - s).min(num_microbatches);
    let num_remaining = num_microbatches - num_warmup;

    let mut act_queue: VecDeque<(usize, Tensor, Tensor)> =
        VecDeque::with_capacity(num_warmup.saturating_add(1));
    let mut microbatch_outputs: Vec<Tensor> = if stage.is_last() {
        Vec::with_capacity(num_microbatches)
    } else {
        Vec::new()
    };
    let mut loss_acc = 0.0_f64;

    // Phase 1: Warmup forwards (0..num_warmup).
    for mb in 0..num_warmup {
        let inp = if stage.is_first() {
            let inps = input_microbatches.ok_or_else(|| {
                FireError::InvalidArgument("run_1f1b_step: missing first-stage inputs".into())
            })?;
            inps[mb].clone()
        } else {
            recv_activation(pg, s - 1, act_shape, act_dtype, act_device)?
        };

        let out = stage.module().forward(&inp)?;
        if !stage.is_last() {
            send(pg, &out, s + 1)?;
        } else {
            microbatch_outputs.push(out.detach());
        }
        act_queue.push_back((mb, inp, out));
    }

    // Receive the first steady-state activation before entering the 1F1B loop.
    let mut pending_inp: Option<Tensor> = if num_remaining > 0 && !stage.is_first() {
        Some(recv_activation(
            pg,
            s - 1,
            act_shape,
            act_dtype,
            act_device,
        )?)
    } else {
        None
    };

    // Phase 2: 1F1B steady state (num_remaining iterations).
    for i in 0..num_remaining {
        let mb_fwd = num_warmup + i;
        let is_last_steady = i + 1 == num_remaining;

        let inp_fwd = if stage.is_first() {
            let inps = input_microbatches.ok_or_else(|| {
                FireError::InvalidArgument("run_1f1b_step: missing first-stage inputs".into())
            })?;
            inps[mb_fwd].clone()
        } else {
            pending_inp.take().ok_or_else(|| {
                FireError::BackendError(format!(
                    "run_1f1b_step: missing pre-received activation for stage {s}, microbatch {mb_fwd}"
                ))
            })?
        };

        let out_fwd = stage.module().forward(&inp_fwd)?;

        let maybe_grad_in = if stage.is_last() {
            microbatch_outputs.push(out_fwd.detach());
            let tgts = targets.ok_or_else(|| {
                FireError::InvalidArgument("run_1f1b_step: missing last-stage targets".into())
            })?;
            let (contrib, grad_in) = run_last_stage_backward(
                &inp_fwd,
                &out_fwd,
                &tgts[mb_fwd],
                num_microbatches,
                &loss_fn,
                stage.is_first(),
            )?;
            loss_acc += contrib;
            grad_in
        } else {
            let out_fwd_send = out_fwd.detach();
            act_queue.push_back((mb_fwd, inp_fwd, out_fwd));
            let (_mb_bwd, inp_bwd, out_bwd) = act_queue.pop_front().ok_or_else(|| {
                FireError::BackendError(format!(
                    "run_1f1b_step: activation queue unexpectedly empty on stage {s}"
                ))
            })?;
            let grad_out = send_fwd_recv_bwd(s, pg, &out_fwd_send, &out_bwd)?;
            run_non_last_stage_backward(&inp_bwd, &out_bwd, grad_out, stage.is_first())?
        };

        if let Some(grad_in) = maybe_grad_in {
            if is_last_steady {
                send(pg, &grad_in, s - 1)?;
            } else {
                pending_inp = Some(send_bwd_recv_fwd(
                    s, pg, &grad_in, act_shape, act_dtype, act_device,
                )?);
            }
        }
    }

    // Phase 3: Cooldown backwards draining the remaining `num_warmup` queued activations.
    while let Some((mb_bwd, inp_bwd, out_bwd)) = act_queue.pop_front() {
        let maybe_grad_in = if stage.is_last() {
            let tgts = targets.ok_or_else(|| {
                FireError::InvalidArgument("run_1f1b_step: missing last-stage targets".into())
            })?;
            let (contrib, grad_in) = run_last_stage_backward(
                &inp_bwd,
                &out_bwd,
                &tgts[mb_bwd],
                num_microbatches,
                &loss_fn,
                stage.is_first(),
            )?;
            loss_acc += contrib;
            grad_in
        } else {
            let grad_out = recv_grad_output(pg, s + 1, &out_bwd)?;
            run_non_last_stage_backward(&inp_bwd, &out_bwd, grad_out, stage.is_first())?
        };

        if let Some(grad_in) = maybe_grad_in {
            send(pg, &grad_in, s - 1)?;
        }
    }

    Ok(PipelineStepOutput {
        loss: if stage.is_last() {
            Some(loss_acc as f32)
        } else {
            None
        },
        microbatch_outputs,
    })
}
