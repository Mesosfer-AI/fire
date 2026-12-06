//! Pipeline parallelism (`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`), cross-rank
//! `SyncBatchNorm`, and sharded Safetensors distributed checkpointing
//! (`save_sharded_checkpoint`, `load_sharded_checkpoint`, `consolidate_sharded_checkpoint`).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fire_nn::{
    load_safetensors, load_safetensors_with_metadata, save_safetensors_with_metadata, Module,
};
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::collectives::{all_reduce, barrier, recv, send};
use crate::group::{DistReduceOp, ProcessGroup};

// =============================================================================
// 1. Pipeline Parallelism (`PipelineStage`, `ScheduleGPipe`, `Schedule1F1B`)
// =============================================================================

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

// =============================================================================
// 2. Cross-Rank `SyncBatchNorm`
// =============================================================================

#[inline]
fn norm_acc_dtype(x_dtype: DType) -> DType {
    match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

#[inline]
fn cast_for_norm(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(target_dtype)
    }
}

fn tensor_from_f64_slice(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)
        }
        other => {
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)?.to_dtype(other)
        }
    }
}

pub(crate) fn convert_module_tensor(
    t: &Tensor,
    device: Option<Device>,
    dtype: Option<DType>,
    preserve_grad: bool,
) -> FireResult<Tensor> {
    let need_dev = device.is_some_and(|d| d != t.device());
    let need_dt = dtype.is_some_and(|dt| dt != t.dtype());
    if !need_dev && !need_dt {
        return Ok(t.clone());
    }
    let req = preserve_grad && t.requires_grad();
    no_grad(|| {
        let mut out = t.detach();
        if matches!(device, Some(Device::Meta | Device::Cpu)) {
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
        } else {
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
        }
        if req && out.dtype().is_floating_point() {
            out.with_requires_grad_checked(true)
        } else {
            Ok(out)
        }
    })
}

fn validate_sync_bn_channel_tensor(
    name: &str,
    tensor: &Tensor,
    channels: usize,
    reference: &Tensor,
    acc_dtype: DType,
) -> FireResult<()> {
    if tensor.rank() != 1 || tensor.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "SyncBatchNorm: {name} expected shape [{channels}], got {}",
            tensor.shape()
        )));
    }
    if tensor.device() != reference.device() {
        return Err(FireError::DeviceMismatch(format!(
            "SyncBatchNorm: {name} device {} differs from reference device {}",
            tensor.device(),
            reference.device()
        )));
    }
    if tensor.dtype() != reference.dtype() && tensor.dtype() != acc_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "SyncBatchNorm: {name} dtype {} incompatible with input dtype {} (expected {} or {acc_dtype})",
            tensor.dtype(),
            reference.dtype(),
            reference.dtype()
        )));
    }
    Ok(())
}

/// Cross-rank Synchronized Batch Normalization supporting 2D `[N, C]`, 3D `[N, C, L]`,
/// 4D `[N, C, H, W]`, and 5D `[N, C, D, H, W]` inputs (and arbitrary rank `>= 2`), matching
/// PyTorch `torch.nn.SyncBatchNorm`.
///
/// - **Forward (training or `!track_running_stats`):** aggregates per-channel counts, sums, and
///   squared sums across all ranks in `pg` using a single `F64` `all_reduce(Sum)`, computes exact
///   global mean and inverse standard deviation, updates `running_mean`/`running_var` under
///   `no_grad` with Bessel-corrected unbiased variance, and attaches a differentiable custom
///   autograd node.
/// - **Backward:** synchronizes `(sum_dy, sum_dy_xhat)` across ranks via one `F64`
///   `all_reduce(Sum)` to produce exact global-batch `grad_x` on every rank, while returning
///   local per-rank `grad_weight` and `grad_bias` contributions matching PyTorch
///   `torch.nn.modules._functions.SyncBatchNorm.backward` (so `DistributedDataParallel`
///   gradient averaging yields exact global parameter gradients without double-counting, and
///   summing `grad_weight`/`grad_bias` across standalone ranks matches full-batch `BatchNorm`).
/// - **Eval mode (`!training && track_running_stats`):** normalizes locally using `running_mean`
///   and `running_var` without collective communication.
#[derive(Debug)]
pub struct SyncBatchNorm {
    num_features: usize,
    eps: f32,
    momentum: f32,
    affine: bool,
    track_running_stats: bool,
    training: bool,
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    running_mean: Option<Tensor>,
    running_var: Option<Tensor>,
    num_batches_tracked: Option<Tensor>,
    pg: Arc<ProcessGroup>,
}

impl SyncBatchNorm {
    /// Creates a new `SyncBatchNorm` layer initialized to `weight = 1`, `bias = 0` (when `affine`),
    /// and `running_mean = 0`, `running_var = 1` (when `track_running_stats`) in training mode.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        pg: Arc<ProcessGroup>,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires num_features > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }

        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };

        let (running_mean, running_var, num_batches_tracked) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
                Some(Tensor::zeros(&[], DType::I64, device)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            training: true,
            weight,
            bias,
            running_mean,
            running_var,
            num_batches_tracked,
            pg,
        })
    }

    /// Constructs a `SyncBatchNorm` layer from pre-existing optional parameter and running-stats
    /// tensors (in training mode).
    pub fn from_tensors(
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f32,
        momentum: f32,
        pg: Arc<ProcessGroup>,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm::from_tensors requires running_mean and running_var to be either both Some or both None".into(),
            ));
        }

        let reference = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm::from_tensors requires at least one tensor to infer num_features; use SyncBatchNorm::new instead".into(),
                )
            })?;

        if reference.rank() != 1 || reference.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm tensors must be non-empty 1D [C], got {}",
                reference.shape()
            )));
        }
        if !reference.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SyncBatchNorm requires floating-point tensors, got {}",
                reference.dtype()
            )));
        }
        let num_features = reference.dims()[0];
        let acc_dtype = norm_acc_dtype(reference.dtype());

        for (name, opt_t) in [
            ("weight", weight.as_ref()),
            ("bias", bias.as_ref()),
            ("running_mean", running_mean.as_ref()),
            ("running_var", running_var.as_ref()),
        ] {
            if let Some(t) = opt_t {
                validate_sync_bn_channel_tensor(name, t, num_features, reference, acc_dtype)?;
            }
        }

        let affine = weight.is_some() || bias.is_some();
        let track_running_stats = running_mean.is_some();
        let num_batches_tracked = if track_running_stats {
            Some(Tensor::zeros(&[], DType::I64, reference.device())?)
        } else {
            None
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            training: true,
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            num_batches_tracked,
            pg,
        })
    }

    /// Sets training (`true`) or evaluation (`false`) mode.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    /// Switches this layer to evaluation mode (`self.train(false)`).
    pub fn eval(&mut self) {
        self.training = false;
    }

    /// Returns `true` if this layer is in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Number of feature channels `C`.
    #[inline]
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Numerical stability epsilon added to variance.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Running statistics exponential moving average momentum.
    #[inline]
    pub fn momentum(&self) -> f32 {
        self.momentum
    }

    /// Whether affine parameters (`weight` / `bias`) are enabled.
    #[inline]
    pub fn affine(&self) -> bool {
        self.affine
    }

    /// Whether running statistics (`running_mean` / `running_var`) are tracked.
    #[inline]
    pub fn track_running_stats(&self) -> bool {
        self.track_running_stats
    }

    /// Number of training batches tracked so far (`0` when `track_running_stats` is `false` or on
    /// `Device::Meta`).
    #[inline]
    pub fn num_batches_tracked(&self) -> usize {
        let Some(ref nbt) = self.num_batches_tracked else {
            return 0;
        };
        if nbt.device() == Device::Meta {
            return 0;
        }
        nbt.to_i64_vec()
            .ok()
            .and_then(|vals| vals.first().copied())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// Optional affine scale parameter `weight [C]`.
    #[inline]
    pub fn weight(&self) -> Option<&Tensor> {
        self.weight.as_ref()
    }

    /// Optional affine shift parameter `bias [C]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Optional running mean buffer `running_mean [C]`.
    #[inline]
    pub fn running_mean(&self) -> Option<&Tensor> {
        self.running_mean.as_ref()
    }

    /// Optional running variance buffer `running_var [C]`.
    #[inline]
    pub fn running_var(&self) -> Option<&Tensor> {
        self.running_var.as_ref()
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Returns trainable parameters (`weight`, `bias` when present).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        if let Some(ref w) = self.weight {
            params.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    /// Returns named trainable parameters (`"weight"`, `"bias"` when present).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        if let Some(ref w) = self.weight {
            params.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }

    /// Returns named running-stat buffers (`"running_mean"`, `"running_var"`, and
    /// `"num_batches_tracked"` when `track_running_stats` is enabled).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut bufs = Vec::with_capacity(3);
        if let Some(ref rm) = self.running_mean {
            bufs.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            bufs.push(("running_var".to_string(), rv.clone()));
        }
        if let Some(ref nbt) = self.num_batches_tracked {
            bufs.push(("num_batches_tracked".to_string(), nbt.clone()));
        }
        bufs
    }

    /// Applies cross-rank synchronized batch normalization to `x [N, C, ...]` (`rank >= 2`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm expects input with rank >= 2 ([N, C, ...]), got {}",
                x.shape()
            )));
        }
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SyncBatchNorm requires floating-point input, got {}",
                x.dtype()
            )));
        }
        let dims = x.dims();
        let n = dims[0];
        let c = dims[1];
        if c != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm expected {} channels on dim 1, got {}",
                self.num_features, c
            )));
        }

        let x_dtype = x.dtype();
        let acc_dtype = norm_acc_dtype(x_dtype);
        let device = x.device();

        if let Some(ref w) = self.weight {
            validate_sync_bn_channel_tensor("weight", w, c, x, acc_dtype)?;
        }
        if let Some(ref b) = self.bias {
            validate_sync_bn_channel_tensor("bias", b, c, x, acc_dtype)?;
        }
        if let Some(ref rm) = self.running_mean {
            validate_sync_bn_channel_tensor("running_mean", rm, c, x, acc_dtype)?;
        }
        if let Some(ref rv) = self.running_var {
            validate_sync_bn_channel_tensor("running_var", rv, c, x, acc_dtype)?;
        }

        if device == Device::Meta {
            return Tensor::zeros(dims, x_dtype, Device::Meta);
        }

        let mut ch_shape = vec![1usize; dims.len()];
        ch_shape[1] = c;

        // Eval mode with running stats: normalize locally without collectives.
        if !self.training && self.track_running_stats {
            let rm = self.running_mean.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm eval mode requires running_mean when track_running_stats=true"
                        .into(),
                )
            })?;
            let rv = self.running_var.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm eval mode requires running_var when track_running_stats=true"
                        .into(),
                )
            })?;
            if x.numel() == 0 {
                return Ok(x.clone());
            }
            let x_acc = cast_for_norm(x, acc_dtype)?;
            let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?.reshape(&ch_shape)?;
            let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
            let eps_t = Tensor::full_with_dtype(&[1], f64::from(self.eps), acc_dtype, device)?;
            let inv_std = rv_acc.add(&eps_t)?.rsqrt()?.reshape(&ch_shape)?;
            let mut out = x_acc.sub(&rm_acc)?.mul(&inv_std)?;
            if let Some(ref w) = self.weight {
                let w_acc = cast_for_norm(w, acc_dtype)?.reshape(&ch_shape)?;
                out = out.mul(&w_acc)?;
            }
            if let Some(ref b) = self.bias {
                let b_acc = cast_for_norm(b, acc_dtype)?.reshape(&ch_shape)?;
                out = out.add(&b_acc)?;
            }
            return cast_for_norm(&out, x_dtype);
        }

        // Training mode (or !track_running_stats): synchronize batch statistics across ranks.
        let spatial: usize = dims[2..].iter().copied().product();
        let local_count = n.saturating_mul(spatial);
        let local_count_f64 = local_count as f64;

        let (local_sum_f64, local_sq_sum_f64) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            if local_count == 0 {
                return Ok((vec![0.0; c], vec![0.0; c]));
            }
            let x_acc = cast_for_norm(&x.detach(), acc_dtype)?;
            let x_3d = x_acc.reshape(&[n, c, spatial])?;
            let local_sum_t = x_3d.sum_dims(&[0, 2], false)?;
            let inv_local_count =
                Tensor::full_with_dtype(&[1], 1.0 / local_count_f64, acc_dtype, device)?;
            let local_mean_t = local_sum_t.mul(&inv_local_count)?;
            let centered = x_3d.sub(&local_mean_t.reshape(&[1, c, 1])?)?;
            let local_ss_t = centered.mul(&centered)?.sum_dims(&[0, 2], false)?;

            // Convert centered sum-of-squares + sum to f64, then lift to sum(x^2) in f64
            // (`sum((x - m_r)^2) + n_r * m_r^2`) to avoid f32 catastrophic cancellation while
            // keeping a single O(C) `all_reduce(Sum)`.
            let sums = local_sum_t.to_f64_vec()?;
            let centered_ss = local_ss_t.to_f64_vec()?;
            let mut sq_sums = Vec::with_capacity(c);
            for ch in 0..c {
                let s = sums[ch];
                sq_sums.push(centered_ss[ch] + (s * s) / local_count_f64);
            }
            Ok((sums, sq_sums))
        })?;

        let mut packed = Vec::with_capacity(1 + 2 * c);
        packed.push(local_count_f64);
        packed.extend_from_slice(&local_sum_f64);
        packed.extend_from_slice(&local_sq_sum_f64);

        let stats_tensor = Tensor::from_f64(&packed, &[1 + 2 * c], Device::Cpu)?;
        all_reduce(&self.pg, &stats_tensor, DistReduceOp::Sum, false)?;
        let global_stats = stats_tensor.to_f64_vec()?;

        let global_count = global_stats[0];
        if global_count <= 0.0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires total element count per channel > 0 across ranks".into(),
            ));
        }
        if self.training && global_count <= 1.0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires total N * spatial > 1 across ranks during training".into(),
            ));
        }

        let mut mean_f64 = Vec::with_capacity(c);
        let mut var_pop_f64 = Vec::with_capacity(c);
        let mut inv_std_f64 = Vec::with_capacity(c);
        let eps_f64 = f64::from(self.eps);
        for ch in 0..c {
            let g_sum = global_stats[1 + ch];
            let g_sq_sum = global_stats[1 + c + ch];
            let m = g_sum / global_count;
            let v = (g_sq_sum / global_count - m * m).max(0.0);
            mean_f64.push(m);
            var_pop_f64.push(v);
            inv_std_f64.push(1.0 / (v + eps_f64).sqrt());
        }

        // Update running statistics under no_grad using Bessel-corrected unbiased variance.
        if self.training && self.track_running_stats {
            let bessel = if global_count > 1.0 {
                global_count / (global_count - 1.0)
            } else {
                1.0
            };
            let unbiased_var_f64: Vec<f64> = var_pop_f64.iter().map(|&v| v * bessel).collect();
            let mom = f64::from(self.momentum);
            let keep = 1.0 - mom;

            no_grad(|| -> FireResult<()> {
                if let Some(ref nbt) = self.num_batches_tracked {
                    if nbt.device() != Device::Meta {
                        let cur = nbt.to_i64_vec()?.first().copied().unwrap_or(0);
                        let next = Tensor::from_i64(&[cur.saturating_add(1)], &[], nbt.device())?;
                        nbt.copy_(&next)?;
                    }
                }
                if let Some(ref rm) = self.running_mean {
                    let mean_dev = tensor_from_f64_slice(&mean_f64, &[c], acc_dtype, device)?;
                    let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?;
                    let mom_t = Tensor::full_with_dtype(&[1], mom, acc_dtype, device)?;
                    let keep_t = Tensor::full_with_dtype(&[1], keep, acc_dtype, device)?;
                    let next_rm = rm_acc.mul(&keep_t)?.add(&mean_dev.mul(&mom_t)?)?;
                    let next_rm_dst = cast_for_norm(&next_rm, rm.dtype())?;
                    rm.copy_(&next_rm_dst)?;
                }
                if let Some(ref rv) = self.running_var {
                    let var_dev =
                        tensor_from_f64_slice(&unbiased_var_f64, &[c], acc_dtype, device)?;
                    let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
                    let mom_t = Tensor::full_with_dtype(&[1], mom, acc_dtype, device)?;
                    let keep_t = Tensor::full_with_dtype(&[1], keep, acc_dtype, device)?;
                    let next_rv = rv_acc.mul(&keep_t)?.add(&var_dev.mul(&mom_t)?)?;
                    let next_rv_dst = cast_for_norm(&next_rv, rv.dtype())?;
                    rv.copy_(&next_rv_dst)?;
                }
                Ok(())
            })?;
        }

        let mean_1d = tensor_from_f64_slice(&mean_f64, &[c], acc_dtype, device)?;
        let inv_std_1d = tensor_from_f64_slice(&inv_std_f64, &[c], acc_dtype, device)?;

        let out_raw = no_grad(|| -> FireResult<Tensor> {
            if local_count == 0 {
                return Tensor::zeros(dims, x_dtype, device);
            }
            let x_acc = cast_for_norm(&x.detach(), acc_dtype)?;
            let mut out = x_acc
                .sub(&mean_1d.reshape(&ch_shape)?)?
                .mul(&inv_std_1d.reshape(&ch_shape)?)?;
            if let Some(ref w) = self.weight {
                let w_acc = cast_for_norm(&w.detach(), acc_dtype)?.reshape(&ch_shape)?;
                out = out.mul(&w_acc)?;
            }
            if let Some(ref b) = self.bias {
                let b_acc = cast_for_norm(&b.detach(), acc_dtype)?.reshape(&ch_shape)?;
                out = out.add(&b_acc)?;
            }
            cast_for_norm(&out, x_dtype)
        })?;

        let mut inputs = Vec::with_capacity(3);
        inputs.push(x.clone());
        let weight_idx = if let Some(ref w) = self.weight {
            let idx = inputs.len();
            inputs.push(w.clone());
            Some(idx)
        } else {
            None
        };
        let bias_idx = if let Some(ref b) = self.bias {
            let idx = inputs.len();
            inputs.push(b.clone());
            Some(idx)
        } else {
            None
        };

        let mut saved = Vec::with_capacity(4);
        saved.push(x.clone());
        saved.push(mean_1d);
        saved.push(inv_std_1d);
        if let Some(ref w) = self.weight {
            saved.push(w.clone());
        }

        let pg = Arc::clone(&self.pg);
        let need_x_grad = x.requires_grad();
        let need_w_grad = self.weight.as_ref().is_some_and(Tensor::requires_grad);
        let need_b_grad = self.bias.as_ref().is_some_and(Tensor::requires_grad);
        let w_dtype = self.weight.as_ref().map(Tensor::dtype);
        let b_dtype = self.bias.as_ref().map(Tensor::dtype);
        let num_inputs = inputs.len();

        apply_custom_function(&inputs, out_raw, &saved, move |saved_t, grad_out| {
            let x_saved = &saved_t[0];
            let mean_t = &saved_t[1];
            let inv_std_t = &saved_t[2];
            let weight_saved = saved_t.get(3);

            let x_dims = x_saved.dims();
            let n_b = x_dims[0];
            let c_b = x_dims[1];
            let spatial_b: usize = x_dims[2..].iter().copied().product();
            let local_n = n_b.saturating_mul(spatial_b);
            let dev = grad_out.device();

            let mut ch_b = vec![1usize; x_dims.len()];
            ch_b[1] = c_b;

            let (x_hat_opt, local_sum_dy_t, local_sum_dy_xhat_t) = if local_n == 0 {
                (
                    None,
                    Tensor::zeros(&[c_b], acc_dtype, dev)?,
                    Tensor::zeros(&[c_b], acc_dtype, dev)?,
                )
            } else {
                let go_acc = cast_for_norm(grad_out, acc_dtype)?;
                let x_acc = cast_for_norm(x_saved, acc_dtype)?;
                let x_hat = x_acc
                    .sub(&mean_t.reshape(&ch_b)?)?
                    .mul(&inv_std_t.reshape(&ch_b)?)?;
                let go_3d = go_acc.reshape(&[n_b, c_b, spatial_b])?;
                let x_hat_3d = x_hat.reshape(&[n_b, c_b, spatial_b])?;
                let sum_dy = go_3d.sum_dims(&[0, 2], false)?;
                let sum_dy_xhat = go_3d.mul(&x_hat_3d)?.sum_dims(&[0, 2], false)?;
                (Some((go_acc, x_hat)), sum_dy, sum_dy_xhat)
            };

            let mut grads: Vec<Option<Tensor>> = vec![None; num_inputs];

            // Local parameter gradients matching PyTorch SyncBatchNormFunction.backward.
            if let Some(wi) = weight_idx {
                if need_w_grad {
                    let dst_dt = w_dtype.unwrap_or(acc_dtype);
                    grads[wi] = Some(cast_for_norm(&local_sum_dy_xhat_t, dst_dt)?);
                }
            }
            if let Some(bi) = bias_idx {
                if need_b_grad {
                    let dst_dt = b_dtype.unwrap_or(acc_dtype);
                    grads[bi] = Some(cast_for_norm(&local_sum_dy_t, dst_dt)?);
                }
            }

            // Synchronize (sum_dy, sum_dy_xhat) across ranks for exact global-batch grad_x.
            if need_x_grad {
                let sum_dy_f64 = local_sum_dy_t.to_f64_vec()?;
                let sum_dy_xhat_f64 = local_sum_dy_xhat_t.to_f64_vec()?;
                let mut gpacked = Vec::with_capacity(2 * c_b);
                gpacked.extend_from_slice(&sum_dy_f64);
                gpacked.extend_from_slice(&sum_dy_xhat_f64);

                let gstats = Tensor::from_f64(&gpacked, &[2 * c_b], Device::Cpu)?;
                all_reduce(&pg, &gstats, DistReduceOp::Sum, false)?;
                let global_gstats = gstats.to_f64_vec()?;

                let grad_x = if let Some((go_acc, x_hat)) = x_hat_opt {
                    let mean_dy_f64: Vec<f64> = global_gstats[..c_b]
                        .iter()
                        .map(|&v| v / global_count)
                        .collect();
                    let mean_dy_xhat_f64: Vec<f64> = global_gstats[c_b..]
                        .iter()
                        .map(|&v| v / global_count)
                        .collect();

                    let mean_dy_t = tensor_from_f64_slice(&mean_dy_f64, &ch_b, acc_dtype, dev)?;
                    let mean_dy_xhat_t =
                        tensor_from_f64_slice(&mean_dy_xhat_f64, &ch_b, acc_dtype, dev)?;

                    let dx_hat = go_acc.sub(&mean_dy_t)?.sub(&x_hat.mul(&mean_dy_xhat_t)?)?;
                    let scale_1d = match weight_saved {
                        Some(w) => inv_std_t.mul(&cast_for_norm(w, acc_dtype)?)?,
                        None => inv_std_t.clone(),
                    };
                    let grad_x_acc = dx_hat.mul(&scale_1d.reshape(&ch_b)?)?;
                    cast_for_norm(&grad_x_acc, x_dtype)?
                } else {
                    Tensor::zeros(x_dims, x_dtype, dev)?
                };
                grads[0] = Some(grad_x);
            }

            Ok(grads)
        })
    }
}

impl Module for SyncBatchNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SyncBatchNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        SyncBatchNorm::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        SyncBatchNorm::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        SyncBatchNorm::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = match &self.weight {
            Some(w) => Some(convert_module_tensor(w, device, dtype, true)?),
            None => None,
        };
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        let running_mean = match &self.running_mean {
            Some(rm) => Some(convert_module_tensor(rm, device, dtype, false)?),
            None => None,
        };
        let running_var = match &self.running_var {
            Some(rv) => Some(convert_module_tensor(rv, device, dtype, false)?),
            None => None,
        };
        // Keep `num_batches_tracked` as integer I64 across device/dtype conversions.
        let num_batches_tracked = match &self.num_batches_tracked {
            Some(nbt) => Some(convert_module_tensor(nbt, device, None, false)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        self.running_mean = running_mean;
        self.running_var = running_var;
        self.num_batches_tracked = num_batches_tracked;
        Ok(())
    }
}

// =============================================================================
// 3. Sharded Distributed Checkpointing (Pure-Rust Safetensors + JSON Index)
// =============================================================================

const CHECKPOINT_INDEX_FILENAME: &str = "checkpoint_index.json";

/// Metadata stored in `checkpoint_index.json` describing a sharded Safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedCheckpointMetadata {
    /// Total number of rank shards in the checkpoint.
    pub world_size: usize,
    /// Mapping from tensor name to the sorted list of rank indices holding shards of that tensor.
    pub tensor_shard_map: BTreeMap<String, Vec<usize>>,
}

#[inline]
fn shard_filename(rank: usize, world_size: usize) -> String {
    format!("rank_{rank:04}_of_{world_size:04}.safetensors")
}

fn push_json_escaped_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn serialize_checkpoint_index_json(meta: &ShardedCheckpointMetadata) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"world_size\": {},", meta.world_size);
    out.push_str("  \"shards\": [");
    for r in 0..meta.world_size {
        if r > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        push_json_escaped_string(&mut out, &shard_filename(r, meta.world_size));
    }
    if meta.world_size > 0 {
        out.push_str("\n  ");
    }
    out.push_str("],\n");
    out.push_str("  \"weight_map\": {");
    for (idx, (name, ranks)) in meta.tensor_shard_map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        push_json_escaped_string(&mut out, name);
        out.push_str(": [");
        for (ri, &r) in ranks.iter().enumerate() {
            if ri > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{r}");
        }
        out.push(']');
    }
    if !meta.tensor_shard_map.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("}\n}\n");
    out
}

enum MiniJson {
    Null,
    Bool,
    UInt(u64),
    Str,
    Array(Vec<MiniJson>),
    Object(BTreeMap<String, MiniJson>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> FireResult<()> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(FireError::IoError(format!(
                "Invalid checkpoint index JSON at byte {}: expected '{}', found '{}'",
                self.pos, expected as char, other as char
            ))),
            None => Err(FireError::IoError(format!(
                "Unexpected EOF in checkpoint index JSON: expected '{}'",
                expected as char
            ))),
        }
    }

    fn parse_value(&mut self) -> FireResult<MiniJson> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            FireError::IoError("Unexpected EOF while parsing checkpoint index JSON".into())
        })?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(|_| MiniJson::Str),
            b'0'..=b'9' => self.parse_uint().map(MiniJson::UInt),
            b't' => self.parse_literal(b"true", MiniJson::Bool),
            b'f' => self.parse_literal(b"false", MiniJson::Bool),
            b'n' => self.parse_literal(b"null", MiniJson::Null),
            other => Err(FireError::IoError(format!(
                "Unexpected character '{}' at byte {} in checkpoint index JSON",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: MiniJson) -> FireResult<MiniJson> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(FireError::IoError(format!(
                "Invalid JSON literal at byte {} in checkpoint index JSON",
                self.pos
            )))
        }
    }

    fn parse_uint(&mut self) -> FireResult<u64> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| {
            FireError::IoError(format!(
                "Invalid UTF-8 integer in checkpoint index JSON: {e}"
            ))
        })?;
        s.parse::<u64>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid integer '{s}' in checkpoint index JSON: {e}"
            ))
        })
    }

    fn parse_hex4(&mut self) -> FireResult<u16> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
            FireError::IoError("Truncated \\uXXXX escape in checkpoint index JSON".into())
        })?;
        let s = std::str::from_utf8(slice)
            .map_err(|e| FireError::IoError(format!("Invalid UTF-8 in \\uXXXX escape: {e}")))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|e| FireError::IoError(format!("Invalid hex in \\u{s}: {e}")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> FireResult<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    FireError::IoError("Truncated escape in checkpoint index JSON".into())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(FireError::IoError(
                                    "Unpaired UTF-16 high surrogate in checkpoint index JSON"
                                        .into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(FireError::IoError(
                                    "Invalid UTF-16 low surrogate in checkpoint index JSON".into(),
                                ));
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                FireError::IoError(
                                    "Invalid Unicode scalar value in checkpoint index JSON".into(),
                                )
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                FireError::IoError(
                                    "Invalid Unicode escape in checkpoint index JSON".into(),
                                )
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(FireError::IoError(format!(
                            "Invalid escape '\\{}' in checkpoint index JSON",
                            other as char
                        )));
                    }
                }
            } else {
                // Consume a full valid UTF-8 scalar value from the remaining input.
                let rem = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| {
                    FireError::IoError(format!("Invalid UTF-8 in checkpoint index JSON: {e}"))
                })?;
                let ch = rem
                    .chars()
                    .next()
                    .ok_or_else(|| FireError::IoError("Unexpected EOF in JSON string".into()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(FireError::IoError(
            "Unterminated string in checkpoint index JSON".into(),
        ))
    }

    fn parse_array(&mut self) -> FireResult<MiniJson> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(MiniJson::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(MiniJson::Array(items));
                }
                _ => {
                    return Err(FireError::IoError(format!(
                        "Expected ',' or ']' at byte {} in checkpoint index JSON",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> FireResult<MiniJson> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(MiniJson::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(MiniJson::Object(map));
                }
                _ => {
                    return Err(FireError::IoError(format!(
                        "Expected ',' or '}}' at byte {} in checkpoint index JSON",
                        self.pos
                    )));
                }
            }
        }
    }
}

fn parse_checkpoint_index_json(src: &str) -> FireResult<ShardedCheckpointMetadata> {
    let mut parser = JsonParser::new(src);
    let root = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(FireError::IoError(format!(
            "Trailing bytes at {} in checkpoint index JSON",
            parser.pos
        )));
    }
    let MiniJson::Object(root_map) = root else {
        return Err(FireError::IoError(
            "Checkpoint index JSON root must be an object".into(),
        ));
    };

    let world_size_u64 = match root_map.get("world_size") {
        Some(MiniJson::UInt(v)) => *v,
        _ => {
            return Err(FireError::IoError(
                "Checkpoint index JSON missing unsigned integer 'world_size'".into(),
            ));
        }
    };
    let world_size = usize::try_from(world_size_u64).map_err(|_| {
        FireError::IoError(format!(
            "Checkpoint index world_size {world_size_u64} overflows usize"
        ))
    })?;
    if world_size == 0 {
        return Err(FireError::InvalidArgument(
            "Checkpoint index world_size must be >= 1".into(),
        ));
    }

    let MiniJson::Object(weight_map_obj) = root_map.get("weight_map").ok_or_else(|| {
        FireError::IoError("Checkpoint index JSON missing object 'weight_map'".into())
    })?
    else {
        return Err(FireError::IoError(
            "Checkpoint index JSON 'weight_map' must be an object".into(),
        ));
    };

    let mut tensor_shard_map = BTreeMap::new();
    for (name, val) in weight_map_obj {
        let MiniJson::Array(arr) = val else {
            return Err(FireError::IoError(format!(
                "Checkpoint index 'weight_map[\"{name}\"]' must be an array of rank indices"
            )));
        };
        let mut ranks = Vec::with_capacity(arr.len());
        for elem in arr {
            let MiniJson::UInt(r_u64) = elem else {
                return Err(FireError::IoError(format!(
                    "Checkpoint index 'weight_map[\"{name}\"]' contains non-integer rank index"
                )));
            };
            let r = usize::try_from(*r_u64)
                .map_err(|_| FireError::IoError(format!("Rank index {r_u64} overflows usize")))?;
            if r >= world_size {
                return Err(FireError::OutOfBounds(format!(
                    "Checkpoint index rank {r} for tensor '{name}' out of bounds for world_size {world_size}"
                )));
            }
            ranks.push(r);
        }
        ranks.sort_unstable();
        ranks.dedup();
        tensor_shard_map.insert(name.clone(), ranks);
    }

    Ok(ShardedCheckpointMetadata {
        world_size,
        tensor_shard_map,
    })
}

/// Reads and parses `dir/checkpoint_index.json` into [`ShardedCheckpointMetadata`].
pub fn read_sharded_checkpoint_metadata(dir: &Path) -> FireResult<ShardedCheckpointMetadata> {
    let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
    let raw = fs::read_to_string(&index_path).map_err(|e| {
        FireError::IoError(format!(
            "Failed to read checkpoint index '{}': {e}",
            index_path.display()
        ))
    })?;
    parse_checkpoint_index_json(&raw)
}

/// Saves `local_tensors` for this rank into `dir/rank_{rank:04}_of_{world_size:04}.safetensors`,
/// synchronizes across `pg`, and writes `dir/checkpoint_index.json` on rank 0.
///
/// Returns this rank's written Safetensors shard path.
pub fn save_sharded_checkpoint(
    dir: &Path,
    pg: &Arc<ProcessGroup>,
    local_tensors: &BTreeMap<String, Tensor>,
) -> FireResult<PathBuf> {
    let rank = pg.rank();
    let world_size = pg.world_size();
    if world_size == 0 {
        return Err(FireError::InvalidArgument(
            "save_sharded_checkpoint requires world_size >= 1".into(),
        ));
    }

    if rank == 0 {
        fs::create_dir_all(dir).map_err(|e| {
            FireError::IoError(format!(
                "Failed to create checkpoint directory '{}': {e}",
                dir.display()
            ))
        })?;
    }
    barrier(pg)?;

    let shard_path = dir.join(shard_filename(rank, world_size));
    let mut entries: Vec<(&str, &Tensor)> = Vec::with_capacity(local_tensors.len());
    for (name, tensor) in local_tensors {
        entries.push((name.as_str(), tensor));
    }
    let mut file_meta = BTreeMap::new();
    file_meta.insert("format".to_string(), "fire_sharded_v1".to_string());
    file_meta.insert("rank".to_string(), rank.to_string());
    file_meta.insert("world_size".to_string(), world_size.to_string());
    save_safetensors_with_metadata(&shard_path, &entries, &file_meta)?;

    barrier(pg)?;

    if rank == 0 {
        let mut tensor_shard_map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for r in 0..world_size {
            let p = dir.join(shard_filename(r, world_size));
            // Load on Device::Meta to inspect Safetensors headers with zero payload allocation.
            let (meta_tensors, _) = load_safetensors_with_metadata(&p, Device::Meta)?;
            for name in meta_tensors.keys() {
                tensor_shard_map.entry(name.clone()).or_default().push(r);
            }
        }
        let ckpt_meta = ShardedCheckpointMetadata {
            world_size,
            tensor_shard_map,
        };
        let index_json = serialize_checkpoint_index_json(&ckpt_meta);
        let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
        fs::write(&index_path, index_json.as_bytes()).map_err(|e| {
            FireError::IoError(format!(
                "Failed to write checkpoint index '{}': {e}",
                index_path.display()
            ))
        })?;
    }

    barrier(pg)?;
    Ok(shard_path)
}

/// Loads this rank's Safetensors shard from `dir/rank_{rank:04}_of_{world_size:04}.safetensors`
/// onto `device`, validating the checkpoint index and shard count.
pub fn load_sharded_checkpoint(
    dir: &Path,
    pg: &Arc<ProcessGroup>,
    device: Device,
) -> FireResult<BTreeMap<String, Tensor>> {
    let rank = pg.rank();
    let world_size = pg.world_size();

    let index_path = dir.join(CHECKPOINT_INDEX_FILENAME);
    if !index_path.exists() {
        return Err(FireError::IoError(format!(
            "Sharded checkpoint index '{}' does not exist",
            index_path.display()
        )));
    }
    let meta = read_sharded_checkpoint_metadata(dir)?;
    if meta.world_size != world_size {
        return Err(FireError::InvalidArgument(format!(
            "load_sharded_checkpoint: checkpoint world_size ({}) does not match process group world_size ({world_size})",
            meta.world_size
        )));
    }

    let shard_path = dir.join(shard_filename(rank, world_size));
    if !shard_path.exists() {
        return Err(FireError::IoError(format!(
            "Sharded checkpoint file '{}' does not exist",
            shard_path.display()
        )));
    }

    let (tensors, file_meta) = load_safetensors_with_metadata(&shard_path, device)?;
    if let Some(ws_str) = file_meta.get("world_size") {
        let recorded_ws = ws_str.parse::<usize>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid world_size metadata '{ws_str}' in '{}': {e}",
                shard_path.display()
            ))
        })?;
        if recorded_ws != world_size {
            return Err(FireError::InvalidArgument(format!(
                "Shard '{}' recorded world_size {recorded_ws}, expected {world_size}",
                shard_path.display()
            )));
        }
    }
    if let Some(rank_str) = file_meta.get("rank") {
        let recorded_rank = rank_str.parse::<usize>().map_err(|e| {
            FireError::IoError(format!(
                "Invalid rank metadata '{rank_str}' in '{}': {e}",
                shard_path.display()
            ))
        })?;
        if recorded_rank != rank {
            return Err(FireError::InvalidArgument(format!(
                "Shard '{}' recorded rank {recorded_rank}, expected {rank}",
                shard_path.display()
            )));
        }
    }
    Ok(tensors)
}

/// Consolidates all rank shards referenced by `dir/checkpoint_index.json` into a single
/// Safetensors file at `output_file` and returns the consolidated tensor map.
///
/// Tensors present across multiple shards are concatenated along dim 0 in ascending rank order
/// `0..world_size`; tensors unique to a single shard are copied verbatim.
pub fn consolidate_sharded_checkpoint(
    dir: &Path,
    output_file: &Path,
    device: Device,
) -> FireResult<BTreeMap<String, Tensor>> {
    let meta = read_sharded_checkpoint_metadata(dir)?;
    let world_size = meta.world_size;

    let mut per_rank_shards: Vec<BTreeMap<String, Tensor>> = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let shard_path = dir.join(shard_filename(r, world_size));
        if !shard_path.exists() {
            return Err(FireError::IoError(format!(
                "Missing checkpoint shard '{}' during consolidation",
                shard_path.display()
            )));
        }
        per_rank_shards.push(load_safetensors(&shard_path, device)?);
    }

    let mut consolidated = BTreeMap::new();
    for (name, shard_ranks) in &meta.tensor_shard_map {
        let mut owned_parts: Vec<Tensor> = Vec::with_capacity(shard_ranks.len());
        for &r in shard_ranks {
            let shard_map = per_rank_shards.get(r).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "Shard rank {r} out of bounds for world_size {world_size}"
                ))
            })?;
            let tensor = shard_map.get(name).ok_or_else(|| {
                FireError::IoError(format!(
                    "Tensor '{name}' listed for rank {r} in checkpoint_index.json is missing from shard file"
                ))
            })?;
            owned_parts.push(tensor.clone());
        }

        let merged = match owned_parts.len() {
            0 => continue,
            1 => owned_parts.remove(0),
            _ => {
                let first_rank = owned_parts[0].rank();
                if first_rank == 0 {
                    let unsqueezed: Vec<Tensor> = owned_parts
                        .iter()
                        .map(|t| t.unsqueeze(0))
                        .collect::<FireResult<Vec<_>>>()?;
                    let refs: Vec<&Tensor> = unsqueezed.iter().collect();
                    Tensor::cat(&refs, 0)?
                } else {
                    let refs: Vec<&Tensor> = owned_parts.iter().collect();
                    Tensor::cat(&refs, 0)?
                }
            }
        };
        consolidated.insert(name.clone(), merged);
    }

    if let Some(parent) = output_file.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                FireError::IoError(format!(
                    "Failed to create output directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
    }

    let mut save_entries: Vec<(&str, &Tensor)> = Vec::with_capacity(consolidated.len());
    for (name, tensor) in &consolidated {
        save_entries.push((name.as_str(), tensor));
    }
    let mut out_meta = BTreeMap::new();
    out_meta.insert("format".to_string(), "fire_consolidated_v1".to_string());
    out_meta.insert("source_world_size".to_string(), world_size.to_string());
    save_safetensors_with_metadata(output_file, &save_entries, &out_meta)?;

    Ok(consolidated)
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use std::thread;

    use fire_nn::{BatchNorm2d, Linear, Module};
    use fire_tensor::ops::losses_ext::{mse_loss, LossReduction};
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::ddp::DistributedDataParallel;
    use crate::group::DistBackend;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "slice length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "idx {i}: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    fn deterministic_weight(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
    }

    struct LinearReluStage {
        linear: Linear,
    }

    impl Module for LinearReluStage {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            self.linear.forward(x)?.relu()
        }

        fn parameters(&self) -> Vec<Tensor> {
            self.linear.parameters()
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            self.linear.named_parameters()
        }
    }

    fn split_dim0(t: &Tensor, num_chunks: usize) -> Vec<Tensor> {
        let b = t.dims()[0];
        let mb = b / num_chunks;
        (0..num_chunks)
            .map(|i| {
                t.narrow(0, i * mb, mb)
                    .expect("narrow")
                    .clone_tensor()
                    .expect("clone microbatch")
            })
            .collect()
    }

    #[test]
    fn pipeline_stage_validation_errors() {
        let groups = ProcessGroup::init_inproc(2).expect("init_inproc");
        let lin = Linear::new(4, 4, true, 1, Device::Cpu).expect("linear");

        assert!(matches!(
            PipelineStage::new(0, 0, lin.clone(), Arc::clone(&groups[0])),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            PipelineStage::new(2, 2, lin.clone(), Arc::clone(&groups[0])),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            PipelineStage::new(0, 3, lin.clone(), Arc::clone(&groups[0])),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            PipelineStage::new(1, 2, lin.clone(), Arc::clone(&groups[0])),
            Err(FireError::InvalidArgument(_))
        ));

        let stage = PipelineStage::new(0, 2, lin, Arc::clone(&groups[0])).expect("valid stage");
        assert_eq!(stage.stage_index(), 0);
        assert_eq!(stage.num_stages(), 2);
        assert!(stage.is_first());
        assert!(!stage.is_last());
        assert!(matches!(
            ScheduleGPipe::new(0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Schedule1F1B::new(0),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn pipeline_2stage_gpipe_and_1f1b_match_single_device_inproc_and_tcp() {
        let x = Tensor::deterministic_sin(&[8, 4], 910.0, 0.9, Device::Cpu).expect("x");
        let y = Tensor::deterministic_sin(&[8, 3], 911.0, 0.7, Device::Cpu).expect("y");
        let w0_init = Tensor::deterministic_sin(&[6, 4], 912.0, 0.5, Device::Cpu).expect("w0");
        let b0_init = Tensor::deterministic_sin(&[6], 913.0, 0.2, Device::Cpu).expect("b0");
        let w1_init = Tensor::deterministic_sin(&[3, 6], 914.0, 0.5, Device::Cpu).expect("w1");
        let b1_init = Tensor::deterministic_sin(&[3], 915.0, 0.2, Device::Cpu).expect("b1");

        // Single-device full-batch reference: Linear0 -> ReLU -> Linear1 -> MSE(mean).
        let w0_ref = w0_init.clone_tensor().expect("c").with_requires_grad(true);
        let b0_ref = b0_init.clone_tensor().expect("c").with_requires_grad(true);
        let w1_ref = w1_init.clone_tensor().expect("c").with_requires_grad(true);
        let b1_ref = b1_init.clone_tensor().expect("c").with_requires_grad(true);
        let l0_ref = Linear::from_tensors(w0_ref.clone(), Some(b0_ref.clone())).expect("l0");
        let l1_ref = Linear::from_tensors(w1_ref.clone(), Some(b1_ref.clone())).expect("l1");
        let pred_ref = l1_ref
            .forward(&l0_ref.forward(&x).expect("f0").relu().expect("relu"))
            .expect("f1");
        let loss_ref = mse_loss(&pred_ref, &y, LossReduction::Mean).expect("mse");
        loss_ref.backward().expect("bwd");

        let ref_loss = loss_ref.item_f32().expect("loss");
        let ref_pred = pred_ref.to_f32_vec().expect("pred");
        let ref_gw0 = w0_ref.grad().expect("gw0").to_f32_vec().expect("v");
        let ref_gb0 = b0_ref.grad().expect("gb0").to_f32_vec().expect("v");
        let ref_gw1 = w1_ref.grad().expect("gw1").to_f32_vec().expect("v");
        let ref_gb1 = b1_ref.grad().expect("gb1").to_f32_vec().expect("v");

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            for use_1f1b in [false, true] {
                for num_mb in [1usize, 2, 4] {
                    let groups = make_groups(backend, 2);
                    let x_mbs = Arc::new(split_dim0(&x, num_mb));
                    let y_mbs = Arc::new(split_dim0(&y, num_mb));
                    let w0_c = w0_init.clone_tensor().expect("c");
                    let b0_c = b0_init.clone_tensor().expect("c");
                    let w1_c = w1_init.clone_tensor().expect("c");
                    let b1_c = b1_init.clone_tensor().expect("c");
                    let mb_batch = 8 / num_mb;

                    let results = run_ranks(groups, move |pg| {
                        let r = pg.rank();
                        if r == 0 {
                            let w0 = w0_c.clone_tensor().expect("c").with_requires_grad(true);
                            let b0 = b0_c.clone_tensor().expect("c").with_requires_grad(true);
                            let mod0 = LinearReluStage {
                                linear: Linear::from_tensors(w0.clone(), Some(b0.clone()))
                                    .expect("l0"),
                            };
                            let stage = PipelineStage::new(0, 2, mod0, pg).expect("s0");
                            let out = if use_1f1b {
                                Schedule1F1B::new(num_mb)
                                    .expect("sched")
                                    .step(
                                        &stage,
                                        Some(x_mbs.as_slice()),
                                        None,
                                        &[mb_batch, 4],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("1f1b s0")
                            } else {
                                ScheduleGPipe::new(num_mb)
                                    .expect("sched")
                                    .step(
                                        &stage,
                                        Some(x_mbs.as_slice()),
                                        None,
                                        &[mb_batch, 4],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("gpipe s0")
                            };
                            assert!(out.loss.is_none());
                            assert!(out.microbatch_outputs.is_empty());
                            (
                                None,
                                Vec::new(),
                                w0.grad().expect("gw0").to_f32_vec().expect("v"),
                                b0.grad().expect("gb0").to_f32_vec().expect("v"),
                            )
                        } else {
                            let w1 = w1_c.clone_tensor().expect("c").with_requires_grad(true);
                            let b1 = b1_c.clone_tensor().expect("c").with_requires_grad(true);
                            let mod1 =
                                Linear::from_tensors(w1.clone(), Some(b1.clone())).expect("l1");
                            let stage = PipelineStage::new(1, 2, mod1, pg).expect("s1");
                            let out = if use_1f1b {
                                Schedule1F1B::new(num_mb)
                                    .expect("sched")
                                    .step(
                                        &stage,
                                        None,
                                        Some(y_mbs.as_slice()),
                                        &[mb_batch, 6],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("1f1b s1")
                            } else {
                                ScheduleGPipe::new(num_mb)
                                    .expect("sched")
                                    .step(
                                        &stage,
                                        None,
                                        Some(y_mbs.as_slice()),
                                        &[mb_batch, 6],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("gpipe s1")
                            };
                            let refs: Vec<&Tensor> = out.microbatch_outputs.iter().collect();
                            let full_pred = Tensor::cat(&refs, 0)
                                .expect("cat preds")
                                .to_f32_vec()
                                .expect("v");
                            (
                                out.loss,
                                full_pred,
                                w1.grad().expect("gw1").to_f32_vec().expect("v"),
                                b1.grad().expect("gb1").to_f32_vec().expect("v"),
                            )
                        }
                    });

                    let loss_got = results[1].0.expect("last stage loss");
                    assert!(
                        (loss_got - ref_loss).abs() <= 1e-5,
                        "backend={backend:?} 1f1b={use_1f1b} mb={num_mb}: loss {loss_got} != {ref_loss}"
                    );
                    assert_close(&results[1].1, &ref_pred, 1e-5);
                    assert_close(&results[0].2, &ref_gw0, 1e-5);
                    assert_close(&results[0].3, &ref_gb0, 1e-5);
                    assert_close(&results[1].2, &ref_gw1, 1e-5);
                    assert_close(&results[1].3, &ref_gb1, 1e-5);
                }
            }
        }
    }

    #[test]
    fn pipeline_3stage_gpipe_and_1f1b_match_single_device_inproc_and_tcp() {
        let x = Tensor::deterministic_sin(&[12, 4], 920.0, 0.8, Device::Cpu).expect("x");
        let y = Tensor::deterministic_sin(&[12, 3], 921.0, 0.6, Device::Cpu).expect("y");
        let w0_i = Tensor::deterministic_sin(&[6, 4], 922.0, 0.4, Device::Cpu).expect("w0");
        let b0_i = Tensor::deterministic_sin(&[6], 923.0, 0.1, Device::Cpu).expect("b0");
        let w1_i = Tensor::deterministic_sin(&[5, 6], 924.0, 0.4, Device::Cpu).expect("w1");
        let b1_i = Tensor::deterministic_sin(&[5], 925.0, 0.1, Device::Cpu).expect("b1");
        let w2_i = Tensor::deterministic_sin(&[3, 5], 926.0, 0.4, Device::Cpu).expect("w2");
        let b2_i = Tensor::deterministic_sin(&[3], 927.0, 0.1, Device::Cpu).expect("b2");

        // Single-device 3-stage reference.
        let w0_r = w0_i.clone_tensor().expect("c").with_requires_grad(true);
        let b0_r = b0_i.clone_tensor().expect("c").with_requires_grad(true);
        let w1_r = w1_i.clone_tensor().expect("c").with_requires_grad(true);
        let b1_r = b1_i.clone_tensor().expect("c").with_requires_grad(true);
        let w2_r = w2_i.clone_tensor().expect("c").with_requires_grad(true);
        let b2_r = b2_i.clone_tensor().expect("c").with_requires_grad(true);
        let h0 = Linear::from_tensors(w0_r.clone(), Some(b0_r.clone()))
            .expect("l0")
            .forward(&x)
            .expect("f0")
            .relu()
            .expect("r0");
        let h1 = Linear::from_tensors(w1_r.clone(), Some(b1_r.clone()))
            .expect("l1")
            .forward(&h0)
            .expect("f1")
            .relu()
            .expect("r1");
        let pred = Linear::from_tensors(w2_r.clone(), Some(b2_r.clone()))
            .expect("l2")
            .forward(&h1)
            .expect("f2");
        let loss_ref = mse_loss(&pred, &y, LossReduction::Mean).expect("mse");
        loss_ref.backward().expect("bwd");

        let ref_loss = loss_ref.item_f32().expect("loss");
        let ref_gw0 = w0_r.grad().expect("gw0").to_f32_vec().expect("v");
        let ref_gw1 = w1_r.grad().expect("gw1").to_f32_vec().expect("v");
        let ref_gw2 = w2_r.grad().expect("gw2").to_f32_vec().expect("v");

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // Test M < S (M=2), M == S (M=3), and M > S (M=6) across both GPipe and 1F1B!
            for num_mb in [2usize, 3, 6] {
                for use_1f1b in [false, true] {
                    let groups = make_groups(backend, 3);
                    let x_mbs = Arc::new(split_dim0(&x, num_mb));
                    let y_mbs = Arc::new(split_dim0(&y, num_mb));
                    let w0_c = w0_i.clone_tensor().expect("c");
                    let b0_c = b0_i.clone_tensor().expect("c");
                    let w1_c = w1_i.clone_tensor().expect("c");
                    let b1_c = b1_i.clone_tensor().expect("c");
                    let w2_c = w2_i.clone_tensor().expect("c");
                    let b2_c = b2_i.clone_tensor().expect("c");
                    let mb_batch = 12 / num_mb;

                    let res = run_ranks(groups, move |pg| {
                        let r = pg.rank();
                        match r {
                            0 => {
                                let w0 = w0_c.clone_tensor().expect("c").with_requires_grad(true);
                                let b0 = b0_c.clone_tensor().expect("c").with_requires_grad(true);
                                let st = PipelineStage::new(
                                    0,
                                    3,
                                    LinearReluStage {
                                        linear: Linear::from_tensors(w0.clone(), Some(b0))
                                            .expect("l0"),
                                    },
                                    pg,
                                )
                                .expect("s0");
                                let out = if use_1f1b {
                                    run_1f1b_step(
                                        &st,
                                        Some(x_mbs.as_slice()),
                                        None,
                                        num_mb,
                                        &[mb_batch, 4],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("1f1b")
                                } else {
                                    run_gpipe_step(
                                        &st,
                                        Some(x_mbs.as_slice()),
                                        None,
                                        num_mb,
                                        &[mb_batch, 4],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("gpipe")
                                };
                                (out.loss, w0.grad().expect("gw0").to_f32_vec().expect("v"))
                            }
                            1 => {
                                let w1 = w1_c.clone_tensor().expect("c").with_requires_grad(true);
                                let b1 = b1_c.clone_tensor().expect("c").with_requires_grad(true);
                                let st = PipelineStage::new(
                                    1,
                                    3,
                                    LinearReluStage {
                                        linear: Linear::from_tensors(w1.clone(), Some(b1))
                                            .expect("l1"),
                                    },
                                    pg,
                                )
                                .expect("s1");
                                let out = if use_1f1b {
                                    run_1f1b_step(
                                        &st,
                                        None,
                                        None,
                                        num_mb,
                                        &[mb_batch, 6],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("1f1b")
                                } else {
                                    run_gpipe_step(
                                        &st,
                                        None,
                                        None,
                                        num_mb,
                                        &[mb_batch, 6],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("gpipe")
                                };
                                (out.loss, w1.grad().expect("gw1").to_f32_vec().expect("v"))
                            }
                            2 => {
                                let w2 = w2_c.clone_tensor().expect("c").with_requires_grad(true);
                                let b2 = b2_c.clone_tensor().expect("c").with_requires_grad(true);
                                let st = PipelineStage::new(
                                    2,
                                    3,
                                    Linear::from_tensors(w2.clone(), Some(b2)).expect("l2"),
                                    pg,
                                )
                                .expect("s2");
                                let out = if use_1f1b {
                                    run_1f1b_step(
                                        &st,
                                        None,
                                        Some(y_mbs.as_slice()),
                                        num_mb,
                                        &[mb_batch, 5],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("1f1b")
                                } else {
                                    run_gpipe_step(
                                        &st,
                                        None,
                                        Some(y_mbs.as_slice()),
                                        num_mb,
                                        &[mb_batch, 5],
                                        DType::F32,
                                        Device::Cpu,
                                        |p, t| mse_loss(p, t, LossReduction::Mean),
                                    )
                                    .expect("gpipe")
                                };
                                (out.loss, w2.grad().expect("gw2").to_f32_vec().expect("v"))
                            }
                            _ => unreachable!(),
                        }
                    });

                    let loss_got = res[2].0.expect("loss");
                    assert!(
                        (loss_got - ref_loss).abs() <= 1e-5,
                        "3-stage backend={backend:?} 1f1b={use_1f1b} mb={num_mb}: {loss_got} != {ref_loss}"
                    );
                    assert_close(&res[0].1, &ref_gw0, 1e-5);
                    assert_close(&res[1].1, &ref_gw1, 1e-5);
                    assert_close(&res[2].1, &ref_gw2, 1e-5);
                }
            }
        }
    }

    #[test]
    fn sync_batch_norm_2ranks_matches_full_batch_norm2d_fwd_bwd_and_running_stats() {
        let x0 = Tensor::deterministic_sin(&[2, 3, 4, 3], 930.0, 1.2, Device::Cpu).expect("x0");
        let x1 = Tensor::deterministic_sin(&[3, 3, 4, 3], 931.0, 1.5, Device::Cpu).expect("x1");
        let w_init = Tensor::deterministic_sin(&[3], 932.0, 0.8, Device::Cpu).expect("w");
        let b_init = Tensor::deterministic_sin(&[3], 933.0, 0.3, Device::Cpu).expect("b");
        let eps = 1e-5_f32;
        let momentum = 0.1_f32;

        // Reference full-batch BatchNorm2d over cat([x0, x1], dim=0) with unequal per-rank N (2 + 3 = 5).
        let x_full = Tensor::cat(&[&x0, &x1], 0)
            .expect("cat")
            .with_requires_grad(true);
        let w_ref = w_init.clone_tensor().expect("c").with_requires_grad(true);
        let b_ref = b_init.clone_tensor().expect("c").with_requires_grad(true);
        let rm_ref = Tensor::zeros(&[3], DType::F32, Device::Cpu).expect("rm");
        let rv_ref = Tensor::ones(&[3], DType::F32, Device::Cpu).expect("rv");
        let mut bn_ref = BatchNorm2d::from_parts(
            w_ref.clone(),
            b_ref.clone(),
            rm_ref.clone(),
            rv_ref.clone(),
            eps,
            momentum,
            true,
        )
        .expect("bn_ref");

        let out_ref = bn_ref.forward(&x_full).expect("ref fwd");
        let loss_w = deterministic_weight(out_ref.dims(), DType::F32, Device::Cpu).expect("lw");
        out_ref
            .mul(&loss_w)
            .expect("mul")
            .sum_dims(&[], false)
            .expect("sum")
            .backward()
            .expect("bwd");

        let ref_out = out_ref.to_f32_vec().expect("v");
        let ref_gx = x_full.grad().expect("gx").to_f32_vec().expect("v");
        let ref_gw = w_ref.grad().expect("gw").to_f32_vec().expect("v");
        let ref_gb = b_ref.grad().expect("gb").to_f32_vec().expect("v");
        let ref_rm = bn_ref.running_mean.to_f32_vec().expect("rm");
        let ref_rv = bn_ref.running_var.to_f32_vec().expect("rv");

        // Also check eval mode output after one training update.
        bn_ref.eval();
        let eval_ref_0 = bn_ref.forward(&x0).expect("eval0").to_f32_vec().expect("v");

        let lw0 = loss_w
            .narrow(0, 0, 2)
            .expect("lw0")
            .clone_tensor()
            .expect("c");
        let lw1 = loss_w
            .narrow(0, 2, 3)
            .expect("lw1")
            .clone_tensor()
            .expect("c");

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let xs = Arc::new(vec![
                x0.clone_tensor().expect("c"),
                x1.clone_tensor().expect("c"),
            ]);
            let lws = Arc::new(vec![
                lw0.clone_tensor().expect("c"),
                lw1.clone_tensor().expect("c"),
            ]);
            let w_c = w_init.clone_tensor().expect("c");
            let b_c = b_init.clone_tensor().expect("c");

            let rank_res = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let x_r = xs[r].clone_tensor().expect("c").with_requires_grad(true);
                let w_r = w_c.clone_tensor().expect("c").with_requires_grad(true);
                let b_r = b_c.clone_tensor().expect("c").with_requires_grad(true);
                let rm_r = Tensor::zeros(&[3], DType::F32, Device::Cpu).expect("rm");
                let rv_r = Tensor::ones(&[3], DType::F32, Device::Cpu).expect("rv");

                let mut sbn = SyncBatchNorm::from_tensors(
                    Some(w_r.clone()),
                    Some(b_r.clone()),
                    Some(rm_r),
                    Some(rv_r),
                    eps,
                    momentum,
                    pg,
                )
                .expect("sbn");

                let out_r = sbn.forward(&x_r).expect("sbn fwd");
                assert_eq!(sbn.num_batches_tracked(), 1);
                out_r
                    .mul(&lws[r])
                    .expect("mul")
                    .sum_dims(&[], false)
                    .expect("sum")
                    .backward()
                    .expect("sbn bwd");

                // Eval mode on rank 0 without collective.
                sbn.eval();
                let eval_out = sbn
                    .forward(&xs[r])
                    .expect("eval fwd")
                    .to_f32_vec()
                    .expect("v");

                (
                    out_r.to_f32_vec().expect("v"),
                    x_r.grad().expect("gx").to_f32_vec().expect("v"),
                    w_r.grad().expect("gw").to_f32_vec().expect("v"),
                    b_r.grad().expect("gb").to_f32_vec().expect("v"),
                    sbn.running_mean().expect("rm").to_f32_vec().expect("v"),
                    sbn.running_var().expect("rv").to_f32_vec().expect("v"),
                    eval_out,
                )
            });

            let mut full_out_got = rank_res[0].0.clone();
            full_out_got.extend_from_slice(&rank_res[1].0);
            let mut full_gx_got = rank_res[0].1.clone();
            full_gx_got.extend_from_slice(&rank_res[1].1);
            let sum_gw: Vec<f32> = rank_res[0]
                .2
                .iter()
                .zip(&rank_res[1].2)
                .map(|(a, b)| a + b)
                .collect();
            let sum_gb: Vec<f32> = rank_res[0]
                .3
                .iter()
                .zip(&rank_res[1].3)
                .map(|(a, b)| a + b)
                .collect();

            assert_close(&full_out_got, &ref_out, 1e-5);
            assert_close(&full_gx_got, &ref_gx, 1e-5);
            assert_close(&sum_gw, &ref_gw, 1e-5);
            assert_close(&sum_gb, &ref_gb, 1e-5);
            assert_close(&rank_res[0].4, &ref_rm, 1e-5);
            assert_close(&rank_res[1].4, &ref_rm, 1e-5);
            assert_close(&rank_res[0].5, &ref_rv, 1e-5);
            assert_close(&rank_res[1].5, &ref_rv, 1e-5);
            assert_close(&rank_res[0].6, &eval_ref_0, 1e-5);
        }
    }

    #[test]
    fn sync_batch_norm_ddp_integration_and_2d_3d_5d_shapes_and_f64_gradcheck() -> FireResult<()> {
        // 1. Verify SyncBatchNorm wrapped inside DistributedDataParallel matches global BatchNorm2d.
        let x0 = Tensor::deterministic_sin(&[2, 3, 2, 2], 940.0, 1.0, Device::Cpu)?;
        let x1 = Tensor::deterministic_sin(&[2, 3, 2, 2], 941.0, 1.0, Device::Cpu)?;
        let x_all = Tensor::cat(&[&x0, &x1], 0)?;

        let ref_bn = BatchNorm2d::new(3, 1e-5, 0.1, Device::Cpu)?;
        let ref_out = ref_bn.forward(&x_all)?;
        let ref_loss = ref_out.mul(&ref_out)?.mean_dims(&[], false)?;
        ref_loss.backward()?;
        let ref_gw = ref_bn.weight.grad().expect("gw").to_f32_vec()?;
        let ref_gb = ref_bn.bias.grad().expect("gb").to_f32_vec()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
        let ddp_res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let sbn = SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)
                .expect("sbn");
            let ddp = DistributedDataParallel::new(sbn, pg).expect("ddp");
            let out = ddp.forward(&xs[r]).expect("fwd");
            let loss = out
                .mul(&out)
                .expect("sq")
                .mean_dims(&[], false)
                .expect("mean");
            loss.backward().expect("bwd");
            ddp.sync_gradients().expect("sync");
            (
                ddp.module()
                    .weight()
                    .expect("w")
                    .grad()
                    .expect("gw")
                    .to_f32_vec()
                    .expect("v"),
                ddp.module()
                    .bias()
                    .expect("b")
                    .grad()
                    .expect("gb")
                    .to_f32_vec()
                    .expect("v"),
            )
        });
        assert_close(&ddp_res[0].0, &ref_gw, 1e-5);
        assert_close(&ddp_res[1].0, &ref_gw, 1e-5);
        assert_close(&ddp_res[0].1, &ref_gb, 1e-5);
        assert_close(&ddp_res[1].1, &ref_gb, 1e-5);

        // 2. Verify 2D, 3D, and 5D inputs with affine=false and track_running_stats=false.
        for shape in [&[2usize, 4][..], &[2, 4, 3][..], &[2, 4, 2, 2, 2][..]] {
            let groups = ProcessGroup::init_inproc(2)?;
            let sh = shape.to_vec();
            let outs = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let x = Tensor::deterministic_sin(&sh, 950.0 + r as f64, 1.0, Device::Cpu)
                    .expect("x")
                    .with_requires_grad(true);
                let sbn =
                    SyncBatchNorm::new(4, 1e-5, 0.1, false, false, pg, Device::Cpu).expect("sbn");
                let y = sbn.forward(&x).expect("fwd");
                assert_eq!(y.dims(), sh.as_slice());
                y.mul(&y)
                    .expect("sq")
                    .sum_dims(&[], false)
                    .expect("sum")
                    .backward()
                    .expect("bwd");
                assert!(x.grad().is_some());
                y.dims().to_vec()
            });
            assert_eq!(outs[0], shape);
            assert_eq!(outs[1], shape);
        }

        // 3. F64 analytical vs finite-difference gradcheck on single rank.
        let pg_single = ProcessGroup::init_inproc(1)?.remove(0);
        let x64 = Tensor::deterministic_sin(&[2, 3, 2, 2], 960.0, 0.7, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let w64 = Tensor::deterministic_sin(&[3], 961.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let b64 = Tensor::deterministic_sin(&[3], 962.0, 0.3, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let rm64 = Tensor::zeros(&[3], DType::F64, Device::Cpu)?;
        let rv64 = Tensor::ones(&[3], DType::F64, Device::Cpu)?;
        gradcheck(
            |ins| {
                let sbn = SyncBatchNorm::from_tensors(
                    Some(ins[1].clone()),
                    Some(ins[2].clone()),
                    Some(rm64.clone_tensor()?),
                    Some(rv64.clone_tensor()?),
                    1e-5,
                    0.1,
                    Arc::clone(&pg_single),
                )?;
                sbn.forward(&ins[0])
            },
            &[&x64, &w64, &b64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn sharded_checkpoint_save_load_and_consolidate_roundtrip() -> FireResult<()> {
        let dir = std::env::temp_dir().join(format!(
            "fire_sharded_ckpt_test_{}_{}",
            std::process::id(),
            TEST_DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed)
        ));
        let consolidated_path = dir.join("consolidated.safetensors");
        let _ = fs::remove_dir_all(&dir);

        let w1_full = Tensor::deterministic_sin(&[6, 4], 970.0, 1.0, Device::Cpu)?;
        let w2_full = Tensor::deterministic_sin(&[4, 3], 971.0, 0.8, Device::Cpu)?;
        let extra_r0 = Tensor::from_f64(&[1.25, -2.5, 3.75], &[3], Device::Cpu)?;
        let extra_r1 = Tensor::from_i32(&[7, -11, 42, 0], &[2, 2], Device::Cpu)?;

        let w1_r0 = w1_full.narrow(0, 0, 3)?.clone_tensor()?;
        let w1_r1 = w1_full.narrow(0, 3, 3)?.clone_tensor()?;
        let w2_r0 = w2_full.narrow(0, 0, 2)?.clone_tensor()?;
        let w2_r1 = w2_full.narrow(0, 2, 2)?.clone_tensor()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let dir_arc = Arc::new(dir.clone());
        let rank_maps = Arc::new(vec![
            {
                let mut m = BTreeMap::new();
                m.insert("layer1.weight".to_string(), w1_r0.clone_tensor()?);
                m.insert("layer2.weight".to_string(), w2_r0.clone_tensor()?);
                m.insert("rank0_only/meta\"key".to_string(), extra_r0.clone_tensor()?);
                m
            },
            {
                let mut m = BTreeMap::new();
                m.insert("layer1.weight".to_string(), w1_r1.clone_tensor()?);
                m.insert("layer2.weight".to_string(), w2_r1.clone_tensor()?);
                m.insert("rank1_only".to_string(), extra_r1.clone_tensor()?);
                m
            },
        ]);

        let saved_and_reloaded = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let shard_path = save_sharded_checkpoint(&dir_arc, &pg, &rank_maps[r]).expect("save");
            assert!(shard_path.exists());
            let loaded = load_sharded_checkpoint(&dir_arc, &pg, Device::Cpu).expect("load");
            (shard_path, loaded)
        });

        // Verify per-rank reload is bit-exact.
        assert_eq!(
            saved_and_reloaded[0].1["layer1.weight"].to_bytes()?,
            w1_r0.to_bytes()?
        );
        assert_eq!(
            saved_and_reloaded[1].1["layer1.weight"].to_bytes()?,
            w1_r1.to_bytes()?
        );
        assert_eq!(
            saved_and_reloaded[0].1["rank0_only/meta\"key"].to_bytes()?,
            extra_r0.to_bytes()?
        );
        assert_eq!(
            saved_and_reloaded[1].1["rank1_only"].to_bytes()?,
            extra_r1.to_bytes()?
        );

        // Verify index metadata.
        let meta = read_sharded_checkpoint_metadata(&dir)?;
        assert_eq!(meta.world_size, 2);
        assert_eq!(meta.tensor_shard_map["layer1.weight"], vec![0, 1]);
        assert_eq!(meta.tensor_shard_map["layer2.weight"], vec![0, 1]);
        assert_eq!(meta.tensor_shard_map["rank0_only/meta\"key"], vec![0]);
        assert_eq!(meta.tensor_shard_map["rank1_only"], vec![1]);

        // Verify world-size mismatch rejected on load.
        let wrong_pg = ProcessGroup::init_inproc(3)?.remove(0);
        assert!(matches!(
            load_sharded_checkpoint(&dir, &wrong_pg, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));

        // Consolidate shards into a single Safetensors file and verify bit-exact match.
        let merged = consolidate_sharded_checkpoint(&dir, &consolidated_path, Device::Cpu)?;
        assert!(consolidated_path.exists());
        assert_eq!(merged["layer1.weight"].dims(), w1_full.dims());
        assert_eq!(merged["layer1.weight"].to_bytes()?, w1_full.to_bytes()?);
        assert_eq!(merged["layer2.weight"].dims(), w2_full.dims());
        assert_eq!(merged["layer2.weight"].to_bytes()?, w2_full.to_bytes()?);
        assert_eq!(
            merged["rank0_only/meta\"key"].to_bytes()?,
            extra_r0.to_bytes()?
        );
        assert_eq!(merged["rank1_only"].to_bytes()?, extra_r1.to_bytes()?);

        // Reload the consolidated file from disk directly via fire_nn::load_safetensors.
        let reloaded_file = load_safetensors(&consolidated_path, Device::Cpu)?;
        assert_eq!(
            reloaded_file["layer1.weight"].to_bytes()?,
            w1_full.to_bytes()?
        );
        assert_eq!(
            reloaded_file["layer2.weight"].to_bytes()?,
            w2_full.to_bytes()?
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn sync_batch_norm_num_batches_tracked_i64_buffer_state_dict_and_to_device_dtype(
    ) -> FireResult<()> {
        let pg = ProcessGroup::init_inproc(1)?.remove(0);
        let mut sbn = SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)?;

        // Buffer is present as 0-D I64 tensor in named_buffers() and state_dict().
        let bufs: BTreeMap<String, Tensor> = sbn.named_buffers().into_iter().collect();
        let nbt = bufs
            .get("num_batches_tracked")
            .expect("num_batches_tracked buffer");
        assert_eq!(nbt.dims(), &[] as &[usize]);
        assert_eq!(nbt.dtype(), DType::I64);
        assert_eq!(nbt.item_i64()?, 0);
        assert_eq!(sbn.num_batches_tracked(), 0);
        assert!(sbn.state_dict().contains_key("num_batches_tracked"));

        // Training forward increments in-place; eval forward does not.
        let x = Tensor::deterministic_sin(&[2, 3, 2, 2], 980.0, 1.0, Device::Cpu)?;
        let _ = sbn.forward(&x)?;
        let _ = sbn.forward(&x)?;
        assert_eq!(sbn.num_batches_tracked(), 2);
        assert_eq!(sbn.state_dict()["num_batches_tracked"].item_i64()?, 2);

        sbn.eval();
        let _ = sbn.forward(&x)?;
        assert_eq!(sbn.num_batches_tracked(), 2);

        // State dict round-trip restores num_batches_tracked.
        let sd = sbn.state_dict();
        let mut sbn_dst =
            SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)?;
        sbn_dst.load_state_dict(&sd, true)?;
        assert_eq!(sbn_dst.num_batches_tracked(), 2);

        // to_device_dtype casts float params/stats while keeping num_batches_tracked as I64.
        sbn_dst.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(sbn_dst.weight().expect("w").dtype(), DType::F64);
        assert_eq!(sbn_dst.running_mean().expect("rm").dtype(), DType::F64);
        assert_eq!(
            sbn_dst.state_dict()["num_batches_tracked"].dtype(),
            DType::I64
        );
        assert_eq!(sbn_dst.num_batches_tracked(), 2);

        sbn_dst.to_device_dtype(Some(Device::Meta), None)?;
        assert_eq!(
            sbn_dst.state_dict()["num_batches_tracked"].device(),
            Device::Meta
        );
        assert_eq!(
            sbn_dst.state_dict()["num_batches_tracked"].dtype(),
            DType::I64
        );
        assert_eq!(sbn_dst.num_batches_tracked(), 0);

        // When track_running_stats is false, num_batches_tracked is absent and returns 0.
        let sbn_no_stats = SyncBatchNorm::new(3, 1e-5, 0.1, false, false, pg, Device::Cpu)?;
        assert!(sbn_no_stats.named_buffers().is_empty());
        assert_eq!(sbn_no_stats.num_batches_tracked(), 0);
        Ok(())
    }
}
