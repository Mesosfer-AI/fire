//! Wave 9 FSDP/ZeRO-3, DTensor TP/SP, and pipeline/sharded-checkpoint handlers.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fs, thread};

use fire_backend::LossReduction;
use fire_distributed::{
    all_reduce, consolidate_sharded_checkpoint, read_sharded_checkpoint_metadata,
    save_sharded_checkpoint, ColwiseParallelLinear, DistReduceOp, FullyShardedDataParallel,
    PipelineStage, ProcessGroup, RowwiseParallelLinear, Schedule1F1B, ScheduleGPipe,
    SequenceParallelRMSNorm, ShardingStrategy, SyncBatchNorm,
};
use fire_nn::{Linear, Module};
use fire_optim::AdamWConfig;
use fire_tensor::ops::losses_ext::mse_loss;
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};
use serde_json::{json, Value};

use super::super::{canon_f32, canon_tensor, make_tensor, opt_f32, opt_isize, req_field, req_str};
use super::{opt_str, parse_nonneg_usize, parse_pos_usize, weighted_backward};

static CKPT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spawn_rank_threads<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> FireResult<Vec<T>>
where
    T: Send + 'static,
    F: Fn(Arc<ProcessGroup>) -> FireResult<T> + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let handles: Vec<_> = groups
        .into_iter()
        .map(|pg| {
            let f = Arc::clone(&f);
            thread::spawn(move || f(pg))
        })
        .collect();
    let mut results = Vec::with_capacity(handles.len());
    for h in handles {
        let rank_res = h.join().map_err(|_| {
            FireError::BackendError("Distributed worker rank thread panicked".into())
        })?;
        results.push(rank_res?);
    }
    Ok(results)
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = CKPT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("fire_{prefix}_{pid}_{nanos}_{seq}"));
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TwoLayerReluMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerReluMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, Some(b2))?,
        })
    }
}

impl Module for TwoLayerReluMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![
            ("w1".into(), self.fc1.weight().clone()),
            (
                "b1".into(),
                self.fc1
                    .bias()
                    .cloned()
                    .unwrap_or_else(|| self.fc1.weight().clone()),
            ),
            ("w2".into(), self.fc2.weight().clone()),
            (
                "b2".into(),
                self.fc2
                    .bias()
                    .cloned()
                    .unwrap_or_else(|| self.fc2.weight().clone()),
            ),
        ]
    }
}

pub(super) fn eval_fsdp_zero3_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    if fn_name != "fsdp_train_steps" {
        return Err(FireError::InvalidArgument(format!(
            "Unknown adv_fsdp_zero3_ops fn: {fn_name}"
        )));
    }
    let world_size_i = opt_isize(payload, "world_size", 2)?;
    if world_size_i < 2 {
        return Err(FireError::InvalidArgument("world_size must be >= 2".into()));
    }
    let world_size = world_size_i as usize;
    let strategy = ShardingStrategy::parse(opt_str(payload, "sharding", "full_shard")?)?;
    let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
    let b1 = make_tensor(req_field(payload, "b1")?, device, false)?;
    let w2 = make_tensor(req_field(payload, "w2")?, device, false)?;
    let b2 = make_tensor(req_field(payload, "b2")?, device, false)?;
    let xs_arr = req_field(payload, "xs")?
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Field 'xs' must be an array".into()))?;
    let ys_arr = req_field(payload, "ys")?
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Field 'ys' must be an array".into()))?;
    if xs_arr.len() != world_size || ys_arr.len() != world_size {
        return Err(FireError::InvalidArgument(format!(
            "Expected {world_size} per-rank xs/ys tensors, got {} and {}",
            xs_arr.len(),
            ys_arr.len()
        )));
    }
    let xs: Vec<Tensor> = xs_arr
        .iter()
        .map(|s| make_tensor(s, device, false))
        .collect::<FireResult<_>>()?;
    let ys: Vec<Tensor> = ys_arr
        .iter()
        .map(|s| make_tensor(s, device, false))
        .collect::<FireResult<_>>()?;
    let lr = opt_f32(payload, "lr", 0.05)?;
    let steps = parse_nonneg_usize(opt_isize(payload, "steps", 2)?, "steps")?;

    let groups = ProcessGroup::init_inproc(world_size)?;
    let xs = Arc::new(xs);
    let ys = Arc::new(ys);
    let adam_cfg = AdamWConfig {
        lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let rank_results = spawn_rank_threads(groups, move |pg| {
        let r = pg.rank();
        let model = TwoLayerReluMlp::new(
            w1.clone_tensor()?.with_requires_grad(true),
            b1.clone_tensor()?.with_requires_grad(true),
            w2.clone_tensor()?.with_requires_grad(true),
            b2.clone_tensor()?.with_requires_grad(true),
        )?;
        let mut fsdp = FullyShardedDataParallel::new(model, pg, strategy)?;
        let mut final_loss = 0.0f32;
        for _ in 0..steps {
            fsdp.zero_grad();
            let pred = fsdp.forward(&xs[r])?;
            let loss = mse_loss(&pred, &ys[r], LossReduction::Mean)?;
            let loss_val = loss.item_f32()?;
            loss.backward()?;
            fsdp.post_backward_and_reshard()?;
            fsdp.step_adamw(adam_cfg)?;
            let loss_t = Tensor::from_f32(&[loss_val], &[1], Device::Cpu)?;
            all_reduce(fsdp.pg(), &loss_t, DistReduceOp::Avg, false)?;
            final_loss = loss_t.to_f32_vec()?[0];
        }
        let shard_smaller = fsdp.sharded_memory_bytes() < fsdp.full_memory_bytes();
        let state = fsdp.full_state_dict()?;
        let final_w1 = state
            .get("w1")
            .ok_or_else(|| FireError::BackendError("Missing 'w1' in FSDP state dict".into()))?
            .clone();
        let final_w2 = state
            .get("w2")
            .ok_or_else(|| FireError::BackendError("Missing 'w2' in FSDP state dict".into()))?
            .clone();
        Ok((final_loss, final_w1, final_w2, shard_smaller))
    })?;

    let (final_loss, ref final_w1, ref final_w2, shard_smaller) = rank_results[0];
    let all_smaller = shard_smaller && rank_results.iter().all(|r| r.3);
    Ok(json!({
        "final_loss": canon_f32(final_loss),
        "w1": canon_tensor(final_w1)?,
        "w2": canon_tensor(final_w2)?,
        "shard_smaller": all_smaller,
    }))
}

pub(super) fn eval_dtensor_tp_sp_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let world_size = parse_pos_usize(opt_isize(payload, "world_size", 2)?, "world_size")?;

    match fn_name {
        "tp_mlp" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w_col = make_tensor(req_field(payload, "w_col")?, device, false)?;
            let b_col = make_tensor(req_field(payload, "b_col")?, device, false)?;
            let w_row = make_tensor(req_field(payload, "w_row")?, device, false)?;
            let b_row = make_tensor(req_field(payload, "b_row")?, device, false)?;
            if w_col.rank() != 2
                || w_row.rank() != 2
                || !w_col.dims()[0].is_multiple_of(world_size)
                || w_row.dims()[1] != w_col.dims()[0]
            {
                return Err(FireError::InvalidArgument(
                    "TP hidden size must be divisible by world_size".into(),
                ));
            }
            let groups = ProcessGroup::init_inproc(world_size)?;
            let results = spawn_rank_threads(groups, move |pg| {
                let x_r = x.clone_tensor()?.with_requires_grad(true);
                let wc_r = w_col.clone_tensor()?.with_requires_grad(true);
                let bc_r = b_col.clone_tensor()?.with_requires_grad(true);
                let wr_r = w_row.clone_tensor()?.with_requires_grad(true);
                let br_r = b_row.clone_tensor()?.with_requires_grad(true);

                let col = ColwiseParallelLinear::from_full_tensors(
                    &wc_r,
                    Some(&bc_r),
                    Arc::clone(&pg),
                    false,
                )?;
                let row = RowwiseParallelLinear::from_full_tensors(
                    &wr_r,
                    Some(&br_r),
                    Arc::clone(&pg),
                    true,
                )?;
                let h = col.forward(&x_r)?.gelu()?;
                let out = row.forward(&h)?;
                weighted_backward(&out)?;

                let gx = x_r
                    .grad()
                    .ok_or_else(|| FireError::BackendError("Missing TP grad_x".into()))?;
                let gw_col = col
                    .full_grad_weight()?
                    .ok_or_else(|| FireError::BackendError("Missing TP grad_w_col".into()))?;
                let gw_row = row
                    .full_grad_weight()?
                    .ok_or_else(|| FireError::BackendError("Missing TP grad_w_row".into()))?;
                Ok((out, gx, gw_col, gw_row))
            })?;

            let (ref out, ref gx, ref gw_col, ref gw_row) = results[0];
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(out)?,
                "grad_x": canon_tensor(gx)?,
                "grad_w_col": canon_tensor(gw_col)?,
                "grad_w_row": canon_tensor(gw_row)?,
            }))
        }
        "sp_rmsnorm" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let weight = make_tensor(req_field(payload, "weight")?, device, false)?;
            let eps = opt_f32(payload, "eps", 1e-5)?;
            if x.rank() < 2 || !x.dims()[1].is_multiple_of(world_size) {
                return Err(FireError::InvalidArgument(
                    "SP sequence length must be divisible by world_size".into(),
                ));
            }
            let chunk = x.dims()[1] / world_size;
            let global_w = Tensor::deterministic_sin(x.dims(), 77.0, 1.0, device)?;
            let groups = ProcessGroup::init_inproc(world_size)?;
            let results = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let x_shard = x
                    .narrow(1, r * chunk, chunk)?
                    .clone_tensor()?
                    .with_requires_grad(true);
                let w_grad_shard = global_w.narrow(1, r * chunk, chunk)?.clone_tensor()?;
                let w_r = weight.clone_tensor()?.with_requires_grad(true);
                let sp = SequenceParallelRMSNorm::from_weight(w_r.clone(), eps, pg)?;
                let out_shard = sp.forward(&x_shard)?;
                out_shard
                    .mul(&w_grad_shard)?
                    .sum_dims(&[], false)?
                    .backward()?;
                let gx_shard = x_shard
                    .grad()
                    .ok_or_else(|| FireError::BackendError("Missing SP grad_x".into()))?;
                let gw = w_r
                    .grad()
                    .ok_or_else(|| FireError::BackendError("Missing SP grad_w".into()))?;
                Ok((out_shard, gx_shard, gw))
            })?;

            let out_refs: Vec<&Tensor> = results.iter().map(|r| &r.0).collect();
            let gx_refs: Vec<&Tensor> = results.iter().map(|r| &r.1).collect();
            let out = Tensor::cat(&out_refs, 1)?;
            let grad_x = Tensor::cat(&gx_refs, 1)?;
            let grad_w = &results[0].2;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": canon_tensor(&grad_x)?,
                "grad_w": canon_tensor(grad_w)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_dtensor_tp_sp_ops fn: {other}"
        ))),
    }
}

struct Stage0LinearRelu {
    lin: Linear,
}

impl Module for Stage0LinearRelu {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.lin.forward(x)?.relu()
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.lin.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.lin.named_parameters()
    }
}

pub(super) fn eval_pipeline_ckpt_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    match fn_name {
        "pipeline_1f1b" => {
            let schedule = opt_str(payload, "schedule", "1f1b")?;
            let use_1f1b = match schedule {
                "gpipe" => false,
                "1f1b" => true,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown pipeline schedule: {other}"
                    )));
                }
            };
            let num_mb = parse_pos_usize(
                opt_isize(payload, "num_microbatches", 2)?,
                "num_microbatches",
            )?;
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let y = make_tensor(req_field(payload, "y")?, device, false)?;
            if x.rank() < 2
                || y.rank() < 1
                || !x.dims()[0].is_multiple_of(num_mb)
                || y.dims()[0] != x.dims()[0]
            {
                return Err(FireError::InvalidArgument(
                    "batch must be divisible by num_microbatches".into(),
                ));
            }
            let w0 = make_tensor(req_field(payload, "w0")?, device, false)?;
            let b0 = make_tensor(req_field(payload, "b0")?, device, false)?;
            let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
            let b1 = make_tensor(req_field(payload, "b1")?, device, false)?;
            if w0.rank() != 2 || w1.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "pipeline_1f1b expects 2D w0 and w1, got {} and {}",
                    w0.shape(),
                    w1.shape()
                )));
            }

            let mb_size = x.dims()[0] / num_mb;
            let hidden = w0.dims()[0];
            let act_dtype = x.dtype();
            let mut x_mbs = Vec::with_capacity(num_mb);
            let mut y_mbs = Vec::with_capacity(num_mb);
            for i in 0..num_mb {
                x_mbs.push(x.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
                y_mbs.push(y.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
            }

            let mut groups = ProcessGroup::init_inproc(2)?;
            let pg1 = groups
                .pop()
                .ok_or_else(|| FireError::BackendError("Missing stage 1 ProcessGroup".into()))?;
            let pg0 = groups
                .pop()
                .ok_or_else(|| FireError::BackendError("Missing stage 0 ProcessGroup".into()))?;

            let act_shape = vec![mb_size, hidden];
            let act_shape_1 = act_shape.clone();

            let h0 = thread::spawn(move || -> FireResult<Tensor> {
                let lin0 = Linear::from_tensors(
                    w0.with_requires_grad(true),
                    Some(b0.with_requires_grad(true)),
                )?;
                let stage0 = PipelineStage::new(0, 2, Stage0LinearRelu { lin: lin0 }, pg0)?;
                let loss_fn = |p: &Tensor, t: &Tensor| mse_loss(p, t, LossReduction::Mean);
                if use_1f1b {
                    Schedule1F1B::new(num_mb)?.step(
                        &stage0,
                        Some(&x_mbs),
                        None,
                        &act_shape,
                        act_dtype,
                        device,
                        loss_fn,
                    )?;
                } else {
                    ScheduleGPipe::new(num_mb)?.step(
                        &stage0,
                        Some(&x_mbs),
                        None,
                        &act_shape,
                        act_dtype,
                        device,
                        loss_fn,
                    )?;
                }
                stage0
                    .module()
                    .lin
                    .weight()
                    .grad()
                    .ok_or_else(|| FireError::BackendError("Missing pipeline grad_w0".into()))
            });

            let h1 = thread::spawn(move || -> FireResult<(f32, Tensor)> {
                let lin1 = Linear::from_tensors(
                    w1.with_requires_grad(true),
                    Some(b1.with_requires_grad(true)),
                )?;
                let stage1 = PipelineStage::new(1, 2, lin1, pg1)?;
                let loss_fn = |p: &Tensor, t: &Tensor| mse_loss(p, t, LossReduction::Mean);
                let out = if use_1f1b {
                    Schedule1F1B::new(num_mb)?.step(
                        &stage1,
                        None,
                        Some(&y_mbs),
                        &act_shape_1,
                        act_dtype,
                        device,
                        loss_fn,
                    )?
                } else {
                    ScheduleGPipe::new(num_mb)?.step(
                        &stage1,
                        None,
                        Some(&y_mbs),
                        &act_shape_1,
                        act_dtype,
                        device,
                        loss_fn,
                    )?
                };
                let loss = out.loss.ok_or_else(|| {
                    FireError::BackendError("Missing pipeline last-stage loss".into())
                })?;
                let gw1 =
                    stage1.module().weight().grad().ok_or_else(|| {
                        FireError::BackendError("Missing pipeline grad_w1".into())
                    })?;
                Ok((loss, gw1))
            });

            let gw0 = h0
                .join()
                .map_err(|_| FireError::BackendError("Pipeline stage 0 panicked".into()))??;
            let (loss, gw1) = h1
                .join()
                .map_err(|_| FireError::BackendError("Pipeline stage 1 panicked".into()))??;
            Ok(json!({
                "loss": canon_f32(loss),
                "grad_w0": canon_tensor(&gw0)?,
                "grad_w1": canon_tensor(&gw1)?,
            }))
        }
        "sync_batch_norm" => {
            let x_ranks_arr = req_field(payload, "x_ranks")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'x_ranks' must be an array".into())
            })?;
            if x_ranks_arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Field 'x_ranks' must be non-empty".into(),
                ));
            }
            let xs: Vec<Tensor> = x_ranks_arr
                .iter()
                .map(|s| make_tensor(s, device, false))
                .collect::<FireResult<_>>()?;
            let world_size = xs.len();
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let b = make_tensor(req_field(payload, "bias")?, device, false)?;
            let eps = opt_f32(payload, "eps", 1e-5)?;

            for (r, x_r) in xs.iter().enumerate() {
                if x_r.rank() < 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "sync_batch_norm x_ranks[{r}] requires rank >= 2, got {}",
                        x_r.shape()
                    )));
                }
                if x_r.dims()[1..] != xs[0].dims()[1..] {
                    return Err(FireError::ShapeMismatch(format!(
                        "sync_batch_norm x_ranks[{r}] trailing shape {} differs from x_ranks[0] {}",
                        x_r.shape(),
                        xs[0].shape()
                    )));
                }
            }
            let mut full_dims = xs[0].dims().to_vec();
            let mut offsets = Vec::with_capacity(world_size);
            let mut total_n = 0usize;
            for x_r in &xs {
                offsets.push(total_n);
                total_n += x_r.dims()[0];
            }
            full_dims[0] = total_n;
            let global_w = Tensor::deterministic_sin(&full_dims, 77.0, 1.0, device)?;
            let mut w_grad_shards = Vec::with_capacity(world_size);
            for (r, x_r) in xs.iter().enumerate() {
                w_grad_shards.push(
                    global_w
                        .narrow(0, offsets[r], x_r.dims()[0])?
                        .clone_tensor()?,
                );
            }

            let xs = Arc::new(xs);
            let w_grad_shards = Arc::new(w_grad_shards);
            let groups = ProcessGroup::init_inproc(world_size)?;

            let results = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let x_r = xs[r].clone_tensor()?.with_requires_grad(true);
                let w_r = w.clone_tensor()?.with_requires_grad(true);
                let b_r = b.clone_tensor()?.with_requires_grad(true);
                let rm_r = Tensor::zeros(w.dims(), w.dtype(), device)?;
                let rv_r = Tensor::ones(w.dims(), w.dtype(), device)?;
                let sbn = SyncBatchNorm::from_tensors(
                    Some(w_r.clone()),
                    Some(b_r.clone()),
                    Some(rm_r),
                    Some(rv_r),
                    eps,
                    0.1,
                    pg,
                )?;
                let out_r = sbn.forward(&x_r)?;
                out_r
                    .mul(&w_grad_shards[r])?
                    .sum_dims(&[], false)?
                    .backward()?;
                let gx_r = x_r.grad().ok_or_else(|| {
                    FireError::BackendError("Missing SyncBatchNorm grad_x".into())
                })?;
                let gw_r = w_r.grad().ok_or_else(|| {
                    FireError::BackendError("Missing SyncBatchNorm grad_w".into())
                })?;
                let gb_r = b_r.grad().ok_or_else(|| {
                    FireError::BackendError("Missing SyncBatchNorm grad_b".into())
                })?;
                Ok((out_r, gx_r, gw_r, gb_r))
            })?;

            let out_refs: Vec<&Tensor> = results.iter().map(|r| &r.0).collect();
            let gx_refs: Vec<&Tensor> = results.iter().map(|r| &r.1).collect();
            let out = Tensor::cat(&out_refs, 0)?;
            let grad_x = Tensor::cat(&gx_refs, 0)?;
            let mut grad_w = results[0].2.clone();
            let mut grad_b = results[0].3.clone();
            for r in results.iter().skip(1) {
                grad_w = grad_w.add(&r.2)?;
                grad_b = grad_b.add(&r.3)?;
            }
            Ok(json!({
                "values": canon_tensor(&out)?,
                "grad_x": canon_tensor(&grad_x)?,
                "grad_w": canon_tensor(&grad_w)?,
                "grad_b": canon_tensor(&grad_b)?,
            }))
        }
        "sharded_ckpt_roundtrip" => {
            let world_size = parse_pos_usize(opt_isize(payload, "world_size", 2)?, "world_size")?;
            let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
            let w2 = make_tensor(req_field(payload, "w2")?, device, false)?;

            let tmp_guard = TempDirGuard::new("adv_sharded_ckpt");
            let ckpt_dir = tmp_guard.0.join("shards");
            let out_file = tmp_guard.0.join("consolidated.safetensors");

            // Partition rows across ranks so consolidation exercises both multi-shard concat and
            // arbitrary non-divisible leading dimensions (e.g. [3, 4] over 2 ranks -> [2, 4] + [1, 4]).
            let split_along_dim0 =
                |t: &Tensor, rank: usize, ws: usize| -> FireResult<Option<Tensor>> {
                    if t.rank() == 0 {
                        return Err(FireError::ShapeMismatch(format!(
                            "sharded_ckpt_roundtrip requires rank >= 1 tensor, got {}",
                            t.shape()
                        )));
                    }
                    let d0 = t.dims()[0];
                    let base = d0 / ws;
                    let rem = d0 % ws;
                    let start = rank * base + rank.min(rem);
                    let len = base + usize::from(rank < rem);
                    if len == 0 {
                        Ok(None)
                    } else {
                        Ok(Some(t.narrow(0, start, len)?.clone_tensor()?))
                    }
                };

            let w1_ref = w1.clone();
            let w2_ref = w2.clone();
            let ckpt_dir_arc = Arc::new(ckpt_dir.clone());
            let groups = ProcessGroup::init_inproc(world_size)?;

            spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let mut local = BTreeMap::new();
                if let Some(s1) = split_along_dim0(&w1_ref, r, world_size)? {
                    local.insert("w1".to_string(), s1);
                }
                if let Some(s2) = split_along_dim0(&w2_ref, r, world_size)? {
                    local.insert("w2".to_string(), s2);
                }
                save_sharded_checkpoint(ckpt_dir_arc.as_path(), &pg, &local)?;
                Ok(())
            })?;

            let meta = read_sharded_checkpoint_metadata(&ckpt_dir)?;
            let consolidated = consolidate_sharded_checkpoint(&ckpt_dir, &out_file, device)?;

            let w1_ok = consolidated.get("w1").is_some_and(|t| {
                t.dims() == w1.dims()
                    && t.dtype() == w1.dtype()
                    && t.to_bytes().ok() == w1.to_bytes().ok()
            });
            let w2_ok = consolidated.get("w2").is_some_and(|t| {
                t.dims() == w2.dims()
                    && t.dtype() == w2.dtype()
                    && t.to_bytes().ok() == w2.to_bytes().ok()
            });
            Ok(json!({
                "exact_match": w1_ok && w2_ok,
                "num_shards": meta.world_size,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_pipeline_ckpt_ops fn: {other}"
        ))),
    }
}
