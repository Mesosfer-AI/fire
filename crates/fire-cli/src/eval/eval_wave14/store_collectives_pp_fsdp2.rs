//! Wave 14 distributed collectives, interleaved pipeline parallelism, FSDP2, and constraints.

use std::sync::Arc;
use std::thread;

use fire_backend::LossReduction;
use fire_distributed::{
    all_reduce, all_reduce_coalesced, distribute_tensor, fully_shard, new_subgroups, reduce,
    reduce_scatter_list, DeviceMesh, DistReduceOp, Fsdp2Config, InterleavedStage, Placement,
    ProcessGroup, ScheduleInterleaved1F1B, ScheduleInterleavedZeroBubble,
};
use fire_distributions::Constraint;
use fire_nn::{Linear, Module};
use fire_tensor::ops::losses_ext::mse_loss;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{opt_f64, opt_isize, req_field, req_str};
use super::{
    canon_f64, canon_tensor, make_w14_tensor, opt_i64, opt_str, req_f64, req_i64, validate_dim,
};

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
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        let res = h
            .join()
            .map_err(|_| FireError::BackendError("Distributed worker thread panicked".into()))?;
        out.push(res?);
    }
    Ok(out)
}

fn parse_reduce_op(raw: &str) -> FireResult<DistReduceOp> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(DistReduceOp::Sum),
        "avg" => Ok(DistReduceOp::Avg),
        "min" => Ok(DistReduceOp::Min),
        "max" => Ok(DistReduceOp::Max),
        "product" | "prod" => Ok(DistReduceOp::Product),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown reduce_op '{raw}'"
        ))),
    }
}

struct StageLinear {
    lin: Linear,
    with_relu: bool,
}

impl StageLinear {
    fn new(w: Tensor, b: Tensor, with_relu: bool) -> FireResult<Self> {
        Ok(Self {
            lin: Linear::from_tensors(w, Some(b))?,
            with_relu,
        })
    }
}

impl Module for StageLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let y = self.lin.forward(x)?;
        if self.with_relu {
            y.relu()
        } else {
            Ok(y)
        }
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.lin.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.lin.named_parameters()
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
        let mut out = Vec::with_capacity(4);
        out.push(("w1".into(), self.fc1.weight().clone()));
        if let Some(b1) = self.fc1.bias() {
            out.push(("b1".into(), b1.clone()));
        }
        out.push(("w2".into(), self.fc2.weight().clone()));
        if let Some(b2) = self.fc2.bias() {
            out.push(("b2".into(), b2.clone()));
        }
        out
    }
}

fn parse_f32_row(val: &Value, name: &str) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("{name} must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(
            item.as_f64()
                .ok_or_else(|| FireError::InvalidArgument(format!("{name} must contain numbers")))?
                as f32,
        );
    }
    Ok(out)
}

/// 15. `w14_dist_collectives_pp`
pub(super) fn eval_w14_dist_collectives_pp(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "reduce" => {
            let ws_i = req_i64(payload, "world_size")?;
            let dst_i = req_i64(payload, "dst")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 || dst_i < 0 || dst_i >= ws_i {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid world_size={ws_i} or dst={dst_i}"
                )));
            }
            let ws = ws_i as usize;
            let dst = dst_i as usize;
            let raw_rows = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("inputs_per_rank must be an array".into())
                })?;
            if raw_rows.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut rows = Vec::with_capacity(ws);
            for row_v in raw_rows {
                rows.push(parse_f32_row(row_v, "inputs_per_rank")?);
            }
            if rows.iter().any(|r| r.len() != rows[0].len()) {
                return Err(FireError::ShapeMismatch(
                    "All rank tensors must have identical shapes".into(),
                ));
            }

            let rows_arc = Arc::new(rows);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let data = &rows_arc[r];
                let t = Tensor::from_f32(data, &[data.len()], device)?;
                let _ = reduce(&pg, &t, dst, rop, false)?;
                canon_tensor(&t)
            })?;
            Ok(json!({
                "dst": dst,
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "dst_output": outputs[dst],
                "outputs_per_rank": outputs,
            }))
        }

        "all_reduce_coalesced" => {
            let ws_i = req_i64(payload, "world_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let raw_per_rank = req_field(payload, "tensors_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("tensors_per_rank must be an array".into())
                })?;
            if raw_per_rank.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "tensors_per_rank must have world_size non-empty lists".into(),
                ));
            }
            let mut per_rank: Vec<Vec<Vec<f32>>> = Vec::with_capacity(ws);
            for rank_v in raw_per_rank {
                let arr = rank_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch("tensors_per_rank entries must be lists".into())
                })?;
                let mut rank_ts = Vec::with_capacity(arr.len());
                for tv in arr {
                    rank_ts.push(parse_f32_row(tv, "tensors_per_rank")?);
                }
                per_rank.push(rank_ts);
            }
            let num_t = per_rank[0].len();
            if num_t == 0 || per_rank.iter().any(|r| r.len() != num_t) {
                return Err(FireError::ShapeMismatch(
                    "All ranks must provide the same non-empty number of tensors".into(),
                ));
            }
            for idx in 0..num_t {
                let len0 = per_rank[0][idx].len();
                if per_rank.iter().any(|r| r[idx].len() != len0) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Tensor {idx} shape mismatch across ranks"
                    )));
                }
            }

            let per_rank_arc = Arc::new(per_rank);
            let groups = ProcessGroup::init_inproc(ws)?;
            let rank_outs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let mut ts = Vec::with_capacity(num_t);
                for data in &per_rank_arc[r] {
                    ts.push(Tensor::from_f32(data, &[data.len()], device)?);
                }
                let _ = all_reduce_coalesced(&pg, &ts, rop, false)?;
                let mut out_vecs = Vec::with_capacity(num_t);
                for t in &ts {
                    out_vecs.push(canon_tensor(t)?);
                }
                Ok(out_vecs)
            })?;
            Ok(json!({
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "num_tensors": num_t,
                "reduced_tensors": rank_outs[0],
            }))
        }

        "reduce_scatter" => {
            let ws_i = req_i64(payload, "world_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let raw_lists = req_field(payload, "input_lists_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("input_lists_per_rank must be an array".into())
                })?;
            if raw_lists.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "input_lists_per_rank must be world_size x world_size".into(),
                ));
            }
            let mut lists: Vec<Vec<Vec<f32>>> = Vec::with_capacity(ws);
            for row_v in raw_lists {
                let arr = row_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch(
                        "input_lists_per_rank must be world_size x world_size".into(),
                    )
                })?;
                if arr.len() != ws {
                    return Err(FireError::ShapeMismatch(
                        "input_lists_per_rank must be world_size x world_size".into(),
                    ));
                }
                let mut row = Vec::with_capacity(ws);
                for chunk_v in arr {
                    row.push(parse_f32_row(chunk_v, "input_lists_per_rank")?);
                }
                lists.push(row);
            }
            for dst in 0..ws {
                let len0 = lists[0][dst].len();
                if lists.iter().any(|r| r[dst].len() != len0) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Chunk {dst} shape mismatch across ranks"
                    )));
                }
            }

            let lists_arc = Arc::new(lists);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let mut input_list = Vec::with_capacity(ws);
                for chunk in &lists_arc[r] {
                    input_list.push(Tensor::from_f32(chunk, &[chunk.len()], device)?);
                }
                let out_len = lists_arc[r][r].len();
                let output = Tensor::zeros(&[out_len], DType::F32, device)?;
                let _ = reduce_scatter_list(&pg, &output, &input_list, rop, false)?;
                canon_tensor(&output)
            })?;
            Ok(json!({
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "outputs_per_rank": outputs,
            }))
        }

        "new_subgroups" => {
            let ws_i = req_i64(payload, "world_size")?;
            let gs_i = req_i64(payload, "group_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 || gs_i <= 0 || ws_i % gs_i != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "world_size={ws_i} must be positive and divisible by group_size={gs_i}"
                )));
            }
            let ws = ws_i as usize;
            let gs = gs_i as usize;
            let raw_rows = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("inputs_per_rank must be an array".into())
                })?;
            if raw_rows.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut rows = Vec::with_capacity(ws);
            for row_v in raw_rows {
                rows.push(parse_f32_row(row_v, "inputs_per_rank")?);
            }
            let subgroups: Vec<Vec<usize>> = (0..ws)
                .step_by(gs)
                .map(|start| (start..start + gs).collect())
                .collect();
            for sg in &subgroups {
                let len0 = rows[sg[0]].len();
                if sg.iter().any(|&r| rows[r].len() != len0) {
                    return Err(FireError::ShapeMismatch(
                        "Subgroup tensor shape mismatch".into(),
                    ));
                }
            }

            let rows_arc = Arc::new(rows);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let sub_pg = Arc::new(new_subgroups(&pg, gs)?);
                let data = &rows_arc[r];
                let t = Tensor::from_f32(data, &[data.len()], device)?;
                let _ = all_reduce(&sub_pg, &t, rop, false)?;
                canon_tensor(&t)
            })?;
            Ok(json!({
                "subgroups": subgroups,
                "outputs_per_rank": outputs,
            }))
        }

        "pipeline_interleaved_1f1b" | "pipeline_interleaved_zero_bubble" => {
            let num_ranks = opt_i64(payload, "num_ranks", 2)?;
            let stages_per_rank = opt_i64(payload, "stages_per_rank", 2)?;
            let num_mb_i = req_i64(payload, "num_microbatches")?;
            if num_ranks <= 0 || stages_per_rank <= 0 {
                return Err(FireError::InvalidArgument(
                    "num_ranks and stages_per_rank must be positive".into(),
                ));
            }
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let y = make_w14_tensor(req_field(payload, "y")?, device)?;
            if num_mb_i <= 0 || x.rank() < 2 || !x.dims()[0].is_multiple_of(num_mb_i as usize) {
                return Err(FireError::InvalidArgument(format!(
                    "Batch {} must be divisible by num_microbatches={num_mb_i}",
                    x.dims().first().copied().unwrap_or(0)
                )));
            }
            let num_mb = num_mb_i as usize;
            let ws_arr = req_field(payload, "weights")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("weights must be an array".into()))?;
            let bs_arr = req_field(payload, "biases")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("biases must be an array".into()))?;
            let total_stages = (num_ranks as usize) * (stages_per_rank as usize);
            if ws_arr.len() != 4 || bs_arr.len() != 4 || total_stages != 4 {
                return Err(FireError::ShapeMismatch(
                    "Interleaved 4-stage pipeline requires 4 weights and 4 biases".into(),
                ));
            }
            let weights: Vec<Tensor> = ws_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            if weights.iter().any(|w| w.rank() != 2) {
                return Err(FireError::ShapeMismatch(
                    "Pipeline weights must be 2D".into(),
                ));
            }
            let biases: Vec<Tensor> = bs_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;

            let mb_size = x.dims()[0] / num_mb;
            let act_dtype = x.dtype();
            let mut x_mbs = Vec::with_capacity(num_mb);
            let mut y_mbs = Vec::with_capacity(num_mb);
            for i in 0..num_mb {
                x_mbs.push(x.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
                y_mbs.push(y.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
            }

            let use_zb = fn_name == "pipeline_interleaved_zero_bubble";
            let p_ranks = num_ranks as usize;
            let v_stages = stages_per_rank as usize;
            let groups = ProcessGroup::init_inproc(p_ranks)?;
            let weights_arc = Arc::new(weights);
            let biases_arc = Arc::new(biases);
            let x_mbs_arc = Arc::new(x_mbs);
            let y_mbs_arc = Arc::new(y_mbs);

            type RankPpResult = (Option<f32>, Option<Tensor>, Vec<(usize, Tensor, Tensor)>);

            let rank_results: Vec<RankPpResult> = spawn_rank_threads(groups, move |pg| {
                let rank = pg.rank();
                let mut mods = Vec::with_capacity(v_stages);
                let mut in_dims = Vec::with_capacity(v_stages);
                for v in 0..v_stages {
                    let g = rank + v * p_ranks;
                    let w = weights_arc[g]
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true);
                    let b = biases_arc[g]
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true);
                    in_dims.push(vec![mb_size, w.dims()[1]]);
                    mods.push(StageLinear::new(w, b, g + 1 < total_stages)?);
                }
                let istage = InterleavedStage::new(mods, pg)?;
                let shape_refs: Vec<&[usize]> = in_dims.iter().map(Vec::as_slice).collect();
                let inp_arg = istage.has_first_stage().then_some(x_mbs_arc.as_slice());
                let tgt_arg = istage.has_last_stage().then_some(y_mbs_arc.as_slice());
                let loss_fn =
                    |pred: &Tensor, tgt: &Tensor| mse_loss(pred, tgt, LossReduction::Mean);

                let step_out = if use_zb {
                    ScheduleInterleavedZeroBubble::new(num_mb)?
                        .step(
                            &istage,
                            inp_arg,
                            tgt_arg,
                            &shape_refs,
                            act_dtype,
                            device,
                            loss_fn,
                        )?
                        .into_step_output()
                } else {
                    ScheduleInterleaved1F1B::new(num_mb)?.step(
                        &istage,
                        inp_arg,
                        tgt_arg,
                        &shape_refs,
                        act_dtype,
                        device,
                        loss_fn,
                    )?
                };

                let pred_opt = if istage.has_last_stage() {
                    let refs: Vec<&Tensor> = step_out.microbatch_outputs.iter().collect();
                    Some(Tensor::cat(&refs, 0)?)
                } else {
                    None
                };

                let mut stage_grads = Vec::with_capacity(v_stages);
                for (v, st) in istage.stages().iter().enumerate() {
                    let g_idx = istage.stage_indices()[v];
                    let gw = st.module().lin.weight().grad().ok_or_else(|| {
                        FireError::BackendError(format!("Missing pipeline grad_w[{g_idx}]"))
                    })?;
                    let gb = st
                        .module()
                        .lin
                        .bias()
                        .and_then(Tensor::grad)
                        .ok_or_else(|| {
                            FireError::BackendError(format!("Missing pipeline grad_b[{g_idx}]"))
                        })?;
                    stage_grads.push((g_idx, gw, gb));
                }
                Ok((step_out.loss, pred_opt, stage_grads))
            })?;

            let mut loss_val: Option<f32> = None;
            let mut pred_t: Option<Tensor> = None;
            let mut gw_slots: Vec<Option<Tensor>> = vec![None; total_stages];
            let mut gb_slots: Vec<Option<Tensor>> = vec![None; total_stages];
            for (l_opt, p_opt, s_grads) in rank_results {
                if l_opt.is_some() {
                    loss_val = l_opt;
                }
                if p_opt.is_some() {
                    pred_t = p_opt;
                }
                for (g_idx, gw, gb) in s_grads {
                    gw_slots[g_idx] = Some(gw);
                    gb_slots[g_idx] = Some(gb);
                }
            }

            let loss =
                loss_val.ok_or_else(|| FireError::BackendError("Missing pipeline loss".into()))?;
            let pred =
                pred_t.ok_or_else(|| FireError::BackendError("Missing pipeline pred".into()))?;
            let mut grad_weights = Vec::with_capacity(total_stages);
            let mut grad_biases = Vec::with_capacity(total_stages);
            for i in 0..total_stages {
                let gw = gw_slots[i]
                    .as_ref()
                    .ok_or_else(|| FireError::BackendError(format!("Missing grad_weights[{i}]")))?;
                let gb = gb_slots[i]
                    .as_ref()
                    .ok_or_else(|| FireError::BackendError(format!("Missing grad_biases[{i}]")))?;
                grad_weights.push(canon_tensor(gw)?);
                grad_biases.push(canon_tensor(gb)?);
            }

            Ok(json!({
                "schedule": fn_name,
                "num_stages": total_stages,
                "num_microbatches": num_mb,
                "loss": canon_f64(f64::from(loss))?,
                "pred": canon_tensor(&pred)?,
                "grad_weights": grad_weights,
                "grad_biases": grad_biases,
            }))
        }

        "fsdp2_grad_avg" => {
            let ws_i = req_i64(payload, "world_size")?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let x_arr = req_field(payload, "x_ranks")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("x_ranks must be an array".into()))?;
            let y_arr = req_field(payload, "y_ranks")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("y_ranks must be an array".into()))?;
            if x_arr.len() != ws || y_arr.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "x_ranks and y_ranks must have length world_size".into(),
                ));
            }
            let xs: Vec<Tensor> = x_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            let ys: Vec<Tensor> = y_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            let w1 = make_w14_tensor(req_field(payload, "w1")?, device)?;
            let b1 = make_w14_tensor(req_field(payload, "b1")?, device)?;
            let w2 = make_w14_tensor(req_field(payload, "w2")?, device)?;
            let b2 = make_w14_tensor(req_field(payload, "b2")?, device)?;
            if w1.rank() < 1
                || w2.rank() < 1
                || !w1.dims()[0].is_multiple_of(ws)
                || !w2.dims()[0].is_multiple_of(ws)
            {
                return Err(FireError::ShapeMismatch(
                    "FSDP2 dim-0 sharded weights must have dim 0 divisible by world_size".into(),
                ));
            }
            let lr = opt_f64(payload, "lr", 0.0)?;

            let groups = ProcessGroup::init_inproc(ws)?;
            let xs_arc = Arc::new(xs);
            let ys_arc = Arc::new(ys);
            let w1_arc = Arc::new(w1);
            let b1_arc = Arc::new(b1);
            let w2_arc = Arc::new(w2);
            let b2_arc = Arc::new(b2);

            let rank_results = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let model = TwoLayerReluMlp::new(
                    w1_arc.detach().clone_tensor()?.with_requires_grad(true),
                    b1_arc.detach().clone_tensor()?.with_requires_grad(true),
                    w2_arc.detach().clone_tensor()?.with_requires_grad(true),
                    b2_arc.detach().clone_tensor()?.with_requires_grad(true),
                )?;
                let fsdp2 = fully_shard(model, pg, Fsdp2Config::default())?;
                fsdp2.zero_grad();
                let pred = fsdp2.forward(&xs_arc[r])?;
                let local_loss = mse_loss(&pred, &ys_arc[r], LossReduction::Mean)?;
                let local_loss_val = local_loss.item_f32()?;
                local_loss.backward()?;
                fsdp2.post_backward_reduce_scatter()?;

                let loss_t = Tensor::from_f32(&[local_loss_val], &[1], Device::Cpu)?;
                let _ = all_reduce(fsdp2.pg(), &loss_t, DistReduceOp::Avg, false)?;
                let avg_loss = loss_t.to_f32_vec()?[0];

                let full_grads = fsdp2.full_grad_dict()?;
                let gw1 = full_grads
                    .get("w1")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_w1".into()))?
                    .clone();
                let gb1 = full_grads
                    .get("b1")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_b1".into()))?
                    .clone();
                let gw2 = full_grads
                    .get("w2")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_w2".into()))?
                    .clone();
                let gb2 = full_grads
                    .get("b2")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_b2".into()))?
                    .clone();

                let (upd_w1, upd_w2) = if lr > 0.0 {
                    fsdp2.step_sgd(lr as f32, 0.0)?;
                    let state = fsdp2.full_state_dict()?;
                    (
                        Some(
                            state
                                .get("w1")
                                .ok_or_else(|| {
                                    FireError::BackendError("Missing FSDP2 updated_w1".into())
                                })?
                                .clone(),
                        ),
                        Some(
                            state
                                .get("w2")
                                .ok_or_else(|| {
                                    FireError::BackendError("Missing FSDP2 updated_w2".into())
                                })?
                                .clone(),
                        ),
                    )
                } else {
                    (None, None)
                };

                Ok((avg_loss, gw1, gb1, gw2, gb2, upd_w1, upd_w2))
            })?;

            let (avg_loss, ref gw1, ref gb1, ref gw2, ref gb2, ref upd_w1, ref upd_w2) =
                rank_results[0];
            let w1_shards: Vec<Vec<f64>> = gw1
                .chunk(ws, 0)?
                .iter()
                .map(canon_tensor)
                .collect::<FireResult<_>>()?;
            let w2_shards: Vec<Vec<f64>> = gw2
                .chunk(ws, 0)?
                .iter()
                .map(canon_tensor)
                .collect::<FireResult<_>>()?;

            let mut res = Map::new();
            res.insert("loss".into(), json!(canon_f64(f64::from(avg_loss))?));
            res.insert("grad_w1".into(), json!(canon_tensor(gw1)?));
            res.insert("grad_b1".into(), json!(canon_tensor(gb1)?));
            res.insert("grad_w2".into(), json!(canon_tensor(gw2)?));
            res.insert("grad_b2".into(), json!(canon_tensor(gb2)?));
            res.insert("w1_grad_shards".into(), json!(w1_shards));
            res.insert("w2_grad_shards".into(), json!(w2_shards));
            if let (Some(u1), Some(u2)) = (upd_w1, upd_w2) {
                res.insert("updated_w1".into(), json!(canon_tensor(u1)?));
                res.insert("updated_w2".into(), json!(canon_tensor(u2)?));
            }
            Ok(Value::Object(res))
        }

        "dtensor_distribute" => {
            let ws_i = req_i64(payload, "world_size")?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let placement_str = req_str(payload, "placement")?;
            let placement = match placement_str {
                "replicate" => Placement::Replicate,
                "shard" => {
                    let sdim = validate_dim(opt_isize(payload, "shard_dim", 0)?, x.rank())?;
                    if !x.dims()[sdim].is_multiple_of(ws) {
                        return Err(FireError::ShapeMismatch(format!(
                            "Dim {sdim} size {} not divisible by world_size={ws}",
                            x.dims()[sdim]
                        )));
                    }
                    Placement::Shard(sdim)
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown placement '{other}'"
                    )));
                }
            };

            let red_placement: Option<Placement> = match payload.get("redistribute_to") {
                Some(v) if !v.is_null() => {
                    let rstr = v.as_str().ok_or_else(|| {
                        FireError::InvalidArgument("redistribute_to must be a string".into())
                    })?;
                    match rstr {
                        "replicate" => Some(Placement::Replicate),
                        "shard" => {
                            let rdim =
                                validate_dim(opt_isize(payload, "redistribute_dim", 0)?, x.rank())?;
                            if !x.dims()[rdim].is_multiple_of(ws) {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Redistribute dim {rdim} not divisible by world_size={ws}"
                                )));
                            }
                            Some(Placement::Shard(rdim))
                        }
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown redistribute_to '{other}'"
                            )));
                        }
                    }
                }
                _ => None,
            };

            let full_shape = x.dims().to_vec();
            let x_arc = Arc::new(x);
            let groups = ProcessGroup::init_inproc(ws)?;
            let rank_results = spawn_rank_threads(groups, move |pg| {
                let mesh = DeviceMesh::new_1d(pg);
                let dt = distribute_tensor(&x_arc, &mesh, &[placement])?;
                let local_shape = dt.to_local().dims().to_vec();
                let local_vals = canon_tensor(dt.to_local())?;
                let full_vals = canon_tensor(&dt.full_tensor()?)?;
                let red_vals = match red_placement {
                    Some(rp) => {
                        let rdt = dt.redistribute(&[rp])?;
                        Some(canon_tensor(rdt.to_local())?)
                    }
                    None => None,
                };
                Ok((local_shape, local_vals, full_vals, red_vals))
            })?;

            let local_shapes: Vec<Vec<usize>> = rank_results.iter().map(|r| r.0.clone()).collect();
            let local_shards: Vec<Vec<f64>> = rank_results.iter().map(|r| r.1.clone()).collect();
            let reconstructed = rank_results[0].2.clone();

            let mut res = Map::new();
            res.insert("full_shape".into(), json!(full_shape));
            res.insert("local_shapes".into(), json!(local_shapes));
            res.insert("local_shards".into(), json!(local_shards));
            res.insert("reconstructed".into(), json!(reconstructed));
            if red_placement.is_some() {
                let red_shards: Vec<Vec<f64>> =
                    rank_results.iter().filter_map(|r| r.3.clone()).collect();
                res.insert("redistributed_shards".into(), json!(red_shards));
            }
            Ok(Value::Object(res))
        }

        "constraint_check" => {
            let cname = req_str(payload, "constraint")?;
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let out = eval_constraint_check(cname, &x, payload)?;
            let vals = out.to_bool_vec()?;
            let all_valid = vals.iter().all(|&b| b);
            Ok(json!({
                "constraint": cname,
                "shape": out.dims(),
                "values": vals,
                "all_valid": all_valid,
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_dist_collectives_pp fn '{other}'"
        ))),
    }
}

fn eval_constraint_check(cname: &str, x: &Tensor, payload: &Value) -> FireResult<Tensor> {
    match cname {
        "lower_triangular" => {
            let rank = x.rank();
            if rank < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "lower_triangular requires rank >= 2, got {}",
                    x.shape()
                )));
            }
            let batch = &x.dims()[..rank - 2];
            if x.dims()[rank - 2] != x.dims()[rank - 1] {
                return Tensor::zeros(batch, DType::Bool, x.device());
            }
            x.tril(0)?
                .eq_tensor(x)?
                .all_dim(-1, false)?
                .all_dim(-1, false)
        }
        "symmetric" => check_symmetric_tensor(x),
        "positive_semidefinite" => {
            let sym = check_symmetric_tensor(x)?;
            let rank = x.rank();
            if x.dims()[rank - 2] != x.dims()[rank - 1] {
                return Ok(sym);
            }
            let eigvals = x.eigvalsh('L')?;
            let psd = eigvals.ge_scalar(0.0)?.all_dim(-1, false)?;
            sym.logical_and(&psd)
        }
        "nonnegative" => Constraint::GreaterThanEq(0.0).check(x),
        "positive_integer" => {
            let is_int = x.floor()?.eq_tensor(x)?;
            let ge_one = x.ge_scalar(1.0)?;
            let finite = x.isinf()?.logical_not()?;
            is_int.logical_and(&ge_one)?.logical_and(&finite)
        }
        "multinomial" => {
            let ub = req_i64(payload, "upper_bound")?;
            if ub < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "multinomial upper_bound must be >= 0, got {ub}"
                )));
            }
            let nonneg_int = Constraint::NonNegativeInteger
                .check(x)?
                .all_dim(-1, false)?;
            let sum_eq = x.sum_dim(-1, false)?.eq_scalar(ub as f64)?;
            nonneg_int.logical_and(&sum_eq)
        }
        "one_hot" => {
            let is_bool = Constraint::Boolean.check(x)?.all_dim(-1, false)?;
            let sum_one = x.sum_dim(-1, false)?.eq_scalar(1.0)?;
            is_bool.logical_and(&sum_one)
        }
        "half_open_interval" => {
            let lo = req_f64(payload, "lower_bound")?;
            let hi = req_f64(payload, "upper_bound")?;
            if lo >= hi {
                return Err(FireError::InvalidArgument(format!(
                    "half_open_interval requires lower_bound < upper_bound, got [{lo}, {hi})"
                )));
            }
            Constraint::GreaterThanEq(lo)
                .check(x)?
                .logical_and(&Constraint::LessThan(hi).check(x)?)
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown constraint '{other}'"
        ))),
    }
}

fn check_symmetric_tensor(x: &Tensor) -> FireResult<Tensor> {
    let rank = x.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "symmetric constraint requires rank >= 2, got {}",
            x.shape()
        )));
    }
    let batch = &x.dims()[..rank - 2];
    if x.dims()[rank - 2] != x.dims()[rank - 1] {
        return Tensor::zeros(batch, DType::Bool, x.device());
    }
    let xt = x.transpose(-2, -1)?;
    let diff = x.sub(&xt)?.abs()?;
    let rtol = Tensor::full_with_dtype(&[], 1e-5, x.dtype(), x.device())?;
    let atol = Tensor::full_with_dtype(&[], 1e-6, x.dtype(), x.device())?;
    let tol = xt.abs()?.mul(&rtol)?.add(&atol)?;
    diff.le_tensor(&tol)?.all_dim(-1, false)?.all_dim(-1, false)
}
