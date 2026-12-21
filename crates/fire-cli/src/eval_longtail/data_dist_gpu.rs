//! Data samplers, distributed MoE collectives, profiler/testing utilities, pinned memory,
//! and GPU-native spatial op parity handlers (`lt_data_samplers`, `lt_dist_moe`,
//! `lt_profiler_schedule`, `lt_testing_assert_close`, `lt_pin_memory`, `lt_gpu_native_ops`).

use std::collections::HashSet;
use std::sync::Arc;
use std::thread;

use fire_data::{DistributedSampler, WeightedRandomSampler};
use fire_distributed::{DistReduceOp, P2POp, ProcessGroup};
use fire_export::ProfilerSchedule;
use fire_tensor::ops::spatial_ext::{
    adaptive_avg_pool2d, adaptive_max_pool2d, conv3d, conv_transpose2d, fold_col2im, unfold_im2col,
    Conv3dParams, ConvTranspose2dParams,
};
use fire_tensor::{assert_close, Tensor};
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::{
    canon_dtype_name, canon_tensor_f64, make_lt_tensor, opt_bool, opt_i64, opt_some_f64, opt_str,
    parse_usize_tuple, req_field, req_i64, require_grad_tensor, serialize_values, want_backward,
    weighted_loss,
};

pub(super) fn eval_lt_data_samplers(payload: &Value) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "distributed" => {
            let n_i = req_i64(payload, "dataset_len")?;
            let rep_i = req_i64(payload, "num_replicas")?;
            let rank_i = req_i64(payload, "rank")?;
            let epoch_i = opt_i64(payload, "epoch", 0)?;
            let shuffle = opt_bool(payload, "shuffle", false)?;
            let drop_last = opt_bool(payload, "drop_last", false)?;
            let seed = opt_i64(payload, "seed", 0)? as u64;

            if n_i < 0 || rep_i <= 0 || rank_i < 0 || rank_i >= rep_i || epoch_i < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid DistributedSampler args: n={n_i}, rep={rep_i}, rank={rank_i}"
                )));
            }
            let n = n_i as usize;
            let num_replicas = rep_i as usize;
            let rank = rank_i as usize;
            let epoch = epoch_i as usize;

            if !shuffle {
                let mut sampler =
                    DistributedSampler::new(n, num_replicas, rank, false, seed, drop_last)?;
                sampler.set_epoch(epoch);
                let indices = sampler.sample_indices();
                return Ok(json!({
                    "length": indices.len(),
                    "indices": indices,
                }));
            }

            let mut all_e0 = Vec::with_capacity(num_replicas);
            let mut all_e1 = Vec::with_capacity(num_replicas);
            for r in 0..num_replicas {
                let mut s0 = DistributedSampler::new(n, num_replicas, r, true, seed, drop_last)?;
                s0.set_epoch(epoch);
                all_e0.push(s0.sample_indices());
                let mut s1 = DistributedSampler::new(n, num_replicas, r, true, seed, drop_last)?;
                s1.set_epoch(epoch + 1);
                all_e1.push(s1.sample_indices());
            }
            let flat_e0: Vec<usize> = all_e0.iter().flatten().copied().collect();
            let per_rank_len = all_e0.first().map_or(0, Vec::len);
            let same_rank_lens = all_e0.iter().all(|part| part.len() == per_rank_len);
            let all_in_range = flat_e0.iter().all(|&i| i < n);
            let unique_set: HashSet<usize> = flat_e0.iter().copied().collect();
            let all_indices_covered = if drop_last {
                Value::Null
            } else {
                Value::Bool(unique_set.len() == n && all_in_range)
            };
            Ok(json!({
                "per_rank_len": per_rank_len,
                "same_rank_lens": same_rank_lens,
                "total_yielded": flat_e0.len(),
                "all_in_range": all_in_range,
                "unique_count": unique_set.len(),
                "all_indices_covered": all_indices_covered,
                "epoch_changes_order": all_e0 != all_e1,
            }))
        }
        "weighted_random" => {
            let weights_arr = req_field(payload, "weights")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument(
                    "WeightedRandomSampler requires non-empty weights and num_samples > 0".into(),
                )
            })?;
            let num_samples_i = req_i64(payload, "num_samples")?;
            let replacement = opt_bool(payload, "replacement", true)?;
            let seed = opt_i64(payload, "seed", 42)? as u64;
            if weights_arr.is_empty() || num_samples_i <= 0 {
                return Err(FireError::InvalidArgument(
                    "WeightedRandomSampler requires non-empty weights and num_samples > 0".into(),
                ));
            }
            let num_samples = num_samples_i as usize;
            let mut fw = Vec::with_capacity(weights_arr.len());
            let mut pos_indices = Vec::new();
            for (idx, wv) in weights_arr.iter().enumerate() {
                let w = wv
                    .as_f64()
                    .ok_or_else(|| FireError::InvalidArgument("Weights must be numeric".into()))?;
                if !w.is_finite() || w < 0.0 {
                    return Err(FireError::InvalidArgument(
                        "Weights must be non-negative and finite".into(),
                    ));
                }
                if w > 0.0 {
                    pos_indices.push(idx);
                }
                fw.push(w);
            }
            if pos_indices.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Sum of weights must be positive".into(),
                ));
            }
            if !replacement && num_samples > pos_indices.len() {
                return Err(FireError::InvalidArgument(
                    "Cannot sample more than positive weights without replacement".into(),
                ));
            }

            let sampler = WeightedRandomSampler::new(&fw, num_samples, replacement, seed)?;
            let drawn = sampler.sample_indices()?;
            let pos_set: HashSet<usize> = pos_indices.iter().copied().collect();
            let unique_when_no_rep = if replacement {
                Value::Null
            } else {
                let uniq: HashSet<usize> = drawn.iter().copied().collect();
                Value::from(uniq.len())
            };
            let sorted_if_exhaustive = if !replacement && num_samples == pos_indices.len() {
                let mut s = drawn.clone();
                s.sort_unstable();
                json!(s)
            } else {
                Value::Null
            };
            let exact_if_single = if pos_indices.len() == 1 {
                json!(drawn)
            } else {
                Value::Null
            };

            Ok(json!({
                "length": drawn.len(),
                "all_in_range": drawn.iter().all(|&i| i < fw.len()),
                "only_positive_weights_drawn": drawn.iter().all(|i| pos_set.contains(i)),
                "unique_count_when_no_replacement": unique_when_no_rep,
                "sorted_indices_if_exhaustive": sorted_if_exhaustive,
                "exact_indices_if_single_support": exact_if_single,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_data_samplers fn '{other}'"
        ))),
    }
}

// Multi-threaded in-process ProcessGroup collectives.
fn parse_f32_vec(val: &Value) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Expected numeric array".into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v
            .as_f64()
            .ok_or_else(|| FireError::InvalidArgument("Expected numeric element".into()))?;
        out.push(f as f32);
    }
    Ok(out)
}

fn parse_usize_matrix(
    val: &Value,
    expected_rows: usize,
    expected_cols: usize,
    label: &str,
) -> FireResult<Vec<Vec<usize>>> {
    let rows = val.as_array().ok_or_else(|| {
        FireError::ShapeMismatch(format!(
            "{label} must be {expected_rows}x{expected_cols} matrix"
        ))
    })?;
    if rows.len() != expected_rows {
        return Err(FireError::ShapeMismatch(format!(
            "{label} shape must be {expected_rows}x{expected_cols}"
        )));
    }
    let mut mat = Vec::with_capacity(expected_rows);
    for row_v in rows {
        let cols = row_v.as_array().ok_or_else(|| {
            FireError::ShapeMismatch(format!(
                "{label} shape must be {expected_rows}x{expected_cols}"
            ))
        })?;
        if cols.len() != expected_cols {
            return Err(FireError::ShapeMismatch(format!(
                "{label} shape must be {expected_rows}x{expected_cols}"
            )));
        }
        let mut r = Vec::with_capacity(expected_cols);
        for c in cols {
            let n = c.as_i64().ok_or_else(|| {
                FireError::ShapeMismatch(format!("{label} entries must be integers"))
            })?;
            if n < 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{label} entries must be non-negative"
                )));
            }
            r.push(n as usize);
        }
        mat.push(r);
    }
    Ok(mat)
}

fn run_inproc_ranks<T, F>(world_size: usize, f: F) -> FireResult<Vec<T>>
where
    T: Send,
    F: Fn(Arc<ProcessGroup>) -> FireResult<T> + Sync,
{
    let pgs = ProcessGroup::init_inproc(world_size)?;
    let f_ref = &f;
    thread::scope(|s| {
        let handles: Vec<_> = pgs
            .into_iter()
            .map(|pg| s.spawn(move || f_ref(pg)))
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h.join().map_err(|_| {
                FireError::BackendError("Distributed worker thread panicked".into())
            })?;
            out.push(res?);
        }
        Ok(out)
    })
}

pub(super) fn eval_lt_dist_moe(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let ws_i = req_i64(payload, "world_size")?;
    if ws_i <= 0 {
        return Err(FireError::InvalidArgument("world_size must be > 0".into()));
    }
    let world_size = ws_i as usize;

    match fn_name {
        "all_to_all" => {
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "all_to_all expects world_size x world_size chunk lists".into(),
                ));
            }
            let mut inputs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                let row = row_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch(
                        "all_to_all expects world_size x world_size chunk lists".into(),
                    )
                })?;
                if row.len() != world_size {
                    return Err(FireError::ShapeMismatch(
                        "all_to_all expects world_size x world_size chunk lists".into(),
                    ));
                }
                let mut parsed_row = Vec::with_capacity(world_size);
                for chunk_v in row {
                    parsed_row.push(parse_f32_vec(chunk_v)?);
                }
                inputs.push(parsed_row);
            }

            let inputs_ref = &inputs;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut in_tensors = Vec::with_capacity(world_size);
                let mut out_tensors = Vec::with_capacity(world_size);
                for (peer, peer_inputs) in inputs_ref.iter().enumerate().take(world_size) {
                    let s_vec = &inputs_ref[rank][peer];
                    in_tensors.push(Tensor::from_f32(s_vec, &[s_vec.len()], device)?);
                    let r_len = peer_inputs[rank].len();
                    out_tensors.push(Tensor::zeros(&[r_len], DType::F32, device)?);
                }
                pg.all_to_all(&mut out_tensors, &in_tensors)?;
                let mut rank_out = Vec::with_capacity(world_size);
                for t in &out_tensors {
                    rank_out.push(canon_tensor_f64(t)?);
                }
                Ok(rank_out)
            })?;
            Ok(json!({ "outputs_per_rank": outputs }))
        }
        "all_to_all_single" => {
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length must equal world_size".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }

            let explicit_splits = payload.get("input_splits").is_some_and(|v| !v.is_null());
            let in_splits: Vec<Vec<usize>> = if explicit_splits {
                parse_usize_matrix(
                    req_field(payload, "input_splits")?,
                    world_size,
                    world_size,
                    "input_splits",
                )?
            } else {
                let mut eq_splits = Vec::with_capacity(world_size);
                for row in &inputs {
                    if !row.len().is_multiple_of(world_size) {
                        return Err(FireError::ShapeMismatch(
                            "Equal all_to_all_single requires length divisible by world_size"
                                .into(),
                        ));
                    }
                    eq_splits.push(vec![row.len() / world_size; world_size]);
                }
                eq_splits
            };

            for (r, row) in inputs.iter().enumerate() {
                if in_splits[r].iter().sum::<usize>() != row.len() {
                    return Err(FireError::ShapeMismatch(format!(
                        "Rank {r} input_splits sum mismatch"
                    )));
                }
            }

            let out_splits: Vec<Vec<usize>> =
                if let Some(os_v) = payload.get("output_splits").filter(|v| !v.is_null()) {
                    let parsed = parse_usize_matrix(os_v, world_size, world_size, "output_splits")?;
                    for dst in 0..world_size {
                        for src in 0..world_size {
                            if parsed[dst][src] != in_splits[src][dst] {
                                return Err(FireError::ShapeMismatch(
                                    "output_splits incompatible with input_splits".into(),
                                ));
                            }
                        }
                    }
                    parsed
                } else {
                    (0..world_size)
                        .map(|dst| (0..world_size).map(|src| in_splits[src][dst]).collect())
                        .collect()
                };

            let inputs_ref = &inputs;
            let in_splits_ref = &in_splits;
            let out_splits_ref = &out_splits;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let in_t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                let out_len: usize = out_splits_ref[rank].iter().sum();
                let mut out_t = Tensor::zeros(&[out_len], DType::F32, device)?;
                let (o_opt, i_opt) = if explicit_splits {
                    (
                        Some(out_splits_ref[rank].as_slice()),
                        Some(in_splits_ref[rank].as_slice()),
                    )
                } else {
                    (None, None)
                };
                pg.all_to_all_single(&mut out_t, &in_t, o_opt, i_opt)?;
                canon_tensor_f64(&out_t)
            })?;
            let output_lengths: Vec<usize> = outputs.iter().map(Vec::len).collect();
            Ok(json!({
                "outputs_per_rank": outputs,
                "output_lengths": output_lengths,
            }))
        }
        "gather" => {
            let dst_i = req_i64(payload, "dst")?;
            if dst_i < 0 || dst_i >= world_size as i64 {
                return Err(FireError::InvalidArgument(format!(
                    "gather dst={dst_i} out of range [0, {world_size})"
                )));
            }
            let dst = dst_i as usize;
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }
            let inputs_ref = &inputs;
            let per_rank = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let in_t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                if rank == dst {
                    let mut glist = Vec::with_capacity(world_size);
                    for peer_in in inputs_ref.iter().take(world_size) {
                        glist.push(Tensor::zeros(&[peer_in.len()], DType::F32, device)?);
                    }
                    pg.gather(&in_t, Some(&mut glist), dst)?;
                    let mut gathered = Vec::with_capacity(world_size);
                    for t in &glist {
                        gathered.push(canon_tensor_f64(t)?);
                    }
                    Ok(Some(gathered))
                } else {
                    pg.gather(&in_t, None, dst)?;
                    Ok(None)
                }
            })?;
            let gathered =
                per_rank.into_iter().nth(dst).flatten().ok_or_else(|| {
                    FireError::BackendError("Missing gathered result on dst".into())
                })?;
            Ok(json!({
                "dst": dst,
                "gathered": gathered,
            }))
        }
        "scatter" => {
            let src_i = req_i64(payload, "src")?;
            if src_i < 0 || src_i >= world_size as i64 {
                return Err(FireError::InvalidArgument(format!(
                    "scatter src={src_i} out of range [0, {world_size})"
                )));
            }
            let src = src_i as usize;
            let slist_arr = req_field(payload, "scatter_list")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("scatter_list must be an array".into()))?;
            if slist_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "scatter_list length mismatch".into(),
                ));
            }
            let mut slist = Vec::with_capacity(world_size);
            for row_v in slist_arr {
                slist.push(parse_f32_vec(row_v)?);
            }
            let slist_ref = &slist;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut out_t = Tensor::zeros(&[slist_ref[rank].len()], DType::F32, device)?;
                if rank == src {
                    let mut src_tensors = Vec::with_capacity(world_size);
                    for row in slist_ref {
                        src_tensors.push(Tensor::from_f32(row, &[row.len()], device)?);
                    }
                    pg.scatter(&mut out_t, Some(&src_tensors), src)?;
                } else {
                    pg.scatter(&mut out_t, None, src)?;
                }
                canon_tensor_f64(&out_t)
            })?;
            Ok(json!({ "outputs_per_rank": outputs }))
        }
        "new_group_all_reduce" => {
            let grp_arr = req_field(payload, "group_ranks")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("group_ranks must be a list".into()))?;
            let mut group_ranks = Vec::with_capacity(grp_arr.len());
            let mut seen = HashSet::with_capacity(grp_arr.len());
            for v in grp_arr {
                let r_i = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("group_ranks must contain ints".into())
                })?;
                if r_i < 0 || r_i >= world_size as i64 || !seen.insert(r_i as usize) {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid group_ranks for world_size={world_size}"
                    )));
                }
                group_ranks.push(r_i as usize);
            }
            if group_ranks.is_empty() {
                return Err(FireError::InvalidArgument(
                    "group_ranks must be non-empty".into(),
                ));
            }
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }
            let first_len = inputs[group_ranks[0]].len();
            if group_ranks.iter().any(|&r| inputs[r].len() != first_len) {
                return Err(FireError::ShapeMismatch(
                    "Group tensors must have identical shapes".into(),
                ));
            }
            let rop_str = opt_str(payload, "reduce_op", "sum")?;
            let dist_op = match rop_str {
                "sum" => DistReduceOp::Sum,
                "avg" => DistReduceOp::Avg,
                "max" => DistReduceOp::Max,
                "min" => DistReduceOp::Min,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown reduce_op '{other}'"
                    )));
                }
            };

            let inputs_ref = &inputs;
            let group_ref = &group_ranks;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                if let Some(sub_pg) = pg.new_group(group_ref)? {
                    fire_distributed::all_reduce(&sub_pg, &t, dist_op, false)?.wait()?;
                }
                canon_tensor_f64(&t)
            })?;
            Ok(json!({
                "group_ranks": group_ranks,
                "outputs_per_rank": outputs,
            }))
        }
        "batch_isend_irecv" => {
            let ops_arr = match payload.get("ops") {
                None | Some(Value::Null) => Vec::new(),
                Some(v) => v
                    .as_array()
                    .ok_or_else(|| {
                        FireError::InvalidArgument("batch_isend_irecv ops must be a list".into())
                    })?
                    .clone(),
            };
            let mut parsed_ops: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(ops_arr.len());
            for op_spec in &ops_arr {
                let src_i = req_i64(op_spec, "src")?;
                let dst_i = req_i64(op_spec, "dst")?;
                if src_i < 0
                    || src_i >= world_size as i64
                    || dst_i < 0
                    || dst_i >= world_size as i64
                    || src_i == dst_i
                {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid p2p op src={src_i}, dst={dst_i} for world_size={world_size}"
                    )));
                }
                let data = parse_f32_vec(req_field(op_spec, "payload")?)?;
                parsed_ops.push((src_i as usize, dst_i as usize, data));
            }

            let ops_ref = &parsed_ops;
            let received = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut p2p_ops = Vec::new();
                let mut recv_bufs = Vec::new();
                for (tag_idx, (src, dst, data)) in ops_ref.iter().enumerate() {
                    let tag = tag_idx as u32;
                    if *src == rank {
                        let send_t = Tensor::from_f32(data, &[data.len()], device)?;
                        p2p_ops.push(P2POp::isend(send_t, *dst).with_tag(tag));
                    } else if *dst == rank {
                        let recv_t = Tensor::zeros(&[data.len()], DType::F32, device)?;
                        p2p_ops.push(P2POp::irecv(recv_t.clone(), *src).with_tag(tag));
                        recv_bufs.push(recv_t);
                    }
                }
                let handles = pg.batch_isend_irecv(&p2p_ops)?;
                for h in handles {
                    h.wait()?;
                }
                let mut rank_recvs = Vec::with_capacity(recv_bufs.len());
                for buf in &recv_bufs {
                    rank_recvs.push(canon_tensor_f64(buf)?);
                }
                Ok(rank_recvs)
            })?;
            Ok(json!({ "received_per_rank": received }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_dist_moe fn '{other}'"
        ))),
    }
}

pub(super) fn eval_lt_profiler_schedule(payload: &Value) -> FireResult<Value> {
    let wait_i = req_i64(payload, "wait")?;
    let warmup_i = req_i64(payload, "warmup")?;
    let active_i = req_i64(payload, "active")?;
    let repeat_i = opt_i64(payload, "repeat", 0)?;
    let skip_first_i = opt_i64(payload, "skip_first", 0)?;
    let num_steps_i = opt_i64(payload, "num_steps", 16)?;

    if wait_i < 0
        || warmup_i < 0
        || active_i <= 0
        || repeat_i < 0
        || skip_first_i < 0
        || num_steps_i <= 0
    {
        return Err(FireError::InvalidArgument(
            "Invalid profiler schedule parameters".into(),
        ));
    }

    let sched = ProfilerSchedule::new(
        wait_i as usize,
        warmup_i as usize,
        active_i as usize,
        repeat_i as usize,
        skip_first_i as usize,
    )?;
    let num_steps = num_steps_i as usize;
    let actions: Vec<&'static str> = (0..num_steps)
        .map(|step| sched.action(step).name())
        .collect();

    Ok(json!({
        "steps": num_steps,
        "actions": actions,
    }))
}

pub(super) fn eval_lt_testing_assert_close(payload: &Value, device: Device) -> FireResult<Value> {
    let actual = make_lt_tensor(req_field(payload, "actual")?, device)?;
    let expected = make_lt_tensor(req_field(payload, "expected")?, device)?;
    let rtol_opt = opt_some_f64(payload, "rtol")?;
    let atol_opt = opt_some_f64(payload, "atol")?;
    let equal_nan = opt_bool(payload, "equal_nan", false)?;
    let check_dtype = opt_bool(payload, "check_dtype", true)?;

    let res = assert_close(
        &actual,
        &expected,
        rtol_opt,
        atol_opt,
        equal_nan,
        check_dtype,
    )?;
    match res.reason {
        None => Ok(json!({ "passed": res.passed, "reason": Value::Null })),
        Some(reason) => Ok(json!({ "passed": res.passed, "reason": reason })),
    }
}

pub(super) fn eval_lt_pin_memory(payload: &Value) -> FireResult<Value> {
    let x = make_lt_tensor(req_field(payload, "x")?, Device::Cpu)?.contiguous()?;
    let orig_pinned = x.is_pinned();
    let pinned = x.pin_memory()?;
    let pinned_flag = pinned.is_pinned();
    let data_eq = pinned.to_bytes()? == x.to_bytes()?;
    Ok(json!({
        "dtype": canon_dtype_name(pinned.dtype()),
        "shape": pinned.dims(),
        "orig_is_pinned": orig_pinned,
        "pinned_is_pinned": pinned_flag,
        "data_equal": data_eq,
        "values": serialize_values(&pinned)?,
    }))
}

pub(super) fn eval_lt_gpu_native_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "conv3d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(
                    make_lt_tensor(v, device)?
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true),
                ),
                _ => None,
            };
            if x.rank() != 5 || w.rank() != 5 {
                return Err(FireError::ShapeMismatch(
                    "conv3d_backward requires 5D x and weight".into(),
                ));
            }
            let stride = parse_usize_tuple::<3>(payload.get("stride"), 1)?;
            let padding = parse_usize_tuple::<3>(payload.get("padding"), 0)?;
            let dilation = parse_usize_tuple::<3>(payload.get("dilation"), 1)?;
            let groups = usize::try_from(opt_i64(payload, "groups", 1)?)
                .map_err(|_| FireError::InvalidArgument("groups must be positive".into()))?;
            let params = Conv3dParams {
                stride,
                padding,
                dilation,
                groups,
            };
            let out = conv3d(&x, &w, b.as_ref(), params)?;
            weighted_loss(&out)?.backward()?;
            let mut res = Map::new();
            res.insert("out_shape".into(), json!(out.dims()));
            res.insert("out_values".into(), json!(canon_tensor_f64(&out)?));
            res.insert(
                "grad_x".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
            );
            res.insert(
                "grad_weight".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&w, "weight")?)?),
            );
            if let Some(ref bv) = b {
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "conv_transpose2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(
                    make_lt_tensor(v, device)?
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true),
                ),
                _ => None,
            };
            if x.rank() != 4 || w.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "conv_transpose2d_backward requires 4D x and weight".into(),
                ));
            }
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let output_padding = parse_usize_tuple::<2>(payload.get("output_padding"), 0)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let groups = usize::try_from(opt_i64(payload, "groups", 1)?)
                .map_err(|_| FireError::InvalidArgument("groups must be positive".into()))?;
            let params = ConvTranspose2dParams {
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            };
            let out = conv_transpose2d(&x, &w, b.as_ref(), params)?;
            weighted_loss(&out)?.backward()?;
            let mut res = Map::new();
            res.insert("out_shape".into(), json!(out.dims()));
            res.insert("out_values".into(), json!(canon_tensor_f64(&out)?));
            res.insert(
                "grad_x".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
            );
            res.insert(
                "grad_weight".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&w, "weight")?)?),
            );
            if let Some(ref bv) = b {
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "unfold_2d" => {
            let bwd = want_backward(payload)?;
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "unfold_2d expects 4D [N, C, H, W] tensor".into(),
                ));
            }
            let ks = parse_usize_tuple::<2>(Some(req_field(payload, "kernel_size")?), 2)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = unfold_im2col(&x, ks, dilation, padding, stride)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "fold_2d" => {
            let bwd = want_backward(payload)?;
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 3 {
                return Err(FireError::ShapeMismatch(
                    "fold_2d expects 3D [N, C*kH*kW, L] tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 4)?;
            let ks = parse_usize_tuple::<2>(Some(req_field(payload, "kernel_size")?), 2)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = fold_col2im(&x, osize, ks, dilation, padding, stride)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "adaptive_avg_pool2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "adaptive_avg_pool2d_backward expects 4D tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 1)?;
            let out = adaptive_avg_pool2d(&x, osize)?;
            weighted_loss(&out)?.backward()?;
            Ok(json!({
                "out_shape": out.dims(),
                "out_values": canon_tensor_f64(&out)?,
                "grad_x": canon_tensor_f64(&require_grad_tensor(&x, "x")?)?,
            }))
        }
        "adaptive_max_pool2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "adaptive_max_pool2d_backward expects 4D tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 1)?;
            let (out, idxs) = adaptive_max_pool2d(&x, osize)?;
            weighted_loss(&out)?.backward()?;
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "out_shape": out.dims(),
                "out_values": canon_tensor_f64(&out)?,
                "indices": idx_vals,
                "grad_x": canon_tensor_f64(&require_grad_tensor(&x, "x")?)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_gpu_native_ops fn '{other}'"
        ))),
    }
}
