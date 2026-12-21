//! Extended collectives, byte collectives, interleaved/zero-bubble PP plans, and FSDP2.

use std::collections::{HashMap, VecDeque};
use std::os::raw::c_char;
use std::sync::{Arc, Mutex, OnceLock};

use fire_distributed::{
    all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes,
    distribute_tensor, fully_shard, gather_bytes, monitored_barrier, new_subgroups, recv_bytes,
    reduce, reduce_scatter_list, scatter_bytes, send_bytes, split_group, CPUOffloadPolicy,
    DeviceMesh, DistReduceOp, Fsdp2Config, Fsdp2Module, Placement, ScheduleInterleaved1F1B,
    ScheduleInterleavedZeroBubble, ZeroBubbleEvent, ZeroBubbleScheduleTrace,
};
use fire_nn::Module;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, FireError, FireResult};
use serde_json::{json, Value};

use super::{b64_decode, b64_encode, next_w14_id};
use crate::handles::{
    catch_cstring, catch_handle, catch_i64, catch_status, decode_dtype, get_process_group,
    get_tensor, insert_process_group, insert_tensor, read_cstr, read_slice, remove_tensor,
    validate_out_ptr, write_out_scalar, write_out_slice,
};

/// Lightweight parameter-list `Module` wrapper enabling `Fsdp2Module` across the C-ABI boundary.
struct FfiParamModule {
    named_params: Vec<(String, Tensor)>,
}

impl Module for FfiParamModule {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.clone())
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.named_params.iter().map(|(_, t)| t.clone()).collect()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_params.clone()
    }
}

struct Fsdp2HandleEntry {
    module: Fsdp2Module<FfiParamModule>,
    mixed_precision_dtype: Option<DType>,
}

fn fsdp2_table() -> &'static Mutex<HashMap<u64, Arc<Fsdp2HandleEntry>>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Arc<Fsdp2HandleEntry>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_fsdp2(entry: Fsdp2HandleEntry) -> FireResult<u64> {
    let id = next_w14_id();
    let prev = {
        fsdp2_table()
            .lock()
            .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
            .insert(id, Arc::new(entry))
    };
    drop(prev);
    Ok(id)
}

fn get_fsdp2(id: u64) -> FireResult<Arc<Fsdp2HandleEntry>> {
    if id == 0 {
        return Err(FireError::InvalidArgument(
            "Null Fsdp2Module handle (0)".into(),
        ));
    }
    // Clone the Arc and drop the registry mutex immediately so cross-rank collectives
    // (`unshard`, `post_backward_reduce_scatter`) never deadlock across rank threads.
    fsdp2_table()
        .lock()
        .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
        .get(&id)
        .cloned()
        .ok_or_else(|| FireError::InvalidArgument(format!("Unknown Fsdp2Module handle {id}")))
}

fn remove_fsdp2(id: u64) -> FireResult<()> {
    if id == 0 {
        return Ok(());
    }
    let removed = {
        fsdp2_table()
            .lock()
            .map_err(|_| FireError::BackendError("Poisoned Wave 14 FSDP2 registry lock".into()))?
            .remove(&id)
    };
    drop(removed);
    Ok(())
}

fn decode_dist_reduce_op(code: i32) -> FireResult<DistReduceOp> {
    match code {
        0 => Ok(DistReduceOp::Sum),
        1 => Ok(DistReduceOp::Avg),
        2 => Ok(DistReduceOp::Min),
        3 => Ok(DistReduceOp::Max),
        4 => Ok(DistReduceOp::Product),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown distributed reduce_op code {code} (expected 0=Sum, 1=Avg, 2=Min, 3=Max, 4=Product)"
        ))),
    }
}

/// Inserts every tensor into the global FFI tensor registry atomically, rolling back all inserted
/// handles if any insertion fails.
fn insert_tensors_atomic(tensors: Vec<Tensor>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(tensors.len());
    for t in tensors {
        match insert_tensor(t) {
            Ok(h) => handles.push(h),
            Err(err) => {
                for prev in handles {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    }
    Ok(handles)
}

/// Inserts optional tensors (`None` -> `0`) atomically, rolling back all non-zero handles on error.
fn insert_opt_tensors_atomic(tensors: Vec<Option<Tensor>>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(tensors.len());
    for opt_t in tensors {
        match opt_t {
            Some(t) => match insert_tensor(t) {
                Ok(h) => handles.push(h),
                Err(err) => {
                    for prev in handles {
                        if prev != 0 {
                            let _ = remove_tensor(prev);
                        }
                    }
                    return Err(err);
                }
            },
            None => handles.push(0),
        }
    }
    Ok(handles)
}

fn parse_scatter_items_json(raw: &str) -> FireResult<Option<Vec<Vec<u8>>>> {
    let val: Value = serde_json::from_str(raw).map_err(|e| {
        FireError::InvalidArgument(format!(
            "fire_w14_dist_scatter_bytes_json: invalid items_json: {e}"
        ))
    })?;
    if val.is_null() {
        return Ok(None);
    }
    let arr = if let Some(a) = val.as_array() {
        a
    } else if let Some(obj) = val.as_object() {
        let Some(field) = obj.get("items_b64") else {
            return Err(FireError::InvalidArgument(
                "fire_w14_dist_scatter_bytes_json: JSON object must contain 'items_b64'".into(),
            ));
        };
        if field.is_null() {
            return Ok(None);
        }
        field.as_array().ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_dist_scatter_bytes_json: 'items_b64' must be a JSON array or null".into(),
            )
        })?
    } else {
        return Err(FireError::InvalidArgument(
            "fire_w14_dist_scatter_bytes_json: expected JSON array, object with 'items_b64', or null"
                .into(),
        ));
    };

    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let s = item.as_str().ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "fire_w14_dist_scatter_bytes_json: item[{idx}] must be a base64 string"
            ))
        })?;
        out.push(b64_decode(s)?);
    }
    Ok(Some(out))
}

/// Executes single-destination `reduce` across `pg_id` with `reduce_op` (`0=Sum, 1=Avg, 2=Min,
/// 3=Max, 4=Product`), returning a new tensor handle (`0` on error) containing the reduced result
/// on rank `dst` and an unmodified copy of `tensor_id` on non-destination ranks.
#[no_mangle]
pub extern "C" fn fire_w14_dist_reduce(
    pg_id: u64,
    tensor_id: u64,
    dst: usize,
    reduce_op: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let inp = get_tensor(tensor_id)?;
        let out = no_grad(|| inp.clone_tensor())?;
        let _ = reduce(&pg, &out, dst, op, false)?;
        insert_tensor(out)
    })
}

/// Executes coalesced `all_reduce_coalesced` across `pg_id` on `tensor_ids_ptr[0..count]` with
/// `reduce_op`, writing `count` newly owned reduced tensor handles into `out_ids_ptr[0..count]`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// - `tensor_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_reduce_coalesced(
    pg_id: u64,
    tensor_ids_ptr: *const u64,
    count: usize,
    reduce_op: i32,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_ids_ptr, count, "out_ids_ptr")?;
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let cloned = {
            // SAFETY: Caller guarantees `tensor_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(tensor_ids_ptr, count, "tensor_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                let t = get_tensor(id)?;
                list.push(no_grad(|| t.clone_tensor())?);
            }
            list
        };
        let _ = all_reduce_coalesced(&pg, &cloned, op, false)?;
        let handles = insert_tensors_atomic(cloned)?;
        // SAFETY: `out_ids_ptr` was validated for `count == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Executes coalesced `all_gather_coalesced` across `pg_id` on `tensor_ids_ptr[0..count]`, writing
/// `world_size * count` newly owned tensor handles into `out_ids_ptr` in rank-major order
/// (`out_ids_ptr[rank * count + tensor_idx]`). Returns `0` on success or `-1` on error.
///
/// # Safety
/// - `tensor_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `world_size * count` `u64` handles when non-zero.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_gather_coalesced(
    pg_id: u64,
    tensor_ids_ptr: *const u64,
    count: usize,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        let ws = pg.world_size();
        let total = ws.checked_mul(count).ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_dist_all_gather_coalesced: world_size * count overflow".into(),
            )
        })?;
        validate_out_ptr(out_ids_ptr, total, "out_ids_ptr")?;

        let inputs = {
            // SAFETY: Caller guarantees `tensor_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(tensor_ids_ptr, count, "tensor_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                list.push(get_tensor(id)?);
            }
            list
        };

        let mut output_lists: Vec<Vec<Tensor>> = Vec::with_capacity(ws);
        for _ in 0..ws {
            let mut row = Vec::with_capacity(inputs.len());
            for t in &inputs {
                row.push(Tensor::zeros(t.dims(), t.dtype(), t.device())?);
            }
            output_lists.push(row);
        }

        let _ = all_gather_coalesced(&pg, &output_lists, &inputs, false)?;
        let flat: Vec<Tensor> = output_lists.into_iter().flatten().collect();
        let handles = insert_tensors_atomic(flat)?;
        // SAFETY: `out_ids_ptr` was validated for `total == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Executes list-based `reduce_scatter_list` across `pg_id` over `input_ids_ptr[0..count]`
/// (`count == world_size`) with `reduce_op`, returning a new tensor handle containing this rank's
/// reduced slice (`0` on error).
///
/// # Safety
/// `input_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_reduce_scatter_list(
    pg_id: u64,
    input_ids_ptr: *const u64,
    count: usize,
    reduce_op: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        // SAFETY: Caller guarantees `input_ids_ptr` is readable for `count` handles.
        let ids = unsafe { read_slice(input_ids_ptr, count, "input_ids_ptr")? };
        if ids.len() != pg.world_size() {
            return Err(FireError::ShapeMismatch(format!(
                "fire_w14_dist_reduce_scatter_list: input count {} does not match world_size {}",
                ids.len(),
                pg.world_size()
            )));
        }
        let mut inputs = Vec::with_capacity(ids.len());
        for &id in ids {
            inputs.push(get_tensor(id)?);
        }
        let my_ref = &inputs[pg.rank()];
        let output = Tensor::zeros(my_ref.dims(), my_ref.dtype(), my_ref.device())?;
        let _ = reduce_scatter_list(&pg, &output, &inputs, op, false)?;
        insert_tensor(output)
    })
}

/// Executes `monitored_barrier` across `pg_id` with explicit timeout `timeout_ms` (`0` on success,
/// `-1` on timeout or error).
#[no_mangle]
pub extern "C" fn fire_w14_dist_monitored_barrier(pg_id: u64, timeout_ms: u64) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        monitored_barrier(&pg, timeout_ms)
    })
}

/// Collectives-based `split_group` (`MPI_Comm_split` / `torch.distributed.split_group`).
///
/// - When `has_color != 0`: participates in the subgroup sharing `color` ordered ascending by
///   `(key, parent_rank)`, writes `1` into `*out_in_group` (when non-null), and returns the new
///   `ProcessGroup` handle (`> 0`, freed with `fire_dist_group_free`).
/// - When `has_color == 0`: excludes this rank from all subgroups, writes `0` into `*out_in_group`
///   (when non-null), and returns `0` with no error (`fire_last_error` is empty).
/// - On error: sets `fire_last_error` and returns `0`.
///
/// # Safety
/// When non-null, `out_in_group` must be aligned and writable for one `i32`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_split_group(
    pg_id: u64,
    has_color: i32,
    color: i64,
    key: i64,
    out_in_group: *mut i32,
) -> u64 {
    catch_handle(|| {
        if !out_in_group.is_null() {
            validate_out_ptr(out_in_group, 1, "out_in_group")?;
        }
        let pg = get_process_group(pg_id)?;
        let color_opt = (has_color != 0).then_some(color);
        match split_group(&pg, color_opt, key)? {
            Some(sub_pg) => {
                let handle = insert_process_group(Arc::new(sub_pg))?;
                if !out_in_group.is_null() {
                    // SAFETY: `out_in_group` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_in_group, 1) };
                }
                Ok(handle)
            }
            None => {
                if !out_in_group.is_null() {
                    // SAFETY: `out_in_group` was validated non-null and aligned above.
                    unsafe { write_out_scalar(out_in_group, 0) };
                }
                Ok(0)
            }
        }
    })
}

/// Partitions `pg_id` into contiguous subgroups of `group_size` ranks and returns a new
/// `ProcessGroup` handle containing this rank (`0` on error; free with `fire_dist_group_free`).
#[no_mangle]
pub extern "C" fn fire_w14_dist_new_subgroups(pg_id: u64, group_size: usize) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let sub_pg = new_subgroups(&pg, group_size)?;
        insert_process_group(Arc::new(sub_pg))
    })
}

/// Broadcasts variable-length raw bytes `payload_ptr[0..payload_len]` from `src` across `pg_id`,
/// returning a heap-allocated JSON string `{"bytes_b64":"..."}` (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_broadcast_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    src: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let received = broadcast_bytes(&pg, payload, src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

/// All-gathers variable-length raw bytes `payload_ptr[0..payload_len]` from every rank in `pg_id`,
/// returning JSON `{"items_b64":["...", ...]}` (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_all_gather_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let gathered = all_gather_bytes(&pg, payload)?;
        let encoded: Vec<String> = gathered.iter().map(|b| b64_encode(b)).collect();
        Ok(json!({ "items_b64": encoded }).to_string())
    })
}

/// Gathers variable-length raw bytes `payload_ptr[0..payload_len]` onto rank `dst`, returning JSON
/// `{"items_b64":["...", ...]}` on `dst` or `{"items_b64":null}` on non-destination ranks
/// (free with `fire_string_free`).
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_gather_bytes_json(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    dst: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        let maybe_gathered = gather_bytes(&pg, payload, dst)?;
        let items =
            maybe_gathered.map(|list| list.iter().map(|b| b64_encode(b)).collect::<Vec<String>>());
        Ok(json!({ "items_b64": items }).to_string())
    })
}

/// Scatters variable-length raw byte payloads from `src` across `pg_id`, returning JSON
/// `{"bytes_b64":"..."}` (free with `fire_string_free`).
///
/// `items_json_ptr` may be null on non-source ranks; on `src`, it must be a JSON array of base64
/// strings `["...", ...]` or an object `{"items_b64":["...", ...]}` of length `world_size`.
///
/// # Safety
/// When non-null, `items_json_ptr` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_scatter_bytes_json(
    pg_id: u64,
    items_json_ptr: *const c_char,
    src: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        let scatter_list = if items_json_ptr.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `items_json_ptr` is a valid NUL-terminated UTF-8 C string.
            let raw = unsafe { read_cstr(items_json_ptr, "items_json_ptr")? };
            parse_scatter_items_json(raw)?
        };
        let received = scatter_bytes(&pg, scatter_list.as_deref(), src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

/// Sends variable-length raw bytes `payload_ptr[0..payload_len]` point-to-point to rank `dst`
/// (`_tag` is reserved for protocol compatibility). Returns `0` on success or `-1` on error.
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes when `payload_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_dist_send_bytes(
    pg_id: u64,
    payload_ptr: *const u8,
    payload_len: usize,
    dst: usize,
    _tag: u32,
) -> i32 {
    catch_status(|| {
        let pg = get_process_group(pg_id)?;
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes when non-zero.
        let payload = unsafe { read_slice(payload_ptr, payload_len, "payload_ptr")? };
        send_bytes(&pg, payload, dst)
    })
}

/// Receives a variable-length raw byte payload point-to-point from rank `src` (`_tag` is reserved
/// for protocol compatibility), returning JSON `{"bytes_b64":"..."}` (free with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_dist_recv_bytes_json(pg_id: u64, src: usize, _tag: u32) -> *mut c_char {
    catch_cstring(|| {
        let pg = get_process_group(pg_id)?;
        let received = recv_bytes(&pg, src)?;
        Ok(json!({ "bytes_b64": b64_encode(&received) }).to_string())
    })
}

struct InterleavedRankPlan {
    fwd_order: Vec<(usize, usize)>,
    bwd_order: Vec<(usize, usize)>,
    num_warmup: usize,
}

fn build_interleaved_rank_orders(
    num_ranks: usize,
    stages_per_rank: usize,
    rank: usize,
    num_microbatches: usize,
) -> FireResult<InterleavedRankPlan> {
    let total_steps = num_microbatches
        .checked_mul(stages_per_rank)
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: num_microbatches * stages_per_rank overflow"
                    .into(),
            )
        })?;
    let mut fwd_order = Vec::with_capacity(total_steps);
    let mut bwd_order = Vec::with_capacity(total_steps);

    let group_size = num_ranks.max(1);
    let mut mb_start = 0usize;
    while mb_start < num_microbatches {
        let mb_end = (mb_start + group_size).min(num_microbatches);
        for v in 0..stages_per_rank {
            for mb in mb_start..mb_end {
                fwd_order.push((mb, v));
            }
        }
        for v in (0..stages_per_rank).rev() {
            for mb in mb_start..mb_end {
                bwd_order.push((mb, v));
            }
        }
        mb_start = mb_end;
    }

    let first_group_size = num_microbatches.min(group_size);
    let raw_warmup = (stages_per_rank - 1)
        .checked_mul(first_group_size)
        .and_then(|x| x.checked_add(num_ranks - 1 - rank))
        .ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: warmup depth overflow".into(),
            )
        })?;
    let num_warmup = raw_warmup.min(total_steps);
    Ok(InterleavedRankPlan {
        fwd_order,
        bwd_order,
        num_warmup,
    })
}

/// Computes deterministic per-rank interleaved pipeline schedule metadata and zero-bubble trace
/// statistics as a heap-allocated JSON string (free with `fire_string_free`).
///
/// `kind`: `0=Interleaved1F1B`, `1=InterleavedZeroBubble`.
#[no_mangle]
pub extern "C" fn fire_w14_pp_schedule_plan_json(
    kind: i32,
    num_ranks: usize,
    stages_per_rank: usize,
    num_microbatches: usize,
) -> *mut c_char {
    catch_cstring(|| {
        if num_ranks == 0 {
            return Err(FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json requires num_ranks >= 1".into(),
            ));
        }
        if stages_per_rank == 0 {
            return Err(FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json requires stages_per_rank >= 1".into(),
            ));
        }
        let kind_name = match kind {
            0 => {
                let _ = ScheduleInterleaved1F1B::new(num_microbatches)?;
                "Interleaved1F1B"
            }
            1 => {
                let _ = ScheduleInterleavedZeroBubble::new(num_microbatches)?;
                "InterleavedZeroBubble"
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_pp_schedule_plan_json: unknown kind {kind} (expected 0=Interleaved1F1B, 1=InterleavedZeroBubble)"
                )));
            }
        };
        let total_stages = num_ranks.checked_mul(stages_per_rank).ok_or_else(|| {
            FireError::InvalidArgument(
                "fire_w14_pp_schedule_plan_json: total_stages overflow".into(),
            )
        })?;

        let mut rank_entries = Vec::with_capacity(num_ranks);
        let mut all_b_before_w_valid = true;
        let mut any_deferred_weights = false;
        let mut total_forward = 0usize;
        let mut total_backward_input = 0usize;
        let mut total_backward_weight = 0usize;

        for rank in 0..num_ranks {
            let stage_indices: Vec<usize> =
                (0..stages_per_rank).map(|v| rank + v * num_ranks).collect();
            let InterleavedRankPlan {
                fwd_order,
                bwd_order,
                num_warmup,
            } = build_interleaved_rank_orders(num_ranks, stages_per_rank, rank, num_microbatches)?;
            let total_steps = fwd_order.len();
            let num_steady = total_steps - num_warmup;
            let num_cooldown = bwd_order.len() - num_steady;

            if kind == 0 {
                let mut events = Vec::with_capacity(total_steps * 2);
                for &(mb, v) in &fwd_order[..num_warmup] {
                    events.push(json!({ "op": "F", "mb": mb, "stage": stage_indices[v] }));
                }
                for i in 0..num_steady {
                    let (f_mb, f_v) = fwd_order[num_warmup + i];
                    events.push(json!({ "op": "F", "mb": f_mb, "stage": stage_indices[f_v] }));
                    let (b_mb, b_v) = bwd_order[i];
                    events.push(json!({ "op": "B", "mb": b_mb, "stage": stage_indices[b_v] }));
                }
                for &(b_mb, b_v) in &bwd_order[num_steady..] {
                    events.push(json!({ "op": "B", "mb": b_mb, "stage": stage_indices[b_v] }));
                }
                total_forward += total_steps;
                total_backward_input += total_steps;
                rank_entries.push(json!({
                    "rank": rank,
                    "stage_indices": stage_indices,
                    "num_warmup": num_warmup,
                    "num_steady": num_steady,
                    "num_cooldown": num_cooldown,
                    "total_events": events.len(),
                    "count_forward": total_steps,
                    "count_backward_input": total_steps,
                    "count_backward_weight": 0,
                    "b_before_w_valid": true,
                    "has_deferred_weights": false,
                    "events": events,
                }));
            } else {
                // Exact event trace mirroring `ScheduleInterleavedZeroBubble::step`.
                let w_reserve = num_warmup.max(1);
                let mut w_queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(w_reserve + 2);
                let mut trace = ZeroBubbleScheduleTrace::new();

                for &(mb, v) in &fwd_order[..num_warmup] {
                    trace.events.push(ZeroBubbleEvent::Forward {
                        mb,
                        stage: stage_indices[v],
                    });
                }

                let mut last_bwd_v: Option<usize> = None;
                for i in 0..num_steady {
                    let (f_mb, f_v) = fwd_order[num_warmup + i];
                    trace.events.push(ZeroBubbleEvent::Forward {
                        mb: f_mb,
                        stage: stage_indices[f_v],
                    });
                    let (b_mb, b_v) = bwd_order[i];
                    let b_stage = stage_indices[b_v];
                    trace.events.push(ZeroBubbleEvent::BackwardInput {
                        mb: b_mb,
                        stage: b_stage,
                    });
                    w_queue.push_back((b_mb, b_stage));
                    last_bwd_v = Some(b_v);

                    if w_queue.len() > w_reserve {
                        if let Some((w_mb, w_stage)) = w_queue.pop_front() {
                            trace.events.push(ZeroBubbleEvent::BackwardWeight {
                                mb: w_mb,
                                stage: w_stage,
                            });
                        }
                    }
                }

                for &(b_mb, b_v) in &bwd_order[num_steady..] {
                    if let Some(prev_v) = last_bwd_v {
                        if prev_v != b_v {
                            if let Some((w_mb, w_stage)) = w_queue.pop_front() {
                                trace.events.push(ZeroBubbleEvent::BackwardWeight {
                                    mb: w_mb,
                                    stage: w_stage,
                                });
                            }
                        }
                    }
                    let b_stage = stage_indices[b_v];
                    trace.events.push(ZeroBubbleEvent::BackwardInput {
                        mb: b_mb,
                        stage: b_stage,
                    });
                    w_queue.push_back((b_mb, b_stage));
                    last_bwd_v = Some(b_v);
                }

                while let Some((w_mb, w_stage)) = w_queue.pop_front() {
                    trace.events.push(ZeroBubbleEvent::BackwardWeight {
                        mb: w_mb,
                        stage: w_stage,
                    });
                }

                let count_f = trace.count_forward();
                let count_b = trace.count_backward_input();
                let count_w = trace.count_backward_weight();
                let valid_bw = trace.verify_b_before_w();
                let deferred_w = trace.has_deferred_weights();
                all_b_before_w_valid &= valid_bw;
                any_deferred_weights |= deferred_w;
                total_forward += count_f;
                total_backward_input += count_b;
                total_backward_weight += count_w;

                let events_json: Vec<Value> = trace
                    .events()
                    .iter()
                    .map(|ev| match *ev {
                        ZeroBubbleEvent::Forward { mb, stage } => {
                            json!({ "op": "F", "mb": mb, "stage": stage })
                        }
                        ZeroBubbleEvent::BackwardInput { mb, stage } => {
                            json!({ "op": "B", "mb": mb, "stage": stage })
                        }
                        ZeroBubbleEvent::BackwardWeight { mb, stage } => {
                            json!({ "op": "W", "mb": mb, "stage": stage })
                        }
                    })
                    .collect();

                rank_entries.push(json!({
                    "rank": rank,
                    "stage_indices": stage_indices,
                    "num_warmup": num_warmup,
                    "num_steady": num_steady,
                    "num_cooldown": num_cooldown,
                    "total_events": trace.len(),
                    "count_forward": count_f,
                    "count_backward_input": count_b,
                    "count_backward_weight": count_w,
                    "b_before_w_valid": valid_bw,
                    "has_deferred_weights": deferred_w,
                    "events": events_json,
                }));
            }
        }

        Ok(json!({
            "kind": kind_name,
            "num_ranks": num_ranks,
            "stages_per_rank": stages_per_rank,
            "total_stages": total_stages,
            "num_microbatches": num_microbatches,
            "all_b_before_w_valid": all_b_before_w_valid,
            "any_deferred_weights": any_deferred_weights,
            "total_forward": total_forward,
            "total_backward_input": total_backward_input,
            "total_backward_weight": total_backward_weight,
            "ranks": rank_entries,
        })
        .to_string())
    })
}

/// Creates a per-parameter sharded [`Fsdp2Module`] handle wrapping `param_ids_ptr[0..count]` over
/// `pg_id` with optional host-RAM CPU offloading (`offload_to_cpu != 0`, `pin_memory != 0`) and
/// optional mixed-precision unshard cast dtype (`mixed_precision_dtype < 0` disables casting).
///
/// # Safety
/// `param_ids_ptr` must be readable for `count` `u64` tensor handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_new(
    pg_id: u64,
    param_ids_ptr: *const u64,
    count: usize,
    offload_to_cpu: i32,
    pin_memory: i32,
    mixed_precision_dtype: i32,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let mp_dtype = if mixed_precision_dtype < 0 {
            None
        } else {
            let dt = decode_dtype(mixed_precision_dtype)?;
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "fire_w14_fsdp2_new: mixed_precision_dtype must be floating-point, got {dt}"
                )));
            }
            Some(dt)
        };
        // SAFETY: Caller guarantees `param_ids_ptr` is readable for `count` handles.
        let ids = unsafe { read_slice(param_ids_ptr, count, "param_ids_ptr")? };
        let mut named_params = Vec::with_capacity(ids.len());
        for (idx, &id) in ids.iter().enumerate() {
            named_params.push((format!("param_{idx}"), get_tensor(id)?));
        }

        let offload_policy = if offload_to_cpu != 0 {
            Some(CPUOffloadPolicy {
                pin_memory: pin_memory != 0,
            })
        } else {
            None
        };
        let cfg = Fsdp2Config {
            offload_policy,
            reshard_after_forward: true,
        };
        let module = fully_shard(FfiParamModule { named_params }, pg, cfg)?;
        insert_fsdp2(Fsdp2HandleEntry {
            module,
            mixed_precision_dtype: mp_dtype,
        })
    })
}

/// Unshards all parameters managed by `fsdp_id`, writing newly owned materialized tensor handles
/// into `out_ids_ptr[0..capacity]` and returning the parameter count (or `-1` on error).
///
/// # Safety
/// `out_ids_ptr` must be aligned and writable for `capacity` `u64` handles when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_unshard_all(
    fsdp_id: u64,
    out_ids_ptr: *mut u64,
    capacity: usize,
) -> i64 {
    catch_i64(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let num_shards = entry.module.shards().len();
        if num_shards > capacity {
            return Err(FireError::InvalidArgument(format!(
                "fire_w14_fsdp2_unshard_all: capacity ({capacity}) < shard count ({num_shards})"
            )));
        }
        validate_out_ptr(out_ids_ptr, num_shards, "out_ids_ptr")?;
        let unsharded = entry.module.unshard()?;
        let final_tensors = match entry.mixed_precision_dtype {
            Some(dt) => {
                let mut cast_list = Vec::with_capacity(unsharded.len());
                for t in unsharded {
                    if t.dtype() == dt {
                        cast_list.push(t);
                    } else {
                        let req = t.requires_grad();
                        let casted = no_grad(|| t.to_dtype(dt))?;
                        cast_list.push(if req {
                            casted.with_requires_grad(true)
                        } else {
                            casted
                        });
                    }
                }
                cast_list
            }
            None => unsharded,
        };
        let handles = insert_tensors_atomic(final_tensors)?;
        // SAFETY: `out_ids_ptr` was validated for `num_shards == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        i64::try_from(handles.len()).map_err(|_| {
            FireError::InvalidArgument("fire_w14_fsdp2_unshard_all: count overflows i64".into())
        })
    })
}

/// Releases all compute-device full parameter copies in `fsdp_id` back to zero-byte `Device::Meta`.
#[no_mangle]
pub extern "C" fn fire_w14_fsdp2_reshard_all(fsdp_id: u64) -> i32 {
    catch_status(|| {
        let entry = get_fsdp2(fsdp_id)?;
        entry.module.reshard()
    })
}

/// Attaches `grad_ids_ptr[0..count]` (`0` = `None` grad) to each parameter shard in `fsdp_id`,
/// runs `post_backward_reduce_scatter`, and writes each rank's resulting local reduced gradient
/// shard handles (`0` where gradient is `None`) into `out_ids_ptr[0..count]`.
///
/// # Safety
/// - `grad_ids_ptr` must be readable for `count` `u64` handles when `count > 0`.
/// - `out_ids_ptr` must be aligned and writable for `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_reduce_scatter_grads(
    fsdp_id: u64,
    grad_ids_ptr: *const u64,
    count: usize,
    out_ids_ptr: *mut u64,
) -> i32 {
    catch_status(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let shards = entry.module.shards();
        if count != shards.len() {
            return Err(FireError::ShapeMismatch(format!(
                "fire_w14_fsdp2_reduce_scatter_grads: grad count ({count}) != shard count ({})",
                shards.len()
            )));
        }
        validate_out_ptr(out_ids_ptr, count, "out_ids_ptr")?;

        let resolved_grads = {
            // SAFETY: Caller guarantees `grad_ids_ptr` is readable for `count` handles.
            let ids = unsafe { read_slice(grad_ids_ptr, count, "grad_ids_ptr")? };
            let mut list = Vec::with_capacity(ids.len());
            for &id in ids {
                if id == 0 {
                    list.push(None);
                } else {
                    list.push(Some(get_tensor(id)?));
                }
            }
            list
        };

        for (shard, opt_g) in shards.iter().zip(resolved_grads) {
            shard.param().set_grad(opt_g);
        }
        entry.module.post_backward_reduce_scatter()?;

        let grad_shards = entry.module.sharded_grads();
        let handles = insert_opt_tensors_atomic(grad_shards)?;
        // SAFETY: `out_ids_ptr` was validated for `count == handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        Ok(())
    })
}

/// Writes handles for this rank's persistent local flat parameter shards (`[shard_len]` each) into
/// `out_ids_ptr[0..capacity]`, returning the shard count (or `-1` on error).
///
/// # Safety
/// `out_ids_ptr` must be aligned and writable for `capacity` `u64` handles when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fsdp2_local_shards(
    fsdp_id: u64,
    out_ids_ptr: *mut u64,
    capacity: usize,
) -> i64 {
    catch_i64(|| {
        let entry = get_fsdp2(fsdp_id)?;
        let shards = entry.module.sharded_params();
        if shards.len() > capacity {
            return Err(FireError::InvalidArgument(format!(
                "fire_w14_fsdp2_local_shards: capacity ({capacity}) < shard count ({})",
                shards.len()
            )));
        }
        validate_out_ptr(out_ids_ptr, shards.len(), "out_ids_ptr")?;
        let handles = insert_tensors_atomic(shards)?;
        // SAFETY: `out_ids_ptr` was validated for `handles.len()` `u64` elements above.
        unsafe { write_out_slice(out_ids_ptr, &handles) };
        i64::try_from(handles.len()).map_err(|_| {
            FireError::InvalidArgument("fire_w14_fsdp2_local_shards: count overflows i64".into())
        })
    })
}

/// Releases an [`Fsdp2Module`] handle from the Wave 14 FFI registry.
#[no_mangle]
pub extern "C" fn fire_w14_fsdp2_free(fsdp_id: u64) -> i32 {
    catch_status(|| remove_fsdp2(fsdp_id))
}

/// Distributes `tensor_id` across a 1D [`DeviceMesh`] built from `pg_id` according to
/// `placement_kind` (`0=Replicate`, `1=Shard(shard_dim)`), returning this rank's local tensor
/// handle (`0` on error).
#[no_mangle]
pub extern "C" fn fire_w14_distribute_tensor(
    pg_id: u64,
    tensor_id: u64,
    placement_kind: i32,
    shard_dim: usize,
) -> u64 {
    catch_handle(|| {
        let pg = get_process_group(pg_id)?;
        let tensor = get_tensor(tensor_id)?;
        let placement = match placement_kind {
            0 => Placement::Replicate,
            1 => Placement::Shard(shard_dim),
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_distribute_tensor: unknown placement_kind {placement_kind} (expected 0=Replicate, 1=Shard)"
                )));
            }
        };
        let mesh = DeviceMesh::new_1d(pg);
        let dt = distribute_tensor(&tensor, &mesh, &[placement])?;
        insert_tensor(dt.into_local())
    })
}
