//! C-ABI bindings for `fire-distributed` (`inproc` + `tcp`/`gloo` process groups and collectives).

use fire_distributed::collectives::{
    all_gather, all_gather_into_tensor, all_reduce, barrier, barrier_async, broadcast, recv,
    reduce_scatter_tensor, send,
};
use fire_distributed::group::{DistReduceOp, ProcessGroup};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, get_dist_work, get_process_group, get_tensor,
    insert_dist_work, insert_process_group, read_slice, remove_dist_work, remove_process_group,
    write_slice,
};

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

/// Initializes an in-process multi-thread collective fabric for `world_size` ranks and writes
/// one opaque `ProcessGroup` handle per rank into `out_groups[0..world_size]`.
///
/// # Safety
/// `out_groups` must be non-null and valid for writes of `world_size` `u64` handles when
/// `world_size > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_init_inproc(world_size: usize, out_groups: *mut u64) -> i32 {
    catch_status(|| {
        if world_size == 0 {
            return Err(FireError::InvalidArgument(
                "fire_dist_init_inproc requires world_size >= 1".into(),
            ));
        }
        // SAFETY: Caller guarantees `out_groups` is writable for `world_size` elements;
        // `write_slice` rejects null pointers.
        let out_slots = unsafe { write_slice(out_groups, world_size, "out_groups")? };
        let groups = ProcessGroup::init_inproc(world_size)?;
        let mut inserted = Vec::with_capacity(groups.len());
        for (idx, pg) in groups.into_iter().enumerate() {
            match insert_process_group(pg) {
                Ok(h) => {
                    inserted.push(h);
                    out_slots[idx] = h;
                }
                Err(err) => {
                    for prev in inserted {
                        let _ = remove_process_group(prev);
                    }
                    out_slots.fill(0);
                    return Err(err);
                }
            }
        }
        Ok(())
    })
}

/// Initializes an ephemeral local TCP collective fabric (`127.0.0.1:0`) for `world_size` ranks
/// and writes one opaque `ProcessGroup` handle per rank into `out_groups[0..world_size]`.
///
/// # Safety
/// `out_groups` must be non-null and valid for writes of `world_size` `u64` handles when
/// `world_size > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_init_tcp_ephemeral(
    world_size: usize,
    out_groups: *mut u64,
) -> i32 {
    catch_status(|| {
        if world_size == 0 {
            return Err(FireError::InvalidArgument(
                "fire_dist_init_tcp_ephemeral requires world_size >= 1".into(),
            ));
        }
        // SAFETY: Caller guarantees `out_groups` is writable for `world_size` elements;
        // `write_slice` rejects null pointers.
        let out_slots = unsafe { write_slice(out_groups, world_size, "out_groups")? };
        let groups = ProcessGroup::init_tcp_ephemeral(world_size)?;
        let mut inserted = Vec::with_capacity(groups.len());
        for (idx, pg) in groups.into_iter().enumerate() {
            match insert_process_group(pg) {
                Ok(h) => {
                    inserted.push(h);
                    out_slots[idx] = h;
                }
                Err(err) => {
                    for prev in inserted {
                        let _ = remove_process_group(prev);
                    }
                    out_slots.fill(0);
                    return Err(err);
                }
            }
        }
        Ok(())
    })
}

/// Initializes a single rank over TCP sockets via `master_addr:port` rendezvous, returning an
/// opaque `ProcessGroup` handle (`0` on error).
///
/// # Safety
/// `addr_ptr` must be valid for reads of `addr_len` UTF-8 bytes when `addr_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_init_tcp(
    rank: usize,
    world_size: usize,
    addr_ptr: *const u8,
    addr_len: usize,
    port: u16,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `addr_ptr` is readable for `addr_len` bytes;
        // `read_slice` validates non-null when `addr_len > 0`.
        let raw = unsafe { read_slice(addr_ptr, addr_len, "addr_ptr")? };
        let addr = std::str::from_utf8(raw).map_err(|e| {
            FireError::InvalidArgument(format!("Invalid UTF-8 in master_addr: {e}"))
        })?;
        let pg = ProcessGroup::init_tcp(rank, world_size, addr, port)?;
        insert_process_group(pg)
    })
}

/// Returns the zero-based rank of a `ProcessGroup` handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_dist_group_rank(pg: u64) -> i64 {
    catch_i64(|| Ok(get_process_group(pg)?.rank() as i64))
}

/// Returns the world size of a `ProcessGroup` handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_dist_group_world_size(pg: u64) -> i64 {
    catch_i64(|| Ok(get_process_group(pg)?.world_size() as i64))
}

/// Releases a `ProcessGroup` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_dist_group_free(pg: u64) -> i32 {
    catch_status(|| remove_process_group(pg))
}

/// Performs synchronous in-place `all_reduce` on `tensor` across `pg`.
///
/// `reduce_op`: `0=Sum, 1=Avg, 2=Min, 3=Max, 4=Product`.
#[no_mangle]
pub extern "C" fn fire_dist_all_reduce(pg: u64, tensor: u64, reduce_op: i32) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        all_reduce(&group, &t, op, false)?.wait()
    })
}

/// Performs synchronous in-place `broadcast` of `tensor` from `src_rank` across `pg`.
#[no_mangle]
pub extern "C" fn fire_dist_broadcast(pg: u64, tensor: u64, src_rank: usize) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        broadcast(&group, &t, src_rank, false)?.wait()
    })
}

/// Gathers `input` from all ranks into the per-rank output tensor handles `out_tensors_ptr[0..n_out]`.
///
/// # Safety
/// `out_tensors_ptr` must be valid for reads of `n_out` `u64` tensor handles when `n_out > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_all_gather(
    pg: u64,
    out_tensors_ptr: *const u64,
    n_out: usize,
    input: u64,
) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees `out_tensors_ptr` is readable for `n_out` elements;
        // `read_slice` validates non-null when `n_out > 0`.
        let out_ids = unsafe { read_slice(out_tensors_ptr, n_out, "out_tensors_ptr")? };
        let mut outs: Vec<Tensor> = Vec::with_capacity(out_ids.len());
        for &id in out_ids {
            outs.push(get_tensor(id)?);
        }
        let inp = get_tensor(input)?;
        all_gather(&group, &outs, &inp, false)?.wait()
    })
}

/// Gathers `input` from all ranks and writes the concatenated result into `output` in place.
#[no_mangle]
pub extern "C" fn fire_dist_all_gather_into_tensor(pg: u64, output: u64, input: u64) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let out = get_tensor(output)?;
        let inp = get_tensor(input)?;
        all_gather_into_tensor(&group, &out, &inp, false)?.wait()
    })
}

/// Reduces `input` across all ranks using `reduce_op` and scatters this rank's chunk into `output`.
///
/// `reduce_op`: `0=Sum, 1=Avg, 2=Min, 3=Max, 4=Product`.
#[no_mangle]
pub extern "C" fn fire_dist_reduce_scatter_tensor(
    pg: u64,
    output: u64,
    input: u64,
    reduce_op: i32,
) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let out = get_tensor(output)?;
        let inp = get_tensor(input)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        reduce_scatter_tensor(&group, &out, &inp, op, false)?.wait()
    })
}

/// Sends `tensor` point-to-point from `pg.rank()` to `dst`.
#[no_mangle]
pub extern "C" fn fire_dist_send(pg: u64, tensor: u64, dst: usize) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        send(&group, &t, dst)
    })
}

/// Receives a point-to-point tensor from `src` into `tensor` in place.
#[no_mangle]
pub extern "C" fn fire_dist_recv(pg: u64, tensor: u64, src: usize) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        recv(&group, &t, src)
    })
}

/// Synchronizes all ranks in `pg` until every rank reaches the barrier.
#[no_mangle]
pub extern "C" fn fire_dist_barrier(pg: u64) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        barrier(&group)
    })
}

/// Launches an asynchronous `barrier` across `pg`, returning an opaque `WorkHandle` (`0` on error).
#[no_mangle]
pub extern "C" fn fire_dist_barrier_async(pg: u64) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let work = barrier_async(&group)?;
        insert_dist_work(work)
    })
}

/// Launches an asynchronous in-place `all_reduce` on `tensor` across `pg`, returning an opaque
/// `WorkHandle` (`0` on error). Call `fire_dist_work_wait` and `fire_dist_work_free` to finish.
#[no_mangle]
pub extern "C" fn fire_dist_all_reduce_async(pg: u64, tensor: u64, reduce_op: i32) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let work = all_reduce(&group, &t, op, true)?;
        insert_dist_work(work)
    })
}

/// Launches an asynchronous in-place `broadcast` of `tensor` from `src_rank` across `pg`,
/// returning an opaque `WorkHandle` (`0` on error).
#[no_mangle]
pub extern "C" fn fire_dist_broadcast_async(pg: u64, tensor: u64, src_rank: usize) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        let work = broadcast(&group, &t, src_rank, true)?;
        insert_dist_work(work)
    })
}

/// Launches an asynchronous `all_gather` of `input` across `pg` into `out_tensors_ptr[0..n_out]`,
/// returning an opaque `WorkHandle` (`0` on error).
///
/// # Safety
/// `out_tensors_ptr` must be valid for reads of `n_out` `u64` tensor handles when `n_out > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_all_gather_async(
    pg: u64,
    out_tensors_ptr: *const u64,
    n_out: usize,
    input: u64,
) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees `out_tensors_ptr` is readable for `n_out` elements.
        let out_ids = unsafe { read_slice(out_tensors_ptr, n_out, "out_tensors_ptr")? };
        let mut outs: Vec<Tensor> = Vec::with_capacity(out_ids.len());
        for &id in out_ids {
            outs.push(get_tensor(id)?);
        }
        let inp = get_tensor(input)?;
        let work = all_gather(&group, &outs, &inp, true)?;
        insert_dist_work(work)
    })
}

/// Launches an asynchronous `all_gather_into_tensor` across `pg`, returning a `WorkHandle` (`0` on error).
#[no_mangle]
pub extern "C" fn fire_dist_all_gather_into_tensor_async(pg: u64, output: u64, input: u64) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let out = get_tensor(output)?;
        let inp = get_tensor(input)?;
        let work = all_gather_into_tensor(&group, &out, &inp, true)?;
        insert_dist_work(work)
    })
}

/// Launches an asynchronous `reduce_scatter_tensor` across `pg`, returning a `WorkHandle` (`0` on error).
#[no_mangle]
pub extern "C" fn fire_dist_reduce_scatter_tensor_async(
    pg: u64,
    output: u64,
    input: u64,
    reduce_op: i32,
) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let out = get_tensor(output)?;
        let inp = get_tensor(input)?;
        let op = decode_dist_reduce_op(reduce_op)?;
        let work = reduce_scatter_tensor(&group, &out, &inp, op, true)?;
        insert_dist_work(work)
    })
}

/// Blocks until the asynchronous collective represented by `work` finishes, returning `0` on
/// success or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_dist_work_wait(work: u64) -> i32 {
    catch_status(|| get_dist_work(work)?.wait())
}

/// Returns `1` if `work` has completed, `0` if still in flight, or `-1` on invalid handle.
#[no_mangle]
pub extern "C" fn fire_dist_work_is_completed(work: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_dist_work(work)?.is_completed())))
}

/// Releases a `WorkHandle` from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_dist_work_free(work: u64) -> i32 {
    catch_status(|| remove_dist_work(work))
}
