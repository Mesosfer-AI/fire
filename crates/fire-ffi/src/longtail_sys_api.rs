//! Wave 13 C-ABI entrypoints for extended data samplers (`DistributedSampler`,
//! `WeightedRandomSampler`), distributed subgroups & MoE collectives (`new_group`, `global_ranks`,
//! `all_to_all`, `all_to_all_single`, `gather`, `scatter`, `batch_isend_irecv`), unified CUDA/ROCm
//! async GPU runtime (streams, events, graphs), and cuSOLVER/rocSOLVER availability probing.

use std::sync::Arc;

use fire_backend::cuda::cusolver::cusolver_status;
use fire_backend::rocm::rocsolver::rocsolver_status;
use fire_backend::{
    current_cuda_stream, current_rocm_stream, set_current_cuda_stream, set_current_rocm_stream,
    CudaEvent, CudaGraph, CudaStream, HipGraph, RocmEvent, RocmStream,
};
use fire_data::{DistributedSampler, Sampler, WeightedRandomSampler};
use fire_distributed::group::WorkHandle;
use fire_distributed::{P2POp, P2POpKind};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_isize, catch_status, free_dist_sampler,
    free_gpu_event, free_gpu_graph, free_gpu_stream, free_weighted_sampler, get_gpu_event,
    get_gpu_graph, get_gpu_stream, get_process_group, get_tensor, insert_dist_sampler,
    insert_dist_work_arc, insert_gpu_event, insert_gpu_graph, insert_gpu_stream,
    insert_process_group, insert_weighted_sampler, read_slice, remove_dist_work, validate_out_ptr,
    with_dist_sampler, with_dist_sampler_mut, with_weighted_sampler_mut, write_out_scalar,
    write_out_slice, GpuEventHandle, GpuGraphHandle, GpuStreamHandle,
};

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuBackendKind {
    Cuda,
    Rocm,
}

fn decode_gpu_backend(backend_code: i32) -> FireResult<GpuBackendKind> {
    match backend_code {
        0 => Ok(GpuBackendKind::Cuda),
        1 => Ok(GpuBackendKind::Rocm),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown GPU backend code {backend_code} (expected 0=cuda, 1=rocm)"
        ))),
    }
}

fn resolve_tensors(handles: &[u64]) -> FireResult<Vec<Tensor>> {
    let mut out = Vec::with_capacity(handles.len());
    for &h in handles {
        out.push(get_tensor(h)?);
    }
    Ok(out)
}

fn validate_work_out_ptr(async_op: i32, out_work: *mut u64) -> FireResult<()> {
    if async_op != 0 || !out_work.is_null() {
        validate_out_ptr(out_work, 1, "out_work")?;
    }
    Ok(())
}

fn insert_work_vec_atomic(works: Vec<Arc<WorkHandle>>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(works.len());
    for w in works {
        match insert_dist_work_arc(w) {
            Ok(h) => handles.push(h),
            Err(err) => {
                for prev in handles {
                    let _ = remove_dist_work(prev);
                }
                return Err(err);
            }
        }
    }
    Ok(handles)
}

unsafe fn copy_usize_out(
    vals: &[usize],
    out: *mut usize,
    cap: usize,
    out_name: &str,
    label: &str,
) -> FireResult<isize> {
    if vals.len() > cap {
        return Err(FireError::InvalidArgument(format!(
            "{label}: output buffer cap {cap} too small for {} elements",
            vals.len()
        )));
    }
    let n = isize::try_from(vals.len()).map_err(|_| {
        FireError::InvalidArgument(format!("{label}: element count overflows isize"))
    })?;
    validate_out_ptr(out, vals.len(), out_name)?;
    // SAFETY: Caller guarantees `out` is writable for `cap >= vals.len()` `usize` elements;
    // non-null, alignment, and byte-length bounds were validated by `validate_out_ptr`.
    unsafe { write_out_slice(out, vals) };
    Ok(n)
}

// ---------------------------------------------------------------------------
// 1. DistributedSampler & WeightedRandomSampler (Group 33)
// ---------------------------------------------------------------------------

/// Creates a `DistributedSampler` handle (`0` on error).
#[no_mangle]
pub extern "C" fn fire_dist_sampler_new(
    dataset_len: usize,
    num_replicas: usize,
    rank: usize,
    shuffle: i32,
    seed: u64,
    drop_last: i32,
) -> u64 {
    catch_handle(|| {
        let sampler = DistributedSampler::new(
            dataset_len,
            num_replicas,
            rank,
            shuffle != 0,
            seed,
            drop_last != 0,
        )?;
        insert_dist_sampler(sampler)
    })
}

/// Sets the epoch used for deterministic per-epoch shuffling on `DistributedSampler`.
#[no_mangle]
pub extern "C" fn fire_dist_sampler_set_epoch(handle: u64, epoch: usize) -> i32 {
    catch_status(|| {
        with_dist_sampler_mut(handle, |s| {
            s.set_epoch(epoch);
            Ok(())
        })
    })
}

/// Returns the number of samples yielded per epoch for this rank (`-1` on error).
#[no_mangle]
pub extern "C" fn fire_dist_sampler_num_samples(handle: u64) -> isize {
    catch_isize(|| {
        with_dist_sampler(handle, |s| {
            isize::try_from(s.num_samples()).map_err(|_| {
                FireError::InvalidArgument("fire_dist_sampler_num_samples overflows isize".into())
            })
        })
    })
}

/// Returns the total padded/truncated size across all replicas (`-1` on error).
#[no_mangle]
pub extern "C" fn fire_dist_sampler_total_size(handle: u64) -> isize {
    catch_isize(|| {
        with_dist_sampler(handle, |s| {
            isize::try_from(s.total_size()).map_err(|_| {
                FireError::InvalidArgument("fire_dist_sampler_total_size overflows isize".into())
            })
        })
    })
}

/// Writes this rank's sampled indices for the current epoch into `out_indices[0..cap]`,
/// returning the number of indices written or `-1` on error.
///
/// # Safety
/// `out_indices` must be aligned and writable for `cap` `usize` elements when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_sampler_sample(
    handle: u64,
    out_indices: *mut usize,
    cap: usize,
) -> isize {
    catch_isize(|| {
        let indices = with_dist_sampler(handle, |s| Ok(s.sample_indices()))?;
        // SAFETY: Caller guarantees `out_indices` is writable for `cap` `usize` elements.
        unsafe {
            copy_usize_out(
                &indices,
                out_indices,
                cap,
                "out_indices",
                "fire_dist_sampler_sample",
            )
        }
    })
}

/// Releases a `DistributedSampler` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_dist_sampler_free(handle: u64) -> i32 {
    catch_status(|| free_dist_sampler(handle))
}

/// Creates a `WeightedRandomSampler` handle from `weights[0..num_weights]` (`0` on error).
///
/// # Safety
/// `weights` must be readable for `num_weights` `f64` elements when `num_weights > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_weighted_sampler_new(
    weights: *const f64,
    num_weights: usize,
    num_samples: usize,
    replacement: i32,
    seed: u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `weights` is readable for `num_weights` elements.
        let w = unsafe { read_slice(weights, num_weights, "weights")? };
        let sampler = WeightedRandomSampler::new(w, num_samples, replacement != 0, seed)?;
        insert_weighted_sampler(sampler)
    })
}

/// Draws weighted random indices into `out_indices[0..cap]`, returning the count written (`-1` on error).
///
/// When `has_seed != 0`, draws deterministically using `seed` without mutating the sampler's epoch
/// counter; when `has_seed == 0`, draws using the sampler's advancing epoch stream (`Sampler::indices`).
///
/// # Safety
/// `out_indices` must be aligned and writable for `cap` `usize` elements when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_weighted_sampler_sample(
    handle: u64,
    has_seed: i32,
    seed: u64,
    out_indices: *mut usize,
    cap: usize,
) -> isize {
    catch_isize(|| {
        let indices = with_weighted_sampler_mut(handle, |s| {
            if has_seed != 0 {
                s.sample_indices_with_seed(seed)
            } else {
                Ok(s.indices())
            }
        })?;
        // SAFETY: Caller guarantees `out_indices` is writable for `cap` `usize` elements.
        unsafe {
            copy_usize_out(
                &indices,
                out_indices,
                cap,
                "out_indices",
                "fire_weighted_sampler_sample",
            )
        }
    })
}

/// Releases a `WeightedRandomSampler` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_weighted_sampler_free(handle: u64) -> i32 {
    catch_status(|| free_weighted_sampler(handle))
}

// ---------------------------------------------------------------------------
// 2. Distributed Subgroups & MoE Collectives (Group 33)
// ---------------------------------------------------------------------------

/// Creates an isolated subgroup `ProcessGroup` spanning `ranks[0..num_ranks]` of parent `pg`.
///
/// - If this rank belongs to `ranks`: writes `1` into `*out_member` and returns the new
///   `ProcessGroup` handle (`> 0`).
/// - If this rank is NOT in `ranks`: writes `0` into `*out_member` and returns `0` with no error
///   (`fire_last_error` is empty).
/// - On error: sets `fire_last_error` / `fire_last_error_code` and returns `0`.
///
/// # Safety
/// - `ranks` must be readable for `num_ranks` `usize` elements when `num_ranks > 0`.
/// - `out_member` must be non-null, aligned, and writable for one `i32` (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn fire_dist_new_group(
    pg: u64,
    ranks: *const usize,
    num_ranks: usize,
    out_member: *mut i32,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_member, 1, "out_member")?;
        // SAFETY: Caller guarantees `ranks` is readable for `num_ranks` elements.
        let ranks_slice = unsafe { read_slice(ranks, num_ranks, "ranks")? };
        let group = get_process_group(pg)?;
        match group.new_group(ranks_slice)? {
            Some(sub_pg) => {
                let h = insert_process_group(sub_pg)?;
                // SAFETY: `out_member` was validated non-null and aligned above.
                unsafe { write_out_scalar(out_member, 1) };
                Ok(h)
            }
            None => {
                // SAFETY: `out_member` was validated non-null and aligned above.
                unsafe { write_out_scalar(out_member, 0) };
                Ok(0)
            }
        }
    })
}

/// Writes the global/parent ranks belonging to `pg` (ordered by local rank) into
/// `out_ranks[0..cap]`, returning the number of ranks written or `-1` on error.
///
/// # Safety
/// `out_ranks` must be aligned and writable for `cap` `usize` elements when non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_global_ranks(
    pg: u64,
    out_ranks: *mut usize,
    cap: usize,
) -> isize {
    catch_isize(|| {
        let ranks = get_process_group(pg)?.global_ranks();
        // SAFETY: Caller guarantees `out_ranks` is writable for `cap` `usize` elements.
        unsafe {
            copy_usize_out(
                &ranks,
                out_ranks,
                cap,
                "out_ranks",
                "fire_dist_global_ranks",
            )
        }
    })
}

/// Executes MoE `all_to_all` exchanging `in_tensors[0..n_in]` into `out_tensors[0..n_out]`.
///
/// When `async_op != 0`, writes an owned `WorkHandle` into `*out_work` (free via `fire_dist_work_free`).
/// When `async_op == 0`, executes synchronously and writes `0` to `*out_work` if non-null.
///
/// # Safety
/// - `out_tensors` and `in_tensors` must be readable for `n_out` and `n_in` `u64` handles.
/// - `out_work` must be non-null, aligned, and writable for one `u64` when `async_op != 0`
///   (and null or aligned writable when `async_op == 0`).
#[no_mangle]
pub unsafe extern "C" fn fire_dist_all_to_all(
    pg: u64,
    out_tensors: *const u64,
    n_out: usize,
    in_tensors: *const u64,
    n_in: usize,
    async_op: i32,
    out_work: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_work_out_ptr(async_op, out_work)?;
        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees `out_tensors` is readable for `n_out` handles.
        let out_ids = unsafe { read_slice(out_tensors, n_out, "out_tensors")? };
        // SAFETY: Caller guarantees `in_tensors` is readable for `n_in` handles.
        let in_ids = unsafe { read_slice(in_tensors, n_in, "in_tensors")? };
        let mut outs = resolve_tensors(out_ids)?;
        let ins = resolve_tensors(in_ids)?;
        if async_op != 0 {
            let work = group.all_to_all_async(&mut outs, &ins)?;
            let work_h = insert_dist_work_arc(work)?;
            // SAFETY: `out_work` was validated non-null and aligned above.
            unsafe { write_out_scalar(out_work, work_h) };
        } else {
            group.all_to_all(&mut outs, &ins)?;
            if !out_work.is_null() {
                // SAFETY: `out_work` was validated aligned above when non-null.
                unsafe { write_out_scalar(out_work, 0) };
            }
        }
        Ok(())
    })
}

/// Executes MoE `all_to_all_single` with optional variable split sizes along dim 0.
///
/// Pass `(NULL, 0)` for `out_splits` or `in_splits` for equal splits across `world_size`.
/// When `async_op != 0`, writes an owned `WorkHandle` into `*out_work`.
///
/// # Safety
/// - `out_splits` / `in_splits`, when non-null, must be readable for `n_out_splits` / `n_in_splits` `usize`s.
/// - `out_work` must be non-null, aligned, and writable for one `u64` when `async_op != 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_all_to_all_single(
    pg: u64,
    output: u64,
    input: u64,
    out_splits: *const usize,
    n_out_splits: usize,
    in_splits: *const usize,
    n_in_splits: usize,
    async_op: i32,
    out_work: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_work_out_ptr(async_op, out_work)?;
        let out_splits_vec = if out_splits.is_null() && n_out_splits == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `out_splits` is readable for `n_out_splits` elements.
            Some(unsafe { read_slice(out_splits, n_out_splits, "out_splits")? }.to_vec())
        };
        let in_splits_vec = if in_splits.is_null() && n_in_splits == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `in_splits` is readable for `n_in_splits` elements.
            Some(unsafe { read_slice(in_splits, n_in_splits, "in_splits")? }.to_vec())
        };

        let group = get_process_group(pg)?;
        let mut out_t = get_tensor(output)?;
        let in_t = get_tensor(input)?;

        if async_op != 0 {
            let work = group.all_to_all_single_async(
                &mut out_t,
                &in_t,
                out_splits_vec.as_deref(),
                in_splits_vec.as_deref(),
            )?;
            let work_h = insert_dist_work_arc(work)?;
            // SAFETY: `out_work` was validated non-null and aligned above.
            unsafe { write_out_scalar(out_work, work_h) };
        } else {
            group.all_to_all_single(
                &mut out_t,
                &in_t,
                out_splits_vec.as_deref(),
                in_splits_vec.as_deref(),
            )?;
            if !out_work.is_null() {
                // SAFETY: `out_work` was validated aligned above when non-null.
                unsafe { write_out_scalar(out_work, 0) };
            }
        }
        Ok(())
    })
}

/// Executes `gather` collecting `tensor` from every rank into `gather_list[0..n_gather]` on `dst`.
///
/// Pass `(NULL, 0)` for `gather_list` on non-destination ranks.
/// When `async_op != 0`, writes an owned `WorkHandle` into `*out_work`.
///
/// # Safety
/// - `gather_list`, when non-null, must be readable for `n_gather` `u64` tensor handles.
/// - `out_work` must be non-null, aligned, and writable for one `u64` when `async_op != 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_gather(
    pg: u64,
    tensor: u64,
    gather_list: *const u64,
    n_gather: usize,
    dst: usize,
    async_op: i32,
    out_work: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_work_out_ptr(async_op, out_work)?;
        let group = get_process_group(pg)?;
        let t = get_tensor(tensor)?;
        let mut list_opt = if gather_list.is_null() && n_gather == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `gather_list` is readable for `n_gather` handles.
            let ids = unsafe { read_slice(gather_list, n_gather, "gather_list")? };
            Some(resolve_tensors(ids)?)
        };

        if async_op != 0 {
            let work = group.gather_async(&t, list_opt.as_deref_mut(), dst)?;
            let work_h = insert_dist_work_arc(work)?;
            // SAFETY: `out_work` was validated non-null and aligned above.
            unsafe { write_out_scalar(out_work, work_h) };
        } else {
            group.gather(&t, list_opt.as_deref_mut(), dst)?;
            if !out_work.is_null() {
                // SAFETY: `out_work` was validated aligned above when non-null.
                unsafe { write_out_scalar(out_work, 0) };
            }
        }
        Ok(())
    })
}

/// Executes `scatter` distributing `scatter_list[0..n_scatter]` from `src` into `tensor` on each rank.
///
/// Pass `(NULL, 0)` for `scatter_list` on non-source ranks.
/// When `async_op != 0`, writes an owned `WorkHandle` into `*out_work`.
///
/// # Safety
/// - `scatter_list`, when non-null, must be readable for `n_scatter` `u64` tensor handles.
/// - `out_work` must be non-null, aligned, and writable for one `u64` when `async_op != 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_scatter(
    pg: u64,
    tensor: u64,
    scatter_list: *const u64,
    n_scatter: usize,
    src: usize,
    async_op: i32,
    out_work: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_work_out_ptr(async_op, out_work)?;
        let group = get_process_group(pg)?;
        let mut t = get_tensor(tensor)?;
        let list_opt = if scatter_list.is_null() && n_scatter == 0 {
            None
        } else {
            // SAFETY: Caller guarantees `scatter_list` is readable for `n_scatter` handles.
            let ids = unsafe { read_slice(scatter_list, n_scatter, "scatter_list")? };
            Some(resolve_tensors(ids)?)
        };

        if async_op != 0 {
            let work = group.scatter_async(&mut t, list_opt.as_deref(), src)?;
            let work_h = insert_dist_work_arc(work)?;
            // SAFETY: `out_work` was validated non-null and aligned above.
            unsafe { write_out_scalar(out_work, work_h) };
        } else {
            group.scatter(&mut t, list_opt.as_deref(), src)?;
            if !out_work.is_null() {
                // SAFETY: `out_work` was validated aligned above when non-null.
                unsafe { write_out_scalar(out_work, 0) };
            }
        }
        Ok(())
    })
}

/// Launches a deadlock-free batch of `num_ops` P2P operations (`op_kinds`: `0=Send, 1=Recv`)
/// with parallel `tensors`, `peers`, and optional `tags` (null defaults every tag to `0`),
/// writing `num_ops` `WorkHandle`s into `out_work_handles[0..cap]` and returning the count (`-1` on error).
///
/// # Safety
/// - `op_kinds`, `tensors`, and `peers` must be readable for `num_ops` elements when `num_ops > 0`.
/// - `tags` must be null or readable for `num_ops` `u32` elements when `num_ops > 0`.
/// - `out_work_handles` must be aligned and writable for `cap` `u64`s when `num_ops > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_batch_isend_irecv(
    pg: u64,
    op_kinds: *const i32,
    tensors: *const u64,
    peers: *const usize,
    tags: *const u32,
    num_ops: usize,
    out_work_handles: *mut u64,
    cap: usize,
) -> isize {
    catch_isize(|| {
        if num_ops > cap {
            return Err(FireError::InvalidArgument(format!(
                "fire_dist_batch_isend_irecv: output buffer cap {cap} < num_ops {num_ops}"
            )));
        }
        let n = isize::try_from(num_ops).map_err(|_| {
            FireError::InvalidArgument(
                "fire_dist_batch_isend_irecv: num_ops overflows isize".into(),
            )
        })?;
        validate_out_ptr(out_work_handles, num_ops, "out_work_handles")?;

        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees `op_kinds` is readable for `num_ops` elements.
        let kinds = unsafe { read_slice(op_kinds, num_ops, "op_kinds")? };
        // SAFETY: Caller guarantees `tensors` is readable for `num_ops` elements.
        let tensor_ids = unsafe { read_slice(tensors, num_ops, "tensors")? };
        // SAFETY: Caller guarantees `peers` is readable for `num_ops` elements.
        let peer_ranks = unsafe { read_slice(peers, num_ops, "peers")? };
        let tag_vals: Option<&[u32]> = if tags.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees `tags` is readable for `num_ops` elements when non-null.
            Some(unsafe { read_slice(tags, num_ops, "tags")? })
        };

        let mut ops = Vec::with_capacity(num_ops);
        for i in 0..num_ops {
            let kind = match kinds[i] {
                0 => P2POpKind::Send,
                1 => P2POpKind::Recv,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "fire_dist_batch_isend_irecv: unknown op_kind {other} at index {i} (expected 0=Send, 1=Recv)"
                    )));
                }
            };
            let tensor = get_tensor(tensor_ids[i])?;
            let tag = tag_vals.map_or(0, |ts| ts[i]);
            ops.push(P2POp {
                kind,
                tensor,
                peer: peer_ranks[i],
                tag,
            });
        }

        let works = group.batch_isend_irecv(&ops)?;
        let work_handles = insert_work_vec_atomic(works)?;
        // SAFETY: `out_work_handles` was validated non-null, aligned, and non-wrapping for
        // `num_ops == work_handles.len()` `u64`s; caller guarantees writability for `cap` slots.
        unsafe { write_out_slice(out_work_handles, &work_handles) };
        Ok(n)
    })
}

// ---------------------------------------------------------------------------
// 3. Unified Async GPU Streams (CUDA: backend_code=0, ROCm: backend_code=1)
// ---------------------------------------------------------------------------

/// Creates a new non-default GPU stream on `backend_code` (`0=cuda, 1=rocm`) at `ordinal` with `priority`.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_new(backend_code: i32, ordinal: usize, priority: i32) -> u64 {
    catch_handle(|| {
        let handle = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => GpuStreamHandle::Cuda(CudaStream::new(ordinal, priority)?),
            GpuBackendKind::Rocm => GpuStreamHandle::Rocm(RocmStream::new(ordinal, priority)?),
        };
        insert_gpu_stream(handle)
    })
}

/// Returns a handle to the default GPU stream (`stream_id == 0`) on `backend_code` (`0=cuda, 1=rocm`).
#[no_mangle]
pub extern "C" fn fire_gpu_stream_default(backend_code: i32, ordinal: usize) -> u64 {
    catch_handle(|| {
        let handle = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => GpuStreamHandle::Cuda(CudaStream::default_for(ordinal)),
            GpuBackendKind::Rocm => GpuStreamHandle::Rocm(RocmStream::default_for(ordinal)),
        };
        insert_gpu_stream(handle)
    })
}

/// Returns a handle to the calling thread's current GPU stream on `(backend_code, ordinal)`.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_current(backend_code: i32, ordinal: usize) -> u64 {
    catch_handle(|| {
        let handle = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => GpuStreamHandle::Cuda(current_cuda_stream(ordinal)),
            GpuBackendKind::Rocm => GpuStreamHandle::Rocm(current_rocm_stream(ordinal)),
        };
        insert_gpu_stream(handle)
    })
}

/// Sets the calling thread's current stream to `stream_handle` and returns an owned handle to the
/// previously active stream (`0` on error).
#[no_mangle]
pub extern "C" fn fire_gpu_stream_set_current(stream_handle: u64) -> u64 {
    catch_handle(|| {
        let prev = match get_gpu_stream(stream_handle)? {
            GpuStreamHandle::Cuda(s) => GpuStreamHandle::Cuda(set_current_cuda_stream(s)),
            GpuStreamHandle::Rocm(s) => GpuStreamHandle::Rocm(set_current_rocm_stream(s)),
        };
        insert_gpu_stream(prev)
    })
}

/// Returns the stream identifier (`0` for default stream, `>= 1` for created streams, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_gpu_stream_id(stream_handle: u64) -> i64 {
    catch_i64(|| {
        let id = match get_gpu_stream(stream_handle)? {
            GpuStreamHandle::Cuda(s) => s.stream_id(),
            GpuStreamHandle::Rocm(s) => s.stream_id(),
        };
        i64::try_from(id).map_err(|_| FireError::InvalidArgument("stream_id overflows i64".into()))
    })
}

/// Returns the zero-based device ordinal owning `stream_handle`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_ordinal(stream_handle: u64) -> i64 {
    catch_i64(|| {
        let ord = match get_gpu_stream(stream_handle)? {
            GpuStreamHandle::Cuda(s) => s.ordinal(),
            GpuStreamHandle::Rocm(s) => s.ordinal(),
        };
        i64::try_from(ord).map_err(|_| FireError::InvalidArgument("ordinal overflows i64".into()))
    })
}

/// Writes the signed stream priority of `stream_handle` into `*out_priority` (handling negative
/// high priorities like `-1` unambiguously). Returns `0` on success or `-1` on error.
///
/// # Safety
/// `out_priority` must be non-null, aligned, and writable for one `i32` (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn fire_gpu_stream_priority(
    stream_handle: u64,
    out_priority: *mut i32,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_priority, 1, "out_priority")?;
        let prio = match get_gpu_stream(stream_handle)? {
            GpuStreamHandle::Cuda(s) => s.priority(),
            GpuStreamHandle::Rocm(s) => s.priority(),
        };
        // SAFETY: `out_priority` was validated non-null and aligned above.
        unsafe { write_out_scalar(out_priority, prio) };
        Ok(())
    })
}

/// Blocks the host thread until all queued work on `stream_handle` finishes.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_synchronize(stream_handle: u64) -> i32 {
    catch_status(|| match get_gpu_stream(stream_handle)? {
        GpuStreamHandle::Cuda(s) => s.synchronize(),
        GpuStreamHandle::Rocm(s) => s.synchronize(),
    })
}

/// Non-blocking completion check on `stream_handle`: `1` if complete, `0` if pending, `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_query(stream_handle: u64) -> i32 {
    catch_i32(|| {
        let done = match get_gpu_stream(stream_handle)? {
            GpuStreamHandle::Cuda(s) => s.query()?,
            GpuStreamHandle::Rocm(s) => s.query()?,
        };
        Ok(i32::from(done))
    })
}

/// Makes future work on `stream_handle` wait for `event_handle`.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_wait_event(stream_handle: u64, event_handle: u64) -> i32 {
    catch_status(
        || match (get_gpu_stream(stream_handle)?, get_gpu_event(event_handle)?) {
            (GpuStreamHandle::Cuda(s), GpuEventHandle::Cuda(e)) => s.wait_event(&e),
            (GpuStreamHandle::Rocm(s), GpuEventHandle::Rocm(e)) => s.wait_event(&e),
            _ => Err(FireError::DeviceMismatch(
                "fire_gpu_stream_wait_event: stream and event belong to different GPU backends"
                    .into(),
            )),
        },
    )
}

/// Makes future work on `stream_handle` wait for all prior work on `other_stream_handle`.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_wait_stream(stream_handle: u64, other_stream_handle: u64) -> i32 {
    catch_status(|| {
        match (
            get_gpu_stream(stream_handle)?,
            get_gpu_stream(other_stream_handle)?,
        ) {
            (GpuStreamHandle::Cuda(s), GpuStreamHandle::Cuda(o)) => s.wait_stream(&o),
            (GpuStreamHandle::Rocm(s), GpuStreamHandle::Rocm(o)) => s.wait_stream(&o),
            _ => Err(FireError::DeviceMismatch(
                "fire_gpu_stream_wait_stream: streams belong to different GPU backends".into(),
            )),
        }
    })
}

/// Records `event_handle` (or creates a new non-timing event when `event_handle == 0`) on
/// `stream_handle` and returns an owned event handle referencing the recorded event (`0` on error).
#[no_mangle]
pub extern "C" fn fire_gpu_stream_record_event(stream_handle: u64, event_handle: u64) -> u64 {
    catch_handle(|| {
        let stream = get_gpu_stream(stream_handle)?;
        let opt_ev = if event_handle == 0 {
            None
        } else {
            Some(get_gpu_event(event_handle)?)
        };
        let recorded = match (stream, opt_ev) {
            (GpuStreamHandle::Cuda(s), None) => GpuEventHandle::Cuda(s.record_event(None)?),
            (GpuStreamHandle::Cuda(s), Some(GpuEventHandle::Cuda(e))) => {
                GpuEventHandle::Cuda(s.record_event(Some(&e))?)
            }
            (GpuStreamHandle::Rocm(s), None) => GpuEventHandle::Rocm(s.record_event(None)?),
            (GpuStreamHandle::Rocm(s), Some(GpuEventHandle::Rocm(e))) => {
                GpuEventHandle::Rocm(s.record_event(Some(&e))?)
            }
            _ => {
                return Err(FireError::DeviceMismatch(
                    "fire_gpu_stream_record_event: stream and event belong to different GPU backends"
                        .into(),
                ));
            }
        };
        insert_gpu_event(recorded)
    })
}

/// Releases a GPU stream handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_gpu_stream_free(stream_handle: u64) -> i32 {
    catch_status(|| free_gpu_stream(stream_handle))
}

// ---------------------------------------------------------------------------
// 4. Unified Async GPU Events (CUDA: backend_code=0, ROCm: backend_code=1)
// ---------------------------------------------------------------------------

/// Creates a new GPU event on `(backend_code, ordinal)` with optional timing support.
#[no_mangle]
pub extern "C" fn fire_gpu_event_new(backend_code: i32, ordinal: usize, enable_timing: i32) -> u64 {
    catch_handle(|| {
        let handle = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => {
                GpuEventHandle::Cuda(CudaEvent::new(ordinal, enable_timing != 0)?)
            }
            GpuBackendKind::Rocm => {
                GpuEventHandle::Rocm(RocmEvent::new(ordinal, enable_timing != 0)?)
            }
        };
        insert_gpu_event(handle)
    })
}

/// Records `event_handle` on `stream_handle` (or the thread's current stream when `stream_handle == 0`).
#[no_mangle]
pub extern "C" fn fire_gpu_event_record(event_handle: u64, stream_handle: u64) -> i32 {
    catch_status(|| {
        let ev = get_gpu_event(event_handle)?;
        let opt_s = if stream_handle == 0 {
            None
        } else {
            Some(get_gpu_stream(stream_handle)?)
        };
        match (ev, opt_s) {
            (GpuEventHandle::Cuda(e), None) => e.record(None),
            (GpuEventHandle::Cuda(e), Some(GpuStreamHandle::Cuda(s))) => e.record(Some(&s)),
            (GpuEventHandle::Rocm(e), None) => e.record(None),
            (GpuEventHandle::Rocm(e), Some(GpuStreamHandle::Rocm(s))) => e.record(Some(&s)),
            _ => Err(FireError::DeviceMismatch(
                "fire_gpu_event_record: event and stream belong to different GPU backends".into(),
            )),
        }
    })
}

/// Makes `stream_handle` (or the thread's current stream when `stream_handle == 0`) wait for `event_handle`.
#[no_mangle]
pub extern "C" fn fire_gpu_event_wait(event_handle: u64, stream_handle: u64) -> i32 {
    catch_status(|| {
        let ev = get_gpu_event(event_handle)?;
        let opt_s = if stream_handle == 0 {
            None
        } else {
            Some(get_gpu_stream(stream_handle)?)
        };
        match (ev, opt_s) {
            (GpuEventHandle::Cuda(e), None) => e.wait(None),
            (GpuEventHandle::Cuda(e), Some(GpuStreamHandle::Cuda(s))) => e.wait(Some(&s)),
            (GpuEventHandle::Rocm(e), None) => e.wait(None),
            (GpuEventHandle::Rocm(e), Some(GpuStreamHandle::Rocm(s))) => e.wait(Some(&s)),
            _ => Err(FireError::DeviceMismatch(
                "fire_gpu_event_wait: event and stream belong to different GPU backends".into(),
            )),
        }
    })
}

/// Blocks the host thread until all work captured prior to `event_handle` completes.
#[no_mangle]
pub extern "C" fn fire_gpu_event_synchronize(event_handle: u64) -> i32 {
    catch_status(|| match get_gpu_event(event_handle)? {
        GpuEventHandle::Cuda(e) => e.synchronize(),
        GpuEventHandle::Rocm(e) => e.synchronize(),
    })
}

/// Non-blocking completion check on `event_handle`: `1` if complete/unrecorded, `0` if pending, `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_event_query(event_handle: u64) -> i32 {
    catch_i32(|| {
        let done = match get_gpu_event(event_handle)? {
            GpuEventHandle::Cuda(e) => e.query()?,
            GpuEventHandle::Rocm(e) => e.query()?,
        };
        Ok(i32::from(done))
    })
}

/// Writes elapsed time in milliseconds between `start_event` and `end_event` into `*out_ms`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// `out_ms` must be non-null, aligned, and writable for one `f64` (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn fire_gpu_event_elapsed_time(
    start_event: u64,
    end_event: u64,
    out_ms: *mut f64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_ms, 1, "out_ms")?;
        let ms = match (get_gpu_event(start_event)?, get_gpu_event(end_event)?) {
            (GpuEventHandle::Cuda(s), GpuEventHandle::Cuda(e)) => s.elapsed_time(&e)?,
            (GpuEventHandle::Rocm(s), GpuEventHandle::Rocm(e)) => s.elapsed_time(&e)?,
            _ => {
                return Err(FireError::DeviceMismatch(
                    "fire_gpu_event_elapsed_time: events belong to different GPU backends".into(),
                ));
            }
        };
        // SAFETY: `out_ms` was validated non-null and aligned above.
        unsafe { write_out_scalar(out_ms, ms) };
        Ok(())
    })
}

/// Releases a GPU event handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_gpu_event_free(event_handle: u64) -> i32 {
    catch_status(|| free_gpu_event(event_handle))
}

// ---------------------------------------------------------------------------
// 5. Unified GPU Graphs (CUDA: backend_code=0, ROCm: backend_code=1)
// ---------------------------------------------------------------------------

/// Creates a new idle GPU graph handle (`CudaGraph` / `HipGraph`) on `(backend_code, ordinal)`.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_new(backend_code: i32, ordinal: usize) -> u64 {
    catch_handle(|| {
        let handle = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => GpuGraphHandle::Cuda(Arc::new(CudaGraph::new(ordinal))),
            GpuBackendKind::Rocm => GpuGraphHandle::Rocm(Arc::new(HipGraph::new(ordinal))),
        };
        insert_gpu_graph(handle)
    })
}

/// Begins stream capture on `graph_handle` using `stream_handle` (or current/dedicated stream when `0`).
#[no_mangle]
pub extern "C" fn fire_gpu_graph_capture_begin(graph_handle: u64, stream_handle: u64) -> i32 {
    catch_status(|| {
        let graph = get_gpu_graph(graph_handle)?;
        let opt_s = if stream_handle == 0 {
            None
        } else {
            Some(get_gpu_stream(stream_handle)?)
        };
        match (graph, opt_s) {
            (GpuGraphHandle::Cuda(g), None) => g.capture_begin(None),
            (GpuGraphHandle::Cuda(g), Some(GpuStreamHandle::Cuda(s))) => g.capture_begin(Some(&s)),
            (GpuGraphHandle::Rocm(g), None) => g.capture_begin(None),
            (GpuGraphHandle::Rocm(g), Some(GpuStreamHandle::Rocm(s))) => g.capture_begin(Some(&s)),
            _ => Err(FireError::DeviceMismatch(
                "fire_gpu_graph_capture_begin: graph and stream belong to different GPU backends"
                    .into(),
            )),
        }
    })
}

/// Ends active stream capture on `graph_handle` and instantiates the executable graph.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_capture_end(graph_handle: u64) -> i32 {
    catch_status(|| match get_gpu_graph(graph_handle)? {
        GpuGraphHandle::Cuda(g) => g.capture_end(),
        GpuGraphHandle::Rocm(g) => g.capture_end(),
    })
}

/// Replays the captured GPU graph and increments its replay counter.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_replay(graph_handle: u64) -> i32 {
    catch_status(|| match get_gpu_graph(graph_handle)? {
        GpuGraphHandle::Cuda(g) => g.replay(),
        GpuGraphHandle::Rocm(g) => g.replay(),
    })
}

/// Resets `graph_handle`, aborting any active capture and destroying instantiated resources.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_reset(graph_handle: u64) -> i32 {
    catch_status(|| {
        match get_gpu_graph(graph_handle)? {
            GpuGraphHandle::Cuda(g) => g.reset(),
            GpuGraphHandle::Rocm(g) => g.reset(),
        }
        Ok(())
    })
}

/// Returns `1` if `graph_handle` is actively capturing, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_is_capturing(graph_handle: u64) -> i32 {
    catch_i32(|| {
        let active = match get_gpu_graph(graph_handle)? {
            GpuGraphHandle::Cuda(g) => g.is_capturing(),
            GpuGraphHandle::Rocm(g) => g.is_capturing(),
        };
        Ok(i32::from(active))
    })
}

/// Returns `1` if `graph_handle` holds a captured executable graph, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_is_captured(graph_handle: u64) -> i32 {
    catch_i32(|| {
        let ready = match get_gpu_graph(graph_handle)? {
            GpuGraphHandle::Cuda(g) => g.is_captured(),
            GpuGraphHandle::Rocm(g) => g.is_captured(),
        };
        Ok(i32::from(ready))
    })
}

/// Returns the number of successful replays on `graph_handle`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_replay_count(graph_handle: u64) -> i64 {
    catch_i64(|| {
        let count = match get_gpu_graph(graph_handle)? {
            GpuGraphHandle::Cuda(g) => g.replay_count(),
            GpuGraphHandle::Rocm(g) => g.replay_count(),
        };
        i64::try_from(count)
            .map_err(|_| FireError::InvalidArgument("replay_count overflows i64".into()))
    })
}

/// Releases a GPU graph handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_gpu_graph_free(graph_handle: u64) -> i32 {
    catch_status(|| free_gpu_graph(graph_handle))
}

// ---------------------------------------------------------------------------
// 6. GPU Dense Solver Availability (Group 34)
// ---------------------------------------------------------------------------

/// Returns `1` if the native GPU dense linear algebra solver (`0=cuSOLVER`, `1=rocSOLVER`)
/// is dynamically available on this host, `0` if absent, or `-1` on invalid `backend_code`.
#[no_mangle]
pub extern "C" fn fire_gpu_solver_available(backend_code: i32) -> i32 {
    catch_i32(|| {
        let avail = match decode_gpu_backend(backend_code)? {
            GpuBackendKind::Cuda => cusolver_status().available,
            GpuBackendKind::Rocm => rocsolver_status().available,
        };
        Ok(i32::from(avail))
    })
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::ptr;
    use std::thread;

    use fire_types::Device;

    use super::*;
    use crate::dist_api::{
        fire_dist_group_free, fire_dist_init_inproc, fire_dist_work_free, fire_dist_work_wait,
    };
    use crate::handles::insert_tensor;
    use crate::tensor_api::fire_tensor_free;

    #[test]
    fn test_dist_and_weighted_samplers() {
        let ds = fire_dist_sampler_new(5, 2, 0, 0, 0, 0);
        assert_ne!(ds, 0);
        assert_eq!(fire_dist_sampler_num_samples(ds), 3);
        assert_eq!(fire_dist_sampler_total_size(ds), 6);
        let mut out = [MaybeUninit::<usize>::uninit(); 3];
        // SAFETY: `out` is aligned and writable for 3 `usize` elements.
        let n = unsafe { fire_dist_sampler_sample(ds, out.as_mut_ptr().cast(), 3) };
        assert_eq!(n, 3);
        // SAFETY: All 3 slots were initialized by `fire_dist_sampler_sample`.
        let idxs: Vec<usize> = out.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(idxs, vec![0, 2, 4]);
        assert_eq!(fire_dist_sampler_set_epoch(ds, 2), 0);
        assert_eq!(fire_dist_sampler_free(ds), 0);

        let weights = [0.0f64, 1.0, 0.0, 3.0];
        // SAFETY: `weights` is readable for 4 `f64` elements.
        let ws = unsafe { fire_weighted_sampler_new(weights.as_ptr(), 4, 2, 0, 42) };
        assert_ne!(ws, 0);
        let mut wout = [MaybeUninit::<usize>::uninit(); 2];
        // SAFETY: `wout` is aligned and writable for 2 `usize` elements.
        let wn = unsafe { fire_weighted_sampler_sample(ws, 1, 42, wout.as_mut_ptr().cast(), 2) };
        assert_eq!(wn, 2);
        // SAFETY: Both slots were initialized by `fire_weighted_sampler_sample`.
        let mut widxs: Vec<usize> = wout.iter().map(|v| unsafe { v.assume_init() }).collect();
        widxs.sort_unstable();
        assert_eq!(widxs, vec![1, 3]);
        assert_eq!(fire_weighted_sampler_free(ws), 0);
    }

    #[test]
    fn test_dist_new_group_global_ranks_and_batch_p2p() {
        let mut pgs = [0u64; 2];
        // SAFETY: `pgs` is writable for 2 `u64` handles.
        assert_eq!(unsafe { fire_dist_init_inproc(2, pgs.as_mut_ptr()) }, 0);

        let mut ranks_out = [MaybeUninit::<usize>::uninit(); 2];
        // SAFETY: `ranks_out` is aligned and writable for 2 `usize` elements.
        let nr = unsafe { fire_dist_global_ranks(pgs[0], ranks_out.as_mut_ptr().cast(), 2) };
        assert_eq!(nr, 2);
        // SAFETY: Both slots were initialized by `fire_dist_global_ranks`.
        let gr: Vec<usize> = ranks_out
            .iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        assert_eq!(gr, vec![0, 1]);

        let sub_ranks = [1usize];
        let mut m0 = MaybeUninit::<i32>::uninit();
        // SAFETY: `sub_ranks` is readable for 1 element; `m0` is writable for 1 `i32`.
        let sub0 = unsafe { fire_dist_new_group(pgs[0], sub_ranks.as_ptr(), 1, m0.as_mut_ptr()) };
        assert_eq!(sub0, 0);
        // SAFETY: `m0` was initialized by `fire_dist_new_group`.
        assert_eq!(unsafe { m0.assume_init() }, 0);

        let mut m1 = MaybeUninit::<i32>::uninit();
        // SAFETY: `sub_ranks` is readable for 1 element; `m1` is writable for 1 `i32`.
        let sub1 = unsafe { fire_dist_new_group(pgs[1], sub_ranks.as_ptr(), 1, m1.as_mut_ptr()) };
        assert_ne!(sub1, 0);
        // SAFETY: `m1` was initialized by `fire_dist_new_group`.
        assert_eq!(unsafe { m1.assume_init() }, 1);
        assert_eq!(fire_dist_group_free(sub1), 0);

        // Bidirectional batch_isend_irecv across ranks 0 <-> 1.
        let [pg0, pg1] = pgs;
        let t0 = thread::spawn(move || {
            let s =
                insert_tensor(Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu).unwrap()).unwrap();
            let r =
                insert_tensor(Tensor::zeros(&[2], fire_types::DType::F32, Device::Cpu).unwrap())
                    .unwrap();
            let kinds = [0i32, 1i32];
            let ts = [s, r];
            let peers = [1usize, 1usize];
            let mut works = [MaybeUninit::<u64>::uninit(); 2];
            // SAFETY: All input slices have length 2 and `works` is writable for 2 `u64`s.
            let cnt = unsafe {
                fire_dist_batch_isend_irecv(
                    pg0,
                    kinds.as_ptr(),
                    ts.as_ptr(),
                    peers.as_ptr(),
                    ptr::null(),
                    2,
                    works.as_mut_ptr().cast(),
                    2,
                )
            };
            assert_eq!(cnt, 2);
            for slot in &works {
                // SAFETY: Both handles were written by `fire_dist_batch_isend_irecv`.
                let wh = unsafe { slot.assume_init() };
                assert_eq!(fire_dist_work_wait(wh), 0);
                assert_eq!(fire_dist_work_free(wh), 0);
            }
            let got = get_tensor(r).unwrap().to_f32_vec().unwrap();
            assert_eq!(fire_tensor_free(s), 0);
            assert_eq!(fire_tensor_free(r), 0);
            got
        });
        let t1 = thread::spawn(move || {
            let s =
                insert_tensor(Tensor::from_f32(&[30.0, 40.0], &[2], Device::Cpu).unwrap()).unwrap();
            let r =
                insert_tensor(Tensor::zeros(&[2], fire_types::DType::F32, Device::Cpu).unwrap())
                    .unwrap();
            let kinds = [0i32, 1i32];
            let ts = [s, r];
            let peers = [0usize, 0usize];
            let mut works = [MaybeUninit::<u64>::uninit(); 2];
            // SAFETY: All input slices have length 2 and `works` is writable for 2 `u64`s.
            let cnt = unsafe {
                fire_dist_batch_isend_irecv(
                    pg1,
                    kinds.as_ptr(),
                    ts.as_ptr(),
                    peers.as_ptr(),
                    ptr::null(),
                    2,
                    works.as_mut_ptr().cast(),
                    2,
                )
            };
            assert_eq!(cnt, 2);
            for slot in &works {
                // SAFETY: Both handles were written by `fire_dist_batch_isend_irecv`.
                let wh = unsafe { slot.assume_init() };
                assert_eq!(fire_dist_work_wait(wh), 0);
                assert_eq!(fire_dist_work_free(wh), 0);
            }
            let got = get_tensor(r).unwrap().to_f32_vec().unwrap();
            assert_eq!(fire_tensor_free(s), 0);
            assert_eq!(fire_tensor_free(r), 0);
            got
        });
        assert_eq!(t0.join().unwrap(), vec![30.0, 40.0]);
        assert_eq!(t1.join().unwrap(), vec![10.0, 20.0]);
        assert_eq!(fire_dist_group_free(pg0), 0);
        assert_eq!(fire_dist_group_free(pg1), 0);
    }

    #[test]
    fn test_gpu_streams_events_graphs_and_solver_probe() {
        for backend in [0i32, 1i32] {
            let s = fire_gpu_stream_new(backend, 0, -1);
            assert_ne!(s, 0);
            assert!(fire_gpu_stream_id(s) >= 1);
            assert_eq!(fire_gpu_stream_ordinal(s), 0);
            let mut prio = MaybeUninit::<i32>::uninit();
            // SAFETY: `prio` is aligned and writable for one `i32`.
            assert_eq!(unsafe { fire_gpu_stream_priority(s, prio.as_mut_ptr()) }, 0);
            // SAFETY: `fire_gpu_stream_priority` returned 0 after writing `prio`.
            assert_eq!(unsafe { prio.assume_init() }, -1);

            let prev = fire_gpu_stream_set_current(s);
            assert_ne!(prev, 0);
            let cur = fire_gpu_stream_current(backend, 0);
            assert_eq!(fire_gpu_stream_id(cur), fire_gpu_stream_id(s));
            assert_eq!(fire_gpu_stream_synchronize(s), 0);
            assert_eq!(fire_gpu_stream_query(s), 1);

            let e0 = fire_gpu_event_new(backend, 0, 1);
            let e1 = fire_gpu_event_new(backend, 0, 1);
            assert_ne!(e0, 0);
            assert_ne!(e1, 0);
            assert_eq!(fire_gpu_event_record(e0, s), 0);
            assert_eq!(fire_gpu_event_record(e1, s), 0);
            assert_eq!(fire_gpu_event_synchronize(e1), 0);
            assert_eq!(fire_gpu_event_query(e1), 1);
            let mut ms = MaybeUninit::<f64>::uninit();
            // SAFETY: `ms` is aligned and writable for one `f64`.
            assert_eq!(
                unsafe { fire_gpu_event_elapsed_time(e0, e1, ms.as_mut_ptr()) },
                0
            );
            // SAFETY: `fire_gpu_event_elapsed_time` returned 0 after writing `ms`.
            assert!(unsafe { ms.assume_init() } >= 0.0);

            let rec = fire_gpu_stream_record_event(s, 0);
            assert_ne!(rec, 0);
            assert_eq!(fire_gpu_stream_wait_event(s, rec), 0);
            assert_eq!(fire_gpu_event_wait(rec, s), 0);

            let g = fire_gpu_graph_new(backend, 0);
            assert_ne!(g, 0);
            assert_eq!(fire_gpu_graph_is_capturing(g), 0);
            assert_eq!(fire_gpu_graph_is_captured(g), 0);
            assert_eq!(fire_gpu_graph_capture_begin(g, s), 0);
            assert_eq!(fire_gpu_graph_is_capturing(g), 1);
            assert_eq!(fire_gpu_graph_capture_end(g), 0);
            assert_eq!(fire_gpu_graph_is_captured(g), 1);
            assert_eq!(fire_gpu_graph_replay(g), 0);
            assert_eq!(fire_gpu_graph_replay_count(g), 1);
            assert_eq!(fire_gpu_graph_reset(g), 0);
            assert_eq!(fire_gpu_graph_is_captured(g), 0);

            let restored = fire_gpu_stream_set_current(prev);
            assert_ne!(restored, 0);
            let def_s = fire_gpu_stream_default(backend, 0);
            assert_eq!(fire_gpu_stream_id(def_s), 0);
            assert_eq!(fire_gpu_stream_wait_stream(s, def_s), 0);

            assert_eq!(fire_gpu_graph_free(g), 0);
            assert_eq!(fire_gpu_event_free(rec), 0);
            assert_eq!(fire_gpu_event_free(e1), 0);
            assert_eq!(fire_gpu_event_free(e0), 0);
            assert_eq!(fire_gpu_stream_free(def_s), 0);
            assert_eq!(fire_gpu_stream_free(restored), 0);
            assert_eq!(fire_gpu_stream_free(cur), 0);
            assert_eq!(fire_gpu_stream_free(prev), 0);
            assert_eq!(fire_gpu_stream_free(s), 0);

            let avail = fire_gpu_solver_available(backend);
            assert!(avail == 0 || avail == 1);
        }
        assert_eq!(fire_gpu_solver_available(99), -1);
    }
}
