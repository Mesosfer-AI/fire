//! Extended distributed collectives mirroring `torch.distributed`:
//! - Single-destination [`reduce`]
//! - Coalesced [`all_reduce_coalesced`] and [`all_gather_coalesced`]
//! - List-based [`reduce_scatter_list`]
//! - Timeout-enforcing [`monitored_barrier`]
//! - Subgroup partitioning [`split_group`] and [`new_subgroups`]
//! - Variable-length raw-byte collectives ([`broadcast_bytes`], [`all_gather_bytes`],
//!   [`gather_bytes`], [`scatter_bytes`], [`send_bytes`], [`recv_bytes`]) backing Python
//!   object-collective APIs over both `InProc` and `Tcp`.

use std::collections::BTreeMap;
use std::sync::Arc;

use fire_tensor::Tensor;
use fire_types::{DType, FireError, FireResult};

use crate::collectives::{
    read_tensor_bytes, reduce_slices, validate_reduce_dtype_op, write_tensor_bytes_inplace,
};
use crate::group::{DistReduceOp, ProcessGroup, Transport, WorkHandle};

type PeerChunks = Vec<(Vec<usize>, Vec<u8>)>;

fn run_opt_async<F>(async_op: bool, work: F) -> FireResult<Option<WorkHandle>>
where
    F: FnOnce() -> FireResult<()> + Send + 'static,
{
    if async_op {
        Ok(Some(WorkHandle::spawn(work)))
    } else {
        work()?;
        Ok(None)
    }
}

#[inline]
fn done_opt_async(async_op: bool) -> Option<WorkHandle> {
    if async_op {
        Some(WorkHandle::completed())
    } else {
        None
    }
}

fn unwrap_new_group(arc_pg: Arc<ProcessGroup>) -> FireResult<ProcessGroup> {
    Arc::try_unwrap(arc_pg).map_err(|_| {
        FireError::BackendError("Failed to unwrap newly constructed subgroup ProcessGroup".into())
    })
}

fn transport_all_reduce(
    transport: &Transport,
    seq: u64,
    rank: usize,
    dtype: DType,
    dims: Vec<usize>,
    op: DistReduceOp,
    bytes: Vec<u8>,
) -> FireResult<Vec<u8>> {
    match transport {
        Transport::InProc(t) => {
            let shared = t.all_reduce(seq, rank, dtype, dims, op, bytes)?;
            Ok(shared.as_ref().clone())
        }
        Transport::Tcp(t) => t.all_reduce(seq, dtype, &dims, op, &bytes),
    }
}

fn transport_broadcast(
    pg: &ProcessGroup,
    dtype: DType,
    dims: &[usize],
    src: usize,
    bytes: Vec<u8>,
) -> FireResult<Vec<u8>> {
    let seq = pg.next_collective_seq();
    match pg.transport() {
        Transport::InProc(t) => {
            let shared = t.broadcast(seq, pg.rank(), dtype, dims.to_vec(), src, bytes)?;
            Ok(shared.as_ref().clone())
        }
        Transport::Tcp(t) => t.broadcast(seq, dtype, dims, src, &bytes),
    }
}

fn transport_all_gather(
    transport: &Transport,
    seq: u64,
    rank: usize,
    dtype: DType,
    dims: &[usize],
    bytes: Vec<u8>,
) -> FireResult<Vec<Vec<u8>>> {
    match transport {
        Transport::InProc(t) => {
            let chunks = t.all_gather(seq, rank, dtype, dims.to_vec(), bytes)?;
            Ok(chunks.as_ref().clone())
        }
        Transport::Tcp(t) => t.all_gather(seq, dtype, dims, &bytes),
    }
}

fn transport_gather(
    transport: &Transport,
    seq: u64,
    rank: usize,
    dtype: DType,
    dims: &[usize],
    dst: usize,
    bytes: Vec<u8>,
) -> FireResult<Option<Vec<Vec<u8>>>> {
    match transport {
        Transport::InProc(t) => {
            let opt = t.gather(seq, rank, dtype, dims.to_vec(), dst, bytes)?;
            Ok(opt.map(|chunks| chunks.as_ref().clone()))
        }
        Transport::Tcp(t) => t.gather(seq, dtype, dims, dst, &bytes),
    }
}

fn transport_scatter(
    pg: &ProcessGroup,
    dtype: DType,
    expected_dims: &[usize],
    src: usize,
    scatter_chunks: PeerChunks,
) -> FireResult<Vec<u8>> {
    let seq = pg.next_collective_seq();
    match pg.transport() {
        Transport::InProc(t) => t.scatter(
            seq,
            pg.rank(),
            dtype,
            expected_dims.to_vec(),
            src,
            scatter_chunks,
        ),
        Transport::Tcp(t) => t.scatter(seq, dtype, expected_dims, src, &scatter_chunks),
    }
}

fn transport_all_to_all(
    transport: &Transport,
    seq: u64,
    rank: usize,
    dtype: DType,
    send_chunks: PeerChunks,
    expected_recv_dims: Vec<Vec<usize>>,
) -> FireResult<Vec<Vec<u8>>> {
    match transport {
        Transport::InProc(t) => t.all_to_all(seq, rank, dtype, send_chunks, expected_recv_dims),
        Transport::Tcp(t) => t.all_to_all(seq, dtype, &send_chunks, &expected_recv_dims),
    }
}

fn decode_i64_len(bytes: &[u8], op: &str) -> FireResult<usize> {
    if bytes.len() != 8 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected 8-byte I64 length payload, got {} bytes",
            bytes.len()
        )));
    }
    let raw = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    usize::try_from(raw).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: invalid negative or overflowing byte length {raw}"
        ))
    })
}

// ============================================================================
// Single-destination reduce
// ============================================================================

/// Reduces `tensor` across all ranks in `pg` using `op` and writes the reduced result in place
/// **only** on rank `dst`, leaving non-destination ranks' tensors unchanged.
///
/// Mirrors `torch.distributed.reduce`: returns `Ok(None)` when `async_op == false` and
/// `Ok(Some(WorkHandle))` when `async_op == true`.
pub fn reduce(
    pg: &ProcessGroup,
    tensor: &Tensor,
    dst: usize,
    op: DistReduceOp,
    async_op: bool,
) -> FireResult<Option<WorkHandle>> {
    if dst >= pg.world_size() {
        return Err(FireError::OutOfBounds(format!(
            "reduce: dst rank {dst} out of bounds for world_size {}",
            pg.world_size()
        )));
    }
    let dtype = tensor.dtype();
    validate_reduce_dtype_op(dtype, op)?;
    if pg.world_size() == 1 {
        return Ok(done_opt_async(async_op));
    }

    let dims = tensor.dims().to_vec();
    let bytes = read_tensor_bytes(tensor)?;
    let seq = pg.next_collective_seq();
    let rank = pg.rank();
    let transport = pg.transport().clone();
    let target = tensor.clone();

    run_opt_async(async_op, move || {
        if let Some(chunks) = transport_gather(&transport, seq, rank, dtype, &dims, dst, bytes)? {
            let slices: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
            let reduced = reduce_slices(&slices, dtype, op)?;
            write_tensor_bytes_inplace(&target, &reduced)?;
        }
        Ok(())
    })
}

// ============================================================================
// Coalesced collectives
// ============================================================================

struct CoalescedReduceBucket {
    dtype: DType,
    shape_sig: Vec<usize>,
    flat_bytes: Vec<u8>,
    entries: Vec<(Tensor, usize)>,
}

fn drain_remaining_seqs(transport: &Transport, remaining: &[u64]) {
    if let Transport::Tcp(t) = transport {
        for &seq in remaining {
            if !t.skip_seq(seq) {
                break;
            }
        }
    }
}

/// Coalesces and reduces every tensor in `tensors` in place across all ranks in `pg`.
///
/// Tensors sharing the same [`DType`] are packed into a single contiguous buffer per distinct
/// dtype (preserving first-appearance order across ranks) so homogeneous lists execute as one
/// collective round-trip while mixed-dtype lists remain exact.
///
/// All ranks must supply matching dtype bucket counts, first-appearance bucket ordering,
/// per-bucket tensor counts, and per-tensor shapes; mismatches return [`FireError::ShapeMismatch`]
/// or [`FireError::DTypeMismatch`] cleanly without wedging subsequent TCP collectives.
pub fn all_reduce_coalesced(
    pg: &ProcessGroup,
    tensors: &[Tensor],
    op: DistReduceOp,
    async_op: bool,
) -> FireResult<Option<WorkHandle>> {
    for t in tensors {
        validate_reduce_dtype_op(t.dtype(), op)?;
    }
    if tensors.is_empty() || pg.world_size() == 1 {
        return Ok(done_opt_async(async_op));
    }

    let mut buckets: Vec<CoalescedReduceBucket> = Vec::new();
    for t in tensors {
        let dtype = t.dtype();
        let bytes = read_tensor_bytes(t)?;
        let byte_len = bytes.len();
        if let Some(bucket) = buckets.iter_mut().find(|b| b.dtype == dtype) {
            bucket.flat_bytes.extend_from_slice(&bytes);
            bucket.entries.push((t.clone(), byte_len));
        } else {
            buckets.push(CoalescedReduceBucket {
                dtype,
                shape_sig: Vec::new(),
                flat_bytes: bytes,
                entries: vec![(t.clone(), byte_len)],
            });
        }
    }

    let total_buckets = buckets.len();
    for bucket in &mut buckets {
        let mut sig = Vec::with_capacity(2 + bucket.entries.len() * 2);
        sig.push(total_buckets);
        sig.push(bucket.entries.len());
        for (t, _) in &bucket.entries {
            sig.push(t.rank());
            sig.extend_from_slice(t.dims());
        }
        bucket.shape_sig = sig;
    }

    let seqs: Vec<u64> = (0..buckets.len())
        .map(|_| pg.next_collective_seq())
        .collect();
    let rank = pg.rank();
    let transport = pg.transport().clone();

    run_opt_async(async_op, move || {
        for (idx, (bucket, seq)) in buckets.into_iter().zip(seqs.iter().copied()).enumerate() {
            let step_res: FireResult<()> = (|| {
                let reduced = transport_all_reduce(
                    &transport,
                    seq,
                    rank,
                    bucket.dtype,
                    bucket.shape_sig,
                    op,
                    bucket.flat_bytes,
                )?;
                let mut offset = 0usize;
                for (tensor, byte_len) in &bucket.entries {
                    let end = offset.checked_add(*byte_len).ok_or_else(|| {
                        FireError::BackendError(
                            "all_reduce_coalesced: slice offset overflow".into(),
                        )
                    })?;
                    let slice = reduced.get(offset..end).ok_or_else(|| {
                        FireError::ShapeMismatch(format!(
                            "all_reduce_coalesced: reduced buffer ({} B) shorter than expected slice {offset}..{end}",
                            reduced.len()
                        ))
                    })?;
                    write_tensor_bytes_inplace(tensor, slice)?;
                    offset = end;
                }
                Ok(())
            })();
            if let Err(err) = step_res {
                drain_remaining_seqs(&transport, &seqs[idx + 1..]);
                return Err(err);
            }
        }
        Ok(())
    })
}

fn encode_tensor_list_header(tensors: &[Tensor]) -> FireResult<Vec<u8>> {
    let count = u32::try_from(tensors.len())
        .map_err(|_| FireError::InvalidArgument("all_gather_coalesced: too many tensors".into()))?;
    let mut header = Vec::new();
    header.extend_from_slice(&count.to_le_bytes());
    for t in tensors {
        header.push(t.dtype().to_u8());
        let ndim = u32::try_from(t.rank()).map_err(|_| {
            FireError::InvalidArgument("all_gather_coalesced: tensor rank overflow".into())
        })?;
        header.extend_from_slice(&ndim.to_le_bytes());
        for &d in t.dims() {
            header.extend_from_slice(&(d as u64).to_le_bytes());
        }
    }
    Ok(header)
}

fn validate_gathered_header(
    rank_idx: usize,
    expected_tensors: &[Tensor],
    chunk: &[u8],
) -> FireResult<()> {
    if chunk.len() < 4 {
        return Err(FireError::ShapeMismatch(format!(
            "all_gather_coalesced: truncated metadata header from rank {rank_idx}"
        )));
    }
    let count = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
    if count != expected_tensors.len() {
        return Err(FireError::ShapeMismatch(format!(
            "all_gather_coalesced: rank {rank_idx} tensor count {count} does not match expected {}",
            expected_tensors.len()
        )));
    }
    let mut pos = 4usize;
    for (idx, exp) in expected_tensors.iter().enumerate() {
        let Some(meta_end) = pos.checked_add(5) else {
            return Err(FireError::ShapeMismatch(
                "all_gather_coalesced: header offset overflow".into(),
            ));
        };
        if meta_end > chunk.len() {
            return Err(FireError::ShapeMismatch(format!(
                "all_gather_coalesced: truncated header entry {idx} from rank {rank_idx}"
            )));
        }
        let got_dtype = DType::from_u8(chunk[pos]).ok_or_else(|| {
            FireError::DTypeMismatch(format!(
                "all_gather_coalesced: unknown dtype code {} from rank {rank_idx}",
                chunk[pos]
            ))
        })?;
        if got_dtype != exp.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "all_gather_coalesced: rank {rank_idx} tensor[{idx}] dtype {got_dtype} does not match {}",
                exp.dtype()
            )));
        }
        let ndim = u32::from_le_bytes([
            chunk[pos + 1],
            chunk[pos + 2],
            chunk[pos + 3],
            chunk[pos + 4],
        ]) as usize;
        pos = meta_end;
        let Some(dims_end) = ndim.checked_mul(8).and_then(|n| pos.checked_add(n)) else {
            return Err(FireError::ShapeMismatch(
                "all_gather_coalesced: header dims overflow".into(),
            ));
        };
        if dims_end > chunk.len() {
            return Err(FireError::ShapeMismatch(format!(
                "all_gather_coalesced: truncated dims for tensor[{idx}] from rank {rank_idx}"
            )));
        }
        let mut got_dims = Vec::with_capacity(ndim);
        for i in 0..ndim {
            let off = pos + i * 8;
            let d = u64::from_le_bytes([
                chunk[off],
                chunk[off + 1],
                chunk[off + 2],
                chunk[off + 3],
                chunk[off + 4],
                chunk[off + 5],
                chunk[off + 6],
                chunk[off + 7],
            ]);
            let dim = usize::try_from(d).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "all_gather_coalesced: rank {rank_idx} tensor[{idx}] dim {d} overflows usize"
                ))
            })?;
            got_dims.push(dim);
        }
        if got_dims.as_slice() != exp.dims() {
            return Err(FireError::ShapeMismatch(format!(
                "all_gather_coalesced: rank {rank_idx} tensor[{idx}] shape {got_dims:?} does not match {:?}",
                exp.dims()
            )));
        }
        pos = dims_end;
    }
    Ok(())
}

/// Coalesces and gathers `input_list` from every rank into `output_lists`, where
/// `output_lists.len() == pg.world_size()` and `output_lists[r][i]` receives rank `r`'s
/// `input_list[i]` in place.
///
/// Mirrors `torch.distributed.all_gather_coalesced`: packs the full list into a single
/// collective round-trip while validating per-tensor dtypes and shapes across ranks.
pub fn all_gather_coalesced(
    pg: &ProcessGroup,
    output_lists: &[Vec<Tensor>],
    input_list: &[Tensor],
    async_op: bool,
) -> FireResult<Option<WorkHandle>> {
    let ws = pg.world_size();
    if output_lists.len() != ws {
        return Err(FireError::ShapeMismatch(format!(
            "all_gather_coalesced: output_lists length {} does not match world_size {ws}",
            output_lists.len()
        )));
    }
    for (r, out_row) in output_lists.iter().enumerate() {
        if out_row.len() != input_list.len() {
            return Err(FireError::ShapeMismatch(format!(
                "all_gather_coalesced: output_lists[{r}] length {} does not match input_list length {}",
                out_row.len(),
                input_list.len()
            )));
        }
        for (i, (out_t, in_t)) in out_row.iter().zip(input_list.iter()).enumerate() {
            if out_t.dtype() != in_t.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "all_gather_coalesced: output_lists[{r}][{i}] dtype {} does not match input_list[{i}] dtype {}",
                    out_t.dtype(),
                    in_t.dtype()
                )));
            }
            if out_t.dims() != in_t.dims() {
                return Err(FireError::ShapeMismatch(format!(
                    "all_gather_coalesced: output_lists[{r}][{i}] shape {:?} does not match input_list[{i}] shape {:?}",
                    out_t.dims(),
                    in_t.dims()
                )));
            }
        }
    }

    if input_list.is_empty() {
        return Ok(done_opt_async(async_op));
    }

    let mut per_tensor_bytes = Vec::with_capacity(input_list.len());
    let mut payload_bytes = 0usize;
    for t in input_list {
        let b = read_tensor_bytes(t)?;
        payload_bytes = payload_bytes.checked_add(b.len()).ok_or_else(|| {
            FireError::InvalidArgument("all_gather_coalesced: total byte length overflow".into())
        })?;
        per_tensor_bytes.push(b);
    }

    if ws == 1 {
        for (out_t, bytes) in output_lists[0].iter().zip(per_tensor_bytes.iter()) {
            write_tensor_bytes_inplace(out_t, bytes)?;
        }
        return Ok(done_opt_async(async_op));
    }

    let header = encode_tensor_list_header(input_list)?;
    let header_len = header.len();
    let total_len = header_len.checked_add(payload_bytes).ok_or_else(|| {
        FireError::InvalidArgument("all_gather_coalesced: packet length overflow".into())
    })?;
    let mut packet = Vec::with_capacity(total_len);
    packet.extend_from_slice(&header);
    let mut byte_lens = Vec::with_capacity(per_tensor_bytes.len());
    for b in per_tensor_bytes {
        byte_lens.push(b.len());
        packet.extend_from_slice(&b);
    }

    let seq = pg.next_collective_seq();
    let rank = pg.rank();
    let transport = pg.transport().clone();
    let expected_inputs: Vec<Tensor> = input_list.to_vec();
    let owned_outputs: Vec<Vec<Tensor>> = output_lists.to_vec();

    run_opt_async(async_op, move || {
        let chunks = transport_all_gather(&transport, seq, rank, DType::U8, &[total_len], packet)?;
        if chunks.len() != owned_outputs.len() {
            return Err(FireError::BackendError(format!(
                "all_gather_coalesced: received {} rank chunks, expected {}",
                chunks.len(),
                owned_outputs.len()
            )));
        }
        for (r, chunk) in chunks.iter().enumerate() {
            if chunk.len() != total_len || &chunk[..header_len] != header.as_slice() {
                validate_gathered_header(r, &expected_inputs, chunk)?;
                return Err(FireError::ShapeMismatch(format!(
                    "all_gather_coalesced: rank {r} payload length {} does not match expected {total_len}",
                    chunk.len()
                )));
            }
        }
        for (out_row, chunk) in owned_outputs.iter().zip(chunks.iter()) {
            let mut offset = header_len;
            for (out_t, &len) in out_row.iter().zip(byte_lens.iter()) {
                let end = offset + len;
                write_tensor_bytes_inplace(out_t, &chunk[offset..end])?;
                offset = end;
            }
        }
        Ok(())
    })
}

// ============================================================================
// List-based reduce_scatter
// ============================================================================

/// Reduces `input_list[r]` across all ranks using `op` and writes the reduced result for this
/// rank into `output` in place.
///
/// Mirrors `torch.distributed.reduce_scatter(output, input_list, op)` and supports both uniform
/// and per-rank non-uniform tensor shapes (including 0-D scalars and 0-element tensors).
pub fn reduce_scatter_list(
    pg: &ProcessGroup,
    output: &Tensor,
    input_list: &[Tensor],
    op: DistReduceOp,
    async_op: bool,
) -> FireResult<Option<WorkHandle>> {
    let ws = pg.world_size();
    let rank = pg.rank();
    let dtype = output.dtype();
    validate_reduce_dtype_op(dtype, op)?;

    if input_list.len() != ws {
        return Err(FireError::ShapeMismatch(format!(
            "reduce_scatter_list: input_list length {} does not match world_size {ws}",
            input_list.len()
        )));
    }
    for (idx, t) in input_list.iter().enumerate() {
        if t.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "reduce_scatter_list: input_list[{idx}] dtype {} does not match output dtype {dtype}",
                t.dtype()
            )));
        }
    }
    if input_list[rank].dims() != output.dims() {
        return Err(FireError::ShapeMismatch(format!(
            "reduce_scatter_list: input_list[{rank}] shape {:?} does not match output shape {:?}",
            input_list[rank].dims(),
            output.dims()
        )));
    }

    let mut send_chunks = Vec::with_capacity(ws);
    for t in input_list {
        send_chunks.push((t.dims().to_vec(), read_tensor_bytes(t)?));
    }

    if ws == 1 {
        write_tensor_bytes_inplace(output, &send_chunks[0].1)?;
        return Ok(done_opt_async(async_op));
    }

    let expected_recv_dims = vec![output.dims().to_vec(); ws];
    let seq = pg.next_collective_seq();
    let transport = pg.transport().clone();
    let target = output.clone();

    run_opt_async(async_op, move || {
        let received = transport_all_to_all(
            &transport,
            seq,
            rank,
            dtype,
            send_chunks,
            expected_recv_dims,
        )?;
        let slices: Vec<&[u8]> = received.iter().map(Vec::as_slice).collect();
        let reduced = reduce_slices(&slices, dtype, op)?;
        write_tensor_bytes_inplace(&target, &reduced)
    })
}

// ============================================================================
// Monitored barrier with explicit timeout
// ============================================================================

/// Synchronizes all ranks in `pg` with an explicit `timeout_ms` deadline across both `InProc`
/// and `Tcp` backends, returning [`FireError::BackendError`] if any peer fails to arrive in time.
pub fn monitored_barrier(pg: &ProcessGroup, timeout_ms: u64) -> FireResult<()> {
    if pg.world_size() == 1 {
        return Ok(());
    }
    let seq = pg.next_collective_seq();
    match pg.transport() {
        Transport::InProc(t) => t.monitored_barrier(seq, pg.rank(), timeout_ms),
        Transport::Tcp(t) => t.monitored_barrier(seq, timeout_ms),
    }
}

// ============================================================================
// Subgroup partitioning (`split_group`, `new_subgroups`)
// ============================================================================

/// Collectives-based group split mirroring `MPI_Comm_split` / `torch.distributed.split_group`.
///
/// Every rank in `pg` participates:
/// - Ranks passing `color == Some(c)` are grouped with all peers sharing `c`, ordered ascending
///   by `(key, original_rank)` (stable tie-breaking by parent rank), and receive `Ok(Some(sub_pg))`.
/// - Ranks passing `color == None` are excluded from all subgroups and receive `Ok(None)`.
pub fn split_group(
    pg: &ProcessGroup,
    color: Option<i64>,
    key: i64,
) -> FireResult<Option<ProcessGroup>> {
    let ws = pg.world_size();
    let my_rank = pg.rank();
    if ws == 1 {
        return match color {
            None => Ok(None),
            Some(_) => {
                let sub = pg.new_group(&[0])?.ok_or_else(|| {
                    FireError::BackendError(
                        "split_group: rank 0 missing from singleton group".into(),
                    )
                })?;
                Ok(Some(unwrap_new_group(sub)?))
            }
        };
    }

    // Exchange `[has_color, color, key]` as a 3-element I64 vector across all ranks.
    let mut my_meta = Vec::with_capacity(24);
    my_meta.extend_from_slice(&i64::from(color.is_some()).to_le_bytes());
    my_meta.extend_from_slice(&color.unwrap_or(0).to_le_bytes());
    my_meta.extend_from_slice(&key.to_le_bytes());

    let seq = pg.next_collective_seq();
    let gathered = transport_all_gather(pg.transport(), seq, my_rank, DType::I64, &[3], my_meta)?;
    if gathered.len() != ws {
        return Err(FireError::BackendError(format!(
            "split_group: gathered {} metadata entries, expected world_size {ws}",
            gathered.len()
        )));
    }

    let mut groups_by_color: BTreeMap<i64, Vec<(i64, usize)>> = BTreeMap::new();
    for (r, raw) in gathered.iter().enumerate() {
        if raw.len() != 24 {
            return Err(FireError::BackendError(format!(
                "split_group: malformed 24-byte metadata from rank {r} (got {} bytes)",
                raw.len()
            )));
        }
        let has_color = i64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let r_color = i64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        let r_key = i64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        if has_color != 0 {
            groups_by_color.entry(r_color).or_default().push((r_key, r));
        }
    }

    let Some(my_color) = color else {
        return Ok(None);
    };
    let members = groups_by_color.get_mut(&my_color).ok_or_else(|| {
        FireError::BackendError(format!(
            "split_group: rank {my_rank} color {my_color} missing after all_gather"
        ))
    })?;
    members.sort_unstable();
    let ordered_ranks: Vec<usize> = members.iter().map(|&(_, r)| r).collect();

    let sub = pg.new_group(&ordered_ranks)?.ok_or_else(|| {
        FireError::BackendError(format!(
            "split_group: rank {my_rank} missing from constructed subgroup {ordered_ranks:?}"
        ))
    })?;
    Ok(Some(unwrap_new_group(sub)?))
}

/// Partitions `0..pg.world_size()` into contiguous subgroups of `group_size` ranks and returns
/// the subgroup containing `pg.rank()`.
///
/// Mirrors `torch.distributed.new_subgroups`: requires `group_size >= 1` and
/// `pg.world_size() % group_size == 0`.
pub fn new_subgroups(pg: &ProcessGroup, group_size: usize) -> FireResult<ProcessGroup> {
    let ws = pg.world_size();
    if group_size == 0 {
        return Err(FireError::InvalidArgument(
            "new_subgroups: group_size must be >= 1".into(),
        ));
    }
    if !ws.is_multiple_of(group_size) {
        return Err(FireError::InvalidArgument(format!(
            "new_subgroups: world_size ({ws}) must be divisible by group_size ({group_size})"
        )));
    }
    let start = (pg.rank() / group_size) * group_size;
    let ranks: Vec<usize> = (start..start + group_size).collect();
    let sub = pg.new_group(&ranks)?.ok_or_else(|| {
        FireError::BackendError(format!(
            "new_subgroups: rank {} missing from contiguous subgroup {ranks:?}",
            pg.rank()
        ))
    })?;
    unwrap_new_group(sub)
}

// ============================================================================
// Variable-length raw-byte collectives (backing Python object collectives)
// ============================================================================

/// Broadcasts an arbitrary-length raw byte slice from rank `src` to all ranks in `pg`.
///
/// Exchanges a 1-element `I64` byte length first, followed by a `U8` payload when non-empty.
pub fn broadcast_bytes(pg: &ProcessGroup, payload: &[u8], src: usize) -> FireResult<Vec<u8>> {
    let ws = pg.world_size();
    if src >= ws {
        return Err(FireError::OutOfBounds(format!(
            "broadcast_bytes: src rank {src} out of bounds for world_size {ws}"
        )));
    }
    if ws == 1 {
        return Ok(payload.to_vec());
    }

    let len_bytes = if pg.rank() == src {
        let len_i64 = i64::try_from(payload.len()).map_err(|_| {
            FireError::InvalidArgument("broadcast_bytes: payload exceeds i64".into())
        })?;
        len_i64.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    let bcast_len = transport_broadcast(pg, DType::I64, &[1], src, len_bytes)?;
    let byte_len = decode_i64_len(&bcast_len, "broadcast_bytes")?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }

    let send_data = if pg.rank() == src {
        payload.to_vec()
    } else {
        Vec::new()
    };
    transport_broadcast(pg, DType::U8, &[byte_len], src, send_data)
}

/// Gathers variable-length raw byte payloads from every rank to all ranks in `pg`.
///
/// Exchanges 1-element `I64` byte lengths via `all_gather` first, then exchanges padded `U8`
/// buffers of length `max_len` (handling all-empty payloads without a second round-trip).
pub fn all_gather_bytes(pg: &ProcessGroup, payload: &[u8]) -> FireResult<Vec<Vec<u8>>> {
    let ws = pg.world_size();
    if ws == 1 {
        return Ok(vec![payload.to_vec()]);
    }

    let my_len = i64::try_from(payload.len())
        .map_err(|_| FireError::InvalidArgument("all_gather_bytes: payload exceeds i64".into()))?;
    let seq_len = pg.next_collective_seq();
    let raw_lens = transport_all_gather(
        pg.transport(),
        seq_len,
        pg.rank(),
        DType::I64,
        &[1],
        my_len.to_le_bytes().to_vec(),
    )?;
    let mut lengths = Vec::with_capacity(ws);
    for raw in &raw_lens {
        lengths.push(decode_i64_len(raw, "all_gather_bytes")?);
    }

    let max_len = lengths.iter().copied().max().unwrap_or(0);
    if max_len == 0 {
        return Ok(vec![Vec::new(); ws]);
    }

    let mut padded = vec![0u8; max_len];
    padded[..payload.len()].copy_from_slice(payload);
    let seq_data = pg.next_collective_seq();
    let mut gathered = transport_all_gather(
        pg.transport(),
        seq_data,
        pg.rank(),
        DType::U8,
        &[max_len],
        padded,
    )?;
    for (buf, len) in gathered.iter_mut().zip(lengths) {
        buf.truncate(len);
    }
    Ok(gathered)
}

/// Gathers variable-length raw byte payloads from every rank onto destination rank `dst`.
///
/// Returns `Ok(Some(payloads))` on rank `dst` and `Ok(None)` on all non-destination ranks.
pub fn gather_bytes(
    pg: &ProcessGroup,
    payload: &[u8],
    dst: usize,
) -> FireResult<Option<Vec<Vec<u8>>>> {
    let ws = pg.world_size();
    if dst >= ws {
        return Err(FireError::OutOfBounds(format!(
            "gather_bytes: dst rank {dst} out of bounds for world_size {ws}"
        )));
    }
    if ws == 1 {
        return Ok(Some(vec![payload.to_vec()]));
    }

    let my_len = i64::try_from(payload.len())
        .map_err(|_| FireError::InvalidArgument("gather_bytes: payload exceeds i64".into()))?;
    let my_dst = i64::try_from(dst)
        .map_err(|_| FireError::InvalidArgument("gather_bytes: dst rank exceeds i64".into()))?;
    let mut meta = Vec::with_capacity(16);
    meta.extend_from_slice(&my_len.to_le_bytes());
    meta.extend_from_slice(&my_dst.to_le_bytes());

    let seq_len = pg.next_collective_seq();
    let raw_meta =
        transport_all_gather(pg.transport(), seq_len, pg.rank(), DType::I64, &[2], meta)?;
    if raw_meta.len() != ws {
        return Err(FireError::BackendError(format!(
            "gather_bytes: gathered {} metadata entries, expected world_size {ws}",
            raw_meta.len()
        )));
    }
    let mut lengths = Vec::with_capacity(ws);
    for (r, raw) in raw_meta.iter().enumerate() {
        if raw.len() != 16 {
            return Err(FireError::ShapeMismatch(format!(
                "gather_bytes: expected 16-byte metadata from rank {r}, got {} bytes",
                raw.len()
            )));
        }
        lengths.push(decode_i64_len(&raw[..8], "gather_bytes")?);
        let peer_dst = decode_i64_len(&raw[8..16], "gather_bytes")?;
        if peer_dst != dst {
            return Err(FireError::InvalidArgument(format!(
                "gather_bytes: dst rank mismatch (rank {} has dst={dst}, rank {r} has dst={peer_dst})",
                pg.rank()
            )));
        }
    }

    let max_len = lengths.iter().copied().max().unwrap_or(0);
    if max_len == 0 {
        return Ok(if pg.rank() == dst {
            Some(vec![Vec::new(); ws])
        } else {
            None
        });
    }

    let mut padded = vec![0u8; max_len];
    padded[..payload.len()].copy_from_slice(payload);
    let seq_data = pg.next_collective_seq();
    let maybe_gathered = transport_gather(
        pg.transport(),
        seq_data,
        pg.rank(),
        DType::U8,
        &[max_len],
        dst,
        padded,
    )?;
    Ok(maybe_gathered.map(|mut chunks| {
        for (buf, len) in chunks.iter_mut().zip(lengths) {
            buf.truncate(len);
        }
        chunks
    }))
}

/// Scatters variable-length raw byte payloads from `scatter_list` on rank `src` so each rank `r`
/// receives `scatter_list[r]`.
///
/// On `pg.rank() == src`, `scatter_list` must be `Some` with length `pg.world_size()`. On
/// non-source ranks, `scatter_list` is ignored.
pub fn scatter_bytes(
    pg: &ProcessGroup,
    scatter_list: Option<&[Vec<u8>]>,
    src: usize,
) -> FireResult<Vec<u8>> {
    let ws = pg.world_size();
    let rank = pg.rank();
    if src >= ws {
        return Err(FireError::OutOfBounds(format!(
            "scatter_bytes: src rank {src} out of bounds for world_size {ws}"
        )));
    }

    let (len_chunks, data_chunks): (PeerChunks, PeerChunks) = if rank == src {
        let Some(list) = scatter_list else {
            return Err(FireError::InvalidArgument(format!(
                "scatter_bytes: source rank {src} requires scatter_list to be Some"
            )));
        };
        if list.len() != ws {
            return Err(FireError::ShapeMismatch(format!(
                "scatter_bytes: scatter_list length {} does not match world_size {ws}",
                list.len()
            )));
        }
        let mut l_chunks = Vec::with_capacity(ws);
        let mut d_chunks = Vec::with_capacity(ws);
        for item in list {
            let item_len = i64::try_from(item.len()).map_err(|_| {
                FireError::InvalidArgument("scatter_bytes: payload exceeds i64".into())
            })?;
            l_chunks.push((vec![1], item_len.to_le_bytes().to_vec()));
            d_chunks.push((vec![item.len()], item.clone()));
        }
        (l_chunks, d_chunks)
    } else {
        (Vec::new(), Vec::new())
    };

    if ws == 1 {
        return Ok(data_chunks
            .into_iter()
            .next()
            .map(|(_, bytes)| bytes)
            .unwrap_or_default());
    }

    let my_len_bytes = transport_scatter(pg, DType::I64, &[1], src, len_chunks)?;
    let my_len = decode_i64_len(&my_len_bytes, "scatter_bytes")?;
    transport_scatter(pg, DType::U8, &[my_len], src, data_chunks)
}

/// Sends a variable-length raw byte payload point-to-point from `pg.rank()` to `dst`
/// as a single atomic `DType::U8` P2P frame `[payload.len()]`.
pub fn send_bytes(pg: &ProcessGroup, payload: &[u8], dst: usize) -> FireResult<()> {
    let ws = pg.world_size();
    if dst >= ws {
        return Err(FireError::OutOfBounds(format!(
            "send_bytes: dst rank {dst} out of bounds for world_size {ws}"
        )));
    }
    match pg.transport() {
        Transport::InProc(t) => t.send(
            pg.rank(),
            dst,
            DType::U8,
            vec![payload.len()],
            payload.to_vec(),
        ),
        Transport::Tcp(t) => t.send(dst, DType::U8, &[payload.len()], payload),
    }
}

/// Receives a variable-length raw byte payload sent via [`send_bytes`] from `src`
/// as a single atomic `DType::U8` P2P frame.
pub fn recv_bytes(pg: &ProcessGroup, src: usize) -> FireResult<Vec<u8>> {
    let ws = pg.world_size();
    if src >= ws {
        return Err(FireError::OutOfBounds(format!(
            "recv_bytes: src rank {src} out of bounds for world_size {ws}"
        )));
    }
    match pg.transport() {
        Transport::InProc(t) => t.recv_varlen_u8(pg.rank(), src),
        Transport::Tcp(t) => t.recv_varlen_u8(src),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError};

    use crate::collectives::all_reduce;
    use crate::group::{DistBackend, DistReduceOp, ProcessGroup};

    use super::{
        all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes,
        gather_bytes, monitored_barrier, new_subgroups, recv_bytes, reduce, reduce_scatter_list,
        scatter_bytes, send_bytes, split_group,
    };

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
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= tol, "idx {i}: actual={a}, expected={e}");
        }
    }

    #[test]
    fn reduce_single_dst_all_ops_and_async_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let inputs = Arc::new(vec![
                vec![1.0f32, -2.0, 4.0, 3.0],
                vec![2.0f32, 5.0, -1.0, 2.0],
                vec![3.0f32, 0.0, 3.0, -1.0],
            ]);

            let results = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let mut per_op = Vec::new();
                for (op_idx, op) in [
                    DistReduceOp::Sum,
                    DistReduceOp::Avg,
                    DistReduceOp::Min,
                    DistReduceOp::Max,
                    DistReduceOp::Product,
                ]
                .into_iter()
                .enumerate()
                {
                    let dst = op_idx % 3;
                    let async_op = op_idx % 2 == 1;
                    let t = Tensor::from_f32(&inputs[r], &[2, 2], Device::Cpu).unwrap();
                    let handle = reduce(&pg, &t, dst, op, async_op).unwrap();
                    if async_op {
                        let w = handle.expect("async reduce must return Some(WorkHandle)");
                        w.wait().unwrap();
                    } else {
                        assert!(handle.is_none());
                    }
                    per_op.push((dst, t.to_f32_vec().unwrap()));
                }
                per_op
            });

            let expected_ops = [
                vec![6.0f32, 3.0, 6.0, 4.0],       // Sum
                vec![2.0f32, 1.0, 2.0, 4.0 / 3.0], // Avg
                vec![1.0f32, -2.0, -1.0, -1.0],    // Min
                vec![3.0f32, 5.0, 4.0, 3.0],       // Max
                vec![6.0f32, 0.0, -12.0, -6.0],    // Product
            ];
            let orig = [
                vec![1.0f32, -2.0, 4.0, 3.0],
                vec![2.0f32, 5.0, -1.0, 2.0],
                vec![3.0f32, 0.0, 3.0, -1.0],
            ];

            for (r, rank_out) in results.iter().enumerate() {
                for (op_idx, (dst, vals)) in rank_out.iter().enumerate() {
                    if r == *dst {
                        assert_close(vals, &expected_ops[op_idx], 1e-5);
                    } else {
                        // Non-destination ranks remain untouched.
                        assert_close(vals, &orig[r], 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn all_reduce_coalesced_homogeneous_and_mixed_dtypes_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let t_f32_a = Tensor::from_f32(&[r + 1.0, r + 2.0], &[2], Device::Cpu).unwrap();
                let t_i64 = Tensor::from_i64(&[(pg.rank() as i64 + 1) * 10, -5], &[2], Device::Cpu)
                    .unwrap();
                let t_f32_b =
                    Tensor::from_f32(&[r * 2.0, r * 2.0 + 1.0, 3.0], &[3], Device::Cpu).unwrap();

                let work = all_reduce_coalesced(
                    &pg,
                    &[t_f32_a.clone(), t_i64.clone(), t_f32_b.clone()],
                    DistReduceOp::Sum,
                    true,
                )
                .unwrap()
                .expect("async_op=true returns handle");
                work.wait().unwrap();

                // Empty list is a valid no-op.
                assert!(all_reduce_coalesced(&pg, &[], DistReduceOp::Sum, false)
                    .unwrap()
                    .is_none());

                (
                    t_f32_a.to_f32_vec().unwrap(),
                    t_i64.to_i64_vec().unwrap(),
                    t_f32_b.to_f32_vec().unwrap(),
                )
            });

            for (a, i, b) in res {
                assert_close(&a, &[6.0, 9.0], 1e-5);
                assert_eq!(i, vec![60, -15]);
                assert_close(&b, &[6.0, 9.0, 9.0], 1e-5);
            }
        }
    }

    #[test]
    fn all_gather_coalesced_mixed_dtypes_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                let in_a =
                    Tensor::from_f32(&[r as f32 + 0.5, r as f32 + 1.5], &[2], Device::Cpu).unwrap();
                let in_b = Tensor::from_i64(&[(r as i64) * 100], &[1], Device::Cpu).unwrap();
                let out_lists: Vec<Vec<Tensor>> = (0..3)
                    .map(|_| {
                        vec![
                            Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap(),
                            Tensor::zeros(&[1], DType::I64, Device::Cpu).unwrap(),
                        ]
                    })
                    .collect();

                let h = all_gather_coalesced(&pg, &out_lists, &[in_a, in_b], true)
                    .unwrap()
                    .expect("async handle");
                h.wait().unwrap();

                let mut out_a = Vec::new();
                let mut out_b = Vec::new();
                for row in &out_lists {
                    out_a.push(row[0].to_f32_vec().unwrap());
                    out_b.push(row[1].to_i64_vec().unwrap());
                }
                (out_a, out_b)
            });

            let exp_a = vec![vec![0.5, 1.5], vec![1.5, 2.5], vec![2.5, 3.5]];
            let exp_b = vec![vec![0], vec![100], vec![200]];
            for (got_a, got_b) in res {
                assert_eq!(got_a, exp_a);
                assert_eq!(got_b, exp_b);
            }
        }
    }

    #[test]
    fn reduce_scatter_list_uniform_and_non_uniform_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                let base = (r as f32) + 1.0;

                // Non-uniform per-rank output shapes: rank 0 gets [2], rank 1 gets [3], rank 2 gets [1].
                let in_list = vec![
                    Tensor::from_f32(&[base, base * 2.0], &[2], Device::Cpu).unwrap(),
                    Tensor::from_f32(&[base, base + 1.0, base + 2.0], &[3], Device::Cpu).unwrap(),
                    Tensor::from_f32(&[base * 10.0], &[1], Device::Cpu).unwrap(),
                ];
                let my_len = [2usize, 3, 1][r];
                let out_sum = Tensor::zeros(&[my_len], DType::F32, Device::Cpu).unwrap();
                reduce_scatter_list(&pg, &out_sum, &in_list, DistReduceOp::Sum, false).unwrap();

                let out_avg = Tensor::zeros(&[my_len], DType::F32, Device::Cpu).unwrap();
                let w = reduce_scatter_list(&pg, &out_avg, &in_list, DistReduceOp::Avg, true)
                    .unwrap()
                    .expect("async handle");
                w.wait().unwrap();

                (out_sum.to_f32_vec().unwrap(), out_avg.to_f32_vec().unwrap())
            });

            // base sums over ranks 0..3: 1 + 2 + 3 = 6; avg = 2.
            assert_close(&res[0].0, &[6.0, 12.0], 1e-5);
            assert_close(&res[0].1, &[2.0, 4.0], 1e-5);
            assert_close(&res[1].0, &[6.0, 9.0, 12.0], 1e-5);
            assert_close(&res[1].1, &[2.0, 3.0, 4.0], 1e-5);
            assert_close(&res[2].0, &[60.0], 1e-5);
            assert_close(&res[2].1, &[20.0], 1e-5);
        }
    }

    #[test]
    fn monitored_barrier_success_and_timeout_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // Happy path: all ranks enter barrier and continue with collectives.
            let groups = make_groups(backend, 3);
            let out = run_ranks(groups, |pg| {
                monitored_barrier(&pg, 3_000).unwrap();
                let t = Tensor::from_f32(&[pg.rank() as f32 + 1.0], &[1], Device::Cpu).unwrap();
                all_reduce(&pg, &t, DistReduceOp::Sum, false).unwrap();
                t.to_f32_vec().unwrap()[0]
            });
            assert_close(&out, &[6.0, 6.0, 6.0], 1e-5);

            // Timeout path: rank 0 enters monitored_barrier with short timeout while rank 1 stalls.
            let pair = make_groups(backend, 2);
            let pg0 = Arc::clone(&pair[0]);
            let pg1 = Arc::clone(&pair[1]);
            let t0 = Instant::now();
            let err = monitored_barrier(&pg0, 60).expect_err("stalled peer must trigger timeout");
            let elapsed = t0.elapsed();
            assert!(
                matches!(err, FireError::BackendError(ref msg) if msg.contains("timed out")),
                "unexpected error: {err:?}"
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "monitored_barrier took too long to time out: {elapsed:?}"
            );
            drop(pg1);
            drop(pg0);
        }
    }

    #[test]
    fn split_group_and_new_subgroups_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // 1. `new_subgroups` partitions 4 ranks into [0, 1] and [2, 3].
            let groups = make_groups(backend, 4);
            let sub_res = run_ranks(groups, |pg| {
                assert!(matches!(
                    new_subgroups(&pg, 0),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    new_subgroups(&pg, 3),
                    Err(FireError::InvalidArgument(_))
                ));
                let sub = Arc::new(new_subgroups(&pg, 2).unwrap());
                let t = Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();
                (
                    sub.rank(),
                    sub.world_size(),
                    sub.global_ranks(),
                    t.to_f32_vec().unwrap()[0],
                )
            });

            // Group [0, 1]: 1 + 2 = 3; Group [2, 3]: 3 + 4 = 7.
            assert_eq!(sub_res[0], (0, 2, vec![0, 1], 3.0));
            assert_eq!(sub_res[1], (1, 2, vec![0, 1], 3.0));
            assert_eq!(sub_res[2], (0, 2, vec![2, 3], 7.0));
            assert_eq!(sub_res[3], (1, 2, vec![2, 3], 7.0));

            // 2. `split_group` with color=None exclusion and custom key rank reordering.
            // Rank 0: color=Some(10), key=20
            // Rank 1: color=None (excluded)
            // Rank 2: color=Some(10), key=5  -> becomes sub-rank 0
            // Rank 3: color=Some(10), key=20 -> tie-breaks after rank 0 -> becomes sub-rank 2
            let groups2 = make_groups(backend, 4);
            let split_res = run_ranks(groups2, |pg| {
                let (color, key) = match pg.rank() {
                    0 => (Some(10), 20),
                    1 => (None, 0),
                    2 => (Some(10), 5),
                    3 => (Some(10), 20),
                    _ => unreachable!(),
                };
                match split_group(&pg, color, key).unwrap() {
                    None => None,
                    Some(sub_raw) => {
                        let sub = Arc::new(sub_raw);
                        // Broadcast from sub-rank 0 (which must be parent rank 2).
                        let payload = broadcast_bytes(
                            &sub,
                            format!("from_parent_{}", pg.rank()).as_bytes(),
                            0,
                        )
                        .unwrap();
                        Some((sub.rank(), sub.world_size(), sub.global_ranks(), payload))
                    }
                }
            });

            assert!(split_res[1].is_none());
            assert_eq!(
                split_res[2],
                Some((0, 3, vec![2, 0, 3], b"from_parent_2".to_vec()))
            );
            assert_eq!(
                split_res[0],
                Some((1, 3, vec![2, 0, 3], b"from_parent_2".to_vec()))
            );
            assert_eq!(
                split_res[3],
                Some((2, 3, vec![2, 0, 3], b"from_parent_2".to_vec()))
            );
        }
    }

    #[test]
    fn variable_length_byte_collectives_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();

                // 1. broadcast_bytes: non-empty from src=2, then empty from src=1.
                let src2_msg = if r == 2 {
                    vec![0x00, 0xFF, 0x10, 0x42, 0x7F]
                } else {
                    b"ignored".to_vec()
                };
                let got_bcast = broadcast_bytes(&pg, &src2_msg, 2).unwrap();
                let got_bcast_empty = broadcast_bytes(&pg, &[], 1).unwrap();

                // 2. all_gather_bytes: mixed lengths including 0-byte payload, plus all-empty case.
                let my_payload: Vec<u8> = match r {
                    0 => Vec::new(),
                    1 => b"hello distributed".to_vec(),
                    2 => vec![9u8; 300],
                    _ => unreachable!(),
                };
                let all_g = all_gather_bytes(&pg, &my_payload).unwrap();
                let all_g_empty = all_gather_bytes(&pg, &[]).unwrap();

                // 3. gather_bytes to dst=1 (mixed lengths + all-empty).
                let g1 = gather_bytes(&pg, &my_payload, 1).unwrap();
                let g_empty = gather_bytes(&pg, &[], 0).unwrap();

                // 4. scatter_bytes from src=2 with mixed lengths including 0-byte payload.
                let scatter_src = if r == 2 {
                    Some(vec![
                        b"rank_zero_payload".to_vec(),
                        Vec::new(),
                        vec![0xDE, 0xAD, 0xBE, 0xEF],
                    ])
                } else {
                    None
                };
                let scattered = scatter_bytes(&pg, scatter_src.as_deref(), 2).unwrap();

                // 5. send_bytes / recv_bytes point-to-point (including 0-byte payload).
                let p2p_got = match r {
                    0 => {
                        send_bytes(&pg, b"p2p_var_len_msg", 2).unwrap();
                        send_bytes(&pg, &[], 2).unwrap();
                        Vec::new()
                    }
                    2 => {
                        let first = recv_bytes(&pg, 0).unwrap();
                        let second = recv_bytes(&pg, 0).unwrap();
                        assert!(second.is_empty());
                        first
                    }
                    _ => Vec::new(),
                };

                (
                    got_bcast,
                    got_bcast_empty,
                    all_g,
                    all_g_empty,
                    g1,
                    g_empty,
                    scattered,
                    p2p_got,
                )
            });

            let expected_all_g = vec![Vec::new(), b"hello distributed".to_vec(), vec![9u8; 300]];
            let expected_empty = vec![Vec::new(), Vec::new(), Vec::new()];
            let expected_scatter = [
                b"rank_zero_payload".to_vec(),
                Vec::new(),
                vec![0xDE, 0xAD, 0xBE, 0xEF],
            ];

            for (r, item) in res.iter().enumerate() {
                assert_eq!(item.0, vec![0x00, 0xFF, 0x10, 0x42, 0x7F]);
                assert!(item.1.is_empty());
                assert_eq!(item.2, expected_all_g);
                assert_eq!(item.3, expected_empty);
                if r == 1 {
                    assert_eq!(item.4, Some(expected_all_g.clone()));
                } else {
                    assert_eq!(item.4, None);
                }
                if r == 0 {
                    assert_eq!(item.5, Some(expected_empty.clone()));
                } else {
                    assert_eq!(item.5, None);
                }
                assert_eq!(item.6, expected_scatter[r]);
            }
            assert_eq!(res[2].7, b"p2p_var_len_msg".to_vec());
        }
    }

    #[test]
    fn split_group_multi_color_large_coalesced_and_validation_errors() {
        // 1. Multi-color split_group: even ranks [0, 2] vs odd ranks [1, 3] concurrently.
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 4);
            let out = run_ranks(groups, |pg| {
                let color = Some((pg.rank() % 2) as i64);
                let sub = Arc::new(split_group(&pg, color, pg.rank() as i64).unwrap().unwrap());
                let t = Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();
                (sub.rank(), sub.global_ranks(), t.to_f32_vec().unwrap()[0])
            });
            // Even ranks 0, 2 -> values 1 + 3 = 4; Odd ranks 1, 3 -> values 2 + 4 = 6.
            assert_eq!(out[0], (0, vec![0, 2], 4.0));
            assert_eq!(out[2], (1, vec![0, 2], 4.0));
            assert_eq!(out[1], (0, vec![1, 3], 6.0));
            assert_eq!(out[3], (1, vec![1, 3], 6.0));
        }

        // 2. Large coalesced all_reduce over TCP exercises the ring all-reduce path (>= 4096 elems).
        let tcp_groups = make_groups(DistBackend::Tcp, 3);
        let large_res = run_ranks(tcp_groups, |pg| {
            let r = pg.rank() as f32 + 1.0;
            let t1 = Tensor::full(&[2500], r, Device::Cpu).unwrap();
            let t2 = Tensor::full(&[2500], r * 2.0, Device::Cpu).unwrap();
            all_reduce_coalesced(&pg, &[t1.clone(), t2.clone()], DistReduceOp::Avg, false).unwrap();
            (
                t1.to_f32_vec().unwrap()[0],
                t1.to_f32_vec().unwrap()[2499],
                t2.to_f32_vec().unwrap()[0],
                t2.to_f32_vec().unwrap()[2499],
            )
        });
        for (a0, a1, b0, b1) in large_res {
            assert_close(&[a0, a1, b0, b1], &[2.0, 2.0, 4.0, 4.0], 1e-5);
        }

        // 3. Cross-rank dtype mismatch in all_gather_coalesced returns DTypeMismatch on both ranks.
        let pair = make_groups(DistBackend::InProc, 2);
        let mismatch = run_ranks(pair, |pg| {
            let (in_t, out_dt) = if pg.rank() == 0 {
                (
                    Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu).unwrap(),
                    DType::F32,
                )
            } else {
                (
                    Tensor::from_i32(&[1, 2], &[2], Device::Cpu).unwrap(),
                    DType::I32,
                )
            };
            let outs = vec![
                vec![Tensor::zeros(&[2], out_dt, Device::Cpu).unwrap()],
                vec![Tensor::zeros(&[2], out_dt, Device::Cpu).unwrap()],
            ];
            all_gather_coalesced(&pg, &outs, &[in_t], false).err()
        });
        assert!(matches!(mismatch[0], Some(FireError::DTypeMismatch(_))));
        assert!(matches!(mismatch[1], Some(FireError::DTypeMismatch(_))));

        // 4. Singleton world_size == 1 fast paths & bounds validation.
        let single = ProcessGroup::init_inproc(1).unwrap();
        let pg = &single[0];
        let t = Tensor::from_f32(&[3.5], &[1], Device::Cpu).unwrap();
        assert!(reduce(pg, &t, 0, DistReduceOp::Sum, false)
            .unwrap()
            .is_none());
        assert!(matches!(
            reduce(pg, &t, 1, DistReduceOp::Sum, false),
            Err(FireError::OutOfBounds(_))
        ));
        let bool_t = Tensor::from_bool(&[true], &[1], Device::Cpu).unwrap();
        assert!(matches!(
            reduce(pg, &bool_t, 0, DistReduceOp::Avg, false),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(monitored_barrier(pg, 10).is_ok());
        assert_eq!(broadcast_bytes(pg, b"solo", 0).unwrap(), b"solo");
        assert_eq!(
            all_gather_bytes(pg, b"solo").unwrap(),
            vec![b"solo".to_vec()]
        );
        assert_eq!(
            gather_bytes(pg, b"solo", 0).unwrap(),
            Some(vec![b"solo".to_vec()])
        );
        assert_eq!(
            scatter_bytes(pg, Some(&[b"solo".to_vec()]), 0).unwrap(),
            b"solo"
        );
        assert!(matches!(
            scatter_bytes(pg, None, 0),
            Err(FireError::InvalidArgument(_))
        ));
        send_bytes(pg, b"self_msg", 0).unwrap();
        assert_eq!(recv_bytes(pg, 0).unwrap(), b"self_msg");
    }

    #[test]
    fn monitored_barrier_timeout_aborts_waiting_and_late_peers_and_u64_max_no_panic() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // 1. `u64::MAX` timeout must never panic on deadline arithmetic.
            let groups = make_groups(backend, 2);
            let res = run_ranks(groups, |pg| monitored_barrier(&pg, u64::MAX));
            assert!(res.into_iter().all(|r| r.is_ok()));

            // 2. 3 ranks: rank 0 uses 60ms timeout, rank 1 uses 5000ms timeout, rank 2 stalls.
            //    Rank 0 times out and aborts rank 1 immediately; rank 2 arriving late also aborts.
            let trio = make_groups(backend, 3);
            let pg0 = Arc::clone(&trio[0]);
            let pg1 = Arc::clone(&trio[1]);
            let pg2 = Arc::clone(&trio[2]);

            let t0 = Instant::now();
            let h1 = thread::spawn(move || monitored_barrier(&pg1, 5_000));
            let err0 = monitored_barrier(&pg0, 60).expect_err("rank 0 must time out");
            let err1 = h1
                .join()
                .expect("rank 1 thread panicked")
                .expect_err("rank 1 must abort");
            let elapsed = t0.elapsed();

            assert!(matches!(err0, FireError::BackendError(ref m) if m.contains("timed out")));
            assert!(matches!(err1, FireError::BackendError(ref m) if m.contains("timed out")));
            assert!(
                elapsed < Duration::from_secs(2),
                "monitored_barrier abort took too long on {backend:?}: {elapsed:?}"
            );

            // Late-arriving rank 2 must observe the aborted barrier immediately instead of blocking.
            let t_late = Instant::now();
            let err2 = monitored_barrier(&pg2, 5_000).expect_err("late rank 2 must abort");
            assert!(matches!(err2, FireError::BackendError(ref m) if m.contains("timed out")));
            assert!(
                t_late.elapsed() < Duration::from_secs(1),
                "late rank 2 blocked too long on {backend:?}: {:?}",
                t_late.elapsed()
            );
        }
    }

    #[test]
    fn all_reduce_coalesced_mismatch_validation_and_tcp_seq_gate_recovery() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // 1. Same total numel (6) but mismatched per-bucket tensor counts/shapes:
            //    rank 0 passes [F32([2,2]), F32([2])], rank 1 passes [F32([6])].
            let pair = make_groups(backend, 2);
            let res = run_ranks(pair, |pg| {
                let err = if pg.rank() == 0 {
                    let a = Tensor::full(&[2, 2], 1.0, Device::Cpu).unwrap();
                    let b = Tensor::full(&[2], 2.0, Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a, b], DistReduceOp::Sum, false).err()
                } else {
                    let a = Tensor::full(&[6], 3.0, Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a], DistReduceOp::Sum, false).err()
                };
                // Subsequent collective must still succeed cleanly.
                let ok_t = Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(&pg, &ok_t, DistReduceOp::Sum, false).unwrap();
                (err, ok_t.to_f32_vec().unwrap()[0])
            });
            for (err, val) in res {
                assert!(
                    matches!(err, Some(FireError::ShapeMismatch(_))),
                    "got {err:?}"
                );
                assert_close(&[val], &[3.0], 1e-6);
            }

            // 2. Multi-bucket mismatch (2 buckets on both ranks, Bucket 0 fails) must drain
            //    unconsumed `seqs[1..]` so `TcpTransport::seq_gate` does not deadlock on follow-up!
            let pair2 = make_groups(backend, 2);
            let res2 = run_ranks(pair2, |pg| {
                let err = if pg.rank() == 0 {
                    let a = Tensor::full(&[2], 1.0, Device::Cpu).unwrap();
                    let b = Tensor::from_i64(&[10, 20], &[2], Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a, b], DistReduceOp::Sum, false).err()
                } else {
                    let a = Tensor::from_i64(&[10, 20], &[2], Device::Cpu).unwrap();
                    let b = Tensor::full(&[2], 2.0, Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a, b], DistReduceOp::Sum, false).err()
                };
                let ok_t = Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                all_reduce(&pg, &ok_t, DistReduceOp::Sum, false).unwrap();
                (err, ok_t.to_f32_vec().unwrap()[0])
            });
            for (err, val) in res2 {
                assert!(
                    matches!(err, Some(FireError::DTypeMismatch(_))),
                    "got {err:?}"
                );
                assert_close(&[val], &[3.0], 1e-6);
            }

            // 3. Different bucket counts (2 buckets vs 1 bucket) must fail cleanly on Bucket 0
            //    and (on TCP) still recover `seq_gate` via `skip_seq` for subsequent collectives.
            let pair3 = make_groups(backend, 2);
            let res3 = run_ranks(pair3, move |pg| {
                let err = if pg.rank() == 0 {
                    let a = Tensor::full(&[2], 1.0, Device::Cpu).unwrap();
                    let b = Tensor::from_i64(&[10, 20], &[2], Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a, b], DistReduceOp::Sum, false).err()
                } else {
                    let a = Tensor::full(&[2], 2.0, Device::Cpu).unwrap();
                    all_reduce_coalesced(&pg, &[a], DistReduceOp::Sum, false).err()
                };
                let follow_up = if backend == DistBackend::Tcp {
                    let ok_t =
                        Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&pg, &ok_t, DistReduceOp::Sum, false).unwrap();
                    Some(ok_t.to_f32_vec().unwrap()[0])
                } else {
                    None
                };
                (err, follow_up)
            });
            for (err, follow_up) in res3 {
                assert!(
                    matches!(err, Some(FireError::ShapeMismatch(_))),
                    "got {err:?}"
                );
                if let Some(val) = follow_up {
                    assert_close(&[val], &[3.0], 1e-6);
                }
            }
        }
    }

    #[test]
    fn gather_bytes_empty_payload_rejects_mismatched_dst() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let pair = make_groups(backend, 2);
            let errs = run_ranks(pair, |pg| {
                let dst = pg.rank(); // rank 0 passes dst=0, rank 1 passes dst=1
                gather_bytes(&pg, &[], dst).err()
            });
            assert!(matches!(errs[0], Some(FireError::InvalidArgument(_))));
            assert!(matches!(errs[1], Some(FireError::InvalidArgument(_))));
        }
    }

    #[test]
    fn concurrent_send_recv_bytes_atomic_no_interleaving() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let pair = make_groups(backend, 2);
            let pg0 = Arc::clone(&pair[0]);
            let pg1 = Arc::clone(&pair[1]);

            let num_threads = 4usize;
            let msgs_per_thread = 12usize;
            let mut expected: Vec<Vec<u8>> = Vec::with_capacity(num_threads * msgs_per_thread);
            for tid in 0..num_threads {
                for idx in 0..msgs_per_thread {
                    if idx % 4 == 0 {
                        expected.push(Vec::new());
                    } else {
                        let len = (tid + 1) * 37 + idx * 19;
                        let tag = ((tid * 16 + idx) as u8).wrapping_add(1);
                        expected.push(vec![tag; len]);
                    }
                }
            }

            let mut send_handles = Vec::with_capacity(num_threads);
            for tid in 0..num_threads {
                let pg = Arc::clone(&pg0);
                send_handles.push(thread::spawn(move || {
                    for idx in 0..msgs_per_thread {
                        let payload = if idx % 4 == 0 {
                            Vec::new()
                        } else {
                            let len = (tid + 1) * 37 + idx * 19;
                            let tag = ((tid * 16 + idx) as u8).wrapping_add(1);
                            vec![tag; len]
                        };
                        send_bytes(&pg, &payload, 1).unwrap();
                    }
                }));
            }

            let mut recv_handles = Vec::with_capacity(num_threads);
            for _ in 0..num_threads {
                let pg = Arc::clone(&pg1);
                recv_handles.push(thread::spawn(move || {
                    let mut got = Vec::with_capacity(msgs_per_thread);
                    for _ in 0..msgs_per_thread {
                        got.push(recv_bytes(&pg, 0).unwrap());
                    }
                    got
                }));
            }

            for h in send_handles {
                h.join().unwrap();
            }
            let mut received: Vec<Vec<u8>> = Vec::with_capacity(num_threads * msgs_per_thread);
            for h in recv_handles {
                received.extend(h.join().unwrap());
            }

            expected.sort();
            received.sort();
            assert_eq!(received, expected);
        }
    }
}
