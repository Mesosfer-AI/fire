//! MoE distributed collectives (`all_to_all`, `all_to_all_single`, `gather`, `scatter`),
//! isolated subgroup creation (`ProcessGroup::new_group`), and deadlock-free batched
//! point-to-point communication (`P2POp`, `P2POpKind`, `ProcessGroup::batch_isend_irecv`).

use std::collections::{BTreeMap, HashSet};
use std::net::TcpListener;
use std::sync::Arc;
use std::thread;

use fire_tensor::Tensor;
use fire_types::{DType, FireError, FireResult};

use crate::collectives::{read_tensor_bytes, write_tensor_bytes_inplace};
use crate::group::{DistBackend, ProcessGroup, Transport, WorkCompleter, WorkHandle};
use crate::inproc::InProcTransport;
use crate::tcp_ring::TcpTransport;

/// Direction of a batched point-to-point operation in [`ProcessGroup::batch_isend_irecv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum P2POpKind {
    /// Non-blocking point-to-point send of `tensor` to `peer`.
    Send,
    /// Non-blocking point-to-point receive from `peer` into `tensor` in place.
    Recv,
}

/// Descriptor for a single point-to-point operation submitted to
/// [`ProcessGroup::batch_isend_irecv`].
#[derive(Debug, Clone)]
pub struct P2POp {
    pub kind: P2POpKind,
    pub tensor: Tensor,
    pub peer: usize,
    pub tag: u32,
}

impl P2POp {
    /// Constructs a [`P2POpKind::Send`] op targeting `peer` with default tag `0`.
    pub fn isend(tensor: Tensor, peer: usize) -> Self {
        Self {
            kind: P2POpKind::Send,
            tensor,
            peer,
            tag: 0,
        }
    }

    /// Constructs a [`P2POpKind::Recv`] op receiving from `peer` with default tag `0`.
    pub fn irecv(tensor: Tensor, peer: usize) -> Self {
        Self {
            kind: P2POpKind::Recv,
            tensor,
            peer,
            tag: 0,
        }
    }

    /// Assigns an explicit matching tag to this point-to-point operation.
    pub fn with_tag(mut self, tag: u32) -> Self {
        self.tag = tag;
        self
    }
}

/// Deterministic 64-bit FNV-1a hash used for cross-process canonical subgroup keys.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

type PeerChunks = Vec<(Vec<usize>, Vec<u8>)>;

struct PreparedAllToAll {
    dtype: DType,
    send_chunks: PeerChunks,
    expected_recv_dims: Vec<Vec<usize>>,
}

struct PreparedAllToAllSingle {
    dtype: DType,
    send_chunks: PeerChunks,
    expected_recv_dims: Vec<Vec<usize>>,
    total_out_bytes: usize,
}

struct PreparedGather {
    dtype: DType,
    dims: Vec<usize>,
    bytes: Vec<u8>,
    outputs: Option<Vec<Tensor>>,
}

struct PreparedScatter {
    dtype: DType,
    expected_dims: Vec<usize>,
    scatter_chunks: PeerChunks,
}

enum PreparedP2POp {
    Send {
        peer: usize,
        tag: u32,
        dtype: DType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    },
    Recv {
        peer: usize,
        tag: u32,
        dtype: DType,
        dims: Vec<usize>,
        tensor: Tensor,
    },
}

struct PendingSend {
    tag: u32,
    dtype: DType,
    dims: Vec<usize>,
    bytes: Vec<u8>,
    completer: WorkCompleter,
}

struct PendingRecv {
    tag: u32,
    dtype: DType,
    dims: Vec<usize>,
    tensor: Tensor,
    completer: WorkCompleter,
}

fn resolve_split_sizes(
    total_rows: usize,
    splits: Option<&[usize]>,
    world_size: usize,
    label: &str,
) -> FireResult<Vec<usize>> {
    match splits {
        None => {
            if !total_rows.is_multiple_of(world_size) {
                return Err(FireError::ShapeMismatch(format!(
                    "all_to_all_single: {label} dim 0 ({total_rows}) is not divisible by world_size ({world_size})"
                )));
            }
            Ok(vec![total_rows / world_size; world_size])
        }
        Some(sizes) => {
            if sizes.len() != world_size {
                return Err(FireError::InvalidArgument(format!(
                    "all_to_all_single: {label}_split_sizes length {} does not match world_size {world_size}",
                    sizes.len()
                )));
            }
            let mut sum = 0usize;
            for &s in sizes {
                sum = sum.checked_add(s).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "all_to_all_single: {label}_split_sizes sum overflow"
                    ))
                })?;
            }
            if sum != total_rows {
                return Err(FireError::ShapeMismatch(format!(
                    "all_to_all_single: sum of {label}_split_sizes ({sum}) does not match {label} dim 0 ({total_rows})"
                )));
            }
            Ok(sizes.to_vec())
        }
    }
}

fn prepare_all_to_all(
    pg: &ProcessGroup,
    output_tensors: &[Tensor],
    input_tensors: &[Tensor],
) -> FireResult<PreparedAllToAll> {
    let ws = pg.world_size();
    let rank = pg.rank();
    if input_tensors.len() != ws {
        return Err(FireError::ShapeMismatch(format!(
            "all_to_all: input_tensors length {} does not match world_size {ws}",
            input_tensors.len()
        )));
    }
    if output_tensors.len() != ws {
        return Err(FireError::ShapeMismatch(format!(
            "all_to_all: output_tensors length {} does not match world_size {ws}",
            output_tensors.len()
        )));
    }
    let Some(first_in) = input_tensors.first() else {
        return Err(FireError::InvalidArgument(
            "all_to_all: input_tensors must be non-empty".into(),
        ));
    };
    let dtype = first_in.dtype();
    let device = first_in.device();

    for (idx, t) in input_tensors.iter().enumerate() {
        if t.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "all_to_all: input_tensors[{idx}] dtype {} does not match {}",
                t.dtype(),
                dtype
            )));
        }
        if t.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "all_to_all: input_tensors[{idx}] device {:?} does not match {:?}",
                t.device(),
                device
            )));
        }
    }
    for (idx, t) in output_tensors.iter().enumerate() {
        if t.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "all_to_all: output_tensors[{idx}] dtype {} does not match {}",
                t.dtype(),
                dtype
            )));
        }
        if t.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "all_to_all: output_tensors[{idx}] device {:?} does not match {:?}",
                t.device(),
                device
            )));
        }
    }
    if input_tensors[rank].dims() != output_tensors[rank].dims() {
        return Err(FireError::ShapeMismatch(format!(
            "all_to_all: self rank {rank} input shape {:?} does not match output shape {:?}",
            input_tensors[rank].dims(),
            output_tensors[rank].dims()
        )));
    }

    let mut send_chunks = Vec::with_capacity(ws);
    for t in input_tensors {
        let bytes = read_tensor_bytes(t)?;
        send_chunks.push((t.dims().to_vec(), bytes));
    }
    let expected_recv_dims: Vec<Vec<usize>> =
        output_tensors.iter().map(|t| t.dims().to_vec()).collect();

    Ok(PreparedAllToAll {
        dtype,
        send_chunks,
        expected_recv_dims,
    })
}

fn prepare_all_to_all_single(
    pg: &ProcessGroup,
    output: &Tensor,
    input: &Tensor,
    output_split_sizes: Option<&[usize]>,
    input_split_sizes: Option<&[usize]>,
) -> FireResult<PreparedAllToAllSingle> {
    let ws = pg.world_size();
    let rank = pg.rank();
    let dtype = input.dtype();

    if output.dtype() != dtype {
        return Err(FireError::DTypeMismatch(format!(
            "all_to_all_single: output dtype {} does not match input dtype {dtype}",
            output.dtype()
        )));
    }
    if output.device() != input.device() {
        return Err(FireError::DeviceMismatch(format!(
            "all_to_all_single: output device {:?} does not match input device {:?}",
            output.device(),
            input.device()
        )));
    }
    if input.rank() == 0 || output.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "all_to_all_single requires input and output tensors with rank >= 1".into(),
        ));
    }
    let trailing = &input.dims()[1..];
    if trailing != &output.dims()[1..] {
        return Err(FireError::ShapeMismatch(format!(
            "all_to_all_single: trailing dimensions mismatch (input {:?}, output {:?})",
            input.dims(),
            output.dims()
        )));
    }

    let in_splits = resolve_split_sizes(input.dims()[0], input_split_sizes, ws, "input")?;
    let out_splits = resolve_split_sizes(output.dims()[0], output_split_sizes, ws, "output")?;

    if in_splits[rank] != out_splits[rank] {
        return Err(FireError::ShapeMismatch(format!(
            "all_to_all_single: self rank {rank} input split ({}) does not match output split ({})",
            in_splits[rank], out_splits[rank]
        )));
    }

    let mut trailing_elems = 1usize;
    for &d in trailing {
        trailing_elems = trailing_elems.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument("all_to_all_single: trailing shape overflow".into())
        })?;
    }
    let row_bytes = trailing_elems
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument("all_to_all_single: row byte size overflow".into())
        })?;
    let total_out_bytes = output.dims()[0].checked_mul(row_bytes).ok_or_else(|| {
        FireError::InvalidArgument("all_to_all_single: total output byte length overflow".into())
    })?;

    let in_bytes = read_tensor_bytes(input)?;
    let mut send_chunks = Vec::with_capacity(ws);
    let mut byte_offset = 0usize;
    for &rows in &in_splits {
        let mut chunk_dims = Vec::with_capacity(input.rank());
        chunk_dims.push(rows);
        chunk_dims.extend_from_slice(trailing);

        let chunk_len = rows.checked_mul(row_bytes).ok_or_else(|| {
            FireError::InvalidArgument("all_to_all_single: chunk byte length overflow".into())
        })?;
        let chunk_end = byte_offset.checked_add(chunk_len).ok_or_else(|| {
            FireError::InvalidArgument("all_to_all_single: chunk byte offset overflow".into())
        })?;
        let slice = in_bytes.get(byte_offset..chunk_end).ok_or_else(|| {
            FireError::BackendError(format!(
                "all_to_all_single: input byte buffer length {} shorter than expected slice {byte_offset}..{chunk_end}",
                in_bytes.len()
            ))
        })?;
        send_chunks.push((chunk_dims, slice.to_vec()));
        byte_offset = chunk_end;
    }

    let mut expected_recv_dims = Vec::with_capacity(ws);
    for &rows in &out_splits {
        let mut chunk_dims = Vec::with_capacity(output.rank());
        chunk_dims.push(rows);
        chunk_dims.extend_from_slice(trailing);
        expected_recv_dims.push(chunk_dims);
    }

    Ok(PreparedAllToAllSingle {
        dtype,
        send_chunks,
        expected_recv_dims,
        total_out_bytes,
    })
}

fn prepare_gather(
    pg: &ProcessGroup,
    tensor: &Tensor,
    gather_list: Option<&[Tensor]>,
    dst: usize,
    op_name: &str,
) -> FireResult<PreparedGather> {
    let ws = pg.world_size();
    let rank = pg.rank();
    if dst >= ws {
        return Err(FireError::OutOfBounds(format!(
            "{op_name}: dst rank {dst} out of bounds for world_size {ws}"
        )));
    }
    let dtype = tensor.dtype();
    let device = tensor.device();
    let dims = tensor.dims().to_vec();

    let outputs: Option<Vec<Tensor>> = if rank == dst {
        let Some(list) = gather_list else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: destination rank {dst} requires gather_list to be Some"
            )));
        };
        if list.len() != ws {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: gather_list length {} does not match world_size {ws}",
                list.len()
            )));
        }
        for (idx, out) in list.iter().enumerate() {
            if out.dtype() != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{op_name}: gather_list[{idx}] dtype {} does not match tensor dtype {dtype}",
                    out.dtype()
                )));
            }
            if out.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "{op_name}: gather_list[{idx}] device {:?} does not match tensor device {:?}",
                    out.device(),
                    device
                )));
            }
            if out.dims() != dims.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "{op_name}: gather_list[{idx}] shape {:?} does not match tensor shape {dims:?}",
                    out.dims()
                )));
            }
        }
        Some(list.to_vec())
    } else {
        None
    };

    let bytes = read_tensor_bytes(tensor)?;
    Ok(PreparedGather {
        dtype,
        dims,
        bytes,
        outputs,
    })
}

fn prepare_scatter(
    pg: &ProcessGroup,
    tensor: &Tensor,
    scatter_list: Option<&[Tensor]>,
    src: usize,
    op_name: &str,
) -> FireResult<PreparedScatter> {
    let ws = pg.world_size();
    let rank = pg.rank();
    if src >= ws {
        return Err(FireError::OutOfBounds(format!(
            "{op_name}: src rank {src} out of bounds for world_size {ws}"
        )));
    }
    let dtype = tensor.dtype();
    let device = tensor.device();
    let expected_dims = tensor.dims().to_vec();
    let _expected_bytes = tensor
        .numel()
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name}: output tensor byte length overflow"))
        })?;

    let scatter_chunks: PeerChunks = if rank == src {
        let Some(list) = scatter_list else {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: source rank {src} requires scatter_list to be Some"
            )));
        };
        if list.len() != ws {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: scatter_list length {} does not match world_size {ws}",
                list.len()
            )));
        }
        for (idx, item) in list.iter().enumerate() {
            if item.dtype() != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{op_name}: scatter_list[{idx}] dtype {} does not match tensor dtype {dtype}",
                    item.dtype()
                )));
            }
            if item.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "{op_name}: scatter_list[{idx}] device {:?} does not match tensor device {:?}",
                    item.device(),
                    device
                )));
            }
        }
        if list[src].dims() != expected_dims.as_slice() {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: scatter_list[{src}] shape {:?} does not match output tensor shape {expected_dims:?}",
                list[src].dims()
            )));
        }
        let mut chunks = Vec::with_capacity(ws);
        for item in list {
            let bytes = read_tensor_bytes(item)?;
            chunks.push((item.dims().to_vec(), bytes));
        }
        chunks
    } else {
        Vec::new()
    };

    Ok(PreparedScatter {
        dtype,
        expected_dims,
        scatter_chunks,
    })
}

fn execute_gather_transport(
    transport: &Transport,
    seq: u64,
    rank: usize,
    dst: usize,
    prepared: PreparedGather,
) -> FireResult<()> {
    match transport {
        Transport::InProc(t) => {
            if let Some(chunks) = t.gather(
                seq,
                rank,
                prepared.dtype,
                prepared.dims,
                dst,
                prepared.bytes,
            )? {
                if let Some(list) = prepared.outputs {
                    for (out, chunk) in list.iter().zip(chunks.iter()) {
                        write_tensor_bytes_inplace(out, chunk)?;
                    }
                }
            }
        }
        Transport::Tcp(t) => {
            if let Some(chunks) =
                t.gather(seq, prepared.dtype, &prepared.dims, dst, &prepared.bytes)?
            {
                if let Some(list) = prepared.outputs {
                    for (out, chunk) in list.iter().zip(chunks.iter()) {
                        write_tensor_bytes_inplace(out, chunk)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn execute_scatter_transport(
    transport: &Transport,
    seq: u64,
    rank: usize,
    src: usize,
    prepared: PreparedScatter,
    out_tensor: &Tensor,
) -> FireResult<()> {
    let received = match transport {
        Transport::InProc(t) => t.scatter(
            seq,
            rank,
            prepared.dtype,
            prepared.expected_dims,
            src,
            prepared.scatter_chunks,
        )?,
        Transport::Tcp(t) => t.scatter(
            seq,
            prepared.dtype,
            &prepared.expected_dims,
            src,
            &prepared.scatter_chunks,
        )?,
    };
    write_tensor_bytes_inplace(out_tensor, &received)
}

fn execute_all_to_all_transport(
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

impl ProcessGroup {
    /// Creates an isolated child [`ProcessGroup`] spanning `ranks` (ordered parent ranks).
    ///
    /// - Validates that `ranks` is non-empty, contains no duplicates, and has every rank strictly
    ///   less than `self.world_size()`, rejecting invalid inputs with [`FireError::InvalidArgument`].
    /// - Returns `Ok(None)` cleanly on ranks not listed in `ranks`.
    /// - Returns `Ok(Some(sub_pg))` on participating ranks with `sub_pg.world_size() == ranks.len()`,
    ///   `sub_pg.rank()` equal to this rank's index in `ranks`, and a fully isolated `InProc` or
    ///   `Tcp` transport fabric.
    pub fn new_group(&self, ranks: &[usize]) -> FireResult<Option<Arc<ProcessGroup>>> {
        if ranks.is_empty() {
            return Err(FireError::InvalidArgument(
                "new_group: ranks must be non-empty".into(),
            ));
        }
        let ws = self.world_size();
        let mut seen = HashSet::with_capacity(ranks.len());
        for &r in ranks {
            if r >= ws {
                return Err(FireError::InvalidArgument(format!(
                    "new_group: rank {r} out of range for world_size {ws}"
                )));
            }
            if !seen.insert(r) {
                return Err(FireError::InvalidArgument(format!(
                    "new_group: duplicate rank {r} in ranks {ranks:?}"
                )));
            }
        }

        let Some(sub_rank) = ranks.iter().position(|&r| r == self.rank()) else {
            return Ok(None);
        };
        let sub_world_size = ranks.len();

        let parent_global = self.global_ranks();
        let mut sub_global_ranks = Vec::with_capacity(sub_world_size);
        for &r in ranks {
            let gr = *parent_global.get(r).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "new_group: rank {r} missing from parent global_ranks"
                ))
            })?;
            sub_global_ranks.push(gr);
        }

        let mut sorted_ranks = ranks.to_vec();
        sorted_ranks.sort_unstable();
        let sub_seq = self.next_subgroup_seq(&sorted_ranks)?;
        let sub_id = format!("{}/sub:{sorted_ranks:?}#{sub_seq}", self.group_id());
        let key_hash = fnv1a_64(sub_id.as_bytes());

        match self.transport() {
            Transport::InProc(parent_inproc) => {
                let sub_transport = if sub_world_size == 1 {
                    Arc::new(InProcTransport::new(1))
                } else {
                    parent_inproc.get_or_create_subgroup(sorted_ranks, sub_seq, sub_world_size)?
                };
                Ok(Some(Self::from_parts(
                    sub_rank,
                    sub_world_size,
                    DistBackend::InProc,
                    Transport::InProc(sub_transport),
                    sub_global_ranks,
                    sub_id,
                )))
            }
            Transport::Tcp(parent_tcp) => {
                let sub_transport = if sub_world_size == 1 {
                    TcpTransport::single_rank()
                } else if sub_rank == 0 {
                    let bind_ip = parent_tcp.subgroup_bind_ip();
                    let listener = TcpListener::bind((bind_ip, 0)).map_err(|e| {
                        FireError::IoError(format!(
                            "new_group: subgroup rank 0 failed to bind {bind_ip}:0: {e}"
                        ))
                    })?;
                    let port = listener
                        .local_addr()
                        .map_err(|e| {
                            FireError::IoError(format!(
                                "new_group: failed to query ephemeral subgroup port: {e}"
                            ))
                        })?
                        .port();
                    for &peer_parent_rank in &ranks[1..] {
                        parent_tcp.send_subgroup_init(peer_parent_rank, key_hash, port, bind_ip)?;
                    }
                    TcpTransport::from_bound_listener(listener, sub_world_size)?
                } else {
                    let leader_parent_rank = ranks[0];
                    let (host, port) =
                        parent_tcp.recv_subgroup_init(leader_parent_rank, key_hash)?;
                    TcpTransport::connect(sub_rank, sub_world_size, &host, port)?
                };
                Ok(Some(Self::from_parts(
                    sub_rank,
                    sub_world_size,
                    DistBackend::Tcp,
                    Transport::Tcp(Arc::new(sub_transport)),
                    sub_global_ranks,
                    sub_id,
                )))
            }
        }
    }

    /// Exchanges per-peer tensors across all ranks: rank `r` sends `input_tensors[peer]` to
    /// `peer` and writes the tensor received from `src` into `output_tensors[src]` in place.
    ///
    /// Supports variable tensor shapes across distinct `(src, dst)` pairs and zero-element
    /// tensors on both `InProc` and `Tcp` backends.
    pub fn all_to_all(
        &self,
        output_tensors: &mut [Tensor],
        input_tensors: &[Tensor],
    ) -> FireResult<()> {
        let prepared = prepare_all_to_all(self, output_tensors, input_tensors)?;
        if self.world_size() == 1 {
            return write_tensor_bytes_inplace(&output_tensors[0], &prepared.send_chunks[0].1);
        }
        let seq = self.next_collective_seq();
        let received = execute_all_to_all_transport(
            self.transport(),
            seq,
            self.rank(),
            prepared.dtype,
            prepared.send_chunks,
            prepared.expected_recv_dims,
        )?;
        for (dst, bytes) in output_tensors.iter().zip(received.iter()) {
            write_tensor_bytes_inplace(dst, bytes)?;
        }
        Ok(())
    }

    /// Asynchronous variant of [`ProcessGroup::all_to_all`].
    pub fn all_to_all_async(
        &self,
        output_tensors: &mut [Tensor],
        input_tensors: &[Tensor],
    ) -> FireResult<Arc<WorkHandle>> {
        let prepared = prepare_all_to_all(self, output_tensors, input_tensors)?;
        if self.world_size() == 1 {
            write_tensor_bytes_inplace(&output_tensors[0], &prepared.send_chunks[0].1)?;
            return Ok(Arc::new(WorkHandle::completed()));
        }
        let seq = self.next_collective_seq();
        let rank = self.rank();
        let transport = self.transport().clone();
        let outputs: Vec<Tensor> = output_tensors.to_vec();
        Ok(Arc::new(WorkHandle::spawn(move || {
            let received = execute_all_to_all_transport(
                &transport,
                seq,
                rank,
                prepared.dtype,
                prepared.send_chunks,
                prepared.expected_recv_dims,
            )?;
            for (dst, bytes) in outputs.iter().zip(received.iter()) {
                write_tensor_bytes_inplace(dst, bytes)?;
            }
            Ok(())
        })))
    }

    /// Splits `input` along dim 0 according to `input_split_sizes` (or evenly when `None`),
    /// exchanges chunks across all ranks, and concatenates received chunks into `output` in place
    /// according to `output_split_sizes` (or evenly when `None`).
    ///
    /// Supports arbitrary MoE token splits including `0`-row splits on both `InProc` and `Tcp`.
    pub fn all_to_all_single(
        &self,
        output: &mut Tensor,
        input: &Tensor,
        output_split_sizes: Option<&[usize]>,
        input_split_sizes: Option<&[usize]>,
    ) -> FireResult<()> {
        let prepared =
            prepare_all_to_all_single(self, output, input, output_split_sizes, input_split_sizes)?;
        if self.world_size() == 1 {
            return write_tensor_bytes_inplace(output, &prepared.send_chunks[0].1);
        }
        let seq = self.next_collective_seq();
        let received = execute_all_to_all_transport(
            self.transport(),
            seq,
            self.rank(),
            prepared.dtype,
            prepared.send_chunks,
            prepared.expected_recv_dims,
        )?;
        let mut concat = Vec::with_capacity(prepared.total_out_bytes);
        for chunk in &received {
            concat.extend_from_slice(chunk);
        }
        write_tensor_bytes_inplace(output, &concat)
    }

    /// Asynchronous variant of [`ProcessGroup::all_to_all_single`].
    pub fn all_to_all_single_async(
        &self,
        output: &mut Tensor,
        input: &Tensor,
        output_split_sizes: Option<&[usize]>,
        input_split_sizes: Option<&[usize]>,
    ) -> FireResult<Arc<WorkHandle>> {
        let prepared =
            prepare_all_to_all_single(self, output, input, output_split_sizes, input_split_sizes)?;
        if self.world_size() == 1 {
            write_tensor_bytes_inplace(output, &prepared.send_chunks[0].1)?;
            return Ok(Arc::new(WorkHandle::completed()));
        }
        let seq = self.next_collective_seq();
        let rank = self.rank();
        let transport = self.transport().clone();
        let out_tensor = output.clone();
        Ok(Arc::new(WorkHandle::spawn(move || {
            let received = execute_all_to_all_transport(
                &transport,
                seq,
                rank,
                prepared.dtype,
                prepared.send_chunks,
                prepared.expected_recv_dims,
            )?;
            let mut concat = Vec::with_capacity(prepared.total_out_bytes);
            for chunk in &received {
                concat.extend_from_slice(chunk);
            }
            write_tensor_bytes_inplace(&out_tensor, &concat)
        })))
    }

    /// Gathers `tensor` from every rank in the group into `gather_list` on rank `dst`.
    ///
    /// On `self.rank() == dst`, `gather_list` must be `Some` with length `world_size` and matching
    /// shapes, dtypes, and devices. On non-destination ranks, `gather_list` is ignored.
    pub fn gather(
        &self,
        tensor: &Tensor,
        gather_list: Option<&mut [Tensor]>,
        dst: usize,
    ) -> FireResult<()> {
        let prepared = prepare_gather(self, tensor, gather_list.as_deref(), dst, "gather")?;
        if self.world_size() == 1 {
            if let Some(list) = prepared.outputs {
                write_tensor_bytes_inplace(&list[0], &prepared.bytes)?;
            }
            return Ok(());
        }
        let seq = self.next_collective_seq();
        execute_gather_transport(self.transport(), seq, self.rank(), dst, prepared)
    }

    /// Asynchronous variant of [`ProcessGroup::gather`].
    pub fn gather_async(
        &self,
        tensor: &Tensor,
        gather_list: Option<&mut [Tensor]>,
        dst: usize,
    ) -> FireResult<Arc<WorkHandle>> {
        let prepared = prepare_gather(self, tensor, gather_list.as_deref(), dst, "gather_async")?;
        if self.world_size() == 1 {
            if let Some(list) = prepared.outputs {
                write_tensor_bytes_inplace(&list[0], &prepared.bytes)?;
            }
            return Ok(Arc::new(WorkHandle::completed()));
        }
        let seq = self.next_collective_seq();
        let rank = self.rank();
        let transport = self.transport().clone();
        Ok(Arc::new(WorkHandle::spawn(move || {
            execute_gather_transport(&transport, seq, rank, dst, prepared)
        })))
    }

    /// Scatters `scatter_list[p]` from rank `src` into `tensor` on each rank `p` in place.
    ///
    /// On `self.rank() == src`, `scatter_list` must be `Some` with length `world_size` and matching
    /// dtypes and devices. On non-source ranks, `scatter_list` is ignored.
    pub fn scatter(
        &self,
        tensor: &mut Tensor,
        scatter_list: Option<&[Tensor]>,
        src: usize,
    ) -> FireResult<()> {
        let prepared = prepare_scatter(self, tensor, scatter_list, src, "scatter")?;
        if self.world_size() == 1 {
            return write_tensor_bytes_inplace(tensor, &prepared.scatter_chunks[0].1);
        }
        let seq = self.next_collective_seq();
        execute_scatter_transport(self.transport(), seq, self.rank(), src, prepared, tensor)
    }

    /// Asynchronous variant of [`ProcessGroup::scatter`].
    pub fn scatter_async(
        &self,
        tensor: &mut Tensor,
        scatter_list: Option<&[Tensor]>,
        src: usize,
    ) -> FireResult<Arc<WorkHandle>> {
        let prepared = prepare_scatter(self, tensor, scatter_list, src, "scatter_async")?;
        if self.world_size() == 1 {
            write_tensor_bytes_inplace(tensor, &prepared.scatter_chunks[0].1)?;
            return Ok(Arc::new(WorkHandle::completed()));
        }
        let seq = self.next_collective_seq();
        let rank = self.rank();
        let transport = self.transport().clone();
        let out_tensor = tensor.clone();
        Ok(Arc::new(WorkHandle::spawn(move || {
            execute_scatter_transport(&transport, seq, rank, src, prepared, &out_tensor)
        })))
    }

    /// Launches a batch of asynchronous point-to-point [`P2POp`] sends and receives concurrently
    /// without deadlocking on bidirectional (`0 <-> 1`), ring (`r -> (r + 1) % W`), or all-to-all
    /// communication patterns over both `InProc` and `Tcp`.
    ///
    /// Returns one [`Arc<WorkHandle>`] per input [`P2POp`] in matching order. Calling `wait()` on
    /// a receive handle blocks until the corresponding `Recv` tensor has been mutated in place.
    pub fn batch_isend_irecv(&self, ops: &[P2POp]) -> FireResult<Vec<Arc<WorkHandle>>> {
        let ws = self.world_size();
        let rank = self.rank();
        for (idx, op) in ops.iter().enumerate() {
            if op.peer >= ws {
                return Err(FireError::OutOfBounds(format!(
                    "batch_isend_irecv: op[{idx}] peer {} out of bounds for world_size {ws}",
                    op.peer
                )));
            }
            if op.peer == rank {
                return Err(FireError::InvalidArgument(format!(
                    "batch_isend_irecv: op[{idx}] peer {} cannot equal self rank {rank}",
                    op.peer
                )));
            }
        }
        if ops.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-read all send payloads synchronously before spawning any threads so validation
        // errors surface immediately and callers cannot race mutating send tensors afterward.
        let mut prepared_ops: Vec<PreparedP2POp> = Vec::with_capacity(ops.len());
        for op in ops {
            match op.kind {
                P2POpKind::Send => prepared_ops.push(PreparedP2POp::Send {
                    peer: op.peer,
                    tag: op.tag,
                    dtype: op.tensor.dtype(),
                    dims: op.tensor.dims().to_vec(),
                    bytes: read_tensor_bytes(&op.tensor)?,
                }),
                P2POpKind::Recv => prepared_ops.push(PreparedP2POp::Recv {
                    peer: op.peer,
                    tag: op.tag,
                    dtype: op.tensor.dtype(),
                    dims: op.tensor.dims().to_vec(),
                    tensor: op.tensor.clone(),
                }),
            }
        }

        let mut handles = Vec::with_capacity(ops.len());
        let mut recv_queues: BTreeMap<usize, Vec<PendingRecv>> = BTreeMap::new();

        match self.transport() {
            Transport::InProc(inproc) => {
                for op in prepared_ops {
                    match op {
                        PreparedP2POp::Send {
                            peer,
                            tag,
                            dtype,
                            dims,
                            bytes,
                        } => {
                            let res = inproc.send_tagged(rank, peer, tag, dtype, dims, bytes);
                            if res.is_ok() {
                                handles.push(Arc::new(WorkHandle::completed()));
                            } else {
                                let (handle, completer) = WorkHandle::new_deferred();
                                completer.complete(res);
                                handles.push(handle);
                            }
                        }
                        PreparedP2POp::Recv {
                            peer,
                            tag,
                            dtype,
                            dims,
                            tensor,
                        } => {
                            let (handle, completer) = WorkHandle::new_deferred();
                            handles.push(handle);
                            recv_queues.entry(peer).or_default().push(PendingRecv {
                                tag,
                                dtype,
                                dims,
                                tensor,
                                completer,
                            });
                        }
                    }
                }

                for (peer, items) in recv_queues {
                    let t = Arc::clone(inproc);
                    thread::spawn(move || {
                        for item in items {
                            let res = t
                                .recv_tagged(rank, peer, item.tag, item.dtype, &item.dims)
                                .and_then(|bytes| write_tensor_bytes_inplace(&item.tensor, &bytes));
                            item.completer.complete(res);
                        }
                    });
                }
            }
            Transport::Tcp(tcp) => {
                let mut send_queues: BTreeMap<usize, Vec<PendingSend>> = BTreeMap::new();
                for op in prepared_ops {
                    let (handle, completer) = WorkHandle::new_deferred();
                    handles.push(handle);
                    match op {
                        PreparedP2POp::Send {
                            peer,
                            tag,
                            dtype,
                            dims,
                            bytes,
                        } => {
                            send_queues.entry(peer).or_default().push(PendingSend {
                                tag,
                                dtype,
                                dims,
                                bytes,
                                completer,
                            });
                        }
                        PreparedP2POp::Recv {
                            peer,
                            tag,
                            dtype,
                            dims,
                            tensor,
                        } => {
                            recv_queues.entry(peer).or_default().push(PendingRecv {
                                tag,
                                dtype,
                                dims,
                                tensor,
                                completer,
                            });
                        }
                    }
                }

                // Spawn one full-duplex sender worker per target peer and one receiver worker per
                // source peer so bidirectional and ring exchanges drain simultaneously without
                // deadlocking while preserving FIFO submission order per `(direction, peer)`.
                for (peer, items) in send_queues {
                    let t = Arc::clone(tcp);
                    thread::spawn(move || {
                        for item in items {
                            let res =
                                t.send_tagged(peer, item.tag, item.dtype, &item.dims, &item.bytes);
                            item.completer.complete(res);
                        }
                    });
                }
                for (peer, items) in recv_queues {
                    let t = Arc::clone(tcp);
                    thread::spawn(move || {
                        for item in items {
                            let res = t
                                .recv_tagged(peer, item.tag, item.dtype, &item.dims)
                                .and_then(|bytes| write_tensor_bytes_inplace(&item.tensor, &bytes));
                            item.completer.complete(res);
                        }
                    });
                }
            }
        }

        Ok(handles)
    }
}

/// Free-function wrapper for [`ProcessGroup::new_group`].
pub fn new_group(pg: &ProcessGroup, ranks: &[usize]) -> FireResult<Option<Arc<ProcessGroup>>> {
    pg.new_group(ranks)
}

/// Free-function wrapper for [`ProcessGroup::all_to_all`].
pub fn all_to_all(
    pg: &ProcessGroup,
    output_tensors: &mut [Tensor],
    input_tensors: &[Tensor],
) -> FireResult<()> {
    pg.all_to_all(output_tensors, input_tensors)
}

/// Free-function wrapper for [`ProcessGroup::all_to_all_async`].
pub fn all_to_all_async(
    pg: &ProcessGroup,
    output_tensors: &mut [Tensor],
    input_tensors: &[Tensor],
) -> FireResult<Arc<WorkHandle>> {
    pg.all_to_all_async(output_tensors, input_tensors)
}

/// Free-function wrapper for [`ProcessGroup::all_to_all_single`].
pub fn all_to_all_single(
    pg: &ProcessGroup,
    output: &mut Tensor,
    input: &Tensor,
    output_split_sizes: Option<&[usize]>,
    input_split_sizes: Option<&[usize]>,
) -> FireResult<()> {
    pg.all_to_all_single(output, input, output_split_sizes, input_split_sizes)
}

/// Free-function wrapper for [`ProcessGroup::all_to_all_single_async`].
pub fn all_to_all_single_async(
    pg: &ProcessGroup,
    output: &mut Tensor,
    input: &Tensor,
    output_split_sizes: Option<&[usize]>,
    input_split_sizes: Option<&[usize]>,
) -> FireResult<Arc<WorkHandle>> {
    pg.all_to_all_single_async(output, input, output_split_sizes, input_split_sizes)
}

/// Free-function wrapper for [`ProcessGroup::gather`].
pub fn gather(
    pg: &ProcessGroup,
    tensor: &Tensor,
    gather_list: Option<&mut [Tensor]>,
    dst: usize,
) -> FireResult<()> {
    pg.gather(tensor, gather_list, dst)
}

/// Free-function wrapper for [`ProcessGroup::gather_async`].
pub fn gather_async(
    pg: &ProcessGroup,
    tensor: &Tensor,
    gather_list: Option<&mut [Tensor]>,
    dst: usize,
) -> FireResult<Arc<WorkHandle>> {
    pg.gather_async(tensor, gather_list, dst)
}

/// Free-function wrapper for [`ProcessGroup::scatter`].
pub fn scatter(
    pg: &ProcessGroup,
    tensor: &mut Tensor,
    scatter_list: Option<&[Tensor]>,
    src: usize,
) -> FireResult<()> {
    pg.scatter(tensor, scatter_list, src)
}

/// Free-function wrapper for [`ProcessGroup::scatter_async`].
pub fn scatter_async(
    pg: &ProcessGroup,
    tensor: &mut Tensor,
    scatter_list: Option<&[Tensor]>,
    src: usize,
) -> FireResult<Arc<WorkHandle>> {
    pg.scatter_async(tensor, scatter_list, src)
}

/// Free-function wrapper for [`ProcessGroup::batch_isend_irecv`].
pub fn batch_isend_irecv(pg: &ProcessGroup, ops: &[P2POp]) -> FireResult<Vec<Arc<WorkHandle>>> {
    pg.batch_isend_irecv(ops)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError};

    use crate::collectives::{all_reduce, barrier, recv, send};
    use crate::group::{DistBackend, DistReduceOp, ProcessGroup};

    use super::{P2POp, P2POpKind};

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

    #[test]
    fn new_group_validation_and_isolated_subgroups_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 4);

            // Validation errors on rank 0.
            assert!(matches!(
                groups[0].new_group(&[]),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                groups[0].new_group(&[0, 4]),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                groups[0].new_group(&[1, 1]),
                Err(FireError::InvalidArgument(_))
            ));

            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                assert_eq!(pg.global_ranks(), vec![0, 1, 2, 3]);

                // All 4 ranks call new_group(&[0, 1]) then new_group(&[2, 3]).
                let g01 = pg.new_group(&[0, 1]).expect("new_group [0, 1]");
                let g23 = pg.new_group(&[2, 3]).expect("new_group [2, 3]");
                // Create a second independent subgroup with reversed rank order [3, 1].
                let g31 = pg.new_group(&[3, 1]).expect("new_group [3, 1]");
                // Repeated subgroup with same rank set [0, 1] gets a distinct monotonic counter.
                let g01_second = pg.new_group(&[0, 1]).expect("second new_group [0, 1]");
                // Single-rank subgroup.
                let solo = pg.new_group(&[2]).expect("solo new_group [2]");

                if r == 0 || r == 1 {
                    let sub = g01.expect("rank 0/1 in g01");
                    assert!(g23.is_none());
                    assert_eq!(sub.world_size(), 2);
                    assert_eq!(sub.rank(), r);
                    assert_eq!(sub.global_ranks(), vec![0, 1]);

                    let t = Tensor::from_f32(&[(r + 1) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();

                    let sub2 = g01_second.expect("rank 0/1 in g01_second");
                    assert_eq!(sub2.global_ranks(), vec![0, 1]);
                    let t2 = Tensor::from_f32(&[((r + 1) * 10) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&sub2, &t2, DistReduceOp::Sum, false).unwrap();

                    // Nested subgroup of g01 -> [1] maps global_ranks transitively to [1].
                    let nested = sub.new_group(&[1]).expect("nested new_group");
                    let nested_gr = nested.map(|n| n.global_ranks());

                    let rev_val = if r == 1 {
                        let rev = g31.expect("rank 1 in [3, 1]");
                        assert_eq!(rev.rank(), 1);
                        assert_eq!(rev.global_ranks(), vec![3, 1]);
                        let tv = Tensor::from_f32(&[5.0], &[1], Device::Cpu).unwrap();
                        all_reduce(&rev, &tv, DistReduceOp::Sum, false).unwrap();
                        Some(tv.to_f32_vec().unwrap()[0])
                    } else {
                        assert!(g31.is_none());
                        None
                    };
                    assert!(solo.is_none());
                    (
                        t.to_f32_vec().unwrap()[0],
                        t2.to_f32_vec().unwrap()[0],
                        rev_val,
                        nested_gr,
                    )
                } else {
                    assert!(g01.is_none());
                    assert!(g01_second.is_none());
                    let sub = g23.expect("rank 2/3 in g23");
                    assert_eq!(sub.world_size(), 2);
                    assert_eq!(sub.rank(), r - 2);
                    assert_eq!(sub.global_ranks(), vec![2, 3]);

                    let t = Tensor::from_f32(&[((r + 1) * 100) as f32], &[1], Device::Cpu).unwrap();
                    all_reduce(&sub, &t, DistReduceOp::Sum, false).unwrap();

                    let rev_val = if r == 3 {
                        let rev = g31.expect("rank 3 in [3, 1]");
                        assert_eq!(rev.rank(), 0);
                        assert_eq!(rev.global_ranks(), vec![3, 1]);
                        let tv = Tensor::from_f32(&[7.0], &[1], Device::Cpu).unwrap();
                        all_reduce(&rev, &tv, DistReduceOp::Sum, false).unwrap();
                        Some(tv.to_f32_vec().unwrap()[0])
                    } else {
                        assert!(g31.is_none());
                        let s = solo.expect("rank 2 in solo [2]");
                        assert_eq!(s.rank(), 0);
                        assert_eq!(s.world_size(), 1);
                        assert_eq!(s.global_ranks(), vec![2]);
                        None
                    };
                    (t.to_f32_vec().unwrap()[0], 0.0, rev_val, None)
                }
            });

            assert_eq!(res[0].0, 3.0);
            assert_eq!(res[1].0, 3.0);
            assert_eq!(res[0].1, 30.0);
            assert_eq!(res[1].1, 30.0);
            assert_eq!(res[0].3, None);
            assert_eq!(res[1].3, Some(vec![1]));
            assert_eq!(res[2].0, 700.0);
            assert_eq!(res[3].0, 700.0);
            assert_eq!(res[1].2, Some(12.0));
            assert_eq!(res[3].2, Some(12.0));
        }
    }

    #[test]
    fn all_to_all_variable_shapes_and_async_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            // Send matrix `rows[src][dst]`:
            // rank 0 -> [1, 0, 2]
            // rank 1 -> [2, 1, 1]
            // rank 2 -> [0, 3, 2]
            let rows: [[usize; 3]; 3] = [[1, 0, 2], [2, 1, 1], [0, 3, 2]];

            let results = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let mut inputs = Vec::with_capacity(3);
                let mut outputs = Vec::with_capacity(3);
                for (peer, peer_rows) in rows.iter().enumerate() {
                    let s_rows = rows[r][peer];
                    let vals: Vec<f32> = (0..(s_rows * 2))
                        .map(|i| (r * 100 + peer * 10 + i) as f32)
                        .collect();
                    inputs.push(Tensor::from_f32(&vals, &[s_rows, 2], Device::Cpu).unwrap());

                    let r_rows = peer_rows[r];
                    outputs.push(Tensor::zeros(&[r_rows, 2], DType::F32, Device::Cpu).unwrap());
                }

                pg.all_to_all(&mut outputs, &inputs).unwrap();

                let mut async_outputs: Vec<Tensor> = (0..3)
                    .map(|peer| {
                        Tensor::zeros(&[rows[peer][r], 2], DType::F32, Device::Cpu).unwrap()
                    })
                    .collect();
                let handle = pg.all_to_all_async(&mut async_outputs, &inputs).unwrap();
                handle.wait().unwrap();
                assert!(handle.is_completed());

                let sync_vecs: Vec<Vec<f32>> =
                    outputs.iter().map(|t| t.to_f32_vec().unwrap()).collect();
                let async_vecs: Vec<Vec<f32>> = async_outputs
                    .iter()
                    .map(|t| t.to_f32_vec().unwrap())
                    .collect();
                (sync_vecs, async_vecs)
            });

            for (dst, (sync_vecs, async_vecs)) in results.iter().enumerate() {
                assert_eq!(sync_vecs, async_vecs);
                for (src, got) in sync_vecs.iter().enumerate() {
                    let expected: Vec<f32> = (0..(rows[src][dst] * 2))
                        .map(|i| (src * 100 + dst * 10 + i) as f32)
                        .collect();
                    assert_eq!(got, &expected, "mismatch for src={src} -> dst={dst}");
                }
            }
        }
    }

    #[test]
    fn all_to_all_single_equal_and_variable_moe_splits_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            // MoE token routing matrix `split[src][dst]` including an expert receiving 0 tokens
            // from rank 0 and rank 2, and rank 2 receiving 0 tokens total!
            // rank 0 sends [2, 0, 0] (total 2)
            // rank 1 sends [1, 2, 0] (total 3)
            // rank 2 sends [3, 1, 0] (total 4)
            // Received per rank:
            // rank 0 expects [2, 1, 3] (total 6)
            // rank 1 expects [0, 2, 1] (total 3)
            // rank 2 expects [0, 0, 0] (total 0)
            let split_mat: [[usize; 3]; 3] = [[2, 0, 0], [1, 2, 0], [3, 1, 0]];

            let results = run_ranks(groups, move |pg| {
                let r = pg.rank();
                // 1. Equal split test (None / None).
                let eq_vals: Vec<f32> = (0..12).map(|i| (r * 100 + i) as f32).collect();
                let eq_in = Tensor::from_f32(&eq_vals, &[6, 2], Device::Cpu).unwrap();
                let mut eq_out = Tensor::zeros(&[6, 2], DType::F32, Device::Cpu).unwrap();
                pg.all_to_all_single(&mut eq_out, &eq_in, None, None)
                    .unwrap();

                // 2. Variable MoE split test with 0-row splits.
                let in_splits = split_mat[r];
                let out_splits = [split_mat[0][r], split_mat[1][r], split_mat[2][r]];
                let total_in: usize = in_splits.iter().sum();
                let total_out: usize = out_splits.iter().sum();

                let mut moe_vals = Vec::with_capacity(total_in * 2);
                for (dst, &cnt) in in_splits.iter().enumerate() {
                    for row in 0..cnt {
                        moe_vals.push((r * 100 + dst * 10 + row) as f32);
                        moe_vals.push(-((r * 100 + dst * 10 + row) as f32));
                    }
                }
                let moe_in = Tensor::from_f32(&moe_vals, &[total_in, 2], Device::Cpu).unwrap();
                let mut moe_out = Tensor::zeros(&[total_out, 2], DType::F32, Device::Cpu).unwrap();
                pg.all_to_all_single(&mut moe_out, &moe_in, Some(&out_splits), Some(&in_splits))
                    .unwrap();

                // 3. Async variable MoE split.
                let mut moe_async_out =
                    Tensor::zeros(&[total_out, 2], DType::F32, Device::Cpu).unwrap();
                let h = pg
                    .all_to_all_single_async(
                        &mut moe_async_out,
                        &moe_in,
                        Some(&out_splits),
                        Some(&in_splits),
                    )
                    .unwrap();
                h.wait().unwrap();

                (
                    eq_out.to_f32_vec().unwrap(),
                    moe_out.to_f32_vec().unwrap(),
                    moe_async_out.to_f32_vec().unwrap(),
                )
            });

            for (dst, (eq_got, moe_got, moe_async_got)) in results.iter().enumerate() {
                // Verify equal split: each src contributed slice [dst*4 .. (dst+1)*4].
                let mut eq_exp = Vec::with_capacity(12);
                for src in 0..3 {
                    for i in (dst * 4)..((dst + 1) * 4) {
                        eq_exp.push((src * 100 + i) as f32);
                    }
                }
                assert_eq!(eq_got, &eq_exp);

                // Verify variable MoE split.
                let mut moe_exp = Vec::new();
                for (src, row_counts) in split_mat.iter().enumerate() {
                    for row in 0..row_counts[dst] {
                        moe_exp.push((src * 100 + dst * 10 + row) as f32);
                        moe_exp.push(-((src * 100 + dst * 10 + row) as f32));
                    }
                }
                assert_eq!(moe_got, &moe_exp);
                assert_eq!(moe_async_got, &moe_exp);
            }
        }
    }

    #[test]
    fn gather_and_scatter_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                let local = Tensor::from_i32(
                    &[(r as i32) * 10 + 1, (r as i32) * 10 + 2],
                    &[2],
                    Device::Cpu,
                )
                .unwrap();

                // Gather onto non-zero dst = 2.
                let gathered = if r == 2 {
                    let mut list: Vec<Tensor> = (0..3)
                        .map(|_| Tensor::zeros(&[2], DType::I32, Device::Cpu).unwrap())
                        .collect();
                    pg.gather(&local, Some(&mut list), 2).unwrap();
                    Some(
                        list.iter()
                            .map(|t| t.to_i32_vec().unwrap())
                            .collect::<Vec<_>>(),
                    )
                } else {
                    pg.gather(&local, None, 2).unwrap();
                    None
                };

                // Scatter from non-zero src = 1.
                let mut scattered = Tensor::zeros(&[2], DType::I32, Device::Cpu).unwrap();
                if r == 1 {
                    let chunks: Vec<Tensor> = (0..3i32)
                        .map(|p| {
                            Tensor::from_i32(&[p * 100 + 7, p * 100 + 9], &[2], Device::Cpu)
                                .unwrap()
                        })
                        .collect();
                    pg.scatter(&mut scattered, Some(&chunks), 1).unwrap();
                } else {
                    pg.scatter(&mut scattered, None, 1).unwrap();
                }

                // Async scatter from src = 0.
                let mut scattered_async = Tensor::zeros(&[2], DType::I32, Device::Cpu).unwrap();
                let h = if r == 0 {
                    let chunks: Vec<Tensor> = (0..3i32)
                        .map(|p| Tensor::from_i32(&[-p - 1, -p - 10], &[2], Device::Cpu).unwrap())
                        .collect();
                    pg.scatter_async(&mut scattered_async, Some(&chunks), 0)
                        .unwrap()
                } else {
                    pg.scatter_async(&mut scattered_async, None, 0).unwrap()
                };
                h.wait().unwrap();

                (
                    gathered,
                    scattered.to_i32_vec().unwrap(),
                    scattered_async.to_i32_vec().unwrap(),
                )
            });

            assert!(res[0].0.is_none());
            assert!(res[1].0.is_none());
            assert_eq!(res[2].0, Some(vec![vec![1, 2], vec![11, 12], vec![21, 22]]));
            for (r, (_g, sc, sc_async)) in res.iter().enumerate() {
                assert_eq!(sc, &vec![(r as i32) * 100 + 7, (r as i32) * 100 + 9]);
                assert_eq!(sc_async, &vec![-(r as i32) - 1, -(r as i32) - 10]);
            }
        }
    }

    #[test]
    fn batch_isend_irecv_bidirectional_ring_and_tags_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            // 1. Bidirectional large payload exchange (0 <-> 1) + out-of-order tags + FIFO same tag.
            let pair = make_groups(backend, 2);
            let large_n = 131_072usize; // 512 KiB (> typical OS TCP socket buffer)
            let pair_res = run_ranks(pair, move |pg| {
                let r = pg.rank();
                let peer = 1 - r;

                // Validation checks.
                let tiny = Tensor::zeros(&[1], DType::F32, Device::Cpu).unwrap();
                assert!(matches!(
                    pg.batch_isend_irecv(&[P2POp::isend(tiny.clone(), r)]),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    pg.batch_isend_irecv(&[P2POp::irecv(tiny, 99)]),
                    Err(FireError::OutOfBounds(_))
                ));

                // Large bidirectional exchange.
                let send_vals: Vec<f32> = (0..large_n)
                    .map(|i| ((i % 97) as f32) + (r as f32) * 1000.0)
                    .collect();
                let send_t = Tensor::from_f32(&send_vals, &[large_n], Device::Cpu).unwrap();
                let recv_t = Tensor::zeros(&[large_n], DType::F32, Device::Cpu).unwrap();

                let handles = pg
                    .batch_isend_irecv(&[
                        P2POp {
                            kind: P2POpKind::Send,
                            tensor: send_t,
                            peer,
                            tag: 42,
                        },
                        P2POp {
                            kind: P2POpKind::Recv,
                            tensor: recv_t.clone(),
                            peer,
                            tag: 42,
                        },
                    ])
                    .unwrap();
                assert_eq!(handles.len(), 2);
                for h in &handles {
                    h.wait().unwrap();
                    assert!(h.is_completed());
                }

                // Out-of-order tag matching: rank 0 sends tag 10 then tag 20;
                // rank 1 posts recv tag 20 before recv tag 10.
                let tag_res = if r == 0 {
                    let a = Tensor::from_f32(&[10.0, 10.5], &[2], Device::Cpu).unwrap();
                    let b = Tensor::from_f32(&[20.0, 20.5], &[2], Device::Cpu).unwrap();
                    let hs = pg
                        .batch_isend_irecv(&[
                            P2POp::isend(a, 1).with_tag(10),
                            P2POp::isend(b, 1).with_tag(20),
                        ])
                        .unwrap();
                    for h in hs {
                        h.wait().unwrap();
                    }
                    Vec::new()
                } else {
                    let rb = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                    let ra = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                    let hs = pg
                        .batch_isend_irecv(&[
                            P2POp::irecv(rb.clone(), 0).with_tag(20),
                            P2POp::irecv(ra.clone(), 0).with_tag(10),
                        ])
                        .unwrap();
                    for h in hs {
                        h.wait().unwrap();
                    }
                    let mut v = ra.to_f32_vec().unwrap();
                    v.extend(rb.to_f32_vec().unwrap());
                    v
                };

                let got = recv_t.to_f32_vec().unwrap();
                (got[0], got[large_n - 1], tag_res)
            });

            assert_eq!(pair_res[0].0, 1000.0);
            assert_eq!(pair_res[0].1, ((large_n - 1) % 97) as f32 + 1000.0);
            assert_eq!(pair_res[1].0, 0.0);
            assert_eq!(pair_res[1].1, ((large_n - 1) % 97) as f32);
            assert_eq!(pair_res[1].2, vec![10.0, 10.5, 20.0, 20.5]);

            // 2. 4-rank ring shift r -> (r + 1) % 4 without deadlock.
            let ring = make_groups(backend, 4);
            let ring_res = run_ranks(ring, |pg| {
                let r = pg.rank();
                let next = (r + 1) % 4;
                let prev = (r + 3) % 4;
                let send_t =
                    Tensor::from_f32(&[(r as f32) + 1.0, (r as f32) * 10.0], &[2], Device::Cpu)
                        .unwrap();
                let recv_t = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                let hs = pg
                    .batch_isend_irecv(&[
                        P2POp::isend(send_t, next).with_tag(7),
                        P2POp::irecv(recv_t.clone(), prev).with_tag(7),
                    ])
                    .unwrap();
                for h in hs {
                    h.wait().unwrap();
                }
                recv_t.to_f32_vec().unwrap()
            });

            for (r, got) in ring_res.iter().enumerate() {
                let prev = (r + 3) % 4;
                assert_eq!(got, &vec![(prev as f32) + 1.0, (prev as f32) * 10.0]);
            }
        }
    }

    #[test]
    fn p2p_demux_with_moe_collectives_and_new_group_tcp() {
        let groups = make_groups(DistBackend::Tcp, 2);
        let res = run_ranks(groups, |pg| {
            let r = pg.rank();
            if r == 0 {
                let msg = Tensor::from_f32(&[99.5, -12.25], &[2], Device::Cpu).unwrap();
                send(&pg, &msg, 1).unwrap();
            }

            // Execute all_to_all and new_group BEFORE rank 1 calls recv().
            let a2a_in = Tensor::from_f32(&[r as f32, (r + 10) as f32], &[2], Device::Cpu).unwrap();
            let mut a2a_out = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
            pg.all_to_all_single(&mut a2a_out, &a2a_in, None, None)
                .unwrap();

            let sub = pg.new_group(&[0, 1]).unwrap().expect("subgroup");
            barrier(&sub).unwrap();

            let p2p_vals = if r == 1 {
                let dst = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                recv(&pg, &dst, 0).unwrap();
                dst.to_f32_vec().unwrap()
            } else {
                Vec::new()
            };
            (a2a_out.to_f32_vec().unwrap(), p2p_vals)
        });

        assert_eq!(res[0].0, vec![0.0, 1.0]);
        assert_eq!(res[1].0, vec![10.0, 11.0]);
        assert_eq!(res[1].1, vec![99.5, -12.25]);
    }

    #[test]
    fn tcp_concurrent_irecv_with_scatter_and_out_of_order_irecvs_no_deadlock() {
        let groups = make_groups(DistBackend::Tcp, 2);
        let res = run_ranks(groups, |pg| {
            let r = pg.rank();

            // 1. Concurrent async irecv(tag=99) + scatter over Tcp:
            //    Rank 1 posts irecv(tag=99) first so its background worker enters PeerReaderDemux
            //    as the active socket reader BEFORE scatter executes. Rank 0 only sends tag 99
            //    AFTER scatter completes — proving scatter never deadlocks behind irecv.
            let mut scatter_out = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
            let p2p99_vals = if r == 1 {
                let p2p_dst = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                let hs = pg
                    .batch_isend_irecv(&[P2POp::irecv(p2p_dst.clone(), 0).with_tag(99)])
                    .unwrap();
                thread::sleep(Duration::from_millis(25));
                pg.scatter(&mut scatter_out, None, 0).unwrap();
                hs[0].wait().unwrap();
                p2p_dst.to_f32_vec().unwrap()
            } else {
                let c0 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
                let c1 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu).unwrap();
                pg.scatter(&mut scatter_out, Some(&[c0, c1]), 0).unwrap();
                let p2p_src = Tensor::from_f32(&[99.0, -99.0], &[2], Device::Cpu).unwrap();
                let hs = pg
                    .batch_isend_irecv(&[P2POp::isend(p2p_src, 1).with_tag(99)])
                    .unwrap();
                hs[0].wait().unwrap();
                Vec::new()
            };

            // 2. Out-of-order concurrent irecv(tag=10) + irecv(tag=20) over Tcp:
            //    Rank 1 posts irecv(tag=10) first (becomes leader), then concurrently posts
            //    irecv(tag=20) on a second batch worker. Rank 0 sends tag=20 first and waits on a
            //    barrier before sending tag=10, so tag=10 cannot arrive until irecv(tag=20)
            //    completes.
            let ooo_vals = if r == 1 {
                let dst10 = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                let dst20 = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                let h10 = pg
                    .batch_isend_irecv(&[P2POp::irecv(dst10.clone(), 0).with_tag(10)])
                    .unwrap();
                thread::sleep(Duration::from_millis(25));
                let h20 = pg
                    .batch_isend_irecv(&[P2POp::irecv(dst20.clone(), 0).with_tag(20)])
                    .unwrap();
                h20[0].wait().unwrap();
                barrier(&pg).unwrap();
                h10[0].wait().unwrap();
                let mut v = dst10.to_f32_vec().unwrap();
                v.extend(dst20.to_f32_vec().unwrap());
                v
            } else {
                let src20 = Tensor::from_f32(&[20.0, 20.5], &[2], Device::Cpu).unwrap();
                let h20 = pg
                    .batch_isend_irecv(&[P2POp::isend(src20, 1).with_tag(20)])
                    .unwrap();
                h20[0].wait().unwrap();
                barrier(&pg).unwrap();
                let src10 = Tensor::from_f32(&[10.0, 10.5], &[2], Device::Cpu).unwrap();
                let h10 = pg
                    .batch_isend_irecv(&[P2POp::isend(src10, 1).with_tag(10)])
                    .unwrap();
                h10[0].wait().unwrap();
                Vec::new()
            };

            (scatter_out.to_f32_vec().unwrap(), p2p99_vals, ooo_vals)
        });

        assert_eq!(res[0].0, vec![1.0, 2.0]);
        assert_eq!(res[1].0, vec![3.0, 4.0]);
        assert_eq!(res[1].1, vec![99.0, -99.0]);
        assert_eq!(res[1].2, vec![10.0, 10.5, 20.0, 20.5]);
    }

    #[test]
    fn scatter_non_src_byte_length_overflow_does_not_advance_seq() {
        let groups = make_groups(DistBackend::Tcp, 2);
        let res = run_ranks(groups, |pg| {
            let r = pg.rank();
            if r == 1 {
                let mut huge_meta = Tensor::zeros(&[1], DType::F32, Device::Meta)
                    .unwrap()
                    .expand(&[1usize << 62])
                    .unwrap();
                assert!(matches!(
                    pg.scatter(&mut huge_meta, None, 0),
                    Err(FireError::InvalidArgument(_))
                ));
                assert!(matches!(
                    pg.scatter_async(&mut huge_meta, None, 0),
                    Err(FireError::InvalidArgument(_))
                ));
            }

            // Follow-up valid scatter + barrier must stay sequence-aligned without deadlocking.
            let mut out = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
            if r == 0 {
                let c0 = Tensor::from_f32(&[5.0, 6.0], &[2], Device::Cpu).unwrap();
                let c1 = Tensor::from_f32(&[7.0, 8.0], &[2], Device::Cpu).unwrap();
                pg.scatter(&mut out, Some(&[c0, c1]), 0).unwrap();
            } else {
                pg.scatter(&mut out, None, 0).unwrap();
            }
            barrier(&pg).unwrap();
            out.to_f32_vec().unwrap()
        });

        assert_eq!(res[0], vec![5.0, 6.0]);
        assert_eq!(res[1], vec![7.0, 8.0]);
    }
}
