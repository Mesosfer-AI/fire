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
