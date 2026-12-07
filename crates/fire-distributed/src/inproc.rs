//! Pure-Rust in-process multi-thread collective and point-to-point rendezvous fabric.
//!
//! Each collective call is assigned a monotonically increasing per-rank sequence number so
//! concurrent synchronous or asynchronous collectives match cleanly across threads without
//! cross-talk or deadlocks.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use crate::collectives::reduce_slices;
use crate::group::DistReduceOp;

const INPROC_TIMEOUT: Duration = Duration::from_secs(30);
static NEXT_INPROC_GROUP_ID: AtomicU64 = AtomicU64::new(1);

type SubgroupKey = (Vec<usize>, u64);
type SubgroupEntry = (Arc<InProcTransport>, usize);
type PeerChunks = Vec<(Vec<usize>, Vec<u8>)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectiveKind {
    Barrier,
    AllReduce,
    Broadcast,
    AllGather,
    ReduceScatter,
    AllToAll,
    Gather,
    Scatter,
}

struct RankSubmission {
    kind: CollectiveKind,
    dtype: DType,
    dims: Vec<usize>,
    reduce_op: Option<DistReduceOp>,
    src_rank: Option<usize>,
    bytes: Vec<u8>,
    per_peer_chunks: PeerChunks,
    expected_recv_dims: Vec<Vec<usize>>,
}

enum CollectiveOutput {
    Empty,
    Shared(Arc<Vec<u8>>),
    Gathered(Arc<Vec<Vec<u8>>>),
    Scattered(Vec<Option<Vec<u8>>>),
    AllToAll(Vec<Option<Vec<Vec<u8>>>>),
}

struct SlotState {
    inputs: Vec<Option<RankSubmission>>,
    arrived: usize,
    outcome: Option<FireResult<CollectiveOutput>>,
}

struct CollectiveSlot {
    state: Mutex<SlotState>,
    cv: Condvar,
}

impl CollectiveSlot {
    fn new(world_size: usize) -> Self {
        let mut inputs = Vec::with_capacity(world_size);
        inputs.resize_with(world_size, || None);
        Self {
            state: Mutex::new(SlotState {
                inputs,
                arrived: 0,
                outcome: None,
            }),
            cv: Condvar::new(),
        }
    }
}

struct SlotEntry {
    slot: Arc<CollectiveSlot>,
    claimed: usize,
}

struct P2pMessage {
    dtype: DType,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

struct P2pChannel {
    queue: Mutex<VecDeque<P2pMessage>>,
    cv: Condvar,
}

impl P2pChannel {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }
}

/// Shared multi-thread transport fabric backing [`crate::DistBackend::InProc`].
pub struct InProcTransport {
    group_id: u64,
    world_size: usize,
    slots: Mutex<BTreeMap<u64, SlotEntry>>,
    p2p: Mutex<HashMap<(usize, usize, u32), Arc<P2pChannel>>>,
    subgroups: Mutex<HashMap<SubgroupKey, SubgroupEntry>>,
}

impl InProcTransport {
    /// Creates a new in-process collective fabric for `world_size` participating ranks.
    pub fn new(world_size: usize) -> Self {
        Self {
            group_id: NEXT_INPROC_GROUP_ID.fetch_add(1, Ordering::Relaxed),
            world_size,
            slots: Mutex::new(BTreeMap::new()),
            p2p: Mutex::new(HashMap::new()),
            subgroups: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the unique monotonic identifier of this fabric instance.
    #[inline]
    pub(crate) fn group_id(&self) -> u64 {
        self.group_id
    }

    /// Returns the number of ranks bound to this fabric.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Joins or creates a dedicated isolated child [`InProcTransport`] for a subgroup
    /// identified by `(sorted_ranks, sub_seq)`.
    pub(crate) fn get_or_create_subgroup(
        &self,
        sorted_ranks: Vec<usize>,
        sub_seq: u64,
        sub_world_size: usize,
    ) -> FireResult<Arc<Self>> {
        if sub_world_size <= 1 {
            return Ok(Arc::new(Self::new(sub_world_size)));
        }
        let key = (sorted_ranks, sub_seq);
        let mut map = self.subgroups.lock().map_err(|_| {
            FireError::BackendError("InProc subgroup rendezvous mutex poisoned".into())
        })?;
        let entry = map
            .entry(key.clone())
            .or_insert_with(|| (Arc::new(Self::new(sub_world_size)), 0));
        let sub = Arc::clone(&entry.0);
        entry.1 += 1;
        if entry.1 >= sub_world_size {
            map.remove(&key);
        }
        Ok(sub)
    }

    fn get_slot(&self, seq: u64) -> FireResult<Arc<CollectiveSlot>> {
        let mut map = self
            .slots
            .lock()
            .map_err(|_| FireError::BackendError("InProc slot table mutex poisoned".into()))?;
        let entry = map.entry(seq).or_insert_with(|| SlotEntry {
            slot: Arc::new(CollectiveSlot::new(self.world_size)),
            claimed: 0,
        });
        let slot = Arc::clone(&entry.slot);
        entry.claimed += 1;
        if entry.claimed >= self.world_size {
            map.remove(&seq);
        }
        Ok(slot)
    }

    fn get_p2p_channel(&self, src: usize, dst: usize, tag: u32) -> FireResult<Arc<P2pChannel>> {
        let mut map = self
            .p2p
            .lock()
            .map_err(|_| FireError::BackendError("InProc p2p map mutex poisoned".into()))?;
        let ch = map
            .entry((src, dst, tag))
            .or_insert_with(|| Arc::new(P2pChannel::new()));
        Ok(Arc::clone(ch))
    }

    fn execute_slot<T>(
        &self,
        seq: u64,
        rank: usize,
        sub: RankSubmission,
        extract: impl FnOnce(&mut CollectiveOutput) -> FireResult<T>,
    ) -> FireResult<T> {
        self.execute_slot_inner(seq, rank, sub, None, extract)
    }

    fn execute_slot_inner<T>(
        &self,
        seq: u64,
        rank: usize,
        sub: RankSubmission,
        monitored_timeout_ms: Option<u64>,
        extract: impl FnOnce(&mut CollectiveOutput) -> FireResult<T>,
    ) -> FireResult<T> {
        if rank >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "InProc rank {rank} out of bounds for world_size {}",
                self.world_size
            )));
        }
        let slot = self.get_slot(seq)?;
        let mut guard = slot
            .state
            .lock()
            .map_err(|_| FireError::BackendError("InProc slot mutex poisoned".into()))?;

        // If a peer already aborted this slot (e.g. monitored_barrier timeout), fail immediately
        // instead of blocking late arrivals until the default timeout expires.
        if let Some(Err(err)) = &guard.outcome {
            return Err(err.clone());
        }

        if guard.inputs[rank].is_some() {
            return Err(FireError::InvalidArgument(format!(
                "InProc duplicate collective submission for rank {rank} at seq {seq}"
            )));
        }
        guard.inputs[rank] = Some(sub);
        guard.arrived += 1;

        if guard.arrived == self.world_size {
            let submissions: Vec<RankSubmission> = guard
                .inputs
                .iter_mut()
                .map(Option::take)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    FireError::BackendError("InProc collective slot missing rank input".into())
                })?;
            let result = compute_collective(submissions, self.world_size);
            guard.outcome = Some(result);
            slot.cv.notify_all();
        } else {
            let deadline = match monitored_timeout_ms {
                Some(ms) => Instant::now().checked_add(Duration::from_millis(ms)),
                None => Instant::now().checked_add(INPROC_TIMEOUT),
            };
            while guard.outcome.is_none() {
                if let Some(d) = deadline {
                    let now = Instant::now();
                    if now >= d {
                        if let Some(ms) = monitored_timeout_ms {
                            let err = FireError::BackendError(format!(
                                "monitored_barrier timed out on rank {rank} after {ms}ms"
                            ));
                            guard.outcome = Some(Err(err.clone()));
                            slot.cv.notify_all();
                            return Err(err);
                        }
                        return Err(FireError::IoError(format!(
                            "InProc collective seq={seq} rank={rank} timed out after {}s waiting for peers",
                            INPROC_TIMEOUT.as_secs()
                        )));
                    }
                    let remaining = d.saturating_duration_since(now);
                    let (next_guard, _) = slot.cv.wait_timeout(guard, remaining).map_err(|_| {
                        FireError::BackendError("InProc condvar wait mutex poisoned".into())
                    })?;
                    guard = next_guard;
                } else {
                    guard = slot.cv.wait(guard).map_err(|_| {
                        FireError::BackendError("InProc condvar wait mutex poisoned".into())
                    })?;
                }
            }
        }

        match guard.outcome.as_mut() {
            Some(Ok(out)) => extract(out),
            Some(Err(err)) => Err(err.clone()),
            None => Err(FireError::BackendError(
                "InProc collective outcome missing after wake".into(),
            )),
        }
    }

    pub(crate) fn barrier(&self, seq: u64, rank: usize) -> FireResult<()> {
        let sub = RankSubmission {
            kind: CollectiveKind::Barrier,
            dtype: DType::U8,
            dims: Vec::new(),
            reduce_op: None,
            src_rank: None,
            bytes: Vec::new(),
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Empty => Ok(()),
            _ => Err(FireError::BackendError(
                "Unexpected InProc barrier output".into(),
            )),
        })
    }

    pub(crate) fn monitored_barrier(
        &self,
        seq: u64,
        rank: usize,
        timeout_ms: u64,
    ) -> FireResult<()> {
        let sub = RankSubmission {
            kind: CollectiveKind::Barrier,
            dtype: DType::U8,
            dims: Vec::new(),
            reduce_op: None,
            src_rank: None,
            bytes: Vec::new(),
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot_inner(seq, rank, sub, Some(timeout_ms), |out| match out {
            CollectiveOutput::Empty => Ok(()),
            _ => Err(FireError::BackendError(
                "Unexpected InProc monitored_barrier output".into(),
            )),
        })
    }

    pub(crate) fn all_reduce(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        dims: Vec<usize>,
        op: DistReduceOp,
        bytes: Vec<u8>,
    ) -> FireResult<Arc<Vec<u8>>> {
        let sub = RankSubmission {
            kind: CollectiveKind::AllReduce,
            dtype,
            dims,
            reduce_op: Some(op),
            src_rank: None,
            bytes,
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Shared(buf) => Ok(Arc::clone(buf)),
            _ => Err(FireError::BackendError(
                "Unexpected InProc all_reduce output".into(),
            )),
        })
    }

    pub(crate) fn broadcast(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        dims: Vec<usize>,
        src_rank: usize,
        bytes: Vec<u8>,
    ) -> FireResult<Arc<Vec<u8>>> {
        let sub = RankSubmission {
            kind: CollectiveKind::Broadcast,
            dtype,
            dims,
            reduce_op: None,
            src_rank: Some(src_rank),
            bytes,
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Shared(buf) => Ok(Arc::clone(buf)),
            _ => Err(FireError::BackendError(
                "Unexpected InProc broadcast output".into(),
            )),
        })
    }

    pub(crate) fn all_gather(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    ) -> FireResult<Arc<Vec<Vec<u8>>>> {
        let sub = RankSubmission {
            kind: CollectiveKind::AllGather,
            dtype,
            dims,
            reduce_op: None,
            src_rank: None,
            bytes,
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Gathered(chunks) => Ok(Arc::clone(chunks)),
            _ => Err(FireError::BackendError(
                "Unexpected InProc all_gather output".into(),
            )),
        })
    }

    pub(crate) fn reduce_scatter(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        dims: Vec<usize>,
        op: DistReduceOp,
        bytes: Vec<u8>,
    ) -> FireResult<Vec<u8>> {
        let sub = RankSubmission {
            kind: CollectiveKind::ReduceScatter,
            dtype,
            dims,
            reduce_op: Some(op),
            src_rank: None,
            bytes,
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Scattered(chunks) => {
                chunks.get_mut(rank).and_then(Option::take).ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing InProc reduce_scatter chunk for rank {rank}"
                    ))
                })
            }
            _ => Err(FireError::BackendError(
                "Unexpected InProc reduce_scatter output".into(),
            )),
        })
    }

    pub(crate) fn all_to_all(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        send_chunks: PeerChunks,
        expected_recv_dims: Vec<Vec<usize>>,
    ) -> FireResult<Vec<Vec<u8>>> {
        let sub = RankSubmission {
            kind: CollectiveKind::AllToAll,
            dtype,
            dims: Vec::new(),
            reduce_op: None,
            src_rank: None,
            bytes: Vec::new(),
            per_peer_chunks: send_chunks,
            expected_recv_dims,
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::AllToAll(rows) => {
                rows.get_mut(rank).and_then(Option::take).ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing InProc all_to_all output row for rank {rank}"
                    ))
                })
            }
            _ => Err(FireError::BackendError(
                "Unexpected InProc all_to_all output".into(),
            )),
        })
    }

    pub(crate) fn gather(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        dims: Vec<usize>,
        dst: usize,
        bytes: Vec<u8>,
    ) -> FireResult<Option<Arc<Vec<Vec<u8>>>>> {
        let sub = RankSubmission {
            kind: CollectiveKind::Gather,
            dtype,
            dims,
            reduce_op: None,
            src_rank: Some(dst),
            bytes,
            per_peer_chunks: Vec::new(),
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Gathered(chunks) => {
                if rank == dst {
                    Ok(Some(Arc::clone(chunks)))
                } else {
                    Ok(None)
                }
            }
            _ => Err(FireError::BackendError(
                "Unexpected InProc gather output".into(),
            )),
        })
    }

    pub(crate) fn scatter(
        &self,
        seq: u64,
        rank: usize,
        dtype: DType,
        expected_dims: Vec<usize>,
        src: usize,
        scatter_chunks: PeerChunks,
    ) -> FireResult<Vec<u8>> {
        let sub = RankSubmission {
            kind: CollectiveKind::Scatter,
            dtype,
            dims: expected_dims,
            reduce_op: None,
            src_rank: Some(src),
            bytes: Vec::new(),
            per_peer_chunks: scatter_chunks,
            expected_recv_dims: Vec::new(),
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Scattered(chunks) => {
                chunks.get_mut(rank).and_then(Option::take).ok_or_else(|| {
                    FireError::BackendError(format!("Missing InProc scatter chunk for rank {rank}"))
                })
            }
            _ => Err(FireError::BackendError(
                "Unexpected InProc scatter output".into(),
            )),
        })
    }

    pub(crate) fn send(
        &self,
        src: usize,
        dst: usize,
        dtype: DType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    ) -> FireResult<()> {
        self.send_tagged(src, dst, 0, dtype, dims, bytes)
    }

    pub(crate) fn send_tagged(
        &self,
        src: usize,
        dst: usize,
        tag: u32,
        dtype: DType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    ) -> FireResult<()> {
        if src >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "send: src rank {src} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if dst >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "send: dst rank {dst} out of bounds for world_size {}",
                self.world_size
            )));
        }
        let ch = self.get_p2p_channel(src, dst, tag)?;
        let mut queue = ch
            .queue
            .lock()
            .map_err(|_| FireError::BackendError("InProc p2p channel mutex poisoned".into()))?;
        queue.push_back(P2pMessage { dtype, dims, bytes });
        ch.cv.notify_one();
        Ok(())
    }

    pub(crate) fn recv(
        &self,
        dst: usize,
        src: usize,
        expected_dtype: DType,
        expected_dims: &[usize],
    ) -> FireResult<Vec<u8>> {
        self.recv_tagged(dst, src, 0, expected_dtype, expected_dims)
    }

    fn pop_p2p_message(&self, dst: usize, src: usize, tag: u32) -> FireResult<P2pMessage> {
        if dst >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "recv: dst rank {dst} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if src >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "recv: src rank {src} out of bounds for world_size {}",
                self.world_size
            )));
        }
        let ch = self.get_p2p_channel(src, dst, tag)?;
        let mut queue = ch
            .queue
            .lock()
            .map_err(|_| FireError::BackendError("InProc p2p channel mutex poisoned".into()))?;
        let deadline = Instant::now().checked_add(INPROC_TIMEOUT);
        while queue.is_empty() {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::IoError(format!(
                        "InProc recv(src={src}, dst={dst}, tag={tag}) timed out after {}s",
                        INPROC_TIMEOUT.as_secs()
                    )));
                }
                let remaining = d.saturating_duration_since(now);
                let (next_q, _) = ch
                    .cv
                    .wait_timeout(queue, remaining)
                    .map_err(|_| FireError::BackendError("InProc p2p condvar poisoned".into()))?;
                queue = next_q;
            } else {
                queue = ch
                    .cv
                    .wait(queue)
                    .map_err(|_| FireError::BackendError("InProc p2p condvar poisoned".into()))?;
            }
        }
        queue
            .pop_front()
            .ok_or_else(|| FireError::BackendError("InProc p2p queue unexpectedly empty".into()))
    }

    pub(crate) fn recv_tagged(
        &self,
        dst: usize,
        src: usize,
        tag: u32,
        expected_dtype: DType,
        expected_dims: &[usize],
    ) -> FireResult<Vec<u8>> {
        let msg = self.pop_p2p_message(dst, src, tag)?;
        if msg.dtype != expected_dtype {
            return Err(FireError::DTypeMismatch(format!(
                "recv(src={src}): dtype mismatch (expected {expected_dtype}, received {})",
                msg.dtype
            )));
        }
        if msg.dims != expected_dims {
            return Err(FireError::ShapeMismatch(format!(
                "recv(src={src}): shape mismatch (expected {expected_dims:?}, received {:?})",
                msg.dims
            )));
        }
        Ok(msg.bytes)
    }

    pub(crate) fn recv_varlen_u8(&self, dst: usize, src: usize) -> FireResult<Vec<u8>> {
        let msg = self.pop_p2p_message(dst, src, 0)?;
        if msg.dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "recv_bytes(src={src}): expected U8 frame, received {}",
                msg.dtype
            )));
        }
        if msg.dims.len() != 1 || msg.dims[0] != msg.bytes.len() {
            return Err(FireError::ShapeMismatch(format!(
                "recv_bytes(src={src}): invalid U8 frame shape {:?} for {} bytes",
                msg.dims,
                msg.bytes.len()
            )));
        }
        Ok(msg.bytes)
    }
}

fn compute_collective(
    mut submissions: Vec<RankSubmission>,
    world_size: usize,
) -> FireResult<CollectiveOutput> {
    if submissions.len() != world_size {
        return Err(FireError::BackendError(format!(
            "InProc collective submission count {} does not match world_size {world_size}",
            submissions.len()
        )));
    }
    let (first_kind, first_dtype, first_reduce_op, first_src_rank) = {
        let Some((first, rest)) = submissions.split_first() else {
            return Err(FireError::InvalidArgument(
                "Empty collective submission set".into(),
            ));
        };
        let check_uniform_shape = !matches!(
            first.kind,
            CollectiveKind::Barrier | CollectiveKind::AllToAll | CollectiveKind::Scatter
        );
        let check_uniform_bytes = check_uniform_shape && first.kind != CollectiveKind::Broadcast;
        for (idx, sub) in rest.iter().enumerate() {
            let r = idx + 1;
            if sub.kind != first.kind {
                return Err(FireError::InvalidArgument(format!(
                    "Collective mismatch across ranks: rank 0 called {:?}, rank {r} called {:?}",
                    first.kind, sub.kind
                )));
            }
            if first.kind != CollectiveKind::Barrier {
                if sub.dtype != first.dtype {
                    return Err(FireError::DTypeMismatch(format!(
                        "Collective {:?} dtype mismatch: rank 0 has {}, rank {r} has {}",
                        first.kind, first.dtype, sub.dtype
                    )));
                }
                if check_uniform_shape && sub.dims != first.dims {
                    return Err(FireError::ShapeMismatch(format!(
                        "Collective {:?} shape mismatch: rank 0 has {:?}, rank {r} has {:?}",
                        first.kind, first.dims, sub.dims
                    )));
                }
                if sub.reduce_op != first.reduce_op {
                    return Err(FireError::InvalidArgument(format!(
                        "Collective {:?} reduce_op mismatch: rank 0 has {:?}, rank {r} has {:?}",
                        first.kind, first.reduce_op, sub.reduce_op
                    )));
                }
                if sub.src_rank != first.src_rank {
                    return Err(FireError::InvalidArgument(format!(
                        "Collective {:?} src_rank mismatch: rank 0 has {:?}, rank {r} has {:?}",
                        first.kind, first.src_rank, sub.src_rank
                    )));
                }
                if check_uniform_bytes && sub.bytes.len() != first.bytes.len() {
                    return Err(FireError::ShapeMismatch(format!(
                        "Collective {:?} byte length mismatch: rank 0 has {}, rank {r} has {}",
                        first.kind,
                        first.bytes.len(),
                        sub.bytes.len()
                    )));
                }
            }
        }
        (first.kind, first.dtype, first.reduce_op, first.src_rank)
    };

    match first_kind {
        CollectiveKind::Barrier => Ok(CollectiveOutput::Empty),
        CollectiveKind::AllReduce => {
            let op = first_reduce_op
                .ok_or_else(|| FireError::InvalidArgument("all_reduce missing reduce_op".into()))?;
            let slices: Vec<&[u8]> = submissions.iter().map(|s| s.bytes.as_slice()).collect();
            let reduced = reduce_slices(&slices, first_dtype, op)?;
            Ok(CollectiveOutput::Shared(Arc::new(reduced)))
        }
        CollectiveKind::Broadcast => {
            let src = first_src_rank
                .ok_or_else(|| FireError::InvalidArgument("broadcast missing src_rank".into()))?;
            let src_sub = submissions.get_mut(src).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "broadcast src_rank {src} out of bounds for world_size {world_size}"
                ))
            })?;
            Ok(CollectiveOutput::Shared(Arc::new(std::mem::take(
                &mut src_sub.bytes,
            ))))
        }
        CollectiveKind::AllGather | CollectiveKind::Gather => {
            let chunks: Vec<Vec<u8>> = submissions.into_iter().map(|s| s.bytes).collect();
            Ok(CollectiveOutput::Gathered(Arc::new(chunks)))
        }
        CollectiveKind::ReduceScatter => {
            let op = first_reduce_op.ok_or_else(|| {
                FireError::InvalidArgument("reduce_scatter missing reduce_op".into())
            })?;
            let first = submissions.first().ok_or_else(|| {
                FireError::InvalidArgument("Empty reduce_scatter submission set".into())
            })?;
            if first.dims.is_empty() || !first.dims[0].is_multiple_of(world_size) {
                return Err(FireError::ShapeMismatch(format!(
                    "reduce_scatter requires dim 0 ({:?}) divisible by world_size ({world_size})",
                    first.dims
                )));
            }
            let total_bytes = first.bytes.len();
            if !total_bytes.is_multiple_of(world_size) {
                return Err(FireError::ShapeMismatch(format!(
                    "reduce_scatter byte length {total_bytes} not divisible by world_size {world_size}"
                )));
            }
            let chunk_bytes = total_bytes / world_size;
            let mut scattered = Vec::with_capacity(world_size);
            for target_rank in 0..world_size {
                let start = target_rank * chunk_bytes;
                let end = start + chunk_bytes;
                let slices: Vec<&[u8]> = submissions.iter().map(|s| &s.bytes[start..end]).collect();
                let reduced_chunk = reduce_slices(&slices, first_dtype, op)?;
                scattered.push(Some(reduced_chunk));
            }
            Ok(CollectiveOutput::Scattered(scattered))
        }
        CollectiveKind::AllToAll => {
            for (r, sub) in submissions.iter().enumerate() {
                if sub.per_peer_chunks.len() != world_size {
                    return Err(FireError::ShapeMismatch(format!(
                        "all_to_all rank {r} send chunks length {} != world_size {world_size}",
                        sub.per_peer_chunks.len()
                    )));
                }
                if sub.expected_recv_dims.len() != world_size {
                    return Err(FireError::ShapeMismatch(format!(
                        "all_to_all rank {r} expected recv dims length {} != world_size {world_size}",
                        sub.expected_recv_dims.len()
                    )));
                }
            }
            for (src, src_sub) in submissions.iter().enumerate() {
                for (dst, dst_sub) in submissions.iter().enumerate() {
                    let sent_dims = &src_sub.per_peer_chunks[dst].0;
                    let exp_dims = &dst_sub.expected_recv_dims[src];
                    if sent_dims != exp_dims {
                        return Err(FireError::ShapeMismatch(format!(
                            "all_to_all shape mismatch from rank {src} to rank {dst}: sent {sent_dims:?}, expected {exp_dims:?}"
                        )));
                    }
                }
            }
            let mut matrix: Vec<Vec<Vec<u8>>> = (0..world_size)
                .map(|_| Vec::with_capacity(world_size))
                .collect();
            for src_sub in submissions {
                for (dst, (_dims, bytes)) in src_sub.per_peer_chunks.into_iter().enumerate() {
                    matrix[dst].push(bytes);
                }
            }
            let rows: Vec<Option<Vec<Vec<u8>>>> = matrix.into_iter().map(Some).collect();
            Ok(CollectiveOutput::AllToAll(rows))
        }
        CollectiveKind::Scatter => {
            let src = first_src_rank
                .ok_or_else(|| FireError::InvalidArgument("scatter missing src_rank".into()))?;
            if src >= world_size {
                return Err(FireError::OutOfBounds(format!(
                    "scatter src_rank {src} out of bounds for world_size {world_size}"
                )));
            }
            if submissions[src].per_peer_chunks.len() != world_size {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter src rank {src} chunks length {} != world_size {world_size}",
                    submissions[src].per_peer_chunks.len()
                )));
            }
            for (dst, dst_sub) in submissions.iter().enumerate() {
                let sent_dims = &submissions[src].per_peer_chunks[dst].0;
                if sent_dims != &dst_sub.dims {
                    return Err(FireError::ShapeMismatch(format!(
                        "scatter shape mismatch for rank {dst}: src {src} sent {sent_dims:?}, expected {:?}",
                        dst_sub.dims
                    )));
                }
            }
            let src_chunks = std::mem::take(&mut submissions[src].per_peer_chunks);
            let scattered: Vec<Option<Vec<u8>>> = src_chunks
                .into_iter()
                .map(|(_dims, bytes)| Some(bytes))
                .collect();
            Ok(CollectiveOutput::Scattered(scattered))
        }
    }
}
