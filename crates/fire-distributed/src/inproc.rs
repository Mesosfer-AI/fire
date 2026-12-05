//! Pure-Rust in-process multi-thread collective and point-to-point rendezvous fabric.
//!
//! Each collective call is assigned a monotonically increasing per-rank sequence number so
//! concurrent synchronous or asynchronous collectives match cleanly across threads without
//! cross-talk or deadlocks.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use crate::collectives::reduce_slices;
use crate::group::DistReduceOp;

const INPROC_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectiveKind {
    Barrier,
    AllReduce,
    Broadcast,
    AllGather,
    ReduceScatter,
}

struct RankSubmission {
    kind: CollectiveKind,
    dtype: DType,
    dims: Vec<usize>,
    reduce_op: Option<DistReduceOp>,
    src_rank: Option<usize>,
    bytes: Vec<u8>,
}

enum CollectiveOutput {
    Empty,
    Shared(Arc<Vec<u8>>),
    Gathered(Arc<Vec<Vec<u8>>>),
    Scattered(Vec<Option<Vec<u8>>>),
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
    world_size: usize,
    slots: Mutex<BTreeMap<u64, SlotEntry>>,
    p2p: Mutex<HashMap<(usize, usize), Arc<P2pChannel>>>,
}

impl InProcTransport {
    /// Creates a new in-process collective fabric for `world_size` participating ranks.
    pub fn new(world_size: usize) -> Self {
        Self {
            world_size,
            slots: Mutex::new(BTreeMap::new()),
            p2p: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the number of ranks bound to this fabric.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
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

    fn get_p2p_channel(&self, src: usize, dst: usize) -> FireResult<Arc<P2pChannel>> {
        let mut map = self
            .p2p
            .lock()
            .map_err(|_| FireError::BackendError("InProc p2p map mutex poisoned".into()))?;
        let ch = map
            .entry((src, dst))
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
            let result = compute_collective(&submissions, self.world_size);
            guard.outcome = Some(result);
            slot.cv.notify_all();
        } else {
            let deadline = Instant::now() + INPROC_TIMEOUT;
            while guard.outcome.is_none() {
                let now = Instant::now();
                if now >= deadline {
                    return Err(FireError::IoError(format!(
                        "InProc collective seq={seq} rank={rank} timed out after {}s waiting for peers",
                        INPROC_TIMEOUT.as_secs()
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                let (next_guard, wait_res) =
                    slot.cv.wait_timeout(guard, remaining).map_err(|_| {
                        FireError::BackendError("InProc condvar wait mutex poisoned".into())
                    })?;
                guard = next_guard;
                if wait_res.timed_out() && guard.outcome.is_none() {
                    return Err(FireError::IoError(format!(
                        "InProc collective seq={seq} rank={rank} timed out after {}s waiting for peers",
                        INPROC_TIMEOUT.as_secs()
                    )));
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
        };
        self.execute_slot(seq, rank, sub, |out| match out {
            CollectiveOutput::Empty => Ok(()),
            _ => Err(FireError::BackendError(
                "Unexpected InProc barrier output".into(),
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

    pub(crate) fn send(
        &self,
        src: usize,
        dst: usize,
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
        let ch = self.get_p2p_channel(src, dst)?;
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
        let ch = self.get_p2p_channel(src, dst)?;
        let mut queue = ch
            .queue
            .lock()
            .map_err(|_| FireError::BackendError("InProc p2p channel mutex poisoned".into()))?;
        let deadline = Instant::now() + INPROC_TIMEOUT;
        while queue.is_empty() {
            let now = Instant::now();
            if now >= deadline {
                return Err(FireError::IoError(format!(
                    "InProc recv(src={src}, dst={dst}) timed out after {}s",
                    INPROC_TIMEOUT.as_secs()
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_q, wait_res) = ch
                .cv
                .wait_timeout(queue, remaining)
                .map_err(|_| FireError::BackendError("InProc p2p condvar poisoned".into()))?;
            queue = next_q;
            if wait_res.timed_out() && queue.is_empty() {
                return Err(FireError::IoError(format!(
                    "InProc recv(src={src}, dst={dst}) timed out after {}s",
                    INPROC_TIMEOUT.as_secs()
                )));
            }
        }
        let msg = queue
            .pop_front()
            .ok_or_else(|| FireError::BackendError("InProc p2p queue unexpectedly empty".into()))?;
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
}

fn compute_collective(
    submissions: &[RankSubmission],
    world_size: usize,
) -> FireResult<CollectiveOutput> {
    let first = submissions
        .first()
        .ok_or_else(|| FireError::InvalidArgument("Empty collective submission set".into()))?;

    for (r, sub) in submissions.iter().enumerate().skip(1) {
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
            if sub.dims != first.dims {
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
            if first.kind != CollectiveKind::Broadcast && sub.bytes.len() != first.bytes.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Collective {:?} byte length mismatch: rank 0 has {}, rank {r} has {}",
                    first.kind,
                    first.bytes.len(),
                    sub.bytes.len()
                )));
            }
        }
    }

    match first.kind {
        CollectiveKind::Barrier => Ok(CollectiveOutput::Empty),
        CollectiveKind::AllReduce => {
            let op = first
                .reduce_op
                .ok_or_else(|| FireError::InvalidArgument("all_reduce missing reduce_op".into()))?;
            let slices: Vec<&[u8]> = submissions.iter().map(|s| s.bytes.as_slice()).collect();
            let reduced = reduce_slices(&slices, first.dtype, op)?;
            Ok(CollectiveOutput::Shared(Arc::new(reduced)))
        }
        CollectiveKind::Broadcast => {
            let src = first
                .src_rank
                .ok_or_else(|| FireError::InvalidArgument("broadcast missing src_rank".into()))?;
            let src_sub = submissions.get(src).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "broadcast src_rank {src} out of bounds for world_size {world_size}"
                ))
            })?;
            Ok(CollectiveOutput::Shared(Arc::new(src_sub.bytes.clone())))
        }
        CollectiveKind::AllGather => {
            let chunks: Vec<Vec<u8>> = submissions.iter().map(|s| s.bytes.clone()).collect();
            Ok(CollectiveOutput::Gathered(Arc::new(chunks)))
        }
        CollectiveKind::ReduceScatter => {
            let op = first.reduce_op.ok_or_else(|| {
                FireError::InvalidArgument("reduce_scatter missing reduce_op".into())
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
                let reduced_chunk = reduce_slices(&slices, first.dtype, op)?;
                scattered.push(Some(reduced_chunk));
            }
            Ok(CollectiveOutput::Scattered(scattered))
        }
    }
}
