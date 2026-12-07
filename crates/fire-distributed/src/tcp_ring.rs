//! Pure-Rust multi-process / multi-socket TCP rendezvous, star collectives, bandwidth-optimal
//! ring all-reduce, and direct peer-to-peer transport.
//!
//! Wire framing on every socket uses little-endian length-prefixed frames:
//! `[u32 tag][u64 byte_len][payload]`.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use crate::collectives::{
    divide_inplace, reduce_pair_inplace, reduce_slices, validate_reduce_dtype_op,
};
use crate::group::DistReduceOp;

const SOCKET_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_RETRY_TIMEOUT: Duration = Duration::from_secs(15);
const CONNECT_RETRY_SLEEP: Duration = Duration::from_millis(10);
const ACCEPT_POLL_SLEEP: Duration = Duration::from_millis(2);
const MAX_FRAME_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_PENDING_PEER_FRAMES: usize = 1024;
const RING_ALLREDUCE_THRESHOLD_ELEMS: usize = 4096;

// Wire frame tags.
const TAG_HANDSHAKE: u32 = 0x0001;
const TAG_PEER_TABLE: u32 = 0x0002;
const TAG_PEER_HELLO: u32 = 0x0003;
const TAG_BARRIER: u32 = 0x0010;
const TAG_BARRIER_ACK: u32 = 0x0011;
const TAG_ALL_REDUCE: u32 = 0x0020;
const TAG_ALL_REDUCE_RESULT: u32 = 0x0021;
const TAG_META_CHECK: u32 = 0x0022;
const TAG_META_OK: u32 = 0x0023;
const TAG_RING_REDUCE: u32 = 0x0024;
const TAG_RING_GATHER: u32 = 0x0025;
const TAG_BROADCAST_REQ: u32 = 0x0030;
const TAG_BROADCAST_RESULT: u32 = 0x0031;
const TAG_ALL_GATHER: u32 = 0x0040;
const TAG_ALL_GATHER_RESULT: u32 = 0x0041;
const TAG_REDUCE_SCATTER: u32 = 0x0050;
const TAG_REDUCE_SCATTER_RESULT: u32 = 0x0051;
const TAG_P2P: u32 = 0x0060;
const TAG_ALL_TO_ALL: u32 = 0x0062;
const TAG_GATHER: u32 = 0x0063;
const TAG_GATHER_ACK: u32 = 0x0064;
const TAG_SCATTER: u32 = 0x0065;
const TAG_SCATTER_ACK: u32 = 0x0066;
const TAG_SUBGROUP_INIT: u32 = 0x0070;
const TAG_ABORT: u32 = 0xFFFE;
const TAG_ERROR: u32 = 0xFFFF;

// Wire error kind tags for structured cross-rank error propagation.
const ERR_SHAPE: u8 = 1;
const ERR_DTYPE: u8 = 2;
const ERR_INVALID: u8 = 3;
const ERR_OOB: u8 = 4;
const ERR_IO: u8 = 5;
const ERR_BACKEND: u8 = 6;

struct SelfP2pMessage {
    dtype: DType,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

enum StarRole {
    SingleRank,
    Master {
        /// Indexed by `worker_rank - 1` (`0..world_size - 1`).
        workers: Vec<Mutex<TcpStream>>,
    },
    Worker {
        master: Mutex<TcpStream>,
    },
}

struct PeerReaderState {
    pending: HashMap<u32, VecDeque<Vec<u8>>>,
    pending_p2p: HashMap<u32, VecDeque<Vec<u8>>>,
    pending_count: usize,
    reading: bool,
}

/// Leader-follower per-peer socket demultiplexer.
///
/// At most one thread reads from `stream` at a time (`state.reading == true`) without holding
/// `state` across blocking socket I/O. Concurrent callers waiting for different wire or P2P tags
/// wait on `cv` and wake immediately when the active leader deposits a frame or finishes reading.
struct PeerReaderDemux {
    stream: Mutex<TcpStream>,
    state: Mutex<PeerReaderState>,
    cv: Condvar,
}

impl PeerReaderDemux {
    fn new(stream: TcpStream) -> Self {
        Self {
            stream: Mutex::new(stream),
            state: Mutex::new(PeerReaderState {
                pending: HashMap::new(),
                pending_p2p: HashMap::new(),
                pending_count: 0,
                reading: false,
            }),
            cv: Condvar::new(),
        }
    }
}

struct ReadingGuard<'a> {
    demux: &'a PeerReaderDemux,
    active: bool,
}

impl<'a> ReadingGuard<'a> {
    fn new(demux: &'a PeerReaderDemux) -> Self {
        Self {
            demux,
            active: true,
        }
    }

    fn disarm_with_state(&mut self, state: &mut PeerReaderState) {
        if self.active {
            state.reading = false;
            self.active = false;
            self.demux.cv.notify_all();
        }
    }
}

impl Drop for ReadingGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut state) = self.demux.state.lock() {
                state.reading = false;
                self.demux.cv.notify_all();
            } else {
                self.demux.cv.notify_all();
            }
        }
    }
}

struct SeqGateState {
    next_seq: u64,
    skipped: BTreeSet<u64>,
}

impl SeqGateState {
    fn advance_skipped(&mut self) {
        while self.skipped.remove(&self.next_seq) {
            self.next_seq = self.next_seq.saturating_add(1);
        }
    }
}

struct SeqGate {
    state: Mutex<SeqGateState>,
    cv: Condvar,
}

impl SeqGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(SeqGateState {
                next_seq: 0,
                skipped: BTreeSet::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn enter(&self, seq: u64) -> FireResult<SeqGuard<'_>> {
        self.enter_with_timeout(seq, SOCKET_TIMEOUT)
    }

    fn enter_with_timeout(&self, seq: u64, timeout: Duration) -> FireResult<SeqGuard<'_>> {
        self.enter_with_deadline(seq, Instant::now().checked_add(timeout), || {
            FireError::IoError("TCP collective sequence gate timed out".into())
        })
    }

    fn enter_with_deadline(
        &self,
        seq: u64,
        deadline: Option<Instant>,
        timeout_err: impl FnOnce() -> FireError,
    ) -> FireResult<SeqGuard<'_>> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| FireError::BackendError("TCP sequence gate mutex poisoned".into()))?;
        while state.next_seq != seq {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    if seq >= state.next_seq {
                        state.skipped.insert(seq);
                        state.advance_skipped();
                        self.cv.notify_all();
                    }
                    return Err(timeout_err());
                }
                let remaining = d.saturating_duration_since(now);
                let (next_state, _) = self.cv.wait_timeout(state, remaining).map_err(|_| {
                    FireError::BackendError("TCP sequence gate condvar poisoned".into())
                })?;
                state = next_state;
            } else {
                state = self.cv.wait(state).map_err(|_| {
                    FireError::BackendError("TCP sequence gate condvar poisoned".into())
                })?;
            }
        }
        Ok(SeqGuard { gate: self, seq })
    }
}

struct SeqGuard<'a> {
    gate: &'a SeqGate,
    seq: u64,
}

impl Drop for SeqGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.gate.state.lock() {
            if state.next_seq == self.seq {
                state.next_seq = self.seq.saturating_add(1);
                state.advance_skipped();
                self.gate.cv.notify_all();
            }
        }
    }
}

/// Real OS TCP socket transport backing [`crate::DistBackend::Tcp`].
pub struct TcpTransport {
    rank: usize,
    world_size: usize,
    local_host: String,
    star: StarRole,
    /// Dedicated per-peer read halves with leader-follower tag demultiplexing (`None` at `peer == rank`).
    peer_reads: Vec<Option<PeerReaderDemux>>,
    /// Dedicated per-peer write halves (`None` at `peer == rank`).
    peer_writes: Vec<Option<Mutex<TcpStream>>>,
    /// Loopback queues keyed by P2P tag for self-rank point-to-point send/recv.
    self_p2p: Mutex<HashMap<u32, VecDeque<SelfP2pMessage>>>,
    self_p2p_cv: Condvar,
    /// Strict FIFO collective sequencer so pipelined async ops never interleave on sockets.
    seq_gate: SeqGate,
    /// Latched fatal abort reason set whenever `monitored_barrier` aborts or times out,
    /// preventing subsequent collectives from silently desynchronizing on torn/orphaned star frames.
    star_aborted: Mutex<Option<String>>,
}

impl TcpTransport {
    /// Creates a single-rank TCP transport requiring no sockets.
    pub(crate) fn single_rank() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            local_host: "127.0.0.1".to_string(),
            star: StarRole::SingleRank,
            peer_reads: vec![None],
            peer_writes: vec![None],
            self_p2p: Mutex::new(HashMap::new()),
            self_p2p_cv: Condvar::new(),
            seq_gate: SeqGate::new(),
            star_aborted: Mutex::new(None),
        }
    }

    fn check_star_aborted(&self) -> FireResult<()> {
        let guard = self.star_aborted.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reason) = guard.as_deref() {
            return Err(FireError::BackendError(format!(
                "TCP collective transport aborted by prior monitored_barrier failure: {reason}"
            )));
        }
        Ok(())
    }

    /// Latches the fatal abort reason on this transport and optionally closes the write half
    /// of star sockets (only after flushing any `TAG_ABORT` frame) so peers observe EOF cleanly.
    /// Callers MUST NOT hold any `self.star` stream mutex when passing `shutdown_write == true`.
    fn poison_star(&self, err: &FireError, shutdown_write: bool) {
        {
            let mut guard = self.star_aborted.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(err.to_string());
            }
        }
        if shutdown_write {
            match &self.star {
                StarRole::SingleRank => {}
                StarRole::Master { workers } => {
                    for w_lock in workers {
                        if let Ok(stream) = w_lock.lock() {
                            let _ = stream.shutdown(Shutdown::Write);
                        }
                    }
                }
                StarRole::Worker { master } => {
                    if let Ok(stream) = master.lock() {
                        let _ = stream.shutdown(Shutdown::Write);
                    }
                }
            }
        }
    }

    /// Returns the local IP address suitable for binding an ephemeral subgroup rendezvous socket.
    #[inline]
    pub(crate) fn subgroup_bind_ip(&self) -> &str {
        &self.local_host
    }

    /// Connects (or binds, for rank 0) into a TCP process group at `master_addr:master_port`.
    pub(crate) fn connect(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        master_port: u16,
    ) -> FireResult<Self> {
        if world_size == 1 {
            return Ok(Self::single_rank());
        }
        let host = normalize_host(master_addr);
        if rank == 0 {
            let bind_addr = resolve_bind_addr(&host, master_port)?;
            let listener = TcpListener::bind(bind_addr).map_err(|e| {
                FireError::IoError(format!(
                    "TCP rank 0 failed to bind {host}:{master_port}: {e}"
                ))
            })?;
            Self::from_bound_listener(listener, world_size)
        } else {
            Self::connect_worker(rank, world_size, &host, master_port)
        }
    }

    /// Completes rank-0 rendezvous using an already-bound [`TcpListener`] (eliminating ephemeral
    /// port bind races).
    pub(crate) fn from_bound_listener(
        listener: TcpListener,
        world_size: usize,
    ) -> FireResult<Self> {
        if world_size == 1 {
            return Ok(Self::single_rank());
        }
        let master_local = listener
            .local_addr()
            .map_err(|e| FireError::IoError(format!("Failed to read listener local_addr: {e}")))?;
        let peer_bind_ip = peer_bind_ip_for(master_local);
        let peer_listener = TcpListener::bind((peer_bind_ip, 0))
            .map_err(|e| FireError::IoError(format!("Rank 0 failed to bind peer listener: {e}")))?;
        let my_peer_port = peer_listener
            .local_addr()
            .map_err(|e| FireError::IoError(format!("Failed to read peer listener port: {e}")))?
            .port();

        let mut worker_streams: Vec<Option<TcpStream>> =
            (0..world_size - 1).map(|_| None).collect();
        let mut peer_table: Vec<(String, u16)> = vec![(String::new(), 0); world_size];
        let mut rank0_ip = master_local.ip().to_string();
        if rank0_ip == "0.0.0.0" {
            rank0_ip = "127.0.0.1".to_string();
        } else if rank0_ip == "::" {
            rank0_ip = "::1".to_string();
        }

        let deadline = Instant::now() + SOCKET_TIMEOUT;
        let mut registered = 0usize;
        while registered < world_size - 1 {
            let mut stream = accept_with_deadline(&listener, deadline, "rank 0 rendezvous")?;
            configure_stream(&stream)?;
            let (tag, payload) = read_frame(&mut stream)?;
            if tag != TAG_HANDSHAKE || payload.len() != 6 {
                let err = FireError::InvalidArgument(format!(
                    "Invalid TCP handshake frame (tag={tag:#x}, len={})",
                    payload.len()
                ));
                let _ = send_error_frame(&mut stream, &err);
                return Err(err);
            }
            let worker_rank =
                u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
            let worker_peer_port = u16::from_le_bytes([payload[4], payload[5]]);
            if worker_rank == 0 || worker_rank >= world_size {
                let err = FireError::OutOfBounds(format!(
                    "Worker handshake rank {worker_rank} out of bounds for world_size {world_size}"
                ));
                let _ = send_error_frame(&mut stream, &err);
                return Err(err);
            }
            if worker_streams[worker_rank - 1].is_some() {
                let err = FireError::InvalidArgument(format!(
                    "Duplicate worker handshake for rank {worker_rank}"
                ));
                let _ = send_error_frame(&mut stream, &err);
                return Err(err);
            }
            let peer_ip = stream
                .peer_addr()
                .map_err(|e| FireError::IoError(format!("Failed to query worker peer_addr: {e}")))?
                .ip()
                .to_string();
            if let Ok(local) = stream.local_addr() {
                rank0_ip = local.ip().to_string();
            }
            peer_table[worker_rank] = (peer_ip, worker_peer_port);
            worker_streams[worker_rank - 1] = Some(stream);
            registered += 1;
        }
        let local_host = rank0_ip.clone();
        peer_table[0] = (rank0_ip, my_peer_port);

        let table_bytes = encode_peer_table(&peer_table)?;
        let mut workers = Vec::with_capacity(world_size - 1);
        for slot in worker_streams {
            let mut stream = slot.ok_or_else(|| {
                FireError::BackendError("Missing worker stream after TCP handshake".into())
            })?;
            write_frame(&mut stream, TAG_PEER_TABLE, &table_bytes)?;
            workers.push(Mutex::new(stream));
        }

        let (peer_reads, peer_writes) =
            establish_peer_mesh(0, world_size, peer_listener, &peer_table)?;
        Ok(Self {
            rank: 0,
            world_size,
            local_host,
            star: StarRole::Master { workers },
            peer_reads,
            peer_writes,
            self_p2p: Mutex::new(HashMap::new()),
            self_p2p_cv: Condvar::new(),
            seq_gate: SeqGate::new(),
            star_aborted: Mutex::new(None),
        })
    }

    fn connect_worker(
        rank: usize,
        world_size: usize,
        host: &str,
        master_port: u16,
    ) -> FireResult<Self> {
        let target = resolve_bind_addr(host, master_port)?;
        let peer_bind_ip = peer_bind_ip_for(target);
        let peer_listener = TcpListener::bind((peer_bind_ip, 0)).map_err(|e| {
            FireError::IoError(format!("Rank {rank} failed to bind peer listener: {e}"))
        })?;
        let my_peer_port = peer_listener
            .local_addr()
            .map_err(|e| FireError::IoError(format!("Failed to read peer listener port: {e}")))?
            .port();

        let mut master = connect_with_retry(target, CONNECT_RETRY_TIMEOUT)?;
        configure_stream(&master)?;
        let mut local_host = master
            .local_addr()
            .map(|a| a.ip().to_string())
            .unwrap_or_else(|_| "127.0.0.1".to_string());
        if local_host == "0.0.0.0" {
            local_host = "127.0.0.1".to_string();
        } else if local_host == "::" {
            local_host = "::1".to_string();
        }

        let mut handshake = [0u8; 6];
        handshake[0..4].copy_from_slice(&(rank as u32).to_le_bytes());
        handshake[4..6].copy_from_slice(&my_peer_port.to_le_bytes());
        write_frame(&mut master, TAG_HANDSHAKE, &handshake)?;

        let (tag, payload) = read_frame(&mut master)?;
        if tag == TAG_ERROR {
            return Err(decode_error_payload(&payload));
        }
        if tag != TAG_PEER_TABLE {
            return Err(FireError::IoError(format!(
                "Rank {rank} expected TAG_PEER_TABLE, got {tag:#x}"
            )));
        }
        let peer_table = decode_peer_table(&payload, world_size)?;
        let (peer_reads, peer_writes) =
            establish_peer_mesh(rank, world_size, peer_listener, &peer_table)?;

        Ok(Self {
            rank,
            world_size,
            local_host,
            star: StarRole::Worker {
                master: Mutex::new(master),
            },
            peer_reads,
            peer_writes,
            self_p2p: Mutex::new(HashMap::new()),
            self_p2p_cv: Condvar::new(),
            seq_gate: SeqGate::new(),
            star_aborted: Mutex::new(None),
        })
    }

    /// Advances the internal FIFO collective sequence gate past an unexecuted sequence number `seq`
    /// after an earlier step in a multi-sequence collective failed, preventing subsequent
    /// collectives on this transport from timing out on `seq_gate`.
    pub(crate) fn skip_seq(&self, seq: u64) -> bool {
        if self.world_size <= 1 {
            return true;
        }
        self.seq_gate.enter(seq).is_ok()
    }

    pub(crate) fn monitored_barrier(&self, seq: u64, timeout_ms: u64) -> FireResult<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        self.check_star_aborted()?;
        let deadline = Instant::now().checked_add(Duration::from_millis(timeout_ms));
        let rank = self.rank;
        let _guard = match self.seq_gate.enter_with_deadline(seq, deadline, || {
            FireError::BackendError(format!(
                "monitored_barrier timed out on rank {rank} after {timeout_ms}ms"
            ))
        }) {
            Ok(g) => g,
            Err(err) => {
                // Earlier collective still holds stream locks; latch local abort without closing sockets.
                self.poison_star(&err, false);
                return Err(err);
            }
        };
        self.check_star_aborted()?;

        match &self.star {
            StarRole::SingleRank => Ok(()),
            StarRole::Master { workers } => {
                let mut readers: Vec<PartialFrame> =
                    (0..workers.len()).map(|_| PartialFrame::new()).collect();
                let mut done = vec![false; workers.len()];
                let mut worker_sent_abort = vec![false; workers.len()];
                let mut remaining = workers.len();
                let mut abort_err: Option<FireError> = None;
                let mut sleep_ms = 1u64;

                while remaining > 0 && abort_err.is_none() {
                    let mut progressed = false;
                    for (idx, w_lock) in workers.iter().enumerate() {
                        let mut stream = lock_stream(w_lock, "monitored_barrier master read")?;
                        if !done[idx] {
                            match readers[idx].try_read_nonblocking(&mut stream) {
                                Ok(Some((tag, payload))) => {
                                    progressed = true;
                                    if tag == TAG_BARRIER {
                                        done[idx] = true;
                                        remaining -= 1;
                                    } else if tag == TAG_ABORT || tag == TAG_ERROR {
                                        worker_sent_abort[idx] = true;
                                        abort_err = Some(decode_error_payload(&payload));
                                        break;
                                    } else {
                                        abort_err = Some(FireError::InvalidArgument(format!(
                                            "monitored_barrier mismatch: expected TAG_BARRIER from rank {}, got {tag:#x}",
                                            idx + 1
                                        )));
                                        break;
                                    }
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    worker_sent_abort[idx] = true;
                                    abort_err = Some(e);
                                    break;
                                }
                            }
                        } else {
                            // Keep polling already-arrived workers non-blockingly so a worker
                            // timeout (`TAG_ABORT`) aborts Master and sibling workers immediately
                            // while waiting for stragglers.
                            match readers[idx].try_read_nonblocking(&mut stream) {
                                Ok(Some((tag, payload))) => {
                                    if tag == TAG_ABORT || tag == TAG_ERROR {
                                        worker_sent_abort[idx] = true;
                                        abort_err = Some(decode_error_payload(&payload));
                                    } else {
                                        abort_err = Some(FireError::InvalidArgument(format!(
                                            "monitored_barrier unexpected follow-up tag {tag:#x} from rank {}",
                                            idx + 1
                                        )));
                                    }
                                    break;
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    worker_sent_abort[idx] = true;
                                    abort_err = Some(e);
                                    break;
                                }
                            }
                        }
                    }

                    if abort_err.is_some() || remaining == 0 {
                        break;
                    }
                    if let Some(d) = deadline {
                        let now = Instant::now();
                        if now >= d {
                            abort_err = Some(FireError::BackendError(format!(
                                "monitored_barrier timed out on rank {rank} after {timeout_ms}ms"
                            )));
                            break;
                        }
                        if !progressed {
                            let rem = d.saturating_duration_since(now);
                            thread::sleep(Duration::from_millis(sleep_ms).min(rem));
                            sleep_ms = (sleep_ms * 2).min(5);
                        } else {
                            sleep_ms = 1;
                        }
                    } else if !progressed {
                        thread::sleep(Duration::from_millis(sleep_ms));
                        sleep_ms = (sleep_ms * 2).min(5);
                    } else {
                        sleep_ms = 1;
                    }
                }

                // Final non-blocking sweep across ALL workers before emitting `TAG_BARRIER_ACK`:
                // never break early so every worker that already sent `TAG_ABORT` is marked in
                // `worker_sent_abort` (avoiding unsolicited frames when multiple workers timed out).
                if abort_err.is_none() {
                    for (idx, w_lock) in workers.iter().enumerate() {
                        let mut stream =
                            lock_stream(w_lock, "monitored_barrier master final check")?;
                        match drain_preflight_frame(
                            &mut readers[idx],
                            &mut stream,
                            Duration::from_millis(200),
                        ) {
                            Ok(Some((tag, payload))) => {
                                if tag == TAG_ABORT || tag == TAG_ERROR {
                                    worker_sent_abort[idx] = true;
                                    if abort_err.is_none() {
                                        abort_err = Some(decode_error_payload(&payload));
                                    }
                                } else if abort_err.is_none() {
                                    abort_err = Some(FireError::InvalidArgument(format!(
                                        "monitored_barrier unexpected follow-up tag {tag:#x} from rank {}",
                                        idx + 1
                                    )));
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                worker_sent_abort[idx] = true;
                                if abort_err.is_none() {
                                    abort_err = Some(e);
                                }
                            }
                        }
                    }
                }

                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_sent_abort,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                for w_lock in workers {
                    let write_res = {
                        let mut stream = lock_stream(w_lock, "monitored_barrier master ack")?;
                        write_frame(&mut stream, TAG_BARRIER_ACK, &[])
                    };
                    if let Err(e) = write_res {
                        self.poison_star(&e, true);
                        return Err(e);
                    }
                }
                Ok(())
            }
            StarRole::Worker { master } => {
                let mut reader = PartialFrame::new();
                let worker_res: FireResult<()> = (|| {
                    let mut stream = lock_stream(master, "monitored_barrier worker")?;

                    // Pre-write non-blocking check: if Master already aborted and sent `TAG_ABORT`
                    // (late worker arrival), consume it immediately without writing an orphaned
                    // `TAG_BARRIER` frame.
                    if let Some((tag, payload)) =
                        drain_preflight_frame(&mut reader, &mut stream, Duration::from_millis(200))?
                    {
                        if tag == TAG_ABORT || tag == TAG_ERROR {
                            return Err(decode_error_payload(&payload));
                        }
                        return Err(FireError::IoError(format!(
                            "monitored_barrier worker received unexpected preflight tag {tag:#x}"
                        )));
                    }

                    let write_timeout = match deadline {
                        Some(d) => d
                            .saturating_duration_since(Instant::now())
                            .clamp(Duration::from_millis(50), SOCKET_TIMEOUT),
                        None => SOCKET_TIMEOUT,
                    };
                    if let Err(write_err) =
                        write_frame_with_timeout(&mut stream, TAG_BARRIER, &[], write_timeout)
                    {
                        // Recover Master's queued `TAG_ABORT` reason if Master closed write half.
                        if let Ok(Some((TAG_ABORT | TAG_ERROR, payload))) = drain_preflight_frame(
                            &mut reader,
                            &mut stream,
                            Duration::from_millis(50),
                        ) {
                            return Err(decode_error_payload(&payload));
                        }
                        return Err(write_err);
                    }

                    let mut sleep_ms = 1u64;
                    loop {
                        match reader.try_read_nonblocking(&mut stream)? {
                            Some((tag, payload)) => {
                                if tag == TAG_ABORT || tag == TAG_ERROR {
                                    return Err(decode_error_payload(&payload));
                                }
                                if tag != TAG_BARRIER_ACK {
                                    return Err(FireError::IoError(format!(
                                        "monitored_barrier worker expected TAG_BARRIER_ACK, got {tag:#x}"
                                    )));
                                }
                                return Ok(());
                            }
                            None => {
                                if let Some(d) = deadline {
                                    let now = Instant::now();
                                    if now >= d {
                                        // If Master already started writing a frame, finish it
                                        // within a short grace window so in-flight ACK/ABORT never
                                        // tears a frame or causes split-brain.
                                        if reader.has_partial() {
                                            if let Ok(Some((tag, payload))) = drain_preflight_frame(
                                                &mut reader,
                                                &mut stream,
                                                Duration::from_millis(200),
                                            ) {
                                                if tag == TAG_BARRIER_ACK {
                                                    return Ok(());
                                                }
                                                if tag == TAG_ABORT || tag == TAG_ERROR {
                                                    return Err(decode_error_payload(&payload));
                                                }
                                                return Err(FireError::IoError(format!(
                                                    "monitored_barrier worker expected TAG_BARRIER_ACK, got {tag:#x}"
                                                )));
                                            }
                                        }
                                        let err = FireError::BackendError(format!(
                                            "monitored_barrier timed out on rank {rank} after {timeout_ms}ms"
                                        ));
                                        let payload = encode_error_payload(&err);
                                        let _ = write_frame_with_timeout(
                                            &mut stream,
                                            TAG_ABORT,
                                            &payload,
                                            Duration::from_millis(200),
                                        );
                                        return Err(err);
                                    }
                                    let rem = d.saturating_duration_since(now);
                                    thread::sleep(Duration::from_millis(sleep_ms).min(rem));
                                } else {
                                    thread::sleep(Duration::from_millis(sleep_ms));
                                }
                                sleep_ms = (sleep_ms * 2).min(5);
                            }
                        }
                    }
                })();
                if let Err(err) = worker_res {
                    // `stream` lock has already been dropped when exiting the closure above.
                    self.poison_star(&err, true);
                    return Err(err);
                }
                Ok(())
            }
        }
    }

    pub(crate) fn barrier(&self, seq: u64) -> FireResult<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        match &self.star {
            StarRole::SingleRank => Ok(()),
            StarRole::Master { workers } => {
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];
                for (idx, w_lock) in workers.iter().enumerate() {
                    let mut stream = lock_stream(w_lock, "barrier master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                    } else if tag == TAG_ERROR {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(decode_error_payload(&payload));
                        }
                    } else if tag != TAG_BARRIER && mismatch_err.is_none() {
                        mismatch_err = Some(FireError::InvalidArgument(format!(
                            "barrier mismatch: expected TAG_BARRIER from rank {}, got {tag:#x}",
                            idx + 1
                        )));
                    }
                }
                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }
                for w_lock in workers {
                    let mut stream = lock_stream(w_lock, "barrier master ack")?;
                    write_frame(&mut stream, TAG_BARRIER_ACK, &[])?;
                }
                Ok(())
            }
            StarRole::Worker { master } => {
                let (tag, payload) = {
                    let mut stream = lock_stream(master, "barrier worker")?;
                    write_frame(&mut stream, TAG_BARRIER, &[])?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&payload);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&payload));
                }
                if tag != TAG_BARRIER_ACK {
                    return Err(FireError::IoError(format!(
                        "barrier worker expected TAG_BARRIER_ACK, got {tag:#x}"
                    )));
                }
                Ok(())
            }
        }
    }

    pub(crate) fn all_reduce(
        &self,
        seq: u64,
        dtype: DType,
        dims: &[usize],
        op: DistReduceOp,
        bytes: &[u8],
    ) -> FireResult<Vec<u8>> {
        validate_reduce_dtype_op(dtype, op)?;
        if self.world_size == 1 {
            return Ok(bytes.to_vec());
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let numel = bytes.len() / dtype.byte_size();
        if numel >= RING_ALLREDUCE_THRESHOLD_ELEMS
            && numel >= self.world_size
            && supports_ring_allreduce(dtype, op)
        {
            return self.all_reduce_ring(dtype, dims, op, bytes);
        }
        self.all_reduce_star(dtype, dims, op, bytes)
    }

    fn all_reduce_star(
        &self,
        dtype: DType,
        dims: &[usize],
        op: DistReduceOp,
        bytes: &[u8],
    ) -> FireResult<Vec<u8>> {
        match &self.star {
            StarRole::SingleRank => Ok(bytes.to_vec()),
            StarRole::Master { workers } => {
                let mut gathered: Vec<Vec<u8>> = Vec::with_capacity(self.world_size);
                gathered.push(bytes.to_vec());
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "all_reduce master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                        continue;
                    }
                    if tag != TAG_ALL_REDUCE && tag != TAG_META_CHECK {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(FireError::InvalidArgument(format!(
                                "all_reduce expected TAG_ALL_REDUCE from rank {worker_rank}, got {tag:#x}"
                            )));
                        }
                        continue;
                    }
                    match decode_meta_and_data(&payload) {
                        Ok((w_dtype, w_op_u8, _extra, w_dims, w_data)) => {
                            if mismatch_err.is_none() {
                                if w_dtype != dtype {
                                    mismatch_err = Some(FireError::DTypeMismatch(format!(
                                        "all_reduce dtype mismatch: rank 0 has {dtype}, rank {worker_rank} has {w_dtype}"
                                    )));
                                } else if w_dims != dims {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "all_reduce shape mismatch: rank 0 has {dims:?}, rank {worker_rank} has {w_dims:?}"
                                    )));
                                } else if DistReduceOp::from_wire_u8(w_op_u8) != Ok(op) {
                                    mismatch_err = Some(FireError::InvalidArgument(format!(
                                        "all_reduce reduce_op mismatch on rank {worker_rank}"
                                    )));
                                } else if tag != TAG_ALL_REDUCE || w_data.len() != bytes.len() {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "all_reduce payload length mismatch on rank {worker_rank}"
                                    )));
                                } else {
                                    gathered.push(w_data.to_vec());
                                }
                            }
                        }
                        Err(e) => {
                            if mismatch_err.is_none() {
                                mismatch_err = Some(e);
                            }
                        }
                    }
                }

                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }

                let slices: Vec<&[u8]> = gathered.iter().map(Vec::as_slice).collect();
                let reduced = match reduce_slices(&slices, dtype, op) {
                    Ok(buf) => buf,
                    Err(err) => {
                        let _ = broadcast_error_to_workers(workers, &err);
                        return Err(err);
                    }
                };

                for w_lock in workers {
                    let mut stream = lock_stream(w_lock, "all_reduce master write")?;
                    write_frame(&mut stream, TAG_ALL_REDUCE_RESULT, &reduced)?;
                }
                Ok(reduced)
            }
            StarRole::Worker { master } => {
                let (tag, resp) = {
                    let mut stream = lock_stream(master, "all_reduce worker")?;
                    let payload = encode_meta_and_data(dtype, op.to_wire_u8(), 0, dims, bytes);
                    write_frame(&mut stream, TAG_ALL_REDUCE, &payload)?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&resp);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&resp));
                }
                if tag != TAG_ALL_REDUCE_RESULT {
                    return Err(FireError::IoError(format!(
                        "all_reduce worker expected TAG_ALL_REDUCE_RESULT, got {tag:#x}"
                    )));
                }
                Ok(resp)
            }
        }
    }

    fn all_reduce_ring(
        &self,
        dtype: DType,
        dims: &[usize],
        op: DistReduceOp,
        bytes: &[u8],
    ) -> FireResult<Vec<u8>> {
        // Pre-validate metadata across all ranks via rank 0 before streaming on ring sockets.
        self.verify_collective_meta(dtype, op.to_wire_u8(), 0, dims)?;
        validate_reduce_dtype_op(dtype, op)?;

        let elem_size = dtype.byte_size();
        let numel = bytes.len() / elem_size;
        let w = self.world_size;
        let r = self.rank;
        let mut chunks: Vec<Vec<u8>> = (0..w)
            .map(|c| {
                let (s, e) = ring_chunk_bounds(numel, w, c, elem_size);
                bytes[s..e].to_vec()
            })
            .collect();

        let next = (r + 1) % w;
        let prev = (r + w - 1) % w;
        let write_lock = self.peer_writes[next].as_ref().ok_or_else(|| {
            FireError::BackendError(format!("Missing ring write peer {next} on rank {r}"))
        })?;
        let read_lock = self.peer_reads[prev].as_ref().ok_or_else(|| {
            FireError::BackendError(format!("Missing ring read peer {prev} on rank {r}"))
        })?;

        let pair_op = match op {
            DistReduceOp::Avg => DistReduceOp::Sum,
            other => other,
        };

        // Phase 1: Reduce-scatter along the ring (`w - 1` steps).
        for step in 0..(w - 1) {
            let send_idx = (r + w - step) % w;
            let recv_idx = (r + w - step - 1) % w;
            let send_buf = &chunks[send_idx];
            let incoming = ring_exchange(write_lock, read_lock, TAG_RING_REDUCE, send_buf)?;
            if incoming.len() != chunks[recv_idx].len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Ring reduce chunk size mismatch: expected {}, got {}",
                    chunks[recv_idx].len(),
                    incoming.len()
                )));
            }
            reduce_pair_inplace(&mut chunks[recv_idx], &incoming, dtype, pair_op)?;
        }

        // Rank `r` now holds the fully reduced chunk `(r + 1) % w`.
        if op == DistReduceOp::Avg {
            let owned_idx = (r + 1) % w;
            divide_inplace(&mut chunks[owned_idx], w, dtype)?;
        }

        // Phase 2: All-gather along the ring (`w - 1` steps).
        for step in 0..(w - 1) {
            let send_idx = (r + 1 + w - step) % w;
            let recv_idx = (r + w - step) % w;
            let send_buf = &chunks[send_idx];
            let incoming = ring_exchange(write_lock, read_lock, TAG_RING_GATHER, send_buf)?;
            if incoming.len() != chunks[recv_idx].len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Ring gather chunk size mismatch: expected {}, got {}",
                    chunks[recv_idx].len(),
                    incoming.len()
                )));
            }
            chunks[recv_idx] = incoming;
        }

        let mut out = Vec::with_capacity(bytes.len());
        for chunk in chunks {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    pub(crate) fn broadcast(
        &self,
        seq: u64,
        dtype: DType,
        dims: &[usize],
        src_rank: usize,
        bytes: &[u8],
    ) -> FireResult<Vec<u8>> {
        if self.world_size == 1 {
            return Ok(bytes.to_vec());
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let expected_len = dims
            .iter()
            .try_fold(dtype.byte_size(), |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument("broadcast byte length overflow".into()))?;
        match &self.star {
            StarRole::SingleRank => Ok(bytes.to_vec()),
            StarRole::Master { workers } => {
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];
                let mut src_data: Option<Vec<u8>> = if src_rank == 0 {
                    if bytes.len() != expected_len {
                        mismatch_err = Some(FireError::ShapeMismatch(format!(
                            "broadcast payload length mismatch from src rank 0: expected {expected_len}, got {}",
                            bytes.len()
                        )));
                        None
                    } else {
                        Some(bytes.to_vec())
                    }
                } else {
                    None
                };

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "broadcast master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                        continue;
                    }
                    if tag != TAG_BROADCAST_REQ {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(FireError::InvalidArgument(format!(
                                "broadcast expected TAG_BROADCAST_REQ from rank {worker_rank}, got {tag:#x}"
                            )));
                        }
                        continue;
                    }
                    match decode_meta_and_data(&payload) {
                        Ok((w_dtype, _op, w_src, w_dims, w_data)) => {
                            if mismatch_err.is_none() {
                                if w_dtype != dtype {
                                    mismatch_err = Some(FireError::DTypeMismatch(format!(
                                        "broadcast dtype mismatch: rank 0 has {dtype}, rank {worker_rank} has {w_dtype}"
                                    )));
                                } else if w_dims != dims {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "broadcast shape mismatch: rank 0 has {dims:?}, rank {worker_rank} has {w_dims:?}"
                                    )));
                                } else if w_src as usize != src_rank {
                                    mismatch_err = Some(FireError::InvalidArgument(format!(
                                        "broadcast src_rank mismatch: rank 0 has {src_rank}, rank {worker_rank} has {w_src}"
                                    )));
                                } else if worker_rank == src_rank {
                                    if w_data.len() != expected_len {
                                        mismatch_err = Some(FireError::ShapeMismatch(format!(
                                            "broadcast payload length mismatch from src rank {worker_rank}"
                                        )));
                                    } else {
                                        src_data = Some(w_data.to_vec());
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            if mismatch_err.is_none() {
                                mismatch_err = Some(e);
                            }
                        }
                    }
                }

                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }

                let bcast_bytes = src_data.ok_or_else(|| {
                    FireError::BackendError(format!(
                        "broadcast missing source payload from rank {src_rank}"
                    ))
                })?;

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "broadcast master write")?;
                    // Source rank already owns its bytes; send an empty ack frame to avoid
                    // redundant wire copy while still propagating any validation errors.
                    let payload: &[u8] = if worker_rank == src_rank {
                        &[]
                    } else {
                        &bcast_bytes
                    };
                    write_frame(&mut stream, TAG_BROADCAST_RESULT, payload)?;
                }
                Ok(bcast_bytes)
            }
            StarRole::Worker { master } => {
                let (tag, resp) = {
                    let mut stream = lock_stream(master, "broadcast worker")?;
                    let send_bytes: &[u8] = if self.rank == src_rank { bytes } else { &[] };
                    let payload = encode_meta_and_data(dtype, 0, src_rank as u32, dims, send_bytes);
                    write_frame(&mut stream, TAG_BROADCAST_REQ, &payload)?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&resp);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&resp));
                }
                if tag != TAG_BROADCAST_RESULT {
                    return Err(FireError::IoError(format!(
                        "broadcast worker expected TAG_BROADCAST_RESULT, got {tag:#x}"
                    )));
                }
                if self.rank == src_rank {
                    Ok(bytes.to_vec())
                } else {
                    Ok(resp)
                }
            }
        }
    }

    pub(crate) fn all_gather(
        &self,
        seq: u64,
        dtype: DType,
        dims: &[usize],
        bytes: &[u8],
    ) -> FireResult<Vec<Vec<u8>>> {
        if self.world_size == 1 {
            return Ok(vec![bytes.to_vec()]);
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let chunk_len = bytes.len();
        match &self.star {
            StarRole::SingleRank => Ok(vec![bytes.to_vec()]),
            StarRole::Master { workers } => {
                let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(self.world_size);
                chunks.push(bytes.to_vec());
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "all_gather master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                        continue;
                    }
                    if tag != TAG_ALL_GATHER {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(FireError::InvalidArgument(format!(
                                "all_gather expected TAG_ALL_GATHER from rank {worker_rank}, got {tag:#x}"
                            )));
                        }
                        continue;
                    }
                    match decode_meta_and_data(&payload) {
                        Ok((w_dtype, _op, _extra, w_dims, w_data)) => {
                            if mismatch_err.is_none() {
                                if w_dtype != dtype {
                                    mismatch_err = Some(FireError::DTypeMismatch(format!(
                                        "all_gather dtype mismatch: rank 0 has {dtype}, rank {worker_rank} has {w_dtype}"
                                    )));
                                } else if w_dims != dims {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "all_gather shape mismatch: rank 0 has {dims:?}, rank {worker_rank} has {w_dims:?}"
                                    )));
                                } else if w_data.len() != chunk_len {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "all_gather payload length mismatch on rank {worker_rank}"
                                    )));
                                } else {
                                    chunks.push(w_data.to_vec());
                                }
                            }
                        }
                        Err(e) => {
                            if mismatch_err.is_none() {
                                mismatch_err = Some(e);
                            }
                        }
                    }
                }

                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }

                let total_bytes = match chunk_len.checked_mul(self.world_size) {
                    Some(n) => n,
                    None => {
                        let err = FireError::InvalidArgument(
                            "all_gather total byte length overflow".into(),
                        );
                        let _ = broadcast_error_to_workers(workers, &err);
                        return Err(err);
                    }
                };
                let mut concat = Vec::with_capacity(total_bytes);
                for c in &chunks {
                    concat.extend_from_slice(c);
                }
                for w_lock in workers {
                    let mut stream = lock_stream(w_lock, "all_gather master write")?;
                    write_frame(&mut stream, TAG_ALL_GATHER_RESULT, &concat)?;
                }
                Ok(chunks)
            }
            StarRole::Worker { master } => {
                let (tag, resp) = {
                    let mut stream = lock_stream(master, "all_gather worker")?;
                    let payload = encode_meta_and_data(dtype, 0, 0, dims, bytes);
                    write_frame(&mut stream, TAG_ALL_GATHER, &payload)?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&resp);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&resp));
                }
                if tag != TAG_ALL_GATHER_RESULT {
                    return Err(FireError::IoError(format!(
                        "all_gather worker expected TAG_ALL_GATHER_RESULT, got {tag:#x}"
                    )));
                }
                let expected_total = chunk_len.checked_mul(self.world_size).ok_or_else(|| {
                    FireError::InvalidArgument(
                        "all_gather expected total byte length overflow".into(),
                    )
                })?;
                if resp.len() != expected_total {
                    return Err(FireError::ShapeMismatch(format!(
                        "all_gather received {} bytes, expected {expected_total}",
                        resp.len()
                    )));
                }
                let mut chunks = Vec::with_capacity(self.world_size);
                for r in 0..self.world_size {
                    let start = r.checked_mul(chunk_len).ok_or_else(|| {
                        FireError::InvalidArgument("all_gather chunk offset overflow".into())
                    })?;
                    let end = start.checked_add(chunk_len).ok_or_else(|| {
                        FireError::InvalidArgument("all_gather chunk end overflow".into())
                    })?;
                    chunks.push(resp[start..end].to_vec());
                }
                Ok(chunks)
            }
        }
    }

    pub(crate) fn reduce_scatter(
        &self,
        seq: u64,
        dtype: DType,
        dims: &[usize],
        op: DistReduceOp,
        bytes: &[u8],
    ) -> FireResult<Vec<u8>> {
        validate_reduce_dtype_op(dtype, op)?;
        if self.world_size == 1 {
            return Ok(bytes.to_vec());
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        match &self.star {
            StarRole::SingleRank => Ok(bytes.to_vec()),
            StarRole::Master { workers } => {
                let mut gathered: Vec<Vec<u8>> = Vec::with_capacity(self.world_size);
                gathered.push(bytes.to_vec());
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];

                if dims.is_empty() || !dims[0].is_multiple_of(self.world_size) {
                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                        "reduce_scatter requires dim 0 ({dims:?}) divisible by world_size ({})",
                        self.world_size
                    )));
                } else if !bytes.len().is_multiple_of(self.world_size) {
                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                        "reduce_scatter byte length {} not divisible by world_size {}",
                        bytes.len(),
                        self.world_size
                    )));
                }

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "reduce_scatter master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                        continue;
                    }
                    if tag != TAG_REDUCE_SCATTER {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(FireError::InvalidArgument(format!(
                                "reduce_scatter expected TAG_REDUCE_SCATTER from rank {worker_rank}, got {tag:#x}"
                            )));
                        }
                        continue;
                    }
                    match decode_meta_and_data(&payload) {
                        Ok((w_dtype, w_op_u8, _extra, w_dims, w_data)) => {
                            if mismatch_err.is_none() {
                                if w_dtype != dtype {
                                    mismatch_err = Some(FireError::DTypeMismatch(format!(
                                        "reduce_scatter dtype mismatch: rank 0 has {dtype}, rank {worker_rank} has {w_dtype}"
                                    )));
                                } else if w_dims != dims {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "reduce_scatter shape mismatch: rank 0 has {dims:?}, rank {worker_rank} has {w_dims:?}"
                                    )));
                                } else if DistReduceOp::from_wire_u8(w_op_u8) != Ok(op) {
                                    mismatch_err = Some(FireError::InvalidArgument(format!(
                                        "reduce_scatter reduce_op mismatch on rank {worker_rank}"
                                    )));
                                } else if w_data.len() != bytes.len() {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "reduce_scatter payload length mismatch on rank {worker_rank}"
                                    )));
                                } else {
                                    gathered.push(w_data.to_vec());
                                }
                            }
                        }
                        Err(e) => {
                            if mismatch_err.is_none() {
                                mismatch_err = Some(e);
                            }
                        }
                    }
                }

                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }

                let chunk_bytes = bytes.len() / self.world_size;
                let mut scattered: Vec<Vec<u8>> = Vec::with_capacity(self.world_size);
                for target_rank in 0..self.world_size {
                    let start = target_rank * chunk_bytes;
                    let end = start + chunk_bytes;
                    let slices: Vec<&[u8]> = gathered.iter().map(|g| &g[start..end]).collect();
                    match reduce_slices(&slices, dtype, op) {
                        Ok(chunk) => scattered.push(chunk),
                        Err(err) => {
                            let _ = broadcast_error_to_workers(workers, &err);
                            return Err(err);
                        }
                    }
                }

                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "reduce_scatter master write")?;
                    write_frame(
                        &mut stream,
                        TAG_REDUCE_SCATTER_RESULT,
                        &scattered[worker_rank],
                    )?;
                }
                Ok(scattered.swap_remove(0))
            }
            StarRole::Worker { master } => {
                let (tag, resp) = {
                    let mut stream = lock_stream(master, "reduce_scatter worker")?;
                    let payload = encode_meta_and_data(dtype, op.to_wire_u8(), 0, dims, bytes);
                    write_frame(&mut stream, TAG_REDUCE_SCATTER, &payload)?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&resp);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&resp));
                }
                if tag != TAG_REDUCE_SCATTER_RESULT {
                    return Err(FireError::IoError(format!(
                        "reduce_scatter worker expected TAG_REDUCE_SCATTER_RESULT, got {tag:#x}"
                    )));
                }
                Ok(resp)
            }
        }
    }

    pub(crate) fn all_to_all(
        &self,
        seq: u64,
        dtype: DType,
        send_items: &[(Vec<usize>, Vec<u8>)],
        expected_recv_dims: &[Vec<usize>],
    ) -> FireResult<Vec<Vec<u8>>> {
        if send_items.len() != self.world_size || expected_recv_dims.len() != self.world_size {
            return Err(FireError::ShapeMismatch(format!(
                "all_to_all: send_items ({}) and expected_recv_dims ({}) must match world_size {}",
                send_items.len(),
                expected_recv_dims.len(),
                self.world_size
            )));
        }
        if send_items[self.rank].0 != expected_recv_dims[self.rank] {
            return Err(FireError::ShapeMismatch(format!(
                "all_to_all(self rank {}): shape mismatch (sent {:?}, expected {:?})",
                self.rank, send_items[self.rank].0, expected_recv_dims[self.rank]
            )));
        }
        if self.world_size == 1 {
            return Ok(vec![send_items[0].1.clone()]);
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let my_rank = self.rank;
        let ws = self.world_size;

        let mut results: Vec<Option<Vec<u8>>> = (0..ws).map(|_| None).collect();
        results[my_rank] = Some(send_items[my_rank].1.clone());

        let mut peer_channels = Vec::with_capacity(ws - 1);
        for peer in 0..ws {
            if peer == my_rank {
                continue;
            }
            let write_lock = self.peer_writes[peer].as_ref().ok_or_else(|| {
                FireError::BackendError(format!(
                    "Missing TCP peer write channel {my_rank} -> {peer}"
                ))
            })?;
            let read_lock = self.peer_reads[peer].as_ref().ok_or_else(|| {
                FireError::BackendError(format!(
                    "Missing TCP peer read channel {peer} -> {my_rank}"
                ))
            })?;
            peer_channels.push((peer, write_lock, read_lock));
        }

        let scope_res: FireResult<Vec<(usize, Vec<u8>)>> = thread::scope(|scope| {
            let mut send_handles = Vec::with_capacity(peer_channels.len());
            let mut recv_handles = Vec::with_capacity(peer_channels.len());

            for &(peer, write_lock, read_lock) in &peer_channels {
                let s_dims = send_items[peer].0.as_slice();
                let s_bytes = send_items[peer].1.as_slice();
                send_handles.push((
                    peer,
                    scope.spawn(move || -> FireResult<()> {
                        let mut stream = lock_stream(write_lock, "all_to_all send")?;
                        let payload =
                            encode_meta_and_data(dtype, 0, my_rank as u32, s_dims, s_bytes);
                        write_frame(&mut stream, TAG_ALL_TO_ALL, &payload)
                    }),
                ));

                let exp_dims = expected_recv_dims[peer].as_slice();
                recv_handles.push((
                    peer,
                    scope.spawn(move || -> FireResult<Vec<u8>> {
                        let payload =
                            read_frame_matching_tag(read_lock, TAG_ALL_TO_ALL, "all_to_all recv")?;
                        let (got_dtype, _op, _extra, got_dims, data) =
                            decode_meta_and_data(&payload)?;
                        if got_dtype != dtype {
                            return Err(FireError::DTypeMismatch(format!(
                                "all_to_all(from rank {peer}): dtype mismatch (expected {dtype}, received {got_dtype})"
                            )));
                        }
                        if got_dims.as_slice() != exp_dims {
                            return Err(FireError::ShapeMismatch(format!(
                                "all_to_all(from rank {peer}): shape mismatch (expected {exp_dims:?}, received {got_dims:?})"
                            )));
                        }
                        Ok(data.to_vec())
                    }),
                ));
            }

            let mut first_err: Option<FireError> = None;
            let mut received = Vec::with_capacity(recv_handles.len());

            for (peer, h) in send_handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(FireError::BackendError(format!(
                                "TCP all_to_all sender thread panicked for peer {peer}"
                            )));
                        }
                    }
                }
            }

            for (peer, h) in recv_handles {
                match h.join() {
                    Ok(Ok(bytes)) => received.push((peer, bytes)),
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(FireError::BackendError(format!(
                                "TCP all_to_all receiver thread panicked for peer {peer}"
                            )));
                        }
                    }
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(received)
        });

        for (peer, bytes) in scope_res? {
            results[peer] = Some(bytes);
        }

        results
            .into_iter()
            .collect::<Option<Vec<Vec<u8>>>>()
            .ok_or_else(|| FireError::BackendError("Missing TCP all_to_all peer result".into()))
    }

    pub(crate) fn gather(
        &self,
        seq: u64,
        dtype: DType,
        dims: &[usize],
        dst: usize,
        bytes: &[u8],
    ) -> FireResult<Option<Vec<Vec<u8>>>> {
        if dst >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "gather: dst rank {dst} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if self.world_size == 1 {
            return Ok(Some(vec![bytes.to_vec()]));
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let my_rank = self.rank;
        let ws = self.world_size;

        if my_rank == dst {
            let mut peer_channels = Vec::with_capacity(ws - 1);
            for peer in 0..ws {
                if peer == my_rank {
                    continue;
                }
                let read_lock = self.peer_reads[peer].as_ref().ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing TCP peer read channel {peer} -> {my_rank}"
                    ))
                })?;
                let write_lock = self.peer_writes[peer].as_ref().ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing TCP peer write channel {my_rank} -> {peer}"
                    ))
                })?;
                peer_channels.push((peer, read_lock, write_lock));
            }

            let mut results: Vec<Option<Vec<u8>>> = (0..ws).map(|_| None).collect();
            results[my_rank] = Some(bytes.to_vec());

            let recv_outcome: FireResult<Vec<(usize, Vec<u8>)>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(peer_channels.len());
                for &(peer, read_lock, _write_lock) in &peer_channels {
                    handles.push((
                        peer,
                        scope.spawn(move || -> FireResult<Vec<u8>> {
                            let payload =
                                read_frame_matching_tag(read_lock, TAG_GATHER, "gather recv")?;
                            let (got_dtype, _op, _extra, got_dims, data) =
                                decode_meta_and_data(&payload)?;
                            if got_dtype != dtype {
                                return Err(FireError::DTypeMismatch(format!(
                                    "gather(from rank {peer}): dtype mismatch (expected {dtype}, received {got_dtype})"
                                )));
                            }
                            if got_dims.as_slice() != dims {
                                return Err(FireError::ShapeMismatch(format!(
                                    "gather(from rank {peer}): shape mismatch (expected {dims:?}, received {got_dims:?})"
                                )));
                            }
                            Ok(data.to_vec())
                        }),
                    ));
                }

                let mut first_err: Option<FireError> = None;
                let mut received = Vec::with_capacity(handles.len());
                for (peer, h) in handles {
                    match h.join() {
                        Ok(Ok(data)) => received.push((peer, data)),
                        Ok(Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(FireError::BackendError(format!(
                                    "TCP gather receiver thread panicked for peer {peer}"
                                )));
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(received)
            });

            match recv_outcome {
                Ok(received) => {
                    for &(_peer, _read_lock, write_lock) in &peer_channels {
                        let mut stream = lock_stream(write_lock, "gather ack write")?;
                        write_frame(&mut stream, TAG_GATHER_ACK, &[0u8])?;
                    }
                    for (peer, data) in received {
                        results[peer] = Some(data);
                    }
                    let gathered = results
                        .into_iter()
                        .collect::<Option<Vec<Vec<u8>>>>()
                        .ok_or_else(|| {
                            FireError::BackendError("Missing TCP gather peer result".into())
                        })?;
                    Ok(Some(gathered))
                }
                Err(err) => {
                    let mut err_ack = vec![1u8];
                    err_ack.extend_from_slice(&encode_error_payload(&err));
                    for &(_peer, _read_lock, write_lock) in &peer_channels {
                        if let Ok(mut stream) = write_lock.lock() {
                            let _ = write_frame(&mut stream, TAG_GATHER_ACK, &err_ack);
                        }
                    }
                    Err(err)
                }
            }
        } else {
            let write_lock = self.peer_writes[dst].as_ref().ok_or_else(|| {
                FireError::BackendError(format!(
                    "Missing TCP peer write channel {my_rank} -> {dst}"
                ))
            })?;
            let read_lock = self.peer_reads[dst].as_ref().ok_or_else(|| {
                FireError::BackendError(format!("Missing TCP peer read channel {dst} -> {my_rank}"))
            })?;
            {
                let mut stream = lock_stream(write_lock, "gather send")?;
                let payload = encode_meta_and_data(dtype, 0, my_rank as u32, dims, bytes);
                write_frame(&mut stream, TAG_GATHER, &payload)?;
            }
            let ack = read_frame_matching_tag(read_lock, TAG_GATHER_ACK, "gather ack read")?;
            match ack.first().copied() {
                Some(0) => Ok(None),
                Some(1) => Err(decode_error_payload(&ack[1..])),
                _ => Err(FireError::IoError(
                    "Invalid TAG_GATHER_ACK frame payload".into(),
                )),
            }
        }
    }

    pub(crate) fn scatter(
        &self,
        seq: u64,
        dtype: DType,
        expected_dims: &[usize],
        src: usize,
        scatter_chunks: &[(Vec<usize>, Vec<u8>)],
    ) -> FireResult<Vec<u8>> {
        if src >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "scatter: src rank {src} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if self.world_size == 1 {
            let Some((chunk_dims, chunk_bytes)) = scatter_chunks.first() else {
                return Err(FireError::ShapeMismatch(
                    "scatter: missing scatter_chunks for single rank".into(),
                ));
            };
            if chunk_dims.as_slice() != expected_dims {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter: shape mismatch (sent {chunk_dims:?}, expected {expected_dims:?})"
                )));
            }
            return Ok(chunk_bytes.clone());
        }
        self.check_star_aborted()?;
        let _guard = self.seq_gate.enter(seq)?;
        self.check_star_aborted()?;
        let my_rank = self.rank;
        let ws = self.world_size;

        if my_rank == src {
            if scatter_chunks.len() != ws {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter: scatter_chunks length {} does not match world_size {ws}",
                    scatter_chunks.len()
                )));
            }
            if scatter_chunks[src].0.as_slice() != expected_dims {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter(self rank {src}): shape mismatch (sent {:?}, expected {expected_dims:?})",
                    scatter_chunks[src].0
                )));
            }

            let mut peer_channels = Vec::with_capacity(ws - 1);
            for peer in 0..ws {
                if peer == my_rank {
                    continue;
                }
                let write_lock = self.peer_writes[peer].as_ref().ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing TCP peer write channel {my_rank} -> {peer}"
                    ))
                })?;
                let read_lock = self.peer_reads[peer].as_ref().ok_or_else(|| {
                    FireError::BackendError(format!(
                        "Missing TCP peer read channel {peer} -> {my_rank}"
                    ))
                })?;
                peer_channels.push((peer, write_lock, read_lock));
            }

            let send_outcome: FireResult<()> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(peer_channels.len());
                for &(peer, write_lock, read_lock) in &peer_channels {
                    let s_dims = scatter_chunks[peer].0.as_slice();
                    let s_bytes = scatter_chunks[peer].1.as_slice();
                    handles.push((
                        peer,
                        scope.spawn(move || -> FireResult<()> {
                            {
                                let mut stream = lock_stream(write_lock, "scatter send")?;
                                let payload =
                                    encode_meta_and_data(dtype, 0, src as u32, s_dims, s_bytes);
                                write_frame(&mut stream, TAG_SCATTER, &payload)?;
                            }
                            let ack = read_frame_matching_tag(
                                read_lock,
                                TAG_SCATTER_ACK,
                                "scatter ack read",
                            )?;
                            match ack.first().copied() {
                                Some(0) => Ok(()),
                                Some(1) => Err(decode_error_payload(&ack[1..])),
                                _ => Err(FireError::IoError(
                                    "Invalid TAG_SCATTER_ACK frame payload".into(),
                                )),
                            }
                        }),
                    ));
                }

                let mut first_err: Option<FireError> = None;
                for (peer, h) in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(FireError::BackendError(format!(
                                    "TCP scatter sender thread panicked for peer {peer}"
                                )));
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(())
            });
            send_outcome?;
            Ok(scatter_chunks[src].1.clone())
        } else {
            let read_lock = self.peer_reads[src].as_ref().ok_or_else(|| {
                FireError::BackendError(format!("Missing TCP peer read channel {src} -> {my_rank}"))
            })?;
            let write_lock = self.peer_writes[src].as_ref().ok_or_else(|| {
                FireError::BackendError(format!(
                    "Missing TCP peer write channel {my_rank} -> {src}"
                ))
            })?;
            let payload = read_frame_matching_tag(read_lock, TAG_SCATTER, "scatter recv")?;
            let (got_dtype, _op, _extra, got_dims, data) = decode_meta_and_data(&payload)?;
            let check_res: FireResult<()> = if got_dtype != dtype {
                Err(FireError::DTypeMismatch(format!(
                    "scatter(from rank {src}): dtype mismatch (expected {dtype}, received {got_dtype})"
                )))
            } else if got_dims.as_slice() != expected_dims {
                Err(FireError::ShapeMismatch(format!(
                    "scatter(from rank {src}): shape mismatch (expected {expected_dims:?}, received {got_dims:?})"
                )))
            } else {
                Ok(())
            };
            match check_res {
                Ok(()) => {
                    let mut stream = lock_stream(write_lock, "scatter ack write")?;
                    write_frame(&mut stream, TAG_SCATTER_ACK, &[0u8])?;
                    Ok(data.to_vec())
                }
                Err(err) => {
                    let mut err_ack = vec![1u8];
                    err_ack.extend_from_slice(&encode_error_payload(&err));
                    if let Ok(mut stream) = write_lock.lock() {
                        let _ = write_frame(&mut stream, TAG_SCATTER_ACK, &err_ack);
                    }
                    Err(err)
                }
            }
        }
    }

    pub(crate) fn send_subgroup_init(
        &self,
        dst: usize,
        key_hash: u64,
        port: u16,
        host: &str,
    ) -> FireResult<()> {
        if dst >= self.world_size || dst == self.rank {
            return Err(FireError::InvalidArgument(format!(
                "send_subgroup_init: invalid destination peer {dst} from rank {} (world_size {})",
                self.rank, self.world_size
            )));
        }
        let host_bytes = host.as_bytes();
        let host_len = u16::try_from(host_bytes.len())
            .map_err(|_| FireError::InvalidArgument("Subgroup host string too long".into()))?;
        let mut payload = Vec::with_capacity(12 + host_bytes.len());
        payload.extend_from_slice(&key_hash.to_le_bytes());
        payload.extend_from_slice(&port.to_le_bytes());
        payload.extend_from_slice(&host_len.to_le_bytes());
        payload.extend_from_slice(host_bytes);

        let write_lock = self.peer_writes[dst].as_ref().ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing TCP peer write channel {} -> {dst}",
                self.rank
            ))
        })?;
        let mut stream = lock_stream(write_lock, "subgroup init send")?;
        write_frame(&mut stream, TAG_SUBGROUP_INIT, &payload)
    }

    pub(crate) fn recv_subgroup_init(
        &self,
        src: usize,
        expected_key_hash: u64,
    ) -> FireResult<(String, u16)> {
        if src >= self.world_size || src == self.rank {
            return Err(FireError::InvalidArgument(format!(
                "recv_subgroup_init: invalid source peer {src} on rank {} (world_size {})",
                self.rank, self.world_size
            )));
        }
        let read_lock = self.peer_reads[src].as_ref().ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing TCP peer read channel {src} -> {}",
                self.rank
            ))
        })?;
        let payload = read_frame_matching_tag(read_lock, TAG_SUBGROUP_INIT, "subgroup init recv")?;
        if payload.len() < 12 {
            return Err(FireError::IoError(
                "Truncated TAG_SUBGROUP_INIT payload".into(),
            ));
        }
        let key_hash = u64::from_le_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]);
        if key_hash != expected_key_hash {
            return Err(FireError::InvalidArgument(format!(
                "Subgroup rendezvous key mismatch from rank {src}: expected {expected_key_hash:#x}, got {key_hash:#x}"
            )));
        }
        let port = u16::from_le_bytes([payload[8], payload[9]]);
        let host_len = u16::from_le_bytes([payload[10], payload[11]]) as usize;
        let host_end = 12usize
            .checked_add(host_len)
            .ok_or_else(|| FireError::IoError("TAG_SUBGROUP_INIT host length overflow".into()))?;
        if host_end != payload.len() {
            return Err(FireError::IoError(
                "Malformed TAG_SUBGROUP_INIT host length".into(),
            ));
        }
        let host = String::from_utf8(payload[12..host_end].to_vec())
            .map_err(|_| FireError::IoError("Non-UTF8 host in TAG_SUBGROUP_INIT".into()))?;
        Ok((host, port))
    }

    pub(crate) fn send(
        &self,
        dst: usize,
        dtype: DType,
        dims: &[usize],
        bytes: &[u8],
    ) -> FireResult<()> {
        self.send_tagged(dst, 0, dtype, dims, bytes)
    }

    pub(crate) fn send_tagged(
        &self,
        dst: usize,
        tag: u32,
        dtype: DType,
        dims: &[usize],
        bytes: &[u8],
    ) -> FireResult<()> {
        if dst >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "send: dst rank {dst} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if dst == self.rank {
            let mut map = self
                .self_p2p
                .lock()
                .map_err(|_| FireError::BackendError("TCP self p2p mutex poisoned".into()))?;
            map.entry(tag).or_default().push_back(SelfP2pMessage {
                dtype,
                dims: dims.to_vec(),
                bytes: bytes.to_vec(),
            });
            self.self_p2p_cv.notify_all();
            return Ok(());
        }
        let write_lock = self.peer_writes[dst].as_ref().ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing TCP peer write channel {} -> {dst}",
                self.rank
            ))
        })?;
        let mut stream = lock_stream(write_lock, "p2p send")?;
        let payload = encode_meta_and_data(dtype, 0, tag, dims, bytes);
        write_frame(&mut stream, TAG_P2P, &payload)
    }

    pub(crate) fn recv(
        &self,
        src: usize,
        expected_dtype: DType,
        expected_dims: &[usize],
    ) -> FireResult<Vec<u8>> {
        self.recv_tagged(src, 0, expected_dtype, expected_dims)
    }

    fn pop_self_p2p(&self, tag: u32) -> FireResult<SelfP2pMessage> {
        let mut map = self
            .self_p2p
            .lock()
            .map_err(|_| FireError::BackendError("TCP self p2p mutex poisoned".into()))?;
        let deadline = Instant::now().checked_add(SOCKET_TIMEOUT);
        while map.get(&tag).is_none_or(VecDeque::is_empty) {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::IoError(
                        "TCP self-recv timed out waiting for message".into(),
                    ));
                }
                let remaining = d.saturating_duration_since(now);
                let (next_map, _) = self
                    .self_p2p_cv
                    .wait_timeout(map, remaining)
                    .map_err(|_| FireError::BackendError("TCP self p2p condvar poisoned".into()))?;
                map = next_map;
            } else {
                map = self
                    .self_p2p_cv
                    .wait(map)
                    .map_err(|_| FireError::BackendError("TCP self p2p condvar poisoned".into()))?;
            }
        }
        map.get_mut(&tag)
            .and_then(VecDeque::pop_front)
            .ok_or_else(|| FireError::BackendError("TCP self p2p queue empty".into()))
    }

    pub(crate) fn recv_tagged(
        &self,
        src: usize,
        tag: u32,
        expected_dtype: DType,
        expected_dims: &[usize],
    ) -> FireResult<Vec<u8>> {
        if src >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "recv: src rank {src} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if src == self.rank {
            let msg = self.pop_self_p2p(tag)?;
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
            return Ok(msg.bytes);
        }

        let read_lock = self.peer_reads[src].as_ref().ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing TCP peer read channel {src} -> {}",
                self.rank
            ))
        })?;
        let payload = read_p2p_frame_matching_tag(read_lock, tag, "p2p recv")?;
        let (got_dtype, _op, _extra, got_dims, data) = decode_meta_and_data(&payload)?;
        if got_dtype != expected_dtype {
            return Err(FireError::DTypeMismatch(format!(
                "recv(src={src}): dtype mismatch (expected {expected_dtype}, received {got_dtype})"
            )));
        }
        if got_dims != expected_dims {
            return Err(FireError::ShapeMismatch(format!(
                "recv(src={src}): shape mismatch (expected {expected_dims:?}, received {got_dims:?})"
            )));
        }
        Ok(data.to_vec())
    }

    pub(crate) fn recv_varlen_u8(&self, src: usize) -> FireResult<Vec<u8>> {
        if src >= self.world_size {
            return Err(FireError::OutOfBounds(format!(
                "recv_bytes: src rank {src} out of bounds for world_size {}",
                self.world_size
            )));
        }
        if src == self.rank {
            let msg = self.pop_self_p2p(0)?;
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
            return Ok(msg.bytes);
        }

        let read_lock = self.peer_reads[src].as_ref().ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing TCP peer read channel {src} -> {}",
                self.rank
            ))
        })?;
        let payload = read_p2p_frame_matching_tag(read_lock, 0, "p2p recv_varlen_u8")?;
        let (got_dtype, _op, _extra, got_dims, data) = decode_meta_and_data(&payload)?;
        if got_dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "recv_bytes(src={src}): expected U8 frame, received {got_dtype}"
            )));
        }
        if got_dims.len() != 1 || got_dims[0] != data.len() {
            return Err(FireError::ShapeMismatch(format!(
                "recv_bytes(src={src}): invalid U8 frame shape {got_dims:?} for {} bytes",
                data.len()
            )));
        }
        Ok(data.to_vec())
    }

    fn verify_collective_meta(
        &self,
        dtype: DType,
        op_u8: u8,
        extra: u32,
        dims: &[usize],
    ) -> FireResult<()> {
        self.check_star_aborted()?;
        match &self.star {
            StarRole::SingleRank => Ok(()),
            StarRole::Master { workers } => {
                let mut mismatch_err: Option<FireError> = None;
                let mut abort_err: Option<FireError> = None;
                let mut worker_aborted = vec![false; workers.len()];
                for (idx, w_lock) in workers.iter().enumerate() {
                    let worker_rank = idx + 1;
                    let mut stream = lock_stream(w_lock, "meta check master read")?;
                    let (tag, payload) = match read_frame(&mut stream) {
                        Ok(frame) => frame,
                        Err(e) => {
                            worker_aborted[idx] = true;
                            if abort_err.is_none() {
                                abort_err = Some(e);
                            }
                            continue;
                        }
                    };
                    if tag == TAG_ABORT {
                        worker_aborted[idx] = true;
                        if abort_err.is_none() {
                            abort_err = Some(decode_error_payload(&payload));
                        }
                        continue;
                    }
                    if tag != TAG_META_CHECK && tag != TAG_ALL_REDUCE {
                        if mismatch_err.is_none() {
                            mismatch_err = Some(FireError::InvalidArgument(format!(
                                "Collective metadata mismatch from rank {worker_rank}: expected TAG_META_CHECK, got {tag:#x}"
                            )));
                        }
                        continue;
                    }
                    match decode_meta_and_data(&payload) {
                        Ok((w_dtype, w_op, w_extra, w_dims, _)) => {
                            if mismatch_err.is_none() {
                                if w_dtype != dtype {
                                    mismatch_err = Some(FireError::DTypeMismatch(format!(
                                        "Collective dtype mismatch: rank 0 has {dtype}, rank {worker_rank} has {w_dtype}"
                                    )));
                                } else if w_dims != dims {
                                    mismatch_err = Some(FireError::ShapeMismatch(format!(
                                        "Collective shape mismatch: rank 0 has {dims:?}, rank {worker_rank} has {w_dims:?}"
                                    )));
                                } else if w_op != op_u8 || w_extra != extra {
                                    mismatch_err = Some(FireError::InvalidArgument(format!(
                                        "Collective operator mismatch on rank {worker_rank}"
                                    )));
                                }
                            }
                        }
                        Err(e) => {
                            if mismatch_err.is_none() {
                                mismatch_err = Some(e);
                            }
                        }
                    }
                }
                if let Some(err) = abort_err {
                    broadcast_abort_to_workers_bounded(
                        workers,
                        &worker_aborted,
                        &err,
                        Duration::from_millis(200),
                    );
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if let Some(err) = mismatch_err {
                    let _ = broadcast_error_to_workers(workers, &err);
                    return Err(err);
                }
                for w_lock in workers {
                    let mut stream = lock_stream(w_lock, "meta check master ack")?;
                    write_frame(&mut stream, TAG_META_OK, &[])?;
                }
                Ok(())
            }
            StarRole::Worker { master } => {
                let (tag, resp) = {
                    let mut stream = lock_stream(master, "meta check worker")?;
                    let payload = encode_meta_and_data(dtype, op_u8, extra, dims, &[]);
                    write_frame(&mut stream, TAG_META_CHECK, &payload)?;
                    read_frame(&mut stream)?
                };
                if tag == TAG_ABORT {
                    let err = decode_error_payload(&resp);
                    self.poison_star(&err, true);
                    return Err(err);
                }
                if tag == TAG_ERROR {
                    return Err(decode_error_payload(&resp));
                }
                if tag != TAG_META_OK {
                    return Err(FireError::IoError(format!(
                        "Expected TAG_META_OK, got {tag:#x}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Returns `true` when in-place pairwise ring all-reduce matches full-precision star reduction.
///
/// Only `F32`/`F64` (all ops) and `Min`/`Max` (any non-complex dtype) use the in-place narrow-dtype
/// ring; complex dtypes and `Avg`/`Sum`/`Product` on narrow or saturating dtypes (`U8`, `U16`,
/// `U32`, `U64`, `I8`, `I16`, `I32`, `I64`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `Bool`) route
/// through `all_reduce_star` so `reduce_slices` computes exact `f64`/`i128`/`u128` reductions
/// without integer wrap-before-divide or FP8/FP16 saturation.
#[inline]
fn supports_ring_allreduce(dtype: DType, op: DistReduceOp) -> bool {
    matches!(dtype, DType::F32 | DType::F64)
        || (!dtype.is_complex() && matches!(op, DistReduceOp::Min | DistReduceOp::Max))
}

#[inline]
fn peer_bind_ip_for(addr: SocketAddr) -> &'static str {
    match (addr.is_ipv6(), addr.ip().is_loopback()) {
        (true, true) => "::1",
        (true, false) => "::",
        (false, true) => "127.0.0.1",
        (false, false) => "0.0.0.0",
    }
}

fn peek_p2p_tag(payload: &[u8]) -> FireResult<u32> {
    if payload.len() < 6 {
        return Err(FireError::IoError(
            "Truncated P2P frame metadata header".into(),
        ));
    }
    Ok(u32::from_le_bytes([
        payload[2], payload[3], payload[4], payload[5],
    ]))
}

fn lock_reader_state<'a>(
    demux: &'a PeerReaderDemux,
    ctx: &str,
) -> FireResult<std::sync::MutexGuard<'a, PeerReaderState>> {
    demux
        .state
        .lock()
        .map_err(|_| FireError::BackendError(format!("TCP peer reader mutex poisoned ({ctx})")))
}

fn pop_pending_frame(map: &mut HashMap<u32, VecDeque<Vec<u8>>>, key: u32) -> Option<Vec<u8>> {
    let (frame, remove_key) = {
        let queue = map.get_mut(&key)?;
        let frame = queue.pop_front()?;
        (frame, queue.is_empty())
    };
    if remove_key {
        map.remove(&key);
    }
    Some(frame)
}

/// Drains buffered `TAG_P2P` frames from `state.pending` into `state.pending_p2p` in place.
///
/// On an invalid/truncated `TAG_P2P` frame, decrements `state.pending_count` and returns the error
/// without dropping any remaining valid `TAG_P2P` frames in the queue.
fn drain_pending_p2p(state: &mut PeerReaderState) -> FireResult<()> {
    let mut err: Option<FireError> = None;
    let mut remove_key = false;
    if let Some(buffered) = state.pending.get_mut(&TAG_P2P) {
        while let Some(payload) = buffered.pop_front() {
            match peek_p2p_tag(&payload) {
                Ok(p2p_tag) => {
                    state
                        .pending_p2p
                        .entry(p2p_tag)
                        .or_default()
                        .push_back(payload);
                }
                Err(e) => {
                    state.pending_count = state.pending_count.saturating_sub(1);
                    err = Some(e);
                    break;
                }
            }
        }
        remove_key = buffered.is_empty();
    }
    if remove_key {
        state.pending.remove(&TAG_P2P);
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn read_p2p_frame_matching_tag(
    demux: &PeerReaderDemux,
    expected_p2p_tag: u32,
    ctx: &str,
) -> FireResult<Vec<u8>> {
    read_p2p_frame_matching_tag_with_timeout(demux, expected_p2p_tag, SOCKET_TIMEOUT, ctx)
}

fn read_p2p_frame_matching_tag_with_timeout(
    demux: &PeerReaderDemux,
    expected_p2p_tag: u32,
    timeout: Duration,
    ctx: &str,
) -> FireResult<Vec<u8>> {
    let deadline = Instant::now() + timeout;
    loop {
        let mut guard = {
            let mut state = lock_reader_state(demux, ctx)?;
            loop {
                drain_pending_p2p(&mut state)?;
                if let Some(payload) = pop_pending_frame(&mut state.pending_p2p, expected_p2p_tag) {
                    state.pending_count = state.pending_count.saturating_sub(1);
                    return Ok(payload);
                }
                if !state.reading {
                    state.reading = true;
                    break ReadingGuard::new(demux);
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(FireError::IoError(format!(
                        "TCP peer reader timed out waiting for P2P tag {expected_p2p_tag} ({ctx})"
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                let (next_state, wait_res) =
                    demux.cv.wait_timeout(state, remaining).map_err(|_| {
                        FireError::BackendError(format!("TCP peer reader condvar poisoned ({ctx})"))
                    })?;
                state = next_state;
                if wait_res.timed_out() {
                    drain_pending_p2p(&mut state)?;
                    if let Some(payload) =
                        pop_pending_frame(&mut state.pending_p2p, expected_p2p_tag)
                    {
                        state.pending_count = state.pending_count.saturating_sub(1);
                        return Ok(payload);
                    }
                    return Err(FireError::IoError(format!(
                        "TCP peer reader timed out waiting for P2P tag {expected_p2p_tag} ({ctx})"
                    )));
                }
            }
        };

        let (tag, payload) = {
            let mut stream = lock_stream(&demux.stream, ctx)?;
            read_frame(&mut stream)?
        };

        if tag == TAG_ERROR {
            drop(guard);
            return Err(decode_error_payload(&payload));
        }

        if tag == TAG_P2P {
            let p2p_tag = peek_p2p_tag(&payload)?;
            if p2p_tag == expected_p2p_tag {
                drop(guard);
                return Ok(payload);
            }
            let mut state = lock_reader_state(demux, ctx)?;
            if state.pending_count >= MAX_PENDING_PEER_FRAMES {
                guard.disarm_with_state(&mut state);
                return Err(FireError::IoError(format!(
                    "TCP peer pending frame buffer exceeded limit ({MAX_PENDING_PEER_FRAMES}) while waiting for P2P tag {expected_p2p_tag}"
                )));
            }
            state
                .pending_p2p
                .entry(p2p_tag)
                .or_default()
                .push_back(payload);
            state.pending_count += 1;
            guard.disarm_with_state(&mut state);
            continue;
        }

        let mut state = lock_reader_state(demux, ctx)?;
        if state.pending_count >= MAX_PENDING_PEER_FRAMES {
            guard.disarm_with_state(&mut state);
            return Err(FireError::IoError(format!(
                "TCP peer pending frame buffer exceeded limit ({MAX_PENDING_PEER_FRAMES}) while waiting for P2P tag {expected_p2p_tag}"
            )));
        }
        state.pending.entry(tag).or_default().push_back(payload);
        state.pending_count += 1;
        guard.disarm_with_state(&mut state);
    }
}

fn read_frame_matching_tag(
    demux: &PeerReaderDemux,
    expected_tag: u32,
    ctx: &str,
) -> FireResult<Vec<u8>> {
    read_frame_matching_tag_with_timeout(demux, expected_tag, SOCKET_TIMEOUT, ctx)
}

fn read_frame_matching_tag_with_timeout(
    demux: &PeerReaderDemux,
    expected_tag: u32,
    timeout: Duration,
    ctx: &str,
) -> FireResult<Vec<u8>> {
    let deadline = Instant::now() + timeout;
    loop {
        let mut guard = {
            let mut state = lock_reader_state(demux, ctx)?;
            loop {
                if let Some(payload) = pop_pending_frame(&mut state.pending, expected_tag) {
                    state.pending_count = state.pending_count.saturating_sub(1);
                    return Ok(payload);
                }
                if !state.reading {
                    state.reading = true;
                    break ReadingGuard::new(demux);
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(FireError::IoError(format!(
                        "TCP peer reader timed out waiting for tag {expected_tag:#x} ({ctx})"
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                let (next_state, wait_res) =
                    demux.cv.wait_timeout(state, remaining).map_err(|_| {
                        FireError::BackendError(format!("TCP peer reader condvar poisoned ({ctx})"))
                    })?;
                state = next_state;
                if wait_res.timed_out() {
                    if let Some(payload) = pop_pending_frame(&mut state.pending, expected_tag) {
                        state.pending_count = state.pending_count.saturating_sub(1);
                        return Ok(payload);
                    }
                    return Err(FireError::IoError(format!(
                        "TCP peer reader timed out waiting for tag {expected_tag:#x} ({ctx})"
                    )));
                }
            }
        };

        let (tag, payload) = {
            let mut stream = lock_stream(&demux.stream, ctx)?;
            read_frame(&mut stream)?
        };

        if tag == expected_tag {
            drop(guard);
            return Ok(payload);
        }
        if tag == TAG_ERROR {
            drop(guard);
            return Err(decode_error_payload(&payload));
        }

        let mut state = lock_reader_state(demux, ctx)?;
        if state.pending_count >= MAX_PENDING_PEER_FRAMES {
            guard.disarm_with_state(&mut state);
            return Err(FireError::IoError(format!(
                "TCP peer pending frame buffer exceeded limit ({MAX_PENDING_PEER_FRAMES}) while waiting for tag {expected_tag:#x}"
            )));
        }
        state.pending.entry(tag).or_default().push_back(payload);
        state.pending_count += 1;
        guard.disarm_with_state(&mut state);
    }
}

fn ring_chunk_bounds(
    numel: usize,
    world_size: usize,
    chunk_idx: usize,
    elem_size: usize,
) -> (usize, usize) {
    let base = numel / world_size;
    let rem = numel % world_size;
    let start_elem = chunk_idx * base + chunk_idx.min(rem);
    let len_elem = base + usize::from(chunk_idx < rem);
    (start_elem * elem_size, (start_elem + len_elem) * elem_size)
}

fn ring_exchange(
    write_lock: &Mutex<TcpStream>,
    read_demux: &PeerReaderDemux,
    tag: u32,
    send_buf: &[u8],
) -> FireResult<Vec<u8>> {
    thread::scope(|scope| {
        let send_handle = scope.spawn(move || {
            let mut write_stream = lock_stream(write_lock, "ring all_reduce write")?;
            write_frame(&mut write_stream, tag, send_buf)
        });
        let recv_res = read_frame_matching_tag(read_demux, tag, "ring all_reduce read");
        let send_res = send_handle
            .join()
            .map_err(|_| FireError::BackendError("Ring TCP sender thread panicked".into()))?;
        send_res?;
        recv_res
    })
}

type PeerReadHalf = Vec<Option<PeerReaderDemux>>;
type PeerWriteHalf = Vec<Option<Mutex<TcpStream>>>;
type PeerMeshStreams = (PeerReadHalf, PeerWriteHalf);

fn establish_peer_mesh(
    rank: usize,
    world_size: usize,
    peer_listener: TcpListener,
    peer_table: &[(String, u16)],
) -> FireResult<PeerMeshStreams> {
    let mut streams: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();
    let deadline = Instant::now() + SOCKET_TIMEOUT;

    let (accepted_res, connected_res) = thread::scope(|scope| {
        let accept_handle = scope.spawn(move || -> FireResult<Vec<(usize, TcpStream)>> {
            let mut out = Vec::with_capacity(rank);
            for _ in 0..rank {
                let mut s = accept_with_deadline(&peer_listener, deadline, "peer mesh accept")?;
                configure_stream(&s)?;
                let (tag, payload) = read_frame(&mut s)?;
                if tag != TAG_PEER_HELLO || payload.len() != 4 {
                    return Err(FireError::IoError(format!(
                        "Invalid TAG_PEER_HELLO frame (tag={tag:#x}, len={})",
                        payload.len()
                    )));
                }
                let peer_rank =
                    u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                if peer_rank >= rank {
                    return Err(FireError::OutOfBounds(format!(
                        "Unexpected peer_rank {peer_rank} connecting to rank {rank}"
                    )));
                }
                out.push((peer_rank, s));
            }
            Ok(out)
        });

        let connected_res: FireResult<Vec<(usize, TcpStream)>> = (|| {
            let mut connected = Vec::with_capacity(world_size.saturating_sub(rank + 1));
            for (peer_rank, (ip, port)) in peer_table.iter().enumerate().skip(rank + 1) {
                let target = resolve_bind_addr(ip, *port)?;
                let mut s = connect_with_retry(target, CONNECT_RETRY_TIMEOUT)?;
                configure_stream(&s)?;
                write_frame(&mut s, TAG_PEER_HELLO, &(rank as u32).to_le_bytes())?;
                connected.push((peer_rank, s));
            }
            Ok(connected)
        })();

        let acc = accept_handle
            .join()
            .map_err(|_| FireError::BackendError("TCP peer mesh accept thread panicked".into()))
            .and_then(|res| res);
        (acc, connected_res)
    });

    for (peer_rank, s) in accepted_res? {
        if streams[peer_rank].is_some() {
            return Err(FireError::InvalidArgument(format!(
                "Duplicate TCP peer connection from rank {peer_rank}"
            )));
        }
        streams[peer_rank] = Some(s);
    }
    for (peer_rank, s) in connected_res? {
        streams[peer_rank] = Some(s);
    }

    let mut reads = Vec::with_capacity(world_size);
    let mut writes = Vec::with_capacity(world_size);
    for (peer_rank, slot) in streams.into_iter().enumerate() {
        if peer_rank == rank {
            reads.push(None);
            writes.push(None);
        } else {
            let s = slot.ok_or_else(|| {
                FireError::BackendError(format!(
                    "Missing peer mesh stream between rank {rank} and rank {peer_rank}"
                ))
            })?;
            let w_clone = s.try_clone().map_err(|e| {
                FireError::IoError(format!(
                    "Failed to clone TCP peer stream ({rank} <-> {peer_rank}): {e}"
                ))
            })?;
            reads.push(Some(PeerReaderDemux::new(s)));
            writes.push(Some(Mutex::new(w_clone)));
        }
    }
    Ok((reads, writes))
}

fn configure_stream(stream: &TcpStream) -> FireResult<()> {
    stream
        .set_nonblocking(false)
        .map_err(|e| FireError::IoError(format!("Failed to set blocking TCP mode: {e}")))?;
    stream
        .set_nodelay(true)
        .map_err(|e| FireError::IoError(format!("Failed to set TCP_NODELAY: {e}")))?;
    stream
        .set_read_timeout(Some(SOCKET_TIMEOUT))
        .map_err(|e| FireError::IoError(format!("Failed to set TCP read timeout: {e}")))?;
    stream
        .set_write_timeout(Some(SOCKET_TIMEOUT))
        .map_err(|e| FireError::IoError(format!("Failed to set TCP write timeout: {e}")))?;
    Ok(())
}

fn accept_with_deadline(
    listener: &TcpListener,
    deadline: Instant,
    context: &str,
) -> FireResult<TcpStream> {
    listener
        .set_nonblocking(true)
        .map_err(|e| FireError::IoError(format!("{context}: set_nonblocking failed: {e}")))?;
    loop {
        match listener.accept() {
            Ok((stream, _addr)) => return Ok(stream),
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(FireError::IoError(format!(
                        "{context}: timed out waiting for peer TCP connection"
                    )));
                }
                thread::sleep(ACCEPT_POLL_SLEEP);
            }
            Err(e) => {
                return Err(FireError::IoError(format!("{context}: accept failed: {e}")));
            }
        }
    }
}

fn connect_with_retry(target: SocketAddr, timeout: Duration) -> FireResult<TcpStream> {
    let deadline = Instant::now() + timeout;
    loop {
        match TcpStream::connect_timeout(&target, Duration::from_secs(2)) {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(FireError::IoError(format!(
                        "Failed to connect to TCP peer {target} within {}s: {e}",
                        timeout.as_secs()
                    )));
                }
                thread::sleep(CONNECT_RETRY_SLEEP);
            }
        }
    }
}

pub(crate) fn normalize_host(addr: &str) -> String {
    let trimmed = addr.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.eq_ignore_ascii_case("localhost") {
        "127.0.0.1".to_string()
    } else {
        unbracketed.to_string()
    }
}

fn resolve_bind_addr(host: &str, port: u16) -> FireResult<SocketAddr> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| FireError::IoError(format!("Failed to resolve {host}:{port}: {e}")))?
        .collect();
    if let Some(&v4) = addrs.iter().find(|a| a.is_ipv4()) {
        return Ok(v4);
    }
    addrs.into_iter().next().ok_or_else(|| {
        FireError::IoError(format!("No socket addresses resolved for {host}:{port}"))
    })
}

fn lock_stream<'a>(
    lock: &'a Mutex<TcpStream>,
    ctx: &str,
) -> FireResult<std::sync::MutexGuard<'a, TcpStream>> {
    lock.lock()
        .map_err(|_| FireError::BackendError(format!("TCP stream mutex poisoned ({ctx})")))
}

/// Writes one little-endian length-prefixed wire frame `[u32 tag][u64 byte_len][payload]`.
fn write_frame(stream: &mut TcpStream, tag: u32, payload: &[u8]) -> FireResult<()> {
    let payload_len = payload.len() as u64;
    if payload_len > MAX_FRAME_BYTES {
        return Err(FireError::IoError(format!(
            "TCP frame payload length {payload_len} exceeds safety limit {MAX_FRAME_BYTES}"
        )));
    }
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(&tag.to_le_bytes());
    header[4..12].copy_from_slice(&payload_len.to_le_bytes());
    stream
        .write_all(&header)
        .map_err(|e| FireError::IoError(format!("TCP write header failed: {e}")))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| FireError::IoError(format!("TCP write payload failed: {e}")))?;
    }
    stream
        .flush()
        .map_err(|e| FireError::IoError(format!("TCP flush failed: {e}")))
}

/// Reads one little-endian length-prefixed wire frame `[u32 tag][u64 byte_len][payload]`.
fn read_frame(stream: &mut TcpStream) -> FireResult<(u32, Vec<u8>)> {
    let mut header = [0u8; 12];
    stream
        .read_exact(&mut header)
        .map_err(|e| FireError::IoError(format!("TCP read header failed: {e}")))?;
    let tag = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let byte_len = u64::from_le_bytes([
        header[4], header[5], header[6], header[7], header[8], header[9], header[10], header[11],
    ]);
    if byte_len > MAX_FRAME_BYTES {
        return Err(FireError::IoError(format!(
            "TCP frame byte_len {byte_len} exceeds safety limit {MAX_FRAME_BYTES}"
        )));
    }
    let len = usize::try_from(byte_len).map_err(|_| {
        FireError::IoError(format!("TCP frame byte_len {byte_len} overflows usize"))
    })?;
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut payload)
            .map_err(|e| FireError::IoError(format!("TCP read payload ({len} B) failed: {e}")))?;
    }
    Ok((tag, payload))
}

fn encode_peer_table(table: &[(String, u16)]) -> FireResult<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(&(table.len() as u32).to_le_bytes());
    for (rank, (ip, port)) in table.iter().enumerate() {
        let ip_bytes = ip.as_bytes();
        let ip_len = u16::try_from(ip_bytes.len())
            .map_err(|_| FireError::InvalidArgument("Peer IP string too long".into()))?;
        out.extend_from_slice(&(rank as u32).to_le_bytes());
        out.extend_from_slice(&port.to_le_bytes());
        out.extend_from_slice(&ip_len.to_le_bytes());
        out.extend_from_slice(ip_bytes);
    }
    Ok(out)
}

fn decode_peer_table(buf: &[u8], expected_world_size: usize) -> FireResult<Vec<(String, u16)>> {
    if buf.len() < 4 {
        return Err(FireError::IoError("Truncated TCP peer table".into()));
    }
    let count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if count != expected_world_size {
        return Err(FireError::InvalidArgument(format!(
            "TCP peer table world_size mismatch: expected {expected_world_size}, got {count}"
        )));
    }
    let mut pos = 4usize;
    let mut table = vec![(String::new(), 0u16); count];
    for _ in 0..count {
        let header_end = pos
            .checked_add(8)
            .ok_or_else(|| FireError::IoError("TCP peer table header offset overflow".into()))?;
        if header_end > buf.len() {
            return Err(FireError::IoError("Truncated TCP peer table entry".into()));
        }
        let rank =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let port = u16::from_le_bytes([buf[pos + 4], buf[pos + 5]]);
        let ip_len = u16::from_le_bytes([buf[pos + 6], buf[pos + 7]]) as usize;
        pos = header_end;
        let ip_end = pos
            .checked_add(ip_len)
            .ok_or_else(|| FireError::IoError("TCP peer table IP length overflow".into()))?;
        if ip_end > buf.len() || rank >= count {
            return Err(FireError::IoError("Corrupted TCP peer table entry".into()));
        }
        let ip = String::from_utf8(buf[pos..ip_end].to_vec())
            .map_err(|_| FireError::IoError("Non-UTF8 peer IP in TCP peer table".into()))?;
        pos = ip_end;
        table[rank] = (ip, port);
    }
    Ok(table)
}

fn dtype_to_wire_u8(dtype: DType) -> u8 {
    dtype.to_u8()
}

fn dtype_from_wire_u8(code: u8) -> FireResult<DType> {
    DType::from_u8(code)
        .ok_or_else(|| FireError::DTypeMismatch(format!("Unknown wire DType code {code}")))
}

fn encode_meta_and_data(
    dtype: DType,
    op_u8: u8,
    extra: u32,
    dims: &[usize],
    data: &[u8],
) -> Vec<u8> {
    let cap = 10usize
        .saturating_add(dims.len().saturating_mul(8))
        .saturating_add(data.len());
    let mut out = Vec::with_capacity(cap);
    out.push(dtype_to_wire_u8(dtype));
    out.push(op_u8);
    out.extend_from_slice(&extra.to_le_bytes());
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        out.extend_from_slice(&(d as u64).to_le_bytes());
    }
    out.extend_from_slice(data);
    out
}

type DecodedMetaAndData<'a> = (DType, u8, u32, Vec<usize>, &'a [u8]);

fn decode_meta_and_data(buf: &[u8]) -> FireResult<DecodedMetaAndData<'_>> {
    if buf.len() < 10 {
        return Err(FireError::IoError(
            "Truncated collective metadata header".into(),
        ));
    }
    let dtype = dtype_from_wire_u8(buf[0])?;
    let op_u8 = buf[1];
    let extra = u32::from_le_bytes([buf[2], buf[3], buf[4], buf[5]]);
    let ndim = u32::from_le_bytes([buf[6], buf[7], buf[8], buf[9]]) as usize;
    let dims_bytes = ndim
        .checked_mul(8)
        .and_then(|v| v.checked_add(10))
        .ok_or_else(|| FireError::IoError("Collective metadata ndim overflow".into()))?;
    if dims_bytes > buf.len() {
        return Err(FireError::IoError(
            "Truncated collective metadata dims".into(),
        ));
    }
    let mut dims = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let off = 10 + i * 8;
        let d_u64 = u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ]);
        let d = usize::try_from(d_u64)
            .map_err(|_| FireError::ShapeMismatch("Wire tensor dim overflows usize".into()))?;
        dims.push(d);
    }
    Ok((dtype, op_u8, extra, dims, &buf[dims_bytes..]))
}

fn encode_error_payload(err: &FireError) -> Vec<u8> {
    let (kind, msg) = match err {
        FireError::ShapeMismatch(m) => (ERR_SHAPE, m.as_str()),
        FireError::DTypeMismatch(m) => (ERR_DTYPE, m.as_str()),
        FireError::InvalidArgument(m) => (ERR_INVALID, m.as_str()),
        FireError::OutOfBounds(m) => (ERR_OOB, m.as_str()),
        FireError::IoError(m) => (ERR_IO, m.as_str()),
        _ => (ERR_BACKEND, ""),
    };
    let mut out = Vec::new();
    out.push(kind);
    if msg.is_empty() {
        out.extend_from_slice(err.to_string().as_bytes());
    } else {
        out.extend_from_slice(msg.as_bytes());
    }
    out
}

fn decode_error_payload(buf: &[u8]) -> FireError {
    if buf.is_empty() {
        return FireError::BackendError("Unspecified remote collective error".into());
    }
    let msg = String::from_utf8_lossy(&buf[1..]).into_owned();
    match buf[0] {
        ERR_SHAPE => FireError::ShapeMismatch(msg),
        ERR_DTYPE => FireError::DTypeMismatch(msg),
        ERR_INVALID => FireError::InvalidArgument(msg),
        ERR_OOB => FireError::OutOfBounds(msg),
        ERR_IO => FireError::IoError(msg),
        _ => FireError::BackendError(msg),
    }
}

fn send_error_frame(stream: &mut TcpStream, err: &FireError) -> FireResult<()> {
    let payload = encode_error_payload(err);
    write_frame(stream, TAG_ERROR, &payload)
}

/// RAII guard restoring blocking mode and default timeouts on a `TcpStream` after a temporary
/// non-blocking or custom-timeout operation.
struct StreamModeRestore<'a>(&'a mut TcpStream);

impl Drop for StreamModeRestore<'_> {
    fn drop(&mut self) {
        let _ = self.0.set_nonblocking(false);
        let _ = self.0.set_read_timeout(Some(SOCKET_TIMEOUT));
        let _ = self.0.set_write_timeout(Some(SOCKET_TIMEOUT));
    }
}

/// Incremental non-blocking wire frame reader (`[u32 tag][u64 byte_len][payload]`) used by
/// `monitored_barrier` to poll multiple worker streams under a shared deadline without tearing
/// frames or blocking indefinitely on any single peer.
struct PartialFrame {
    header: [u8; 12],
    header_read: usize,
    tag: u32,
    payload: Option<Vec<u8>>,
    payload_read: usize,
}

impl PartialFrame {
    fn new() -> Self {
        Self {
            header: [0u8; 12],
            header_read: 0,
            tag: 0,
            payload: None,
            payload_read: 0,
        }
    }

    fn reset(&mut self) {
        self.header_read = 0;
        self.tag = 0;
        self.payload = None;
        self.payload_read = 0;
    }

    fn has_partial(&self) -> bool {
        self.header_read > 0
    }

    fn try_read_nonblocking(
        &mut self,
        stream: &mut TcpStream,
    ) -> FireResult<Option<(u32, Vec<u8>)>> {
        let restore = StreamModeRestore(stream);
        restore
            .0
            .set_nonblocking(true)
            .map_err(|e| FireError::IoError(format!("TCP set_nonblocking failed: {e}")))?;

        while self.header_read < 12 {
            match restore.0.read(&mut self.header[self.header_read..]) {
                Ok(0) => {
                    return Err(FireError::IoError(
                        "TCP peer closed connection while reading frame header".into(),
                    ));
                }
                Ok(n) => self.header_read += n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(None),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(FireError::IoError(format!(
                        "TCP non-blocking read header failed: {e}"
                    )));
                }
            }
        }

        if self.payload.is_none() {
            self.tag = u32::from_le_bytes([
                self.header[0],
                self.header[1],
                self.header[2],
                self.header[3],
            ]);
            let byte_len = u64::from_le_bytes([
                self.header[4],
                self.header[5],
                self.header[6],
                self.header[7],
                self.header[8],
                self.header[9],
                self.header[10],
                self.header[11],
            ]);
            if byte_len > MAX_FRAME_BYTES {
                return Err(FireError::IoError(format!(
                    "TCP frame byte_len {byte_len} exceeds safety limit {MAX_FRAME_BYTES}"
                )));
            }
            let len = usize::try_from(byte_len).map_err(|_| {
                FireError::IoError(format!("TCP frame byte_len {byte_len} overflows usize"))
            })?;
            if len == 0 {
                let tag = self.tag;
                self.reset();
                return Ok(Some((tag, Vec::new())));
            }
            self.payload = Some(vec![0u8; len]);
        }

        let buf = self.payload.as_mut().expect("payload initialized above");
        while self.payload_read < buf.len() {
            match restore.0.read(&mut buf[self.payload_read..]) {
                Ok(0) => {
                    return Err(FireError::IoError(
                        "TCP peer closed connection while reading frame payload".into(),
                    ));
                }
                Ok(n) => self.payload_read += n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(None),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(FireError::IoError(format!(
                        "TCP non-blocking read payload failed: {e}"
                    )));
                }
            }
        }

        let tag = self.tag;
        let payload = self.payload.take().unwrap_or_default();
        self.reset();
        Ok(Some((tag, payload)))
    }
}

fn write_frame_with_timeout(
    stream: &mut TcpStream,
    tag: u32,
    payload: &[u8],
    write_timeout: Duration,
) -> FireResult<()> {
    let restore = StreamModeRestore(stream);
    let _ = restore.0.set_write_timeout(Some(write_timeout));
    write_frame(restore.0, tag, payload)
}

fn broadcast_error_to_workers(workers: &[Mutex<TcpStream>], err: &FireError) -> FireResult<()> {
    let payload = encode_error_payload(err);
    for w_lock in workers {
        if let Ok(mut s) = w_lock.lock() {
            let _ = write_frame(&mut s, TAG_ERROR, &payload);
        }
    }
    Ok(())
}

/// Performs one non-blocking read attempt and, if a frame header/payload is already partially
/// buffered in `reader`, waits up to `grace` to finish reading the complete frame without tearing
/// the byte stream.
fn drain_preflight_frame(
    reader: &mut PartialFrame,
    stream: &mut TcpStream,
    grace: Duration,
) -> FireResult<Option<(u32, Vec<u8>)>> {
    let deadline = Instant::now() + grace;
    loop {
        match reader.try_read_nonblocking(stream)? {
            Some(frame) => return Ok(Some(frame)),
            None => {
                if !reader.has_partial() {
                    return Ok(None);
                }
                if Instant::now() >= deadline {
                    return Err(FireError::IoError(
                        "monitored_barrier timed out finishing in-flight partial frame".into(),
                    ));
                }
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

fn broadcast_abort_to_workers_bounded(
    workers: &[Mutex<TcpStream>],
    skip_workers: &[bool],
    err: &FireError,
    write_timeout: Duration,
) {
    let payload = encode_error_payload(err);
    for (idx, w_lock) in workers.iter().enumerate() {
        if skip_workers.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if let Ok(mut s) = w_lock.lock() {
            let _ = write_frame_with_timeout(&mut s, TAG_ABORT, &payload, write_timeout);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, VecDeque};
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use fire_types::{DType, FireError};

    use crate::group::DistReduceOp;

    use super::{
        drain_pending_p2p, encode_meta_and_data, normalize_host, peer_bind_ip_for,
        read_frame_matching_tag_with_timeout, read_p2p_frame_matching_tag_with_timeout,
        supports_ring_allreduce, PeerReaderDemux, PeerReaderState, SeqGate, TcpTransport, TAG_P2P,
        TAG_SCATTER,
    };

    #[test]
    fn seq_gate_times_out_instead_of_deadlocking() {
        let gate = SeqGate::new();
        let err = gate
            .enter_with_timeout(1, Duration::from_millis(25))
            .err()
            .expect("missing seq 0 must time out waiting for seq 1");
        assert!(
            matches!(err, FireError::IoError(ref msg) if msg.contains("sequence gate timed out"))
        );
    }

    #[test]
    fn ipv6_and_ipv4_peer_bind_ip_selection() {
        assert_eq!(
            peer_bind_ip_for(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 29500)),
            "::1"
        );
        assert_eq!(
            peer_bind_ip_for(SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 29500)),
            "::"
        );
        assert_eq!(
            peer_bind_ip_for(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 29500)),
            "127.0.0.1"
        );
        assert_eq!(
            peer_bind_ip_for(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 29500)),
            "0.0.0.0"
        );
        assert_eq!(normalize_host("[::1]"), "::1");
        assert_eq!(normalize_host("localhost"), "127.0.0.1");
    }

    #[test]
    fn supports_ring_allreduce_guards_complex_dtypes() {
        for dtype in [DType::Complex64, DType::Complex128] {
            for op in [
                DistReduceOp::Sum,
                DistReduceOp::Avg,
                DistReduceOp::Min,
                DistReduceOp::Max,
                DistReduceOp::Product,
            ] {
                assert!(
                    !supports_ring_allreduce(dtype, op),
                    "complex dtype {dtype} with {op} must not use ring allreduce"
                );
            }
        }
        assert!(supports_ring_allreduce(DType::F32, DistReduceOp::Sum));
        assert!(supports_ring_allreduce(DType::I32, DistReduceOp::Min));
    }

    #[test]
    fn drain_pending_p2p_preserves_valid_frames_after_invalid_frame() {
        let valid = encode_meta_and_data(DType::F32, 0, 77, &[1], &1.0f32.to_le_bytes());
        let mut queue = VecDeque::new();
        queue.push_back(vec![0u8; 3]); // truncated invalid frame (< 6 bytes)
        queue.push_back(valid.clone());

        let mut pending = HashMap::new();
        pending.insert(TAG_P2P, queue);
        let mut state = PeerReaderState {
            pending,
            pending_p2p: HashMap::new(),
            pending_count: 2,
            reading: false,
        };

        let err =
            drain_pending_p2p(&mut state).expect_err("truncated TAG_P2P frame must return Err");
        assert!(matches!(err, FireError::IoError(_)));
        assert_eq!(state.pending_count, 1);

        drain_pending_p2p(&mut state).expect("subsequent valid TAG_P2P frame must survive");
        assert_eq!(state.pending_count, 1);
        assert!(!state.pending.contains_key(&TAG_P2P));
        let recovered = state
            .pending_p2p
            .get_mut(&77)
            .and_then(VecDeque::pop_front)
            .expect("valid frame with tag 77 must be preserved");
        assert_eq!(recovered, valid);
    }

    #[test]
    fn peer_reader_demux_follower_times_out_when_leader_active() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let client = TcpStream::connect(addr).expect("connect loopback");
        let (_server, _) = listener.accept().expect("accept loopback");

        let demux = PeerReaderDemux::new(client);
        {
            let mut st = demux.state.lock().expect("lock state");
            st.reading = true;
        }

        let err_frame = read_frame_matching_tag_with_timeout(
            &demux,
            TAG_SCATTER,
            Duration::from_millis(25),
            "test frame timeout",
        )
        .expect_err("follower must time out waiting for frame");
        assert!(matches!(err_frame, FireError::IoError(ref msg) if msg.contains("timed out")));

        let err_p2p = read_p2p_frame_matching_tag_with_timeout(
            &demux,
            42,
            Duration::from_millis(25),
            "test p2p timeout",
        )
        .expect_err("follower must time out waiting for P2P frame");
        assert!(matches!(err_p2p, FireError::IoError(ref msg) if msg.contains("timed out")));
    }

    fn make_tcp_transports(world_size: usize) -> Vec<Arc<TcpTransport>> {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind master listener");
        let port = listener.local_addr().expect("local_addr").port();
        let mut worker_handles = Vec::with_capacity(world_size - 1);
        for rank in 1..world_size {
            worker_handles.push(thread::spawn(move || {
                Arc::new(
                    TcpTransport::connect(rank, world_size, "127.0.0.1", port)
                        .expect("worker connect"),
                )
            }));
        }
        let master = Arc::new(
            TcpTransport::from_bound_listener(listener, world_size).expect("master rendezvous"),
        );
        let mut transports = Vec::with_capacity(world_size);
        transports.push(master);
        for h in worker_handles {
            transports.push(h.join().expect("worker join"));
        }
        transports
    }

    #[test]
    fn monitored_barrier_worker_timeout_aborts_waiting_master_and_late_master() {
        // 1. Waiting Master (rank 0, 5000ms) + Worker 1 (60ms timeout) + stalled Worker 2:
        //    Worker 1 times out and sends TAG_ERROR; waiting Master aborts promptly and broadcasts
        //    TAG_ERROR so late Worker 2 also aborts immediately.
        let trio = make_tcp_transports(3);
        let t0_rank = Arc::clone(&trio[0]);
        let t1_rank = Arc::clone(&trio[1]);
        let t2_rank = Arc::clone(&trio[2]);

        let start = Instant::now();
        let h_master = thread::spawn(move || t0_rank.monitored_barrier(0, 5_000));
        let err_w1 = t1_rank
            .monitored_barrier(0, 60)
            .expect_err("worker 1 must time out");
        let err_master = h_master
            .join()
            .expect("master thread panicked")
            .expect_err("waiting master must abort when worker 1 times out");
        let elapsed = start.elapsed();

        assert!(
            matches!(err_w1, FireError::BackendError(ref m) if m.contains("timed out on rank 1")),
            "unexpected worker 1 error: {err_w1:?}"
        );
        assert!(
            matches!(err_master, FireError::BackendError(ref m) if m.contains("timed out on rank 1")),
            "unexpected waiting master error: {err_master:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "waiting master took too long to abort on worker timeout: {elapsed:?}"
        );

        let t_late_w2 = Instant::now();
        let err_w2 = t2_rank
            .monitored_barrier(0, 5_000)
            .expect_err("late worker 2 must receive broadcast TAG_ERROR");
        assert!(
            matches!(err_w2, FireError::BackendError(ref m) if m.contains("timed out on rank 1")),
            "unexpected late worker 2 error: {err_w2:?}"
        );
        assert!(
            t_late_w2.elapsed() < Duration::from_secs(1),
            "late worker 2 blocked too long: {:?}",
            t_late_w2.elapsed()
        );

        // 2. Late Master (2 ranks): Worker 1 enters first, times out, and queues TAG_ERROR right
        //    behind TAG_BARRIER before Master enters. Master must NOT return Ok(()).
        let pair = make_tcp_transports(2);
        let err_pre = pair[1]
            .monitored_barrier(0, 50)
            .expect_err("worker 1 must time out while master is late");
        assert!(matches!(
            err_pre,
            FireError::BackendError(ref m) if m.contains("timed out on rank 1")
        ));

        let t_late_m = Instant::now();
        let err_late_m = pair[0]
            .monitored_barrier(0, 5_000)
            .expect_err("late master must catch queued worker TAG_ERROR instead of returning Ok");
        assert!(
            matches!(err_late_m, FireError::BackendError(ref m) if m.contains("timed out on rank 1")),
            "unexpected late master error: {err_late_m:?}"
        );
        assert!(
            t_late_m.elapsed() < Duration::from_secs(1),
            "late master took too long: {:?}",
            t_late_m.elapsed()
        );

        // 3. Late Master (3 ranks): Worker 2 waits patiently while Worker 1 times out first;
        //    Master arriving late catches Worker 1's TAG_ERROR and aborts waiting Worker 2.
        let trio_late = make_tcp_transports(3);
        let w2_wait = Arc::clone(&trio_late[2]);
        let h_w2 = thread::spawn(move || w2_wait.monitored_barrier(0, 5_000));
        let err_w1_late = trio_late[1]
            .monitored_barrier(0, 50)
            .expect_err("worker 1 must time out");
        assert!(matches!(
            err_w1_late,
            FireError::BackendError(ref m) if m.contains("timed out on rank 1")
        ));

        let t_late3 = Instant::now();
        let err_m3 = trio_late[0]
            .monitored_barrier(0, 5_000)
            .expect_err("late master in 3-rank group must abort");
        let err_w2_late = h_w2
            .join()
            .expect("worker 2 thread panicked")
            .expect_err("waiting worker 2 must abort when late master detects worker 1 TAG_ERROR");
        assert!(matches!(
            err_m3,
            FireError::BackendError(ref m) if m.contains("timed out on rank 1")
        ));
        assert!(matches!(
            err_w2_late,
            FireError::BackendError(ref m) if m.contains("timed out on rank 1")
        ));
        assert!(
            t_late3.elapsed() < Duration::from_secs(2),
            "3-rank late master abort took too long: {:?}",
            t_late3.elapsed()
        );
    }

    #[test]
    fn seq_gate_timeout_behind_active_seq_does_not_jam_subsequent_seqs() {
        let gate = Arc::new(SeqGate::new());
        let guard0 = gate.enter(0).expect("seq 0 must enter immediately");

        // Two calls behind active seq 0 time out (e.g. monitored_barrier seq 1 & seq 2).
        let err1 = gate
            .enter_with_deadline(
                1,
                Instant::now().checked_add(Duration::from_millis(25)),
                || FireError::BackendError("seq 1 timed out".into()),
            )
            .err()
            .expect("seq 1 behind active seq 0 must time out");
        assert!(matches!(err1, FireError::BackendError(ref m) if m.contains("seq 1 timed out")));

        let err2 = gate
            .enter_with_deadline(
                2,
                Instant::now().checked_add(Duration::from_millis(25)),
                || FireError::BackendError("seq 2 timed out".into()),
            )
            .err()
            .expect("seq 2 behind active seq 0 must time out");
        assert!(matches!(err2, FireError::BackendError(ref m) if m.contains("seq 2 timed out")));

        // Subsequent seq 3 waits on the gate while seq 0 is still active.
        let gate_for_3 = Arc::clone(&gate);
        let h3 = thread::spawn(move || {
            let _guard3 = gate_for_3
                .enter_with_timeout(3, Duration::from_secs(2))
                .expect("seq 3 must advance past skipped seqs 1 and 2 once seq 0 drops");
        });
        thread::sleep(Duration::from_millis(20));

        // Dropping guard0 must drain skipped {1, 2} and unblock seq 3 immediately.
        let t0 = Instant::now();
        drop(guard0);
        h3.join().expect("seq 3 thread panicked");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "seq 3 blocked after active seq 0 dropped: {:?}",
            t0.elapsed()
        );

        // Follow-up seq 4 must also enter immediately.
        let _guard4 = gate
            .enter_with_timeout(4, Duration::from_secs(1))
            .expect("seq 4 must enter immediately after seq 3");
    }

    #[test]
    fn monitored_barrier_abort_poisons_star_and_catches_split_brain_cleanly() {
        let one_f32 = 1.0f32.to_le_bytes();

        // 1. Master timeout + late Worker 2 arrival: every rank must latch `star_aborted` and
        //    fail fast on follow-up star collectives instead of silently desynchronizing.
        let trio = make_tcp_transports(3);
        let t1 = Arc::clone(&trio[1]);
        let h1 = thread::spawn(move || t1.monitored_barrier(0, 5_000));
        let err0 = trio[0]
            .monitored_barrier(0, 50)
            .expect_err("master must time out");
        let err1 = h1
            .join()
            .expect("rank 1 thread panicked")
            .expect_err("waiting rank 1 must abort");
        let err2 = trio[2]
            .monitored_barrier(0, 5_000)
            .expect_err("late rank 2 must observe TAG_ABORT");
        for e in [&err0, &err1, &err2] {
            assert!(matches!(e, FireError::BackendError(m) if m.contains("timed out")));
        }
        let t_follow = Instant::now();
        for tr in &trio {
            assert!(matches!(
                tr.barrier(1),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
            assert!(matches!(
                tr.all_reduce(2, DType::F32, &[1], DistReduceOp::Sum, &one_f32),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
            assert!(matches!(
                tr.broadcast(3, DType::F32, &[1], 0, &one_f32),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
            assert!(matches!(
                tr.all_gather(4, DType::F32, &[1], &one_f32),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
            assert!(matches!(
                tr.reduce_scatter(5, DType::F32, &[3], DistReduceOp::Sum, &[0u8; 12]),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
        }
        assert!(
            t_follow.elapsed() < Duration::from_secs(1),
            "poisoned follow-up collectives must fail immediately, took {:?}",
            t_follow.elapsed()
        );

        // 2. Multiple workers time out before late Master: Master sweeps all workers cleanly and
        //    poisons the transport without sending unsolicited frames or hanging.
        let trio_multi = make_tcp_transports(3);
        assert!(trio_multi[1].monitored_barrier(0, 40).is_err());
        assert!(trio_multi[2].monitored_barrier(0, 40).is_err());
        let err_m = trio_multi[0]
            .monitored_barrier(0, 5_000)
            .expect_err("late master must abort when both workers timed out");
        assert!(matches!(err_m, FireError::BackendError(ref m) if m.contains("timed out")));
        for tr in &trio_multi {
            assert!(matches!(
                tr.barrier(1),
                Err(FireError::BackendError(ref m)) if m.contains("aborted by prior monitored_barrier")
            ));
        }

        // 3. Simulated split-brain: Worker 1 queues `TAG_ABORT` + `Shutdown::Write` right before
        //    Master & Worker 2 enter a follow-up `all_reduce`. Master must decode `TAG_ABORT`,
        //    abort Worker 2 immediately, and poison both Master and Worker 2.
        let trio_sb = make_tcp_transports(3);
        let sb_err =
            FireError::BackendError("monitored_barrier timed out on rank 1 after 50ms".into());
        if let super::StarRole::Worker { ref master } = trio_sb[1].star {
            let mut s = master.lock().unwrap();
            super::write_frame(
                &mut s,
                super::TAG_ABORT,
                &super::encode_error_payload(&sb_err),
            )
            .unwrap();
        }
        trio_sb[1].poison_star(&sb_err, true);

        let w2_sb = Arc::clone(&trio_sb[2]);
        let t_sb = Instant::now();
        let h_w2 = thread::spawn(move || {
            w2_sb.all_reduce(0, DType::F32, &[1], DistReduceOp::Sum, &one_f32)
        });
        let m_res = trio_sb[0].all_reduce(0, DType::F32, &[1], DistReduceOp::Sum, &one_f32);
        let w2_res = h_w2.join().expect("worker 2 thread panicked");
        assert!(
            t_sb.elapsed() < Duration::from_secs(2),
            "split-brain TAG_ABORT propagation hung: {:?}",
            t_sb.elapsed()
        );
        assert!(
            matches!(m_res, Err(FireError::BackendError(ref m)) if m.contains("timed out on rank 1")),
            "master must decode split-brain TAG_ABORT, got {m_res:?}"
        );
        assert!(
            matches!(w2_res, Err(FireError::BackendError(ref m)) if m.contains("timed out on rank 1")),
            "worker 2 must receive propagated TAG_ABORT, got {w2_res:?}"
        );
        assert!(trio_sb[0].barrier(1).is_err());
        assert!(trio_sb[2].barrier(1).is_err());
    }
}
