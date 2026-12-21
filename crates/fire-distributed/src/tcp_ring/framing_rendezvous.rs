//! Wire framing, peer mesh rendezvous, sequence gating, and abort state for [`TcpTransport`].

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use super::subgroups_p2p::PeerReaderDemux;

pub(super) const SOCKET_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_RETRY_TIMEOUT: Duration = Duration::from_secs(15);
const CONNECT_RETRY_SLEEP: Duration = Duration::from_millis(10);
const ACCEPT_POLL_SLEEP: Duration = Duration::from_millis(2);
const MAX_FRAME_BYTES: u64 = 2 * 1024 * 1024 * 1024;

// Wire frame tags.
const TAG_HANDSHAKE: u32 = 0x0001;
const TAG_PEER_TABLE: u32 = 0x0002;
const TAG_PEER_HELLO: u32 = 0x0003;
pub(super) const TAG_BARRIER: u32 = 0x0010;
pub(super) const TAG_BARRIER_ACK: u32 = 0x0011;
pub(super) const TAG_ALL_REDUCE: u32 = 0x0020;
pub(super) const TAG_ALL_REDUCE_RESULT: u32 = 0x0021;
pub(super) const TAG_META_CHECK: u32 = 0x0022;
pub(super) const TAG_META_OK: u32 = 0x0023;
pub(super) const TAG_RING_REDUCE: u32 = 0x0024;
pub(super) const TAG_RING_GATHER: u32 = 0x0025;
pub(super) const TAG_BROADCAST_REQ: u32 = 0x0030;
pub(super) const TAG_BROADCAST_RESULT: u32 = 0x0031;
pub(super) const TAG_ALL_GATHER: u32 = 0x0040;
pub(super) const TAG_ALL_GATHER_RESULT: u32 = 0x0041;
pub(super) const TAG_REDUCE_SCATTER: u32 = 0x0050;
pub(super) const TAG_REDUCE_SCATTER_RESULT: u32 = 0x0051;
pub(super) const TAG_P2P: u32 = 0x0060;
pub(super) const TAG_ALL_TO_ALL: u32 = 0x0062;
pub(super) const TAG_GATHER: u32 = 0x0063;
pub(super) const TAG_GATHER_ACK: u32 = 0x0064;
pub(super) const TAG_SCATTER: u32 = 0x0065;
pub(super) const TAG_SCATTER_ACK: u32 = 0x0066;
pub(super) const TAG_SUBGROUP_INIT: u32 = 0x0070;
pub(super) const TAG_ABORT: u32 = 0xFFFE;
pub(super) const TAG_ERROR: u32 = 0xFFFF;

// Wire error kind tags for structured cross-rank error propagation.
const ERR_SHAPE: u8 = 1;
const ERR_DTYPE: u8 = 2;
const ERR_INVALID: u8 = 3;
const ERR_OOB: u8 = 4;
const ERR_IO: u8 = 5;
const ERR_BACKEND: u8 = 6;

pub(super) struct SelfP2pMessage {
    pub(super) dtype: DType,
    pub(super) dims: Vec<usize>,
    pub(super) bytes: Vec<u8>,
}

pub(super) enum StarRole {
    SingleRank,
    Master {
        /// Indexed by `worker_rank - 1` (`0..world_size - 1`).
        workers: Vec<Mutex<TcpStream>>,
    },
    Worker {
        master: Mutex<TcpStream>,
    },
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

pub(super) struct SeqGate {
    state: Mutex<SeqGateState>,
    cv: Condvar,
}

impl SeqGate {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(SeqGateState {
                next_seq: 0,
                skipped: BTreeSet::new(),
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn enter(&self, seq: u64) -> FireResult<SeqGuard<'_>> {
        self.enter_with_timeout(seq, SOCKET_TIMEOUT)
    }

    pub(super) fn enter_with_timeout(
        &self,
        seq: u64,
        timeout: Duration,
    ) -> FireResult<SeqGuard<'_>> {
        self.enter_with_deadline(seq, Instant::now().checked_add(timeout), || {
            FireError::IoError("TCP collective sequence gate timed out".into())
        })
    }

    pub(super) fn enter_with_deadline(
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

pub(super) struct SeqGuard<'a> {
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
    pub(super) rank: usize,
    pub(super) world_size: usize,
    local_host: String,
    pub(super) star: StarRole,
    /// Dedicated per-peer read halves with leader-follower tag demultiplexing (`None` at `peer == rank`).
    pub(super) peer_reads: Vec<Option<PeerReaderDemux>>,
    /// Dedicated per-peer write halves (`None` at `peer == rank`).
    pub(super) peer_writes: Vec<Option<Mutex<TcpStream>>>,
    /// Loopback queues keyed by P2P tag for self-rank point-to-point send/recv.
    pub(super) self_p2p: Mutex<HashMap<u32, VecDeque<SelfP2pMessage>>>,
    pub(super) self_p2p_cv: Condvar,
    /// Strict FIFO collective sequencer so pipelined async ops never interleave on sockets.
    pub(super) seq_gate: SeqGate,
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

    pub(super) fn check_star_aborted(&self) -> FireResult<()> {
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
    pub(super) fn poison_star(&self, err: &FireError, shutdown_write: bool) {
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
}

#[inline]
pub(super) fn peer_bind_ip_for(addr: SocketAddr) -> &'static str {
    match (addr.is_ipv6(), addr.ip().is_loopback()) {
        (true, true) => "::1",
        (true, false) => "::",
        (false, true) => "127.0.0.1",
        (false, false) => "0.0.0.0",
    }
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

pub(super) fn lock_stream<'a>(
    lock: &'a Mutex<TcpStream>,
    ctx: &str,
) -> FireResult<std::sync::MutexGuard<'a, TcpStream>> {
    lock.lock()
        .map_err(|_| FireError::BackendError(format!("TCP stream mutex poisoned ({ctx})")))
}

/// Writes one little-endian length-prefixed wire frame `[u32 tag][u64 byte_len][payload]`.
pub(super) fn write_frame(stream: &mut TcpStream, tag: u32, payload: &[u8]) -> FireResult<()> {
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
pub(super) fn read_frame(stream: &mut TcpStream) -> FireResult<(u32, Vec<u8>)> {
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

pub(super) fn encode_meta_and_data(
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

pub(super) type DecodedMetaAndData<'a> = (DType, u8, u32, Vec<usize>, &'a [u8]);

pub(super) fn decode_meta_and_data(buf: &[u8]) -> FireResult<DecodedMetaAndData<'_>> {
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

pub(super) fn encode_error_payload(err: &FireError) -> Vec<u8> {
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

pub(super) fn decode_error_payload(buf: &[u8]) -> FireError {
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
pub(super) struct PartialFrame {
    header: [u8; 12],
    header_read: usize,
    tag: u32,
    payload: Option<Vec<u8>>,
    payload_read: usize,
}

impl PartialFrame {
    pub(super) fn new() -> Self {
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

    pub(super) fn has_partial(&self) -> bool {
        self.header_read > 0
    }

    pub(super) fn try_read_nonblocking(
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

pub(super) fn write_frame_with_timeout(
    stream: &mut TcpStream,
    tag: u32,
    payload: &[u8],
    write_timeout: Duration,
) -> FireResult<()> {
    let restore = StreamModeRestore(stream);
    let _ = restore.0.set_write_timeout(Some(write_timeout));
    write_frame(restore.0, tag, payload)
}

pub(super) fn broadcast_error_to_workers(
    workers: &[Mutex<TcpStream>],
    err: &FireError,
) -> FireResult<()> {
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
pub(super) fn drain_preflight_frame(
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

pub(super) fn broadcast_abort_to_workers_bounded(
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
