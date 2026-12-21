//! Peer-to-peer socket tag demultiplexing, subgroup rendezvous, MoE collectives, and P2P I/O.

use std::collections::{HashMap, VecDeque};
use std::net::TcpStream;
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use super::framing_rendezvous::{
    decode_error_payload, decode_meta_and_data, encode_error_payload, encode_meta_and_data,
    lock_stream, read_frame, write_frame, SelfP2pMessage, TcpTransport, SOCKET_TIMEOUT,
    TAG_ALL_TO_ALL, TAG_ERROR, TAG_GATHER, TAG_GATHER_ACK, TAG_P2P, TAG_SCATTER, TAG_SCATTER_ACK,
    TAG_SUBGROUP_INIT,
};

const MAX_PENDING_PEER_FRAMES: usize = 1024;

pub(super) struct PeerReaderState {
    pub(super) pending: HashMap<u32, VecDeque<Vec<u8>>>,
    pub(super) pending_p2p: HashMap<u32, VecDeque<Vec<u8>>>,
    pub(super) pending_count: usize,
    pub(super) reading: bool,
}

/// Leader-follower per-peer socket demultiplexer.
///
/// At most one thread reads from `stream` at a time (`state.reading == true`) without holding
/// `state` across blocking socket I/O. Concurrent callers waiting for different wire or P2P tags
/// wait on `cv` and wake immediately when the active leader deposits a frame or finishes reading.
pub(super) struct PeerReaderDemux {
    stream: Mutex<TcpStream>,
    pub(super) state: Mutex<PeerReaderState>,
    cv: Condvar,
}

impl PeerReaderDemux {
    pub(super) fn new(stream: TcpStream) -> Self {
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

impl TcpTransport {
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
pub(super) fn drain_pending_p2p(state: &mut PeerReaderState) -> FireResult<()> {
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

pub(super) fn read_p2p_frame_matching_tag_with_timeout(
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

pub(super) fn read_frame_matching_tag(
    demux: &PeerReaderDemux,
    expected_tag: u32,
    ctx: &str,
) -> FireResult<Vec<u8>> {
    read_frame_matching_tag_with_timeout(demux, expected_tag, SOCKET_TIMEOUT, ctx)
}

pub(super) fn read_frame_matching_tag_with_timeout(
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
