//! Star-topology collectives, monitored barriers, and bandwidth-optimal ring all-reduce.

use std::net::TcpStream;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{DType, FireError, FireResult};

use crate::collectives::{
    divide_inplace, reduce_pair_inplace, reduce_slices, validate_reduce_dtype_op,
};
use crate::group::DistReduceOp;

use super::framing_rendezvous::{
    broadcast_abort_to_workers_bounded, broadcast_error_to_workers, decode_error_payload,
    decode_meta_and_data, drain_preflight_frame, encode_error_payload, encode_meta_and_data,
    lock_stream, read_frame, write_frame, write_frame_with_timeout, PartialFrame, StarRole,
    TcpTransport, SOCKET_TIMEOUT, TAG_ABORT, TAG_ALL_GATHER, TAG_ALL_GATHER_RESULT, TAG_ALL_REDUCE,
    TAG_ALL_REDUCE_RESULT, TAG_BARRIER, TAG_BARRIER_ACK, TAG_BROADCAST_REQ, TAG_BROADCAST_RESULT,
    TAG_ERROR, TAG_META_CHECK, TAG_META_OK, TAG_REDUCE_SCATTER, TAG_REDUCE_SCATTER_RESULT,
    TAG_RING_GATHER, TAG_RING_REDUCE,
};
use super::subgroups_p2p::{read_frame_matching_tag, PeerReaderDemux};

const RING_ALLREDUCE_THRESHOLD_ELEMS: usize = 4096;

impl TcpTransport {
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
pub(super) fn supports_ring_allreduce(dtype: DType, op: DistReduceOp) -> bool {
    matches!(dtype, DType::F32 | DType::F64)
        || (!dtype.is_complex() && matches!(op, DistReduceOp::Min | DistReduceOp::Max))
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
