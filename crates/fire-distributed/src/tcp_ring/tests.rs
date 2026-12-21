use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{DType, FireError};

use crate::group::DistReduceOp;

use super::framing_rendezvous::{
    encode_error_payload, encode_meta_and_data, normalize_host, peer_bind_ip_for, write_frame,
    SeqGate, StarRole, TcpTransport, TAG_ABORT, TAG_P2P, TAG_SCATTER,
};
use super::ring_star_collectives::supports_ring_allreduce;
use super::subgroups_p2p::{
    drain_pending_p2p, read_frame_matching_tag_with_timeout,
    read_p2p_frame_matching_tag_with_timeout, PeerReaderDemux, PeerReaderState,
};

#[test]
fn seq_gate_times_out_instead_of_deadlocking() {
    let gate = SeqGate::new();
    let err = gate
        .enter_with_timeout(1, Duration::from_millis(25))
        .err()
        .expect("missing seq 0 must time out waiting for seq 1");
    assert!(matches!(err, FireError::IoError(ref msg) if msg.contains("sequence gate timed out")));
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

    let err = drain_pending_p2p(&mut state).expect_err("truncated TAG_P2P frame must return Err");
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
                TcpTransport::connect(rank, world_size, "127.0.0.1", port).expect("worker connect"),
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
    let sb_err = FireError::BackendError("monitored_barrier timed out on rank 1 after 50ms".into());
    if let StarRole::Worker { ref master } = trio_sb[1].star {
        let mut s = master.lock().unwrap();
        write_frame(&mut s, TAG_ABORT, &encode_error_payload(&sb_err)).unwrap();
    }
    trio_sb[1].poison_star(&sb_err, true);

    let w2_sb = Arc::clone(&trio_sb[2]);
    let t_sb = Instant::now();
    let h_w2 =
        thread::spawn(move || w2_sb.all_reduce(0, DType::F32, &[1], DistReduceOp::Sum, &one_f32));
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
