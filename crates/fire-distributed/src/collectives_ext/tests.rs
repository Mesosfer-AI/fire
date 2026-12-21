use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError};

use crate::collectives::all_reduce;
use crate::group::{DistBackend, DistReduceOp, ProcessGroup};

use super::{
    all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes, gather_bytes,
    monitored_barrier, new_subgroups, recv_bytes, reduce, reduce_scatter_list, scatter_bytes,
    send_bytes, split_group,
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
            let t_i64 =
                Tensor::from_i64(&[(pg.rank() as i64 + 1) * 10, -5], &[2], Device::Cpu).unwrap();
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
                    let payload =
                        broadcast_bytes(&sub, format!("from_parent_{}", pg.rank()).as_bytes(), 0)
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
                let ok_t = Tensor::from_f32(&[(pg.rank() + 1) as f32], &[1], Device::Cpu).unwrap();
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
