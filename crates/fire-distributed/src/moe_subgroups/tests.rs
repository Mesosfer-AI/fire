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
                .map(|peer| Tensor::zeros(&[rows[peer][r], 2], DType::F32, Device::Cpu).unwrap())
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
                        Tensor::from_i32(&[p * 100 + 7, p * 100 + 9], &[2], Device::Cpu).unwrap()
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
