#![forbid(unsafe_code)]
//! Pure-Rust distributed communication (`inproc` + `tcp`/`gloo`), `DistributedDataParallel`,
//! and ZeRO-2 sharded `DistributedMuonAdamW` for Fire.

pub mod collectives;
pub mod collectives_ext;
pub mod ddp;
pub mod dtensor_tp;
pub mod fsdp;
pub mod fsdp2_offload;
pub mod group;
pub mod inproc;
pub mod moe_subgroups;
pub mod pipeline_ckpt;
pub mod sharded_optim;
pub mod store;
pub mod tcp_ring;
pub mod zero_bubble_pp;

pub use collectives::{
    all_gather, all_gather_into_tensor, all_reduce, barrier, barrier_async, broadcast, recv,
    reduce_scatter_tensor, send,
};
pub use collectives_ext::{
    all_gather_bytes, all_gather_coalesced, all_reduce_coalesced, broadcast_bytes, gather_bytes,
    monitored_barrier, new_subgroups, recv_bytes, reduce, reduce_scatter_list, scatter_bytes,
    send_bytes, split_group,
};
pub use ddp::DistributedDataParallel;
pub use dtensor_tp::*;
pub use fsdp::*;
pub use fsdp2_offload::*;
pub use group::{DistBackend, DistReduceOp, ProcessGroup, WorkHandle};
pub use moe_subgroups::{
    all_to_all, all_to_all_async, all_to_all_single, all_to_all_single_async, batch_isend_irecv,
    gather, gather_async, new_group, scatter, scatter_async, P2POp, P2POpKind,
};
pub use pipeline_ckpt::*;
pub use sharded_optim::DistributedMuonAdamW;
pub use store::{
    DistStore, FileStore, InMemoryStore, PrefixStore, TCPStore, DEFAULT_STORE_TIMEOUT_MS,
};
pub use zero_bubble_pp::*;

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::thread;

    use fire_nn::{Linear, Module};
    use fire_optim::{AdamW, AdamWConfig, AdjustLrFn, Muon, MuonConfig};
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;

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

    fn assert_close_slice(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "index {i}: actual={a}, expected={e}, diff={}",
                (a - e).abs()
            );
        }
    }

    #[test]
    fn backend_and_reduce_op_parsing() {
        assert_eq!(DistBackend::parse("inproc").unwrap(), DistBackend::InProc);
        assert_eq!(DistBackend::parse("TCP").unwrap(), DistBackend::Tcp);
        assert_eq!(DistBackend::parse("gloo").unwrap(), DistBackend::Tcp);
        assert!(matches!(
            DistBackend::parse("nccl"),
            Err(FireError::InvalidArgument(_))
        ));

        assert_eq!(DistReduceOp::parse("sum").unwrap(), DistReduceOp::Sum);
        assert_eq!(DistReduceOp::parse("avg").unwrap(), DistReduceOp::Avg);
        assert_eq!(DistReduceOp::parse("min").unwrap(), DistReduceOp::Min);
        assert_eq!(DistReduceOp::parse("max").unwrap(), DistReduceOp::Max);
        assert_eq!(
            DistReduceOp::parse("product").unwrap(),
            DistReduceOp::Product
        );
        assert!(matches!(
            DistReduceOp::parse("xor"),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn all_reduce_all_ops_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let per_rank_data = Arc::new(vec![
                vec![1.0f32, -2.0, 3.0, 4.0, 5.0, -6.0],
                vec![2.0f32, 4.0, -1.0, 2.0, 0.5, -2.0],
                vec![3.0f32, 1.0, 4.0, -2.0, 2.0, 4.0],
            ]);

            let results = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let mut outputs = Vec::new();
                for op in [
                    DistReduceOp::Sum,
                    DistReduceOp::Avg,
                    DistReduceOp::Min,
                    DistReduceOp::Max,
                    DistReduceOp::Product,
                ] {
                    let t = Tensor::from_f32(&per_rank_data[r], &[2, 3], Device::Cpu).unwrap();
                    let w = all_reduce(&pg, &t, op, false).unwrap();
                    assert!(w.is_completed());
                    w.wait().unwrap();
                    assert_eq!(t.device(), Device::Cpu);
                    assert_eq!(t.dtype(), DType::F32);
                    outputs.push(t.to_f32_vec().unwrap());
                }
                outputs
            });

            let expected = [
                vec![6.0f32, 3.0, 6.0, 4.0, 7.5, -4.0],             // Sum
                vec![2.0f32, 1.0, 2.0, 4.0 / 3.0, 2.5, -4.0 / 3.0], // Avg
                vec![1.0f32, -2.0, -1.0, -2.0, 0.5, -6.0],          // Min
                vec![3.0f32, 4.0, 4.0, 4.0, 5.0, 4.0],              // Max
                vec![6.0f32, -8.0, -12.0, -16.0, 5.0, 48.0],        // Product
            ];

            for rank_out in &results {
                for (op_idx, exp) in expected.iter().enumerate() {
                    assert_close_slice(&rank_out[op_idx], exp, 1e-5);
                }
            }
        }
    }

    #[test]
    fn all_reduce_multi_dtype_preservation() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let out = run_ranks(groups, |pg| {
                let r = pg.rank();
                // F64
                let f64_t = Tensor::from_f64(&[1.25 + r as f64, 2.5 + r as f64], &[2], Device::Cpu)
                    .unwrap();
                all_reduce(&pg, &f64_t, DistReduceOp::Avg, false).unwrap();
                assert_eq!(f64_t.dtype(), DType::F64);

                // BF16
                let bf16_t = Tensor::from_f32(&[2.0 + r as f32, 4.0 + r as f32], &[2], Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                all_reduce(&pg, &bf16_t, DistReduceOp::Sum, false).unwrap();
                assert_eq!(bf16_t.dtype(), DType::BF16);

                // I32
                let i32_t =
                    Tensor::from_i32(&[10 + r as i32, -4 * (r as i32 + 1)], &[2], Device::Cpu)
                        .unwrap();
                all_reduce(&pg, &i32_t, DistReduceOp::Sum, false).unwrap();
                assert_eq!(i32_t.dtype(), DType::I32);

                // Bool (Max = OR, Min = AND)
                let bool_t = Tensor::from_bool(&[r == 0, true, false], &[3], Device::Cpu).unwrap();
                all_reduce(&pg, &bool_t, DistReduceOp::Max, false).unwrap();
                assert_eq!(bool_t.dtype(), DType::Bool);

                (
                    f64_t.to_f64_vec().unwrap(),
                    bf16_t.to_f32_vec().unwrap(),
                    i32_t.to_i32_vec().unwrap(),
                    bool_t.to_bool_vec().unwrap(),
                )
            });

            for (f64_v, bf16_v, i32_v, bool_v) in out {
                assert!((f64_v[0] - 1.75).abs() < 1e-12);
                assert!((f64_v[1] - 3.0).abs() < 1e-12);
                assert_close_slice(&bf16_v, &[5.0, 9.0], 1e-2);
                assert_eq!(i32_v, vec![21, -12]);
                assert_eq!(bool_v, vec![true, true, false]);
            }
        }
    }

    #[test]
    fn tcp_ring_all_reduce_large_tensor() {
        // Exercises the bandwidth-optimal ring all-reduce path (`numel >= 4096`).
        let ws = 3usize;
        let groups = make_groups(DistBackend::Tcp, ws);
        let n = 5003usize; // prime length to test uneven ring chunking

        let outputs = run_ranks(groups, move |pg| {
            let r = pg.rank() as f32;
            let vals: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.1 + r + 1.0).collect();

            let t_sum = Tensor::from_f32(&vals, &[n], Device::Cpu).unwrap();
            all_reduce(&pg, &t_sum, DistReduceOp::Sum, false).unwrap();

            let t_avg = Tensor::from_f32(&vals, &[n], Device::Cpu).unwrap();
            all_reduce(&pg, &t_avg, DistReduceOp::Avg, false).unwrap();

            let t_max = Tensor::from_f32(&vals, &[n], Device::Cpu).unwrap();
            all_reduce(&pg, &t_max, DistReduceOp::Max, false).unwrap();

            (
                t_sum.to_f32_vec().unwrap(),
                t_avg.to_f32_vec().unwrap(),
                t_max.to_f32_vec().unwrap(),
            )
        });

        // All ranks must receive bit-identical bytes across every chunk.
        for r in 1..ws {
            assert_eq!(outputs[r].0, outputs[0].0);
            assert_eq!(outputs[r].1, outputs[0].1);
            assert_eq!(outputs[r].2, outputs[0].2);
        }

        let expected_sum: Vec<f32> = (0..n)
            .map(|i| {
                let base = ((i % 97) as f32) * 0.1;
                (base + 1.0) + (base + 2.0) + (base + 3.0)
            })
            .collect();
        let expected_avg: Vec<f32> = expected_sum.iter().map(|&v| v / 3.0).collect();
        let expected_max: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.1 + 3.0).collect();

        assert_close_slice(&outputs[0].0, &expected_sum, 1e-4);
        assert_close_slice(&outputs[0].1, &expected_avg, 1e-4);
        assert_close_slice(&outputs[0].2, &expected_max, 1e-5);
    }

    #[test]
    fn broadcast_arbitrary_src_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                let mut per_src = Vec::new();
                for src in 0..3 {
                    let vals = vec![(r as f32 + 1.0) * 10.0 + src as f32; 4];
                    let t = Tensor::from_f32(&vals, &[2, 2], Device::Cpu).unwrap();
                    broadcast(&pg, &t, src, false).unwrap();
                    per_src.push(t.to_f32_vec().unwrap());
                }
                per_src
            });

            for rank_res in &res {
                for (src, got) in rank_res.iter().enumerate().take(3) {
                    let expected = vec![(src as f32 + 1.0) * 10.0 + src as f32; 4];
                    assert_close_slice(got, &expected, 1e-6);
                }
            }
        }
    }

    #[test]
    fn all_gather_and_into_tensor_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let input = Tensor::from_f32(
                    &[
                        r * 10.0 + 1.0,
                        r * 10.0 + 2.0,
                        r * 10.0 + 3.0,
                        r * 10.0 + 4.0,
                    ],
                    &[2, 2],
                    Device::Cpu,
                )
                .unwrap();

                let out_list: Vec<Tensor> = (0..3)
                    .map(|_| Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).unwrap())
                    .collect();
                all_gather(&pg, &out_list, &input, false).unwrap();
                let list_vals: Vec<Vec<f32>> =
                    out_list.iter().map(|t| t.to_f32_vec().unwrap()).collect();

                let out_cat = Tensor::zeros(&[6, 2], DType::F32, Device::Cpu).unwrap();
                all_gather_into_tensor(&pg, &out_cat, &input, false).unwrap();
                let cat_vals = out_cat.to_f32_vec().unwrap();

                (list_vals, cat_vals)
            });

            let expected_list = vec![
                vec![1.0, 2.0, 3.0, 4.0],
                vec![11.0, 12.0, 13.0, 14.0],
                vec![21.0, 22.0, 23.0, 24.0],
            ];
            let expected_cat: Vec<f32> = expected_list.iter().flatten().copied().collect();

            for (list_vals, cat_vals) in res {
                assert_eq!(list_vals, expected_list);
                assert_eq!(cat_vals, expected_cat);
            }
        }
    }

    #[test]
    fn reduce_scatter_tensor_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                // Shape [6, 2]: 3 chunks of [2, 2].
                let vals: Vec<f32> = (0..12).map(|i| i as f32 + (r + 1.0) * 3.0).collect();
                let input = Tensor::from_f32(&vals, &[6, 2], Device::Cpu).unwrap();

                let out_sum = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).unwrap();
                reduce_scatter_tensor(&pg, &out_sum, &input, DistReduceOp::Sum, false).unwrap();

                let out_avg = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).unwrap();
                reduce_scatter_tensor(&pg, &out_avg, &input, DistReduceOp::Avg, false).unwrap();

                // Invalid dim 0 not divisible by world_size = 3 must return ShapeMismatch.
                let bad_in = Tensor::zeros(&[5, 2], DType::F32, Device::Cpu).unwrap();
                let bad_out = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).unwrap();
                let bad_err =
                    reduce_scatter_tensor(&pg, &bad_out, &bad_in, DistReduceOp::Sum, false);
                assert!(matches!(bad_err, Err(FireError::ShapeMismatch(_))));

                (out_sum.to_f32_vec().unwrap(), out_avg.to_f32_vec().unwrap())
            });

            // Sum over r in {0, 1, 2}: 3*i + (3 + 6 + 9) = 3*i + 18; Avg = i + 6.
            for (r, (sum_v, avg_v)) in res.iter().enumerate() {
                let start = r * 4;
                let exp_sum: Vec<f32> = (start..start + 4).map(|i| 3.0 * i as f32 + 18.0).collect();
                let exp_avg: Vec<f32> = (start..start + 4).map(|i| i as f32 + 6.0).collect();
                assert_close_slice(sum_v, &exp_sum, 1e-5);
                assert_close_slice(avg_v, &exp_avg, 1e-5);
            }
        }
    }

    #[test]
    fn point_to_point_send_recv_inproc_and_tcp() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank();
                // Test direct worker-to-worker (1 -> 2, 2 -> 1) and master-to-worker (0 -> 2).
                match r {
                    0 => {
                        let t = Tensor::from_f32(&[7.0, 8.0, 9.0], &[3], Device::Cpu).unwrap();
                        send(&pg, &t, 2).unwrap();
                        assert!(matches!(send(&pg, &t, 99), Err(FireError::OutOfBounds(_))));
                        vec![]
                    }
                    1 => {
                        let out = Tensor::from_f32(&[1.5, 2.5], &[2], Device::Cpu).unwrap();
                        send(&pg, &out, 2).unwrap();
                        let reply = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                        recv(&pg, &reply, 2).unwrap();
                        reply.to_f32_vec().unwrap()
                    }
                    2 => {
                        let from0 = Tensor::zeros(&[3], DType::F32, Device::Cpu).unwrap();
                        recv(&pg, &from0, 0).unwrap();
                        let from1 = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                        recv(&pg, &from1, 1).unwrap();
                        let back = Tensor::from_f32(&[42.0, -3.5], &[2], Device::Cpu).unwrap();
                        send(&pg, &back, 1).unwrap();
                        let mut combined = from0.to_f32_vec().unwrap();
                        combined.extend(from1.to_f32_vec().unwrap());
                        combined
                    }
                    _ => unreachable!(),
                }
            });

            assert_close_slice(&res[1], &[42.0, -3.5], 1e-6);
            assert_close_slice(&res[2], &[7.0, 8.0, 9.0, 1.5, 2.5], 1e-6);
        }
    }

    #[test]
    fn barrier_and_async_work_handle_pipelining() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 3);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                barrier(&pg).unwrap();

                // Launch 3 asynchronous collectives back-to-back before waiting.
                let t1 = Tensor::from_f32(&[r + 1.0, r + 2.0], &[2], Device::Cpu).unwrap();
                let t2 = Tensor::from_f32(&[r * 10.0, r * 10.0 + 1.0], &[2], Device::Cpu).unwrap();
                let t3_in = Tensor::from_f32(&[r + 5.0], &[1], Device::Cpu).unwrap();
                let t3_out = Tensor::zeros(&[3], DType::F32, Device::Cpu).unwrap();

                let h1 = all_reduce(&pg, &t1, DistReduceOp::Sum, true).unwrap();
                let h2 = broadcast(&pg, &t2, 2, true).unwrap();
                let h3 = all_gather_into_tensor(&pg, &t3_out, &t3_in, true).unwrap();

                h1.wait().unwrap();
                assert!(h1.is_completed());
                // Second wait must be idempotent.
                h1.wait().unwrap();

                h2.wait().unwrap();
                h3.wait().unwrap();
                assert!(h2.is_completed() && h3.is_completed());

                barrier(&pg).unwrap();
                (
                    t1.to_f32_vec().unwrap(),
                    t2.to_f32_vec().unwrap(),
                    t3_out.to_f32_vec().unwrap(),
                )
            });

            for (v1, v2, v3) in res {
                assert_close_slice(&v1, &[6.0, 9.0], 1e-5);
                assert_close_slice(&v2, &[20.0, 21.0], 1e-5);
                assert_close_slice(&v3, &[5.0, 6.0, 7.0], 1e-5);
            }
        }
    }

    #[test]
    fn cross_rank_shape_and_dtype_mismatch_errors() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let errs = run_ranks(groups, |pg| {
                let shape_err = if pg.rank() == 0 {
                    let t = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).unwrap();
                    all_reduce(&pg, &t, DistReduceOp::Sum, false).err()
                } else {
                    let t = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu).unwrap();
                    all_reduce(&pg, &t, DistReduceOp::Sum, false).err()
                };

                let dtype_err = if pg.rank() == 0 {
                    let t = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).unwrap();
                    all_reduce(&pg, &t, DistReduceOp::Sum, false).err()
                } else {
                    let t = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu).unwrap();
                    all_reduce(&pg, &t, DistReduceOp::Sum, false).err()
                };

                (shape_err, dtype_err)
            });

            for (s_err, d_err) in errs {
                assert!(matches!(s_err, Some(FireError::ShapeMismatch(_))));
                assert!(matches!(d_err, Some(FireError::DTypeMismatch(_))));
            }
        }
    }

    struct TwoLayerMlp {
        fc1: Linear,
        fc2: Linear,
        step_buf: Tensor,
    }

    impl TwoLayerMlp {
        fn new(w1: Tensor, b1: Tensor, w2: Tensor, buf_val: f32) -> FireResult<Self> {
            Ok(Self {
                fc1: Linear::from_tensors(w1, Some(b1))?,
                fc2: Linear::from_tensors(w2, None)?,
                step_buf: Tensor::full(&[2], buf_val, Device::Cpu)?,
            })
        }
    }

    impl Module for TwoLayerMlp {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            let h = self.fc1.forward(x)?.silu()?;
            self.fc2.forward(&h)
        }

        fn parameters(&self) -> Vec<Tensor> {
            let mut p = self.fc1.parameters();
            p.extend(self.fc2.parameters());
            p
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            vec![
                ("fc1.weight".into(), self.fc1.weight().clone()),
                ("fc1.bias".into(), self.fc1.bias().unwrap().clone()),
                ("fc2.weight".into(), self.fc2.weight().clone()),
            ]
        }

        fn named_buffers(&self) -> Vec<(String, Tensor)> {
            vec![("step_buf".into(), self.step_buf.clone())]
        }
    }

    #[test]
    fn ddp_matches_single_rank_global_batch_inproc_and_tcp() {
        let w1_init = Tensor::deterministic_sin(&[6, 4], 490.0, 0.5, Device::Cpu).unwrap();
        let b1_init = Tensor::deterministic_sin(&[6], 491.0, 0.2, Device::Cpu).unwrap();
        let w2_init = Tensor::deterministic_sin(&[5, 6], 492.0, 0.5, Device::Cpu).unwrap();

        let x0 = Tensor::deterministic_sin(&[2, 4], 493.0, 0.8, Device::Cpu).unwrap();
        let x1 = Tensor::deterministic_sin(&[2, 4], 494.0, 0.8, Device::Cpu).unwrap();
        let y0 = Tensor::from_i32(&[1, 3], &[2], Device::Cpu).unwrap();
        let y1 = Tensor::from_i32(&[0, 4], &[2], Device::Cpu).unwrap();

        // Single-rank global-batch reference (batch size = 4).
        let x_global = Tensor::cat(&[&x0, &x1], 0).unwrap();
        let y_global = Tensor::cat(&[&y0, &y1], 0).unwrap();
        let ref_model = TwoLayerMlp::new(
            w1_init.clone_tensor().unwrap().with_requires_grad(true),
            b1_init.clone_tensor().unwrap().with_requires_grad(true),
            w2_init.clone_tensor().unwrap().with_requires_grad(true),
            7.5,
        )
        .unwrap();
        let adam_cfg = AdamWConfig {
            lr: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let mut ref_opt = AdamW::new(ref_model.parameters(), adam_cfg);
        let ref_loss = ref_model
            .forward(&x_global)
            .unwrap()
            .cross_entropy(&y_global)
            .unwrap();
        ref_loss.backward().unwrap();
        ref_opt.step().unwrap();
        let ref_w1 = ref_model.fc1.weight().to_f32_vec().unwrap();
        let ref_b1 = ref_model.fc1.bias().unwrap().to_f32_vec().unwrap();
        let ref_w2 = ref_model.fc2.weight().to_f32_vec().unwrap();

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let inputs = Arc::new(vec![x0.clone_tensor().unwrap(), x1.clone_tensor().unwrap()]);
            let targets = Arc::new(vec![y0.clone_tensor().unwrap(), y1.clone_tensor().unwrap()]);
            let w1_r0 = w1_init.clone_tensor().unwrap();
            let b1_r0 = b1_init.clone_tensor().unwrap();
            let w2_r0 = w2_init.clone_tensor().unwrap();

            let rank_outputs = run_ranks(groups, move |pg| {
                let r = pg.rank();
                // Rank 1 deliberately starts with completely different weights & buffers to verify
                // DDP broadcasts rank 0 weights and named buffers on construction.
                let model = if r == 0 {
                    TwoLayerMlp::new(
                        w1_r0.clone_tensor().unwrap().with_requires_grad(true),
                        b1_r0.clone_tensor().unwrap().with_requires_grad(true),
                        w2_r0.clone_tensor().unwrap().with_requires_grad(true),
                        7.5,
                    )
                    .unwrap()
                } else {
                    TwoLayerMlp::new(
                        Tensor::full(&[6, 4], -9.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        Tensor::full(&[6], 9.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        Tensor::full(&[5, 6], 3.0, Device::Cpu)
                            .unwrap()
                            .with_requires_grad(true),
                        -1.0,
                    )
                    .unwrap()
                };

                let ddp = DistributedDataParallel::new(model, pg).unwrap();
                // Verify buffer broadcast from rank 0 succeeded.
                assert_close_slice(
                    &ddp.module().step_buf.to_f32_vec().unwrap(),
                    &[7.5, 7.5],
                    1e-6,
                );

                let mut opt = AdamW::new(ddp.parameters(), adam_cfg);
                let logits = ddp.forward(&inputs[r]).unwrap();
                let loss = logits.cross_entropy(&targets[r]).unwrap();
                loss.backward().unwrap();
                ddp.sync_gradients().unwrap();
                opt.step().unwrap();
                opt.zero_grad();
                // Calling sync_gradients when all grads are None must succeed cleanly.
                ddp.sync_gradients().unwrap();

                (
                    ddp.module().fc1.weight().to_f32_vec().unwrap(),
                    ddp.module().fc1.bias().unwrap().to_f32_vec().unwrap(),
                    ddp.module().fc2.weight().to_f32_vec().unwrap(),
                )
            });

            // Both ranks must match each other and match single-rank global batch training.
            assert_eq!(rank_outputs[0], rank_outputs[1]);
            assert_close_slice(&rank_outputs[0].0, &ref_w1, 1e-5);
            assert_close_slice(&rank_outputs[0].1, &ref_b1, 1e-5);
            assert_close_slice(&rank_outputs[0].2, &ref_w2, 1e-5);
        }
    }

    #[test]
    fn distributed_muon_adamw_matches_single_rank_and_shards_state() {
        let muon_inits = [
            Tensor::deterministic_sin(&[4, 6], 500.0, 0.7, Device::Cpu).unwrap(),
            Tensor::deterministic_sin(&[6, 4], 501.0, 0.7, Device::Cpu).unwrap(),
        ];
        let muon_grads = [
            vec![
                Tensor::deterministic_sin(&[4, 6], 502.0, 0.3, Device::Cpu).unwrap(),
                Tensor::deterministic_sin(&[6, 4], 503.0, 0.3, Device::Cpu).unwrap(),
            ],
            vec![
                Tensor::deterministic_sin(&[4, 6], 504.0, 0.3, Device::Cpu).unwrap(),
                Tensor::deterministic_sin(&[6, 4], 505.0, 0.3, Device::Cpu).unwrap(),
            ],
        ];
        let adam_inits = [
            Tensor::deterministic_sin(&[4], 506.0, 0.8, Device::Cpu).unwrap(),
            Tensor::deterministic_sin(&[6], 507.0, 0.8, Device::Cpu).unwrap(),
        ];
        let adam_grads = [
            vec![
                Tensor::deterministic_sin(&[4], 508.0, 0.2, Device::Cpu).unwrap(),
                Tensor::deterministic_sin(&[6], 509.0, 0.2, Device::Cpu).unwrap(),
            ],
            vec![
                Tensor::deterministic_sin(&[4], 510.0, 0.2, Device::Cpu).unwrap(),
                Tensor::deterministic_sin(&[6], 511.0, 0.2, Device::Cpu).unwrap(),
            ],
        ];

        let muon_cfg = MuonConfig {
            lr: 0.02,
            weight_decay: 0.01,
            momentum: 0.95,
            nesterov: true,
            eps: 1e-7,
            ns_steps: 5,
            adjust_lr_fn: AdjustLrFn::Original,
            ..MuonConfig::default()
        };
        let adam_cfg = AdamWConfig {
            lr: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };

        // Single-rank reference stepping on averaged gradients.
        let ref_muon_p: Vec<Tensor> = muon_inits
            .iter()
            .map(|t| t.clone_tensor().unwrap().with_requires_grad(true))
            .collect();
        let ref_adam_p: Vec<Tensor> = adam_inits
            .iter()
            .map(|t| t.clone_tensor().unwrap().with_requires_grad(true))
            .collect();
        let mut ref_muon_opt = Muon::new(ref_muon_p.clone(), muon_cfg).unwrap();
        let mut ref_adam_opt = AdamW::new(ref_adam_p.clone(), adam_cfg);

        let two = Tensor::full(&[1], 2.0, Device::Cpu).unwrap();
        let avg_muon_g: Vec<Tensor> = (0..2)
            .map(|i| {
                muon_grads[0][i]
                    .add(&muon_grads[1][i])
                    .unwrap()
                    .div(&two)
                    .unwrap()
            })
            .collect();
        let avg_adam_g: Vec<Tensor> = (0..2)
            .map(|i| {
                adam_grads[0][i]
                    .add(&adam_grads[1][i])
                    .unwrap()
                    .div(&two)
                    .unwrap()
            })
            .collect();

        for _ in 0..3 {
            for (p, g) in ref_muon_p.iter().zip(&avg_muon_g) {
                p.set_grad(Some(g.clone_tensor().unwrap()));
            }
            for (p, g) in ref_adam_p.iter().zip(&avg_adam_g) {
                p.set_grad(Some(g.clone_tensor().unwrap()));
            }
            ref_muon_opt.step().unwrap();
            ref_adam_opt.step().unwrap();
        }
        let ref_total_state_bytes = ref_muon_opt.state_bytes() + ref_adam_opt.state_bytes();
        let ref_muon_vals: Vec<Vec<f32>> =
            ref_muon_p.iter().map(|t| t.to_f32_vec().unwrap()).collect();
        let ref_adam_vals: Vec<Vec<f32>> =
            ref_adam_p.iter().map(|t| t.to_f32_vec().unwrap()).collect();

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let m_inits = Arc::new(
                muon_inits
                    .iter()
                    .map(|t| t.clone_tensor().unwrap())
                    .collect::<Vec<_>>(),
            );
            let a_inits = Arc::new(
                adam_inits
                    .iter()
                    .map(|t| t.clone_tensor().unwrap())
                    .collect::<Vec<_>>(),
            );
            let m_grads = Arc::new(
                muon_grads
                    .iter()
                    .map(|v| {
                        v.iter()
                            .map(|t| t.clone_tensor().unwrap())
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            );
            let a_grads = Arc::new(
                adam_grads
                    .iter()
                    .map(|v| {
                        v.iter()
                            .map(|t| t.clone_tensor().unwrap())
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            );

            let res = run_ranks(groups, move |pg| {
                let r = pg.rank();
                let mp: Vec<Tensor> = m_inits
                    .iter()
                    .map(|t| t.clone_tensor().unwrap().with_requires_grad(true))
                    .collect();
                let ap: Vec<Tensor> = a_inits
                    .iter()
                    .map(|t| t.clone_tensor().unwrap().with_requires_grad(true))
                    .collect();

                let mut opt =
                    DistributedMuonAdamW::new(pg, mp.clone(), ap.clone(), muon_cfg, adam_cfg)
                        .unwrap();
                assert_eq!(opt.owned_muon_count(), 1);
                assert_eq!(opt.owned_adam_count(), 1);

                for _ in 0..3 {
                    for (p, g) in mp.iter().zip(&m_grads[r]) {
                        p.set_grad(Some(g.clone_tensor().unwrap()));
                    }
                    for (p, g) in ap.iter().zip(&a_grads[r]) {
                        p.set_grad(Some(g.clone_tensor().unwrap()));
                    }
                    opt.step().unwrap();
                }

                let state_bytes = opt.state_bytes();
                opt.zero_grad();
                for p in mp.iter().chain(ap.iter()) {
                    assert!(p.grad().is_none());
                }

                (
                    mp.iter()
                        .map(|t| t.to_f32_vec().unwrap())
                        .collect::<Vec<_>>(),
                    ap.iter()
                        .map(|t| t.to_f32_vec().unwrap())
                        .collect::<Vec<_>>(),
                    state_bytes,
                )
            });

            // Both ranks must hold identical updated parameters.
            assert_eq!(res[0].0, res[1].0);
            assert_eq!(res[0].1, res[1].1);

            // ZeRO-2 state sharding: combined state across ranks equals single-rank state,
            // and each rank holds strictly less than single-rank state (saving ~1 - 1/W).
            let rank0_bytes = res[0].2;
            let rank1_bytes = res[1].2;
            assert_eq!(rank0_bytes + rank1_bytes, ref_total_state_bytes);
            assert!(rank0_bytes < ref_total_state_bytes);
            assert!(rank1_bytes < ref_total_state_bytes);
            // Rank 0 owns muon[0] ([4, 6] = 24 f32 -> 96 B) + adam[0] ([4] -> 2 * 16 = 32 B) = 128 B.
            // Rank 1 owns muon[1] ([6, 4] = 24 f32 -> 96 B) + adam[1] ([6] -> 2 * 24 = 48 B) = 144 B.
            assert_eq!(rank0_bytes, 24 * 4 + 2 * 4 * 4);
            assert_eq!(rank1_bytes, 24 * 4 + 2 * 6 * 4);

            // Values match single-rank Muon + AdamW tightly.
            for (got, exp) in res[0].0.iter().zip(&ref_muon_vals) {
                assert_close_slice(got, exp, 1e-5);
            }
            for (got, exp) in res[0].1.iter().zip(&ref_adam_vals) {
                assert_close_slice(got, exp, 1e-5);
            }
        }
    }

    #[test]
    fn init_from_env_parses_pytorch_vars() {
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap();

        std::env::set_var("MASTER_ADDR", "127.0.0.1");
        std::env::set_var("MASTER_PORT", "29599");
        std::env::set_var("RANK", "0");
        std::env::set_var("WORLD_SIZE", "1");

        let pg_inproc = ProcessGroup::init_from_env(DistBackend::InProc).unwrap();
        assert_eq!(pg_inproc.rank(), 0);
        assert_eq!(pg_inproc.world_size(), 1);
        assert_eq!(pg_inproc.backend(), DistBackend::InProc);

        let pg_tcp = ProcessGroup::init_from_env(DistBackend::Tcp).unwrap();
        assert_eq!(pg_tcp.rank(), 0);
        assert_eq!(pg_tcp.world_size(), 1);
        assert_eq!(pg_tcp.backend(), DistBackend::Tcp);

        std::env::set_var("RANK", "2");
        assert!(matches!(
            ProcessGroup::init_from_env(DistBackend::Tcp),
            Err(FireError::OutOfBounds(_))
        ));

        std::env::remove_var("MASTER_ADDR");
        std::env::remove_var("MASTER_PORT");
        std::env::remove_var("RANK");
        std::env::remove_var("WORLD_SIZE");
    }

    #[test]
    fn igpu_collectives_preserve_device_and_dtype() {
        // Probe iGPU availability; skip gracefully on CPU-only machines.
        let Ok(probe) = Tensor::zeros(&[2], DType::F32, Device::Igpu) else {
            return;
        };
        assert_eq!(probe.device(), Device::Igpu);

        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let t =
                    Tensor::from_f32(&[1.0 + r, 2.0 + r, 3.0 + r, 4.0 + r], &[2, 2], Device::Igpu)
                        .unwrap();
                all_reduce(&pg, &t, DistReduceOp::Avg, false).unwrap();
                assert_eq!(t.device(), Device::Igpu);
                assert_eq!(t.dtype(), DType::F32);

                let gathered = Tensor::zeros(&[4, 2], DType::F32, Device::Igpu).unwrap();
                all_gather_into_tensor(&pg, &gathered, &t, false).unwrap();
                assert_eq!(gathered.device(), Device::Igpu);
                assert_eq!(gathered.dtype(), DType::F32);

                let scattered = Tensor::zeros(&[1, 2], DType::F32, Device::Igpu).unwrap();
                reduce_scatter_tensor(&pg, &scattered, &t, DistReduceOp::Sum, false).unwrap();
                assert_eq!(scattered.device(), Device::Igpu);
                assert_eq!(scattered.dtype(), DType::F32);

                (t.to_f32_vec().unwrap(), scattered.to_f32_vec().unwrap())
            });

            assert_close_slice(&res[0].0, &[1.5, 2.5, 3.5, 4.5], 1e-5);
            assert_close_slice(&res[1].0, &[1.5, 2.5, 3.5, 4.5], 1e-5);
            assert_close_slice(&res[0].1, &[3.0, 5.0], 1e-5);
            assert_close_slice(&res[1].1, &[7.0, 9.0], 1e-5);
        }
    }

    #[test]
    fn non_contiguous_view_all_reduce_and_broadcast() {
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let out = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let base = Tensor::from_f32(
                    &[1.0 + r, 2.0 + r, 3.0 + r, 4.0 + r, 5.0 + r, 6.0 + r],
                    &[2, 3],
                    Device::Cpu,
                )
                .unwrap();
                let view = base.transpose(0, 1).unwrap();
                assert!(!view.is_contiguous());
                all_reduce(&pg, &view, DistReduceOp::Sum, false).unwrap();
                (view.to_f32_vec().unwrap(), base.to_f32_vec().unwrap())
            });

            // Sum of rank 0 + rank 1 for base is [3, 5, 7, 9, 11, 13];
            // view is [3, 2] transpose of base -> [3, 9, 5, 11, 7, 13].
            for (v_vals, b_vals) in out {
                assert_close_slice(&v_vals, &[3.0, 9.0, 5.0, 11.0, 7.0, 13.0], 1e-5);
                assert_close_slice(&b_vals, &[3.0, 5.0, 7.0, 9.0, 11.0, 13.0], 1e-5);
            }
        }
    }

    #[test]
    fn tcp_local_collective_error_does_not_deadlock_subsequent_collectives() {
        // Regression test for [C2]: pre-transport local errors (e.g. Meta tensor byte-length
        // overflow or shape/dtype mismatch) must fail BEFORE consuming a collective sequence
        // number so subsequent valid collectives on the same TCP ProcessGroup never deadlock.
        let groups = make_groups(DistBackend::Tcp, 2);
        let res = run_ranks(groups, |pg| {
            let r = pg.rank();
            if r == 0 {
                // Zero-stride expanded Meta tensors pass shape validation with 0 B allocated,
                // then fail inside `read_tensor_bytes` / `checked_mul` due to byte-length
                // overflow on rank 0 ONLY — exercising the exact pre-transport failure path
                // across all 5 collectives (both sync and async).
                let huge_f32 = Tensor::zeros(&[1], DType::F32, Device::Meta)
                    .unwrap()
                    .expand(&[1usize << 62])
                    .unwrap();
                let half_f32 = Tensor::zeros(&[1], DType::F32, Device::Meta)
                    .unwrap()
                    .expand(&[1usize << 61])
                    .unwrap();
                let huge_f64 = Tensor::zeros(&[1], DType::F64, Device::Meta)
                    .unwrap()
                    .expand(&[1usize << 61])
                    .unwrap();
                let double_f64 = Tensor::zeros(&[1], DType::F64, Device::Meta)
                    .unwrap()
                    .expand(&[1usize << 62])
                    .unwrap();

                for async_op in [false, true] {
                    assert!(matches!(
                        all_reduce(&pg, &huge_f32, DistReduceOp::Sum, async_op),
                        Err(FireError::InvalidArgument(_))
                    ));
                    assert!(matches!(
                        broadcast(&pg, &huge_f32, 0, async_op),
                        Err(FireError::InvalidArgument(_))
                    ));
                    assert!(matches!(
                        broadcast(&pg, &huge_f32, 1, async_op),
                        Err(FireError::InvalidArgument(_))
                    ));
                    let huge_outs = vec![huge_f32.clone(), huge_f32.clone()];
                    assert!(matches!(
                        all_gather(&pg, &huge_outs, &huge_f32, async_op),
                        Err(FireError::InvalidArgument(_))
                    ));
                    assert!(matches!(
                        all_gather_into_tensor(&pg, &double_f64, &huge_f64, async_op),
                        Err(FireError::InvalidArgument(_))
                    ));
                    assert!(matches!(
                        reduce_scatter_tensor(
                            &pg,
                            &half_f32,
                            &huge_f32,
                            DistReduceOp::Sum,
                            async_op
                        ),
                        Err(FireError::InvalidArgument(_))
                    ));
                }

                // Also trigger local shape mismatch errors before transport on rank 0 only.
                let bad_in = Tensor::zeros(&[3], DType::F32, Device::Cpu).unwrap();
                let bad_out = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
                assert!(matches!(
                    all_gather_into_tensor(&pg, &bad_out, &bad_in, false),
                    Err(FireError::ShapeMismatch(_))
                ));
                assert!(matches!(
                    reduce_scatter_tensor(&pg, &bad_out, &bad_in, DistReduceOp::Sum, false),
                    Err(FireError::ShapeMismatch(_))
                ));
            }

            // Subsequent valid collectives across BOTH ranks must succeed cleanly with zero deadlock.
            let t =
                Tensor::from_f32(&[r as f32 + 1.0, r as f32 + 10.0], &[2], Device::Cpu).unwrap();
            all_reduce(&pg, &t, DistReduceOp::Sum, false).unwrap();

            let b = Tensor::from_f32(&[r as f32 * 5.0; 2], &[2], Device::Cpu).unwrap();
            broadcast(&pg, &b, 1, false).unwrap();
            barrier(&pg).unwrap();

            (t.to_f32_vec().unwrap(), b.to_f32_vec().unwrap())
        });

        for (ar, bc) in res {
            assert_close_slice(&ar, &[3.0, 21.0], 1e-6);
            assert_close_slice(&bc, &[5.0, 5.0], 1e-6);
        }
    }

    #[test]
    fn tcp_large_all_reduce_avg_exact_on_narrow_ints_and_fp8_fp16() {
        // Regression test for [C3]: large (numel = 4096) TCP all_reduce(..., Avg) on narrow /
        // saturating dtypes must match exact InProc / star math without wrap-before-divide or
        // FP8/FP16 saturation.
        let n = 4096usize;
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let out = run_ranks(groups, move |pg| {
                // U8: 200 + 200 -> Avg = 200 (NOT wrapped (400 % 256) / 2 = 72).
                let u8_bytes = vec![200u8; n];
                let u8_t = Tensor::from_bytes(&u8_bytes, &[n], DType::U8, Device::Cpu).unwrap();
                all_reduce(&pg, &u8_t, DistReduceOp::Avg, false).unwrap();
                let u8_res = u8_t.to_bytes().unwrap();

                // I8: 100 + 100 -> Avg = 100 (NOT wrapped -56 / 2 = -28).
                let i8_bytes = vec![100u8; n];
                let i8_t = Tensor::from_bytes(&i8_bytes, &[n], DType::I8, Device::Cpu).unwrap();
                all_reduce(&pg, &i8_t, DistReduceOp::Avg, false).unwrap();
                let i8_res = i8_t.to_bytes().unwrap();

                // F8E4M3Fn: 300.0 (quantized to 288.0 in E4M3FN) + 300.0 -> 288.0 (NOT saturated 224.0).
                // Also test exact E4M3FN value 320.0 + 320.0 -> 320.0 (NOT 224.0).
                let mut f8e4_vals = vec![300.0f32; n];
                f8e4_vals[0] = 320.0;
                let f8e4_t = Tensor::from_f32(&f8e4_vals, &[n], Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F8E4M3Fn)
                    .unwrap();
                let f8e4_expected = f8e4_t.to_f32_vec().unwrap();
                all_reduce(&pg, &f8e4_t, DistReduceOp::Avg, false).unwrap();
                let f8e4_res = f8e4_t.to_f32_vec().unwrap();

                // F8E5M2: 40000.0 (quantized to 40960.0 in E5M2) + 40000.0 -> 40960.0 (NOT +Inf).
                let f8e5_t = Tensor::from_f32(&vec![40000.0f32; n], &[n], Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F8E5M2)
                    .unwrap();
                let f8e5_expected = f8e5_t.to_f32_vec().unwrap();
                all_reduce(&pg, &f8e5_t, DistReduceOp::Avg, false).unwrap();
                let f8e5_res = f8e5_t.to_f32_vec().unwrap();

                // F16: 40000.0 + 40000.0 -> 40000.0 (NOT +Inf).
                let f16_t = Tensor::from_f32(&vec![40000.0f32; n], &[n], Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap();
                let f16_expected = f16_t.to_f32_vec().unwrap();
                all_reduce(&pg, &f16_t, DistReduceOp::Avg, false).unwrap();
                let f16_res = f16_t.to_f32_vec().unwrap();

                // BF16: 2.0e38 + 2.0e38 -> 2.0e38 (f64 accumulator prevents f32 overflow to +Inf).
                let bf16_t = Tensor::from_f32(&vec![2.0e38f32; n], &[n], Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let bf16_expected = bf16_t.to_f32_vec().unwrap();
                all_reduce(&pg, &bf16_t, DistReduceOp::Avg, false).unwrap();
                let bf16_res = bf16_t.to_f32_vec().unwrap();

                (
                    u8_res,
                    i8_res,
                    (f8e4_res, f8e4_expected),
                    (f8e5_res, f8e5_expected),
                    (f16_res, f16_expected),
                    (bf16_res, bf16_expected),
                )
            });

            for (
                u8_res,
                i8_res,
                (f8e4_res, f8e4_exp),
                (f8e5_res, f8e5_exp),
                (f16_res, f16_exp),
                (bf16_res, bf16_exp),
            ) in out
            {
                assert!(
                    u8_res.iter().all(|&b| b == 200),
                    "U8 Avg must be 200, got {}",
                    u8_res[0]
                );
                assert!(
                    i8_res.iter().all(|&b| b as i8 == 100),
                    "I8 Avg must be 100, got {}",
                    i8_res[0] as i8
                );
                assert_eq!(
                    f8e4_res[0], 320.0,
                    "F8E4M3Fn 320.0 Avg must be 320.0, not 224.0"
                );
                assert_eq!(
                    f8e4_res, f8e4_exp,
                    "F8E4M3Fn Avg must match exact input, not saturate to 224.0"
                );
                assert!(
                    f8e5_res[0].is_finite(),
                    "F8E5M2 40000.0 Avg must be finite, not +Inf"
                );
                assert_eq!(f8e5_res, f8e5_exp);
                assert!(
                    f16_res[0].is_finite(),
                    "F16 40000.0 Avg must be finite, not +Inf"
                );
                assert_eq!(f16_res, f16_exp);
                assert!(
                    bf16_res[0].is_finite(),
                    "BF16 2e38 Avg must be finite, not +Inf"
                );
                assert_eq!(bf16_res, bf16_exp);
            }
        }
    }

    #[test]
    fn tcp_p2p_and_ring_all_reduce_demultiplex_cleanly() {
        // Regression test for [M1]: rank 0 sends a P2P frame to rank 1, BOTH ranks execute a
        // 4096-element TCP ring all_reduce BEFORE rank 1 calls recv, and THEN rank 1 calls recv
        // and receives the exact P2P payload cleanly.
        let groups = make_groups(DistBackend::Tcp, 2);
        let n = 4096usize;
        let expected_p2p = vec![11.25f32, -22.5, 33.75, 44.0, -55.5, 66.25];
        let p2p_send_data = expected_p2p.clone();

        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            if r == 0 {
                let p2p_t = Tensor::from_f32(&p2p_send_data, &[2, 3], Device::Cpu).unwrap();
                send(&pg, &p2p_t, 1).unwrap();
            }

            // Both ranks run a 4096-element F32 TCP ring all_reduce BEFORE rank 1 calls recv!
            let ring_vals: Vec<f32> = (0..n).map(|i| (i % 64) as f32 + (r as f32 + 1.0)).collect();
            let ring_t = Tensor::from_f32(&ring_vals, &[n], Device::Cpu).unwrap();
            all_reduce(&pg, &ring_t, DistReduceOp::Sum, false).unwrap();

            let received = if r == 1 {
                let dst = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).unwrap();
                recv(&pg, &dst, 0).unwrap();
                dst.to_f32_vec().unwrap()
            } else {
                Vec::new()
            };

            barrier(&pg).unwrap();
            (ring_t.to_f32_vec().unwrap(), received)
        });

        let expected_ring: Vec<f32> = (0..n).map(|i| 2.0 * (i % 64) as f32 + 3.0).collect();
        assert_close_slice(&res[0].0, &expected_ring, 1e-4);
        assert_close_slice(&res[1].0, &expected_ring, 1e-4);
        assert_close_slice(&res[1].1, &expected_p2p, 1e-6);
    }

    #[test]
    fn barrier_async_inproc_and_tcp() {
        // Single-rank fast path completes immediately.
        let solo = make_groups(DistBackend::InProc, 1);
        let solo_w = barrier_async(&solo[0]).unwrap();
        assert!(solo_w.is_completed());
        solo_w.wait().unwrap();

        // 2-rank async barrier pipelined with async all_reduce across both InProc and Tcp.
        for backend in [DistBackend::InProc, DistBackend::Tcp] {
            let groups = make_groups(backend, 2);
            let res = run_ranks(groups, |pg| {
                let r = pg.rank() as f32;
                let wb1 = barrier_async(&pg).unwrap();
                let t = Tensor::from_f32(&[r + 1.0, r + 3.0], &[2], Device::Cpu).unwrap();
                let war = all_reduce(&pg, &t, DistReduceOp::Sum, true).unwrap();
                let wb2 = barrier_async(&pg).unwrap();

                wb1.wait().unwrap();
                assert!(wb1.is_completed());
                wb1.wait().unwrap(); // idempotent
                war.wait().unwrap();
                wb2.wait().unwrap();
                assert!(war.is_completed() && wb2.is_completed());
                t.to_f32_vec().unwrap()
            });

            for vals in res {
                assert_close_slice(&vals, &[3.0, 7.0], 1e-5);
            }
        }
    }
}
