use std::collections::BTreeMap;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::thread;

use fire_nn::{load_safetensors, BatchNorm2d, Linear, Module};
use fire_tensor::ops::losses_ext::{mse_loss, LossReduction};
use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::ddp::DistributedDataParallel;
use crate::group::{DistBackend, ProcessGroup};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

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
    assert_eq!(actual.len(), expected.len(), "slice length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "idx {i}: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

fn deterministic_weight(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
    let numel: usize = shape.iter().product();
    let vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
        .collect();
    Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
}

struct LinearReluStage {
    linear: Linear,
}

impl Module for LinearReluStage {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.linear.forward(x)?.relu()
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear.named_parameters()
    }
}

fn split_dim0(t: &Tensor, num_chunks: usize) -> Vec<Tensor> {
    let b = t.dims()[0];
    let mb = b / num_chunks;
    (0..num_chunks)
        .map(|i| {
            t.narrow(0, i * mb, mb)
                .expect("narrow")
                .clone_tensor()
                .expect("clone microbatch")
        })
        .collect()
}

#[test]
fn pipeline_stage_validation_errors() {
    let groups = ProcessGroup::init_inproc(2).expect("init_inproc");
    let lin = Linear::new(4, 4, true, 1, Device::Cpu).expect("linear");

    assert!(matches!(
        PipelineStage::new(0, 0, lin.clone(), Arc::clone(&groups[0])),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        PipelineStage::new(2, 2, lin.clone(), Arc::clone(&groups[0])),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        PipelineStage::new(0, 3, lin.clone(), Arc::clone(&groups[0])),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        PipelineStage::new(1, 2, lin.clone(), Arc::clone(&groups[0])),
        Err(FireError::InvalidArgument(_))
    ));

    let stage = PipelineStage::new(0, 2, lin, Arc::clone(&groups[0])).expect("valid stage");
    assert_eq!(stage.stage_index(), 0);
    assert_eq!(stage.num_stages(), 2);
    assert!(stage.is_first());
    assert!(!stage.is_last());
    assert!(matches!(
        ScheduleGPipe::new(0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Schedule1F1B::new(0),
        Err(FireError::InvalidArgument(_))
    ));
}

#[test]
fn pipeline_2stage_gpipe_and_1f1b_match_single_device_inproc_and_tcp() {
    let x = Tensor::deterministic_sin(&[8, 4], 910.0, 0.9, Device::Cpu).expect("x");
    let y = Tensor::deterministic_sin(&[8, 3], 911.0, 0.7, Device::Cpu).expect("y");
    let w0_init = Tensor::deterministic_sin(&[6, 4], 912.0, 0.5, Device::Cpu).expect("w0");
    let b0_init = Tensor::deterministic_sin(&[6], 913.0, 0.2, Device::Cpu).expect("b0");
    let w1_init = Tensor::deterministic_sin(&[3, 6], 914.0, 0.5, Device::Cpu).expect("w1");
    let b1_init = Tensor::deterministic_sin(&[3], 915.0, 0.2, Device::Cpu).expect("b1");

    // Single-device full-batch reference: Linear0 -> ReLU -> Linear1 -> MSE(mean).
    let w0_ref = w0_init.clone_tensor().expect("c").with_requires_grad(true);
    let b0_ref = b0_init.clone_tensor().expect("c").with_requires_grad(true);
    let w1_ref = w1_init.clone_tensor().expect("c").with_requires_grad(true);
    let b1_ref = b1_init.clone_tensor().expect("c").with_requires_grad(true);
    let l0_ref = Linear::from_tensors(w0_ref.clone(), Some(b0_ref.clone())).expect("l0");
    let l1_ref = Linear::from_tensors(w1_ref.clone(), Some(b1_ref.clone())).expect("l1");
    let pred_ref = l1_ref
        .forward(&l0_ref.forward(&x).expect("f0").relu().expect("relu"))
        .expect("f1");
    let loss_ref = mse_loss(&pred_ref, &y, LossReduction::Mean).expect("mse");
    loss_ref.backward().expect("bwd");

    let ref_loss = loss_ref.item_f32().expect("loss");
    let ref_pred = pred_ref.to_f32_vec().expect("pred");
    let ref_gw0 = w0_ref.grad().expect("gw0").to_f32_vec().expect("v");
    let ref_gb0 = b0_ref.grad().expect("gb0").to_f32_vec().expect("v");
    let ref_gw1 = w1_ref.grad().expect("gw1").to_f32_vec().expect("v");
    let ref_gb1 = b1_ref.grad().expect("gb1").to_f32_vec().expect("v");

    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        for use_1f1b in [false, true] {
            for num_mb in [1usize, 2, 4] {
                let groups = make_groups(backend, 2);
                let x_mbs = Arc::new(split_dim0(&x, num_mb));
                let y_mbs = Arc::new(split_dim0(&y, num_mb));
                let w0_c = w0_init.clone_tensor().expect("c");
                let b0_c = b0_init.clone_tensor().expect("c");
                let w1_c = w1_init.clone_tensor().expect("c");
                let b1_c = b1_init.clone_tensor().expect("c");
                let mb_batch = 8 / num_mb;

                let results = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    if r == 0 {
                        let w0 = w0_c.clone_tensor().expect("c").with_requires_grad(true);
                        let b0 = b0_c.clone_tensor().expect("c").with_requires_grad(true);
                        let mod0 = LinearReluStage {
                            linear: Linear::from_tensors(w0.clone(), Some(b0.clone())).expect("l0"),
                        };
                        let stage = PipelineStage::new(0, 2, mod0, pg).expect("s0");
                        let out = if use_1f1b {
                            Schedule1F1B::new(num_mb)
                                .expect("sched")
                                .step(
                                    &stage,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    &[mb_batch, 4],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("1f1b s0")
                        } else {
                            ScheduleGPipe::new(num_mb)
                                .expect("sched")
                                .step(
                                    &stage,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    &[mb_batch, 4],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("gpipe s0")
                        };
                        assert!(out.loss.is_none());
                        assert!(out.microbatch_outputs.is_empty());
                        (
                            None,
                            Vec::new(),
                            w0.grad().expect("gw0").to_f32_vec().expect("v"),
                            b0.grad().expect("gb0").to_f32_vec().expect("v"),
                        )
                    } else {
                        let w1 = w1_c.clone_tensor().expect("c").with_requires_grad(true);
                        let b1 = b1_c.clone_tensor().expect("c").with_requires_grad(true);
                        let mod1 = Linear::from_tensors(w1.clone(), Some(b1.clone())).expect("l1");
                        let stage = PipelineStage::new(1, 2, mod1, pg).expect("s1");
                        let out = if use_1f1b {
                            Schedule1F1B::new(num_mb)
                                .expect("sched")
                                .step(
                                    &stage,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    &[mb_batch, 6],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("1f1b s1")
                        } else {
                            ScheduleGPipe::new(num_mb)
                                .expect("sched")
                                .step(
                                    &stage,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    &[mb_batch, 6],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("gpipe s1")
                        };
                        let refs: Vec<&Tensor> = out.microbatch_outputs.iter().collect();
                        let full_pred = Tensor::cat(&refs, 0)
                            .expect("cat preds")
                            .to_f32_vec()
                            .expect("v");
                        (
                            out.loss,
                            full_pred,
                            w1.grad().expect("gw1").to_f32_vec().expect("v"),
                            b1.grad().expect("gb1").to_f32_vec().expect("v"),
                        )
                    }
                });

                let loss_got = results[1].0.expect("last stage loss");
                assert!(
                    (loss_got - ref_loss).abs() <= 1e-5,
                    "backend={backend:?} 1f1b={use_1f1b} mb={num_mb}: loss {loss_got} != {ref_loss}"
                );
                assert_close(&results[1].1, &ref_pred, 1e-5);
                assert_close(&results[0].2, &ref_gw0, 1e-5);
                assert_close(&results[0].3, &ref_gb0, 1e-5);
                assert_close(&results[1].2, &ref_gw1, 1e-5);
                assert_close(&results[1].3, &ref_gb1, 1e-5);
            }
        }
    }
}

#[test]
fn pipeline_3stage_gpipe_and_1f1b_match_single_device_inproc_and_tcp() {
    let x = Tensor::deterministic_sin(&[12, 4], 920.0, 0.8, Device::Cpu).expect("x");
    let y = Tensor::deterministic_sin(&[12, 3], 921.0, 0.6, Device::Cpu).expect("y");
    let w0_i = Tensor::deterministic_sin(&[6, 4], 922.0, 0.4, Device::Cpu).expect("w0");
    let b0_i = Tensor::deterministic_sin(&[6], 923.0, 0.1, Device::Cpu).expect("b0");
    let w1_i = Tensor::deterministic_sin(&[5, 6], 924.0, 0.4, Device::Cpu).expect("w1");
    let b1_i = Tensor::deterministic_sin(&[5], 925.0, 0.1, Device::Cpu).expect("b1");
    let w2_i = Tensor::deterministic_sin(&[3, 5], 926.0, 0.4, Device::Cpu).expect("w2");
    let b2_i = Tensor::deterministic_sin(&[3], 927.0, 0.1, Device::Cpu).expect("b2");

    // Single-device 3-stage reference.
    let w0_r = w0_i.clone_tensor().expect("c").with_requires_grad(true);
    let b0_r = b0_i.clone_tensor().expect("c").with_requires_grad(true);
    let w1_r = w1_i.clone_tensor().expect("c").with_requires_grad(true);
    let b1_r = b1_i.clone_tensor().expect("c").with_requires_grad(true);
    let w2_r = w2_i.clone_tensor().expect("c").with_requires_grad(true);
    let b2_r = b2_i.clone_tensor().expect("c").with_requires_grad(true);
    let h0 = Linear::from_tensors(w0_r.clone(), Some(b0_r.clone()))
        .expect("l0")
        .forward(&x)
        .expect("f0")
        .relu()
        .expect("r0");
    let h1 = Linear::from_tensors(w1_r.clone(), Some(b1_r.clone()))
        .expect("l1")
        .forward(&h0)
        .expect("f1")
        .relu()
        .expect("r1");
    let pred = Linear::from_tensors(w2_r.clone(), Some(b2_r.clone()))
        .expect("l2")
        .forward(&h1)
        .expect("f2");
    let loss_ref = mse_loss(&pred, &y, LossReduction::Mean).expect("mse");
    loss_ref.backward().expect("bwd");

    let ref_loss = loss_ref.item_f32().expect("loss");
    let ref_gw0 = w0_r.grad().expect("gw0").to_f32_vec().expect("v");
    let ref_gw1 = w1_r.grad().expect("gw1").to_f32_vec().expect("v");
    let ref_gw2 = w2_r.grad().expect("gw2").to_f32_vec().expect("v");

    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        // Test M < S (M=2), M == S (M=3), and M > S (M=6) across both GPipe and 1F1B!
        for num_mb in [2usize, 3, 6] {
            for use_1f1b in [false, true] {
                let groups = make_groups(backend, 3);
                let x_mbs = Arc::new(split_dim0(&x, num_mb));
                let y_mbs = Arc::new(split_dim0(&y, num_mb));
                let w0_c = w0_i.clone_tensor().expect("c");
                let b0_c = b0_i.clone_tensor().expect("c");
                let w1_c = w1_i.clone_tensor().expect("c");
                let b1_c = b1_i.clone_tensor().expect("c");
                let w2_c = w2_i.clone_tensor().expect("c");
                let b2_c = b2_i.clone_tensor().expect("c");
                let mb_batch = 12 / num_mb;

                let res = run_ranks(groups, move |pg| {
                    let r = pg.rank();
                    match r {
                        0 => {
                            let w0 = w0_c.clone_tensor().expect("c").with_requires_grad(true);
                            let b0 = b0_c.clone_tensor().expect("c").with_requires_grad(true);
                            let st = PipelineStage::new(
                                0,
                                3,
                                LinearReluStage {
                                    linear: Linear::from_tensors(w0.clone(), Some(b0)).expect("l0"),
                                },
                                pg,
                            )
                            .expect("s0");
                            let out = if use_1f1b {
                                run_1f1b_step(
                                    &st,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    num_mb,
                                    &[mb_batch, 4],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("1f1b")
                            } else {
                                run_gpipe_step(
                                    &st,
                                    Some(x_mbs.as_slice()),
                                    None,
                                    num_mb,
                                    &[mb_batch, 4],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("gpipe")
                            };
                            (out.loss, w0.grad().expect("gw0").to_f32_vec().expect("v"))
                        }
                        1 => {
                            let w1 = w1_c.clone_tensor().expect("c").with_requires_grad(true);
                            let b1 = b1_c.clone_tensor().expect("c").with_requires_grad(true);
                            let st = PipelineStage::new(
                                1,
                                3,
                                LinearReluStage {
                                    linear: Linear::from_tensors(w1.clone(), Some(b1)).expect("l1"),
                                },
                                pg,
                            )
                            .expect("s1");
                            let out = if use_1f1b {
                                run_1f1b_step(
                                    &st,
                                    None,
                                    None,
                                    num_mb,
                                    &[mb_batch, 6],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("1f1b")
                            } else {
                                run_gpipe_step(
                                    &st,
                                    None,
                                    None,
                                    num_mb,
                                    &[mb_batch, 6],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("gpipe")
                            };
                            (out.loss, w1.grad().expect("gw1").to_f32_vec().expect("v"))
                        }
                        2 => {
                            let w2 = w2_c.clone_tensor().expect("c").with_requires_grad(true);
                            let b2 = b2_c.clone_tensor().expect("c").with_requires_grad(true);
                            let st = PipelineStage::new(
                                2,
                                3,
                                Linear::from_tensors(w2.clone(), Some(b2)).expect("l2"),
                                pg,
                            )
                            .expect("s2");
                            let out = if use_1f1b {
                                run_1f1b_step(
                                    &st,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    num_mb,
                                    &[mb_batch, 5],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("1f1b")
                            } else {
                                run_gpipe_step(
                                    &st,
                                    None,
                                    Some(y_mbs.as_slice()),
                                    num_mb,
                                    &[mb_batch, 5],
                                    DType::F32,
                                    Device::Cpu,
                                    |p, t| mse_loss(p, t, LossReduction::Mean),
                                )
                                .expect("gpipe")
                            };
                            (out.loss, w2.grad().expect("gw2").to_f32_vec().expect("v"))
                        }
                        _ => unreachable!(),
                    }
                });

                let loss_got = res[2].0.expect("loss");
                assert!(
                    (loss_got - ref_loss).abs() <= 1e-5,
                    "3-stage backend={backend:?} 1f1b={use_1f1b} mb={num_mb}: {loss_got} != {ref_loss}"
                );
                assert_close(&res[0].1, &ref_gw0, 1e-5);
                assert_close(&res[1].1, &ref_gw1, 1e-5);
                assert_close(&res[2].1, &ref_gw2, 1e-5);
            }
        }
    }
}

#[test]
fn sync_batch_norm_2ranks_matches_full_batch_norm2d_fwd_bwd_and_running_stats() {
    let x0 = Tensor::deterministic_sin(&[2, 3, 4, 3], 930.0, 1.2, Device::Cpu).expect("x0");
    let x1 = Tensor::deterministic_sin(&[3, 3, 4, 3], 931.0, 1.5, Device::Cpu).expect("x1");
    let w_init = Tensor::deterministic_sin(&[3], 932.0, 0.8, Device::Cpu).expect("w");
    let b_init = Tensor::deterministic_sin(&[3], 933.0, 0.3, Device::Cpu).expect("b");
    let eps = 1e-5_f32;
    let momentum = 0.1_f32;

    // Reference full-batch BatchNorm2d over cat([x0, x1], dim=0) with unequal per-rank N (2 + 3 = 5).
    let x_full = Tensor::cat(&[&x0, &x1], 0)
        .expect("cat")
        .with_requires_grad(true);
    let w_ref = w_init.clone_tensor().expect("c").with_requires_grad(true);
    let b_ref = b_init.clone_tensor().expect("c").with_requires_grad(true);
    let rm_ref = Tensor::zeros(&[3], DType::F32, Device::Cpu).expect("rm");
    let rv_ref = Tensor::ones(&[3], DType::F32, Device::Cpu).expect("rv");
    let mut bn_ref = BatchNorm2d::from_parts(
        w_ref.clone(),
        b_ref.clone(),
        rm_ref.clone(),
        rv_ref.clone(),
        eps,
        momentum,
        true,
    )
    .expect("bn_ref");

    let out_ref = bn_ref.forward(&x_full).expect("ref fwd");
    let loss_w = deterministic_weight(out_ref.dims(), DType::F32, Device::Cpu).expect("lw");
    out_ref
        .mul(&loss_w)
        .expect("mul")
        .sum_dims(&[], false)
        .expect("sum")
        .backward()
        .expect("bwd");

    let ref_out = out_ref.to_f32_vec().expect("v");
    let ref_gx = x_full.grad().expect("gx").to_f32_vec().expect("v");
    let ref_gw = w_ref.grad().expect("gw").to_f32_vec().expect("v");
    let ref_gb = b_ref.grad().expect("gb").to_f32_vec().expect("v");
    let ref_rm = bn_ref.running_mean.to_f32_vec().expect("rm");
    let ref_rv = bn_ref.running_var.to_f32_vec().expect("rv");

    // Also check eval mode output after one training update.
    bn_ref.eval();
    let eval_ref_0 = bn_ref.forward(&x0).expect("eval0").to_f32_vec().expect("v");

    let lw0 = loss_w
        .narrow(0, 0, 2)
        .expect("lw0")
        .clone_tensor()
        .expect("c");
    let lw1 = loss_w
        .narrow(0, 2, 3)
        .expect("lw1")
        .clone_tensor()
        .expect("c");

    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        let groups = make_groups(backend, 2);
        let xs = Arc::new(vec![
            x0.clone_tensor().expect("c"),
            x1.clone_tensor().expect("c"),
        ]);
        let lws = Arc::new(vec![
            lw0.clone_tensor().expect("c"),
            lw1.clone_tensor().expect("c"),
        ]);
        let w_c = w_init.clone_tensor().expect("c");
        let b_c = b_init.clone_tensor().expect("c");

        let rank_res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let x_r = xs[r].clone_tensor().expect("c").with_requires_grad(true);
            let w_r = w_c.clone_tensor().expect("c").with_requires_grad(true);
            let b_r = b_c.clone_tensor().expect("c").with_requires_grad(true);
            let rm_r = Tensor::zeros(&[3], DType::F32, Device::Cpu).expect("rm");
            let rv_r = Tensor::ones(&[3], DType::F32, Device::Cpu).expect("rv");

            let mut sbn = SyncBatchNorm::from_tensors(
                Some(w_r.clone()),
                Some(b_r.clone()),
                Some(rm_r),
                Some(rv_r),
                eps,
                momentum,
                pg,
            )
            .expect("sbn");

            let out_r = sbn.forward(&x_r).expect("sbn fwd");
            assert_eq!(sbn.num_batches_tracked(), 1);
            out_r
                .mul(&lws[r])
                .expect("mul")
                .sum_dims(&[], false)
                .expect("sum")
                .backward()
                .expect("sbn bwd");

            // Eval mode on rank 0 without collective.
            sbn.eval();
            let eval_out = sbn
                .forward(&xs[r])
                .expect("eval fwd")
                .to_f32_vec()
                .expect("v");

            (
                out_r.to_f32_vec().expect("v"),
                x_r.grad().expect("gx").to_f32_vec().expect("v"),
                w_r.grad().expect("gw").to_f32_vec().expect("v"),
                b_r.grad().expect("gb").to_f32_vec().expect("v"),
                sbn.running_mean().expect("rm").to_f32_vec().expect("v"),
                sbn.running_var().expect("rv").to_f32_vec().expect("v"),
                eval_out,
            )
        });

        let mut full_out_got = rank_res[0].0.clone();
        full_out_got.extend_from_slice(&rank_res[1].0);
        let mut full_gx_got = rank_res[0].1.clone();
        full_gx_got.extend_from_slice(&rank_res[1].1);
        let sum_gw: Vec<f32> = rank_res[0]
            .2
            .iter()
            .zip(&rank_res[1].2)
            .map(|(a, b)| a + b)
            .collect();
        let sum_gb: Vec<f32> = rank_res[0]
            .3
            .iter()
            .zip(&rank_res[1].3)
            .map(|(a, b)| a + b)
            .collect();

        assert_close(&full_out_got, &ref_out, 1e-5);
        assert_close(&full_gx_got, &ref_gx, 1e-5);
        assert_close(&sum_gw, &ref_gw, 1e-5);
        assert_close(&sum_gb, &ref_gb, 1e-5);
        assert_close(&rank_res[0].4, &ref_rm, 1e-5);
        assert_close(&rank_res[1].4, &ref_rm, 1e-5);
        assert_close(&rank_res[0].5, &ref_rv, 1e-5);
        assert_close(&rank_res[1].5, &ref_rv, 1e-5);
        assert_close(&rank_res[0].6, &eval_ref_0, 1e-5);
    }
}

#[test]
fn sync_batch_norm_ddp_integration_and_2d_3d_5d_shapes_and_f64_gradcheck() -> FireResult<()> {
    // 1. Verify SyncBatchNorm wrapped inside DistributedDataParallel matches global BatchNorm2d.
    let x0 = Tensor::deterministic_sin(&[2, 3, 2, 2], 940.0, 1.0, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 3, 2, 2], 941.0, 1.0, Device::Cpu)?;
    let x_all = Tensor::cat(&[&x0, &x1], 0)?;

    let ref_bn = BatchNorm2d::new(3, 1e-5, 0.1, Device::Cpu)?;
    let ref_out = ref_bn.forward(&x_all)?;
    let ref_loss = ref_out.mul(&ref_out)?.mean_dims(&[], false)?;
    ref_loss.backward()?;
    let ref_gw = ref_bn.weight.grad().expect("gw").to_f32_vec()?;
    let ref_gb = ref_bn.bias.grad().expect("gb").to_f32_vec()?;

    let groups = ProcessGroup::init_inproc(2)?;
    let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
    let ddp_res = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let sbn = SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)
            .expect("sbn");
        let ddp = DistributedDataParallel::new(sbn, pg).expect("ddp");
        let out = ddp.forward(&xs[r]).expect("fwd");
        let loss = out
            .mul(&out)
            .expect("sq")
            .mean_dims(&[], false)
            .expect("mean");
        loss.backward().expect("bwd");
        ddp.sync_gradients().expect("sync");
        (
            ddp.module()
                .weight()
                .expect("w")
                .grad()
                .expect("gw")
                .to_f32_vec()
                .expect("v"),
            ddp.module()
                .bias()
                .expect("b")
                .grad()
                .expect("gb")
                .to_f32_vec()
                .expect("v"),
        )
    });
    assert_close(&ddp_res[0].0, &ref_gw, 1e-5);
    assert_close(&ddp_res[1].0, &ref_gw, 1e-5);
    assert_close(&ddp_res[0].1, &ref_gb, 1e-5);
    assert_close(&ddp_res[1].1, &ref_gb, 1e-5);

    // 2. Verify 2D, 3D, and 5D inputs with affine=false and track_running_stats=false.
    for shape in [&[2usize, 4][..], &[2, 4, 3][..], &[2, 4, 2, 2, 2][..]] {
        let groups = ProcessGroup::init_inproc(2)?;
        let sh = shape.to_vec();
        let outs = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let x = Tensor::deterministic_sin(&sh, 950.0 + r as f64, 1.0, Device::Cpu)
                .expect("x")
                .with_requires_grad(true);
            let sbn = SyncBatchNorm::new(4, 1e-5, 0.1, false, false, pg, Device::Cpu).expect("sbn");
            let y = sbn.forward(&x).expect("fwd");
            assert_eq!(y.dims(), sh.as_slice());
            y.mul(&y)
                .expect("sq")
                .sum_dims(&[], false)
                .expect("sum")
                .backward()
                .expect("bwd");
            assert!(x.grad().is_some());
            y.dims().to_vec()
        });
        assert_eq!(outs[0], shape);
        assert_eq!(outs[1], shape);
    }

    // 3. F64 analytical vs finite-difference gradcheck on single rank.
    let pg_single = ProcessGroup::init_inproc(1)?.remove(0);
    let x64 = Tensor::deterministic_sin(&[2, 3, 2, 2], 960.0, 0.7, Device::Cpu)?
        .to_dtype(DType::F64)?
        .with_requires_grad(true);
    let w64 = Tensor::deterministic_sin(&[3], 961.0, 0.5, Device::Cpu)?
        .to_dtype(DType::F64)?
        .with_requires_grad(true);
    let b64 = Tensor::deterministic_sin(&[3], 962.0, 0.3, Device::Cpu)?
        .to_dtype(DType::F64)?
        .with_requires_grad(true);
    let rm64 = Tensor::zeros(&[3], DType::F64, Device::Cpu)?;
    let rv64 = Tensor::ones(&[3], DType::F64, Device::Cpu)?;
    gradcheck(
        |ins| {
            let sbn = SyncBatchNorm::from_tensors(
                Some(ins[1].clone()),
                Some(ins[2].clone()),
                Some(rm64.clone_tensor()?),
                Some(rv64.clone_tensor()?),
                1e-5,
                0.1,
                Arc::clone(&pg_single),
            )?;
            sbn.forward(&ins[0])
        },
        &[&x64, &w64, &b64],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn sharded_checkpoint_save_load_and_consolidate_roundtrip() -> FireResult<()> {
    let dir = std::env::temp_dir().join(format!(
        "fire_sharded_ckpt_test_{}_{}",
        std::process::id(),
        TEST_DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed)
    ));
    let consolidated_path = dir.join("consolidated.safetensors");
    let _ = fs::remove_dir_all(&dir);

    let w1_full = Tensor::deterministic_sin(&[6, 4], 970.0, 1.0, Device::Cpu)?;
    let w2_full = Tensor::deterministic_sin(&[4, 3], 971.0, 0.8, Device::Cpu)?;
    let extra_r0 = Tensor::from_f64(&[1.25, -2.5, 3.75], &[3], Device::Cpu)?;
    let extra_r1 = Tensor::from_i32(&[7, -11, 42, 0], &[2, 2], Device::Cpu)?;

    let w1_r0 = w1_full.narrow(0, 0, 3)?.clone_tensor()?;
    let w1_r1 = w1_full.narrow(0, 3, 3)?.clone_tensor()?;
    let w2_r0 = w2_full.narrow(0, 0, 2)?.clone_tensor()?;
    let w2_r1 = w2_full.narrow(0, 2, 2)?.clone_tensor()?;

    let groups = ProcessGroup::init_inproc(2)?;
    let dir_arc = Arc::new(dir.clone());
    let rank_maps = Arc::new(vec![
        {
            let mut m = BTreeMap::new();
            m.insert("layer1.weight".to_string(), w1_r0.clone_tensor()?);
            m.insert("layer2.weight".to_string(), w2_r0.clone_tensor()?);
            m.insert("rank0_only/meta\"key".to_string(), extra_r0.clone_tensor()?);
            m
        },
        {
            let mut m = BTreeMap::new();
            m.insert("layer1.weight".to_string(), w1_r1.clone_tensor()?);
            m.insert("layer2.weight".to_string(), w2_r1.clone_tensor()?);
            m.insert("rank1_only".to_string(), extra_r1.clone_tensor()?);
            m
        },
    ]);

    let saved_and_reloaded = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let shard_path = save_sharded_checkpoint(&dir_arc, &pg, &rank_maps[r]).expect("save");
        assert!(shard_path.exists());
        let loaded = load_sharded_checkpoint(&dir_arc, &pg, Device::Cpu).expect("load");
        (shard_path, loaded)
    });

    // Verify per-rank reload is bit-exact.
    assert_eq!(
        saved_and_reloaded[0].1["layer1.weight"].to_bytes()?,
        w1_r0.to_bytes()?
    );
    assert_eq!(
        saved_and_reloaded[1].1["layer1.weight"].to_bytes()?,
        w1_r1.to_bytes()?
    );
    assert_eq!(
        saved_and_reloaded[0].1["rank0_only/meta\"key"].to_bytes()?,
        extra_r0.to_bytes()?
    );
    assert_eq!(
        saved_and_reloaded[1].1["rank1_only"].to_bytes()?,
        extra_r1.to_bytes()?
    );

    // Verify index metadata.
    let meta = read_sharded_checkpoint_metadata(&dir)?;
    assert_eq!(meta.world_size, 2);
    assert_eq!(meta.tensor_shard_map["layer1.weight"], vec![0, 1]);
    assert_eq!(meta.tensor_shard_map["layer2.weight"], vec![0, 1]);
    assert_eq!(meta.tensor_shard_map["rank0_only/meta\"key"], vec![0]);
    assert_eq!(meta.tensor_shard_map["rank1_only"], vec![1]);

    // Verify world-size mismatch rejected on load.
    let wrong_pg = ProcessGroup::init_inproc(3)?.remove(0);
    assert!(matches!(
        load_sharded_checkpoint(&dir, &wrong_pg, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));

    // Consolidate shards into a single Safetensors file and verify bit-exact match.
    let merged = consolidate_sharded_checkpoint(&dir, &consolidated_path, Device::Cpu)?;
    assert!(consolidated_path.exists());
    assert_eq!(merged["layer1.weight"].dims(), w1_full.dims());
    assert_eq!(merged["layer1.weight"].to_bytes()?, w1_full.to_bytes()?);
    assert_eq!(merged["layer2.weight"].dims(), w2_full.dims());
    assert_eq!(merged["layer2.weight"].to_bytes()?, w2_full.to_bytes()?);
    assert_eq!(
        merged["rank0_only/meta\"key"].to_bytes()?,
        extra_r0.to_bytes()?
    );
    assert_eq!(merged["rank1_only"].to_bytes()?, extra_r1.to_bytes()?);

    // Reload the consolidated file from disk directly via fire_nn::load_safetensors.
    let reloaded_file = load_safetensors(&consolidated_path, Device::Cpu)?;
    assert_eq!(
        reloaded_file["layer1.weight"].to_bytes()?,
        w1_full.to_bytes()?
    );
    assert_eq!(
        reloaded_file["layer2.weight"].to_bytes()?,
        w2_full.to_bytes()?
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn sync_batch_norm_num_batches_tracked_i64_buffer_state_dict_and_to_device_dtype() -> FireResult<()>
{
    let pg = ProcessGroup::init_inproc(1)?.remove(0);
    let mut sbn = SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)?;

    // Buffer is present as 0-D I64 tensor in named_buffers() and state_dict().
    let bufs: BTreeMap<String, Tensor> = sbn.named_buffers().into_iter().collect();
    let nbt = bufs
        .get("num_batches_tracked")
        .expect("num_batches_tracked buffer");
    assert_eq!(nbt.dims(), &[] as &[usize]);
    assert_eq!(nbt.dtype(), DType::I64);
    assert_eq!(nbt.item_i64()?, 0);
    assert_eq!(sbn.num_batches_tracked(), 0);
    assert!(sbn.state_dict().contains_key("num_batches_tracked"));

    // Training forward increments in-place; eval forward does not.
    let x = Tensor::deterministic_sin(&[2, 3, 2, 2], 980.0, 1.0, Device::Cpu)?;
    let _ = sbn.forward(&x)?;
    let _ = sbn.forward(&x)?;
    assert_eq!(sbn.num_batches_tracked(), 2);
    assert_eq!(sbn.state_dict()["num_batches_tracked"].item_i64()?, 2);

    sbn.eval();
    let _ = sbn.forward(&x)?;
    assert_eq!(sbn.num_batches_tracked(), 2);

    // State dict round-trip restores num_batches_tracked.
    let sd = sbn.state_dict();
    let mut sbn_dst = SyncBatchNorm::new(3, 1e-5, 0.1, true, true, Arc::clone(&pg), Device::Cpu)?;
    sbn_dst.load_state_dict(&sd, true)?;
    assert_eq!(sbn_dst.num_batches_tracked(), 2);

    // to_device_dtype casts float params/stats while keeping num_batches_tracked as I64.
    sbn_dst.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(sbn_dst.weight().expect("w").dtype(), DType::F64);
    assert_eq!(sbn_dst.running_mean().expect("rm").dtype(), DType::F64);
    assert_eq!(
        sbn_dst.state_dict()["num_batches_tracked"].dtype(),
        DType::I64
    );
    assert_eq!(sbn_dst.num_batches_tracked(), 2);

    sbn_dst.to_device_dtype(Some(Device::Meta), None)?;
    assert_eq!(
        sbn_dst.state_dict()["num_batches_tracked"].device(),
        Device::Meta
    );
    assert_eq!(
        sbn_dst.state_dict()["num_batches_tracked"].dtype(),
        DType::I64
    );
    assert_eq!(sbn_dst.num_batches_tracked(), 0);

    // When track_running_stats is false, num_batches_tracked is absent and returns 0.
    let sbn_no_stats = SyncBatchNorm::new(3, 1e-5, 0.1, false, false, pg, Device::Cpu)?;
    assert!(sbn_no_stats.named_buffers().is_empty());
    assert_eq!(sbn_no_stats.num_batches_tracked(), 0);
    Ok(())
}
