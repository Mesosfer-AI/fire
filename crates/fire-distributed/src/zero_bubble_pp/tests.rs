use std::collections::HashSet;
use std::sync::Arc;
use std::thread;

use fire_nn::{Linear, Module};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::group::{DistBackend, ProcessGroup};
use crate::pipeline_ckpt::PipelineStage;

fn mse_mean(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
    let diff = pred.sub(target)?;
    diff.mul(&diff)?.mean_dims(&[], false)
}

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

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={} (tol={tol})",
            (a - e).abs()
        );
    }
}

fn split_dim0(t: &Tensor, num_chunks: usize) -> Vec<Tensor> {
    let total = t.dims()[0];
    assert_eq!(total % num_chunks, 0);
    let chunk = total / num_chunks;
    (0..num_chunks)
        .map(|i| {
            t.narrow(0, i * chunk, chunk)
                .expect("narrow")
                .clone_tensor()
                .expect("clone")
        })
        .collect()
}

struct MlpLayer {
    linear: Linear,
    apply_relu: bool,
}

impl MlpLayer {
    fn new(w: Tensor, b: Tensor, apply_relu: bool) -> FireResult<Self> {
        Ok(Self {
            linear: Linear::from_tensors(w, Some(b))?,
            apply_relu,
        })
    }
}

impl Module for MlpLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let y = self.linear.forward(x)?;
        if self.apply_relu {
            y.relu()
        } else {
            Ok(y)
        }
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear.named_parameters()
    }
}

#[test]
fn interleaved_1f1b_and_zero_bubble_4stage_2rank_match_sequential_mlp() -> FireResult<()> {
    // 4-layer MLP with heterogeneous hidden widths: 4 -> 8 -> 6 -> 5 -> 3.
    let batch = 8usize;
    let num_mb = 4usize;
    let mb_batch = batch / num_mb;

    let x = Tensor::deterministic_sin(&[batch, 4], 1401.0, 0.8, Device::Cpu)?;
    let y = Tensor::deterministic_sin(&[batch, 3], 1402.0, 0.6, Device::Cpu)?;

    let w0_i = Tensor::deterministic_sin(&[8, 4], 1410.0, 0.4, Device::Cpu)?;
    let b0_i = Tensor::deterministic_sin(&[8], 1411.0, 0.1, Device::Cpu)?;
    let w1_i = Tensor::deterministic_sin(&[6, 8], 1412.0, 0.4, Device::Cpu)?;
    let b1_i = Tensor::deterministic_sin(&[6], 1413.0, 0.1, Device::Cpu)?;
    let w2_i = Tensor::deterministic_sin(&[5, 6], 1414.0, 0.4, Device::Cpu)?;
    let b2_i = Tensor::deterministic_sin(&[5], 1415.0, 0.1, Device::Cpu)?;
    let w3_i = Tensor::deterministic_sin(&[3, 5], 1416.0, 0.4, Device::Cpu)?;
    let b3_i = Tensor::deterministic_sin(&[3], 1417.0, 0.1, Device::Cpu)?;

    // Sequential un-pipelined full-batch reference across all 4 layers.
    let w0_r = w0_i.clone_tensor()?.with_requires_grad(true);
    let b0_r = b0_i.clone_tensor()?.with_requires_grad(true);
    let w1_r = w1_i.clone_tensor()?.with_requires_grad(true);
    let b1_r = b1_i.clone_tensor()?.with_requires_grad(true);
    let w2_r = w2_i.clone_tensor()?.with_requires_grad(true);
    let b2_r = b2_i.clone_tensor()?.with_requires_grad(true);
    let w3_r = w3_i.clone_tensor()?.with_requires_grad(true);
    let b3_r = b3_i.clone_tensor()?.with_requires_grad(true);

    let l0 = MlpLayer::new(w0_r.clone(), b0_r.clone(), true)?;
    let l1 = MlpLayer::new(w1_r.clone(), b1_r.clone(), true)?;
    let l2 = MlpLayer::new(w2_r.clone(), b2_r.clone(), true)?;
    let l3 = MlpLayer::new(w3_r.clone(), b3_r.clone(), false)?;

    let pred_ref = l3.forward(&l2.forward(&l1.forward(&l0.forward(&x)?)?)?)?;
    let loss_ref = mse_mean(&pred_ref, &y)?;
    loss_ref.backward()?;

    let ref_loss = loss_ref.item_f32()?;
    let ref_pred = pred_ref.to_f32_vec()?;
    let ref_grads = [
        w0_r.grad().expect("gw0").to_f32_vec()?,
        b0_r.grad().expect("gb0").to_f32_vec()?,
        w1_r.grad().expect("gw1").to_f32_vec()?,
        b1_r.grad().expect("gb1").to_f32_vec()?,
        w2_r.grad().expect("gw2").to_f32_vec()?,
        b2_r.grad().expect("gb2").to_f32_vec()?,
        w3_r.grad().expect("gw3").to_f32_vec()?,
        b3_r.grad().expect("gb3").to_f32_vec()?,
    ];

    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        for use_zero_bubble in [false, true] {
            let groups = make_groups(backend, 2);
            let x_mbs = Arc::new(split_dim0(&x, num_mb));
            let y_mbs = Arc::new(split_dim0(&y, num_mb));
            let weights = Arc::new(vec![
                w0_i.clone_tensor()?,
                b0_i.clone_tensor()?,
                w1_i.clone_tensor()?,
                b1_i.clone_tensor()?,
                w2_i.clone_tensor()?,
                b2_i.clone_tensor()?,
                w3_i.clone_tensor()?,
                b3_i.clone_tensor()?,
            ]);

            let res = run_ranks(groups, move |pg| {
                let r = pg.rank();
                if r == 0 {
                    // Rank 0 owns global stages 0 (4->8) and 2 (6->5).
                    let w0 = weights[0].clone_tensor().unwrap().with_requires_grad(true);
                    let b0 = weights[1].clone_tensor().unwrap().with_requires_grad(true);
                    let w2 = weights[4].clone_tensor().unwrap().with_requires_grad(true);
                    let b2 = weights[5].clone_tensor().unwrap().with_requires_grad(true);
                    let s0 = MlpLayer::new(w0.clone(), b0.clone(), true).unwrap();
                    let s2 = MlpLayer::new(w2.clone(), b2.clone(), true).unwrap();
                    let istage = InterleavedStage::new(vec![s0, s2], pg).unwrap();
                    assert_eq!(istage.stage_indices(), &[0, 2]);
                    assert_eq!(istage.total_stages(), 4);
                    assert!(istage.has_first_stage());
                    assert!(!istage.has_last_stage());

                    let act_shapes: [&[usize]; 2] = [&[mb_batch, 4], &[mb_batch, 6]];
                    let maybe_trace = if use_zero_bubble {
                        let zb = ScheduleInterleavedZeroBubble::new(num_mb)
                            .unwrap()
                            .step(
                                &istage,
                                Some(x_mbs.as_slice()),
                                None,
                                &act_shapes,
                                DType::F32,
                                Device::Cpu,
                                mse_mean,
                            )
                            .unwrap();
                        assert!(zb.loss.is_none());
                        assert!(zb.microbatch_outputs.is_empty());
                        Some(zb.trace)
                    } else {
                        let out = ScheduleInterleaved1F1B::new(num_mb)
                            .unwrap()
                            .step(
                                &istage,
                                Some(x_mbs.as_slice()),
                                None,
                                &act_shapes,
                                DType::F32,
                                Device::Cpu,
                                mse_mean,
                            )
                            .unwrap();
                        assert!(out.loss.is_none());
                        assert!(out.microbatch_outputs.is_empty());
                        None
                    };

                    (
                        None,
                        Vec::new(),
                        vec![
                            w0.grad().expect("gw0").to_f32_vec().unwrap(),
                            b0.grad().expect("gb0").to_f32_vec().unwrap(),
                            w2.grad().expect("gw2").to_f32_vec().unwrap(),
                            b2.grad().expect("gb2").to_f32_vec().unwrap(),
                        ],
                        maybe_trace,
                    )
                } else {
                    // Rank 1 owns global stages 1 (8->6) and 3 (5->3).
                    let w1 = weights[2].clone_tensor().unwrap().with_requires_grad(true);
                    let b1 = weights[3].clone_tensor().unwrap().with_requires_grad(true);
                    let w3 = weights[6].clone_tensor().unwrap().with_requires_grad(true);
                    let b3 = weights[7].clone_tensor().unwrap().with_requires_grad(true);
                    let s1 = MlpLayer::new(w1.clone(), b1.clone(), true).unwrap();
                    let s3 = MlpLayer::new(w3.clone(), b3.clone(), false).unwrap();
                    let istage = InterleavedStage::new(vec![s1, s3], pg).unwrap();
                    assert_eq!(istage.stage_indices(), &[1, 3]);
                    assert_eq!(istage.total_stages(), 4);
                    assert!(!istage.has_first_stage());
                    assert!(istage.has_last_stage());

                    let act_shapes: [&[usize]; 2] = [&[mb_batch, 8], &[mb_batch, 5]];
                    let (loss, outputs, maybe_trace) = if use_zero_bubble {
                        let zb = ScheduleInterleavedZeroBubble::new(num_mb)
                            .unwrap()
                            .step(
                                &istage,
                                None,
                                Some(y_mbs.as_slice()),
                                &act_shapes,
                                DType::F32,
                                Device::Cpu,
                                mse_mean,
                            )
                            .unwrap();
                        (zb.loss, zb.microbatch_outputs, Some(zb.trace))
                    } else {
                        let out = ScheduleInterleaved1F1B::new(num_mb)
                            .unwrap()
                            .step(
                                &istage,
                                None,
                                Some(y_mbs.as_slice()),
                                &act_shapes,
                                DType::F32,
                                Device::Cpu,
                                mse_mean,
                            )
                            .unwrap();
                        (out.loss, out.microbatch_outputs, None)
                    };

                    let refs: Vec<&Tensor> = outputs.iter().collect();
                    let full_pred = Tensor::cat(&refs, 0).unwrap().to_f32_vec().unwrap();
                    (
                        loss,
                        full_pred,
                        vec![
                            w1.grad().expect("gw1").to_f32_vec().unwrap(),
                            b1.grad().expect("gb1").to_f32_vec().unwrap(),
                            w3.grad().expect("gw3").to_f32_vec().unwrap(),
                            b3.grad().expect("gb3").to_f32_vec().unwrap(),
                        ],
                        maybe_trace,
                    )
                }
            });

            let label = format!("{backend:?}/zb={use_zero_bubble}");
            let got_loss = res[1].0.expect("last stage loss");
            assert!(
                (got_loss - ref_loss).abs() <= 1e-4,
                "{label}: loss {got_loss} vs ref {ref_loss}"
            );
            assert_close(&format!("{label} pred"), &res[1].1, &ref_pred, 1e-4);

            // Stage 0 & 2 grads from rank 0; stage 1 & 3 grads from rank 1.
            assert_close(&format!("{label} gw0"), &res[0].2[0], &ref_grads[0], 1e-4);
            assert_close(&format!("{label} gb0"), &res[0].2[1], &ref_grads[1], 1e-4);
            assert_close(&format!("{label} gw1"), &res[1].2[0], &ref_grads[2], 1e-4);
            assert_close(&format!("{label} gb1"), &res[1].2[1], &ref_grads[3], 1e-4);
            assert_close(&format!("{label} gw2"), &res[0].2[2], &ref_grads[4], 1e-4);
            assert_close(&format!("{label} gb2"), &res[0].2[3], &ref_grads[5], 1e-4);
            assert_close(&format!("{label} gw3"), &res[1].2[2], &ref_grads[6], 1e-4);
            assert_close(&format!("{label} gb3"), &res[1].2[3], &ref_grads[7], 1e-4);

            if use_zero_bubble {
                for (rank_idx, rank_out) in res.iter().enumerate() {
                    let trace = rank_out.3.as_ref().expect("zero-bubble trace");
                    assert_eq!(trace.count_forward(), num_mb * 2);
                    assert_eq!(trace.count_backward_input(), num_mb * 2);
                    assert_eq!(trace.count_backward_weight(), num_mb * 2);
                    assert!(
                        trace.verify_b_before_w(),
                        "{label} rank {rank_idx}: invalid F < B < W ordering: {:?}",
                        trace.events
                    );
                    assert!(
                        trace.has_deferred_weights(),
                        "{label} rank {rank_idx}: expected deferred W tasks: {:?}",
                        trace.events
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn interleaved_schedule_plan_is_deadlock_free_across_topologies() {
    // Discrete-event dependency simulator verifying deadlock freedom for every (P, V, M)
    // across 1..=5 ranks, 1..=4 virtual stages, and 1..=12 microbatches.
    #[derive(Clone, Copy)]
    enum Op {
        Fwd(usize, usize), // (mb, global_stage)
        Bwd(usize, usize), // (mb, global_stage)
    }

    for p in 1..=6usize {
        for v in 1..=5usize {
            let total_stages = p * v;
            for m in 1..=16usize {
                let mut rank_ops: Vec<Vec<Op>> = Vec::with_capacity(p);
                for r in 0..p {
                    let plan = build_interleaved_plan(p, v, r, m).expect("valid plan");
                    let warmup = plan.num_warmup;
                    let steady = plan.fwd_order.len() - warmup;
                    let mut ops = Vec::with_capacity(plan.fwd_order.len() * 2);
                    for &(mb, vi) in &plan.fwd_order[..warmup] {
                        ops.push(Op::Fwd(mb, r + vi * p));
                    }
                    for i in 0..steady {
                        let (f_mb, f_v) = plan.fwd_order[warmup + i];
                        ops.push(Op::Fwd(f_mb, r + f_v * p));
                        let (b_mb, b_v) = plan.bwd_order[i];
                        ops.push(Op::Bwd(b_mb, r + b_v * p));
                    }
                    for &(b_mb, b_v) in &plan.bwd_order[steady..] {
                        ops.push(Op::Bwd(b_mb, r + b_v * p));
                    }
                    rank_ops.push(ops);
                }

                let mut pcs = vec![0usize; p];
                let mut fwd_done: HashSet<(usize, usize)> = HashSet::new();
                let mut bwd_done: HashSet<(usize, usize)> = HashSet::new();

                loop {
                    let mut progressed = false;
                    for r in 0..p {
                        if pcs[r] >= rank_ops[r].len() {
                            continue;
                        }
                        let ready = match rank_ops[r][pcs[r]] {
                            Op::Fwd(mb, s) => s == 0 || fwd_done.contains(&(mb, s - 1)),
                            Op::Bwd(mb, s) => {
                                fwd_done.contains(&(mb, s))
                                    && (s + 1 == total_stages || bwd_done.contains(&(mb, s + 1)))
                            }
                        };
                        if ready {
                            match rank_ops[r][pcs[r]] {
                                Op::Fwd(mb, s) => {
                                    fwd_done.insert((mb, s));
                                }
                                Op::Bwd(mb, s) => {
                                    bwd_done.insert((mb, s));
                                }
                            }
                            pcs[r] += 1;
                            progressed = true;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }

                for r in 0..p {
                    assert_eq!(
                        pcs[r],
                        rank_ops[r].len(),
                        "deadlock detected for P={p}, V={v}, M={m} at rank {r} (pc={}, total={})",
                        pcs[r],
                        rank_ops[r].len()
                    );
                }
            }
        }
    }
}

#[test]
fn zero_bubble_single_rank_multi_vstage_and_validation_errors() -> FireResult<()> {
    let pg = ProcessGroup::init_inproc(1)?.remove(0);

    // Validation guards.
    assert!(matches!(
        InterleavedStage::<Linear>::new(vec![], Arc::clone(&pg)),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ScheduleInterleaved1F1B::new(0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ScheduleInterleavedZeroBubble::new(0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        build_interleaved_plan(2, 2, 0, usize::MAX),
        Err(FireError::InvalidArgument(_))
    ));
    // Distinct ProcessGroups with identical rank/world_size must be rejected by from_stages.
    let pg_other = ProcessGroup::init_inproc(1)?.remove(0);
    let mismatch_a = PipelineStage::new(
        0,
        1,
        Linear::new(2, 2, false, 1, Device::Cpu)?,
        Arc::clone(&pg),
    )?;
    let mismatch_b = PipelineStage::new(0, 1, Linear::new(2, 2, false, 2, Device::Cpu)?, pg_other)?;
    assert!(matches!(
        InterleavedStage::from_stages(vec![mismatch_a, mismatch_b]),
        Err(FireError::InvalidArgument(_))
    ));
    // Tag-range overflow guard on num_microbatches >= (1 << 16).
    let tag_stage = InterleavedStage::new(
        vec![Linear::new(2, 2, false, 3, Device::Cpu)?],
        Arc::clone(&pg),
    )?;
    assert!(matches!(
        ScheduleInterleaved1F1B::new(1 << 16)?.step(
            &tag_stage,
            None,
            None,
            &[&[1, 2]],
            DType::F32,
            Device::Cpu,
            mse_mean,
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // Single-rank 2-virtual-stage parity test exercising same-rank local mailbox transfer.
    let x = Tensor::deterministic_sin(&[6, 4], 1430.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let y = Tensor::deterministic_sin(&[6, 4], 1431.0, 0.5, Device::Cpu)?;
    let w0 = Tensor::deterministic_sin(&[4, 4], 1432.0, 0.4, Device::Cpu)?;
    let b0 = Tensor::deterministic_sin(&[4], 1433.0, 0.1, Device::Cpu)?;
    let w1 = Tensor::deterministic_sin(&[4, 4], 1434.0, 0.4, Device::Cpu)?;
    let b1 = Tensor::deterministic_sin(&[4], 1435.0, 0.1, Device::Cpu)?;

    // Reference.
    let w0_r = w0.clone_tensor()?.with_requires_grad(true);
    let b0_r = b0.clone_tensor()?.with_requires_grad(true);
    let w1_r = w1.clone_tensor()?.with_requires_grad(true);
    let b1_r = b1.clone_tensor()?.with_requires_grad(true);
    let x_r = x.clone_tensor()?.with_requires_grad(true);
    let pred_r = MlpLayer::new(w1_r.clone(), b1_r.clone(), false)?
        .forward(&MlpLayer::new(w0_r.clone(), b0_r.clone(), true)?.forward(&x_r)?)?;
    mse_mean(&pred_r, &y)?.backward()?;

    // Zero-bubble on 1 rank with 2 virtual stages & uniform act_shapes of length 1.
    let w0_z = w0.clone_tensor()?.with_requires_grad(true);
    let b0_z = b0.clone_tensor()?.with_requires_grad(true);
    let w1_z = w1.clone_tensor()?.with_requires_grad(true);
    let b1_z = b1.clone_tensor()?.with_requires_grad(true);
    let ps0 = PipelineStage::new(
        0,
        1,
        MlpLayer::new(w0_z.clone(), b0_z.clone(), true)?,
        Arc::clone(&pg),
    )?;
    let ps1 = PipelineStage::new(
        0,
        1,
        MlpLayer::new(w1_z.clone(), b1_z.clone(), false)?,
        Arc::clone(&pg),
    )?;
    let istage = InterleavedStage::from_stages(vec![ps0, ps1])?;
    assert!(istage.has_first_stage() && istage.has_last_stage());

    let x_mbs: Vec<Tensor> = split_dim0(&x, 3)
        .into_iter()
        .map(|t| t.with_requires_grad(true))
        .collect();
    let y_mbs = split_dim0(&y, 3);
    let zb_out = ScheduleInterleavedZeroBubble::new(3)?.step(
        &istage,
        Some(&x_mbs),
        Some(&y_mbs),
        &[&[2, 4]],
        DType::F32,
        Device::Cpu,
        mse_mean,
    )?;

    assert!(zb_out.trace.verify_b_before_w());
    assert!(zb_out.trace.has_deferred_weights());
    assert_close(
        "single-rank gw0",
        &w0_z.grad().expect("gw0").to_f32_vec()?,
        &w0_r.grad().expect("ref gw0").to_f32_vec()?,
        1e-4,
    );
    assert_close(
        "single-rank gw1",
        &w1_z.grad().expect("gw1").to_f32_vec()?,
        &w1_r.grad().expect("ref gw1").to_f32_vec()?,
        1e-4,
    );
    let gx_mbs: Vec<Tensor> = x_mbs
        .iter()
        .map(|mb| mb.grad().expect("stage-0 input grad"))
        .collect();
    let gx_refs: Vec<&Tensor> = gx_mbs.iter().collect();
    let gx_full = Tensor::cat(&gx_refs, 0)?.to_f32_vec()?;
    assert_close(
        "single-rank gx",
        &gx_full,
        &x_r.grad().expect("ref gx").to_f32_vec()?,
        1e-4,
    );
    Ok(())
}

#[test]
fn zero_bubble_3rank_6stage_uneven_microbatches_and_frozen_param() -> FireResult<()> {
    // 3 ranks x 2 virtual stages = 6 stages, M = 5 microbatches (not divisible by P = 3),
    // with stage-2 bias frozen (`requires_grad = false`).
    let num_mb = 5usize;
    let x = Tensor::deterministic_sin(&[num_mb, 4], 1450.0, 0.7, Device::Cpu)?;
    let y = Tensor::deterministic_sin(&[num_mb, 4], 1451.0, 0.6, Device::Cpu)?;

    let mut ws = Vec::with_capacity(6);
    let mut bs = Vec::with_capacity(6);
    for s in 0..6usize {
        ws.push(Tensor::deterministic_sin(
            &[4, 4],
            1460.0 + s as f64 * 2.0,
            0.35,
            Device::Cpu,
        )?);
        bs.push(Tensor::deterministic_sin(
            &[4],
            1461.0 + s as f64 * 2.0,
            0.1,
            Device::Cpu,
        )?);
    }

    // Sequential 6-layer reference.
    let mut ref_w = Vec::with_capacity(6);
    let mut ref_b = Vec::with_capacity(6);
    let mut cur = x.clone_tensor()?;
    for s in 0..6usize {
        let w = ws[s].clone_tensor()?.with_requires_grad(true);
        let b = bs[s].clone_tensor()?.with_requires_grad(s != 2);
        let layer = MlpLayer::new(w.clone(), b.clone(), s < 5)?;
        cur = layer.forward(&cur)?;
        ref_w.push(w);
        ref_b.push(b);
    }
    let ref_loss = mse_mean(&cur, &y)?;
    ref_loss.backward()?;
    let ref_gw: Vec<Vec<f32>> = ref_w
        .iter()
        .map(|w| w.grad().expect("gw").to_f32_vec().expect("v"))
        .collect();

    let groups = make_groups(DistBackend::InProc, 3);
    let x_mbs = Arc::new(split_dim0(&x, num_mb));
    let y_mbs = Arc::new(split_dim0(&y, num_mb));
    let ws_arc = Arc::new(ws);
    let bs_arc = Arc::new(bs);

    let res = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let s0 = r;
        let s1 = r + 3;
        let w0 = ws_arc[s0].clone_tensor().unwrap().with_requires_grad(true);
        let b0 = bs_arc[s0]
            .clone_tensor()
            .unwrap()
            .with_requires_grad(s0 != 2);
        let w1 = ws_arc[s1].clone_tensor().unwrap().with_requires_grad(true);
        let b1 = bs_arc[s1].clone_tensor().unwrap().with_requires_grad(true);
        let m0 = MlpLayer::new(w0.clone(), b0.clone(), true).unwrap();
        let m1 = MlpLayer::new(w1.clone(), b1, s1 < 5).unwrap();
        let istage = InterleavedStage::new(vec![m0, m1], pg).unwrap();

        let zb = ScheduleInterleavedZeroBubble::new(num_mb)
            .unwrap()
            .step(
                &istage,
                if r == 0 { Some(x_mbs.as_slice()) } else { None },
                if r == 2 { Some(y_mbs.as_slice()) } else { None },
                &[&[1, 4]],
                DType::F32,
                Device::Cpu,
                mse_mean,
            )
            .unwrap();

        assert!(zb.trace.verify_b_before_w());
        assert!(zb.trace.has_deferred_weights());
        if s0 == 2 {
            assert!(b0.grad().is_none(), "frozen stage-2 bias must have no grad");
        }
        (
            zb.loss,
            w0.grad().expect("gw0").to_f32_vec().unwrap(),
            w1.grad().expect("gw1").to_f32_vec().unwrap(),
        )
    });

    assert!((res[2].0.expect("loss") - ref_loss.item_f32()?).abs() <= 1e-4);
    for r in 0..3usize {
        assert_close(&format!("6stage gw{}", r), &res[r].1, &ref_gw[r], 1e-4);
        assert_close(
            &format!("6stage gw{}", r + 3),
            &res[r].2,
            &ref_gw[r + 3],
            1e-4,
        );
    }
    Ok(())
}
