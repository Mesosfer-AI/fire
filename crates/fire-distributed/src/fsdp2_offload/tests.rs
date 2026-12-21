use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use fire_nn::{Linear, Module};
use fire_optim::{AdamW, AdamWConfig, Sgd};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::dtensor_tp::{DeviceMesh, Placement};
use crate::group::{DistBackend, ProcessGroup};

fn make_groups(backend: DistBackend, world_size: usize) -> FireResult<Vec<Arc<ProcessGroup>>> {
    match backend {
        DistBackend::InProc => ProcessGroup::init_inproc(world_size),
        DistBackend::Tcp => ProcessGroup::init_tcp_ephemeral(world_size),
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

struct TwoLayerMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, Some(b2))?,
        })
    }
}

impl Module for TwoLayerMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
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
            (
                "fc1.bias".into(),
                self.fc1.bias().expect("fc1.bias").clone(),
            ),
            ("fc2.weight".into(), self.fc2.weight().clone()),
            (
                "fc2.bias".into(),
                self.fc2.bias().expect("fc2.bias").clone(),
            ),
        ]
    }
}

fn mse_loss(pred: &Tensor, target: &Tensor) -> FireResult<Tensor> {
    let diff = pred.sub(target)?;
    diff.mul(&diff)?.mean_dims(&[], false)
}

#[test]
fn fsdp2_cpu_offload_pinned_matches_single_rank_grads_and_adamw() -> FireResult<()> {
    // Odd hidden size (5) exercises uneven zero-padded sharding across 2 ranks.
    let w1_i = Tensor::deterministic_sin(&[5, 4], 1500.0, 0.5, Device::Cpu)?;
    let b1_i = Tensor::deterministic_sin(&[5], 1501.0, 0.2, Device::Cpu)?;
    let w2_i = Tensor::deterministic_sin(&[3, 5], 1502.0, 0.5, Device::Cpu)?;
    let b2_i = Tensor::deterministic_sin(&[3], 1503.0, 0.2, Device::Cpu)?;

    let x0 = Tensor::deterministic_sin(&[2, 4], 1504.0, 0.8, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 4], 1505.0, 0.8, Device::Cpu)?;
    let y0 = Tensor::deterministic_sin(&[2, 3], 1506.0, 0.6, Device::Cpu)?;
    let y1 = Tensor::deterministic_sin(&[2, 3], 1507.0, 0.6, Device::Cpu)?;

    let adam_cfg = AdamWConfig {
        lr: 0.04,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    // Single-rank reference: capture exact step-0 gradients AND post-2-step AdamW weights.
    let ref_model = TwoLayerMlp::new(
        w1_i.clone_tensor()?.with_requires_grad(true),
        b1_i.clone_tensor()?.with_requires_grad(true),
        w2_i.clone_tensor()?.with_requires_grad(true),
        b2_i.clone_tensor()?.with_requires_grad(true),
    )?;
    let mut ref_opt = AdamW::new(ref_model.parameters(), adam_cfg);
    let inv_ws = Tensor::full(&[], 0.5, Device::Cpu)?;

    ref_opt.zero_grad();
    let l0 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
    let l1 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
    l0.add(&l1)?.backward()?;
    let ref_gw1 = ref_model.fc1.weight().grad().expect("gw1").to_f32_vec()?;
    let ref_gb1 = ref_model
        .fc1
        .bias()
        .expect("b1")
        .grad()
        .expect("gb1")
        .to_f32_vec()?;
    let ref_gw2 = ref_model.fc2.weight().grad().expect("gw2").to_f32_vec()?;
    let ref_gb2 = ref_model
        .fc2
        .bias()
        .expect("b2")
        .grad()
        .expect("gb2")
        .to_f32_vec()?;
    ref_opt.step()?;

    // Second step.
    ref_opt.zero_grad();
    let l0_2 = mse_loss(&ref_model.forward(&x0)?, &y0)?.mul(&inv_ws)?;
    let l1_2 = mse_loss(&ref_model.forward(&x1)?, &y1)?.mul(&inv_ws)?;
    l0_2.add(&l1_2)?.backward()?;
    ref_opt.step()?;

    let ref_w1_final = ref_model.fc1.weight().to_f32_vec()?;
    let ref_b1_final = ref_model.fc1.bias().expect("b1").to_f32_vec()?;
    let ref_w2_final = ref_model.fc2.weight().to_f32_vec()?;
    let ref_b2_final = ref_model.fc2.bias().expect("b2").to_f32_vec()?;

    for backend in [DistBackend::InProc, DistBackend::Tcp] {
        let groups = make_groups(backend, 2)?;
        let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
        let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
        let w1_c = w1_i.clone_tensor()?;
        let b1_c = b1_i.clone_tensor()?;
        let w2_c = w2_i.clone_tensor()?;
        let b2_c = b2_i.clone_tensor()?;

        let results = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let model = if r == 0 {
                TwoLayerMlp::new(
                    w1_c.clone_tensor().unwrap().with_requires_grad(true),
                    b1_c.clone_tensor().unwrap().with_requires_grad(true),
                    w2_c.clone_tensor().unwrap().with_requires_grad(true),
                    b2_c.clone_tensor().unwrap().with_requires_grad(true),
                )
                .unwrap()
            } else {
                // Distinct weights on rank 1 confirm rank-0 broadcast on construction.
                TwoLayerMlp::new(
                    Tensor::full(&[5, 4], -3.0, Device::Cpu)
                        .unwrap()
                        .with_requires_grad(true),
                    Tensor::full(&[5], 2.0, Device::Cpu)
                        .unwrap()
                        .with_requires_grad(true),
                    Tensor::full(&[3, 5], 4.0, Device::Cpu)
                        .unwrap()
                        .with_requires_grad(true),
                    Tensor::full(&[3], -1.0, Device::Cpu)
                        .unwrap()
                        .with_requires_grad(true),
                )
                .unwrap()
            };

            let cfg = Fsdp2Config {
                offload_policy: Some(CPUOffloadPolicy::default()),
                reshard_after_forward: true,
            };
            assert!(cfg.offload_policy.expect("policy").pin_memory);

            let fsdp2 = fully_shard(model, pg, cfg).unwrap();

            // Verify initial pinned CPU shard storage & 0-byte Meta release on wrapped module.
            assert_eq!(fsdp2.local_shard_device(), Device::Cpu);
            assert!(fsdp2.local_shard_is_pinned());
            assert!(!fsdp2.is_unsharded());
            assert_eq!(fsdp2.live_module_param_bytes(), 0);
            for p in fsdp2.module().parameters() {
                assert_eq!(p.device(), Device::Meta);
            }

            // Step 0: forward -> backward -> post_backward_reduce_scatter.
            let pred = fsdp2.forward(&xs[r]).unwrap();
            assert!(fsdp2.is_unsharded());
            for p in fsdp2.module().parameters() {
                assert_eq!(p.device(), Device::Cpu);
            }
            let loss = mse_loss(&pred, &ys[r]).unwrap();
            loss.backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();

            // After post_backward_reduce_scatter: module params are back on 0-byte Meta,
            // full grads are cleared, and sharded grads live in pinned CPU RAM.
            assert!(!fsdp2.is_unsharded());
            assert_eq!(fsdp2.live_module_param_bytes(), 0);
            for p in fsdp2.module().parameters() {
                assert_eq!(p.device(), Device::Meta);
                assert!(p.grad().is_none());
            }
            for shard in fsdp2.shards() {
                assert_eq!(shard.local_shard_device(), Device::Cpu);
                assert!(shard.local_shard_is_pinned());
                assert_eq!(shard.local_grad_shard_device(), Some(Device::Cpu));
                assert_eq!(shard.local_grad_shard_is_pinned(), Some(true));
            }

            // Gather full step-0 gradients for exact single-rank comparison.
            let full_grads = fsdp2.full_grad_dict().unwrap();
            let gw1 = full_grads["fc1.weight"]
                .as_ref()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let gb1 = full_grads["fc1.bias"]
                .as_ref()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let gw2 = full_grads["fc2.weight"]
                .as_ref()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let gb2 = full_grads["fc2.bias"]
                .as_ref()
                .unwrap()
                .to_f32_vec()
                .unwrap();

            // Step 0 AdamW on pinned CPU shards.
            fsdp2.step_adamw(adam_cfg).unwrap();
            assert!(fsdp2.local_shard_is_pinned());

            // Step 1: explicit unshard -> forward -> backward -> reduce_scatter -> AdamW.
            let unsharded = fsdp2.unshard().unwrap();
            assert_eq!(unsharded.len(), 4);
            assert!(fsdp2.is_unsharded());
            let pred2 = fsdp2.module().forward(&xs[r]).unwrap();
            mse_loss(&pred2, &ys[r]).unwrap().backward().unwrap();
            fsdp2.post_backward_reduce_scatter().unwrap();
            fsdp2.step_adamw(adam_cfg).unwrap();
            assert_eq!(fsdp2.step_count(), 2);

            // Eval forward under no_grad auto-reshards immediately after forward.
            let _eval_out = no_grad(|| fsdp2.forward(&xs[r])).unwrap();
            assert!(!fsdp2.is_unsharded());
            assert_eq!(fsdp2.live_module_param_bytes(), 0);

            let sd = fsdp2.full_state_dict().unwrap();
            (
                gw1,
                gb1,
                gw2,
                gb2,
                sd["fc1.weight"].to_f32_vec().unwrap(),
                sd["fc1.bias"].to_f32_vec().unwrap(),
                sd["fc2.weight"].to_f32_vec().unwrap(),
                sd["fc2.bias"].to_f32_vec().unwrap(),
            )
        });

        // Both ranks agree bit-identically and match single-rank reference.
        assert_eq!(results[0], results[1]);
        assert_close(&format!("{backend:?} gw1"), &results[0].0, &ref_gw1, 1e-5);
        assert_close(&format!("{backend:?} gb1"), &results[0].1, &ref_gb1, 1e-5);
        assert_close(&format!("{backend:?} gw2"), &results[0].2, &ref_gw2, 1e-5);
        assert_close(&format!("{backend:?} gb2"), &results[0].3, &ref_gb2, 1e-5);
        assert_close(
            &format!("{backend:?} w1"),
            &results[0].4,
            &ref_w1_final,
            1e-5,
        );
        assert_close(
            &format!("{backend:?} b1"),
            &results[0].5,
            &ref_b1_final,
            1e-5,
        );
        assert_close(
            &format!("{backend:?} w2"),
            &results[0].6,
            &ref_w2_final,
            1e-5,
        );
        assert_close(
            &format!("{backend:?} b2"),
            &results[0].7,
            &ref_b2_final,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn fsdp2_unpinned_and_explicit_reshard_controls() -> FireResult<()> {
    let groups = ProcessGroup::init_inproc(2)?;
    let res = run_ranks(groups, |pg| {
        let lin = Linear::new(4, 6, true, 77, Device::Cpu).unwrap();
        let cfg = Fsdp2Config {
            offload_policy: Some(CPUOffloadPolicy { pin_memory: false }),
            reshard_after_forward: false,
        };
        let fsdp2 = fully_shard(lin, pg, cfg).unwrap();
        assert_eq!(fsdp2.local_shard_device(), Device::Cpu);
        assert!(!fsdp2.local_shard_is_pinned());
        assert!(!fsdp2.is_unsharded());

        let x = Tensor::deterministic_sin(&[2, 4], 1520.0, 0.5, Device::Cpu).unwrap();
        let y = fsdp2.forward(&x).unwrap();
        y.mul(&y)
            .unwrap()
            .mean_dims(&[], false)
            .unwrap()
            .backward()
            .unwrap();
        fsdp2.post_backward_reduce_scatter().unwrap();
        // reshard_after_forward == false leaves full params materialized until reshard().
        assert!(fsdp2.is_unsharded());
        fsdp2.reshard().unwrap();
        assert!(!fsdp2.is_unsharded());
        assert_eq!(fsdp2.live_module_param_bytes(), 0);
        // Calling reshard() again is idempotent.
        fsdp2.reshard().unwrap();
        fsdp2.full_state_dict().unwrap()["weight"]
            .to_f32_vec()
            .unwrap()
    });
    assert_eq!(res[0], res[1]);
    Ok(())
}

#[test]
fn distribute_tensor_and_distribute_module_params_roundtrip_1d_and_2d() -> FireResult<()> {
    // 1D mesh (world_size = 2): Shard(0), Shard(1), and Replicate.
    let w1 = Tensor::deterministic_sin(&[4, 6], 1550.0, 0.9, Device::Cpu)?;
    let b1 = Tensor::deterministic_sin(&[4], 1551.0, 0.4, Device::Cpu)?;
    let w2 = Tensor::deterministic_sin(&[6, 4], 1552.0, 0.9, Device::Cpu)?;

    let groups_1d = ProcessGroup::init_inproc(2)?;
    let w1_c = w1.clone_tensor()?;
    let b1_c = b1.clone_tensor()?;
    let w2_c = w2.clone_tensor()?;
    let out_1d = run_ranks(groups_1d, move |pg| {
        let mesh = DeviceMesh::new_1d(pg);

        // Direct distribute_tensor roundtrip along dim 1.
        let dt = distribute_tensor(&w1_c, &mesh, &[Placement::Shard(1)]).unwrap();
        assert_eq!(dt.to_local().dims(), &[4, 3]);
        assert_eq!(dt.global_shape().dims(), &[4, 6]);
        let dt_full = dt.full_tensor().unwrap().to_f32_vec().unwrap();

        // distribute_module_params with name-based placement policy.
        let params = vec![
            ("fc1.weight".to_string(), w1_c.clone_tensor().unwrap()),
            ("fc1.bias".to_string(), b1_c.clone_tensor().unwrap()),
            ("fc2.weight".to_string(), w2_c.clone_tensor().unwrap()),
        ];
        let distributed = distribute_module_params(&params, &mesh, &|name, t| {
            if name.ends_with(".bias") || t.rank() < 2 {
                vec![Placement::Replicate]
            } else if name.starts_with("fc1.") {
                vec![Placement::Shard(0)]
            } else {
                vec![Placement::Shard(1)]
            }
        })
        .unwrap();

        assert_eq!(distributed.len(), 3);
        assert_eq!(distributed[0].0, "fc1.weight");
        assert_eq!(distributed[0].1.to_local().dims(), &[2, 6]);
        assert_eq!(distributed[1].0, "fc1.bias");
        assert_eq!(distributed[1].1.to_local().dims(), &[4]);
        assert_eq!(distributed[2].0, "fc2.weight");
        assert_eq!(distributed[2].1.to_local().dims(), &[6, 2]);

        let full_w1 = distributed[0]
            .1
            .full_tensor()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let full_b1 = distributed[1]
            .1
            .full_tensor()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let full_w2 = distributed[2]
            .1
            .full_tensor()
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // Also verify distribute_module convenience wrapper.
        let lin = Linear::from_tensors(
            w1_c.clone_tensor().unwrap(),
            Some(b1_c.clone_tensor().unwrap()),
        )
        .unwrap();
        let mod_dts = distribute_module(&lin, &mesh, &|name, _| {
            if name == "weight" {
                vec![Placement::Shard(0)]
            } else {
                vec![Placement::Replicate]
            }
        })
        .unwrap();
        assert_eq!(mod_dts.len(), 2);
        assert_eq!(mod_dts[0].1.to_local().dims(), &[2, 6]);

        // Reject invalid placements length.
        assert!(matches!(
            distribute_tensor(&w1_c, &mesh, &[Placement::Replicate, Placement::Replicate]),
            Err(FireError::InvalidArgument(_))
        ));

        (dt_full, full_w1, full_b1, full_w2)
    });

    let exp_w1 = w1.to_f32_vec()?;
    let exp_b1 = b1.to_f32_vec()?;
    let exp_w2 = w2.to_f32_vec()?;
    for (dt_f, fw1, fb1, fw2) in &out_1d {
        assert_close("1d dt", dt_f, &exp_w1, 1e-6);
        assert_close("1d fw1", fw1, &exp_w1, 1e-6);
        assert_close("1d fb1", fb1, &exp_b1, 1e-6);
        assert_close("1d fw2", fw2, &exp_w2, 1e-6);
    }

    // 2D mesh [dp=2, tp=2]: FSDP-dim Shard(0) + TP-dim Shard(1) roundtrip!
    let w2d = Tensor::deterministic_sin(&[4, 6], 1560.0, 0.8, Device::Cpu)?;
    let meshes = DeviceMesh::init_inproc_2d(2, 2)?;
    let w2d_c = w2d.clone_tensor()?;
    let handles: Vec<_> = meshes
        .into_iter()
        .map(|mesh| {
            let t = w2d_c.clone_tensor().unwrap();
            thread::spawn(move || {
                let dt = distribute_tensor(&t, &mesh, &[Placement::Shard(0), Placement::Shard(1)])
                    .unwrap();
                assert_eq!(dt.to_local().dims(), &[2, 3]);
                assert_eq!(dt.global_shape().dims(), &[4, 6]);
                dt.full_tensor().unwrap().to_f32_vec().unwrap()
            })
        })
        .collect();
    let exp_w2d = w2d.to_f32_vec()?;
    for h in handles {
        let got = h.join().expect("2d mesh thread panicked");
        assert_close("2d mesh roundtrip", &got, &exp_w2d, 1e-6);
    }
    Ok(())
}

#[test]
fn fsdp2_cpu_offload_frozen_param_and_sgd_step_match_single_rank() -> FireResult<()> {
    let w1_i = Tensor::deterministic_sin(&[4, 3], 1570.0, 0.5, Device::Cpu)?;
    let b1_i = Tensor::deterministic_sin(&[4], 1571.0, 0.2, Device::Cpu)?;
    let w2_i = Tensor::deterministic_sin(&[2, 4], 1572.0, 0.5, Device::Cpu)?;
    let b2_i = Tensor::deterministic_sin(&[2], 1573.0, 0.2, Device::Cpu)?;
    let x0 = Tensor::deterministic_sin(&[2, 3], 1574.0, 0.8, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 3], 1575.0, 0.8, Device::Cpu)?;
    let y0 = Tensor::deterministic_sin(&[2, 2], 1576.0, 0.6, Device::Cpu)?;
    let y1 = Tensor::deterministic_sin(&[2, 2], 1577.0, 0.6, Device::Cpu)?;

    let lr = 0.05_f32;
    let wd = 0.01_f32;

    // Reference with frozen `fc2.bias`.
    let ref_m = TwoLayerMlp::new(
        w1_i.clone_tensor()?.with_requires_grad(true),
        b1_i.clone_tensor()?.with_requires_grad(true),
        w2_i.clone_tensor()?.with_requires_grad(true),
        b2_i.clone_tensor()?.with_requires_grad(false),
    )?;
    let mut ref_sgd = Sgd::new(ref_m.parameters(), lr, 0.0, wd);
    let half = Tensor::full(&[], 0.5, Device::Cpu)?;
    let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
    let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
    l0.add(&l1)?.backward()?;
    ref_sgd.step()?;
    let ref_w1 = ref_m.fc1.weight().to_f32_vec()?;
    let ref_b2 = ref_m.fc2.bias().expect("b2").to_f32_vec()?;

    let groups = ProcessGroup::init_inproc(2)?;
    let xs = Arc::new(vec![x0, x1]);
    let ys = Arc::new(vec![y0, y1]);
    let res = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let model = TwoLayerMlp::new(
            w1_i.clone_tensor().unwrap().with_requires_grad(true),
            b1_i.clone_tensor().unwrap().with_requires_grad(true),
            w2_i.clone_tensor().unwrap().with_requires_grad(true),
            b2_i.clone_tensor().unwrap().with_requires_grad(false),
        )
        .unwrap();
        let fsdp2 = fully_shard(
            model,
            pg,
            Fsdp2Config {
                offload_policy: Some(CPUOffloadPolicy { pin_memory: true }),
                reshard_after_forward: true,
            },
        )
        .unwrap();
        let out = fsdp2.forward(&xs[r]).unwrap();
        mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
        fsdp2.post_backward_reduce_scatter().unwrap();
        assert!(fsdp2.shards()[3].local_grad_shard().is_none());
        fsdp2.step_sgd(lr, wd).unwrap();
        assert!(fsdp2.local_shard_is_pinned());
        let sd = fsdp2.full_state_dict().unwrap();
        (
            sd["fc1.weight"].to_f32_vec().unwrap(),
            sd["fc2.bias"].to_f32_vec().unwrap(),
        )
    });
    assert_eq!(res[0], res[1]);
    assert_close("sgd w1", &res[0].0, &ref_w1, 1e-5);
    assert_close("sgd frozen b2", &res[0].1, &ref_b2, 1e-6);
    Ok(())
}

#[test]
fn fsdp2_reshard_after_forward_false_updates_materialized_weights_across_steps() -> FireResult<()> {
    let w1_i = Tensor::deterministic_sin(&[4, 3], 1580.0, 0.5, Device::Cpu)?;
    let b1_i = Tensor::deterministic_sin(&[4], 1581.0, 0.2, Device::Cpu)?;
    let w2_i = Tensor::deterministic_sin(&[2, 4], 1582.0, 0.5, Device::Cpu)?;
    let b2_i = Tensor::deterministic_sin(&[2], 1583.0, 0.2, Device::Cpu)?;
    let x0 = Tensor::deterministic_sin(&[2, 3], 1584.0, 0.8, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 3], 1585.0, 0.8, Device::Cpu)?;
    let y0 = Tensor::deterministic_sin(&[2, 2], 1586.0, 0.6, Device::Cpu)?;
    let y1 = Tensor::deterministic_sin(&[2, 2], 1587.0, 0.6, Device::Cpu)?;

    let adam_cfg = AdamWConfig {
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let half = Tensor::full(&[], 0.5, Device::Cpu)?;

    for use_adamw in [false, true] {
        let ref_m = TwoLayerMlp::new(
            w1_i.clone_tensor()?.with_requires_grad(true),
            b1_i.clone_tensor()?.with_requires_grad(true),
            w2_i.clone_tensor()?.with_requires_grad(true),
            b2_i.clone_tensor()?.with_requires_grad(true),
        )?;
        let mut ref_adam = AdamW::new(ref_m.parameters(), adam_cfg);
        let mut ref_sgd = Sgd::new(ref_m.parameters(), 0.08, 0.0, 0.01);

        for _ in 0..3 {
            ref_m.zero_grad();
            let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
            let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
            l0.add(&l1)?.backward()?;
            if use_adamw {
                ref_adam.step()?;
            } else {
                ref_sgd.step()?;
            }
        }
        let ref_w1 = ref_m.fc1.weight().to_f32_vec()?;
        let ref_w2 = ref_m.fc2.weight().to_f32_vec()?;

        let groups = ProcessGroup::init_inproc(2)?;
        let xs = Arc::new(vec![x0.clone_tensor()?, x1.clone_tensor()?]);
        let ys = Arc::new(vec![y0.clone_tensor()?, y1.clone_tensor()?]);
        let w1_c = w1_i.clone_tensor()?;
        let b1_c = b1_i.clone_tensor()?;
        let w2_c = w2_i.clone_tensor()?;
        let b2_c = b2_i.clone_tensor()?;

        let res = run_ranks(groups, move |pg| {
            let r = pg.rank();
            let model = TwoLayerMlp::new(
                w1_c.clone_tensor().unwrap().with_requires_grad(true),
                b1_c.clone_tensor().unwrap().with_requires_grad(true),
                w2_c.clone_tensor().unwrap().with_requires_grad(true),
                b2_c.clone_tensor().unwrap().with_requires_grad(true),
            )
            .unwrap();
            let fsdp2 = fully_shard(
                model,
                pg,
                Fsdp2Config {
                    offload_policy: Some(CPUOffloadPolicy::default()),
                    reshard_after_forward: false,
                },
            )
            .unwrap();

            let mut prev_w1 = w1_c.to_f32_vec().unwrap();
            for step in 0..3 {
                let out = fsdp2.forward(&xs[r]).unwrap();
                assert!(fsdp2.is_unsharded());
                mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
                fsdp2.post_backward_reduce_scatter().unwrap();
                assert!(fsdp2.is_unsharded());
                if use_adamw {
                    fsdp2.step_adamw(adam_cfg).unwrap();
                } else {
                    fsdp2.step_sgd(0.08, 0.01).unwrap();
                }
                // Weights stay materialized AND are refreshed (not stuck at stale W_0).
                assert!(fsdp2.is_unsharded());
                let cur_w1 = fsdp2.module().fc1.weight().to_f32_vec().unwrap();
                assert_ne!(
                    cur_w1, prev_w1,
                    "step {step} must refresh materialized weights when reshard_after_forward=false"
                );
                prev_w1 = cur_w1;
            }
            (
                fsdp2.module().fc1.weight().to_f32_vec().unwrap(),
                fsdp2.module().fc2.weight().to_f32_vec().unwrap(),
            )
        });

        assert_eq!(res[0], res[1]);
        assert_close(
            if use_adamw {
                "raf_false adamw w1"
            } else {
                "raf_false sgd w1"
            },
            &res[0].0,
            &ref_w1,
            1e-5,
        );
        assert_close(
            if use_adamw {
                "raf_false adamw w2"
            } else {
                "raf_false sgd w2"
            },
            &res[0].1,
            &ref_w2,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn fsdp2_load_state_dict_preserves_shard_identity_and_adamw_state() -> FireResult<()> {
    let w_init = Tensor::deterministic_sin(&[4, 3], 1590.0, 0.4, Device::Cpu)?;
    let b_init = Tensor::deterministic_sin(&[4], 1591.0, 0.2, Device::Cpu)?;
    let w_loaded = Tensor::deterministic_sin(&[4, 3], 1592.0, 0.7, Device::Cpu)?;
    let b_loaded = Tensor::deterministic_sin(&[4], 1593.0, 0.3, Device::Cpu)?;
    let x0 = Tensor::deterministic_sin(&[2, 3], 1594.0, 0.6, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 3], 1595.0, 0.6, Device::Cpu)?;
    let y0 = Tensor::deterministic_sin(&[2, 4], 1596.0, 0.5, Device::Cpu)?;
    let y1 = Tensor::deterministic_sin(&[2, 4], 1597.0, 0.5, Device::Cpu)?;

    let adam_cfg = AdamWConfig {
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let half = Tensor::full(&[], 0.5, Device::Cpu)?;

    // Single-rank reference: step 0 -> load_state_dict in place -> step 1 with same AdamW.
    let mut ref_lin = Linear::from_tensors(
        w_init.clone_tensor()?.with_requires_grad(true),
        Some(b_init.clone_tensor()?.with_requires_grad(true)),
    )?;
    let mut ref_opt = AdamW::new(ref_lin.parameters(), adam_cfg);
    ref_opt.zero_grad();
    let l0 = mse_loss(&ref_lin.forward(&x0)?, &y0)?.mul(&half)?;
    let l1 = mse_loss(&ref_lin.forward(&x1)?, &y1)?.mul(&half)?;
    l0.add(&l1)?.backward()?;
    ref_opt.step()?;

    let mut loaded_sd = BTreeMap::new();
    loaded_sd.insert("weight".to_string(), w_loaded.clone_tensor()?);
    loaded_sd.insert("bias".to_string(), b_loaded.clone_tensor()?);
    ref_lin.load_state_dict(&loaded_sd, true)?;

    ref_opt.zero_grad();
    let l0_2 = mse_loss(&ref_lin.forward(&x0)?, &y0)?.mul(&half)?;
    let l1_2 = mse_loss(&ref_lin.forward(&x1)?, &y1)?.mul(&half)?;
    l0_2.add(&l1_2)?.backward()?;
    ref_opt.step()?;
    let ref_w_after = ref_lin.weight().to_f32_vec()?;
    let ref_b_after = ref_lin.bias().expect("bias").to_f32_vec()?;

    let groups = ProcessGroup::init_inproc(2)?;
    let xs = Arc::new(vec![x0, x1]);
    let ys = Arc::new(vec![y0, y1]);
    let res = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let lin = Linear::from_tensors(
            w_init.clone_tensor().unwrap().with_requires_grad(true),
            Some(b_init.clone_tensor().unwrap().with_requires_grad(true)),
        )
        .unwrap();
        let mut fsdp2 = fully_shard(
            lin,
            pg,
            Fsdp2Config {
                offload_policy: Some(CPUOffloadPolicy { pin_memory: true }),
                reshard_after_forward: true,
            },
        )
        .unwrap();

        // Step 0 initializes `self.adamw_opt` bound to the local shard tensors.
        let out0 = fsdp2.forward(&xs[r]).unwrap();
        mse_loss(&out0, &ys[r]).unwrap().backward().unwrap();
        fsdp2.post_backward_reduce_scatter().unwrap();
        fsdp2.step_adamw(adam_cfg).unwrap();

        let ids_before: Vec<(u64, u64)> = fsdp2
            .sharded_params()
            .iter()
            .map(|t| (t.id(), t.storage_id()))
            .collect();

        // Strict load_state_dict error must reshard back to Meta when previously sharded.
        let bad_sd: BTreeMap<String, Tensor> = BTreeMap::new();
        assert!(fsdp2.load_state_dict(&bad_sd, true).is_err());
        assert!(!fsdp2.is_unsharded());
        assert_eq!(fsdp2.live_module_param_bytes(), 0);

        // Valid load_state_dict must copy in-place, preserving shard identity & pinned memory.
        let mut sd = BTreeMap::new();
        sd.insert("weight".to_string(), w_loaded.clone_tensor().unwrap());
        sd.insert("bias".to_string(), b_loaded.clone_tensor().unwrap());
        fsdp2.load_state_dict(&sd, true).unwrap();
        assert!(!fsdp2.is_unsharded());
        assert!(fsdp2.local_shard_is_pinned());

        let ids_after: Vec<(u64, u64)> = fsdp2
            .sharded_params()
            .iter()
            .map(|t| (t.id(), t.storage_id()))
            .collect();
        assert_eq!(
            ids_before, ids_after,
            "load_state_dict must preserve local_param_shard tensor & storage identity"
        );

        // Step 1 AdamW must update the newly loaded shards (not detached pre-load tensors).
        let out1 = fsdp2.forward(&xs[r]).unwrap();
        mse_loss(&out1, &ys[r]).unwrap().backward().unwrap();
        fsdp2.post_backward_reduce_scatter().unwrap();
        fsdp2.step_adamw(adam_cfg).unwrap();

        let final_sd = fsdp2.full_state_dict().unwrap();
        (
            final_sd["weight"].to_f32_vec().unwrap(),
            final_sd["bias"].to_f32_vec().unwrap(),
        )
    });

    assert_eq!(res[0], res[1]);
    assert_close(
        "load_state_dict adamw weight",
        &res[0].0,
        &ref_w_after,
        1e-5,
    );
    assert_close("load_state_dict adamw bias", &res[0].1, &ref_b_after, 1e-5);
    Ok(())
}

#[test]
fn distribute_tensor_2d_duplicate_shard_dim_roundtrips_in_exact_order() -> FireResult<()> {
    let vals: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let full = Tensor::from_f32(&vals, &[8, 3], Device::Cpu)?;
    let meshes = DeviceMesh::init_inproc_2d(2, 2)?;
    let handles: Vec<_> = meshes
        .into_iter()
        .map(|mesh| {
            let t = full.clone_tensor().unwrap();
            thread::spawn(move || {
                let dt = distribute_tensor(&t, &mesh, &[Placement::Shard(0), Placement::Shard(0)])
                    .unwrap();
                assert_eq!(dt.to_local().dims(), &[2, 3]);
                assert_eq!(dt.global_shape().dims(), &[8, 3]);
                dt.full_tensor().unwrap().to_f32_vec().unwrap()
            })
        })
        .collect();
    for h in handles {
        let got = h.join().expect("2d duplicate-shard thread panicked");
        assert_eq!(got, vals);
    }
    Ok(())
}

#[test]
fn fsdp2_forward_error_reshards_when_previously_sharded() -> FireResult<()> {
    let pg = ProcessGroup::init_inproc(1)?.remove(0);
    let lin = Linear::new(4, 3, true, 99, Device::Cpu)?;
    let fsdp2 = fully_shard(
        lin,
        pg,
        Fsdp2Config {
            offload_policy: Some(CPUOffloadPolicy::default()),
            reshard_after_forward: true,
        },
    )?;
    assert!(!fsdp2.is_unsharded());
    assert_eq!(fsdp2.live_module_param_bytes(), 0);

    // Wrong feature width (5 != 4) fails inside `self.module.forward`.
    let bad_x = Tensor::zeros(&[2, 5], DType::F32, Device::Cpu)?;
    assert!(fsdp2.forward(&bad_x).is_err());
    assert!(
        !fsdp2.is_unsharded(),
        "forward error must reshard when module was previously sharded"
    );
    assert_eq!(fsdp2.live_module_param_bytes(), 0);

    // If caller explicitly unsharded beforehand, forward error leaves unsharded state intact.
    fsdp2.unshard()?;
    assert!(fsdp2.is_unsharded());
    assert!(fsdp2.forward(&bad_x).is_err());
    assert!(fsdp2.is_unsharded());
    fsdp2.reshard()?;
    Ok(())
}

#[test]
fn fsdp2_deduplicates_tied_parameters_by_storage_id() -> FireResult<()> {
    struct TiedLinear {
        w: Tensor,
    }

    impl Module for TiedLinear {
        fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
            let h = x.matmul(&self.w.transpose(0, 1)?)?;
            h.matmul(&self.w)
        }

        fn parameters(&self) -> Vec<Tensor> {
            vec![self.w.clone(), self.w.clone()]
        }

        fn named_parameters(&self) -> Vec<(String, Tensor)> {
            vec![
                ("embed.weight".into(), self.w.clone()),
                ("lm_head.weight".into(), self.w.clone()),
            ]
        }
    }

    let w_init = Tensor::deterministic_sin(&[4, 4], 1600.0, 0.4, Device::Cpu)?;
    let x0 = Tensor::deterministic_sin(&[2, 4], 1601.0, 0.7, Device::Cpu)?;
    let x1 = Tensor::deterministic_sin(&[2, 4], 1602.0, 0.7, Device::Cpu)?;
    let y0 = Tensor::deterministic_sin(&[2, 4], 1603.0, 0.5, Device::Cpu)?;
    let y1 = Tensor::deterministic_sin(&[2, 4], 1604.0, 0.5, Device::Cpu)?;
    let half = Tensor::full(&[], 0.5, Device::Cpu)?;

    // Single-rank reference (unique parameter updated once).
    let w_ref = w_init.clone_tensor()?.with_requires_grad(true);
    let ref_m = TiedLinear { w: w_ref.clone() };
    let mut ref_sgd = Sgd::new(vec![w_ref.clone()], 0.05, 0.0, 0.0);
    let l0 = mse_loss(&ref_m.forward(&x0)?, &y0)?.mul(&half)?;
    let l1 = mse_loss(&ref_m.forward(&x1)?, &y1)?.mul(&half)?;
    l0.add(&l1)?.backward()?;
    ref_sgd.step()?;
    let ref_w = w_ref.to_f32_vec()?;

    let groups = ProcessGroup::init_inproc(2)?;
    let xs = Arc::new(vec![x0, x1]);
    let ys = Arc::new(vec![y0, y1]);
    let res = run_ranks(groups, move |pg| {
        let r = pg.rank();
        let m = TiedLinear {
            w: w_init.clone_tensor().unwrap().with_requires_grad(true),
        };
        let fsdp2 = fully_shard(m, pg, Fsdp2Config::default()).unwrap();
        assert_eq!(fsdp2.shards().len(), 1);
        assert_eq!(fsdp2.shards()[0].name(), "embed.weight");
        assert_eq!(fsdp2.shards()[0].aliases(), &["lm_head.weight".to_string()]);
        assert_eq!(fsdp2.full_param_bytes(), 16 * 4);
        assert_eq!(fsdp2.sharded_param_bytes(), 8 * 4);

        let out = fsdp2.forward(&xs[r]).unwrap();
        mse_loss(&out, &ys[r]).unwrap().backward().unwrap();
        fsdp2.post_backward_reduce_scatter().unwrap();

        let grads = fsdp2.full_grad_dict().unwrap();
        assert!(grads["embed.weight"].is_some());
        assert!(grads["lm_head.weight"].is_some());

        fsdp2.step_sgd(0.05, 0.0).unwrap();
        let sd = fsdp2.full_state_dict().unwrap();
        let ew = sd["embed.weight"].to_f32_vec().unwrap();
        let lw = sd["lm_head.weight"].to_f32_vec().unwrap();
        assert_eq!(ew, lw);
        ew
    });
    assert_eq!(res[0], res[1]);
    assert_close("tied weight sgd", &res[0], &ref_w, 1e-5);
    Ok(())
}
