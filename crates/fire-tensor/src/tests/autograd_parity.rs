use fire_types::{DType, Device, FireError, FireResult};

use super::{assert_close_slice, linear_ref, MockCudaGuard};
use crate::{checkpoint, is_grad_enabled, no_grad, NoGradGuard, Tensor};

#[test]
fn linear_fp32_grad_caches_low_w_in_first_order_and_respects_recast_opt_out() -> FireResult<()> {
    let ordinal = 724usize;
    let _guard = MockCudaGuard::install(ordinal)?;
    let dev = Device::Cuda(ordinal);
    let ctx = fire_backend::cuda::ops_dispatch::cuda_context_for_ordinal(ordinal)?;

    let (rows, in_f, out_f) = (4usize, 16usize, 6usize);
    let x_vals: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, rows, in_f, out_f);

    struct RunOut {
        y: Vec<f32>,
        dx: Vec<f32>,
        dw: Vec<f32>,
        active_after_fwd: usize,
        active_after_bwd: usize,
        bwd_allocs: u64,
        bwd_launches: usize,
    }

    for act_dt in [DType::BF16, DType::F16] {
        let low_w_bytes = out_f * in_f * act_dt.byte_size();
        for fp32_out in [false, true] {
            let run_once = |recast_bwd: bool| -> FireResult<RunOut> {
                let x = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?
                    .to_dtype(act_dt)?
                    .with_requires_grad(true);
                let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
                let base_active = ctx.memory_stats().active_bytes;

                let y = x.linear_fp32_grad_2d_with_recast(&w, fp32_out, recast_bwd)?;
                let active_after_fwd = ctx.memory_stats().active_bytes - base_active;
                let dy = Tensor::from_f32(&dy_vals, &[rows, out_f], dev)?.to_dtype(y.dtype())?;
                let allocs_before_bwd = ctx.memory_stats().alloc_calls;
                let launches_before_bwd =
                    fire_backend::cuda::ops_dispatch::mock_cuda_launch_count();

                y.backward_with_grad(dy)?;

                let bwd_launches = fire_backend::cuda::ops_dispatch::mock_cuda_launch_count()
                    - launches_before_bwd;
                let bwd_allocs = ctx.memory_stats().alloc_calls - allocs_before_bwd;
                let active_after_bwd = ctx.memory_stats().active_bytes - base_active;

                let dx = x.grad().expect("activation gradient");
                let dw = w.grad().expect("weight gradient");
                assert_eq!(dx.dtype(), act_dt);
                assert_eq!(dw.dtype(), DType::F32);
                Ok(RunOut {
                    y: y.to_f32_vec()?,
                    dx: dx.to_f32_vec()?,
                    dw: dw.to_f32_vec()?,
                    active_after_fwd,
                    active_after_bwd,
                    bwd_allocs,
                    bwd_launches,
                })
            };

            let cached = run_once(false)?;
            let recast = run_once(true)?;

            assert_eq!(cached.y, recast.y);
            assert_eq!(cached.dx, recast.dx);
            assert_eq!(cached.dw, recast.dw);
            assert_close_slice(&cached.y, &expected.y, 1e-4, "cached y");
            assert_close_slice(&cached.dx, &expected.dx, 1e-4, "cached dx");
            assert_close_slice(&cached.dw, &expected.dw, 1e-4, "cached dw");

            // Cached mode holds `low_w` between forward and backward, skips re-allocating it
            // in backward, and releases it immediately via `release_variables()`.
            assert_eq!(
                cached.active_after_fwd,
                recast.active_after_fwd + low_w_bytes
            );
            assert_eq!(recast.bwd_allocs, cached.bwd_allocs + 1);
            assert_eq!(cached.active_after_bwd, recast.active_after_bwd);

            // Take the minimum single-backward launch delta across trials so concurrent mock
            // CUDA tests (which can only add >= 0 to the global counter) cannot cause flakiness.
            let mut min_cached_launches = usize::MAX;
            let mut min_recast_launches = usize::MAX;
            for _ in 0..16 {
                min_cached_launches = min_cached_launches.min(run_once(false)?.bwd_launches);
                min_recast_launches = min_recast_launches.min(run_once(true)?.bwd_launches);
            }
            assert!(
                min_cached_launches < min_recast_launches,
                "expected cached backward launches ({min_cached_launches}) < recast launches ({min_recast_launches}) for {act_dt:?}, fp32_out={fp32_out}"
            );
        }

        // When `x` does not require grad, `low_w` is dropped immediately even in cached mode.
        let x_frozen = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?.to_dtype(act_dt)?;
        let w_only = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let base_active = ctx.memory_stats().active_bytes;
        let y_cached = x_frozen.linear_fp32_grad_2d_with_recast(&w_only, false, false)?;
        let active_cached = ctx.memory_stats().active_bytes - base_active;
        drop(y_cached);
        let y_recast = x_frozen.linear_fp32_grad_2d_with_recast(&w_only, false, true)?;
        let active_recast = ctx.memory_stats().active_bytes - base_active;
        assert_eq!(active_cached, active_recast);
        y_recast.backward_with_grad(
            Tensor::from_f32(&dy_vals, &[rows, out_f], dev)?.to_dtype(act_dt)?,
        )?;
        assert!(x_frozen.grad().is_none());
        assert_close_slice(
            &w_only.grad().expect("weight-only dw").to_f32_vec()?,
            &expected.dw,
            1e-4,
            "weight-only dw",
        );

        // Cached mode must still detect in-place mutations to the FP32 master weight.
        let x_ver = Tensor::from_f32(&x_vals, &[rows, in_f], dev)?
            .to_dtype(act_dt)?
            .with_requires_grad(true);
        let w_ver = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y_ver = x_ver.linear_fp32_grad_2d_with_recast(&w_ver, false, false)?;
        w_ver.add_scaled_(&Tensor::ones(&[out_f, in_f], DType::F32, dev)?, 0.25)?;
        let dy_ver = Tensor::ones(&[rows, out_f], act_dt, dev)?;
        assert!(matches!(
            y_ver.backward_with_grad(dy_ver),
            Err(FireError::VersionMismatch(_))
        ));

        // Higher-order AD (`create_graph = true`) with `recast_bwd = false` must differentiate
        // through the FP32 master weight, not the detached `saved_low_w`.
        let x_ho1 = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
            .to_dtype(act_dt)?
            .with_requires_grad(true);
        let w_ho1 = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
        let y_ho1 = x_ho1.linear_fp32_grad_2d_with_recast(&w_ho1, false, false)?;
        let gx1_only = crate::autograd::grad_ext(
            &[y_ho1.sum_dims(&[], false)?],
            std::slice::from_ref(&x_ho1),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("1st-order dx with create_graph");
        // For loss = sum(y), dy = 1 and dx = 1 @ W, so d(sum(dx))/dW = [rows, rows] = [2, 2].
        let d_dx_dw = crate::autograd::grad_ext(
            &[gx1_only.sum_dims(&[], false)?],
            std::slice::from_ref(&w_ho1),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("2nd-order d(sum(dx))/dw");
        assert_eq!(d_dx_dw.dtype(), DType::F32);
        assert_eq!(d_dx_dw.to_f32_vec()?, vec![2.0, 2.0]);

        // Full quadratic 2nd-order AD (`loss = sum(y^2)`) must match recast mode and exact math.
        let run_ho_quad = |recast_bwd: bool| -> FireResult<[Vec<f32>; 4]> {
            let x_ho = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75], &[2, 2], dev)?
                .to_dtype(act_dt)?
                .with_requires_grad(true);
            let w_ho = Tensor::from_f32(&[0.5, -1.0], &[1, 2], dev)?.with_requires_grad(true);
            let y_ho = x_ho.linear_fp32_grad_2d_with_recast(&w_ho, true, recast_bwd)?;
            let loss_ho = y_ho.mul(&y_ho)?.sum_dims(&[], false)?;
            let g1 = crate::autograd::grad_ext(
                &[loss_ho],
                &[x_ho.clone(), w_ho.clone()],
                None,
                false,
                true,
                false,
            )?;
            let gx1 = g1[0].as_ref().expect("1st-order dx");
            let gw1 = g1[1].as_ref().expect("1st-order dw");
            let g2_from_dx = crate::autograd::grad_ext(
                &[gx1.sum_dims(&[], false)?],
                &[x_ho.clone(), w_ho.clone()],
                None,
                true,
                false,
                false,
            )?;
            let g2_from_dw = crate::autograd::grad_ext(
                &[gw1.sum_dims(&[], false)?],
                &[x_ho, w_ho],
                None,
                false,
                false,
                false,
            )?;
            let dx_dw = g2_from_dx[1].as_ref().expect("d(sum(dx))/dw");
            let dw_dw = g2_from_dw[1].as_ref().expect("d(sum(dw))/dw");
            assert_eq!(dx_dw.dtype(), DType::F32);
            assert_eq!(dw_dw.dtype(), DType::F32);
            Ok([
                g2_from_dx[0]
                    .as_ref()
                    .expect("d(sum(dx))/dx")
                    .to_f32_vec()?,
                dx_dw.to_f32_vec()?,
                g2_from_dw[0]
                    .as_ref()
                    .expect("d(sum(dw))/dx")
                    .to_f32_vec()?,
                dw_dw.to_f32_vec()?,
            ])
        };

        let ho_cached = run_ho_quad(false)?;
        let ho_recast = run_ho_quad(true)?;
        assert_eq!(ho_cached, ho_recast);
        // X_sum = [1.25, 0.25], W = [0.5, -1.0]:
        //   sum(W) = -0.5, X_sum . W = 0.375
        //   d(sum(dx))/dW_k = 2 * X_sum_k * sum(W) + 2 * (X_sum . W) = [-0.5, 0.5]
        assert_close_slice(&ho_cached[1], &[-0.5, 0.5], 1e-4, "2nd-order d(sum(dx))/dw");
    }

    Ok(())
}

#[test]
fn storage_version_mismatch_via_aliased_view() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let view = x.narrow(0, 0, 1)?;
    let y = x.mul(&x)?;
    let loss = y.sum_dim(0, false)?.sum_dim(0, false)?;

    let delta = Tensor::ones(&[1, 2], DType::F32, Device::Cpu)?;
    view.add_scaled_(&delta, 0.5)?;
    assert_eq!(x.storage_version(), 1);
    assert_eq!(view.storage_version(), 1);

    let err = loss.backward().expect_err("expected VersionMismatch");
    assert!(matches!(err, FireError::VersionMismatch(_)));
    Ok(())
}

#[test]
fn no_grad_guard_nesting() -> FireResult<()> {
    assert!(is_grad_enabled());
    let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = no_grad(|| {
        assert!(!is_grad_enabled());
        let _nested = NoGradGuard::new();
        assert!(!is_grad_enabled());
        x.mul(&x)
    })?;
    assert!(is_grad_enabled());
    assert!(!y.requires_grad());
    Ok(())
}

#[test]
fn autograd_mlp_checkpoint_matches_eager() -> FireResult<()> {
    let make_inputs = || -> FireResult<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let x = Tensor::deterministic_sin(&[2, 4], 1.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let w1 =
            Tensor::deterministic_sin(&[6, 4], 2.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[6], 3.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let nw = Tensor::ones(&[6], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let w2 =
            Tensor::deterministic_sin(&[3, 6], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let targets = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        Ok((x, w1, b1, nw, w2, targets))
    };

    let (x1, w1_a, b1_a, nw_a, w2_a, tgt_a) = make_inputs()?;
    let h1 = x1.matmul(&w1_a.t()?)?.add(&b1_a)?;
    let h2 = h1.silu()?.rms_norm(&nw_a, 1e-5)?;
    let loss_a = h2.matmul(&w2_a.t()?)?.cross_entropy(&tgt_a)?;
    loss_a.backward()?;

    let (x2, w1_b, b1_b, nw_b, w2_b, tgt_b) = make_inputs()?;
    let h2_ckpt = checkpoint(
        |ins| {
            let h = ins[0].matmul(&ins[1].t()?)?.add(&ins[2])?;
            h.silu()?.rms_norm(&ins[3], 1e-5)
        },
        &[x2.clone(), w1_b.clone(), b1_b.clone(), nw_b.clone()],
    )?;
    let loss_b = h2_ckpt.matmul(&w2_b.t()?)?.cross_entropy(&tgt_b)?;
    loss_b.backward()?;

    assert!((loss_a.item_f32()? - loss_b.item_f32()?).abs() < 1e-6);
    for (ga, gb) in [
        (x1.grad(), x2.grad()),
        (w1_a.grad(), w1_b.grad()),
        (b1_a.grad(), b1_b.grad()),
        (nw_a.grad(), nw_b.grad()),
        (w2_a.grad(), w2_b.grad()),
    ] {
        let va = ga.expect("eager grad missing").to_f32_vec()?;
        let vb = gb.expect("checkpoint grad missing").to_f32_vec()?;
        assert_eq!(va.len(), vb.len());
        for (a, b) in va.iter().zip(&vb) {
            assert!((a - b).abs() < 1e-5, "grad mismatch: {a} vs {b}");
        }
    }
    Ok(())
}

#[test]
fn consumed_graph_tracker_cascading_gc_drains_dead_chains_and_keeps_live_siblings() -> FireResult<()>
{
    let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let one = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;

    // 1. Live sibling branch `c = a + x` where `a` is consumed via `b.backward()`.
    let a = x.mul(&x)?;
    let a_id = a.id();
    let b = a.sum_dims(&[], false)?;
    let b_id = b.id();
    let c = a.add(&x)?;
    b.backward()?;
    drop(b);
    drop(a);

    // 2. Deep 40-op consumed chain + partial `grad(&[&loss], &[&mid])` chain across an unconsumed bridge.
    let mut dead_ids: Vec<u64> = vec![b_id];
    for _ in 0..120 {
        let mut cur = x.add(&one)?;
        dead_ids.push(cur.id());
        for _ in 0..39 {
            cur = cur.add(&one)?;
            dead_ids.push(cur.id());
        }
        let loss = cur.sum_dims(&[], false)?;
        dead_ids.push(loss.id());
        loss.backward()?;
    }

    // Partial-graph `grad` stopping at `mid` (unconsumed upstream bridge above `x`).
    {
        let u1 = x.mul(&x)?;
        let mid = u1.add(&one)?;
        let h1 = mid.mul(&mid)?;
        let h2 = h1.add(&one)?;
        dead_ids.push(h1.id());
        dead_ids.push(h2.id());
        let g = crate::autograd::grad(&[&h2], &[&mid], None, false, false)?;
        assert!(g[0].is_some());
    }

    // Force cascading GC while `c` is still alive: all dead chains drain completely, while `a` stays tracked.
    let live_after_gc = crate::autograd::debug_force_consumed_gc_and_len();
    for id in &dead_ids {
        assert!(
            !crate::autograd::debug_consumed_tracker_has_id(*id),
            "Dead consumed node {id} leaked across cascading GC"
        );
    }
    assert!(
        crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` referenced by live sibling `c` must remain tracked"
    );
    assert!(crate::autograd::grad(&[&c], &[&x], None, false, false).is_err());

    // Dropping `c` releases the final reference to `a`; cascading GC removes `a` too.
    drop(c);
    let after_drop_c = crate::autograd::debug_force_consumed_gc_and_len();
    assert!(
        !crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` leaked after live sibling `c` was dropped"
    );
    // Other parallel unit tests share the process-global consumed tracker, so exact
    // monotonic equality `after_drop_c <= live_after_gc` is racy under parallel test runs.
    // Every dead node (`dead_ids`, >4,900 entries) and `a_id` was explicitly verified absent above,
    // and checking `< 512` confirms global tracker cardinality stays bounded far below `dead_ids.len()`.
    assert!(
        live_after_gc < 512 && after_drop_c < 512,
        "Unexpected consumed tracker size after GC: before={live_after_gc}, after={after_drop_c}"
    );
    Ok(())
}

#[test]
fn softcap15_cross_entropy_autograd_parity_cpu_and_mock_cuda() -> FireResult<()> {
    use fire_backend::{CrossEntropyOpts, ReductionMode};

    let _guard = MockCudaGuard::install(761)?;
    let raw_vals = [
        12.0f32, -8.5, 3.25, 19.0, -1.5, 0.75, // row 0
        -4.0, 22.0, 1.0, -11.0, 6.5, 2.0, // row 1 (ignored)
        0.5, -0.25, 7.0, -3.5, 14.0, -6.0, // row 2
        -2.0, 5.0, -9.0, 4.5, 1.25, 8.5, // row 3
    ];
    let tgt_vals = [3i64, -100, 4, 0];

    for (dev, dtypes) in [
        (Device::Cpu, vec![DType::F32, DType::F16, DType::BF16]),
        (Device::Cuda(761), vec![DType::F16, DType::BF16]),
    ] {
        let targets = Tensor::from_i64(&tgt_vals, &[4], dev)?;
        for dt in dtypes {
            let tol = match dt {
                DType::F32 => 1e-4,
                DType::F16 => 2e-2,
                DType::BF16 => 6e-2,
                _ => unreachable!(),
            };
            for &smooth in &[0.0f32, 0.1f32] {
                for &red in &[ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
                    let opts = CrossEntropyOpts {
                        ignore_index: -100,
                        label_smoothing: smooth,
                        reduction: red,
                    };
                    let x_fused = Tensor::from_f32(&raw_vals, &[4, 6], dev)?
                        .to_dtype(dt)?
                        .detach()
                        .with_requires_grad(true);
                    let x_ref = x_fused.detach().clone_tensor()?.with_requires_grad(true);

                    let loss_fused = x_fused.softcap15_cross_entropy(&targets, opts)?;
                    let cap = Tensor::full(&[1], 15.0, dev)?;
                    let capped_ref = x_ref.to_dtype(DType::F32)?.div(&cap)?.tanh()?.mul(&cap)?;
                    let loss_ref = capped_ref.cross_entropy_ext(&targets, opts)?;

                    assert_eq!(loss_fused.dtype(), DType::F32);
                    assert_close_slice(
                        &loss_fused.to_f32_vec()?,
                        &loss_ref.to_f32_vec()?,
                        1e-3,
                        "softcap15_ce fwd",
                    );

                    if red == ReductionMode::None {
                        let w = Tensor::from_f32(&[0.5, 1.25, -0.75, 2.0], &[4], dev)?;
                        loss_fused.mul(&w)?.sum_dims(&[], false)?.backward()?;
                        loss_ref.mul(&w)?.sum_dims(&[], false)?.backward()?;
                    } else {
                        loss_fused.backward()?;
                        loss_ref.backward()?;
                    }

                    let gf = x_fused.grad().expect("fused grad");
                    let gr = x_ref.grad().expect("ref grad");
                    assert_eq!(gf.dtype(), dt);
                    let gf_vec = gf.to_f32_vec()?;
                    assert!(gf_vec[6..12].iter().all(|&v| v == 0.0));
                    assert_close_slice(&gf_vec, &gr.to_f32_vec()?, tol, "softcap15_ce bwd");
                }
            }
        }
    }

    // Validation errors.
    let bad_opts = CrossEntropyOpts {
        ignore_index: -100,
        label_smoothing: 1.5,
        reduction: ReductionMode::Mean,
    };
    let x_ok = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
    let t_ok = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    assert!(matches!(
        x_ok.softcap15_cross_entropy(&t_ok, bad_opts),
        Err(FireError::InvalidArgument(_))
    ));
    let t_bad = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
    assert!(matches!(
        x_ok.softcap15_cross_entropy(&t_bad, CrossEntropyOpts::default()),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn embedding_cast_preserves_fp32_master_grad_cpu_and_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(762)?;
    let (vocab, dim) = (8usize, 16usize);
    let idx_vals = [2i64, 5, 2, 0, 7, 5];

    for dev in [Device::Cpu, Device::Cuda(762)] {
        let idx = Tensor::from_i64(&idx_vals, &[2, 3], dev)?;
        let go_cpu = Tensor::deterministic_sin(&[2, 3, dim], 9.0, 0.5, Device::Cpu)?;
        let go = if dev == Device::Cpu {
            go_cpu
        } else {
            go_cpu.to_device(dev)?
        };
        let w_cpu = Tensor::deterministic_sin(&[vocab, dim], 3.0, 0.4, Device::Cpu)?;

        for (out_dt, tol) in [(DType::F16, 5e-3f32), (DType::BF16, 4e-2f32)] {
            let w_fused = (if dev == Device::Cpu {
                w_cpu.clone_tensor()?
            } else {
                w_cpu.to_device(dev)?
            })
            .detach()
            .with_requires_grad(true);
            let w_ref = w_fused.detach().clone_tensor()?.with_requires_grad(true);

            let y_fused = w_fused.embedding_cast(&idx, out_dt)?;
            let y_ref = w_ref.embedding(&idx)?.to_dtype(out_dt)?;
            assert_eq!(y_fused.dtype(), out_dt);
            assert_close_slice(
                &y_fused.to_f32_vec()?,
                &y_ref.to_f32_vec()?,
                tol,
                "embed_cast fwd",
            );

            let go_dt = go.to_dtype(out_dt)?;
            y_fused.backward_with_grad(go_dt.clone_tensor()?)?;
            y_ref.backward_with_grad(go_dt)?;

            let gw_fused = w_fused.grad().expect("fused weight grad");
            let gw_ref = w_ref.grad().expect("ref weight grad");
            assert_eq!(gw_fused.dtype(), DType::F32);
            assert_close_slice(
                &gw_fused.to_f32_vec()?,
                &gw_ref.to_f32_vec()?,
                tol,
                "embed_cast bwd",
            );
        }
    }
    Ok(())
}

#[test]
fn qkv_linear_fp32_grad_matches_three_separate_linears_and_partial_grads() -> FireResult<()> {
    let _guard = MockCudaGuard::install(763)?;
    let dev = Device::Cuda(763);
    let (b, t, d, dq, dk, dv) = (2usize, 3usize, 16usize, 12usize, 8usize, 8usize);

    let x_cpu = Tensor::deterministic_sin(&[b, t, d], 1.0, 0.5, Device::Cpu)?;
    let wq_cpu = Tensor::deterministic_sin(&[dq, d], 2.0, 0.4, Device::Cpu)?;
    let wk_cpu = Tensor::deterministic_sin(&[dk, d], 3.0, 0.4, Device::Cpu)?;
    let wv_cpu = Tensor::deterministic_sin(&[dv, d], 4.0, 0.4, Device::Cpu)?;
    let gq_cpu = Tensor::deterministic_sin(&[b, t, dq], 5.0, 0.3, Device::Cpu)?;
    let gk_cpu = Tensor::deterministic_sin(&[b, t, dk], 6.0, 0.3, Device::Cpu)?;
    let gv_cpu = Tensor::deterministic_sin(&[b, t, dv], 7.0, 0.3, Device::Cpu)?;

    // CPU rejects qkv_linear_fp32_grad cleanly.
    assert!(matches!(
        x_cpu
            .to_dtype(DType::F16)?
            .qkv_linear_fp32_grad(&wq_cpu, &wk_cpu, &wv_cpu),
        Err(FireError::DeviceMismatch(_))
    ));

    for (act_dt, tol) in [(DType::F16, 2e-2f32), (DType::BF16, 6e-2f32)] {
        let x1 = x_cpu
            .to_device(dev)?
            .to_dtype(act_dt)?
            .detach()
            .with_requires_grad(true);
        let wq1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wk1 = wk_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wv1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);

        let x2 = x1.detach().clone_tensor()?.with_requires_grad(true);
        let wq2 = wq1.detach().clone_tensor()?.with_requires_grad(true);
        let wk2 = wk1.detach().clone_tensor()?.with_requires_grad(true);
        let wv2 = wv1.detach().clone_tensor()?.with_requires_grad(true);

        let (q1, k1, v1) = x1.qkv_linear_fp32_grad(&wq1, &wk1, &wv1)?;
        let q2 = x2.linear_fp32_grad(&wq2, false)?;
        let k2 = x2.linear_fp32_grad(&wk2, false)?;
        let v2 = x2.linear_fp32_grad(&wv2, false)?;

        assert_eq!(
            (q1.dtype(), k1.dtype(), v1.dtype()),
            (act_dt, act_dt, act_dt)
        );
        assert_close_slice(&q1.to_f32_vec()?, &q2.to_f32_vec()?, tol, "qkv fwd q");
        assert_close_slice(&k1.to_f32_vec()?, &k2.to_f32_vec()?, tol, "qkv fwd k");
        assert_close_slice(&v1.to_f32_vec()?, &v2.to_f32_vec()?, tol, "qkv fwd v");

        let gq = gq_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let gk = gk_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let gv = gv_cpu.to_device(dev)?.to_dtype(act_dt)?;
        let loss1 = q1
            .mul(&gq)?
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k1.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v1.mul(&gv)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
        let loss2 = q2
            .mul(&gq)?
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k2.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v2.mul(&gv)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
        loss1.backward()?;
        loss2.backward()?;

        assert_eq!(x1.grad().as_ref().unwrap().dtype(), act_dt);
        assert_eq!(wq1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_eq!(wk1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_eq!(wv1.grad().as_ref().unwrap().dtype(), DType::F32);
        assert_close_slice(
            &x1.grad().unwrap().to_f32_vec()?,
            &x2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dx",
        );
        assert_close_slice(
            &wq1.grad().unwrap().to_f32_vec()?,
            &wq2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwq",
        );
        assert_close_slice(
            &wk1.grad().unwrap().to_f32_vec()?,
            &wk2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwk",
        );
        assert_close_slice(
            &wv1.grad().unwrap().to_f32_vec()?,
            &wv2.grad().unwrap().to_f32_vec()?,
            tol,
            "qkv dwv",
        );
    }

    // Partial requires_grad + zero-grad branch (loss uses only Q and V; K branch is unused).
    let xp1 = x_cpu
        .to_device(dev)?
        .to_dtype(DType::F16)?
        .detach()
        .with_requires_grad(true);
    let wqp1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let wkp1 = wk_cpu.to_device(dev)?.detach(); // requires_grad = false
    let wvp1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let xp2 = xp1.detach().clone_tensor()?.with_requires_grad(true);
    let wqp2 = wqp1.detach().clone_tensor()?.with_requires_grad(true);
    let wvp2 = wvp1.detach().clone_tensor()?.with_requires_grad(true);

    let (qp1, _kp1, vp1) = xp1.qkv_linear_fp32_grad(&wqp1, &wkp1, &wvp1)?;
    let qp2 = xp2.linear_fp32_grad(&wqp2, false)?;
    let vp2 = xp2.linear_fp32_grad(&wvp2, false)?;

    let gq16 = gq_cpu.to_device(dev)?.to_dtype(DType::F16)?;
    let gv16 = gv_cpu.to_device(dev)?.to_dtype(DType::F16)?;
    qp1.mul(&gq16)?
        .to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&vp1.mul(&gv16)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;
    qp2.mul(&gq16)?
        .to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&vp2.mul(&gv16)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;

    assert!(wkp1.grad().is_none());
    assert_close_slice(
        &xp1.grad().unwrap().to_f32_vec()?,
        &xp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dx",
    );
    assert_close_slice(
        &wqp1.grad().unwrap().to_f32_vec()?,
        &wqp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dwq",
    );
    assert_close_slice(
        &wvp1.grad().unwrap().to_f32_vec()?,
        &wvp2.grad().unwrap().to_f32_vec()?,
        2e-2,
        "partial dwv",
    );
    Ok(())
}

#[test]
fn qk_rope_rms_norm_autograd_parity_gqa_and_conj_cpu_and_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(764)?;
    let (b, t, hq, hk, d) = (2usize, 3usize, 6usize, 2usize, 128usize);

    let q_cpu = Tensor::deterministic_sin(&[b, t, hq, d], 11.0, 0.5, Device::Cpu)?;
    let k_cpu = Tensor::deterministic_sin(&[b, t, hk, d], 17.0, 0.5, Device::Cpu)?;
    let cos_cpu = Tensor::deterministic_sin(&[1, t + 2, 1, d / 2], 23.0, 0.7, Device::Cpu)?;
    let sin_cpu = Tensor::deterministic_sin(&[1, t + 2, 1, d / 2], 29.0, 0.7, Device::Cpu)?;
    let gq_cpu = Tensor::deterministic_sin(&[b, t, hq, d], 31.0, 0.4, Device::Cpu)?;
    let gk_cpu = Tensor::deterministic_sin(&[b, t, hk, d], 37.0, 0.4, Device::Cpu)?;

    for (dev, dtypes) in [
        (Device::Cpu, vec![DType::F32, DType::F16]),
        (Device::Cuda(764), vec![DType::F32, DType::F16, DType::BF16]),
    ] {
        for dt in dtypes {
            let tol = match dt {
                DType::F32 => 1e-5,
                DType::F16 => 5e-3,
                DType::BF16 => 3e-2,
                _ => unreachable!(),
            };
            let cos = (if dev == Device::Cpu {
                cos_cpu.clone_tensor()?
            } else {
                cos_cpu.to_device(dev)?
            })
            .to_dtype(dt)?
            .narrow(1, 2, t)?;
            let sin = (if dev == Device::Cpu {
                sin_cpu.clone_tensor()?
            } else {
                sin_cpu.to_device(dev)?
            })
            .to_dtype(dt)?
            .narrow(1, 2, t)?;
            let gq = (if dev == Device::Cpu {
                gq_cpu.clone_tensor()?
            } else {
                gq_cpu.to_device(dev)?
            })
            .to_dtype(dt)?;
            let gk = (if dev == Device::Cpu {
                gk_cpu.clone_tensor()?
            } else {
                gk_cpu.to_device(dev)?
            })
            .to_dtype(dt)?;

            for conj in [false, true] {
                let q1 = (if dev == Device::Cpu {
                    q_cpu.clone_tensor()?
                } else {
                    q_cpu.to_device(dev)?
                })
                .to_dtype(dt)?
                .detach()
                .with_requires_grad(true);
                let k1 = (if dev == Device::Cpu {
                    k_cpu.clone_tensor()?
                } else {
                    k_cpu.to_device(dev)?
                })
                .to_dtype(dt)?
                .detach()
                .with_requires_grad(true);
                let q2 = q1.detach().clone_tensor()?.with_requires_grad(true);
                let k2 = k1.detach().clone_tensor()?.with_requires_grad(true);

                let (yq1, yk1) = q1.qk_rope_rms_norm(&k1, &cos, &sin, 1e-6, 1.15, 0.85, conj)?;
                let yq2 = q2.rope_rms_norm(&cos, &sin, 1e-6, 1.15, conj)?;
                let yk2 = k2.rope_rms_norm(&cos, &sin, 1e-6, 0.85, conj)?;

                assert_close_slice(&yq1.to_f32_vec()?, &yq2.to_f32_vec()?, tol, "qk_rope fwd q");
                assert_close_slice(&yk1.to_f32_vec()?, &yk2.to_f32_vec()?, tol, "qk_rope fwd k");

                yq1.mul(&gq)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?
                    .add(&yk1.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
                    .backward()?;
                yq2.mul(&gq)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?
                    .add(&yk2.mul(&gk)?.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
                    .backward()?;

                assert_close_slice(
                    &q1.grad().unwrap().to_f32_vec()?,
                    &q2.grad().unwrap().to_f32_vec()?,
                    tol,
                    "qk_rope dq",
                );
                assert_close_slice(
                    &k1.grad().unwrap().to_f32_vec()?,
                    &k2.grad().unwrap().to_f32_vec()?,
                    tol,
                    "qk_rope dk",
                );
            }
        }
    }
    Ok(())
}
