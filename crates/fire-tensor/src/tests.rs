//! Unit tests for zero-copy views, storage versioning, autograd, and activation checkpointing.

use fire_types::{DType, Device, FireError, FireResult};

use crate::{checkpoint, is_grad_enabled, no_grad, NoGradGuard, Tensor};

#[test]
fn linear_fp32_grad_requires_cuda() -> FireResult<()> {
    let x = Tensor::ones(&[2, 3], DType::F16, Device::Cpu)?;
    let w = Tensor::ones(&[1, 3], DType::F32, Device::Cpu)?;
    assert!(matches!(
        x.linear_fp32_grad(&w, false),
        Err(FireError::DeviceMismatch(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn linear_fp32_grad_preserves_weight_sums_between_half_values() -> FireResult<()> {
    let dev = Device::Cuda(0);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&[2048., 2., 1., 3.], &[2, 2], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[1., 2.], &[1, 2], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_eq!(y.to_f32_vec()?, vec![2052., 7.]);
        y.backward_with_grad(Tensor::ones(&[2, 1], y.dtype(), dev)?)?;
        let dx = x.grad().expect("activation gradient");
        let dw = w.grad().expect("weight gradient");
        assert_eq!(dx.dtype(), DType::F16);
        assert_eq!(dx.to_f32_vec()?, vec![1., 2., 1., 2.]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_eq!(dw.to_f32_vec()?, vec![2049., 5.]);
    }
    Ok(())
}

#[test]
fn view_aliasing_and_bounds() -> FireResult<()> {
    let base = Tensor::from_f32(
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        &[4, 3],
        Device::Cpu,
    )?;
    assert!(!base.is_view());
    assert!(base.is_contiguous());
    assert_eq!(base.storage_numel(), 12);

    let narrowed = base.narrow(0, 1, 2)?;
    assert!(narrowed.is_view());
    assert_eq!(narrowed.storage_id(), base.storage_id());
    assert_eq!(narrowed.storage_offset(), 3);
    assert_eq!(narrowed.dims(), &[2, 3]);
    assert_eq!(narrowed.strides().as_slice(), &[3, 1]);
    assert!(narrowed.is_contiguous());
    assert_eq!(narrowed.to_f32_vec()?, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

    let reshaped = narrowed.reshape(&[6])?;
    assert!(reshaped.is_view());
    assert_eq!(reshaped.storage_id(), base.storage_id());
    assert_eq!(reshaped.storage_offset(), 3);

    let transposed = base.transpose(0, 1)?;
    assert!(transposed.is_view());
    assert!(!transposed.is_contiguous());
    assert_eq!(transposed.storage_id(), base.storage_id());
    assert_eq!(transposed.strides().as_slice(), &[1, 3]);

    let expanded = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?.expand(&[4, 3])?;
    assert!(expanded.is_view());
    assert_eq!(expanded.strides().as_slice(), &[0, 1]);
    assert_eq!(expanded.storage_numel(), 3);

    let err = base.narrow(0, 3, 2).expect_err("expected OutOfBounds");
    assert!(matches!(err, FireError::OutOfBounds(_)));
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
fn dtype_f16_bf16_roundtrip_and_meta_dry_run() -> FireResult<()> {
    let vals = [0.0f32, 1.5, -2.25, 0.125];
    let t = Tensor::from_f32(&vals, &[2, 2], Device::Cpu)?;
    let f16_back = t.to_dtype(DType::F16)?.to_f32_vec()?;
    let bf16_back = t.to_dtype(DType::BF16)?.to_f32_vec()?;
    for ((&orig, &h), &b) in vals.iter().zip(&f16_back).zip(&bf16_back) {
        assert!((orig - h).abs() < 1e-3);
        assert!((orig - b).abs() < 1e-2);
    }

    let mx = Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mw = Tensor::ones(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mb = Tensor::zeros(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let my = mx
        .layer_norm(&mw, &mb, 1e-5)?
        .sum_dim(1, false)?
        .sum_dim(0, false)?;
    my.backward()?;
    assert!(mx.grad().is_some());
    assert!(mw.grad().is_some());
    assert!(mb.grad().is_some());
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
