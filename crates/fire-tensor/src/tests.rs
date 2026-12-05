//! Unit tests for zero-copy views, storage versioning, autograd, and activation checkpointing.

use fire_types::{DType, Device, FireError, FireResult};

use crate::{checkpoint, is_grad_enabled, no_grad, NoGradGuard, Tensor};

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
