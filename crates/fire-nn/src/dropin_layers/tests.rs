use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use super::*;

fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
            (g - e).abs()
        );
    }
}

#[test]
fn activations_and_shrinkages_forward_and_backward() -> FireResult<()> {
    let x =
        Tensor::from_f64(&[-2.0, -0.3, 0.2, 1.5, 8.0], &[5], Device::Cpu)?.with_requires_grad(true);
    let y = relu6(&x)?;
    assert_close("relu6", &y.to_f64_vec()?, &[0.0, 0.0, 0.2, 1.5, 6.0], 1e-12);
    y.sum_dims(&[], false)?.backward()?;
    let gx = x
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "relu6 grad",
        &gx.to_f64_vec()?,
        &[0.0, 0.0, 1.0, 1.0, 0.0],
        1e-12,
    );

    let x2 = Tensor::from_f64(&[-2.0, -0.5, 0.3, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
    let hs = hardshrink(&x2, 0.5)?;
    assert_close(
        "hardshrink",
        &hs.to_f64_vec()?,
        &[-2.0, 0.0, 0.0, 1.5],
        1e-12,
    );
    hs.sum_dims(&[], false)?.backward()?;
    let gx2 = x2
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "hardshrink grad",
        &gx2.to_f64_vec()?,
        &[1.0, 0.0, 0.0, 1.0],
        1e-12,
    );

    let x3 = Tensor::from_f64(&[-2.0, -0.5, 0.3, 1.5], &[4], Device::Cpu)?.with_requires_grad(true);
    let ss = softshrink(&x3, 0.5)?;
    assert_close(
        "softshrink",
        &ss.to_f64_vec()?,
        &[-1.5, 0.0, 0.0, 1.0],
        1e-12,
    );
    ss.sum_dims(&[], false)?.backward()?;
    let gx3 = x3
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "softshrink grad",
        &gx3.to_f64_vec()?,
        &[1.0, 0.0, 0.0, 1.0],
        1e-12,
    );

    let x4 = Tensor::from_f64(&[-1.0, 0.0, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let rr_eval = rrelu(&x4, 0.1, 0.3, false, None)?;
    assert_close(
        "rrelu eval",
        &rr_eval.to_f64_vec()?,
        &[-0.2, 0.0, 2.0],
        1e-12,
    );
    let th = threshold(&x4, 0.0, -5.0)?;
    assert_close("threshold", &th.to_f64_vec()?, &[-5.0, -5.0, 2.0], 1e-12);
    let sm = softmin(&x4, 0)?;
    let sm_ref = x4.neg()?.softmax(0)?;
    assert_close("softmin", &sm.to_f64_vec()?, &sm_ref.to_f64_vec()?, 1e-12);
    Ok(())
}

#[test]
fn lazy_modules_materialize_on_first_forward() -> FireResult<()> {
    let lin = LazyLinear::new(4, true, 42, Device::Cpu)?;
    assert!(!lin.is_initialized());
    assert!(lin.parameters().is_empty());

    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y = lin.forward(&x)?;
    assert!(lin.is_initialized());
    assert_eq!(lin.in_features(), Some(3));
    assert_eq!(y.dims(), &[2, 4]);
    assert_eq!(lin.parameters().len(), 2);

    let bn = LazyBatchNorm2d::new(1e-5, 0.1, Device::Cpu)?;
    let img = Tensor::deterministic_sin(&[2, 3, 4, 4], 1.0, 1.0, Device::Cpu)?;
    let out_bn = bn.forward(&img)?;
    assert!(bn.is_initialized());
    assert_eq!(bn.num_features(), Some(3));
    assert_eq!(out_bn.dims(), &[2, 3, 4, 4]);
    Ok(())
}

#[test]
fn lp_pool_fractional_pool_unpool_and_pad3d() -> FireResult<()> {
    // LPPool1d with ceil_mode=true matches PyTorch 2.14.1 partial-window border scaling:
    // [1, 2, 3], k=2, s=2, p=2 -> [sqrt(1+4), sqrt(2 * 3^2)] = [sqrt(5), sqrt(18)]
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0], &[1, 1, 3], Device::Cpu)?.with_requires_grad(true);
    let y = lp_pool1d(&x, 2.0, 2, Some(2), true)?;
    assert_close(
        "lp_pool1d",
        &y.to_f64_vec()?,
        &[5.0_f64.sqrt(), 18.0_f64.sqrt()],
        1e-12,
    );
    y.sum_dims(&[], false)?.backward()?;
    let gx = x
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "lp_pool1d grad",
        &gx.to_f64_vec()?,
        &[1.0 / 5.0_f64.sqrt(), 2.0 / 5.0_f64.sqrt(), 2.0_f64.sqrt()],
        1e-12,
    );

    // FractionalMaxPool2d with deterministic random_samples + backward
    let img = Tensor::from_f64(
        &(1..=16).map(|v| v as f64).collect::<Vec<_>>(),
        &[1, 1, 4, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let samples = Tensor::from_f64(&[0.5, 0.5], &[1, 1, 2], Device::Cpu)?;
    let (f_out, f_idx) = fractional_max_pool2d(&img, [2, 2], [2, 2], Some(&samples))?;
    assert_eq!(f_out.dims(), &[1, 1, 2, 2]);
    assert_eq!(f_idx.dims(), &[1, 1, 2, 2]);
    f_out.sum_dims(&[], false)?.backward()?;
    let g_img = img
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    let sum_g: f64 = g_img.to_f64_vec()?.iter().sum();
    assert!((sum_g - 4.0).abs() < 1e-12);

    // MaxUnpool1d round-trip + gather backward
    let u_in = Tensor::from_f64(&[10.0, 20.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
    let u_idx = Tensor::from_i64(&[1, 3], &[1, 1, 2], Device::Cpu)?;
    let unpooled = max_unpool1d(&u_in, &u_idx, 2, Some(2), 0, Some(4))?;
    assert_close(
        "max_unpool1d",
        &unpooled.to_f64_vec()?,
        &[0.0, 10.0, 0.0, 20.0],
        1e-12,
    );
    let w = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4], Device::Cpu)?;
    unpooled.mul(&w)?.sum_dims(&[], false)?.backward()?;
    let gu = u_in
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close("max_unpool1d grad", &gu.to_f64_vec()?, &[2.0, 4.0], 1e-12);

    // pad3d_mode reflect + backward
    let vol = Tensor::from_f64(
        &(0..8).map(|v| v as f64).collect::<Vec<_>>(),
        &[1, 1, 2, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let padded = pad3d_mode(&vol, [1, 1, 1, 1, 1, 1], "reflect", 0.0)?;
    assert_eq!(padded.dims(), &[1, 1, 4, 4, 4]);
    padded.sum_dims(&[], false)?.backward()?;
    assert!(vol.grad().is_some());
    Ok(())
}

#[test]
fn margin_and_triplet_distance_losses_parity() -> FireResult<()> {
    // soft_margin_loss
    let x = Tensor::from_f64(&[0.5, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?;
    let sml = soft_margin_loss(&x, &y, ReductionMode::Mean)?;
    let expected_sml = (1.0 + (-0.5_f64).exp()).ln();
    assert_close("soft_margin", &sml.to_f64_vec()?, &[expected_sml], 1e-12);

    // multi_margin_loss
    let logits =
        Tensor::from_f64(&[0.1, 0.2, 0.4, 0.8], &[1, 4], Device::Cpu)?.with_requires_grad(true);
    let tgt = Tensor::from_i64(&[3], &[1], Device::Cpu)?;
    let mml = multi_margin_loss(&logits, &tgt, 1, 1.0, None, ReductionMode::Mean)?;
    let exp_mml = ((1.0 - 0.8 + 0.1) + (1.0 - 0.8 + 0.2) + (1.0 - 0.8 + 0.4)) / 4.0;
    assert_close("multi_margin", &mml.to_f64_vec()?, &[exp_mml], 1e-12);
    mml.backward()?;
    assert!(logits.grad().is_some());

    // multilabel_margin_loss
    let ml_x =
        Tensor::from_f64(&[0.1, 0.2, 0.4, 0.8], &[1, 4], Device::Cpu)?.with_requires_grad(true);
    let ml_t = Tensor::from_i64(&[3, 0, -1, 1], &[1, 4], Device::Cpu)?;
    let ml_loss = multilabel_margin_loss(&ml_x, &ml_t, ReductionMode::Mean)?;
    // Positive targets: {3 (0.8), 0 (0.1)}; non-targets: {1 (0.2), 2 (0.4)}
    let exp_ml =
        ((1.0 - (0.8 - 0.2)) + (1.0 - (0.8 - 0.4)) + (1.0 - (0.1 - 0.2)) + (1.0 - (0.1 - 0.4)))
            / 4.0;
    assert_close(
        "multilabel_margin",
        &ml_loss.to_f64_vec()?,
        &[exp_ml],
        1e-12,
    );
    ml_loss.backward()?;
    let gml = ml_x
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    // Each positive class appeared in 2 active terms (-2/4 = -0.5); each non-target in 2 (+2/4 = +0.5)
    assert_close(
        "multilabel_margin grad",
        &gml.to_f64_vec()?,
        &[-0.5, 0.5, 0.5, -0.5],
        1e-12,
    );

    // triplet_margin_with_distance_loss with custom L1 distance and swap=true
    let a = Tensor::from_f64(&[0.0, 0.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let p = Tensor::from_f64(&[1.0, 0.0], &[1, 2], Device::Cpu)?;
    let n = Tensor::from_f64(&[1.2, 0.0], &[1, 2], Device::Cpu)?;
    let l1_dist: &dyn Fn(&Tensor, &Tensor) -> FireResult<Tensor> =
        &|u: &Tensor, v: &Tensor| u.sub(v)?.abs()?.sum_dim(-1, false);
    let tloss = triplet_margin_with_distance_loss(
        &a,
        &p,
        &n,
        Some(l1_dist),
        1.0,
        true,
        ReductionMode::Mean,
    )?;
    // d(a,p)=1.0, d(a,n)=1.2, d(p,n)=0.2 -> swap picks min(1.2, 0.2) = 0.2 -> 1.0 - 0.2 + 1.0 = 1.8
    assert_close("triplet custom swap", &tloss.to_f64_vec()?, &[1.8], 1e-12);
    Ok(())
}

#[test]
fn lp_pool_1d_2d_3d_ceil_mode_and_negative_inputs_pytorch_parity() -> FireResult<()> {
    // 1D: ceil_mode=true border scaling on [1, 2, 3, 4, 5], p=2, k=2, s=2 -> [sqrt(5), 5, sqrt(50)]
    let x1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5], Device::Cpu)?
        .with_requires_grad(true);
    let lp1_p2 = LPPool1d::new(2.0, 2, Some(2), true)?;
    let y1 = lp1_p2.forward(&x1)?;
    assert_close(
        "lp1d ceil p=2",
        &y1.to_f64_vec()?,
        &[5.0_f64.sqrt(), 5.0, 50.0_f64.sqrt()],
        1e-12,
    );
    y1.sum_dims(&[], false)?.backward()?;
    let gx1 = x1
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "lp1d ceil p=2 grad",
        &gx1.to_f64_vec()?,
        &[
            1.0 / 5.0_f64.sqrt(),
            2.0 / 5.0_f64.sqrt(),
            0.6,
            0.8,
            2.0_f64.sqrt(),
        ],
        1e-12,
    );

    // 1D: negative inputs with odd p=1.0 and ceil_mode=true -> [-3, -1, -10], grad [1, 1, 1, 1, 2]
    let x1n = Tensor::from_f64(&[-1.0, -2.0, 3.0, -4.0, -5.0], &[1, 1, 5], Device::Cpu)?
        .with_requires_grad(true);
    let lp1_p1 = LPPool1d::new(1.0, 2, Some(2), true)?;
    let y1n = lp1_p1.forward(&x1n)?;
    assert_close(
        "lp1d neg p=1",
        &y1n.to_f64_vec()?,
        &[-3.0, -1.0, -10.0],
        1e-12,
    );
    y1n.sum_dims(&[], false)?.backward()?;
    let gx1n = x1n
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close(
        "lp1d neg p=1 grad",
        &gx1n.to_f64_vec()?,
        &[1.0, 1.0, 1.0, 1.0, 2.0],
        1e-12,
    );

    // 1D: zero-sum window with p=1.0 and p=2.0 yields exact 0.0 output and 0.0 gradient.
    let xz1 = Tensor::from_f64(&[-2.0, 2.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
    let yz1 = lp_pool1d(&xz1, 1.0, 2, Some(2), false)?;
    assert_close("lp1d zero-sum p=1", &yz1.to_f64_vec()?, &[0.0], 1e-12);
    yz1.sum_dims(&[], false)?.backward()?;
    assert_close(
        "lp1d zero-sum p=1 grad",
        &xz1.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0, 0.0],
        1e-12,
    );

    let xz2 = Tensor::from_f64(&[0.0, 0.0, 3.0], &[1, 1, 3], Device::Cpu)?.with_requires_grad(true);
    let yz2 = lp_pool1d(&xz2, 2.0, 2, Some(2), true)?;
    assert_close(
        "lp1d zero-sum p=2",
        &yz2.to_f64_vec()?,
        &[0.0, 18.0_f64.sqrt()],
        1e-12,
    );
    yz2.sum_dims(&[], false)?.backward()?;
    assert_close(
        "lp1d zero-sum p=2 grad",
        &xz2.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[0.0, 0.0, 2.0_f64.sqrt()],
        1e-12,
    );

    // 1D: odd p=3.0 preserves signed cube inside sum (positive sum [-1, 2] -> 7^(1/3),
    // negative sum [-1, -2] -> NaN) and fractional p=1.5 on negative inputs -> NaN.
    let x3p = Tensor::from_f64(&[-1.0, 2.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
    let y3p = lp_pool1d(&x3p, 3.0, 2, Some(2), false)?;
    assert_close(
        "lp1d p=3 mixed",
        &y3p.to_f64_vec()?,
        &[7.0_f64.cbrt()],
        1e-12,
    );
    y3p.sum_dims(&[], false)?.backward()?;
    let g_factor = 7.0_f64.powf(-2.0 / 3.0);
    assert_close(
        "lp1d p=3 mixed grad",
        &x3p.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[g_factor, 4.0 * g_factor],
        1e-12,
    );
    let x3n = Tensor::from_f64(&[-1.0, -2.0], &[1, 1, 2], Device::Cpu)?;
    assert!(lp_pool1d(&x3n, 3.0, 2, Some(2), false)?.to_f64_vec()?[0].is_nan());
    assert!(lp_pool1d(&x3n, 1.5, 2, Some(2), false)?.to_f64_vec()?[0].is_nan());

    // 2D: ceil_mode=true on 3x3 for p=2.0 and negative inputs with p=1.0
    let x2 = Tensor::from_f64(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        &[1, 1, 3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let y2 = LPPool2d::new(2.0, [2, 2], Some([2, 2]), true)?.forward(&x2)?;
    assert_close(
        "lp2d ceil p=2",
        &y2.to_f64_vec()?,
        &[46.0_f64.sqrt(), 90.0_f64.sqrt(), 226.0_f64.sqrt(), 18.0],
        1e-12,
    );
    y2.sum_dims(&[], false)?.backward()?;
    assert_close(
        "lp2d ceil p=2 grad",
        &x2.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[
            1.0 / 46.0_f64.sqrt(),
            2.0 / 46.0_f64.sqrt(),
            6.0 / 90.0_f64.sqrt(),
            4.0 / 46.0_f64.sqrt(),
            5.0 / 46.0_f64.sqrt(),
            12.0 / 90.0_f64.sqrt(),
            14.0 / 226.0_f64.sqrt(),
            16.0 / 226.0_f64.sqrt(),
            2.0,
        ],
        1e-12,
    );

    let x2n = Tensor::from_f64(
        &[-1.0, -2.0, -3.0, 4.0, -5.0, -6.0, -7.0, 8.0, -9.0],
        &[1, 1, 3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let y2n = LPPool2d::new(1.0, [2, 2], Some([2, 2]), true)?.forward(&x2n)?;
    assert_close(
        "lp2d ceil neg p=1",
        &y2n.to_f64_vec()?,
        &[-4.0, -18.0, 2.0, -36.0],
        1e-12,
    );
    y2n.sum_dims(&[], false)?.backward()?;
    assert_close(
        "lp2d ceil neg p=1 grad",
        &x2n.grad()
            .ok_or_else(|| FireError::BackendError("missing grad".into()))?
            .to_f64_vec()?,
        &[1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0],
        1e-12,
    );

    // 3D: ceil_mode=true on 3x3x3 for p=2.0 and alternating signed inputs for p=1.0
    let x3_vals: Vec<f64> = (1..=27).map(|v| v as f64).collect();
    let x3 = Tensor::from_f64(&x3_vals, &[1, 1, 3, 3, 3], Device::Cpu)?;
    let y3 = LPPool3d::new(2.0, [2, 2, 2], Some([2, 2, 2]), true)?.forward(&x3)?;
    assert_close(
        "lp3d ceil p=2",
        &y3.to_f64_vec()?,
        &[
            25.13961017995307,
            28.77498913987632,
            36.27671429443411,
            40.24922359499622,
            59.565090447341724,
            63.7808748764079,
            72.13875518748573,
            76.36753236814714,
        ],
        1e-11,
    );

    let x3n_vals: Vec<f64> = (0..27)
        .map(|i| {
            if i % 2 == 0 {
                (i + 1) as f64
            } else {
                -((i + 1) as f64)
            }
        })
        .collect();
    let x3n = Tensor::from_f64(&x3n_vals, &[1, 1, 3, 3, 3], Device::Cpu)?;
    let y3n = LPPool3d::new(1.0, [2, 2, 2], Some([2, 2, 2]), true)?.forward(&x3n)?;
    assert_close(
        "lp3d ceil neg p=1",
        &y3n.to_f64_vec()?,
        &[0.0, 0.0, 0.0, -36.0, 0.0, -12.0, -4.0, 216.0],
        1e-12,
    );
    Ok(())
}
