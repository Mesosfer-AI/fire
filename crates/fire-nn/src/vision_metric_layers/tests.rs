use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::module::Module;

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn metric_and_nll_loss_modules_forward_and_backward() -> FireResult<()> {
    // CosineSimilarity
    let x1 =
        Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let x2 =
        Tensor::from_f32(&[1.0, 0.0, 2.0, 0.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let cos = CosineSimilarity::default();
    let c_out = cos.forward(&x1, &x2)?;
    assert_close("CosineSimilarity", &c_out.to_f32_vec()?, &[1.0, 0.0], 1e-5);
    c_out.sum_dims(&[], false)?.backward()?;
    assert!(x1.grad().is_some() && x2.grad().is_some());

    // PairwiseDistance
    let pdist = PairwiseDistance::new(2.0, 1e-6, true)?;
    let pd_out = pdist.forward(&x1.detach(), &x2.detach())?;
    assert_eq!(pd_out.dims(), &[2, 1]);

    // TripletMarginLoss
    let a = Tensor::deterministic_sin(&[3, 4], 156.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let p = Tensor::deterministic_sin(&[3, 4], 157.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let n = Tensor::deterministic_sin(&[3, 4], 158.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let triplet = TripletMarginLoss::new(1.0, 2.0, 1e-6, false, LossReduction::Mean)?;
    let tl = triplet.forward(&a, &p, &n)?;
    assert_eq!(tl.rank(), 0);
    tl.backward()?;
    assert!(a.grad().is_some() && p.grad().is_some() && n.grad().is_some());

    // MarginRankingLoss
    let rx1 = Tensor::from_f32(&[1.0, -0.5, 0.2], &[3], Device::Cpu)?.with_requires_grad(true);
    let rx2 = Tensor::from_f32(&[0.5, 0.5, 0.1], &[3], Device::Cpu)?.with_requires_grad(true);
    let ry = Tensor::from_f32(&[1.0, -1.0, 1.0], &[3], Device::Cpu)?;
    let mrl = MarginRankingLoss::new(0.4, LossReduction::Mean)?;
    let ml = mrl.forward(&rx1, &rx2, &ry)?;
    ml.backward()?;
    assert!(rx1.grad().is_some() && rx2.grad().is_some());

    // HingeEmbeddingLoss
    let hi = Tensor::from_f32(&[0.2, 0.3, 1.5], &[3], Device::Cpu)?.with_requires_grad(true);
    let ht = Tensor::from_f32(&[1.0, -1.0, -1.0], &[3], Device::Cpu)?;
    let hinge = HingeEmbeddingLoss::new(1.0, LossReduction::Mean)?;
    let hl = hinge.forward(&hi, &ht)?;
    hl.backward()?;
    assert!(hi.grad().is_some());

    // PoissonNLLLoss
    let pi = Tensor::from_f32(&[0.1, 0.5, -0.2], &[3], Device::Cpu)?.with_requires_grad(true);
    let pt = Tensor::from_f32(&[1.0, 2.0, 0.0], &[3], Device::Cpu)?;
    let pnll = PoissonNLLLoss::new(true, true, 1e-8, LossReduction::Mean)?;
    let pl = pnll.forward(&pi, &pt)?;
    pl.backward()?;
    assert!(pi.grad().is_some());

    // GaussianNLLLoss + negative var error
    let gi = Tensor::from_f32(&[0.5, -0.2], &[2], Device::Cpu)?.with_requires_grad(true);
    let gt = Tensor::from_f32(&[0.3, 0.1], &[2], Device::Cpu)?;
    let gv = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?.with_requires_grad(true);
    let gnll = GaussianNLLLoss::new(false, 1e-6, LossReduction::Mean)?;
    let gl = gnll.forward(&gi, &gt, &gv)?;
    gl.backward()?;
    assert!(gi.grad().is_some() && gv.grad().is_some());

    let neg_v = Tensor::from_f32(&[0.5, -0.1], &[2], Device::Cpu)?;
    assert!(matches!(
        gnll.forward(&gi.detach(), &gt, &neg_v),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn pool_unpool_norm_lrn_shuffle_and_bilinear_modules() -> FireResult<()> {
    // 1D pooling
    let x1d =
        Tensor::deterministic_sin(&[2, 3, 8], 10.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let mp1 = MaxPool1d::new(2, Some(2), 0, 1, false)?;
    let (mp1_v, mp1_i) = mp1.forward_with_indices(&x1d)?;
    assert_eq!(mp1_v.dims(), &[2, 3, 4]);
    assert_eq!(mp1_i.dims(), &[2, 3, 4]);
    assert_eq!(Module::forward(&mp1, &x1d)?.dims(), &[2, 3, 4]);

    let ap1 = AvgPool1d::new(2, Some(2), 0, false, true)?;
    assert_eq!(Module::forward(&ap1, &x1d)?.dims(), &[2, 3, 4]);

    let aap1 = AdaptiveAvgPool1d::new(3)?;
    assert_eq!(Module::forward(&aap1, &x1d)?.dims(), &[2, 3, 3]);

    let amp1 = AdaptiveMaxPool1d::new(3)?;
    let (amp1_v, amp1_i) = amp1.forward_with_indices(&x1d)?;
    assert_eq!(amp1_v.dims(), &[2, 3, 3]);
    assert_eq!(amp1_i.dims(), &[2, 3, 3]);

    // 3D pooling
    let x3d = Tensor::deterministic_sin(&[1, 2, 4, 4, 4], 11.0, 1.0, Device::Cpu)?
        .with_requires_grad(true);
    let mp3 = MaxPool3d::new([2, 2, 2], None, [0, 0, 0], [1, 1, 1], false)?;
    let (mp3_v, mp3_i) = mp3.forward_with_indices(&x3d)?;
    assert_eq!(mp3_v.dims(), &[1, 2, 2, 2, 2]);
    assert_eq!(mp3_i.dims(), &[1, 2, 2, 2, 2]);
    let ap3 = AvgPool3d::new([2, 2, 2], None, [0, 0, 0], false, true)?;
    assert_eq!(Module::forward(&ap3, &x3d)?.dims(), &[1, 2, 2, 2, 2]);
    let aap3 = AdaptiveAvgPool3d::new([2, 2, 1])?;
    assert_eq!(Module::forward(&aap3, &x3d)?.dims(), &[1, 2, 2, 2, 1]);
    let amp3 = AdaptiveMaxPool3d::new([2, 1, 2])?;
    assert_eq!(amp3.forward_with_indices(&x3d)?.0.dims(), &[1, 2, 2, 1, 2]);

    // MaxUnpool2d
    let x2d =
        Tensor::deterministic_sin(&[1, 2, 4, 4], 12.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let (pooled, indices) = x2d.max_pool2d([2, 2], [2, 2], [0, 0])?;
    let unpool = MaxUnpool2d::new([2, 2], Some([2, 2]), [0, 0])?;
    let unpooled = unpool.forward(&pooled, &indices, Some([4, 4]))?;
    assert_eq!(unpooled.dims(), &[1, 2, 4, 4]);
    unpooled.sum_dims(&[], false)?.backward()?;
    assert!(x2d.grad().is_some());

    // BatchNorm3d train -> eval + num_batches_tracked
    let mut bn3 = BatchNorm3d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
    assert!(bn3.is_training());
    let bn_in = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 13.0, 1.0, Device::Cpu)?
        .with_requires_grad(true);
    let bn_out = bn3.forward(&bn_in)?;
    assert_eq!(bn_out.dims(), &[2, 2, 2, 2, 2]);
    assert_eq!(
        bn3.num_batches_tracked
            .as_ref()
            .expect("nbt")
            .to_i64_vec()?,
        vec![1]
    );
    bn3.eval();
    assert!(!bn3.is_training());
    let _ = bn3.forward(&bn_in.detach())?;
    // Eval must not increment num_batches_tracked.
    assert_eq!(
        bn3.num_batches_tracked
            .as_ref()
            .expect("nbt")
            .to_i64_vec()?,
        vec![1]
    );
    assert_eq!(bn3.named_buffers().len(), 3);

    // InstanceNorm3d
    let mut in3 = InstanceNorm3d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
    let in_out = in3.forward(&bn_in.detach())?;
    assert_eq!(in_out.dims(), &[2, 2, 2, 2, 2]);
    in3.eval();
    let _ = in3.forward(&bn_in.detach())?;

    // LocalResponseNorm & ChannelShuffle
    let x4d =
        Tensor::deterministic_sin(&[2, 6, 2, 2], 183.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let lrn = LocalResponseNorm::new(3, 1e-4, 0.75, 1.0)?;
    assert_eq!(Module::forward(&lrn, &x4d)?.dims(), &[2, 6, 2, 2]);

    let cs = ChannelShuffle::new(3)?;
    let cs_out = Module::forward(&cs, &x4d)?;
    assert_eq!(cs_out.dims(), &[2, 6, 2, 2]);

    // Bilinear (exact golden case `adv_bilinear` from baseline.jsonl)
    let bx1 = Tensor::deterministic_sin(&[2, 3], 184.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let bx2 = Tensor::deterministic_sin(&[2, 4], 185.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let bw =
        Tensor::deterministic_sin(&[5, 3, 4], 186.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let bb = Tensor::deterministic_sin(&[5], 187.0, 0.2, Device::Cpu)?.with_requires_grad(true);
    let bilin = Bilinear::from_tensors(bw.clone(), Some(bb.clone()))?;
    let bout = bilin.forward(&bx1, &bx2)?;
    assert_eq!(bout.dims(), &[2, 5]);
    assert_close(
        "Bilinear forward",
        &bout.to_f32_vec()?,
        &[
            -0.781, -0.262, 0.441, -0.425, -0.57, 0.658, -0.396, -0.925, 0.444, 0.329,
        ],
        2e-3,
    );
    // Verify Bilinear::new uniform init bounds [-1/sqrt(in1), 1/sqrt(in1)]
    let bilin_init = Bilinear::new(4, 5, 3, true, 77, Device::Cpu)?;
    let bound = 1.0 / (4.0f32).sqrt();
    for v in bilin_init.weight.to_f32_vec()? {
        assert!(v >= -bound && v <= bound);
    }
    Ok(())
}

#[test]
fn channel_dropouts_and_alpha_dropout_semantics_and_autograd() -> FireResult<()> {
    // Dropout1d zeroes entire [L] channels and scales kept channels by 1/(1-p).
    let x1 = Tensor::ones(&[2, 16, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let mut d1 = Dropout1d::new(0.5, 42)?;
    let y1 = d1.forward(&x1)?;
    let y1_vals = y1.to_f32_vec()?;
    for ch in y1_vals.as_chunks::<4>().0 {
        // Every element in a channel must be identically 0.0 or identically 2.0.
        assert!(ch.iter().all(|&v| v == 0.0) || ch.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }
    y1.sum_dims(&[], false)?.backward()?;
    assert_close(
        "Dropout1d grad == mask",
        &x1.grad().expect("d1 grad").to_f32_vec()?,
        &y1_vals,
        1e-6,
    );
    d1.eval();
    assert_close(
        "Dropout1d eval identity",
        &d1.forward(&x1.detach())?.to_f32_vec()?,
        &vec![1.0; 128],
        1e-6,
    );

    // Dropout2d zeroes entire [H, W] planes.
    let x2 = Tensor::ones(&[2, 8, 2, 3], DType::F32, Device::Cpu)?;
    let d2 = Dropout2d::new(0.5, 43)?;
    let y2_vals = d2.forward(&x2)?.to_f32_vec()?;
    for plane in y2_vals.as_chunks::<6>().0 {
        assert!(plane.iter().all(|&v| v == 0.0) || plane.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }
    // Invalid rank -> ShapeMismatch
    assert!(matches!(
        d2.forward(&Tensor::ones(&[2, 3], DType::F32, Device::Cpu)?),
        Err(FireError::ShapeMismatch(_))
    ));

    // Dropout3d zeroes entire [D, H, W] volumes.
    let x3 = Tensor::ones(&[2, 8, 2, 2, 2], DType::F32, Device::Cpu)?;
    let d3 = Dropout3d::new(0.5, 44)?;
    let y3_vals = d3.forward(&x3)?.to_f32_vec()?;
    for vol in y3_vals.as_chunks::<8>().0 {
        assert!(vol.iter().all(|&v| v == 0.0) || vol.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }

    // AlphaDropout exact self-normalizing formula & backward
    let p = 0.2f32;
    let alpha = AlphaDropout::ALPHA;
    let keep_prob = 1.0 - f64::from(p);
    let a = (keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob)).powf(-0.5);
    let b = -a * (1.0 - keep_prob) * alpha;
    let kept_val = (a * 1.5 + b) as f32;
    let drop_val = (a * alpha + b) as f32;

    let xa = Tensor::full(&[200], 1.5, Device::Cpu)?.with_requires_grad(true);
    let mut ad = AlphaDropout::new(p, 77)?;
    let ya = ad.forward(&xa)?;
    let ya_vals = ya.to_f32_vec()?;
    let mut kept_cnt = 0usize;
    let mut drop_cnt = 0usize;
    for &v in &ya_vals {
        if (v - kept_val).abs() < 1e-5 {
            kept_cnt += 1;
        } else if (v - drop_val).abs() < 1e-5 {
            drop_cnt += 1;
        } else {
            panic!("unexpected AlphaDropout value {v} (kept={kept_val}, drop={drop_val})");
        }
    }
    assert!(kept_cnt > 0 && drop_cnt > 0);
    ya.sum_dims(&[], false)?.backward()?;
    let ga_vals = xa.grad().expect("ad grad").to_f32_vec()?;
    for (&yv, &gv) in ya_vals.iter().zip(&ga_vals) {
        if (yv - kept_val).abs() < 1e-5 {
            assert!((gv - a as f32).abs() < 1e-5);
        } else {
            assert!(gv.abs() < 1e-6);
        }
    }
    ad.eval();
    assert_close(
        "AlphaDropout eval",
        &ad.forward(&xa.detach())?.to_f32_vec()?,
        &vec![1.5; 200],
        1e-6,
    );
    // p == 1.0 returns zeros with zero gradient
    let ad1 = AlphaDropout::new(1.0, 1)?;
    let xa1 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let ya1 = ad1.forward(&xa1)?;
    assert_close("AlphaDropout p=1", &ya1.to_f32_vec()?, &[0.0, 0.0], 1e-6);
    ya1.sum_dims(&[], false)?.backward()?;
    assert_close(
        "AlphaDropout p=1 grad",
        &xa1.grad().expect("p=1 grad").to_f32_vec()?,
        &[0.0, 0.0],
        1e-6,
    );
    Ok(())
}

#[test]
fn flatten_unflatten_identity_and_validation() -> FireResult<()> {
    let x =
        Tensor::deterministic_sin(&[2, 3, 4, 5], 50.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let flat = Flatten::default();
    let xf = Module::forward(&flat, &x)?;
    assert_eq!(xf.dims(), &[2, 60]);

    let unflat = Unflatten::new(1, vec![3, 4, 5])?;
    let xu = Module::forward(&unflat, &xf)?;
    assert_eq!(xu.dims(), &[2, 3, 4, 5]);
    assert_close(
        "Flatten->Unflatten",
        &xu.to_f32_vec()?,
        &x.to_f32_vec()?,
        1e-6,
    );

    let id = Identity::default();
    let xi = Module::forward(&id, &xu)?;
    xi.sum_dims(&[], false)?.backward()?;
    assert_close(
        "Flatten->Unflatten->Identity grad",
        &x.grad().expect("x grad").to_f32_vec()?,
        &vec![1.0; 120],
        1e-6,
    );

    // Invalid Unflatten cases
    assert!(matches!(
        Unflatten::new(1, vec![]),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_unflat = Unflatten::new(1, vec![7, 8])?;
    assert!(matches!(
        bad_unflat.forward(&xf.detach()),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn live_igpu_zero_fallback_dropouts_norms_and_structural() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let before = fire_backend::execution_stats();

    // Channel dropouts + AlphaDropout on iGPU with backward
    let x1 =
        Tensor::deterministic_sin(&[2, 8, 4], 60.0, 1.0, Device::Igpu)?.with_requires_grad(true);
    let d1 = Dropout1d::new(0.25, 101)?;
    let y1 = d1.forward(&x1)?;
    y1.sum_dims(&[], false)?.backward()?;
    assert!(x1.grad().is_some());

    let x2 =
        Tensor::deterministic_sin(&[2, 6, 3, 3], 61.0, 1.0, Device::Igpu)?.with_requires_grad(true);
    let d2 = Dropout2d::new(0.25, 102)?;
    let y2 = d2.forward(&x2)?;
    y2.sum_dims(&[], false)?.backward()?;
    assert!(x2.grad().is_some());

    let x3 = Tensor::deterministic_sin(&[2, 4, 2, 2, 2], 62.0, 1.0, Device::Igpu)?
        .with_requires_grad(true);
    let d3 = Dropout3d::new(0.25, 103)?;
    let y3 = d3.forward(&x3)?;
    y3.sum_dims(&[], false)?.backward()?;
    assert!(x3.grad().is_some());

    let xa = Tensor::deterministic_sin(&[4, 16], 63.0, 1.0, Device::Igpu)?.with_requires_grad(true);
    let ad = AlphaDropout::new(0.2, 104)?;
    let ya = ad.forward(&xa)?;
    ya.sum_dims(&[], false)?.backward()?;
    assert!(xa.grad().is_some());

    // BatchNorm3d, InstanceNorm3d, Bilinear, Flatten, Unflatten, Identity on iGPU
    let bn3 = BatchNorm3d::new(4, 1e-5, 0.1, true, true, Device::Igpu)?;
    let in3 = InstanceNorm3d::new(4, 1e-5, 0.1, true, false, Device::Igpu)?;
    let x_bn = Tensor::deterministic_sin(&[2, 4, 2, 2, 2], 64.0, 1.0, Device::Igpu)?
        .with_requires_grad(true);
    let y_bn = in3.forward(&bn3.forward(&x_bn)?)?;
    let y_flat = Flatten::default().forward(&y_bn)?;
    let y_unflat = Unflatten::new(1, vec![4, 2, 2, 2])?.forward(&y_flat)?;
    let y_id = Identity::default().forward(&y_unflat)?;
    y_id.sum_dims(&[], false)?.backward()?;
    assert!(x_bn.grad().is_some());

    let bilin = Bilinear::new(3, 4, 5, true, 105, Device::Igpu)?;
    let bx1 = Tensor::deterministic_sin(&[2, 3], 65.0, 0.8, Device::Igpu)?.with_requires_grad(true);
    let bx2 = Tensor::deterministic_sin(&[2, 4], 66.0, 0.8, Device::Igpu)?.with_requires_grad(true);
    let bout = bilin.forward(&bx1, &bx2)?;
    bout.sum_dims(&[], false)?.backward()?;
    assert!(bx1.grad().is_some() && bx2.grad().is_some());

    let after = fire_backend::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "vision_metric_layers triggered CPU fallback on iGPU"
    );
    Ok(())
}
