use fire_backend::ReductionMode;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::*;
use crate::linear::Linear;

#[test]
fn hardshrink_validation_and_forward_backward() -> FireResult<()> {
    assert!(matches!(
        Hardshrink::new(-0.1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Hardshrink::new(f64::NAN),
        Err(FireError::InvalidArgument(_))
    ));
    let hs = Hardshrink::new(0.5)?;
    let x =
        Tensor::from_f32(&[-1.0, -0.5, 0.0, 0.5, 1.2], &[5], Device::Cpu)?.with_requires_grad(true);
    let y = hs.forward(&x)?;
    let yv = y.to_f32_vec()?;
    assert!((yv[0] - (-1.0)).abs() < 1e-6);
    assert_eq!(yv[1], 0.0);
    assert_eq!(yv[2], 0.0);
    assert_eq!(yv[3], 0.0);
    assert!((yv[4] - 1.2).abs() < 1e-6);
    y.sum_dims(&[], false)?.backward()?;
    let gx = x.grad().expect("grad_x").to_f32_vec()?;
    assert_eq!(gx, vec![1.0, 0.0, 0.0, 0.0, 1.0]);
    Ok(())
}

#[test]
fn linear_cross_entropy_loss_matches_unfused_and_gradients() -> FireResult<()> {
    assert!(matches!(
        LinearCrossEntropyLoss::new(None, 0.0, ReductionMode::Mean, 0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        LinearCrossEntropyLoss::new(None, -0.1, ReductionMode::Mean, 4),
        Err(FireError::InvalidArgument(_))
    ));
    let loss_mod = LinearCrossEntropyLoss::new(Some(-100), 0.1, ReductionMode::Mean, 2)?;
    let x = Tensor::deterministic_sin(&[5, 4], 11.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::deterministic_sin(&[6, 4], 12.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::deterministic_sin(&[6], 13.0, 0.2, Device::Cpu)?.with_requires_grad(true);
    let tgt = Tensor::from_i32(&[0, 3, -100, 5, 2], &[5], Device::Cpu)?;

    let loss = loss_mod.forward(&x, &w, Some(&b), &tgt)?;
    loss.backward()?;

    let x_ref = x.detach().with_requires_grad(true);
    let w_ref = w.detach().with_requires_grad(true);
    let b_ref = b.detach().with_requires_grad(true);
    let logits = x_ref.matmul(&w_ref.t()?)?.add(&b_ref)?;
    let ref_loss = logits.cross_entropy_ext(&tgt, loss_mod.cross_entropy_opts())?;
    ref_loss.backward()?;

    assert!((loss.to_f32_vec()?[0] - ref_loss.to_f32_vec()?[0]).abs() < 1e-5);
    for (&a, &e) in x
        .grad()
        .expect("grad_x")
        .to_f32_vec()?
        .iter()
        .zip(x_ref.grad().expect("ref_gx").to_f32_vec()?.iter())
    {
        assert!((a - e).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn adaptive_log_softmax_forward_log_prob_predict_and_grad() -> FireResult<()> {
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, &[] as &[usize], 2.0, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, [5, 5], 2.0, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, [0, 5], 2.0, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 10], 2.0, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 0.0, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));

    let asm = AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 2.0, true, 42, Device::Cpu)?;
    assert_eq!(asm.shortlist_size(), 2);
    assert_eq!(asm.n_clusters(), 2);
    assert_eq!(asm.head_size(), 4);

    let x = Tensor::deterministic_sin(&[4, 8], 101.0, 0.9, Device::Cpu)?.with_requires_grad(true);
    let tgt = Tensor::from_i32(&[0, 3, 7, 1], &[4], Device::Cpu)?;

    let out = asm.forward(&x, &tgt)?;
    let lp = asm.log_prob(&x)?;
    let pred = asm.predict(&x)?;

    assert_eq!(out.output.dims(), &[4]);
    assert!(out.loss.dims().is_empty());
    assert_eq!(lp.dims(), &[4, 10]);
    assert_eq!(pred.dims(), &[4]);
    assert_eq!(pred.dtype(), DType::I64);

    // exp(log_prob) sums to 1 per sample, and forward output matches log_prob[i, target[i]].
    let lp_vals = lp.to_f32_vec()?;
    let out_vals = out.output.to_f32_vec()?;
    let tgts = [0usize, 3, 7, 1];
    for (i, &t) in tgts.iter().enumerate() {
        let row = &lp_vals[i * 10..(i + 1) * 10];
        let prob_sum: f32 = row.iter().map(|v| v.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-5, "row {i} sum={prob_sum}");
        assert!((out_vals[i] - row[t]).abs() < 1e-5);
    }

    // Predictions match argmax of log_prob.
    let pred_vals = pred.to_i64_vec()?;
    let expected_pred: Vec<i64> = lp
        .argmax_dim(1, false)?
        .to_i32_vec()?
        .into_iter()
        .map(i64::from)
        .collect();
    assert_eq!(pred_vals, expected_pred);

    // Loss equals -mean(output) and differentiates wrt input, head, and both tail clusters.
    let mean_nll = -out_vals.iter().sum::<f32>() / 4.0;
    assert!((out.loss.to_f32_vec()?[0] - mean_nll).abs() < 1e-5);
    out.loss.backward()?;
    assert!(x.grad().is_some());
    for p in asm.parameters() {
        assert!(p.grad().is_some());
    }

    // div_value == 1.0 uses the same 2-layer Bottleneck(in_features -> in_features -> cluster_size)
    // as PyTorch 2.14.1 (`tail.{i}.0.weight` [in_features, in_features], `tail.{i}.1.weight` [cluster_size, in_features]).
    let asm_unit = AdaptiveLogSoftmaxWithLoss::new(6, 9, [3, 6], 1.0, false, 7, Device::Cpu)?;
    for (i, cluster) in asm_unit.tail().iter().enumerate() {
        match cluster {
            TailCluster::Bottleneck { proj, out } => {
                assert_eq!(proj.weight().dims(), &[6, 6], "cluster {i} proj shape");
                assert_eq!(out.weight().dims(), &[3, 6], "cluster {i} out shape");
            }
            TailCluster::Direct(_) => {
                panic!("div_value == 1.0 must build 2-layer TailCluster::Bottleneck");
            }
        }
    }
    let unit_names: Vec<String> = asm_unit
        .named_parameters()
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    assert_eq!(
        unit_names,
        vec![
            "head.weight",
            "tail.0.0.weight",
            "tail.0.1.weight",
            "tail.1.0.weight",
            "tail.1.1.weight",
        ]
    );

    // div_value < 1.0 overflowing hidden dim returns InvalidArgument (does not silently clamp to 1).
    assert!(matches!(
        AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 1e-200, false, 1, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));
    // div_value > 1.0 causing raw_dim < 1.0 clamps hidden dim to 1.
    let asm_small = AdaptiveLogSoftmaxWithLoss::new(4, 10, [2, 5], 100.0, false, 1, Device::Cpu)?;
    assert_eq!(asm_small.tail()[0].proj().expect("proj").out_features(), 1);
    assert_eq!(asm_small.tail()[1].proj().expect("proj").out_features(), 1);

    // Empty batch (n == 0) preserves autograd grad_fn and dtype validation.
    let empty_x = Tensor::zeros(&[0, 8], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let empty_t = Tensor::zeros(&[0], DType::I64, Device::Cpu)?;
    let empty_out = asm.forward(&empty_x, &empty_t)?;
    assert_eq!(empty_out.output.dims(), &[0]);
    assert!(empty_out.output.requires_grad());
    assert!(empty_out.loss.requires_grad());
    empty_out.loss.backward()?;
    assert!(empty_x.grad().is_some());

    let empty_lp = asm.log_prob(&empty_x)?;
    assert_eq!(empty_lp.dims(), &[0, 10]);
    assert!(empty_lp.requires_grad());

    let empty_f64 = Tensor::zeros(&[0, 8], DType::F64, Device::Cpu)?;
    assert!(asm.forward(&empty_f64, &empty_t).is_err());
    assert!(asm.log_prob(&empty_f64).is_err());
    Ok(())
}

#[test]
fn feature_alpha_dropout_eval_channel_drop_and_grad() -> FireResult<()> {
    assert!(matches!(
        FeatureAlphaDropout::new(-0.1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        FeatureAlphaDropout::new(1.1),
        Err(FireError::InvalidArgument(_))
    ));

    let x =
        Tensor::deterministic_sin(&[2, 6, 3, 3], 77.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let mut fad = FeatureAlphaDropout::new(0.5)?;
    fad.eval();
    let eval_out = fad.forward(&x)?;
    assert_eq!(eval_out.to_f32_vec()?, x.to_f32_vec()?);

    // Training mode: each [H, W] channel slice is either all dropped to the exact constant
    // `a * alpha + b` or affine-rescaled `a * x + b`.
    let mut gen = Generator::new(99);
    let y = feature_alpha_dropout_with_gen(&x, 0.5, true, Some(&mut gen))?;
    let yv = y.to_f32_vec()?;
    let xv = x.to_f32_vec()?;
    let q = 0.5_f64;
    let alpha = FeatureAlphaDropout::ALPHA;
    let a = (q + alpha * alpha * q * 0.5).powf(-0.5) as f32;
    let b = (-f64::from(a) * 0.5 * alpha) as f32;
    let dropped_val = a * (alpha as f32) + b;

    for ch in 0..12 {
        let slice_y = &yv[ch * 9..(ch + 1) * 9];
        let slice_x = &xv[ch * 9..(ch + 1) * 9];
        let is_dropped = slice_y.iter().all(|&v| (v - dropped_val).abs() < 1e-5);
        let is_kept = slice_y
            .iter()
            .zip(slice_x.iter())
            .all(|(&vy, &vx)| (vy - (a * vx + b)).abs() < 1e-5);
        assert!(is_dropped || is_kept, "channel {ch} mixed kept/dropped");
    }

    // Backward produces `a` on kept channels and `0` on dropped channels.
    y.sum_dims(&[], false)?.backward()?;
    let gx = x.grad().expect("grad_x").to_f32_vec()?;
    assert!(gx.iter().all(|&g| g == 0.0 || (g - a).abs() < 1e-5));

    // p == 1.0 runs before rank < 2 check (matching live PyTorch 2.14.1).
    let x1d = Tensor::from_f32(&[1.0, -2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y1d_drop = feature_alpha_dropout(&x1d, 1.0, true)?;
    assert_eq!(y1d_drop.to_f32_vec()?, vec![0.0, 0.0, 0.0]);
    assert!(y1d_drop.requires_grad());
    y1d_drop.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        x1d.grad().expect("grad_1d").to_f32_vec()?,
        vec![0.0, 0.0, 0.0]
    );

    let x0d = Tensor::from_f32(&[2.5], &[], Device::Cpu)?.with_requires_grad(true);
    let y0d_drop = feature_alpha_dropout(&x0d, 1.0, true)?;
    assert_eq!(y0d_drop.to_f32_vec()?, vec![0.0]);
    assert!(y0d_drop.requires_grad());

    // Non-empty rank < 2 with 0 < p < 1 still fails with ShapeMismatch.
    assert!(matches!(
        feature_alpha_dropout(&x1d, 0.5, true),
        Err(FireError::ShapeMismatch(_))
    ));
    // Empty 1D tensor returns clone (matching live PyTorch 2.14.1).
    let x1d_empty = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
    assert_eq!(feature_alpha_dropout(&x1d_empty, 0.5, true)?.dims(), &[0]);
    Ok(())
}

#[test]
fn parametrized_linear_forward_backward_and_removal() -> FireResult<()> {
    let orig_w = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 4.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let orig_b = Tensor::from_f32(&[0.25, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let base = Linear::from_weights(orig_w.clone(), Some(orig_b))?;
    let mut pl = ParametrizedLinear::new(base);
    assert!(!pl.is_parametrized());

    let x = Tensor::from_f32(&[1.0, -1.0, 2.0, 0.5, 1.5, -0.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y_unparam = pl.forward(&x)?;
    let y_base = pl.linear().forward(&x)?;
    assert_eq!(y_unparam.to_f32_vec()?, y_base.to_f32_vec()?);

    // Chain two affine parametrizations: w1 = 2*w + 1, w2 = 1.5*w1 - 0.5 = 3*w + 1.
    pl.register_weight_parametrization(AffineParametrization::new(2.0, 1.0));
    pl.register_weight_parametrization(AffineParametrization::new(1.5, -0.5));
    assert!(pl.is_parametrized());

    let eff = pl.effective_weight()?.to_f32_vec()?;
    let orig_vals = orig_w.to_f32_vec()?;
    for (&e, &o) in eff.iter().zip(orig_vals.iter()) {
        assert!((e - (3.0 * o + 1.0)).abs() < 1e-6);
    }

    // Forward + backward through chained parametrizations back to base weight.
    let y = pl.forward(&x)?;
    let expected_y = x
        .matmul(&pl.effective_weight()?.t()?)?
        .add(pl.linear().bias().expect("bias"))?;
    for (&a, &b) in y.to_f32_vec()?.iter().zip(expected_y.to_f32_vec()?.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
    y.sum_dims(&[], false)?.backward()?;
    assert!(x.grad().is_some());
    // Analytic grad wrt orig_w: chain scale (2.0 * 1.5 = 3.0) * sum_n x[n, j] = [4.5, 1.5, 4.5] per row.
    let gw = pl
        .linear()
        .weight()
        .grad()
        .expect("weight grad")
        .to_f32_vec()?;
    let expected_gw = [4.5_f32, 1.5, 4.5, 4.5, 1.5, 4.5];
    for (&a, &e) in gw.iter().zip(expected_gw.iter()) {
        assert!((a - e).abs() < 1e-5, "gw {a} != {e}");
    }
    assert_eq!(
        pl.linear()
            .bias()
            .expect("bias")
            .grad()
            .expect("bias grad")
            .to_f32_vec()?,
        vec![2.0, 2.0]
    );

    // 3D batched input matches flattened 2D projection.
    let x3d = x.detach().reshape(&[1, 2, 3])?;
    let y3d = pl.forward(&x3d)?;
    assert_eq!(y3d.dims(), &[1, 2, 2]);
    for (&a, &b) in y3d.to_f32_vec()?.iter().zip(y.to_f32_vec()?.iter()) {
        assert!((a - b).abs() < 1e-5);
    }

    // remove_weight_parametrizations(false) restores original weights.
    pl.remove_weight_parametrizations(false)?;
    assert!(!pl.is_parametrized());
    assert_eq!(pl.linear().weight().to_f32_vec()?, orig_vals);

    // remove_weight_parametrizations(true) materializes effective weight as detached leaf.
    pl.register_weight_parametrization(AffineParametrization {
        scale: 3.0,
        bias: -1.0,
    });
    let materialized_expected: Vec<f32> = orig_vals.iter().map(|&v| 3.0 * v - 1.0).collect();
    pl.remove_weight_parametrizations(true)?;
    assert!(!pl.is_parametrized());
    let inner = pl.into_inner();
    assert!(inner.weight().requires_grad());
    for (&a, &e) in inner
        .weight()
        .to_f32_vec()?
        .iter()
        .zip(materialized_expected.iter())
    {
        assert!((a - e).abs() < 1e-6);
    }
    Ok(())
}
