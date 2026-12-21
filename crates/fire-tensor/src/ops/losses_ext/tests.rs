use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::autograd::grad_ext;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a:.12}, expected {b:.12} (diff={:.3e}, tol={tol:.3e})",
            (a - b).abs()
        );
    }
}

fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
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
fn regression_losses_forward_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let x =
        Tensor::from_f64(&[-2.3, -0.4, 0.25, 1.9], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let t =
        Tensor::from_f64(&[0.2, -0.1, -0.5, 0.3], &[2, 2], Device::Cpu)?.with_requires_grad(true);

    // MSE forward parity + gradcheck
    let exp_mse = [
        (-2.5_f64).powi(2),
        (-0.3_f64).powi(2),
        0.75_f64.powi(2),
        1.6_f64.powi(2),
    ];
    assert_close_f64(
        "mse.none",
        &mse_loss(&x, &t, LossReduction::None)?.to_f64_vec()?,
        &exp_mse,
        1e-12,
    );
    assert_close_f64(
        "mse.mean",
        &mse_loss(&x, &t, LossReduction::Mean)?.to_f64_vec()?,
        &[exp_mse.iter().sum::<f64>() / 4.0],
        1e-12,
    );
    assert_close_f64(
        "mse.sum",
        &mse_loss(&x, &t, LossReduction::Sum)?.to_f64_vec()?,
        &[exp_mse.iter().sum::<f64>()],
        1e-12,
    );
    gradcheck(
        |xs| mse_loss(&xs[0], &xs[1], LossReduction::Mean),
        &[&x, &t],
        cfg,
    )?;
    gradcheck(
        |xs| mse_loss(&xs[0], &xs[1], LossReduction::None),
        &[&x, &t],
        cfg,
    )?;

    // L1 forward parity + gradcheck
    let exp_l1 = [2.5, 0.3, 0.75, 1.6];
    assert_close_f64(
        "l1.none",
        &l1_loss(&x, &t, LossReduction::None)?.to_f64_vec()?,
        &exp_l1,
        1e-12,
    );
    gradcheck(
        |xs| l1_loss(&xs[0], &xs[1], LossReduction::Mean),
        &[&x, &t],
        cfg,
    )?;

    // Smooth L1 (beta = 0.0 == exact L1, and beta = 1.0)
    assert_close_f64(
        "smooth_l1.beta0",
        &smooth_l1_loss(&x, &t, 0.0, LossReduction::None)?.to_f64_vec()?,
        &exp_l1,
        1e-12,
    );
    let beta = 1.0;
    let exp_sl1: Vec<f64> = exp_l1
        .iter()
        .map(|&d| {
            if d < beta {
                0.5 * d * d / beta
            } else {
                d - 0.5 * beta
            }
        })
        .collect();
    assert_close_f64(
        "smooth_l1.beta1",
        &smooth_l1_loss(&x, &t, beta, LossReduction::None)?.to_f64_vec()?,
        &exp_sl1,
        1e-12,
    );
    gradcheck(
        |xs| smooth_l1_loss(&xs[0], &xs[1], 0.0, LossReduction::Mean),
        &[&x, &t],
        cfg,
    )?;
    gradcheck(
        |xs| smooth_l1_loss(&xs[0], &xs[1], 1.0, LossReduction::Mean),
        &[&x, &t],
        cfg,
    )?;
    gradcheck(
        |xs| smooth_l1_loss(&xs[0], &xs[1], 0.5, LossReduction::None),
        &[&x, &t],
        cfg,
    )?;

    // Huber loss (delta = 1.0)
    let delta = 1.0;
    let exp_huber: Vec<f64> = exp_l1
        .iter()
        .map(|&d| {
            if d < delta {
                0.5 * d * d
            } else {
                delta * (d - 0.5 * delta)
            }
        })
        .collect();
    assert_close_f64(
        "huber.delta1",
        &huber_loss(&x, &t, delta, LossReduction::None)?.to_f64_vec()?,
        &exp_huber,
        1e-12,
    );
    gradcheck(
        |xs| huber_loss(&xs[0], &xs[1], 1.0, LossReduction::Mean),
        &[&x, &t],
        cfg,
    )?;
    gradcheck(
        |xs| huber_loss(&xs[0], &xs[1], 0.6, LossReduction::Sum),
        &[&x, &t],
        cfg,
    )?;
    Ok(())
}

#[test]
fn bce_and_bce_with_logits_parity_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // BCE with logits stability at extreme logits + pos_weight + weight
    let extreme_x = Tensor::from_f64(&[-100.0, 100.0, 0.0], &[3], Device::Cpu)?;
    let extreme_t = Tensor::from_f64(&[0.0, 1.0, 1.0], &[3], Device::Cpu)?;
    let ext_loss =
        binary_cross_entropy_with_logits(&extreme_x, &extreme_t, None, None, LossReduction::None)?
            .to_f64_vec()?;
    assert_close_f64(
        "bce_logits.extreme",
        &ext_loss,
        &[0.0, 0.0, 2.0_f64.ln()],
        1e-12,
    );

    let logits =
        Tensor::from_f64(&[-1.2, 0.5, 2.1, -0.3], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let tgt =
        Tensor::from_f64(&[0.2, 0.8, 1.0, 0.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let weight = Tensor::from_f64(&[1.5, 0.5], &[2], Device::Cpu)?;
    let pos_weight = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?;

    // Check exact prompt formula:
    // max_val = max(-x, 0), log_weight = (pw - 1)*t + 1,
    // loss = ((1 - t)*x + log_weight*(ln(exp(-max_val) + exp(-x - max_val)) + max_val)) * w
    let lv = logits.to_f64_vec()?;
    let tv = tgt.to_f64_vec()?;
    let wv = [1.5, 0.5, 1.5, 0.5];
    let pwv = [2.0, 3.0, 2.0, 3.0];
    let exp_bcel: Vec<f64> = (0..4)
        .map(|i| {
            let x = lv[i];
            let y = tv[i];
            let mv = (-x).max(0.0);
            let lw = (pwv[i] - 1.0) * y + 1.0;
            ((1.0 - y) * x + lw * (((-mv).exp() + (-x - mv).exp()).ln() + mv)) * wv[i]
        })
        .collect();
    let got_bcel = binary_cross_entropy_with_logits(
        &logits,
        &tgt,
        Some(&weight),
        Some(&pos_weight),
        LossReduction::None,
    )?
    .to_f64_vec()?;
    assert_close_f64("bce_logits.weighted", &got_bcel, &exp_bcel, 1e-12);
    gradcheck(
        |xs| {
            binary_cross_entropy_with_logits(
                &xs[0],
                &xs[1],
                Some(&weight),
                Some(&pos_weight),
                LossReduction::Mean,
            )
        },
        &[&logits, &tgt],
        cfg,
    )?;

    // BCE boundary clamping (-100.0) at p = 0 and p = 1
    let bp = Tensor::from_f64(&[0.0, 1.0, 0.0, 1.0], &[4], Device::Cpu)?;
    let bt = Tensor::from_f64(&[0.0, 1.0, 1.0, 0.0], &[4], Device::Cpu)?;
    assert_close_f64(
        "bce.clamp100",
        &binary_cross_entropy(&bp, &bt, None, LossReduction::None)?.to_f64_vec()?,
        &[0.0, 0.0, 100.0, 100.0],
        1e-12,
    );

    let p =
        Tensor::from_f64(&[0.15, 0.45, 0.72, 0.88], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let t_in =
        Tensor::from_f64(&[0.2, 0.6, 0.8, 0.1], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| binary_cross_entropy(&xs[0], &xs[1], Some(&weight), LossReduction::Mean),
        &[&p, &t_in],
        cfg,
    )?;
    Ok(())
}

#[test]
fn nll_loss_1d_2d_nd_weighted_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // 1D [C]
    let x1 = Tensor::from_f64(&[-1.2, -0.5, -2.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let t1 = Tensor::from_i64(&[1], &[], Device::Cpu)?;
    let w = Tensor::from_f64(&[0.5, 2.0, 1.5], &[3], Device::Cpu)?;
    assert_close_f64(
        "nll1d.weighted_sum",
        &nll_loss(&x1, &t1, Some(&w), -100, LossReduction::Sum)?.to_f64_vec()?,
        &[1.0],
        1e-12,
    );
    // Mean divides by weight[1] = 2.0 -> (-(-0.5) * 2.0) / 2.0 = 0.5
    assert_close_f64(
        "nll1d.weighted_mean",
        &nll_loss(&x1, &t1, Some(&w), -100, LossReduction::Mean)?.to_f64_vec()?,
        &[0.5],
        1e-12,
    );
    gradcheck(
        |xs| nll_loss(&xs[0], &t1, Some(&w), -100, LossReduction::Mean),
        &[&x1],
        cfg,
    )?;

    // 2D [N, C] with ignore_index and class weights (exact weighted mean)
    let x2 = Tensor::from_f64(
        &[-0.5, -1.0, -2.0, -1.5, -0.3, -2.5, -0.8, -1.2, -0.4],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let t2 = Tensor::from_i64(&[0, -100, 2], &[3], Device::Cpu)?;
    // non-ignored: (0, cls=0, w=0.5, loss=0.25), (2, cls=2, w=1.5, loss=0.6)
    // total_weight = 2.0, weighted_mean = 0.85 / 2.0 = 0.425
    assert_close_f64(
        "nll2d.weighted_mean",
        &nll_loss(&x2, &t2, Some(&w), -100, LossReduction::Mean)?.to_f64_vec()?,
        &[0.425],
        1e-12,
    );
    assert_close_f64(
        "nll2d.none",
        &nll_loss(&x2, &t2, Some(&w), -100, LossReduction::None)?.to_f64_vec()?,
        &[0.25, 0.0, 0.6],
        1e-12,
    );
    gradcheck(
        |xs| nll_loss(&xs[0], &t2, Some(&w), -100, LossReduction::Mean),
        &[&x2],
        cfg,
    )?;
    gradcheck(
        |xs| nll_loss(&xs[0], &t2, Some(&w), -100, LossReduction::None),
        &[&x2],
        cfg,
    )?;

    // 4D [N, C, H, W] with I32 target
    let x4 = Tensor::from_f64(
        &[
            -0.2, -0.5, -0.7, -0.9, // c=0
            -1.1, -0.3, -0.4, -1.2, // c=1
            -0.8, -1.5, -0.1, -0.6, // c=2
        ],
        &[1, 3, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let t4 = Tensor::from_i32(&[0, 1, 2, -100], &[1, 2, 2], Device::Cpu)?;
    let out4 = nll_loss(&x4, &t4, Some(&w), -100, LossReduction::None)?;
    assert_eq!(out4.dims(), &[1, 2, 2]);
    assert_close_f64(
        "nll4d.none",
        &out4.to_f64_vec()?,
        &[0.1, 0.6, 0.15, 0.0],
        1e-12,
    );
    gradcheck(
        |xs| nll_loss(&xs[0], &t4, Some(&w), -100, LossReduction::Mean),
        &[&x4],
        cfg,
    )?;
    Ok(())
}

#[test]
fn kl_div_and_cosine_embedding_parity_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // kl_div (!log_target, target == 0.0 -> 0.0)
    let inp =
        Tensor::from_f64(&[-1.0, -0.5, -2.0, -0.8], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let tgt_zero = Tensor::from_f64(&[0.0, 0.5, 0.0, 0.5], &[2, 2], Device::Cpu)?;
    let exp_kl = [
        0.0,
        0.5 * (0.5_f64.ln() - (-0.5)),
        0.0,
        0.5 * (0.5_f64.ln() - (-0.8)),
    ];
    assert_close_f64(
        "kl_div.none",
        &kl_div(&inp, &tgt_zero, LossReduction::None, false)?.to_f64_vec()?,
        &exp_kl,
        1e-12,
    );
    // BatchMean divides sum by input.dims()[0] == 2
    assert_close_f64(
        "kl_div.batchmean",
        &kl_div(&inp, &tgt_zero, LossReduction::BatchMean, false)?.to_f64_vec()?,
        &[exp_kl.iter().sum::<f64>() / 2.0],
        1e-12,
    );

    let tgt_pos =
        Tensor::from_f64(&[0.2, 0.8, 0.6, 0.4], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| kl_div(&xs[0], &xs[1], LossReduction::BatchMean, false),
        &[&inp, &tgt_pos],
        cfg,
    )?;
    gradcheck(
        |xs| kl_div(&xs[0], &xs[1], LossReduction::Mean, true),
        &[&inp, &tgt_pos],
        cfg,
    )?;
    gradcheck(
        |xs| kl_div(&xs[0], &xs[1], LossReduction::None, false),
        &[&inp, &tgt_pos],
        cfg,
    )?;

    // cosine_embedding_loss (2D [N, D] and 1D [D])
    let x1 = Tensor::from_f64(&[1.0, 2.0, -1.0, 0.5, 0.3, 1.2], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let x2 = Tensor::from_f64(&[0.8, 1.5, -0.4, 1.0, 0.4, 0.9], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
    gradcheck(
        |xs| cosine_embedding_loss(&xs[0], &xs[1], &y, 0.2, LossReduction::Mean),
        &[&x1, &x2],
        cfg,
    )?;
    gradcheck(
        |xs| cosine_embedding_loss(&xs[0], &xs[1], &y, 0.2, LossReduction::None),
        &[&x1, &x2],
        cfg,
    )?;

    let v1 = Tensor::from_f64(&[1.0, 2.0, -0.5], &[3], Device::Cpu)?.with_requires_grad(true);
    let v2 = Tensor::from_f64(&[0.5, -1.0, 0.7], &[3], Device::Cpu)?.with_requires_grad(true);
    let y0 = Tensor::from_i64(&[1], &[], Device::Cpu)?;
    gradcheck(
        |xs| cosine_embedding_loss(&xs[0], &xs[1], &y0, 0.0, LossReduction::Sum),
        &[&v1, &v2],
        cfg,
    )?;
    Ok(())
}

#[test]
fn ctc_loss_exact_dp_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // Analytic check: T=2, N=1, C=3 (blank=0), target=[1], valid paths:
    // (0, 1), (1, 0), (1, 1) -> Z = p0(0)*p1(1) + p0(1)*p1(0) + p0(1)*p1(1)
    let raw_logits = Tensor::from_f64(&[0.2, 0.7, -0.4, 0.5, -0.1, 0.3], &[2, 1, 3], Device::Cpu)?
        .with_requires_grad(true);
    let targets_1d = Tensor::from_i64(&[1], &[1], Device::Cpu)?;
    let lp = raw_logits.log_softmax(-1)?;
    let lp_v = lp.to_f64_vec()?;
    let p00 = lp_v[0].exp();
    let p01 = lp_v[1].exp();
    let p10 = lp_v[3].exp();
    let p11 = lp_v[4].exp();
    let expected_nll = -(p00 * p11 + p01 * p10 + p01 * p11).ln();

    let got = ctc_loss(&lp, &targets_1d, &[2], &[1], 0, LossReduction::None, false)?;
    assert_close_f64("ctc.analytic", &got.to_f64_vec()?, &[expected_nll], 1e-12);

    // Gradcheck through log_softmax (simplex-normalized log_probs, matching PyTorch CTC gradcheck)
    gradcheck(
        |xs| {
            let lp = xs[0].log_softmax(-1)?;
            ctc_loss(&lp, &targets_1d, &[2], &[1], 0, LossReduction::Mean, false)
        },
        &[&raw_logits],
        cfg,
    )?;

    // Batched T=5, N=2, C=4 with repeated target labels [1, 1] (forces blank between repeats!)
    // and 2D padded targets [2, 2]
    let batched_logits = Tensor::from_f64(
        &(0..40)
            .map(|i| ((i as f64) * 0.37).sin() * 0.8)
            .collect::<Vec<_>>(),
        &[5, 2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let targets_2d = Tensor::from_i32(&[1, 1, 2, 0], &[2, 2], Device::Cpu)?;
    gradcheck(
        |xs| {
            let lp = xs[0].log_softmax(-1)?;
            ctc_loss(
                &lp,
                &targets_2d,
                &[5, 4],
                &[2, 1],
                0,
                LossReduction::Mean,
                false,
            )
        },
        &[&batched_logits],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let lp = xs[0].log_softmax(-1)?;
            ctc_loss(
                &lp,
                &targets_2d,
                &[5, 4],
                &[2, 1],
                0,
                LossReduction::Sum,
                false,
            )
        },
        &[&batched_logits],
        cfg,
    )?;

    // Unbatched 2D [T, C]
    let unbatched = Tensor::from_f64(
        &(0..12)
            .map(|i| ((i as f64) * 0.51).cos() * 0.6)
            .collect::<Vec<_>>(),
        &[4, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let t_u = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
    let out_u = ctc_loss(
        &unbatched.log_softmax(-1)?,
        &t_u,
        &[4],
        &[2],
        0,
        LossReduction::None,
        false,
    )?;
    assert_eq!(out_u.rank(), 0);
    gradcheck(
        |xs| {
            let lp = xs[0].log_softmax(-1)?;
            ctc_loss(&lp, &t_u, &[4], &[2], 0, LossReduction::None, false)
        },
        &[&unbatched],
        cfg,
    )?;

    // zero_infinity=true when target length > input length (impossible alignment -> +inf -> 0.0)
    let short_lp =
        Tensor::from_f64(&[-0.5, -1.0, -1.5], &[1, 1, 3], Device::Cpu)?.with_requires_grad(true);
    let long_tgt = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
    let z_loss = ctc_loss(
        &short_lp,
        &long_tgt,
        &[1],
        &[2],
        0,
        LossReduction::Sum,
        true,
    )?;
    assert_close_f64("ctc.zero_inf.loss", &z_loss.to_f64_vec()?, &[0.0], 1e-12);
    let zg = grad_ext(&[z_loss], &[short_lp], None, false, false, false)?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing ctc zero_inf grad".into()))?;
    assert_close_f64(
        "ctc.zero_inf.grad",
        &zg.to_f64_vec()?,
        &[0.0, 0.0, 0.0],
        1e-12,
    );
    Ok(())
}

#[test]
fn losses_error_contracts_and_meta() -> FireResult<()> {
    let x = Tensor::from_f32(&[0.2, 0.7], &[2], Device::Cpu)?;
    let t = Tensor::from_f32(&[0.3, 0.8], &[2], Device::Cpu)?;
    let t_i = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    let x2 = Tensor::from_f32(&[-0.5, -1.0, -0.3, -1.2], &[2, 2], Device::Cpu)?;
    let y = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
    let lp3 = Tensor::from_f32(&[-0.5; 12], &[3, 2, 2], Device::Cpu)?;

    // BatchMean rejected by every loss except kl_div
    assert!(mse_loss(&x, &t, LossReduction::BatchMean).is_err());
    assert!(l1_loss(&x, &t, LossReduction::BatchMean).is_err());
    assert!(smooth_l1_loss(&x, &t, 1.0, LossReduction::BatchMean).is_err());
    assert!(huber_loss(&x, &t, 1.0, LossReduction::BatchMean).is_err());
    assert!(
        binary_cross_entropy_with_logits(&x, &t, None, None, LossReduction::BatchMean).is_err()
    );
    assert!(binary_cross_entropy(&x, &t, None, LossReduction::BatchMean).is_err());
    assert!(nll_loss(&x2, &t_i, None, -100, LossReduction::BatchMean).is_err());
    assert!(cosine_embedding_loss(&x2, &x2, &y, 0.0, LossReduction::BatchMean).is_err());
    assert!(ctc_loss(
        &lp3,
        &t_i,
        &[3, 3],
        &[1, 1],
        0,
        LossReduction::BatchMean,
        false
    )
    .is_err());

    // Invalid scalar params
    assert!(smooth_l1_loss(&x, &t, -0.1, LossReduction::Mean).is_err());
    assert!(huber_loss(&x, &t, 0.0, LossReduction::Mean).is_err());
    assert!(huber_loss(&x, &t, -1.0, LossReduction::Mean).is_err());

    // BCE out of [0, 1]
    let bad_p = Tensor::from_f32(&[-0.1, 0.5], &[2], Device::Cpu)?;
    assert!(binary_cross_entropy(&bad_p, &t, None, LossReduction::Mean).is_err());
    let bad_p2 = Tensor::from_f32(&[0.5, 1.2], &[2], Device::Cpu)?;
    assert!(binary_cross_entropy(&bad_p2, &t, None, LossReduction::Mean).is_err());

    // NLL out of bounds target & invalid 0D input
    let bad_cls = Tensor::from_i64(&[0, 5], &[2], Device::Cpu)?;
    assert!(nll_loss(&x2, &bad_cls, None, -100, LossReduction::Mean).is_err());
    let x0 = Tensor::from_f32(&[0.5], &[], Device::Cpu)?;
    assert!(nll_loss(&x0, &t_i, None, -100, LossReduction::Mean).is_err());

    // CTC invalid blank & input_length > T
    assert!(ctc_loss(&lp3, &t_i, &[3, 3], &[1, 1], 2, LossReduction::Mean, false).is_err());
    assert!(ctc_loss(&lp3, &t_i, &[4, 3], &[1, 1], 0, LossReduction::Mean, false).is_err());

    // Meta dry-run checks
    let mx = Tensor::zeros(&[2, 4], DType::F32, Device::Meta)?;
    let mt = Tensor::zeros(&[2], DType::I64, Device::Meta)?;
    assert_eq!(
        mse_loss(&mx, &mx, LossReduction::Mean)?.dims(),
        &[] as &[usize]
    );
    assert_eq!(
        nll_loss(&mx, &mt, None, -100, LossReduction::None)?.dims(),
        &[2]
    );
    assert_eq!(
        kl_div(&mx, &mx, LossReduction::BatchMean, false)?.dims(),
        &[] as &[usize]
    );
    let mlp = Tensor::zeros(&[5, 2, 4], DType::F32, Device::Meta)?;
    assert_eq!(
        ctc_loss(&mlp, &mt, &[5, 4], &[1, 1], 0, LossReduction::None, false)?.dims(),
        &[2]
    );
    Ok(())
}

#[test]
fn losses_igpu_zero_cpu_fallback() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }

    let x_cpu = Tensor::from_f32(&[-1.2, 0.3, 1.8, -0.4], &[2, 2], Device::Cpu)?;
    let t_cpu = Tensor::from_f32(&[0.2, 0.8, 0.6, 0.4], &[2, 2], Device::Cpu)?;
    let p_cpu = Tensor::from_f32(&[0.2, 0.7, 0.85, 0.15], &[2, 2], Device::Cpu)?;
    let w_cpu = Tensor::from_f32(&[1.2, 0.8], &[2], Device::Cpu)?;
    let pw_cpu = Tensor::from_f32(&[1.5, 2.0], &[2], Device::Cpu)?;
    let nll_t_cpu = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
    let cos_y_cpu = Tensor::from_i64(&[1, -1], &[2], Device::Cpu)?;
    let ctc_lp_cpu = Tensor::from_f32(
        &(0..24)
            .map(|i| -0.5 - ((i % 4) as f32) * 0.3)
            .collect::<Vec<_>>(),
        &[4, 2, 3],
        Device::Cpu,
    )?;
    let ctc_t_cpu = Tensor::from_i64(&[1, 2, 1], &[3], Device::Cpu)?;

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let tol = match dtype {
            DType::F32 => 1e-4_f32,
            DType::F16 => 3e-2_f32,
            DType::BF16 => 8e-2_f32,
            _ => 1e-4_f32,
        };

        let xg = x_cpu
            .to_dtype(dtype)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let tg = t_cpu
            .to_dtype(dtype)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let pg = p_cpu
            .to_dtype(dtype)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let wg = w_cpu.to_dtype(dtype)?.to_device(Device::Igpu)?;
        let pwg = pw_cpu.to_dtype(dtype)?.to_device(Device::Igpu)?;
        let nll_tg = nll_t_cpu.to_device(Device::Igpu)?;
        let cos_yg = cos_y_cpu.to_device(Device::Igpu)?;
        let ctc_lpg = ctc_lp_cpu
            .to_dtype(dtype)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let ctc_tg = ctc_t_cpu.to_device(Device::Igpu)?;

        let before = fire_backend::execution_stats();

        // 1. MSE
        let l_c = mse_loss(&x_cpu, &t_cpu, LossReduction::Mean)?;
        let l_g = mse_loss(&xg, &tg, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.mse"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 2. L1
        let l_c = l1_loss(&x_cpu, &t_cpu, LossReduction::Mean)?;
        let l_g = l1_loss(&xg, &tg, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.l1"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 3. Smooth L1
        let l_c = smooth_l1_loss(&x_cpu, &t_cpu, 1.0, LossReduction::Mean)?;
        let l_g = smooth_l1_loss(&xg, &tg, 1.0, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.smooth_l1"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 4. Huber
        let l_c = huber_loss(&x_cpu, &t_cpu, 1.0, LossReduction::Mean)?;
        let l_g = huber_loss(&xg, &tg, 1.0, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.huber"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 5. BCE with logits
        let l_c = binary_cross_entropy_with_logits(
            &x_cpu,
            &t_cpu,
            Some(&w_cpu),
            Some(&pw_cpu),
            LossReduction::Mean,
        )?;
        let l_g =
            binary_cross_entropy_with_logits(&xg, &tg, Some(&wg), Some(&pwg), LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.bce_logits"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 6. BCE
        let l_c = binary_cross_entropy(&p_cpu, &t_cpu, Some(&w_cpu), LossReduction::Mean)?;
        let l_g = binary_cross_entropy(&pg, &tg, Some(&wg), LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.bce"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[pg.clone(), tg.clone()], None, false, false, false)?;

        // 7. NLL loss
        let l_c = nll_loss(&x_cpu, &nll_t_cpu, Some(&w_cpu), -100, LossReduction::Mean)?;
        let l_g = nll_loss(&xg, &nll_tg, Some(&wg), -100, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.nll"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], std::slice::from_ref(&xg), None, false, false, false)?;

        // 8. KL Div (BatchMean & log_target=true)
        let l_c = kl_div(&x_cpu, &t_cpu, LossReduction::BatchMean, false)?;
        let l_g = kl_div(&xg, &tg, LossReduction::BatchMean, false)?;
        assert_close_f32(
            &format!("igpu.{dtype}.kl_div"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 9. Cosine embedding loss
        let l_c = cosine_embedding_loss(&x_cpu, &t_cpu, &cos_y_cpu, 0.2, LossReduction::Mean)?;
        let l_g = cosine_embedding_loss(&xg, &tg, &cos_yg, 0.2, LossReduction::Mean)?;
        assert_close_f32(
            &format!("igpu.{dtype}.cosine"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol,
        );
        let _ = grad_ext(&[l_g], &[xg.clone(), tg.clone()], None, false, false, false)?;

        // 10. CTC loss
        let l_c = ctc_loss(
            &ctc_lp_cpu,
            &ctc_t_cpu,
            &[4, 3],
            &[2, 1],
            0,
            LossReduction::Mean,
            false,
        )?;
        let l_g = ctc_loss(
            &ctc_lpg,
            &ctc_tg,
            &[4, 3],
            &[2, 1],
            0,
            LossReduction::Mean,
            false,
        )?;
        assert_close_f32(
            &format!("igpu.{dtype}.ctc"),
            &l_g.to_f32_vec()?,
            &l_c.to_f32_vec()?,
            tol * 2.0,
        );
        let _ = grad_ext(
            &[l_g],
            std::slice::from_ref(&ctc_lpg),
            None,
            false,
            false,
            false,
        )?;

        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "Expected zero CPU fallback ops on iGPU for {dtype}, got before={before:?} after={after:?}"
        );
        assert!(
            after.igpu_ops > before.igpu_ops,
            "Expected native iGPU ops > 0 for {dtype}, got before={before:?} after={after:?}"
        );
    }
    Ok(())
}

#[test]
fn nll_and_ctc_create_graph_adjoints_and_kl_div_negative_target_nan() -> FireResult<()> {
    // 1) NllLoss create_graph=true: for z = nll_loss(x)^2, d^2(z)/dx^2 = 2 * (dnll/dx)^2.
    let x = Tensor::from_f64(&[-0.3, -1.2, -0.8, -0.5, -0.9, -0.4], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let tgt = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
    let w = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    for red in [LossReduction::Mean, LossReduction::Sum] {
        let loss = nll_loss(&x, &tgt, Some(&w), -100, red)?;
        let z = loss.square()?;
        let g1 = grad_ext(&[z], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing nll g1".into()))?;
        assert!(g1.requires_grad(), "nll {red:?} g1 must require grad");
        let v = Tensor::from_f64(&[0.4, -0.7, 1.1, -0.2, 0.5, 0.9], &[2, 3], Device::Cpu)?;
        let g2 = grad_ext(
            &[g1.mul(&v)?.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing nll g2".into()))?;

        // Compare against central finite difference of g1_dot_v wrt x.
        let eps = 1e-6_f64;
        let x_vals = x.to_f64_vec()?;
        let v_vals = v.to_f64_vec()?;
        let mut expected = vec![0.0_f64; x_vals.len()];
        for i in 0..x_vals.len() {
            let mut xp = x_vals.clone();
            let mut xm = x_vals.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let tp = Tensor::from_f64(&xp, &[2, 3], Device::Cpu)?.with_requires_grad(true);
            let tm = Tensor::from_f64(&xm, &[2, 3], Device::Cpu)?.with_requires_grad(true);
            let gp = grad_ext(
                &[nll_loss(&tp, &tgt, Some(&w), -100, red)?.square()?],
                &[tp],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing gp".into()))?
                .to_f64_vec()?;
            let gm = grad_ext(
                &[nll_loss(&tm, &tgt, Some(&w), -100, red)?.square()?],
                &[tm],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing gm".into()))?
                .to_f64_vec()?;
            let fp: f64 = gp.iter().zip(&v_vals).map(|(a, b)| a * b).sum();
            let fm: f64 = gm.iter().zip(&v_vals).map(|(a, b)| a * b).sum();
            expected[i] = (fp - fm) / (2.0 * eps);
        }
        assert_close_f64(
            &format!("nll.{red:?}.g2"),
            &g2.to_f64_vec()?,
            &expected,
            1e-6,
        );
    }

    // 2) CtcLoss create_graph=true linear adjoint wrt grad_output.
    let lp = Tensor::from_f64(
        &[
            -0.8, -1.1, -1.4, -0.5, -1.3, -1.2, // t=0, N=2, C=3
            -1.2, -0.7, -1.1, -1.0, -0.9, -0.8, // t=1
            -0.6, -1.4, -1.0, -1.1, -0.7, -1.2, // t=2
        ],
        &[3, 2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let ctc_t = Tensor::from_i64(&[1, 2], &[2], Device::Cpu)?;
    let go = Tensor::from_f64(&[1.3, -0.7], &[2], Device::Cpu)?.with_requires_grad(true);
    let loss_ctc = ctc_loss(&lp, &ctc_t, &[3, 3], &[1, 1], 0, LossReduction::None, false)?;
    let g_lp = grad_ext(
        &[loss_ctc],
        std::slice::from_ref(&lp),
        Some(std::slice::from_ref(&go)),
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing ctc g_lp".into()))?;
    assert!(g_lp.requires_grad(), "ctc g_lp must require grad");
    let v_ctc = Tensor::from_f64(
        &(0..18)
            .map(|i| ((i as f64) * 0.41).sin())
            .collect::<Vec<_>>(),
        &[3, 2, 3],
        Device::Cpu,
    )?;
    let g_go = grad_ext(
        &[g_lp.mul(&v_ctc)?.sum_dims(&[], false)?],
        std::slice::from_ref(&go),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing ctc g_go".into()))?;
    // Expected d/d(go[b]) <v_ctc, J * go> == sum_{t, c} v_ctc[t, b, c] * J[t, b, c].
    let ones = Tensor::ones(&[2], DType::F64, Device::Cpu)?;
    let loss_unit = ctc_loss(&lp, &ctc_t, &[3, 3], &[1, 1], 0, LossReduction::None, false)?;
    let j_unit = grad_ext(&[loss_unit], &[lp], Some(&[ones]), false, false, false)?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing ctc unit J".into()))?;
    let exp_g_go = v_ctc.mul(&j_unit)?.sum_dims(&[0, 2], false)?.to_f64_vec()?;
    assert_close_f64("ctc.adjoint.g_go", &g_go.to_f64_vec()?, &exp_g_go, 1e-12);

    // 3) kl_div (!log_target) create_graph=true masks ONLY t == 0.0 (t < 0 yields NaN in grad_target).
    let kl_x = Tensor::from_f64(&[-1.0, -0.5, -0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    let kl_t = Tensor::from_f64(&[0.0, -0.2, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
    let kl_out = kl_div(&kl_x, &kl_t, LossReduction::Sum, false)?;
    let kl_grads = grad_ext(&[kl_out], &[kl_x, kl_t], None, false, true, false)?;
    let gx = kl_grads[0]
        .as_ref()
        .ok_or_else(|| FireError::InvalidArgument("missing kl gx".into()))?
        .to_f64_vec()?;
    let gt = kl_grads[1]
        .as_ref()
        .ok_or_else(|| FireError::InvalidArgument("missing kl gt".into()))?
        .to_f64_vec()?;
    assert_eq!(gx[0], 0.0);
    assert_close_f64("kl.gx_neg_pos", &[gx[1], gx[2]], &[0.2, -0.5], 1e-12);
    assert_eq!(gt[0], 0.0);
    assert!(
        gt[1].is_nan(),
        "expected NaN grad_target for t < 0, got {}",
        gt[1]
    );
    assert!(gt[2].is_finite());
    Ok(())
}
