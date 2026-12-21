use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use super::*;
use crate::module::Module;

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

/// Central finite-difference gradient check for scalar loss `f(&x)`.
fn finite_diff_grad<F>(x_vals: &[f32], shape: &[usize], eps: f32, f: F) -> FireResult<Vec<f32>>
where
    F: Fn(&Tensor) -> FireResult<Tensor>,
{
    let mut grad = vec![0.0f32; x_vals.len()];
    let mut buf = x_vals.to_vec();
    for i in 0..x_vals.len() {
        let orig = buf[i];
        buf[i] = orig + eps;
        let tp = Tensor::from_f32(&buf, shape, Device::Cpu)?;
        let lp = f(&tp)?.item_f32()?;
        buf[i] = orig - eps;
        let tm = Tensor::from_f32(&buf, shape, Device::Cpu)?;
        let lm = f(&tm)?.item_f32()?;
        buf[i] = orig;
        grad[i] = (lp - lm) / (2.0 * eps);
    }
    Ok(grad)
}

#[test]
fn mse_l1_smooth_l1_huber_losses_forward_and_backward() -> FireResult<()> {
    let x_data = [1.5f32, -0.25, 0.0, 2.5];
    let y_data = [0.0f32, 0.25, 0.0, 0.5];
    let y = Tensor::from_f32(&y_data, &[2, 2], Device::Cpu)?;

    // MSELoss
    let mse = MSELoss::new(Reduction::Mean);
    let x = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let l = mse.forward(&x, &y)?;
    // diffs: [1.5, -0.5, 0, 2.0], sq: [2.25, 0.25, 0, 4.0], mean = 1.625
    assert!((l.item_f32()? - 1.625).abs() < 1e-6);
    l.backward()?;
    let fd = finite_diff_grad(&x_data, &[2, 2], 1e-3, |t| mse.forward(t, &y))?;
    assert_close("mse.grad", &x.grad().expect("gx").to_f32_vec()?, &fd, 1e-3);

    // L1Loss
    let l1 = L1Loss::new(Reduction::Sum);
    let x1 = Tensor::from_f32(&[1.5, -0.5, 0.3, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y1 = Tensor::from_f32(&[0.0, 0.2, 0.8, 0.5], &[4], Device::Cpu)?;
    let l = l1.forward(&x1, &y1)?;
    assert!((l.item_f32()? - (1.5 + 0.7 + 0.5 + 1.5)).abs() < 1e-5);
    l.backward()?;
    assert_close(
        "l1.grad",
        &x1.grad().expect("gx").to_f32_vec()?,
        &[1.0, -1.0, -1.0, 1.0],
        1e-6,
    );

    // SmoothL1Loss (beta = 0.5)
    let sl1 = SmoothL1Loss::new(0.5, Reduction::Mean)?;
    let xs = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let ls = sl1.forward(&xs, &y)?;
    // |diff| = [1.5, 0.5, 0.0, 2.0]; beta=0.5 -> [1.25, 0.25, 0.0, 1.75] => mean = 0.8125
    assert!((ls.item_f32()? - 0.8125).abs() < 1e-6);
    ls.backward()?;
    assert_close(
        "smooth_l1.grad",
        &xs.grad().expect("gx").to_f32_vec()?,
        &[0.25, -0.25, 0.0, 0.25],
        1e-5,
    );

    // HuberLoss (delta = 1.0)
    let huber = HuberLoss::new(1.0, Reduction::Mean)?;
    let xh = Tensor::from_f32(&x_data, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let lh = huber.forward(&xh, &y)?;
    // |diff| = [1.5, 0.5, 0.0, 2.0] -> [1.0, 0.125, 0.0, 1.5] => mean = 0.65625
    assert!((lh.item_f32()? - 0.65625).abs() < 1e-6);
    lh.backward()?;
    let fd_h = finite_diff_grad(&x_data, &[2, 2], 1e-3, |t| huber.forward(t, &y))?;
    assert_close(
        "huber.grad",
        &xh.grad().expect("gx").to_f32_vec()?,
        &fd_h,
        1e-3,
    );
    Ok(())
}

#[test]
fn bce_and_bce_with_logits_stability_and_buffers() -> FireResult<()> {
    // BCEWithLogitsLoss with weight + pos_weight
    let logits_vals = [-20.0f32, -0.5, 0.8, 25.0];
    let target_vals = [0.0f32, 1.0, 0.0, 1.0];
    let w = Tensor::from_f32(&[1.0, 2.0, 1.5, 0.5], &[4], Device::Cpu)?;
    let pw = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?;
    let mut bce_l = BCEWithLogitsLoss::new(Some(w), Some(pw), Reduction::Mean)?;
    assert_eq!(bce_l.named_buffers().len(), 2);

    let x = Tensor::from_f32(&logits_vals, &[4], Device::Cpu)?.with_requires_grad(true);
    let y = Tensor::from_f32(&target_vals, &[4], Device::Cpu)?;
    let loss = bce_l.forward(&x, &y)?;
    assert!(loss.item_f32()?.is_finite());
    loss.backward()?;
    let fd = finite_diff_grad(&logits_vals, &[4], 1e-3, |t| bce_l.forward(t, &y))?;
    assert_close(
        "bce_logits.grad",
        &x.grad().expect("gx").to_f32_vec()?,
        &fd,
        2e-3,
    );

    // to_device_dtype converts buffers cleanly
    bce_l.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(bce_l.buffers()[0].dtype(), DType::F64);
    assert_eq!(bce_l.buffers()[1].dtype(), DType::F64);

    // BCELoss boundary x=0.0 and x=1.0 (-100 clamp, zero NaN forward and backward)
    let bce = BCELoss::new(None, Reduction::None)?;
    let p = Tensor::from_f32(&[0.0, 1.0, 0.25, 0.8], &[4], Device::Cpu)?.with_requires_grad(true);
    let t = Tensor::from_f32(&[1.0, 0.0, 1.0, 0.0], &[4], Device::Cpu)?;
    let out = bce.forward(&p, &t)?;
    let out_v = out.to_f32_vec()?;
    assert!(
        (out_v[0] - 100.0).abs() < 1e-4,
        "expected -(-100)=100 clamp, got {}",
        out_v[0]
    );
    assert!(
        (out_v[1] - 100.0).abs() < 1e-4,
        "expected 100 clamp, got {}",
        out_v[1]
    );
    assert!((out_v[2] - -(0.25f32.ln())).abs() < 1e-5);
    assert!((out_v[3] - -(0.2f32.ln())).abs() < 1e-5);
    out.sum_dims(&[], false)?.backward()?;
    let gp = p.grad().expect("gp").to_f32_vec()?;
    for &g in &gp {
        assert!(
            g.is_finite(),
            "BCELoss boundary produced non-finite grad: {gp:?}"
        );
    }
    assert!((gp[2] - (-4.0)).abs() < 1e-4);
    assert!((gp[3] - 5.0).abs() < 1e-4);
    Ok(())
}

#[test]
fn nll_kldiv_and_cosine_embedding_losses() -> FireResult<()> {
    // NLLLoss with class weights + ignore_index
    let lp = Tensor::from_f32(
        &[-0.5, -1.2, -2.0, -1.5, -0.3, -1.8, -0.9, -0.9, -0.9],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let tgt = Tensor::from_i32(&[0, -100, 2], &[3], Device::Cpu)?;
    let cw = Tensor::from_f32(&[2.0, 1.0, 3.0], &[3], Device::Cpu)?;
    let nll = NLLLoss::new(Some(cw), -100, Reduction::Mean)?;
    let l = nll.forward(&lp, &tgt)?;
    // sample 0: -(-0.5)*2.0 = 1.0; sample 1: ignored; sample 2: -(-0.9)*3.0 = 2.7
    // denominator = 2.0 + 3.0 = 5.0 => 3.7 / 5.0 = 0.74
    assert!((l.item_f32()? - 0.74).abs() < 1e-5);
    l.backward()?;
    let glp = lp.grad().expect("glp").to_f32_vec()?;
    assert_close(
        "nll.grad",
        &glp,
        &[-0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.6],
        1e-5,
    );

    // KLDivLoss: BatchMean & zero target entries & log_target=true
    let log_p =
        Tensor::from_f32(&[-1.0, -2.0, -0.5, -1.5], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let q = Tensor::from_f32(&[0.0, 1.0, 0.4, 0.6], &[2, 2], Device::Cpu)?;
    let kl = KLDivLoss::new(Reduction::BatchMean, false);
    let kl_val = kl.forward(&log_p, &q)?;
    let exp_kl =
        (0.0 + 1.0 * (0.0 - (-2.0)) + 0.4 * (0.4f32.ln() - (-0.5)) + 0.6 * (0.6f32.ln() - (-1.5)))
            / 2.0;
    assert!((kl_val.item_f32()? - exp_kl).abs() < 1e-5);
    kl_val.backward()?;
    assert_close(
        "kl.grad",
        &log_p.grad().expect("g").to_f32_vec()?,
        &[0.0, -0.5, -0.2, -0.3],
        1e-5,
    );

    let kl_log = KLDivLoss::new(Reduction::Sum, true);
    let lp2 = Tensor::from_f32(&[-1.0, -0.5], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let lq = Tensor::from_f32(&[-0.6, -0.8], &[1, 2], Device::Cpu)?;
    let v_log = kl_log.forward(&lp2, &lq)?;
    let exp_log = (-0.6f32).exp() * (-0.6 - (-1.0)) + (-0.8f32).exp() * (-0.8 - (-0.5));
    assert!((v_log.item_f32()? - exp_log).abs() < 1e-5);

    // CosineEmbeddingLoss
    let x1_vals = [1.0f32, 0.0, 0.6, 0.8];
    let x2_vals = [0.0f32, 1.0, 0.8, 0.6];
    let x1 = Tensor::from_f32(&x1_vals, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let x2 = Tensor::from_f32(&x2_vals, &[2, 2], Device::Cpu)?;
    let yt = Tensor::from_i32(&[1, -1], &[2], Device::Cpu)?;
    let cel = CosineEmbeddingLoss::new(0.2, Reduction::Mean)?;
    let cl = cel.forward(&x1, &x2, &yt)?;
    // sample 0: cos=0, y=1 -> 1-0 = 1.0
    // sample 1: cos=0.96, y=-1, margin=0.2 -> max(0, 0.96-0.2) = 0.76
    // mean = 0.88
    assert!((cl.item_f32()? - 0.88).abs() < 1e-5);
    cl.backward()?;
    let fd = finite_diff_grad(&x1_vals, &[2, 2], 1e-3, |t| cel.forward(t, &x2, &yt))?;
    assert_close(
        "cos_emb.grad",
        &x1.grad().expect("gx1").to_f32_vec()?,
        &fd,
        2e-3,
    );

    // 1D unbatched CosineEmbeddingLoss returns 0D scalar
    let u1 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
    let u2 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?;
    let uy = Tensor::from_i32(&[1], &[], Device::Cpu)?;
    let ul = CosineEmbeddingLoss::new(0.0, Reduction::None)?.forward(&u1, &u2, &uy)?;
    assert_eq!(ul.rank(), 0);
    assert!(ul.item_f32()?.abs() < 1e-5);

    // Spatial 3D NLLLoss [N=1, C=2, L=2] with target [1, 2]
    let lp3 = Tensor::from_f32(&[-0.2, -0.5, -1.7, -0.9], &[1, 2, 2], Device::Cpu)?;
    let t3 = Tensor::from_i32(&[0, 1], &[1, 2], Device::Cpu)?;
    let nll3 = NLLLoss::new(None, -100, Reduction::None)?.forward(&lp3, &t3)?;
    assert_eq!(nll3.dims(), &[1, 2]);
    assert_close("nll3", &nll3.to_f32_vec()?, &[0.2, 0.9], 1e-6);
    Ok(())
}

#[test]
fn ctc_loss_exact_alpha_beta_forward_backward_and_zero_infinity() -> FireResult<()> {
    // Test T=4, N=2, C=4 (blank=0), targets with repeated label [1, 1] and [2, 3].
    let logits_vals: Vec<f32> = (0..4 * 2 * 4)
        .map(|i| (((i + 1) as f32) * 0.43).sin() * 0.8)
        .collect();
    let logits = Tensor::from_f32(&logits_vals, &[4, 2, 4], Device::Cpu)?.with_requires_grad(true);
    let log_probs = logits.log_softmax(-1)?;
    let targets = Tensor::from_i32(&[1, 1, 2, 3], &[4], Device::Cpu)?;
    let ctc = CTCLoss::new(0, Reduction::Mean, false);
    let loss = ctc.forward(&log_probs, &targets, &[4, 3], &[2, 2])?;
    assert!(loss.item_f32()?.is_finite());

    // Verify forward against brute-force enumeration of all C^T alignments for sample 0 (T=4, target=[1,1])
    let lp_all = log_probs.to_f64_vec()?;
    let collapse = |seq: &[usize]| -> Vec<usize> {
        let mut out = Vec::new();
        let mut prev: Option<usize> = None;
        for &c in seq {
            if Some(c) != prev {
                if c != 0 {
                    out.push(c);
                }
                prev = Some(c);
            }
        }
        out
    };
    let mut prob_sum_0 = 0.0f64;
    for c0 in 0..4 {
        for c1 in 0..4 {
            for c2 in 0..4 {
                for c3 in 0..4 {
                    if collapse(&[c0, c1, c2, c3]) == [1, 1] {
                        let lp = lp_all[c0] + lp_all[8 + c1] + lp_all[16 + c2] + lp_all[24 + c3];
                        prob_sum_0 += lp.exp();
                    }
                }
            }
        }
    }
    let mut prob_sum_1 = 0.0f64;
    for c0 in 0..4 {
        for c1 in 0..4 {
            for c2 in 0..4 {
                if collapse(&[c0, c1, c2]) == [2, 3] {
                    let lp = lp_all[4 + c0] + lp_all[12 + c1] + lp_all[20 + c2];
                    prob_sum_1 += lp.exp();
                }
            }
        }
    }
    let exp_loss = ((-prob_sum_0.ln()) / 2.0 + (-prob_sum_1.ln()) / 2.0) / 2.0;
    assert!(
        (f64::from(loss.item_f32()?) - exp_loss).abs() < 1e-5,
        "CTC forward mismatch: got {}, expected {exp_loss}",
        loss.item_f32()?
    );

    // Verify backward wrt logits against central finite differences!
    loss.backward()?;
    let got_grad = logits.grad().expect("grad_logits").to_f32_vec()?;
    let fd_grad = finite_diff_grad(&logits_vals, &[4, 2, 4], 1e-3, |t| {
        let lp = t.log_softmax(-1)?;
        ctc.forward(&lp, &targets, &[4, 3], &[2, 2])
    })?;
    assert_close("ctc.grad_logits", &got_grad, &fd_grad, 2e-3);

    // Verify zero_infinity=true handles impossible alignment (T=2 < target=[1,1] needing >=3 steps)
    let logits_short =
        Tensor::from_f32(&logits_vals[..8], &[2, 1, 4], Device::Cpu)?.with_requires_grad(true);
    let lp_short = logits_short.log_softmax(-1)?;
    let tgt_imp = Tensor::from_i32(&[1, 1], &[1, 2], Device::Cpu)?;
    let ctc_zi = CTCLoss::new(0, Reduction::Mean, true);
    let l_zi = ctc_zi.forward(&lp_short, &tgt_imp, &[2], &[2])?;
    assert_eq!(l_zi.item_f32()?, 0.0);
    l_zi.backward()?;
    for &g in &logits_short.grad().expect("g").to_f32_vec()? {
        assert_eq!(g, 0.0);
    }
    Ok(())
}

#[test]
fn all_activation_modules_forward_backward_and_lifecycle() -> FireResult<()> {
    let x_vals = [-3.5f32, -1.0, 0.0, 0.75, 4.0];
    let shape = [5usize];

    let check_act = |name: &str, m: &dyn Module| -> FireResult<()> {
        let x = Tensor::from_f32(&x_vals, &shape, Device::Cpu)?.with_requires_grad(true);
        let y = m.forward(&x)?;
        let loss = y.sum_dims(&[], false)?;
        loss.backward()?;
        let gx = x.grad().expect("gx").to_f32_vec()?;
        for &g in &gx {
            assert!(g.is_finite(), "{name}: non-finite grad {gx:?}");
        }
        // Check finite differences at smooth non-kink points (-1.0 and 0.75)
        let fd = finite_diff_grad(&x_vals, &shape, 1e-3, |t| {
            m.forward(t)?.sum_dims(&[], false)
        })?;
        assert!(
            (gx[1] - fd[1]).abs() < 5e-3 && (gx[3] - fd[3]).abs() < 5e-3,
            "{name}: grad mismatch got={gx:?}, fd={fd:?}"
        );
        Ok(())
    };

    check_act("LeakyReLU", &LeakyReLU::new(0.2)?)?;
    check_act("ELU", &ELU::new(1.5)?)?;
    check_act("SELU", &SELU::new())?;
    check_act("CELU", &CELU::new(0.8)?)?;
    check_act("Mish", &Mish::new())?;
    check_act("Hardswish", &Hardswish::new())?;
    check_act("Hardsigmoid", &Hardsigmoid::new())?;
    check_act("Hardtanh", &Hardtanh::new(-2.0, 2.0)?)?;
    check_act("Softplus", &Softplus::new(1.0, 20.0)?)?;
    check_act("Softsign", &Softsign::new())?;
    check_act("LogSigmoid", &LogSigmoid::new())?;

    // Check exact derivative at x=0 for Softplus (0.5), Mish (tanh(ln 2)=0.6), Softsign (1.0), LogSigmoid (0.5)
    for (name, m, exp_g0) in [
        (
            "Softplus@0",
            Box::new(Softplus::default()) as Box<dyn Module>,
            0.5f32,
        ),
        ("Mish@0", Box::new(Mish::new()), 0.6f32),
        ("Softsign@0", Box::new(Softsign::new()), 1.0f32),
        ("LogSigmoid@0", Box::new(LogSigmoid::new()), 0.5f32),
    ] {
        let z = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
        m.forward(&z)?.sum_dims(&[], false)?.backward()?;
        let g0 = z.grad().expect("g0").item_f32()?;
        assert!(
            (g0 - exp_g0).abs() < 1e-5,
            "{name}: expected grad {exp_g0} at 0, got {g0}"
        );
    }

    // Check extreme magnitude stability (+/-100) for ELU, SELU, Mish, Softplus, LogSigmoid
    let extreme = Tensor::from_f32(&[-100.0, 100.0], &[2], Device::Cpu)?.with_requires_grad(true);
    for m in [
        Box::new(ELU::default()) as Box<dyn Module>,
        Box::new(SELU::new()),
        Box::new(Mish::new()),
        Box::new(Softplus::default()),
        Box::new(LogSigmoid::new()),
    ] {
        let x_e = extreme.detach().with_requires_grad(true);
        let y_e = m.forward(&x_e)?;
        for &v in &y_e.to_f32_vec()? {
            assert!(v.is_finite());
        }
        y_e.sum_dims(&[], false)?.backward()?;
        for &g in &x_e.grad().expect("ge").to_f32_vec()? {
            assert!(g.is_finite());
        }
    }

    // PReLU learnable parameter, state_dict round-trip, train/eval, to_device_dtype
    let prelu = PReLU::new(3, 0.25, Device::Cpu)?;
    assert_eq!(prelu.parameters().len(), 1);
    assert_eq!(prelu.named_parameters()[0].0, "weight");
    let x_p = Tensor::from_f32(&[-2.0, 1.0, -4.0, 3.0, -1.0, 2.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let y_p = prelu.forward(&x_p)?;
    assert_close(
        "prelu.fwd",
        &y_p.to_f32_vec()?,
        &[-0.5, 1.0, -1.0, 3.0, -0.25, 2.0],
        1e-6,
    );
    y_p.sum_dims(&[], false)?.backward()?;
    assert_close(
        "prelu.grad_w",
        &prelu.weight.grad().expect("gw").to_f32_vec()?,
        &[-2.0, -1.0, -4.0],
        1e-6,
    );
    let sd = prelu.state_dict();
    let mut prelu2 = PReLU::new(3, 0.5, Device::Cpu)?;
    let report = prelu2.load_state_dict(&sd, true)?;
    assert!(report.missing_keys.is_empty() && report.unexpected_keys.is_empty());
    assert_close(
        "prelu.sd",
        &prelu2.weight.to_f32_vec()?,
        &[0.25, 0.25, 0.25],
        1e-6,
    );
    prelu2.eval();
    assert!(!prelu2.is_training());
    prelu2.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(prelu2.weight.dtype(), DType::F64);

    // GLU
    let glu = GLU::new(-1);
    let xg =
        Tensor::from_f32(&[2.0, 3.0, 0.0, 1.0], &[1, 4], Device::Cpu)?.with_requires_grad(true);
    let yg = glu.forward(&xg)?;
    assert_eq!(yg.dims(), &[1, 2]);
    let s1 = 1.0f32 / (1.0 + (-1.0f32).exp());
    assert_close("glu.fwd", &yg.to_f32_vec()?, &[1.0, 3.0 * s1], 1e-5);
    yg.sum_dims(&[], false)?.backward()?;
    assert!(xg.grad().is_some());
    Ok(())
}
