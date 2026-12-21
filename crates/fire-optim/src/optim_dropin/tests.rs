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
fn adamax_exact_pytorch_trajectory_and_state_roundtrip() -> FireResult<()> {
    let p = Tensor::from_f64(&[1.0, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let cfg = AdamaxConfig {
        lr: 0.1,
        betas: (0.9, 0.99),
        eps: 1e-8,
        weight_decay: 0.05,
        maximize: false,
    };
    let mut opt = Adamax::new(vec![p.clone()], cfg)?;

    let mut p_ref = [1.0f64, -2.0];
    let mut m_ref = [0.0f64, 0.0];
    let mut u_ref = [0.0f64, 0.0];
    let grads = [[0.5f64, -0.25], [-0.4, 0.8], [0.2, 0.1]];

    for (step_idx, g_raw) in grads.iter().enumerate() {
        let g_t = Tensor::from_f64(g_raw, &[2], Device::Cpu)?;
        p.set_grad(Some(g_t));
        opt.step()?;

        let t = (step_idx + 1) as f64;
        let clr = cfg.lr / (1.0 - cfg.betas.0.powf(t));
        for i in 0..2 {
            let g = g_raw[i] + cfg.weight_decay * p_ref[i];
            m_ref[i] = cfg.betas.0 * m_ref[i] + (1.0 - cfg.betas.0) * g;
            u_ref[i] = (cfg.betas.1 * u_ref[i]).max(g.abs() + cfg.eps);
            p_ref[i] -= clr * m_ref[i] / u_ref[i];
        }
        assert_close("adamax", &p.to_f64_vec()?, &p_ref, 1e-12);
    }

    // State dict round-trip resumes identically
    let sd = opt.state_dict();
    let p2 = Tensor::from_f64(&p_ref, &[2], Device::Cpu)?.with_requires_grad(true);
    let mut opt2 = Adamax::new(vec![p2.clone()], cfg)?;
    opt2.load_state_dict(&sd)?;

    let g4 = Tensor::from_f64(&[0.3, -0.7], &[2], Device::Cpu)?;
    p.set_grad(Some(g4.clone()));
    p2.set_grad(Some(g4));
    opt.step()?;
    opt2.step()?;
    assert_close("adamax resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-12);
    Ok(())
}

#[test]
fn asgd_exact_pytorch_trajectory_and_averaging() -> FireResult<()> {
    let p = Tensor::from_f64(&[2.0, -1.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let cfg = ASGDConfig {
        lr: 0.1,
        lambd: 1e-3,
        alpha: 0.75,
        t0: 1.0,
        weight_decay: 0.01,
        maximize: false,
    };
    let mut opt = ASGD::new(vec![p.clone()], cfg)?;

    let mut p_ref = [2.0f64, -1.0];
    let mut ax_ref = [0.0f64, 0.0];
    let mut eta = cfg.lr;
    let mut mu = 1.0f64;

    for step in 1..=4 {
        let g_raw = [0.5 * step as f64, -0.3 * step as f64];
        p.set_grad(Some(Tensor::from_f64(&g_raw, &[2], Device::Cpu)?));
        opt.step()?;

        for i in 0..2 {
            let g = g_raw[i] + cfg.weight_decay * p_ref[i];
            p_ref[i] = p_ref[i] * (1.0 - cfg.lambd * eta) - eta * g;
            if mu != 1.0 {
                ax_ref[i] += (p_ref[i] - ax_ref[i]) * mu;
            } else {
                ax_ref[i] = p_ref[i];
            }
        }
        eta = cfg.lr / (1.0 + cfg.lambd * cfg.lr * step as f64).powf(cfg.alpha);
        mu = 1.0 / ((step as f64) - cfg.t0).max(1.0);

        assert_close("asgd p", &p.to_f64_vec()?, &p_ref, 1e-12);
        let ax = opt
            .averaged_param(0, 0)
            .ok_or_else(|| FireError::BackendError("missing ax".into()))?;
        assert_close("asgd ax", &ax.to_f64_vec()?, &ax_ref, 1e-12);
    }

    // State dict round-trip
    let sd = opt.state_dict();
    let p2 = Tensor::from_f64(&p_ref, &[2], Device::Cpu)?.with_requires_grad(true);
    let mut opt2 = ASGD::new(vec![p2.clone()], cfg)?;
    opt2.load_state_dict(&sd)?;
    let g5 = Tensor::from_f64(&[-0.2, 0.4], &[2], Device::Cpu)?;
    p.set_grad(Some(g5.clone()));
    p2.set_grad(Some(g5));
    opt.step()?;
    opt2.step()?;
    assert_close("asgd resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-12);
    Ok(())
}

#[test]
fn rprop_sign_same_flip_and_zero_parity() -> FireResult<()> {
    let p = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let cfg = RpropConfig {
        lr: 0.1,
        etas: (0.5, 1.2),
        step_sizes: (1e-6, 50.0),
        maximize: false,
    };
    let mut opt = Rprop::new(vec![p.clone()], cfg)?;

    // Step 1: prev=[0, 0] -> prod=[0, 0], step_size stays 0.1, p -= sign(g) * 0.1
    p.set_grad(Some(Tensor::from_f64(&[2.0, -3.0], &[2], Device::Cpu)?));
    opt.step()?;
    assert_close("rprop s1", &p.to_f64_vec()?, &[0.9, 2.1], 1e-12);

    // Step 2: idx 0 same sign (+ -> step_size=0.12, p0=0.9-0.12=0.78);
    //         idx 1 flipped sign (- -> step_size=0.05, grad zeroed so p1 stays 2.1, prev1=0)
    p.set_grad(Some(Tensor::from_f64(&[1.5, 4.0], &[2], Device::Cpu)?));
    opt.step()?;
    assert_close("rprop s2", &p.to_f64_vec()?, &[0.78, 2.1], 1e-12);

    // Step 3: idx 0 same sign (step_size=0.144, p0=0.636);
    //         idx 1 prev1=0 -> prod=0 -> step_size stays 0.05, p1=2.1-0.05=2.05
    p.set_grad(Some(Tensor::from_f64(&[0.5, 2.0], &[2], Device::Cpu)?));
    opt.step()?;
    assert_close("rprop s3", &p.to_f64_vec()?, &[0.636, 2.05], 1e-12);
    Ok(())
}

#[test]
fn sparse_adam_leaves_zero_grad_rows_untouched() -> FireResult<()> {
    let p = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let cfg = SparseAdamConfig {
        lr: 0.1,
        betas: (0.9, 0.999),
        eps: 1e-8,
        maximize: false,
    };
    let mut opt = SparseAdam::new(vec![p.clone()], cfg)?;

    // Step 1: only row 0 has non-zero grad; rows 1 and 2 are zero.
    let g1 = Tensor::from_f64(&[0.5, -0.5, 0.0, 0.0, 0.0, 0.0], &[3, 2], Device::Cpu)?;
    p.set_grad(Some(g1));
    opt.step()?;
    let v1 = p.to_f64_vec()?;
    // Rows 1 and 2 untouched
    assert_close("sparse s1 row1-2", &v1[2..], &[3.0, 4.0, 5.0, 6.0], 1e-15);
    // Row 0 moved by exact Adam step 1 (~ +-0.1)
    assert!((v1[0] - 0.9).abs() < 1e-6 && (v1[1] - 2.1).abs() < 1e-6);

    // Step 2: row 0 now has zero grad, row 2 has non-zero grad.
    // Row 0 MUST NOT move (even though its exp_avg != 0 from step 1!) and its moments stay frozen!
    let row0_after_s1 = [v1[0], v1[1]];
    let sd1 = opt.state_dict();
    let m1_vals = sd1
        .tensors
        .get("g0.p0.exp_avg")
        .ok_or_else(|| FireError::BackendError("missing exp_avg".into()))?
        .to_f64_vec()?;

    let g2 = Tensor::from_f64(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[3, 2], Device::Cpu)?;
    p.set_grad(Some(g2));
    opt.step()?;
    let v2 = p.to_f64_vec()?;
    assert_close("sparse s2 row0 frozen", &v2[0..2], &row0_after_s1, 1e-15);
    assert_close("sparse s2 row1 frozen", &v2[2..4], &[3.0, 4.0], 1e-15);
    assert!(v2[4] < 5.0);
    // Row 0 moment buffer must also remain completely frozen
    let sd2 = opt.state_dict();
    let m2_vals = sd2
        .tensors
        .get("g0.p0.exp_avg")
        .ok_or_else(|| FireError::BackendError("missing exp_avg".into()))?
        .to_f64_vec()?;
    assert_close(
        "sparse s2 row0 moment frozen",
        &m2_vals[0..2],
        &m1_vals[0..2],
        1e-15,
    );
    Ok(())
}
