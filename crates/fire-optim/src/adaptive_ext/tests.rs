use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use super::*;
use crate::param_group::ParamGroup;

fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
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
fn adam_coupled_wd_amsgrad_and_maximize_parity() -> FireResult<()> {
    let init = [1.5f64, -2.0, 0.25, 3.0];
    let grads = [[0.4f64, -0.8, 0.2, -0.5], [0.1, -0.2, 0.6, -0.1]];
    let cfg = AdamConfig {
        lr: 0.05,
        betas: (0.9, 0.99),
        eps: 1e-8,
        weight_decay: 0.02,
        amsgrad: true,
        maximize: true,
    };

    let p = Tensor::from_f64(&init, &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let mut opt = Adam::new(vec![p.clone()], cfg)?;
    assert_eq!(opt.state_bytes(), 0);

    let mut ref_p = init;
    let mut ref_m = [0.0f64; 4];
    let mut ref_v = [0.0f64; 4];
    let mut ref_vmax = [0.0f64; 4];

    for (idx, g_vals) in grads.iter().enumerate() {
        let t = (idx + 1) as f64;
        p.set_grad(Some(Tensor::from_f64(g_vals, &[2, 2], Device::Cpu)?));
        opt.step()?;

        let bc1 = 1.0 - cfg.betas.0.powf(t);
        let bc2 = 1.0 - cfg.betas.1.powf(t);
        for i in 0..4 {
            let g = -g_vals[i] + cfg.weight_decay * ref_p[i];
            ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
            ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
            ref_vmax[i] = ref_vmax[i].max(ref_v[i]);
            let denom = (ref_vmax[i] / bc2).sqrt() + cfg.eps;
            ref_p[i] -= (cfg.lr / bc1) * (ref_m[i] / denom);
        }
        assert_close("adam step", &p.to_f64_vec()?, &ref_p, 1e-12);
    }

    assert_close(
        "adam pytorch 2.14.1 golden",
        &p.to_f64_vec()?,
        &[
            1.5898430439362483,
            -2.090499079035269,
            0.34571426243896686,
            2.9075232115616565,
        ],
        1e-12,
    );

    // 3 F64 state tensors (m, v, v_max) * 4 elements * 8 bytes = 96 bytes
    assert_eq!(opt.state_bytes(), 96);

    // Checkpoint round-trip parity
    let sd = opt.state_dict();
    let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[2, 2], Device::Cpu)?;
    let mut opt2 = Adam::new(vec![p2.clone()], AdamConfig::default())?;
    opt2.load_state_dict(&sd)?;
    let g3 = [0.3, -0.4, 0.5, 0.2];
    p.set_grad(Some(Tensor::from_f64(&g3, &[2, 2], Device::Cpu)?));
    p2.set_grad(Some(Tensor::from_f64(&g3, &[2, 2], Device::Cpu)?));
    opt.step()?;
    opt2.step()?;
    assert_close("adam resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
    Ok(())
}

#[test]
fn rmsprop_centered_and_momentum_parity() -> FireResult<()> {
    let init = [1.0f64, -1.5, 2.5];
    let grads = [[0.5f64, -0.3, 0.8], [-0.2, 0.6, -0.4]];
    let cfg = RMSpropConfig {
        lr: 0.02,
        alpha: 0.9,
        eps: 1e-8,
        weight_decay: 0.01,
        momentum: 0.5,
        centered: true,
    };

    let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
    let mut opt = RMSprop::new(vec![p.clone()], cfg)?;

    let mut ref_p = init;
    let mut ref_v = [0.0f64; 3];
    let mut ref_ga = [0.0f64; 3];
    let mut ref_buf = [0.0f64; 3];

    for g_vals in &grads {
        p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
        opt.step()?;
        for i in 0..3 {
            let g = g_vals[i] + cfg.weight_decay * ref_p[i];
            ref_v[i] = cfg.alpha * ref_v[i] + (1.0 - cfg.alpha) * g * g;
            ref_ga[i] = cfg.alpha * ref_ga[i] + (1.0 - cfg.alpha) * g;
            let avg = (ref_v[i] - ref_ga[i] * ref_ga[i]).sqrt() + cfg.eps;
            ref_buf[i] = cfg.momentum * ref_buf[i] + g / avg;
            ref_p[i] -= cfg.lr * ref_buf[i];
        }
        assert_close("rmsprop", &p.to_f64_vec()?, &ref_p, 1e-12);
    }
    assert_close(
        "rmsprop pytorch 2.14.1 golden",
        &p.to_f64_vec()?,
        &[0.9235031480054564, -1.456940239637206, 2.4276152506487025],
        1e-12,
    );
    // square_avg + grad_avg + momentum_buffer = 3 * 3 * 8 = 72 bytes
    assert_eq!(opt.state_bytes(), 72);

    let sd = opt.state_dict();
    let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
    let mut opt2 = RMSprop::new(vec![p2.clone()], RMSpropConfig::default())?;
    opt2.load_state_dict(&sd)?;
    let g3 = [0.1, 0.2, -0.3];
    p.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
    p2.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
    opt.step()?;
    opt2.step()?;
    assert_close("rmsprop resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
    Ok(())
}

#[test]
fn adagrad_lr_decay_and_initial_accumulator_parity() -> FireResult<()> {
    let init = [2.0f64, -1.0];
    let grads = [[0.6f64, -0.4], [0.3, 0.8], [-0.5, 0.2]];
    let cfg = AdagradConfig {
        lr: 0.1,
        lr_decay: 0.25,
        weight_decay: 0.05,
        initial_accumulator_value: 0.1,
        eps: 1e-10,
    };

    let p = Tensor::from_f64(&init, &[2], Device::Cpu)?;
    let mut opt = Adagrad::new(vec![p.clone()], cfg)?;

    let mut ref_p = init;
    let mut ref_sum = [cfg.initial_accumulator_value; 2];

    for (step, g_vals) in grads.iter().enumerate() {
        p.set_grad(Some(Tensor::from_f64(g_vals, &[2], Device::Cpu)?));
        opt.step()?;
        let clr = cfg.lr / (1.0 + (step as f64) * cfg.lr_decay);
        for i in 0..2 {
            let g = g_vals[i] + cfg.weight_decay * ref_p[i];
            ref_sum[i] += g * g;
            ref_p[i] -= clr * g / (ref_sum[i].sqrt() + cfg.eps);
        }
        assert_close("adagrad", &p.to_f64_vec()?, &ref_p, 1e-12);
    }
    assert_close(
        "adagrad pytorch 2.14.1 golden",
        &p.to_f64_vec()?,
        &[1.9006265482146136, -0.9934539672391526],
        1e-12,
    );
    assert_eq!(opt.state_bytes(), 16);
    Ok(())
}

#[test]
fn adadelta_exact_parity_and_state_dict() -> FireResult<()> {
    let init = [1.0f64, -2.0, 0.5];
    let grads = [[0.4f64, -0.7, 0.2], [0.9, 0.1, -0.3]];
    let cfg = AdadeltaConfig {
        lr: 1.0,
        rho: 0.9,
        eps: 1e-6,
        weight_decay: 0.01,
    };

    let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
    let mut opt = Adadelta::new(vec![p.clone()], cfg)?;

    let mut ref_p = init;
    let mut ref_sq = [0.0f64; 3];
    let mut ref_acc = [0.0f64; 3];

    for g_vals in &grads {
        p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
        opt.step()?;
        for i in 0..3 {
            let g = g_vals[i] + cfg.weight_decay * ref_p[i];
            ref_sq[i] = cfg.rho * ref_sq[i] + (1.0 - cfg.rho) * g * g;
            let std = (ref_sq[i] + cfg.eps).sqrt();
            let delta = (ref_acc[i] + cfg.eps).sqrt() / std * g;
            ref_acc[i] = cfg.rho * ref_acc[i] + (1.0 - cfg.rho) * delta * delta;
            ref_p[i] -= cfg.lr * delta;
        }
        assert_close("adadelta", &p.to_f64_vec()?, &ref_p, 1e-12);
    }

    assert_close(
        "adadelta pytorch 2.14.1 golden",
        &p.to_f64_vec()?,
        &[0.9927256796310565, -1.9973581745482192, 0.5005716140930582],
        1e-12,
    );

    let sd = opt.state_dict();
    let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
    let mut opt2 = Adadelta::new(vec![p2.clone()], AdadeltaConfig::default())?;
    opt2.load_state_dict(&sd)?;
    let g3 = [-0.2, 0.5, 0.4];
    p.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
    p2.set_grad(Some(Tensor::from_f64(&g3, &[3], Device::Cpu)?));
    opt.step()?;
    opt2.step()?;
    assert_close(
        "adadelta resume",
        &p2.to_f64_vec()?,
        &p.to_f64_vec()?,
        1e-13,
    );
    Ok(())
}

#[test]
fn nadam_coupled_and_decoupled_parity() -> FireResult<()> {
    for decoupled in [false, true] {
        let init = [0.8f64, -1.2, 0.4];
        let grads = [[0.3f64, -0.6, 0.5], [-0.1, 0.4, -0.2], [0.2, -0.3, 0.7]];
        let cfg = NAdamConfig {
            lr: 0.02,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.05,
            momentum_decay: 0.004,
            decoupled_weight_decay: decoupled,
        };

        let p = Tensor::from_f64(&init, &[3], Device::Cpu)?;
        let mut opt = NAdam::new(vec![p.clone()], cfg)?;

        let mut ref_p = init;
        let mut ref_m = [0.0f64; 3];
        let mut ref_v = [0.0f64; 3];
        let mut mu_prod = 1.0f64;

        for (idx, g_vals) in grads.iter().enumerate() {
            let t = (idx + 1) as f64;
            p.set_grad(Some(Tensor::from_f64(g_vals, &[3], Device::Cpu)?));
            opt.step()?;

            let mu_t = cfg.betas.0 * (1.0 - 0.5 * 0.96_f64.powf(t * cfg.momentum_decay));
            let mu_next = cfg.betas.0 * (1.0 - 0.5 * 0.96_f64.powf((t + 1.0) * cfg.momentum_decay));
            mu_prod *= mu_t;
            let mu_prod_next = mu_prod * mu_next;
            let bc2 = 1.0 - cfg.betas.1.powf(t);

            for i in 0..3 {
                let g = if decoupled {
                    ref_p[i] *= 1.0 - cfg.lr * cfg.weight_decay;
                    g_vals[i]
                } else {
                    g_vals[i] + cfg.weight_decay * ref_p[i]
                };
                ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
                ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
                let denom = (ref_v[i] / bc2).sqrt() + cfg.eps;
                let m_hat = (mu_next / (1.0 - mu_prod_next)) * ref_m[i]
                    + ((1.0 - mu_t) / (1.0 - mu_prod)) * g;
                ref_p[i] -= cfg.lr * m_hat / denom;
            }
            assert_close("nadam", &p.to_f64_vec()?, &ref_p, 1e-12);
        }

        let golden_nadam = if decoupled {
            [0.7691869414436144, -1.1769150564315654, 0.36599110974416543]
        } else {
            [0.7676178436941506, -1.1770638260560644, 0.36616248884524955]
        };
        assert_close(
            "nadam pytorch 2.14.1 golden",
            &p.to_f64_vec()?,
            &golden_nadam,
            1e-12,
        );

        // State dict preserves mu_product across resume
        let sd = opt.state_dict();
        let p2 = Tensor::from_f64(&p.to_f64_vec()?, &[3], Device::Cpu)?;
        let mut opt2 = NAdam::new(vec![p2.clone()], NAdamConfig::default())?;
        opt2.load_state_dict(&sd)?;
        let g4 = [0.15, -0.25, 0.35];
        p.set_grad(Some(Tensor::from_f64(&g4, &[3], Device::Cpu)?));
        p2.set_grad(Some(Tensor::from_f64(&g4, &[3], Device::Cpu)?));
        opt.step()?;
        opt2.step()?;
        assert_close("nadam resume", &p2.to_f64_vec()?, &p.to_f64_vec()?, 1e-13);
    }
    Ok(())
}

#[test]
fn radam_unrectified_and_rectified_phases_parity() -> FireResult<()> {
    // With beta2 = 0.999, steps 1..=4 have rho_t <= 5 (unrectified), step >= 5 has rho_t > 5 (rectified).
    let init = [1.2f64, -0.7];
    let cfg = RAdamConfig {
        lr: 0.05,
        betas: (0.9, 0.999),
        eps: 1e-8,
        weight_decay: 0.01,
        decoupled_weight_decay: true,
    };
    let p = Tensor::from_f64(&init, &[2], Device::Cpu)?;
    let mut opt = RAdam::new(vec![p.clone()], cfg)?;

    let mut ref_p = init;
    let mut ref_m = [0.0f64; 2];
    let mut ref_v = [0.0f64; 2];
    let rho_inf = 2.0 / (1.0 - cfg.betas.1) - 1.0;

    let mut saw_unrect = false;
    let mut saw_rect = false;

    for step in 1..=7 {
        let t = step as f64;
        let g_vals = [0.3 * t.sin(), -0.4 * t.cos()];
        p.set_grad(Some(Tensor::from_f64(&g_vals, &[2], Device::Cpu)?));
        opt.step()?;

        let bc1 = 1.0 - cfg.betas.0.powf(t);
        let b2_t = cfg.betas.1.powf(t);
        let bc2 = 1.0 - b2_t;
        let rho_t = rho_inf - 2.0 * t * b2_t / bc2;

        for i in 0..2 {
            ref_p[i] *= 1.0 - cfg.lr * cfg.weight_decay;
            let g = g_vals[i];
            ref_m[i] = cfg.betas.0 * ref_m[i] + (1.0 - cfg.betas.0) * g;
            ref_v[i] = cfg.betas.1 * ref_v[i] + (1.0 - cfg.betas.1) * g * g;
            let m_hat = ref_m[i] / bc1;
            if rho_t > 5.0 {
                saw_rect = true;
                let rect = (((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                    / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                    .sqrt();
                let l_t = bc2.sqrt() / (ref_v[i].sqrt() + cfg.eps);
                ref_p[i] -= cfg.lr * m_hat * rect * l_t;
            } else {
                saw_unrect = true;
                ref_p[i] -= cfg.lr * m_hat;
            }
        }
        assert_close("radam", &p.to_f64_vec()?, &ref_p, 1e-12);
    }
    assert!(saw_unrect && saw_rect);
    assert_close(
        "radam pytorch 2.14.1 golden",
        &p.to_f64_vec()?,
        &[1.1591784681398554, -0.7063139847172235],
        1e-12,
    );
    Ok(())
}

#[test]
fn adafactor_factored_matrix_and_unfactored_vector_parity() -> FireResult<()> {
    let m_init = [1.0f64, -2.0, 0.5, 1.5, -0.5, 2.0]; // [2, 3]
    let v_init = [0.5f64, -1.0, 0.25]; // [3]
    let cfg = AdafactorConfig {
        lr: 0.05,
        beta2_decay: -0.8,
        eps: (1e-30, 1e-3),
        d: 1.0,
        weight_decay: 0.01,
    };

    let p_mat = Tensor::from_f64(&m_init, &[2, 3], Device::Cpu)?;
    let p_vec = Tensor::from_f64(&v_init, &[3], Device::Cpu)?;
    let mut opt = Adafactor::new(vec![p_mat.clone(), p_vec.clone()], cfg)?;

    let mut ref_m = m_init;
    let mut ref_row = [0.0f64; 2];
    let mut ref_col = [0.0f64; 3];
    let mut ref_v = v_init;
    let mut ref_vvar = [0.0f64; 3];

    let g_mats = [
        [0.2, -0.4, 0.6, -0.1, 0.3, -0.5],
        [-0.3, 0.5, -0.2, 0.4, -0.6, 0.1],
    ];
    let g_vecs = [[0.4, -0.8, 0.2], [-0.2, 0.3, -0.5]];

    for step in 0..2 {
        let t = (step + 1) as f64;
        p_mat.set_grad(Some(Tensor::from_f64(&g_mats[step], &[2, 3], Device::Cpu)?));
        p_vec.set_grad(Some(Tensor::from_f64(&g_vecs[step], &[3], Device::Cpu)?));
        opt.step()?;

        let one_minus_b2 = t.powf(cfg.beta2_decay);
        let rho_t = cfg.lr.min(1.0 / t.sqrt());

        // Matrix reference (2x3)
        let p_rms = (ref_m.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
        let alpha_m = cfg.eps.1.max(p_rms) * rho_t;
        for x in &mut ref_m {
            *x *= 1.0 - cfg.lr * cfg.weight_decay;
        }
        let gm = &g_mats[step];
        for r in 0..2 {
            let rm = (0..3).map(|c| gm[r * 3 + c].powi(2)).sum::<f64>() / 3.0;
            ref_row[r] = ref_row[r] + one_minus_b2 * (rm - ref_row[r]);
        }
        for c in 0..3 {
            let cm = (0..2).map(|r| gm[r * 3 + c].powi(2)).sum::<f64>() / 2.0;
            ref_col[c] = ref_col[c] + one_minus_b2 * (cm - ref_col[c]);
        }
        let row_mean = ((ref_row[0] + ref_row[1]) / 2.0).max(cfg.eps.0);
        let mut u_m = [0.0f64; 6];
        for r in 0..2 {
            for c in 0..3 {
                let est = ref_row[r] * ref_col[c] / row_mean;
                u_m[r * 3 + c] = gm[r * 3 + c] / est.sqrt().max(cfg.eps.0);
            }
        }
        let u_rms = (u_m.iter().map(|x| x * x).sum::<f64>() / 6.0).sqrt();
        let denom_m = 1.0f64.max(u_rms / cfg.d);
        for i in 0..6 {
            ref_m[i] -= (alpha_m / denom_m) * u_m[i];
        }
        assert_close("adafactor mat", &p_mat.to_f64_vec()?, &ref_m, 1e-12);

        // Vector reference (3)
        let v_rms = (ref_v.iter().map(|x| x * x).sum::<f64>() / 3.0).sqrt();
        let alpha_v = cfg.eps.1.max(v_rms) * rho_t;
        for x in &mut ref_v {
            *x *= 1.0 - cfg.lr * cfg.weight_decay;
        }
        let gv = &g_vecs[step];
        let mut u_v = [0.0f64; 3];
        for i in 0..3 {
            ref_vvar[i] = ref_vvar[i] + one_minus_b2 * (gv[i] * gv[i] - ref_vvar[i]);
            u_v[i] = gv[i] / ref_vvar[i].sqrt().max(cfg.eps.0);
        }
        let uv_rms = (u_v.iter().map(|x| x * x).sum::<f64>() / 3.0).sqrt();
        let denom_v = 1.0f64.max(uv_rms / cfg.d);
        for i in 0..3 {
            ref_v[i] -= (alpha_v / denom_v) * u_v[i];
        }
        assert_close("adafactor vec", &p_vec.to_f64_vec()?, &ref_v, 1e-12);
    }

    assert_close(
        "adafactor mat pytorch 2.14.1 golden",
        &p_mat.to_f64_vec()?,
        &[
            0.9919480750175542,
            -1.9994624356523425,
            0.4676534272647345,
            1.4516712988025602,
            -0.47951086535739873,
            2.0518068421595297,
        ],
        1e-12,
    );
    assert_close(
        "adafactor vec pytorch 2.14.1 golden",
        &p_vec.to_f64_vec()?,
        &[0.48739077894551064, -0.9826002799861968, 0.2561274956980815],
        1e-12,
    );

    // Sublinear memory check: row_var (2) + col_var (3) + vec_var (3) = 8 F64s = 64 bytes
    assert_eq!(opt.state_bytes(), 64);

    // State dict round-trip
    let sd = opt.state_dict();
    let p_mat2 = Tensor::from_f64(&p_mat.to_f64_vec()?, &[2, 3], Device::Cpu)?;
    let p_vec2 = Tensor::from_f64(&p_vec.to_f64_vec()?, &[3], Device::Cpu)?;
    let mut opt2 = Adafactor::new(
        vec![p_mat2.clone(), p_vec2.clone()],
        AdafactorConfig::default(),
    )?;
    opt2.load_state_dict(&sd)?;
    p_mat.set_grad(Some(Tensor::from_f64(&g_mats[0], &[2, 3], Device::Cpu)?));
    p_vec.set_grad(Some(Tensor::from_f64(&g_vecs[0], &[3], Device::Cpu)?));
    p_mat2.set_grad(Some(Tensor::from_f64(&g_mats[0], &[2, 3], Device::Cpu)?));
    p_vec2.set_grad(Some(Tensor::from_f64(&g_vecs[0], &[3], Device::Cpu)?));
    opt.step()?;
    opt2.step()?;
    assert_close(
        "adafactor mat resume",
        &p_mat2.to_f64_vec()?,
        &p_mat.to_f64_vec()?,
        1e-13,
    );
    assert_close(
        "adafactor vec resume",
        &p_vec2.to_f64_vec()?,
        &p_vec.to_f64_vec()?,
        1e-13,
    );
    Ok(())
}

#[test]
fn multi_group_and_meta_zero_bytes() -> FireResult<()> {
    let p1 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
    let p2 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
    let g = Tensor::from_f64(&[0.5, 0.5], &[2], Device::Cpu)?;
    p1.set_grad(Some(g.clone()));
    p2.set_grad(Some(g));

    let mut opt = Adam::from_groups(
        vec![
            ParamGroup::new(vec![p1.clone()], 0.1),
            ParamGroup::new(vec![p2.clone()], 0.01),
        ],
        AdamConfig::default(),
    )?;
    opt.step()?;
    let v1 = p1.to_f64_vec()?;
    let v2 = p2.to_f64_vec()?;
    assert!((1.0 - v1[0]) > (1.0 - v2[0]) * 5.0);

    let meta_p = Tensor::zeros(&[4, 4], DType::F32, Device::Meta)?;
    let mut meta_opt = Adafactor::new(vec![meta_p], AdafactorConfig::default())?;
    meta_opt.step()?;
    assert_eq!(meta_opt.state_bytes(), 0);
    Ok(())
}

#[test]
fn adaptive_optimizers_live_igpu_device_resident_parity() -> FireResult<()> {
    if Tensor::zeros(&[1], DType::F32, Device::Igpu).is_err() {
        return Ok(());
    }

    let init = [1.0f32, -1.5, 0.75, 2.25, -0.5, 1.25];
    let g1 = [0.2f32, -0.3, 0.4, -0.1, 0.5, -0.2];
    let g2 = [-0.15f32, 0.25, -0.35, 0.45, -0.1, 0.3];

    macro_rules! check_igpu_parity {
        ($name:expr, $ctor:expr) => {{
            let p_cpu = Tensor::from_f32(&init, &[2, 3], Device::Cpu)?;
            let p_gpu = Tensor::from_f32(&init, &[2, 3], Device::Igpu)?;
            let mut opt_cpu = ($ctor)(vec![p_cpu.clone()])?;
            let mut opt_gpu = ($ctor)(vec![p_gpu.clone()])?;

            for g_data in [&g1, &g2] {
                p_cpu.set_grad(Some(Tensor::from_f32(g_data, &[2, 3], Device::Cpu)?));
                p_gpu.set_grad(Some(Tensor::from_f32(g_data, &[2, 3], Device::Igpu)?));
                opt_cpu.step()?;
                opt_gpu.step()?;
            }

            assert_eq!(p_gpu.device(), Device::Igpu, "{}: param left iGPU", $name);
            let sd = opt_gpu.state_dict();
            assert!(!sd.tensors.is_empty(), "{}: expected state tensors", $name);
            for (k, t) in &sd.tensors {
                assert_eq!(
                    t.device(),
                    Device::Igpu,
                    "{}: state tensor {k} must stay on Device::Igpu",
                    $name
                );
            }
            assert_close($name, &p_gpu.to_f64_vec()?, &p_cpu.to_f64_vec()?, 1e-4);
        }};
    }

    check_igpu_parity!("Adam(amsgrad)", |ps| {
        Adam::new(
            ps,
            AdamConfig {
                lr: 0.02,
                amsgrad: true,
                weight_decay: 0.01,
                ..Default::default()
            },
        )
    });
    check_igpu_parity!("RMSprop(centered+mom)", |ps| {
        RMSprop::new(
            ps,
            RMSpropConfig {
                lr: 0.02,
                momentum: 0.5,
                centered: true,
                weight_decay: 0.01,
                ..Default::default()
            },
        )
    });
    check_igpu_parity!("Adagrad", |ps| {
        Adagrad::new(
            ps,
            AdagradConfig {
                lr: 0.05,
                lr_decay: 0.1,
                initial_accumulator_value: 0.05,
                ..Default::default()
            },
        )
    });
    check_igpu_parity!("Adadelta", |ps| {
        Adadelta::new(ps, AdadeltaConfig::default())
    });
    check_igpu_parity!("NAdam", |ps| {
        NAdam::new(
            ps,
            NAdamConfig {
                lr: 0.02,
                weight_decay: 0.01,
                ..Default::default()
            },
        )
    });
    check_igpu_parity!("RAdam", |ps| {
        RAdam::new(
            ps,
            RAdamConfig {
                lr: 0.02,
                betas: (0.9, 0.8), // enters rectified phase quickly
                weight_decay: 0.01,
                ..Default::default()
            },
        )
    });
    check_igpu_parity!("Adafactor", |ps| {
        Adafactor::new(
            ps,
            AdafactorConfig {
                lr: 0.05,
                weight_decay: 0.01,
                ..Default::default()
            },
        )
    });

    Ok(())
}
