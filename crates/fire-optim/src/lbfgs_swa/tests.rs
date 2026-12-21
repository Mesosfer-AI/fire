use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use super::*;

fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn lbfgs_strong_wolfe_minimizes_rosenbrock() -> FireResult<()> {
    // f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2, global minimum at (1, 1) with f = 0.
    let xy = Tensor::from_f64(&[-1.2, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let mut opt = LBFGS::new(
        vec![xy.clone()],
        LbfgsConfig {
            lr: 1.0,
            max_iter: 40,
            max_eval: Some(80),
            tolerance_grad: 1e-8,
            tolerance_change: 1e-12,
            history_size: 20,
            line_search_fn: Some(LineSearchFn::StrongWolfe),
        },
    )?;

    let one = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
    let hundred = Tensor::from_f64(&[100.0], &[1], Device::Cpu)?;

    let _ = opt.step(|| -> FireResult<Tensor> {
        xy.zero_grad();
        let x = xy.narrow(0, 0, 1)?;
        let y = xy.narrow(0, 1, 1)?;
        let t1 = one.sub(&x)?.square()?;
        let t2 = y.sub(&x.square()?)?.square()?.mul(&hundred)?;
        let loss = t1.add(&t2)?.sum_dims(&[], false)?;
        loss.backward()?;
        Ok(loss)
    })?;

    let sol = xy.to_f64_vec()?;
    assert_close("rosenbrock strong_wolfe", &sol, &[1.0, 1.0], 1e-5);
    assert!(opt.func_evals() > 1);
    assert!(opt.state_bytes() > 0);
    Ok(())
}

#[test]
fn lbfgs_fixed_step_quadratic_and_state_dict() -> FireResult<()> {
    // f(x) = 0.5 * (2*x0^2 + 6*x1^2) - (4*x0 - 6*x1), optimum at (2, -1).
    let x = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let mut opt = LBFGS::new(
        vec![x.clone()],
        LbfgsConfig {
            lr: 0.5,
            max_iter: 5,
            max_eval: Some(10),
            tolerance_grad: 1e-9,
            tolerance_change: 1e-12,
            history_size: 10,
            line_search_fn: None,
        },
    )?;

    let eval_quad = |param: &Tensor| -> FireResult<f64> {
        let v = param.to_f64_vec()?;
        let loss = 0.5 * (2.0 * v[0] * v[0] + 6.0 * v[1] * v[1]) - (4.0 * v[0] - 6.0 * v[1]);
        let g0 = 2.0 * v[0] - 4.0;
        let g1 = 6.0 * v[1] + 6.0;
        param.set_grad(Some(Tensor::from_f64(&[g0, g1], &[2], Device::Cpu)?));
        Ok(loss)
    };

    // Run first step and verify exact PyTorch 2.14.1 parity & state_dict round-trip
    let _ = opt.step(|| eval_quad(&x))?;
    assert_close(
        "lbfgs fixed step1 pytorch 2.14.1 golden",
        &x.to_f64_vec()?,
        &[1.8190656428414118, -0.9802917454401521],
        1e-12,
    );
    let sd = opt.state_dict();

    let x2 = Tensor::from_f64(&x.to_f64_vec()?, &[2], Device::Cpu)?;
    let mut opt2 = LBFGS::new(vec![x2.clone()], LbfgsConfig::default())?;
    opt2.load_state_dict(&sd)?;

    for _ in 0..4 {
        let _ = opt.step(|| eval_quad(&x))?;
        let _ = opt2.step(|| eval_quad(&x2))?;
    }
    assert_close("lbfgs quad opt", &x.to_f64_vec()?, &[2.0, -1.0], 1e-5);
    assert_close("lbfgs resume", &x2.to_f64_vec()?, &x.to_f64_vec()?, 1e-12);
    Ok(())
}

#[test]
fn averaged_model_swa_and_ema_exact_pytorch_parity() -> FireResult<()> {
    let p = Tensor::from_f64(&[10.0, 20.0], &[2], Device::Cpu)?;

    // SWA: first call copies current params, then computes exact running mean
    let mut swa = AveragedModel::swa(std::slice::from_ref(&p))?;
    assert_eq!(swa.n_averaged(), 0);

    let snapshots = [[1.0, 2.0], [3.0, 4.0], [5.0, 12.0]];
    for (i, snap) in snapshots.iter().enumerate() {
        p.copy_(&Tensor::from_f64(snap, &[2], Device::Cpu)?)?;
        swa.update_parameters(std::slice::from_ref(&p))?;
        assert_eq!(swa.n_averaged(), i + 1);
    }
    // Mean of [1, 3, 5] = 3.0; mean of [2, 4, 12] = 6.0
    assert_close(
        "swa mean",
        &swa.averaged_parameters()[0].to_f64_vec()?,
        &[3.0, 6.0],
        1e-12,
    );

    // EMA: first call copies [1, 2], second computes 0.9 * [1, 2] + 0.1 * [3, 4] = [1.2, 2.2]
    let p_ema = Tensor::from_f64(&[99.0, 99.0], &[2], Device::Cpu)?;
    let mut ema = EmaAverager::new(std::slice::from_ref(&p_ema), AvgMode::Ema { decay: 0.9 })?;
    p_ema.copy_(&Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?)?;
    ema.update_parameters(std::slice::from_ref(&p_ema))?;
    assert_close(
        "ema first copy",
        &ema.averaged_parameters()[0].to_f64_vec()?,
        &[1.0, 2.0],
        1e-12,
    );

    p_ema.copy_(&Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?)?;
    ema.update_parameters(std::slice::from_ref(&p_ema))?;
    assert_close(
        "ema second blend",
        &ema.averaged_parameters()[0].to_f64_vec()?,
        &[1.2, 2.2],
        1e-12,
    );

    // State dict round-trip & copy_to
    let sd = ema.state_dict();
    let target = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
    let mut ema2 = EmaAverager::ema(std::slice::from_ref(&target), 0.5)?;
    ema2.load_state_dict(&sd)?;
    assert_eq!(ema2.n_averaged(), 2);
    assert_eq!(ema2.mode(), AvgMode::Ema { decay: 0.9 });
    ema2.copy_to(std::slice::from_ref(&target))?;
    assert_close("ema copy_to", &target.to_f64_vec()?, &[1.2, 2.2], 1e-12);
    Ok(())
}

#[test]
fn averaged_model_live_igpu_device_resident() -> FireResult<()> {
    if Tensor::zeros(&[1], DType::F32, Device::Igpu).is_err() {
        return Ok(());
    }
    let p = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Igpu)?;
    let mut ema = EmaAverager::ema(std::slice::from_ref(&p), 0.8)?;
    ema.update_parameters(std::slice::from_ref(&p))?;
    p.copy_(&Tensor::from_f32(
        &[6.0, 7.0, 8.0, 9.0],
        &[2, 2],
        Device::Igpu,
    )?)?;
    ema.update_parameters(std::slice::from_ref(&p))?;

    let avg = &ema.averaged_parameters()[0];
    assert_eq!(avg.device(), Device::Igpu);
    // 0.8 * [1, 2, 3, 4] + 0.2 * [6, 7, 8, 9] = [2, 3, 4, 5]
    assert_close("ema igpu", &avg.to_f64_vec()?, &[2.0, 3.0, 4.0, 5.0], 1e-5);

    // Live iGPU LBFGS quadratic minimization: f(x) = 0.5 * ||x - [2, -1]||^2
    let x_gpu = Tensor::from_f32(&[0.0, 0.0], &[2], Device::Igpu)?.with_requires_grad(true);
    let target_gpu = Tensor::from_f32(&[2.0, -1.0], &[2], Device::Igpu)?;
    let half = Tensor::from_f32(&[0.5], &[1], Device::Igpu)?;
    let mut lbfgs_gpu = LBFGS::new(
        vec![x_gpu.clone()],
        LbfgsConfig {
            lr: 1.0,
            max_iter: 15,
            line_search_fn: Some(LineSearchFn::StrongWolfe),
            ..Default::default()
        },
    )?;
    let _ = lbfgs_gpu.step(|| -> FireResult<Tensor> {
        x_gpu.zero_grad();
        let diff = x_gpu.sub(&target_gpu)?;
        let loss = diff.square()?.mul(&half)?.sum_dims(&[], false)?;
        loss.backward()?;
        Ok(loss)
    })?;
    assert_eq!(x_gpu.device(), Device::Igpu);
    assert_close("lbfgs igpu", &x_gpu.to_f64_vec()?, &[2.0, -1.0], 1e-4);
    Ok(())
}

#[test]
fn lbfgs_state_dict_roundtrip_onto_meta_device() -> FireResult<()> {
    let x = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let mut opt = LBFGS::new(
        vec![x.clone()],
        LbfgsConfig {
            lr: 0.5,
            max_iter: 5,
            max_eval: Some(10),
            tolerance_grad: 1e-9,
            tolerance_change: 1e-12,
            history_size: 10,
            line_search_fn: None,
        },
    )?;
    let _ = opt.step(|| -> FireResult<f64> {
        let v = x.to_f64_vec()?;
        let loss = 0.5 * (2.0 * v[0] * v[0] + 6.0 * v[1] * v[1]) - (4.0 * v[0] - 6.0 * v[1]);
        x.set_grad(Some(Tensor::from_f64(
            &[2.0 * v[0] - 4.0, 6.0 * v[1] + 6.0],
            &[2],
            Device::Cpu,
        )?));
        Ok(loss)
    })?;
    let sd = opt.state_dict();
    let expected_hist = sd
        .scalars
        .get("history_len")
        .copied()
        .expect("history_len")
        .round() as usize;
    assert!(
        expected_hist > 0,
        "expected non-empty L-BFGS curvature history"
    );

    // Load full checkpoint onto a zero-byte Device::Meta parameter optimizer.
    let meta_x = Tensor::empty(&[2], DType::F64, Device::Meta)?;
    let mut meta_opt = LBFGS::new(vec![meta_x], LbfgsConfig::default())?;
    meta_opt.load_state_dict(&sd)?;
    assert_eq!(meta_opt.state_bytes(), 0);
    assert_eq!(meta_opt.func_evals(), opt.func_evals());
    assert_eq!(meta_opt.n_iter(), opt.n_iter());

    let meta_sd = meta_opt.state_dict();
    assert_eq!(
        meta_sd.scalars.get("history_len").copied(),
        sd.scalars.get("history_len").copied()
    );
    for (k, t) in &meta_sd.tensors {
        assert_eq!(t.device(), Device::Meta, "buffer {k} must stay on Meta");
        assert_eq!(t.dims(), &[2], "buffer {k} shape mismatch");
        assert_eq!(t.dtype(), DType::F64, "buffer {k} dtype mismatch");
    }

    // Validation must still catch shape mismatch and missing history keys on Meta.
    let wrong_meta = Tensor::empty(&[3], DType::F64, Device::Meta)?;
    let mut wrong_opt = LBFGS::new(vec![wrong_meta], LbfgsConfig::default())?;
    assert!(wrong_opt.load_state_dict(&sd).is_err());

    let mut incomplete_sd = sd.clone();
    incomplete_sd.tensors.remove("old_dir.0");
    assert!(meta_opt.load_state_dict(&incomplete_sd).is_err());
    Ok(())
}
