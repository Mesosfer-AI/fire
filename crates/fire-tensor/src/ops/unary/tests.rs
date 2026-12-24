use fire_types::{Device, FireError, FireResult};

use crate::autograd::{grad_ext, no_grad};
use crate::tensor::Tensor;

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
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
fn unary_create_graph_detects_input_mutation_version_mismatch() -> FireResult<()> {
    let delta = Tensor::from_f32(&[0.5, 0.5], &[2], Device::Cpu)?;
    for name in ["exp", "sqrt", "rsqrt", "tanh", "sigmoid", "reciprocal"] {
        let x = Tensor::from_f32(&[0.8, 1.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = match name {
            "exp" => x.exp()?,
            "sqrt" => x.sqrt()?,
            "rsqrt" => x.rsqrt()?,
            "tanh" => x.tanh()?,
            "sigmoid" => x.sigmoid()?,
            "reciprocal" => x.reciprocal()?,
            _ => unreachable!(),
        };
        let loss = y.sum_dims(&[], false)?;
        no_grad(|| x.add_scaled_(&delta, 1.0))?;
        let err = grad_ext(&[loss], &[x], None, false, true, false)
            .expect_err("expected VersionMismatch on mutated input under create_graph=true");
        assert!(
            matches!(err, FireError::VersionMismatch(_)),
            "{name}: expected VersionMismatch, got {err:?}"
        );
    }
    Ok(())
}

#[test]
fn pow_tensor_backward_create_graph_hessian_and_zero_edges() -> FireResult<()> {
    let a = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f32(&[3.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = a.pow_tensor(&b)?.sum_dims(&[], false)?;
    let g1 = grad_ext(&[y], &[a.clone(), b.clone()], None, false, true, false)?;
    let da = g1[0].as_ref().expect("da");
    let db = g1[1].as_ref().expect("db");
    assert!(da.requires_grad());
    assert!(db.requires_grad());
    assert_close("pow.da", &da.to_f32_vec()?, &[12.0, 6.0], 1e-4);
    assert_close(
        "pow.db",
        &db.to_f32_vec()?,
        &[8.0 * 2.0f32.ln(), 9.0 * 3.0f32.ln()],
        1e-4,
    );

    let h_a = grad_ext(
        &[da.sum_dims(&[], false)?],
        &[a.clone(), b.clone()],
        None,
        false,
        false,
        false,
    )?;
    let d2a = h_a[0].as_ref().expect("d2a").to_f32_vec()?;
    let d2ab = h_a[1].as_ref().expect("d2ab").to_f32_vec()?;
    assert_close("pow.d2a", &d2a, &[12.0, 2.0], 1e-4);
    assert_close(
        "pow.d2ab",
        &d2ab,
        &[
            4.0 * (1.0 + 3.0 * 2.0f32.ln()),
            3.0 * (1.0 + 2.0 * 3.0f32.ln()),
        ],
        1e-4,
    );

    let h_b = grad_ext(
        &[db.sum_dims(&[], false)?],
        &[a, b],
        None,
        false,
        false,
        false,
    )?;
    let d2ba = h_b[0].as_ref().expect("d2ba").to_f32_vec()?;
    let d2b = h_b[1].as_ref().expect("d2b").to_f32_vec()?;
    assert_close("pow.d2ba", &d2ba, &d2ab, 1e-4);
    assert_close(
        "pow.d2b",
        &d2b,
        &[8.0 * 2.0f32.ln().powi(2), 9.0 * 3.0f32.ln().powi(2)],
        1e-4,
    );

    // Edge cases: 0^0, 0^2, 2^0, 0^1 must produce finite zero / 1 gradients without NaN.
    let ea = Tensor::from_f32(&[0.0, 0.0, 2.0, 0.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let eb = Tensor::from_f32(&[0.0, 2.0, 0.0, 1.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let ey = ea.pow_tensor(&eb)?.sum_dims(&[], false)?;
    ey.backward()?;
    assert_close(
        "pow.edge.ga",
        &ea.grad().expect("ga").to_f32_vec()?,
        &[0.0, 0.0, 0.0, 1.0],
        1e-5,
    );
    assert_close(
        "pow.edge.gb",
        &eb.grad().expect("gb").to_f32_vec()?,
        &[0.0, 0.0, 2.0f32.ln(), 0.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn gelu_create_graph_guards_pos_and_neg_infinity() -> FireResult<()> {
    let x = Tensor::from_f32(&[f32::INFINITY, f32::NEG_INFINITY, 0.0], &[3], Device::Cpu)?
        .with_requires_grad(true);
    let y = x.gelu()?.sum_dims(&[], false)?;
    let g1 = grad_ext(&[y], &[x], None, false, true, false)?[0]
        .clone()
        .expect("g1")
        .to_f32_vec()?;
    assert!(
        g1.iter().all(|v| v.is_finite()),
        "unexpected NaN/Inf in gelu grad: {g1:?}"
    );
    assert_close("gelu.inf_grad", &g1, &[1.0, 0.0, 0.5], 1e-5);
    Ok(())
}

#[test]
fn pow_tensor_second_order_at_zero_base_matches_pow_scalar() -> FireResult<()> {
    // 1. a = 0.0, b = 2.0 => d(a^2)/da = 0.0, d^2(a^2)/da^2 = 2.0 (matching pow_scalar(2.0)).
    let a = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let y_tensor = a.pow_tensor(&b)?.sum_dims(&[], false)?;
    let g1_tensor = grad_ext(
        &[y_tensor],
        std::slice::from_ref(&a),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1_tensor");
    assert_close("pow_tensor.0^2.g1", &g1_tensor.to_f32_vec()?, &[0.0], 1e-6);
    let g2_tensor = grad_ext(
        &[g1_tensor.sum_dims(&[], false)?],
        &[a.clone(), b.clone()],
        None,
        false,
        false,
        false,
    )?;
    let g2_a = g2_tensor[0].as_ref().expect("g2_a").to_f32_vec()?;
    let g2_ab = g2_tensor[1].as_ref().expect("g2_ab").to_f32_vec()?;
    assert_close("pow_tensor.0^2.g2_a", &g2_a, &[2.0], 1e-5);
    assert_close("pow_tensor.0^2.g2_ab", &g2_ab, &[0.0], 1e-5);

    // Compare directly with pow_scalar(2.0) at a = 0.0.
    let y_scalar = a.pow_scalar(2.0)?.sum_dims(&[], false)?;
    let g1_scalar = grad_ext(
        &[y_scalar],
        std::slice::from_ref(&a),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1_scalar");
    let g2_scalar = grad_ext(
        &[g1_scalar.sum_dims(&[], false)?],
        std::slice::from_ref(&a),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2_scalar")
        .to_f32_vec()?;
    assert_close("pow_scalar.0^2.g2", &g2_scalar, &g2_a, 1e-5);

    // 2. b == 0.0 avoids 0^(-1) NaN and b == 1.0 mixed 2nd derivative stays finite (1.0).
    let az = Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let bz = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let yz = az.pow_tensor(&bz)?.sum_dims(&[], false)?;
    let g1z = grad_ext(&[yz], std::slice::from_ref(&az), None, false, true, false)?[0]
        .clone()
        .expect("g1z");
    assert_close(
        "pow_tensor.0^(0,1).g1",
        &g1z.to_f32_vec()?,
        &[0.0, 1.0],
        1e-5,
    );
    let g2z = grad_ext(
        &[g1z.sum_dims(&[], false)?],
        &[az, bz],
        None,
        false,
        false,
        false,
    )?;
    let g2z_a = g2z[0].as_ref().expect("g2z_a").to_f32_vec()?;
    let g2z_b = g2z[1].as_ref().expect("g2z_b").to_f32_vec()?;
    assert!(
        g2z_a.iter().all(|v| v.is_finite()),
        "non-finite g2z_a: {g2z_a:?}"
    );
    assert!(
        g2z_b.iter().all(|v| v.is_finite()),
        "non-finite g2z_b: {g2z_b:?}"
    );
    assert_close("pow_tensor.0^(0,1).g2_a", &g2z_a, &[0.0, 0.0], 1e-5);
    assert_close("pow_tensor.0^(0,1).g2_b", &g2z_b, &[0.0, 1.0], 1e-5);

    // 3. 3rd-order derivative of a^3 at a = 0.0 is 6.0.
    let a3 = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let b3 = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?;
    let y3 = a3.pow_tensor(&b3)?.sum_dims(&[], false)?;
    let d1 = grad_ext(&[y3], std::slice::from_ref(&a3), None, false, true, false)?[0]
        .clone()
        .expect("d1");
    let d2 = grad_ext(
        &[d1.sum_dims(&[], false)?],
        std::slice::from_ref(&a3),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("d2");
    let d3 = grad_ext(
        &[d2.sum_dims(&[], false)?],
        &[a3],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("d3");
    assert_close("pow_tensor.0^3.g3", &d3.to_f32_vec()?, &[6.0], 1e-4);
    Ok(())
}

#[test]
fn acosh_create_graph_neg_one_pos_inf_and_precision() -> FireResult<()> {
    let eps = 1e-12_f64;
    let x =
        Tensor::from_f64(&[-1.0, 1.0, 1.0 + eps, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let y = x.acosh()?;
    let ones = Tensor::ones(&[4], fire_types::DType::F64, Device::Cpu)?;
    let g1 = grad_ext(
        &[y],
        std::slice::from_ref(&x),
        Some(&[ones]),
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing acosh g1".into()))?;
    let vals = g1.to_f64_vec()?;
    assert_eq!(
        vals[0],
        f64::INFINITY,
        "acosh'(-1.0) under create_graph=true must be +inf"
    );
    assert_eq!(
        vals[1],
        f64::INFINITY,
        "acosh'(1.0) under create_graph=true must be +inf"
    );
    let x_near = 1.0 + eps;
    let dx = x_near - 1.0;
    let expected_near_one = 1.0 / (dx * (x_near + 1.0)).sqrt();
    assert!(
        ((vals[2] - expected_near_one) / expected_near_one).abs() < 1e-14,
        "acosh'(1 + 1e-12): got {}, expected {expected_near_one}",
        vals[2]
    );
    let expected_two = 1.0 / 3.0_f64.sqrt();
    assert!((vals[3] - expected_two).abs() < 1e-12);

    // Second-order derivative at x = 2.0: d^2/dx^2 acosh(x) = -x / (x^2 - 1)^(3/2) = -2 / 3^(3/2).
    let x2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let g1_2 = grad_ext(
        &[x2.acosh()?.sum_dims(&[], false)?],
        std::slice::from_ref(&x2),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing acosh g1_2".into()))?;
    let g2_2 = grad_ext(
        &[g1_2.sum_dims(&[], false)?],
        &[x2],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing acosh g2_2".into()))?
        .to_f64_vec()?;
    let expected_d2 = -2.0 / 3.0_f64.powf(1.5);
    assert!(
        (g2_2[0] - expected_d2).abs() < 1e-11,
        "acosh''(2.0): got {}, expected {expected_d2}",
        g2_2[0]
    );
    Ok(())
}

#[test]
fn softcap15_requires_cuda_and_higher_order_preserves_f16_bf16_dtype() -> FireResult<()> {
    use super::Softcap15Backward;
    use crate::autograd::{GradNode, SavedSlot, SavedTensor};
    use fire_types::DType;

    for dt in [DType::F16, DType::BF16] {
        let x = Tensor::from_f32(&[-30.0, -3.0, 0.0, 4.5, 25.0], &[5], Device::Cpu)?
            .to_dtype(dt)?
            .with_requires_grad(true);
        assert!(matches!(x.softcap15(), Err(FireError::DeviceMismatch(_))));

        let grad = Tensor::from_f32(&[0.5, -1.25, 2.0, 0.75, -0.5], &[5], Device::Cpu)?;
        let node = Softcap15Backward(SavedSlot::new((x.clone(), SavedTensor::save(&x)?)));
        let out = node.backward(&grad)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing softcap15 grad".into()))?;
        assert_eq!(out.dtype(), dt);
        assert_eq!(out.dims(), &[5]);

        let x32 = x.to_f32_vec()?;
        let g32 = grad.to_f32_vec()?;
        let expected: Vec<f32> = x32
            .iter()
            .zip(&g32)
            .map(|(&xv, &gv)| {
                let y = (xv / 15.0).tanh();
                gv * (1.0 - y * y)
            })
            .collect();
        assert_close(
            "softcap15.higher_order",
            &out.to_f32_vec()?,
            &expected,
            2e-2,
        );
    }
    Ok(())
}

#[test]
fn relu2_and_scaled_relu2_bf16_f16_f32_mock_cuda_forward_backward_and_nan() -> FireResult<()> {
    use fire_types::DType;

    struct MockCudaGuard(usize);
    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.0);
        }
    }
    let ord = 935usize;
    let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ord)?;
    let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ord, ctx);
    let _guard = MockCudaGuard(ord);
    let dev = Device::Cuda(ord);

    for &(dt, tol) in &[
        (DType::BF16, 3e-2f32),
        (DType::F16, 2e-2f32),
        (DType::F32, 1e-5f32),
    ] {
        let raw = [-3.0f32, -0.5, 0.0, 1.5, 3.0, f32::NAN];
        let g_raw = [1.0f32, 2.0, 3.0, 0.5, -1.25, 1.0];
        let x_base = Tensor::from_f32(&raw, &[6], Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?;
        let g_gpu = Tensor::from_f32(&g_raw, &[6], Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?;
        let x_q = x_base.to_device(Device::Cpu)?.to_f32_vec()?;
        let g_q = g_gpu.to_device(Device::Cpu)?.to_f32_vec()?;

        // 1. relu2
        let x1 = x_base.detach().clone_tensor()?.with_requires_grad(true);
        let y1 = x1.relu2()?;
        assert_eq!(y1.dtype(), dt);
        let y1_v = y1.to_device(Device::Cpu)?.to_f32_vec()?;
        assert!(y1_v[5].is_nan());
        let exp_y1: Vec<f32> = x_q[..5].iter().map(|&v| v.max(0.0).powi(2)).collect();
        assert_close("relu2.fwd", &y1_v[..5], &exp_y1, tol);
        y1.backward_with_grad(g_gpu.clone())?;
        let dx1 = x1.grad().expect("relu2 grad");
        assert_eq!(dx1.dtype(), dt);
        let dx1_v = dx1.to_device(Device::Cpu)?.to_f32_vec()?;
        assert!(dx1_v[5].is_nan());
        let exp_dx1: Vec<f32> = x_q[..5]
            .iter()
            .zip(&g_q[..5])
            .map(|(&v, &g)| 2.0 * v.max(0.0) * g)
            .collect();
        assert_close("relu2.bwd", &dx1_v[..5], &exp_dx1, tol);

        // 2. scaled_relu2
        let x2 = x_base.detach().clone_tensor()?.with_requires_grad(true);
        let y2 = x2.scaled_relu2()?;
        assert_eq!(y2.dtype(), dt);
        let y2_v = y2.to_device(Device::Cpu)?.to_f32_vec()?;
        assert!(y2_v[5].is_nan());
        let exp_y2: Vec<f32> = x_q[..5]
            .iter()
            .map(|&v| (0.5 * v.max(0.0)).powi(2))
            .collect();
        assert_close("scaled_relu2.fwd", &y2_v[..5], &exp_y2, tol);
        y2.backward_with_grad(g_gpu)?;
        let dx2 = x2.grad().expect("scaled_relu2 grad");
        assert_eq!(dx2.dtype(), dt);
        let dx2_v = dx2.to_device(Device::Cpu)?.to_f32_vec()?;
        assert!(dx2_v[5].is_nan());
        let exp_dx2: Vec<f32> = x_q[..5]
            .iter()
            .zip(&g_q[..5])
            .map(|(&v, &g)| 0.5 * v.max(0.0) * g)
            .collect();
        assert_close("scaled_relu2.bwd", &dx2_v[..5], &exp_dx2, tol);
    }

    // Higher-order derivative check (create_graph=true) on F32: d^2/dx^2 relu2(2.0) = 2.0.
    let xh = Tensor::from_f32(&[-1.0, 2.0], &[2], dev)?.with_requires_grad(true);
    let yh = xh.relu2()?.sum_dims(&[], false)?;
    let g1 = grad_ext(&[yh], std::slice::from_ref(&xh), None, false, true, false)?[0]
        .clone()
        .expect("relu2 g1");
    assert_close(
        "relu2.g1",
        &g1.to_device(Device::Cpu)?.to_f32_vec()?,
        &[0.0, 4.0],
        1e-5,
    );
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        &[xh],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("relu2 g2");
    assert_close(
        "relu2.g2",
        &g2.to_device(Device::Cpu)?.to_f32_vec()?,
        &[0.0, 2.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn sigmoid_gated_add_bf16_f16_f32_partial_and_higher_order_mock_cuda() -> FireResult<()> {
    use fire_types::DType;

    struct MockCudaGuard(usize);
    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.0);
        }
    }
    let ord = 948usize;
    let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ord)?;
    let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ord, ctx);
    let _guard = MockCudaGuard(ord);
    let dev = Device::Cuda(ord);

    // CPU tensors are rejected with DeviceMismatch.
    let cpu_v = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let cpu_g = Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu)?;
    assert!(matches!(
        cpu_v.sigmoid_gated_add(&cpu_v, &cpu_g, 3.0),
        Err(FireError::DeviceMismatch(_))
    ));

    let v_raw: Vec<f32> = (0..12).map(|i| (i as f32 - 5.5) * 0.25).collect();
    let ve_raw: Vec<f32> = (0..12).map(|i| ((i * 3) % 7) as f32 * 0.2 - 0.6).collect();
    let go_raw: Vec<f32> = (0..12).map(|i| ((i * 5) % 9) as f32 * 0.15 - 0.5).collect();
    let g_raw = [-1.5f32, 0.25, 1.75];
    let scale = 3.0f32;

    for &(dt, g_dt, tol) in &[
        (DType::BF16, DType::BF16, 4e-2f32),
        (DType::BF16, DType::F32, 4e-2f32),
        (DType::F16, DType::F16, 2e-2f32),
        (DType::F32, DType::F32, 1e-5f32),
    ] {
        let v = Tensor::from_f32(&v_raw, &[3, 4], Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let ve = Tensor::from_f32(&ve_raw, &[3, 4], Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let gate = Tensor::from_f32(&g_raw, &[3], Device::Cpu)?
            .to_dtype(g_dt)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let go = Tensor::from_f32(&go_raw, &[3, 4], Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?;

        let v_q = v.to_device(Device::Cpu)?.to_f32_vec()?;
        let ve_q = ve.to_device(Device::Cpu)?.to_f32_vec()?;
        let g_q = gate.to_device(Device::Cpu)?.to_f32_vec()?;
        let go_q = go.to_device(Device::Cpu)?.to_f32_vec()?;

        let y = v.sigmoid_gated_add(&ve, &gate, scale)?;
        assert_eq!(y.dtype(), dt);
        assert_eq!(y.dims(), &[3, 4]);
        y.backward_with_grad(go)?;

        let y_v = y.to_device(Device::Cpu)?.to_f32_vec()?;
        let dv = v.grad().expect("dv");
        let dve = ve.grad().expect("dve");
        let dgate = gate.grad().expect("dgate");
        assert_eq!(dv.dtype(), dt);
        assert_eq!(dve.dtype(), dt);
        assert_eq!(dgate.dtype(), g_dt);

        let mut exp_y = vec![0.0f32; 12];
        let mut exp_dve = vec![0.0f32; 12];
        let mut exp_dg = vec![0.0f32; 3];
        for r in 0..3 {
            let sig = 1.0f32 / (1.0f32 + (-g_q[r]).exp());
            let g = scale * sig;
            let mut dot = 0.0f32;
            for d in 0..4 {
                let i = r * 4 + d;
                exp_y[i] = v_q[i] + g * ve_q[i];
                exp_dve[i] = go_q[i] * g;
                dot += go_q[i] * ve_q[i];
            }
            exp_dg[r] = dot * g * (1.0f32 - sig);
        }
        assert_close("sga.fwd", &y_v, &exp_y, tol);
        assert_close(
            "sga.dv",
            &dv.to_device(Device::Cpu)?.to_f32_vec()?,
            &go_q,
            tol,
        );
        assert_close(
            "sga.dve",
            &dve.to_device(Device::Cpu)?.to_f32_vec()?,
            &exp_dve,
            tol,
        );
        assert_close(
            "sga.dgate",
            &dgate.to_device(Device::Cpu)?.to_f32_vec()?,
            &exp_dg,
            tol,
        );
    }

    // Partial requires_grad: v-only (zero bwd kernel), ve-only, gate-only.
    let v_only = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
    let ve_no = Tensor::from_f32(&ve_raw, &[3, 4], dev)?;
    let g_no = Tensor::from_f32(&g_raw, &[3], dev)?;
    let launches_before = fire_backend::cuda::ops_dispatch::mock_cuda_thread_launch_count();
    let y_vo = v_only.sigmoid_gated_add(&ve_no, &g_no, scale)?;
    let launches_after_fwd = fire_backend::cuda::ops_dispatch::mock_cuda_thread_launch_count();
    assert!(launches_after_fwd > launches_before);
    y_vo.backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
    assert_eq!(
        fire_backend::cuda::ops_dispatch::mock_cuda_thread_launch_count(),
        launches_after_fwd
    );
    assert_close(
        "sga.v_only",
        &v_only
            .grad()
            .expect("v_only")
            .to_device(Device::Cpu)?
            .to_f32_vec()?,
        &go_raw,
        1e-5,
    );
    assert!(ve_no.grad().is_none() && g_no.grad().is_none());

    let v_no = Tensor::from_f32(&v_raw, &[3, 4], dev)?;
    let ve_only = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
    v_no.sigmoid_gated_add(&ve_only, &g_no, scale)?
        .backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
    assert!(v_no.grad().is_none() && ve_only.grad().is_some() && g_no.grad().is_none());

    let g_only = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
    v_no.sigmoid_gated_add(&ve_no, &g_only, scale)?
        .backward_with_grad(Tensor::from_f32(&go_raw, &[3, 4], dev)?)?;
    assert!(v_no.grad().is_none() && ve_no.grad().is_none() && g_only.grad().is_some());

    // Higher-order derivative (create_graph=true): check d^2 L / d(gate)^2 and d^2 L / d(ve) d(gate).
    let vh = Tensor::from_f32(&[0.5, -0.5], &[1, 2], dev)?.with_requires_grad(true);
    let veh = Tensor::from_f32(&[1.5, -2.0], &[1, 2], dev)?.with_requires_grad(true);
    let gh = Tensor::from_f32(&[0.6], &[1], dev)?.with_requires_grad(true);
    let wh = Tensor::from_f32(&[2.0, -3.0], &[1, 2], dev)?;
    let loss_h = vh
        .sigmoid_gated_add(&veh, &gh, scale)?
        .mul(&wh)?
        .sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[loss_h],
        &[vh.clone(), veh.clone(), gh.clone()],
        None,
        false,
        true,
        false,
    )?;
    let dg1 = g1[2].as_ref().expect("dg1");
    assert!(dg1.requires_grad());
    let g2 = grad_ext(
        &[dg1.sum_dims(&[], false)?],
        &[veh, gh],
        None,
        false,
        false,
        false,
    )?;
    let d2_ve_g = g2[0]
        .as_ref()
        .expect("d2_ve_g")
        .to_device(Device::Cpu)?
        .to_f32_vec()?;
    let d2_gg = g2[1]
        .as_ref()
        .expect("d2_gg")
        .to_device(Device::Cpu)?
        .to_f32_vec()?;
    let sig = 1.0f32 / (1.0f32 + (-0.6f32).exp());
    let dsig = scale * sig * (1.0f32 - sig);
    let dot = 2.0f32 * 1.5f32 + (-3.0f32) * (-2.0f32);
    assert_close("sga.d2_ve_g", &d2_ve_g, &[2.0 * dsig, -3.0 * dsig], 1e-4);
    assert_close("sga.d2_gg", &d2_gg, &[dot * dsig * (1.0 - 2.0 * sig)], 1e-4);

    // Non-contiguous grad_output materializes once and propagates a contiguous dv,
    // while contiguous grad_output forwards dv without copying.
    let v_nc_base = Tensor::from_f32(&v_raw, &[12], dev)?.with_requires_grad(true);
    let v_nc = v_nc_base.reshape(&[3, 4])?;
    let ve_nc = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
    let g_nc = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
    let y_nc = v_nc.sigmoid_gated_add(&ve_nc, &g_nc, scale)?;
    let go_nc = Tensor::from_f32(&go_raw, &[4, 3], dev)?.transpose(0, 1)?;
    assert!(!go_nc.is_contiguous());
    let go_nc_contig = go_nc.contiguous()?;
    y_nc.backward_with_grad(go_nc)?;

    let dv_nc = v_nc_base.grad().expect("dv_nc");
    let dve_nc = ve_nc.grad().expect("dve_nc");
    let dg_nc = g_nc.grad().expect("dg_nc");
    assert!(dv_nc.is_contiguous());
    assert_eq!(dv_nc.dims(), &[12]);

    let v_ref = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
    let ve_ref = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
    let g_ref = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
    let y_ref = v_ref.sigmoid_gated_add(&ve_ref, &g_ref, scale)?;
    let go_contig_sid = go_nc_contig.storage_id();
    y_ref.backward_with_grad(go_nc_contig)?;

    let dv_ref = v_ref.grad().expect("dv_ref");
    let dve_ref = ve_ref.grad().expect("dve_ref");
    let dg_ref = g_ref.grad().expect("dg_ref");
    assert!(dv_ref.is_contiguous());
    assert_eq!(dv_ref.storage_id(), go_contig_sid);
    assert_close(
        "sga.nc.dv",
        &dv_nc.to_device(Device::Cpu)?.to_f32_vec()?,
        &dv_ref.to_device(Device::Cpu)?.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "sga.nc.dve",
        &dve_nc.to_device(Device::Cpu)?.to_f32_vec()?,
        &dve_ref.to_device(Device::Cpu)?.to_f32_vec()?,
        1e-5,
    );
    assert_close(
        "sga.nc.dgate",
        &dg_nc.to_device(Device::Cpu)?.to_f32_vec()?,
        &dg_ref.to_device(Device::Cpu)?.to_f32_vec()?,
        1e-5,
    );

    // Direct leaf v also receives a contiguous dv when grad_output is non-contiguous.
    let v_leaf_nc = Tensor::from_f32(&v_raw, &[3, 4], dev)?.with_requires_grad(true);
    let ve_leaf_nc = Tensor::from_f32(&ve_raw, &[3, 4], dev)?.with_requires_grad(true);
    let g_leaf_nc = Tensor::from_f32(&g_raw, &[3], dev)?.with_requires_grad(true);
    let go_leaf_nc = Tensor::from_f32(&go_raw, &[4, 3], dev)?.transpose(0, 1)?;
    assert!(!go_leaf_nc.is_contiguous());
    let go_leaf_sid = go_leaf_nc.storage_id();
    v_leaf_nc
        .sigmoid_gated_add(&ve_leaf_nc, &g_leaf_nc, scale)?
        .backward_with_grad(go_leaf_nc)?;
    let dv_leaf_nc = v_leaf_nc.grad().expect("dv_leaf_nc");
    assert!(dv_leaf_nc.is_contiguous());
    assert_ne!(dv_leaf_nc.storage_id(), go_leaf_sid);
    Ok(())
}
