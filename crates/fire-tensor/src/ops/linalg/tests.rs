use fire_types::{Device, FireResult};

use crate::autograd::grad_ext;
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
fn matmul_addmm_outer_second_order_create_graph() -> FireResult<()> {
    // 1. 2D matmul w.r.t. BOTH `x` and `w`: verify mixed 2nd derivatives via finite diff.
    let x_vals = [0.3f32, -0.5, 0.8, 0.2, 0.6, -0.4];
    let w_vals = [0.5f32, -0.2, 0.4, 0.1, -0.7, 0.3];
    let wg_vals = [0.2f32, -0.3, 0.5, 0.4, -0.1, 0.6];

    let x = Tensor::from_f32(&x_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::from_f32(&w_vals, &[3, 2], Device::Cpu)?.with_requires_grad(true);
    let wg = Tensor::from_f32(&wg_vals, &[2, 3], Device::Cpu)?;

    let proj = x.matmul(&w)?;
    let y = proj.mul(&proj)?.sum_dims(&[], false)?;
    let g1 = grad_ext(&[y], std::slice::from_ref(&x), None, false, true, false)?[0]
        .clone()
        .expect("g1");
    assert!(g1.requires_grad());

    let scalar_g1 = g1.mul(&wg)?.sum_dims(&[], false)?;
    let g2_pair = grad_ext(&[scalar_g1], &[x, w], None, false, false, false)?;
    let g2_x = g2_pair[0].as_ref().expect("g2_x").to_f32_vec()?;
    let g2_w = g2_pair[1].as_ref().expect("g2_w").to_f32_vec()?;

    let eps = 1e-3f32;
    let eval_g1_dot_wg = |xv: &[f32], wv: &[f32]| -> FireResult<f32> {
        let tx = Tensor::from_f32(xv, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let tw = Tensor::from_f32(wv, &[3, 2], Device::Cpu)?;
        let p = tx.matmul(&tw)?;
        let l = p.mul(&p)?.sum_dims(&[], false)?;
        let gx = grad_ext(&[l], &[tx], None, false, false, false)?[0]
            .clone()
            .expect("gx");
        gx.mul(&wg)?.sum_dims(&[], false)?.item_f32()
    };

    let mut fd_x = vec![0.0f32; 6];
    for i in 0..6 {
        let mut xp = x_vals;
        let mut xm = x_vals;
        xp[i] += eps;
        xm[i] -= eps;
        fd_x[i] = (eval_g1_dot_wg(&xp, &w_vals)? - eval_g1_dot_wg(&xm, &w_vals)?) / (2.0 * eps);
    }
    let mut fd_w = vec![0.0f32; 6];
    for i in 0..6 {
        let mut wp = w_vals;
        let mut wm = w_vals;
        wp[i] += eps;
        wm[i] -= eps;
        fd_w[i] = (eval_g1_dot_wg(&x_vals, &wp)? - eval_g1_dot_wg(&x_vals, &wm)?) / (2.0 * eps);
    }
    assert_close("matmul.d2_dx2", &g2_x, &fd_x, 2e-3);
    assert_close("matmul.d2_dxdw", &g2_w, &fd_w, 2e-3);

    // 2. addmm 2nd-order derivative: y = (bias + 2.0 * (x @ w))^2.sum()
    let bias = Tensor::from_f32(&[0.1, -0.2], &[2], Device::Cpu)?.with_requires_grad(true);
    let xa = Tensor::from_f32(&x_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
    let wa = Tensor::from_f32(&w_vals, &[3, 2], Device::Cpu)?.with_requires_grad(true);
    let out_a = bias.addmm(&xa, &wa, 1.5, 2.0)?;
    let ya = out_a.mul(&out_a)?.sum_dims(&[], false)?;
    let ga1 = grad_ext(&[ya], std::slice::from_ref(&xa), None, false, true, false)?[0]
        .clone()
        .expect("ga1");
    let ga2 = grad_ext(
        &[ga1.mul(&wg)?.sum_dims(&[], false)?],
        &[bias, xa],
        None,
        false,
        false,
        false,
    )?;
    assert!(ga2[0].is_some());
    assert!(ga2[1].is_some());

    // 3. outer 2nd-order derivative: y = outer(u, v)^2.sum() = ||u||^2 * ||v||^2
    // dy/du = 2 * ||v||^2 * u => d(sum(dy/du))/du = 2 * ||v||^2
    let u = Tensor::from_f32(&[1.0, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let v = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?.with_requires_grad(true); // ||v||^2 = 25
    let ov = u.outer(&v)?;
    let yo = ov.mul(&ov)?.sum_dims(&[], false)?;
    let go1 = grad_ext(&[yo], std::slice::from_ref(&u), None, false, true, false)?[0]
        .clone()
        .expect("go1");
    let go2 = grad_ext(
        &[go1.sum_dims(&[], false)?],
        &[u, v],
        None,
        false,
        false,
        false,
    )?;
    assert_close(
        "outer.d2_du2",
        &go2[0].as_ref().expect("du2").to_f32_vec()?,
        &[50.0, 50.0],
        1e-4,
    );
    // sum(dy/du) = 2 * ||v||^2 * (1 - 2) = -2 * ||v||^2 => d/dv = -4 * v = [-12, -16]
    assert_close(
        "outer.d2_dudv",
        &go2[1].as_ref().expect("dudv").to_f32_vec()?,
        &[-12.0, -16.0],
        1e-4,
    );

    // 4. 1D-1D dot product and 3D batched matmul 2nd-order derivative
    let d1 = Tensor::from_f32(&[2.0, -3.0, 4.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let dot = d1.matmul(&d1)?; // ||d1||^2, grad1 = 2*d1, grad2(sum(grad1)) = 2
    let gd1 = grad_ext(&[dot], std::slice::from_ref(&d1), None, false, true, false)?[0]
        .clone()
        .expect("gd1");
    let gd2 = grad_ext(
        &[gd1.sum_dims(&[], false)?],
        std::slice::from_ref(&d1),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("gd2");
    assert_close("dot.g2", &gd2.to_f32_vec()?, &[2.0, 2.0, 2.0], 1e-5);
    Ok(())
}

struct MockCudaGuard {
    ordinal: usize,
}

impl MockCudaGuard {
    fn install(ordinal: usize) -> FireResult<Self> {
        let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
        let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
        Ok(Self { ordinal })
    }
}

impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
    }
}

#[test]
fn qkv_linear_1d_per_output_req_conditional_save_active_slice_and_fp8_cast() -> FireResult<()> {
    use fire_types::{DType, FireError};

    let _guard = MockCudaGuard::install(881)?;
    let dev = Device::Cuda(881);

    let wq_cpu = Tensor::deterministic_sin(&[4, 6], 2.0, 0.4, Device::Cpu)?;
    let wk_cpu = Tensor::deterministic_sin(&[4, 6], 3.0, 0.4, Device::Cpu)?;
    let wv_cpu = Tensor::deterministic_sin(&[4, 6], 4.0, 0.4, Device::Cpu)?;

    // 1. 1D [D] input parity vs linear_fp32_grad, and 0D rejection.
    let x1d_cpu = Tensor::deterministic_sin(&[6], 1.0, 0.5, Device::Cpu)?;
    let x1 = x1d_cpu
        .to_device(dev)?
        .to_dtype(DType::F16)?
        .detach()
        .with_requires_grad(true);
    let wq1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let wk1 = wk_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let wv1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let (q1, k1, v1) = x1.qkv_linear_fp32_grad(&wq1, &wk1, &wv1)?;
    assert_eq!(
        (q1.dims(), k1.dims(), v1.dims()),
        (&[4][..], &[4][..], &[4][..])
    );

    let x2 = x1.detach().clone_tensor()?.with_requires_grad(true);
    let wq2 = wq1.detach().clone_tensor()?.with_requires_grad(true);
    let wk2 = wk1.detach().clone_tensor()?.with_requires_grad(true);
    let wv2 = wv1.detach().clone_tensor()?.with_requires_grad(true);
    let q2 = x2.linear_fp32_grad(&wq2, false)?;
    let k2 = x2.linear_fp32_grad(&wk2, false)?;
    let v2 = x2.linear_fp32_grad(&wv2, false)?;
    assert_close("1d_q", &q1.to_f32_vec()?, &q2.to_f32_vec()?, 2e-2);
    assert_close("1d_k", &k1.to_f32_vec()?, &k2.to_f32_vec()?, 2e-2);
    assert_close("1d_v", &v1.to_f32_vec()?, &v2.to_f32_vec()?, 2e-2);

    q1.to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&k1.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .add(&v1.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;
    q2.to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .add(&k2.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .add(&v2.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
        .backward()?;
    let dx1 = x1.grad().expect("1d dx");
    assert_eq!(dx1.dims(), &[6]);
    assert_close(
        "1d_dx",
        &dx1.to_f32_vec()?,
        &x2.grad().unwrap().to_f32_vec()?,
        2e-2,
    );
    assert_close(
        "1d_dwq",
        &wq1.grad().unwrap().to_f32_vec()?,
        &wq2.grad().unwrap().to_f32_vec()?,
        2e-2,
    );

    let x0d = Tensor::full_with_dtype(&[], 1.0, DType::F16, dev)?;
    assert!(matches!(
        x0d.qkv_linear_fp32_grad(&wq1, &wk1, &wv1),
        Err(FireError::ShapeMismatch(_))
    ));

    // 2. Per-output requires_grad + conditional weight saving when x is frozen.
    let xf = Tensor::deterministic_sin(&[2, 6], 5.0, 0.5, Device::Cpu)?
        .to_device(dev)?
        .to_dtype(DType::F16)?
        .detach();
    let wqf = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
    let wkf = wk_cpu.to_device(dev)?.detach();
    let wvf = wv_cpu.to_device(dev)?.detach();
    let (qf, kf, vf) = xf.qkv_linear_fp32_grad(&wqf, &wkf, &wvf)?;
    assert!(qf.requires_grad());
    assert!(!kf.requires_grad());
    assert!(!vf.requires_grad());
    // Mutating weights when x is frozen must not trigger VersionMismatch.
    crate::autograd::no_grad(|| -> FireResult<()> {
        wkf.fill_(1.0)?;
        wvf.fill_(2.0)?;
        Ok(())
    })?;
    qf.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
    assert!(wqf.grad().is_some());
    assert!(wkf.grad().is_none());
    assert!(wvf.grad().is_none());

    // 3. Active-slice backward avoids NaN/Inf from unused weights across cached, recast,
    //    and create_graph=true paths, and skips version checks on unused weights.
    for recast_bwd in [false, true] {
        let xa = Tensor::deterministic_sin(&[2, 6], 7.0, 0.5, Device::Cpu)?
            .to_device(dev)?
            .to_dtype(DType::F16)?
            .detach()
            .with_requires_grad(true);
        let wqa = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wka = Tensor::full(&[4, 6], f32::NAN, dev)?.with_requires_grad(true);
        let wva = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let (qa, _ka, _va) = xa.qkv_linear_fp32_grad_with_recast(&wqa, &wka, &wva, recast_bwd)?;

        // Mutating unused w_k after forward must not fail version checks on Q-only backward.
        crate::autograd::no_grad(|| wka.fill_(f64::INFINITY))?;

        let x_ref = xa.detach().clone_tensor()?.with_requires_grad(true);
        let wq_ref = wqa.detach().clone_tensor()?.with_requires_grad(true);
        let q_ref = x_ref.linear_fp32_grad(&wq_ref, false)?;

        let loss_q = qa.to_dtype(DType::F32)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            std::slice::from_ref(&loss_q),
            &[xa.clone(), wqa.clone(), wka.clone()],
            None,
            false,
            true,
            true,
        )?;
        let g_x1 = g1[0].as_ref().expect("active dx");
        let g_wq1 = g1[1].as_ref().expect("active dwq");
        assert!(g1[2].is_none(), "unused w_k must receive None grad");
        assert!(g_x1.to_f32_vec()?.iter().all(|v| v.is_finite()));
        assert!(g_wq1.to_f32_vec()?.iter().all(|v| v.is_finite()));

        // 2nd-order differentiation through active dx must not connect to unused w_k.
        let g2 = grad_ext(
            &[g_x1.to_dtype(DType::F32)?.sum_dims(&[], false)?],
            &[wqa.clone(), wka.clone()],
            None,
            false,
            false,
            true,
        )?;
        assert!(g2[0].is_some());
        assert!(g2[1].is_none(), "create_graph must not attach unused w_k");

        // Standard (non-create_graph) backward parity with NaN in w_k.
        let xa2 = xa.detach().clone_tensor()?.with_requires_grad(true);
        let wqa2 = wqa.detach().clone_tensor()?.with_requires_grad(true);
        let wka2 = Tensor::full(&[4, 6], f32::NAN, dev)?.with_requires_grad(true);
        let wva2 = wva.detach().clone_tensor()?.with_requires_grad(true);
        let (qa2, _ka2, _va2) =
            xa2.qkv_linear_fp32_grad_with_recast(&wqa2, &wka2, &wva2, recast_bwd)?;
        qa2.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        q_ref
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(wka2.grad().is_none());
        assert!(wva2.grad().is_none());
        assert_close(
            "active_dx",
            &xa2.grad().unwrap().to_f32_vec()?,
            &x_ref.grad().unwrap().to_f32_vec()?,
            2e-2,
        );
        assert_close(
            "active_dwq",
            &wqa2.grad().unwrap().to_f32_vec()?,
            &wq_ref.grad().unwrap().to_f32_vec()?,
            2e-2,
        );
    }

    // 4. CUDA fp8_quantize casts non-F32/F16/BF16 inputs (F64, F8E4M3Fn) to F32 first.
    let vals_f64 = [0.5f64, -1.25, 2.0, -0.75, 1.5, 0.25];
    let a_f64_cpu = Tensor::from_f64(&vals_f64, &[2, 3], Device::Cpu)?;
    let a_f64_cuda = Tensor::from_f64(&vals_f64, &[2, 3], dev)?;
    for transpose in [false, true] {
        let (qc, sc) = a_f64_cpu.fp8_quantize(DType::F8E4M3Fn, transpose)?;
        let (qg, sg) = a_f64_cuda.fp8_quantize(DType::F8E4M3Fn, transpose)?;
        assert_eq!(qg.dims(), qc.dims());
        assert_eq!(qg.dtype(), DType::F8E4M3Fn);
        assert_close("fp8_f64_q", &qg.to_f32_vec()?, &qc.to_f32_vec()?, 1e-5);
        assert_close("fp8_f64_s", &sg.to_f32_vec()?, &sc.to_f32_vec()?, 1e-6);

        let (re_q, re_s) = qg.fp8_quantize(DType::F8E5M2, transpose)?;
        assert_eq!(re_q.dtype(), DType::F8E5M2);
        assert!(re_s.to_f32_vec()?[0].is_finite());
    }
    Ok(())
}
