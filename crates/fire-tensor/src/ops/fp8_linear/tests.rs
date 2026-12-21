use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{inference_mode, no_grad};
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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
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
fn fp8_linear_1d_2d_3d_bias_out_dtype_and_mixed_precision_cpu() -> FireResult<()> {
    let dev = Device::Cpu;
    let w_base = Tensor::deterministic_sin(&[16, 16], 2.0, 0.5, dev)?;
    let b_base = Tensor::deterministic_sin(&[16], 3.0, 0.3, dev)?;

    for (shape, seed) in [
        (&[16usize][..], 1.0f64),
        (&[4, 16][..], 4.0f64),
        (&[2, 3, 16][..], 5.0f64),
    ] {
        for with_bias in [false, true] {
            for out_dtype in [None, Some(DType::F32)] {
                let x = Tensor::deterministic_sin(shape, seed, 0.6, dev)?
                    .to_dtype(DType::BF16)?
                    .detach()
                    .with_requires_grad(true);
                let w = w_base.clone_tensor()?.with_requires_grad(true);
                let b = b_base.clone_tensor()?.with_requires_grad(true);
                let b_opt = with_bias.then_some(&b);

                let y = x.fp8_linear(&w, b_opt, out_dtype)?;
                let expected_out_dt = out_dtype.unwrap_or(DType::BF16);
                assert_eq!(y.dtype(), expected_out_dt);
                assert!(!y.is_view());
                let mut exp_dims = shape[..shape.len() - 1].to_vec();
                exp_dims.push(16);
                assert_eq!(y.dims(), exp_dims.as_slice());

                let g_seed = Tensor::deterministic_sin(y.dims(), 9.0, 0.4, dev)?
                    .to_dtype(expected_out_dt)?;
                y.backward_with_grad(g_seed.clone())?;

                let dx = x.grad().expect("dx");
                let dw = w.grad().expect("dw");
                assert_eq!(dx.dims(), shape);
                assert_eq!(dx.dtype(), DType::BF16);
                assert_eq!(dw.dims(), &[16, 16]);
                assert_eq!(dw.dtype(), DType::F32);
                if with_bias {
                    let db = b.grad().expect("db");
                    assert_eq!(db.dims(), &[16]);
                    assert_eq!(db.dtype(), DType::F32);
                }

                // Reference FP32 forward and analytical gradients for accuracy verification.
                let x_ref = x.detach().to_dtype(DType::F32)?.with_requires_grad(true);
                let w_ref = w.detach().clone_tensor()?.with_requires_grad(true);
                let b_ref = b.detach().clone_tensor()?.with_requires_grad(true);
                let mut y_ref = x_ref.matmul(&w_ref.transpose(0, 1)?)?;
                if with_bias {
                    y_ref = y_ref.add(&b_ref)?;
                }
                y_ref.backward_with_grad(g_seed.to_dtype(DType::F32)?)?;

                let dx_ref = x_ref.grad().unwrap().to_f32_vec()?;
                let dw_ref = w_ref.grad().unwrap().to_f32_vec()?;
                assert!(
                    cosine_sim(&y.to_f32_vec()?, &y_ref.to_f32_vec()?) >= 0.99,
                    "forward cosine mismatch for shape={shape:?} bias={with_bias} out={out_dtype:?}"
                );
                assert!(
                    cosine_sim(&dx.to_f32_vec()?, &dx_ref) >= 0.97,
                    "dx cosine mismatch for shape={shape:?} bias={with_bias}"
                );
                assert!(
                    cosine_sim(&dw.to_f32_vec()?, &dw_ref) >= 0.97,
                    "dw cosine mismatch for shape={shape:?} bias={with_bias}"
                );
                if with_bias {
                    assert_close(
                        "db",
                        &b.grad().unwrap().to_f32_vec()?,
                        &b_ref.grad().unwrap().to_f32_vec()?,
                        5e-2,
                    );
                }
            }
        }
    }

    // Non-contiguous input and retain_graph=true double backward accumulation.
    let x_raw = Tensor::deterministic_sin(&[3, 2, 16], 7.0, 0.5, dev)?;
    let x_nc = x_raw.transpose(0, 1)?.detach().with_requires_grad(true);
    assert!(!x_nc.is_contiguous());
    let w = w_base.clone_tensor()?.with_requires_grad(true);
    let y = x_nc.fp8_linear(&w, None, None)?;
    let loss = y.sum_dims(&[], false)?;
    loss.backward_with_options(None, true, false)?;
    let dx1 = x_nc.grad().unwrap().to_f32_vec()?;
    let dw1 = w.grad().unwrap().to_f32_vec()?;
    loss.backward()?;
    let dx2 = x_nc.grad().unwrap().to_f32_vec()?;
    let dw2 = w.grad().unwrap().to_f32_vec()?;
    let exp_dx2: Vec<f32> = dx1.iter().map(|v| v * 2.0).collect();
    let exp_dw2: Vec<f32> = dw1.iter().map(|v| v * 2.0).collect();
    assert_close("retain_dx", &dx2, &exp_dx2, 1e-5);
    assert_close("retain_dw", &dw2, &exp_dw2, 1e-5);

    Ok(())
}

#[test]
fn fp8_linear_partial_grad_empty_version_inference_and_vram_strip() -> FireResult<()> {
    let dev = Device::Cpu;
    let x0 = Tensor::deterministic_sin(&[3, 8], 1.0, 0.5, dev)?.to_dtype(DType::BF16)?;
    let w0 = Tensor::deterministic_sin(&[6, 8], 2.0, 0.5, dev)?;
    let b0 = Tensor::deterministic_sin(&[6], 3.0, 0.3, dev)?;

    // 1. Partial requires_grad combinations skip unused saved versions and grads.
    {
        let x = x0.detach().clone_tensor()?.with_requires_grad(true);
        let w = w0.detach().clone_tensor()?;
        let b = b0.detach().clone_tensor()?;
        let y = x.fp8_linear(&w, Some(&b), None)?;
        no_grad(|| x.fill_(1.0))?;
        y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());
        assert!(w.grad().is_none());
        assert!(b.grad().is_none());
    }
    {
        let x = x0.detach().clone_tensor()?;
        let w = w0.detach().clone_tensor()?.with_requires_grad(true);
        let b = b0.detach().clone_tensor()?;
        let y = x.fp8_linear(&w, Some(&b), None)?;
        no_grad(|| w.fill_(1.0))?;
        y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_none());
        assert!(w.grad().is_some());
        assert!(b.grad().is_none());
    }
    {
        let x = x0.detach().clone_tensor()?;
        let w = w0.detach().clone_tensor()?;
        let b = b0.detach().clone_tensor()?.with_requires_grad(true);
        let y = x.fp8_linear(&w, Some(&b), None)?;
        no_grad(|| -> FireResult<()> {
            x.fill_(1.0)?;
            w.fill_(1.0)?;
            Ok(())
        })?;
        y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_none());
        assert!(w.grad().is_none());
        assert_close(
            "bias_only_db",
            &b.grad().unwrap().to_f32_vec()?,
            &[3.0; 6],
            1e-4,
        );
    }

    // 2. Empty batch (rows == 0), N == 0, and K == 0 with bias.
    {
        let xe = Tensor::zeros(&[0, 8], DType::BF16, dev)?.with_requires_grad(true);
        let we = w0.detach().clone_tensor()?.with_requires_grad(true);
        let be = b0.detach().clone_tensor()?.with_requires_grad(true);
        let ye = xe.fp8_linear(&we, Some(&be), None)?;
        assert_eq!(ye.dims(), &[0, 6]);
        assert_eq!(ye.dtype(), DType::BF16);
        ye.backward_with_grad(Tensor::zeros(&[0, 6], DType::BF16, dev)?)?;
        assert_eq!(xe.grad().unwrap().dims(), &[0, 8]);
        assert_eq!(xe.grad().unwrap().dtype(), DType::BF16);
        assert_close(
            "empty_dw",
            &we.grad().unwrap().to_f32_vec()?,
            &[0.0; 48],
            0.0,
        );
        assert_close(
            "empty_db",
            &be.grad().unwrap().to_f32_vec()?,
            &[0.0; 6],
            0.0,
        );
    }
    {
        let xn0 = Tensor::deterministic_sin(&[2, 8], 1.0, 0.5, dev)?.with_requires_grad(true);
        let wn0 = Tensor::zeros(&[0, 8], DType::F32, dev)?.with_requires_grad(true);
        let bn0 = Tensor::zeros(&[0], DType::F32, dev)?.with_requires_grad(true);
        let yn0 = xn0.fp8_linear(&wn0, Some(&bn0), None)?;
        assert_eq!(yn0.dims(), &[2, 0]);
        yn0.backward_with_grad(Tensor::zeros(&[2, 0], DType::F32, dev)?)?;
        assert_close("n0_dx", &xn0.grad().unwrap().to_f32_vec()?, &[0.0; 16], 0.0);
        assert_eq!(wn0.grad().unwrap().dims(), &[0, 8]);
        assert_eq!(bn0.grad().unwrap().dims(), &[0]);
    }
    {
        let xk0 = Tensor::zeros(&[2, 0], DType::F32, dev)?.with_requires_grad(true);
        let wk0 = Tensor::zeros(&[4, 0], DType::F32, dev)?.with_requires_grad(true);
        let b_vals = [1.0, -2.0, 3.0, 4.0];
        let bk0 = Tensor::from_f32(&b_vals, &[4], dev)?.with_requires_grad(true);
        let yk0 = xk0.fp8_linear(&wk0, Some(&bk0), None)?;
        assert_close(
            "k0_bias_fwd",
            &yk0.to_f32_vec()?,
            &[1.0, -2.0, 3.0, 4.0, 1.0, -2.0, 3.0, 4.0],
            1e-6,
        );
        yk0.sum_dims(&[], false)?.backward()?;
        assert_eq!(xk0.grad().unwrap().dims(), &[2, 0]);
        assert_eq!(wk0.grad().unwrap().dims(), &[4, 0]);
        assert_close(
            "k0_bias_db",
            &bk0.grad().unwrap().to_f32_vec()?,
            &[2.0; 4],
            1e-6,
        );
    }

    // 3. VersionMismatch detection on in-place mutation of x or w.
    {
        let x = x0.detach().clone_tensor()?.with_requires_grad(true);
        let w = w0.detach().clone_tensor()?.with_requires_grad(true);
        let y = x.fp8_linear(&w, None, None)?;
        no_grad(|| x.fill_(0.25))?;
        let err = y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward();
        assert!(matches!(err, Err(FireError::VersionMismatch(_))));
    }
    {
        let x = x0.detach().clone_tensor()?.with_requires_grad(true);
        let w = w0.detach().clone_tensor()?.with_requires_grad(true);
        let y = x.fp8_linear(&w, None, None)?;
        no_grad(|| w.fill_(0.25))?;
        let err = y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward();
        assert!(matches!(err, Err(FireError::VersionMismatch(_))));
    }

    // 4. inference_mode rejection when tracking grad, allowed inside inference_mode.
    let inf_x = inference_mode(|| Tensor::deterministic_sin(&[2, 8], 1.0, 0.5, dev))?;
    let w_req = w0.detach().clone_tensor()?.with_requires_grad(true);
    let inf_res = inf_x.fp8_linear(&w_req, None, None);
    assert!(matches!(inf_res, Err(FireError::InvalidArgument(_))));
    let y_inf = inference_mode(|| inf_x.fp8_linear(&w_req, None, None))?;
    assert!(!y_inf.requires_grad());
    assert!(!y_inf.has_grad_fn());

    // 5. Stripped x_edge frees upstream BF16 activation storage during forward.
    let x_leaf = x0.detach().clone_tensor()?.with_requires_grad(true);
    let one = Tensor::full_with_dtype(&[1], 0.1, DType::BF16, dev)?;
    let w_live = w0.detach().clone_tensor()?.with_requires_grad(true);
    let (loss, weak_mid) = {
        let x_mid = x_leaf.add(&one)?;
        let weak_mid = x_mid.storage().downgrade();
        let y = x_mid.fp8_linear(&w_live, None, None)?;
        (y.to_dtype(DType::F32)?.sum_dims(&[], false)?, weak_mid)
    };
    assert!(
        weak_mid.upgrade().is_none(),
        "Fp8LinearBackward must strip BF16 input edge storage"
    );
    loss.backward()?;
    assert!(x_leaf.grad().is_some());
    assert!(w_live.grad().is_some());

    // 6. Meta device dry-run forward + backward.
    let xm = Tensor::zeros(&[2, 8], DType::BF16, Device::Meta)?.with_requires_grad(true);
    let wm = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let bm = Tensor::zeros(&[6], DType::F32, Device::Meta)?.with_requires_grad(true);
    let ym = xm.fp8_linear(&wm, Some(&bm), None)?;
    assert_eq!(ym.device(), Device::Meta);
    assert_eq!(ym.dims(), &[2, 6]);
    ym.backward_with_grad(Tensor::zeros(&[2, 6], DType::BF16, Device::Meta)?)?;
    assert_eq!(xm.grad().unwrap().dims(), &[2, 8]);
    assert_eq!(wm.grad().unwrap().dims(), &[6, 8]);
    assert_eq!(bm.grad().unwrap().dims(), &[6]);

    // 7. Validation errors.
    let x0d = Tensor::full(&[], 1.0, dev)?;
    let res_0d = x0d.fp8_linear(&w_req, None, None);
    assert!(matches!(res_0d, Err(FireError::ShapeMismatch(_))));
    let res_dt = x0.fp8_linear(&w0, None, Some(DType::F64));
    assert!(matches!(res_dt, Err(FireError::DTypeMismatch(_))));
    Ok(())
}

#[test]
fn fp8_linear_mock_cuda_parity_vs_cpu() -> FireResult<()> {
    let _guard = MockCudaGuard::install(891)?;
    let cuda = Device::Cuda(891);
    let cpu = Device::Cpu;

    let w_cpu_base = Tensor::deterministic_sin(&[16, 16], 2.0, 0.4, cpu)?;
    let b_cpu_base = Tensor::deterministic_sin(&[16], 3.0, 0.25, cpu)?;

    for (shape, out_dtype) in [
        (&[16usize][..], None),
        (&[4, 16][..], None),
        (&[2, 3, 16][..], Some(DType::F32)),
    ] {
        let x_c = Tensor::deterministic_sin(shape, 1.5, 0.6, cpu)?
            .to_dtype(DType::BF16)?
            .detach()
            .with_requires_grad(true);
        let w_c = w_cpu_base.clone_tensor()?.with_requires_grad(true);
        let b_c = b_cpu_base.clone_tensor()?.with_requires_grad(true);

        let x_g = x_c.detach().to_device(cuda)?.with_requires_grad(true);
        let w_g = w_c.detach().to_device(cuda)?.with_requires_grad(true);
        let b_g = b_c.detach().to_device(cuda)?.with_requires_grad(true);

        let y_c = x_c.fp8_linear(&w_c, Some(&b_c), out_dtype)?;
        let y_g = x_g.fp8_linear(&w_g, Some(&b_g), out_dtype)?;
        assert_eq!(y_g.dims(), y_c.dims());
        assert_eq!(y_g.dtype(), y_c.dtype());
        assert_close("cuda_fwd", &y_g.to_f32_vec()?, &y_c.to_f32_vec()?, 2e-2);

        let g_c = Tensor::deterministic_sin(y_c.dims(), 8.0, 0.5, cpu)?.to_dtype(y_c.dtype())?;
        let g_g = g_c.to_device(cuda)?;
        y_c.backward_with_grad(g_c)?;
        y_g.backward_with_grad(g_g)?;

        assert_eq!(x_g.grad().unwrap().dtype(), DType::BF16);
        assert_eq!(w_g.grad().unwrap().dtype(), DType::F32);
        assert_eq!(b_g.grad().unwrap().dtype(), DType::F32);
        assert_close(
            "cuda_dx",
            &x_g.grad().unwrap().to_f32_vec()?,
            &x_c.grad().unwrap().to_f32_vec()?,
            2e-2,
        );
        assert_close(
            "cuda_dw",
            &w_g.grad().unwrap().to_f32_vec()?,
            &w_c.grad().unwrap().to_f32_vec()?,
            5e-3,
        );
        assert_close(
            "cuda_db",
            &b_g.grad().unwrap().to_f32_vec()?,
            &b_c.grad().unwrap().to_f32_vec()?,
            2e-2,
        );
    }

    // Partial requires_grad (x-only and w-only) and empty batch on mock CUDA.
    let x_only = Tensor::deterministic_sin(&[4, 16], 6.0, 0.5, cpu)?
        .to_dtype(DType::BF16)?
        .to_device(cuda)?
        .detach()
        .with_requires_grad(true);
    let w_frozen = w_cpu_base.to_device(cuda)?.detach();
    let y_xo = x_only.fp8_linear(&w_frozen, None, None)?;
    y_xo.to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .backward()?;
    assert!(x_only.grad().is_some());
    assert!(w_frozen.grad().is_none());

    let x_frozen = x_only.detach();
    let w_only = w_cpu_base
        .to_device(cuda)?
        .detach()
        .with_requires_grad(true);
    let y_wo = x_frozen.fp8_linear(&w_only, None, None)?;
    y_wo.to_dtype(DType::F32)?
        .sum_dims(&[], false)?
        .backward()?;
    assert!(x_frozen.grad().is_none());
    assert!(w_only.grad().is_some());

    let x_emp = Tensor::zeros(&[0, 16], DType::BF16, cuda)?.with_requires_grad(true);
    let w_emp = w_cpu_base
        .to_device(cuda)?
        .detach()
        .with_requires_grad(true);
    let y_emp = x_emp.fp8_linear(&w_emp, None, None)?;
    assert_eq!(y_emp.dims(), &[0, 16]);
    y_emp.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, cuda)?)?;
    assert_eq!(x_emp.grad().unwrap().dims(), &[0, 16]);
    assert_close(
        "cuda_empty_dw",
        &w_emp.grad().unwrap().to_f32_vec()?,
        &[0.0; 256],
        0.0,
    );

    Ok(())
}

#[test]
fn fp8_qkv_linear_mha_gqa_partial_outputs_and_mock_cuda_parity() -> FireResult<()> {
    let _guard = MockCudaGuard::install(892)?;
    let cuda = Device::Cuda(892);
    let cpu = Device::Cpu;

    // 1. MHA (16, 16, 16) and GQA (16, 8, 8) across all 3 outputs, Q-only, and Q+V on CPU vs CUDA.
    for (dq, dk, dv, shape) in [
        (16usize, 16usize, 16usize, &[2usize, 4, 16][..]),
        (16usize, 8usize, 8usize, &[3usize, 16][..]),
        (16usize, 8usize, 8usize, &[16usize][..]),
    ] {
        let x_base = Tensor::deterministic_sin(shape, 1.0, 0.6, cpu)?.to_dtype(DType::BF16)?;
        let wq_base = Tensor::deterministic_sin(&[dq, 16], 2.0, 0.4, cpu)?;
        let wk_base = Tensor::deterministic_sin(&[dk, 16], 3.0, 0.4, cpu)?;
        let wv_base = Tensor::deterministic_sin(&[dv, 16], 4.0, 0.4, cpu)?;

        for mode in ["all", "q_only", "q_and_v"] {
            let x_c = x_base.detach().clone_tensor()?.with_requires_grad(true);
            let wq_c = wq_base.detach().clone_tensor()?.with_requires_grad(true);
            let wk_c = wk_base.detach().clone_tensor()?.with_requires_grad(true);
            let wv_c = wv_base.detach().clone_tensor()?.with_requires_grad(true);

            let x_g = x_base.detach().to_device(cuda)?.with_requires_grad(true);
            let wq_g = wq_base.detach().to_device(cuda)?.with_requires_grad(true);
            let wk_g = wk_base.detach().to_device(cuda)?.with_requires_grad(true);
            let wv_g = wv_base.detach().to_device(cuda)?.with_requires_grad(true);

            let (qc, kc, vc) = x_c.fp8_qkv_linear(&wq_c, &wk_c, &wv_c)?;
            let (qg, kg, vg) = x_g.fp8_qkv_linear(&wq_g, &wk_g, &wv_g)?;

            assert_eq!(qg.dims(), qc.dims());
            assert_eq!(kg.dims(), kc.dims());
            assert_eq!(vg.dims(), vc.dims());
            assert_close("qkv_q", &qg.to_f32_vec()?, &qc.to_f32_vec()?, 2e-2);
            assert_close("qkv_k", &kg.to_f32_vec()?, &kc.to_f32_vec()?, 2e-2);
            assert_close("qkv_v", &vg.to_f32_vec()?, &vc.to_f32_vec()?, 2e-2);

            let sq_c = Tensor::deterministic_sin(qc.dims(), 10.0, 0.4, cpu)?;
            let sk_c = Tensor::deterministic_sin(kc.dims(), 11.0, 0.4, cpu)?;
            let sv_c = Tensor::deterministic_sin(vc.dims(), 12.0, 0.4, cpu)?;
            let sq_g = sq_c.to_device(cuda)?;
            let sk_g = sk_c.to_device(cuda)?;
            let sv_g = sv_c.to_device(cuda)?;

            let (loss_c, loss_g) = match mode {
                "all" => (
                    qc.to_dtype(DType::F32)?
                        .mul(&sq_c)?
                        .sum_dims(&[], false)?
                        .add(&kc.to_dtype(DType::F32)?.mul(&sk_c)?.sum_dims(&[], false)?)?
                        .add(&vc.to_dtype(DType::F32)?.mul(&sv_c)?.sum_dims(&[], false)?)?,
                    qg.to_dtype(DType::F32)?
                        .mul(&sq_g)?
                        .sum_dims(&[], false)?
                        .add(&kg.to_dtype(DType::F32)?.mul(&sk_g)?.sum_dims(&[], false)?)?
                        .add(&vg.to_dtype(DType::F32)?.mul(&sv_g)?.sum_dims(&[], false)?)?,
                ),
                "q_only" => {
                    // Mutating unused w_k must not fail version check when only Q is used.
                    no_grad(|| -> FireResult<()> {
                        wk_c.fill_(0.5)?;
                        wk_g.fill_(0.5)?;
                        Ok(())
                    })?;
                    (
                        qc.to_dtype(DType::F32)?.mul(&sq_c)?.sum_dims(&[], false)?,
                        qg.to_dtype(DType::F32)?.mul(&sq_g)?.sum_dims(&[], false)?,
                    )
                }
                _ => (
                    qc.to_dtype(DType::F32)?
                        .mul(&sq_c)?
                        .sum_dims(&[], false)?
                        .add(&vc.to_dtype(DType::F32)?.mul(&sv_c)?.sum_dims(&[], false)?)?,
                    qg.to_dtype(DType::F32)?
                        .mul(&sq_g)?
                        .sum_dims(&[], false)?
                        .add(&vg.to_dtype(DType::F32)?.mul(&sv_g)?.sum_dims(&[], false)?)?,
                ),
            };

            loss_c.backward()?;
            loss_g.backward()?;

            assert_eq!(x_g.grad().unwrap().dtype(), DType::BF16);
            assert_close(
                "qkv_dx",
                &x_g.grad().unwrap().to_f32_vec()?,
                &x_c.grad().unwrap().to_f32_vec()?,
                3e-2,
            );
            assert_eq!(wq_g.grad().unwrap().dtype(), DType::F32);
            assert_close(
                "qkv_dwq",
                &wq_g.grad().unwrap().to_f32_vec()?,
                &wq_c.grad().unwrap().to_f32_vec()?,
                5e-3,
            );

            match mode {
                "all" => {
                    assert_close(
                        "qkv_dwk",
                        &wk_g.grad().unwrap().to_f32_vec()?,
                        &wk_c.grad().unwrap().to_f32_vec()?,
                        5e-3,
                    );
                    assert_close(
                        "qkv_dwv",
                        &wv_g.grad().unwrap().to_f32_vec()?,
                        &wv_c.grad().unwrap().to_f32_vec()?,
                        5e-3,
                    );
                }
                "q_only" => {
                    assert!(wk_c.grad().is_none() && wk_g.grad().is_none());
                    assert!(wv_c.grad().is_none() && wv_g.grad().is_none());
                }
                _ => {
                    assert!(wk_c.grad().is_none() && wk_g.grad().is_none());
                    assert_close(
                        "qkv_dwv_qv",
                        &wv_g.grad().unwrap().to_f32_vec()?,
                        &wv_c.grad().unwrap().to_f32_vec()?,
                        5e-3,
                    );
                }
            }
        }
    }

    // 2. Partial weight requires_grad (x frozen, only w_q requires grad).
    let xf = Tensor::deterministic_sin(&[2, 16], 5.0, 0.5, cpu)?
        .to_dtype(DType::BF16)?
        .to_device(cuda)?
        .detach();
    let wqf = Tensor::deterministic_sin(&[16, 16], 6.0, 0.4, cpu)?
        .to_device(cuda)?
        .detach()
        .with_requires_grad(true);
    let wkf = Tensor::deterministic_sin(&[8, 16], 7.0, 0.4, cpu)?
        .to_device(cuda)?
        .detach();
    let wvf = Tensor::deterministic_sin(&[8, 16], 8.0, 0.4, cpu)?
        .to_device(cuda)?
        .detach();
    let (qf, kf, vf) = xf.fp8_qkv_linear(&wqf, &wkf, &wvf)?;
    assert!(qf.requires_grad());
    assert!(!kf.requires_grad());
    assert!(!vf.requires_grad());
    qf.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
    assert!(wqf.grad().is_some());
    assert!(wkf.grad().is_none());
    assert!(wvf.grad().is_none());

    // 3. Zero-copy contiguous packed QKV weight slices + VersionMismatch + VRAM stripping.
    let w_packed = Tensor::deterministic_sin(&[32, 16], 9.0, 0.4, cpu)?;
    let wq_p = w_packed.narrow(0, 0, 16)?.detach().with_requires_grad(true);
    let wk_p = w_packed.narrow(0, 16, 8)?.detach().with_requires_grad(true);
    let wv_p = w_packed.narrow(0, 24, 8)?.detach().with_requires_grad(true);
    let x_leaf = Tensor::deterministic_sin(&[2, 16], 1.0, 0.5, cpu)?
        .to_dtype(DType::BF16)?
        .detach()
        .with_requires_grad(true);
    let one = Tensor::full_with_dtype(&[1], 0.1, DType::BF16, cpu)?;
    let (loss_p, weak_x) = {
        let x_mid = x_leaf.add(&one)?;
        let weak_x = x_mid.storage().downgrade();
        let (qp, kp, vp) = x_mid.fp8_qkv_linear(&wq_p, &wk_p, &wv_p)?;
        let l = qp
            .to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&kp.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&vp.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
        (l, weak_x)
    };
    assert!(
        weak_x.upgrade().is_none(),
        "Fp8QkvLinearBackward must strip BF16 input edge storage"
    );
    loss_p.backward()?;
    assert!(x_leaf.grad().is_some());
    assert!(wq_p.grad().is_some());
    assert!(wk_p.grad().is_some());
    assert!(wv_p.grad().is_some());

    // 4. VersionMismatch on mutated active weight and inference_mode rejection.
    let xv = Tensor::deterministic_sin(&[2, 16], 2.0, 0.5, cpu)?
        .to_dtype(DType::BF16)?
        .detach()
        .with_requires_grad(true);
    let wqv = Tensor::deterministic_sin(&[8, 16], 3.0, 0.4, cpu)?.with_requires_grad(true);
    let wkv = Tensor::deterministic_sin(&[8, 16], 4.0, 0.4, cpu)?.with_requires_grad(true);
    let wvv = Tensor::deterministic_sin(&[8, 16], 5.0, 0.4, cpu)?.with_requires_grad(true);
    let (qv, _, _) = xv.fp8_qkv_linear(&wqv, &wkv, &wvv)?;
    no_grad(|| wqv.fill_(0.0))?;
    assert!(matches!(
        qv.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward(),
        Err(FireError::VersionMismatch(_))
    ));

    let inf_x = inference_mode(|| Tensor::deterministic_sin(&[2, 16], 1.0, 0.5, cpu))?;
    let inf_qkv = inf_x.fp8_qkv_linear(&wqv, &wkv, &wvv);
    assert!(matches!(inf_qkv, Err(FireError::InvalidArgument(_))));

    // 5. Empty batch (rows == 0) forward + backward on CPU and mock CUDA.
    for dev in [cpu, cuda] {
        let xe = Tensor::zeros(&[0, 16], DType::BF16, dev)?.with_requires_grad(true);
        let wqe = Tensor::deterministic_sin(&[16, 16], 2.0, 0.4, cpu)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let wke = Tensor::deterministic_sin(&[8, 16], 3.0, 0.4, cpu)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let wve = Tensor::deterministic_sin(&[8, 16], 4.0, 0.4, cpu)?
            .to_device(dev)?
            .detach()
            .with_requires_grad(true);
        let (qe, ke, ve) = xe.fp8_qkv_linear(&wqe, &wke, &wve)?;
        assert_eq!(qe.dims(), &[0, 16]);
        assert_eq!(ke.dims(), &[0, 8]);
        assert_eq!(ve.dims(), &[0, 8]);
        qe.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, dev)?)?;
        assert_eq!(xe.grad().unwrap().dims(), &[0, 16]);
        assert_close(
            "qkv_empty_dwq",
            &wqe.grad().unwrap().to_f32_vec()?,
            &[0.0; 256],
            0.0,
        );
        assert!(wke.grad().is_none());
        assert!(wve.grad().is_none());
    }

    Ok(())
}

#[test]
fn fp8_linear_f16_bias_grad_high_precision_no_overflow() -> FireResult<()> {
    let dev = Device::Cpu;
    let w = Tensor::deterministic_sin(&[4, 4], 2.0, 0.25, dev)?;

    // 2D [4096, 4] and 3D [64, 64, 4] F16 grad_output = 20.0 -> sum = 81920.0 > F16::MAX.
    for shape in [&[4096usize, 4][..], &[64usize, 64, 4][..]] {
        let x = Tensor::deterministic_sin(shape, 1.0, 0.25, dev)?
            .to_dtype(DType::F16)?
            .detach();
        let b = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
        let y = x.fp8_linear(&w, Some(&b), None)?;
        assert_eq!(y.dtype(), DType::F16);

        let go = Tensor::full_with_dtype(shape, 20.0, DType::F16, dev)?;
        y.backward_with_grad(go)?;

        let db = b.grad().expect("db");
        assert_eq!(db.dtype(), DType::F32);
        assert_eq!(db.dims(), &[4]);
        let vals = db.to_f32_vec()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "bias grad overflowed for shape={shape:?}: {vals:?}"
        );
        assert_close("f16_f32_bias_grad", &vals, &[81920.0; 4], 0.0);
    }

    // 1D [4] F16 input with F32 bias hits the direct rank-1 cast path.
    let x1 = Tensor::deterministic_sin(&[4], 4.0, 0.25, dev)?
        .to_dtype(DType::F16)?
        .detach();
    let b1 = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
    let y1 = x1.fp8_linear(&w, Some(&b1), None)?;
    y1.backward_with_grad(Tensor::full_with_dtype(&[4], 20.0, DType::F16, dev)?)?;
    let db1 = b1.grad().expect("db1");
    assert_eq!(db1.dtype(), DType::F32);
    assert_close("f16_f32_bias_1d", &db1.to_f32_vec()?, &[20.0; 4], 0.0);

    // Wide grad_output (F32) with narrower BF16 bias and non-contiguous 3D grad_output.
    let x3 = Tensor::deterministic_sin(&[64, 64, 4], 3.0, 0.25, dev)?
        .to_dtype(DType::BF16)?
        .detach();
    let b_bf16 = Tensor::zeros(&[4], DType::BF16, dev)?.with_requires_grad(true);
    let y_f32 = x3.fp8_linear(&w, Some(&b_bf16), Some(DType::F32))?;
    assert_eq!(y_f32.dtype(), DType::F32);
    let go_f32 = Tensor::full_with_dtype(&[64, 64, 4], 20.0, DType::F32, dev)?;
    let go_nc = go_f32.transpose(0, 1)?;
    assert!(!go_nc.is_contiguous());
    y_f32.backward_with_grad(go_nc)?;
    let db_bf16 = b_bf16.grad().expect("db_bf16");
    assert_eq!(db_bf16.dtype(), DType::BF16);
    assert_close(
        "f32_bf16_bias_grad",
        &db_bf16.to_f32_vec()?,
        &[81920.0; 4],
        0.0,
    );

    // Empty batch (rows == 0) with F16 output and F32 bias returns exact F32 zeros.
    let x_empty = Tensor::zeros(&[0, 4], DType::F16, dev)?;
    let b_empty = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
    let y_empty = x_empty.fp8_linear(&w, Some(&b_empty), None)?;
    y_empty.backward_with_grad(Tensor::zeros(&[0, 4], DType::F16, dev)?)?;
    let db_empty = b_empty.grad().expect("db_empty");
    assert_eq!(db_empty.dtype(), DType::F32);
    assert_close(
        "empty_f32_bias_grad",
        &db_empty.to_f32_vec()?,
        &[0.0; 4],
        0.0,
    );

    Ok(())
}

#[test]
fn fp8_qkv_linear_release_input_to_meta_with_frozen_weights_backward() -> FireResult<()> {
    let _guard = MockCudaGuard::install(893)?;
    let cuda = Device::Cuda(893);
    let cpu = Device::Cpu;

    let x_base = Tensor::deterministic_sin(&[3, 16], 1.5, 0.5, cpu)?.to_dtype(DType::BF16)?;
    let wq_base = Tensor::deterministic_sin(&[16, 16], 2.5, 0.4, cpu)?;
    let wk_base = Tensor::deterministic_sin(&[8, 16], 3.5, 0.4, cpu)?;
    let wv_base = Tensor::deterministic_sin(&[8, 16], 4.5, 0.4, cpu)?;
    let gq_base = Tensor::deterministic_sin(&[3, 16], 5.5, 0.4, cpu)?.to_dtype(DType::BF16)?;
    let gk_base = Tensor::deterministic_sin(&[3, 8], 6.5, 0.4, cpu)?.to_dtype(DType::BF16)?;
    let gv_base = Tensor::deterministic_sin(&[3, 8], 7.5, 0.4, cpu)?.to_dtype(DType::BF16)?;

    for dev in [cpu, cuda] {
        let wq = wq_base.detach().to_device(dev)?;
        let wk = wk_base.detach().to_device(dev)?;
        let wv = wv_base.detach().to_device(dev)?;
        let gq = gq_base.to_device(dev)?;
        let gk = gk_base.to_device(dev)?;
        let gv = gv_base.to_device(dev)?;
        let gq_f32 = gq.to_dtype(DType::F32)?;
        let gk_f32 = gk.to_dtype(DType::F32)?;
        let gv_f32 = gv.to_dtype(DType::F32)?;

        // Partial output (Q-only) backward after releasing x to Meta must not DeviceMismatch.
        let x_ref = x_base
            .detach()
            .to_device(dev)?
            .clone_tensor()?
            .with_requires_grad(true);
        let (q_ref, _, _) = x_ref.fp8_qkv_linear(&wq, &wk, &wv)?;
        q_ref.backward_with_grad(gq.clone())?;
        let dx_ref_q = x_ref.grad().expect("dx_ref_q").to_f32_vec()?;

        let x_q = x_base
            .detach()
            .to_device(dev)?
            .clone_tensor()?
            .with_requires_grad(true);
        let (q_rel, _, _) = x_q.fp8_qkv_linear(&wq, &wk, &wv)?;
        x_q.release_to_meta_()?;
        assert_eq!(x_q.device(), Device::Meta);
        q_rel.backward_with_grad(gq.clone())?;
        let dx_q = x_q.grad().expect("dx_q");
        assert_eq!(dx_q.device(), dev);
        assert_eq!(dx_q.dims(), &[3, 16]);
        assert_eq!(dx_q.dtype(), DType::BF16);
        assert_close(
            "qkv_meta_release_q_only",
            &dx_q.to_f32_vec()?,
            &dx_ref_q,
            1e-5,
        );
        assert!(wq.grad().is_none() && wk.grad().is_none() && wv.grad().is_none());

        // Full (Q, K, V) backward after releasing x to Meta also matches reference.
        let x_ref_all = x_base
            .detach()
            .to_device(dev)?
            .clone_tensor()?
            .with_requires_grad(true);
        let (qa_r, ka_r, va_r) = x_ref_all.fp8_qkv_linear(&wq, &wk, &wv)?;
        let loss_ref = qa_r
            .to_dtype(DType::F32)?
            .mul(&gq_f32)?
            .sum_dims(&[], false)?
            .add(
                &ka_r
                    .to_dtype(DType::F32)?
                    .mul(&gk_f32)?
                    .sum_dims(&[], false)?,
            )?
            .add(
                &va_r
                    .to_dtype(DType::F32)?
                    .mul(&gv_f32)?
                    .sum_dims(&[], false)?,
            )?;
        loss_ref.backward()?;
        let dx_ref_all = x_ref_all.grad().expect("dx_ref_all").to_f32_vec()?;

        let x_all = x_base
            .detach()
            .to_device(dev)?
            .clone_tensor()?
            .with_requires_grad(true);
        let (qa, ka, va) = x_all.fp8_qkv_linear(&wq, &wk, &wv)?;
        x_all.release_to_meta_()?;
        assert_eq!(x_all.device(), Device::Meta);
        let loss_rel = qa
            .to_dtype(DType::F32)?
            .mul(&gq_f32)?
            .sum_dims(&[], false)?
            .add(
                &ka.to_dtype(DType::F32)?
                    .mul(&gk_f32)?
                    .sum_dims(&[], false)?,
            )?
            .add(
                &va.to_dtype(DType::F32)?
                    .mul(&gv_f32)?
                    .sum_dims(&[], false)?,
            )?;
        loss_rel.backward()?;
        let dx_all = x_all.grad().expect("dx_all");
        assert_eq!(dx_all.device(), dev);
        assert_close(
            "qkv_meta_release_all",
            &dx_all.to_f32_vec()?,
            &dx_ref_all,
            1e-5,
        );

        // Empty batch (rows == 0) after releasing x to Meta keeps dx on dev.
        let x_emp = Tensor::zeros(&[0, 16], DType::BF16, dev)?.with_requires_grad(true);
        let (qe, _, _) = x_emp.fp8_qkv_linear(&wq, &wk, &wv)?;
        x_emp.release_to_meta_()?;
        assert_eq!(x_emp.device(), Device::Meta);
        qe.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, dev)?)?;
        let dx_emp = x_emp.grad().expect("dx_emp");
        assert_eq!(dx_emp.device(), dev);
        assert_eq!(dx_emp.dims(), &[0, 16]);
    }

    Ok(())
}
