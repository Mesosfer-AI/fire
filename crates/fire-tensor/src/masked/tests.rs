use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::autograd::grad;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

fn assert_f32_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else if e.is_infinite() {
            assert_eq!(g, e, "{label}[{i}]: expected {e}, got {g}");
        } else {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
                (g - e).abs()
            );
        }
    }
}

#[test]
fn masked_tensor_struct_elementwise_reductions_and_nan_isolation() -> FireResult<()> {
    // Data has NaN and Inf at masked-out positions!
    let a_data = Tensor::from_f32(
        &[2.0, f32::NAN, 4.0, f32::INFINITY, 9.0, 16.0],
        &[2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let a_mask = Tensor::from_bool(
        &[true, false, true, false, true, true],
        &[2, 3],
        Device::Cpu,
    )?;
    let b_data = Tensor::from_f32(&[1.0, 0.0, 2.0, f32::NAN, 3.0, 4.0], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let b_mask = Tensor::from_bool(
        &[true, true, true, false, true, false],
        &[2, 3],
        Device::Cpu,
    )?;

    let mt_a = MaskedTensor::new(a_data.clone(), a_mask.clone())?;
    let mt_b = as_masked_tensor(b_data.clone(), b_mask)?;
    assert_eq!(mt_a.dims(), &[2, 3]);
    assert_eq!(mt_a.dtype(), DType::F32);
    assert_eq!(mt_a.device(), Device::Cpu);

    // Division with 0.0 and NaN at masked slots: backward must stay finite & exact!
    let quot = mt_a.div(&mt_b)?;
    assert_eq!(
        quot.mask().to_bool_vec()?,
        vec![true, false, true, false, true, false]
    );
    let dense_q = quot.to_tensor(0.0)?;
    assert_f32_close(
        "mt div",
        &dense_q.to_f32_vec()?,
        &[2.0, 0.0, 2.0, 0.0, 3.0, 0.0],
        1e-6,
    );

    let loss = dense_q.sum_dims(&[], false)?;
    let gs = grad(&[&loss], &[&a_data, &b_data], None, false, false)?;
    let ga = gs[0].as_ref().expect("ga").to_f32_vec()?;
    let gb = gs[1].as_ref().expect("gb").to_f32_vec()?;
    assert!(ga.iter().all(|v| v.is_finite()), "ga contaminated: {ga:?}");
    assert!(gb.iter().all(|v| v.is_finite()), "gb contaminated: {gb:?}");
    assert_f32_close("ga", &ga, &[1.0, 0.0, 0.5, 0.0, 1.0 / 3.0, 0.0], 1e-6);
    assert_f32_close("gb", &gb, &[-2.0, 0.0, -1.0, 0.0, -1.0, 0.0], 1e-6);

    // Unary log & sqrt on MaskedTensor with negative/NaN at masked positions
    let u_data = Tensor::from_f32(&[f32::NAN, 4.0, -5.0, 9.0], &[2, 2], Device::Cpu)?
        .with_requires_grad(true);
    let u_mask = Tensor::from_bool(&[false, true, false, true], &[2, 2], Device::Cpu)?;
    let mt_u = masked_tensor(u_data.clone(), u_mask)?;
    let u_out = mt_u.sqrt()?.log()?.to_tensor(0.0)?.sum_dims(&[], false)?;
    let gu = grad(&[&u_out], &[&u_data], None, false, false)?[0]
        .as_ref()
        .expect("gu")
        .to_f32_vec()?;
    // d/dx ln(sqrt(x)) = 1 / (2x)
    assert_f32_close("unary grad", &gu, &[0.0, 0.125, 0.0, 1.0 / 18.0], 1e-6);

    // MaskedTensor reductions return MaskedTensor with reduced `any` mask
    let r_mask = Tensor::from_bool(
        &[true, false, true, false, false, false],
        &[2, 3],
        Device::Cpu,
    )?;
    let r_data = Tensor::from_f32(
        &[1.0, f32::NAN, 3.0, 5.0, f32::NAN, 7.0],
        &[2, 3],
        Device::Cpu,
    )?;
    let mt_r = MaskedTensor::new(r_data, r_mask)?;
    let r_sum = mt_r.sum(&[1], false)?;
    assert_eq!(r_sum.mask().to_bool_vec()?, vec![true, false]);
    assert_f32_close(
        "mt.sum",
        &r_sum.to_tensor(-1.0)?.to_f32_vec()?,
        &[4.0, -1.0],
        1e-6,
    );
    let r_mean = mt_r.mean(&[1], true)?;
    assert_eq!(r_mean.dims(), &[2, 1]);
    assert_eq!(r_mean.mask().to_bool_vec()?, vec![true, false]);
    assert_f32_close(
        "mt.mean",
        &r_mean.data().to_f32_vec()?,
        &[2.0, f32::NAN],
        1e-6,
    );

    // Invalid mask dtype rejected
    let bad_mask = Tensor::from_f32(&[1.0, 0.0], &[2], Device::Cpu)?;
    let ok_data = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    assert!(matches!(
        MaskedTensor::new(ok_data, bad_mask),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn all_17_masked_functional_ops_values_edge_cases_and_nan_backward() -> FireResult<()> {
    // Row 0: valid at cols 0, 2; NaN at col 1 (masked)
    // Row 1: all-False row with NaN and Inf!
    // Row 2: valid at col 1 only (count == 1 -> var/std with correction=1 gives NaN!)
    let x_vals = [
        1.0f32,
        f32::NAN,
        3.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        5.0,
        f32::NAN,
    ];
    let m_vals = [true, false, true, false, false, false, false, true, false];
    let mask = Tensor::from_bool(&m_vals, &[3, 3], Device::Cpu)?;

    let check_nan_safe_grad =
        |name: &str, f: fn(&Tensor, &Tensor) -> FireResult<Tensor>| -> FireResult<()> {
            let x = Tensor::from_f32(&x_vals, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let out = f(&x, &mask)?;
            // Select valid row 0 and also backprop a full finite weight over all positions (even NaN outputs!)
            let w = Tensor::ones_like(&out)?;
            let loss = out.mul(&w)?.sum_dims(&[], false)?;
            let gx = grad(&[&loss], &[&x], None, false, false)?[0]
                .as_ref()
                .expect("grad")
                .to_f32_vec()?;
            for (i, (&g, &mv)) in gx.iter().zip(&m_vals).enumerate() {
                assert!(
                    g.is_finite(),
                    "{name}: non-finite grad at [{i}] = {g} (all={gx:?})"
                );
                if !mv {
                    assert_eq!(
                        g, 0.0,
                        "{name}: masked position [{i}] must have 0.0 grad, got {g}"
                    );
                }
            }
            Ok(())
        };

    // 1. masked_sum
    let x0 = Tensor::from_f32(&x_vals, &[3, 3], Device::Cpu)?;
    assert_f32_close(
        "masked_sum",
        &masked_sum(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[4.0, 0.0, 5.0],
        1e-6,
    );
    check_nan_safe_grad("masked_sum", |x, m| masked_sum(x, &[1], false, Some(m)))?;

    // 2. masked_prod
    assert_f32_close(
        "masked_prod",
        &masked_prod(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[3.0, 1.0, 5.0],
        1e-6,
    );
    check_nan_safe_grad("masked_prod", |x, m| masked_prod(x, &[1], false, Some(m)))?;

    // 3. masked_mean
    assert_f32_close(
        "masked_mean",
        &masked_mean(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[2.0, f32::NAN, 5.0],
        1e-6,
    );
    check_nan_safe_grad("masked_mean", |x, m| masked_mean(x, &[1], false, Some(m)))?;

    // 4. masked_var (correction = 1: row 0 = 2.0, row 1 = NaN, row 2 = NaN!)
    assert_f32_close(
        "masked_var(c=1)",
        &masked_var(&x0, &[1], 1, false, Some(&mask))?.to_f32_vec()?,
        &[2.0, f32::NAN, f32::NAN],
        1e-6,
    );
    assert_f32_close(
        "masked_var(c=0)",
        &masked_var(&x0, &[1], 0, false, Some(&mask))?.to_f32_vec()?,
        &[1.0, f32::NAN, 0.0],
        1e-6,
    );
    check_nan_safe_grad("masked_var", |x, m| masked_var(x, &[1], 1, false, Some(m)))?;

    // 5. masked_std
    assert_f32_close(
        "masked_std(c=1)",
        &masked_std(&x0, &[1], 1, false, Some(&mask))?.to_f32_vec()?,
        &[2.0f32.sqrt(), f32::NAN, f32::NAN],
        1e-5,
    );
    check_nan_safe_grad("masked_std", |x, m| masked_std(x, &[1], 1, false, Some(m)))?;

    // 6 & 7. masked_amax & masked_amin
    assert_f32_close(
        "masked_amax",
        &masked_amax(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[3.0, f32::NEG_INFINITY, 5.0],
        1e-6,
    );
    assert_f32_close(
        "masked_amin",
        &masked_amin(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[1.0, f32::INFINITY, 5.0],
        1e-6,
    );
    check_nan_safe_grad("masked_amax", |x, m| masked_amax(x, &[1], false, Some(m)))?;
    check_nan_safe_grad("masked_amin", |x, m| masked_amin(x, &[1], false, Some(m)))?;

    // 8 & 9. masked_argmax & masked_argmin
    assert_eq!(
        masked_argmax(&x0, Some(1), false, Some(&mask))?.to_i32_vec()?,
        vec![2, 0, 1]
    );
    assert_eq!(
        masked_argmin(&x0, Some(1), false, Some(&mask))?.to_i32_vec()?,
        vec![0, 0, 1]
    );
    assert_eq!(
        masked_argmax(&x0, None, false, Some(&mask))?.to_i32_vec()?,
        vec![7]
    );
    assert_eq!(
        masked_argmin(&x0, None, false, Some(&mask))?.to_i32_vec()?,
        vec![0]
    );

    // 10. masked_norm (L2, L1, +inf, -inf, -1)
    assert_f32_close(
        "masked_norm(2)",
        &masked_norm(&x0, 2.0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[10.0f32.sqrt(), 0.0, 5.0],
        1e-5,
    );
    assert_f32_close(
        "masked_norm(-inf)",
        &masked_norm(&x0, f64::NEG_INFINITY, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[1.0, f32::INFINITY, 5.0],
        1e-5,
    );
    assert_f32_close(
        "masked_norm(-1)",
        &masked_norm(&x0, -1.0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[0.75, f32::INFINITY, 5.0],
        1e-5,
    );
    check_nan_safe_grad("masked_norm", |x, m| {
        masked_norm(x, 2.0, &[1], false, Some(m))
    })?;

    // 11. masked_logsumexp
    let lse0 = 3.0f32 + (1.0f32 + (-2.0f32).exp()).ln();
    assert_f32_close(
        "masked_logsumexp",
        &masked_logsumexp(&x0, &[1], false, Some(&mask))?.to_f32_vec()?,
        &[lse0, f32::NEG_INFINITY, 5.0],
        1e-5,
    );
    check_nan_safe_grad("masked_logsumexp", |x, m| {
        masked_logsumexp(x, &[1], false, Some(m))
    })?;

    // 12, 13, 14. masked_softmax, masked_log_softmax, masked_softmin
    let sm = masked_softmax(&x0, 1, Some(&mask))?.to_f32_vec()?;
    let p0 = 1.0f32 / (1.0 + 2.0f32.exp());
    let p2 = 1.0 - p0;
    assert_f32_close(
        "masked_softmax",
        &sm,
        &[p0, 0.0, p2, f32::NAN, f32::NAN, f32::NAN, 0.0, 1.0, 0.0],
        1e-5,
    );
    let lsm = masked_log_softmax(&x0, 1, Some(&mask))?.to_f32_vec()?;
    assert_f32_close(
        "masked_log_softmax",
        &lsm,
        &[
            p0.ln(),
            f32::NEG_INFINITY,
            p2.ln(),
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
        ],
        1e-5,
    );
    let smin = masked_softmin(&x0, 1, Some(&mask))?.to_f32_vec()?;
    assert_f32_close(
        "masked_softmin",
        &smin,
        &[p2, 0.0, p0, f32::NAN, f32::NAN, f32::NAN, 0.0, 1.0, 0.0],
        1e-5,
    );
    check_nan_safe_grad("masked_softmax", |x, m| masked_softmax(x, 1, Some(m)))?;
    check_nan_safe_grad("masked_log_softmax", |x, m| {
        masked_log_softmax(x, 1, Some(m))
    })?;
    check_nan_safe_grad("masked_softmin", |x, m| masked_softmin(x, 1, Some(m)))?;

    // 15. masked_normalize
    let nrm = masked_normalize(&x0, 2.0, 1, 1e-12, Some(&mask))?.to_f32_vec()?;
    let r10 = 10.0f32.sqrt();
    assert_f32_close(
        "masked_normalize",
        &nrm,
        &[1.0 / r10, 0.0, 3.0 / r10, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        1e-5,
    );
    check_nan_safe_grad("masked_normalize", |x, m| {
        masked_normalize(x, 2.0, 1, 1e-12, Some(m))
    })?;

    // 16 & 17. masked_cumsum & masked_cumprod
    assert_f32_close(
        "masked_cumsum",
        &masked_cumsum(&x0, 1, Some(&mask))?.to_f32_vec()?,
        &[1.0, 1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0],
        1e-6,
    );
    assert_f32_close(
        "masked_cumprod",
        &masked_cumprod(&x0, 1, Some(&mask))?.to_f32_vec()?,
        &[1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0],
        1e-6,
    );
    check_nan_safe_grad("masked_cumsum", |x, m| masked_cumsum(x, 1, Some(m)))?;
    check_nan_safe_grad("masked_cumprod", |x, m| masked_cumprod(x, 1, Some(m)))?;
    Ok(())
}

#[test]
fn masked_ops_f64_gradcheck() -> FireResult<()> {
    let x = Tensor::from_f64(
        &[1.2, -0.7, 2.3, 0.5, -1.4, 0.9, 1.7, -0.3],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let m = Tensor::from_bool(
        &[true, false, true, true, true, true, false, true],
        &[2, 4],
        Device::Cpu,
    )?;
    let cfg = GradcheckConfig::default();

    gradcheck(
        |xs| masked_sum(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_prod(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_mean(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_var(&xs[0], &[1], 1, false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_std(&xs[0], &[1], 1, false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_amax(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_amin(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_norm(&xs[0], 2.0, &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_norm(&xs[0], -1.0, &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(
        |xs| masked_logsumexp(&xs[0], &[1], false, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(|xs| masked_softmax(&xs[0], 1, Some(&xs[1])), &[&x, &m], cfg)?;
    gradcheck(|xs| masked_softmin(&xs[0], 1, Some(&xs[1])), &[&x, &m], cfg)?;
    gradcheck(
        |xs| masked_normalize(&xs[0], 2.0, 1, 1e-12, Some(&xs[1])),
        &[&x, &m],
        cfg,
    )?;
    gradcheck(|xs| masked_cumsum(&xs[0], 1, Some(&xs[1])), &[&x, &m], cfg)?;
    gradcheck(|xs| masked_cumprod(&xs[0], 1, Some(&xs[1])), &[&x, &m], cfg)?;
    // log_softmax finite projection (only observed positions have finite values)
    gradcheck(
        |xs| {
            let lsm = masked_log_softmax(&xs[0], 1, Some(&xs[1]))?;
            let zero = Tensor::zeros_like(&lsm)?;
            Tensor::where_cond(&xs[1], &lsm, &zero)
        },
        &[&x, &m],
        cfg,
    )?;
    Ok(())
}

#[test]
fn igpu_masked_ops_zero_cpu_fallback_and_parity() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;
    let x_vals = [1.5f32, f32::NAN, -0.5, 2.5, 0.8, 1.2, f32::NAN, -1.0];
    let m_vals = [true, false, true, true, true, true, false, true];

    let x_cpu = Tensor::from_f32(&x_vals, &[2, 4], Device::Cpu)?;
    let m_cpu = Tensor::from_bool(&m_vals, &[2, 4], Device::Cpu)?;
    let x_gpu = Tensor::from_f32(&x_vals, &[2, 4], dev)?.with_requires_grad(true);
    let m_gpu = Tensor::from_bool(&m_vals, &[2, 4], dev)?;

    let before = fire_backend::execution_stats();

    let s_gpu = masked_sum(&x_gpu, &[1], false, Some(&m_gpu))?;
    let p_gpu = masked_prod(&x_gpu, &[1], false, Some(&m_gpu))?;
    let mean_gpu = masked_mean(&x_gpu, &[1], false, Some(&m_gpu))?;
    let var_gpu = masked_var(&x_gpu, &[1], 1, false, Some(&m_gpu))?;
    let std_gpu = masked_std(&x_gpu, &[1], 1, false, Some(&m_gpu))?;
    let amax_gpu = masked_amax(&x_gpu, &[1], false, Some(&m_gpu))?;
    let amin_gpu = masked_amin(&x_gpu, &[1], false, Some(&m_gpu))?;
    let _argmax_gpu = masked_argmax(&x_gpu, Some(1), false, Some(&m_gpu))?;
    let _argmin_gpu = masked_argmin(&x_gpu, Some(1), false, Some(&m_gpu))?;
    let norm_gpu = masked_norm(&x_gpu, 2.0, &[1], false, Some(&m_gpu))?;
    let lse_gpu = masked_logsumexp(&x_gpu, &[1], false, Some(&m_gpu))?;
    let sm_gpu = masked_softmax(&x_gpu, 1, Some(&m_gpu))?;
    let lsm_gpu = masked_log_softmax(&x_gpu, 1, Some(&m_gpu))?;
    let smin_gpu = masked_softmin(&x_gpu, 1, Some(&m_gpu))?;
    let nrm_gpu = masked_normalize(&x_gpu, 2.0, 1, 1e-12, Some(&m_gpu))?;
    let csum_gpu = masked_cumsum(&x_gpu, 1, Some(&m_gpu))?;
    let cprod_gpu = masked_cumprod(&x_gpu, 1, Some(&m_gpu))?;

    // Backward across reductions + softmax on iGPU (with NaN at masked slots!)
    let loss_gpu = s_gpu
        .add(&p_gpu)?
        .add(&mean_gpu)?
        .add(&var_gpu)?
        .add(&std_gpu)?
        .add(&amax_gpu)?
        .add(&amin_gpu)?
        .add(&norm_gpu)?
        .add(&lse_gpu)?
        .sum_dims(&[], false)?
        .add(&sm_gpu.sum_dims(&[], false)?)?
        .add(&smin_gpu.sum_dims(&[], false)?)?
        .add(&nrm_gpu.sum_dims(&[], false)?)?
        .add(&csum_gpu.sum_dims(&[], false)?)?
        .add(&cprod_gpu.sum_dims(&[], false)?)?;
    let g_gpu = grad(&[&loss_gpu], &[&x_gpu], None, false, false)?[0]
        .as_ref()
        .expect("igpu grad")
        .clone();

    let after = fire_backend::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "Expected ZERO CPU fallbacks on Device::Igpu for masked_* forward & backward"
    );
    assert!(
        after.igpu_ops > before.igpu_ops,
        "Expected native OpenCL iGPU kernel launches"
    );

    // Verify parity against CPU and NaN isolation on iGPU gradients
    let g_vals = g_gpu.to_f32_vec()?;
    for (i, (&gv, &mv)) in g_vals.iter().zip(&m_vals).enumerate() {
        assert!(gv.is_finite(), "iGPU grad[{i}] not finite: {gv}");
        if !mv {
            assert_eq!(gv, 0.0, "iGPU masked grad[{i}] must be 0.0, got {gv}");
        }
    }
    assert_f32_close(
        "iGPU vs CPU masked_softmax",
        &sm_gpu.to_f32_vec()?,
        &masked_softmax(&x_cpu, 1, Some(&m_cpu))?.to_f32_vec()?,
        1e-5,
    );
    assert_f32_close(
        "iGPU vs CPU masked_log_softmax",
        &lsm_gpu.to_f32_vec()?,
        &masked_log_softmax(&x_cpu, 1, Some(&m_cpu))?.to_f32_vec()?,
        1e-5,
    );
    assert_f32_close(
        "iGPU vs CPU masked_logsumexp",
        &lse_gpu.to_f32_vec()?,
        &masked_logsumexp(&x_cpu, &[1], false, Some(&m_cpu))?.to_f32_vec()?,
        1e-5,
    );
    Ok(())
}

#[test]
fn masked_broadcasting_all_methods_none_mask_and_meta() -> FireResult<()> {
    // Broadcasting data [2, 1] with mask [1, 3] -> [2, 3]
    let d = Tensor::from_f32(&[2.0, 5.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let m = Tensor::from_bool(&[true, false, true], &[1, 3], Device::Cpu)?;
    let mt = MaskedTensor::new(d.clone(), m)?;
    assert_eq!(mt.dims(), &[2, 3]);
    // Exercise remaining MaskedTensor unary/binary/reduction methods
    let mt2 = mt.add(&mt)?.sub(&mt)?.mul(&mt)?.neg()?.abs()?.exp()?;
    let _ = mt2.prod(&[1], false)?;
    let _ = mt2.var(&[1], 0, false)?;
    let _ = mt2.std(&[1], 0, false)?;
    let _ = mt2.amax(&[1], false)?;
    let _ = mt2.amin(&[1], false)?;
    let _ = mt2.norm(2.0, &[1], false)?;
    let _ = mt2.logsumexp(&[1], false)?;

    // Multi-dim reduction (dims = &[]) reduces to 0-D scalar
    let total = mt.sum(&[], false)?;
    assert_eq!(total.dims(), &[] as &[usize]);
    assert_eq!(total.mask().to_bool_vec()?, vec![true]);
    assert_f32_close(
        "broadcast sum all",
        &total.data().to_f32_vec()?,
        &[14.0],
        1e-6,
    );

    // mask = None fast paths match unmasked ops
    let u = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    assert_f32_close(
        "sum None",
        &masked_sum(&u, &[1], false, None)?.to_f32_vec()?,
        &[3.0, 7.0],
        1e-6,
    );
    assert_f32_close(
        "prod None",
        &masked_prod(&u, &[1], false, None)?.to_f32_vec()?,
        &[2.0, 12.0],
        1e-6,
    );
    assert_f32_close(
        "mean None",
        &masked_mean(&u, &[1], false, None)?.to_f32_vec()?,
        &[1.5, 3.5],
        1e-6,
    );
    assert_f32_close(
        "var None",
        &masked_var(&u, &[1], 0, false, None)?.to_f32_vec()?,
        &[0.25, 0.25],
        1e-6,
    );
    assert_f32_close(
        "std None",
        &masked_std(&u, &[1], 0, false, None)?.to_f32_vec()?,
        &[0.5, 0.5],
        1e-6,
    );
    assert_f32_close(
        "amax None",
        &masked_amax(&u, &[1], false, None)?.to_f32_vec()?,
        &[2.0, 4.0],
        1e-6,
    );
    assert_f32_close(
        "amin None",
        &masked_amin(&u, &[1], false, None)?.to_f32_vec()?,
        &[1.0, 3.0],
        1e-6,
    );
    assert_eq!(
        masked_argmax(&u, Some(1), false, None)?.to_i32_vec()?,
        vec![1, 1]
    );
    assert_eq!(
        masked_argmin(&u, Some(1), false, None)?.to_i32_vec()?,
        vec![0, 0]
    );
    assert_f32_close(
        "norm None",
        &masked_norm(&u, 1.0, &[1], false, None)?.to_f32_vec()?,
        &[3.0, 7.0],
        1e-6,
    );
    assert_f32_close(
        "lse None",
        &masked_logsumexp(&u, &[1], false, None)?.to_f32_vec()?,
        &[2.0 + (-1.0f32).exp().ln_1p(), 4.0 + (-1.0f32).exp().ln_1p()],
        1e-5,
    );
    assert_f32_close(
        "softmax None",
        &masked_softmax(&u, 1, None)?.to_f32_vec()?,
        &u.softmax(1)?.to_f32_vec()?,
        1e-6,
    );
    assert_f32_close(
        "log_softmax None",
        &masked_log_softmax(&u, 1, None)?.to_f32_vec()?,
        &u.log_softmax(1)?.to_f32_vec()?,
        1e-6,
    );
    assert_f32_close(
        "softmin None",
        &masked_softmin(&u, 1, None)?.to_f32_vec()?,
        &u.neg()?.softmax(1)?.to_f32_vec()?,
        1e-6,
    );
    assert_f32_close(
        "cumsum None",
        &masked_cumsum(&u, 1, None)?.to_f32_vec()?,
        &[1.0, 3.0, 3.0, 7.0],
        1e-6,
    );
    assert_f32_close(
        "cumprod None",
        &masked_cumprod(&u, 1, None)?.to_f32_vec()?,
        &[1.0, 2.0, 3.0, 12.0],
        1e-6,
    );

    // Meta device shape/dtype inference
    let mx = Tensor::zeros(&[2, 3, 4], DType::F32, Device::Meta)?;
    let mm = Tensor::zeros(&[2, 1, 4], DType::Bool, Device::Meta)?;
    assert_eq!(masked_sum(&mx, &[2], false, Some(&mm))?.dims(), &[2, 3]);
    assert_eq!(
        masked_mean(&mx, &[1, 2], true, Some(&mm))?.dims(),
        &[2, 1, 1]
    );
    assert_eq!(masked_softmax(&mx, -1, Some(&mm))?.dims(), &[2, 3, 4]);
    assert_eq!(
        masked_argmax(&mx, Some(-1), false, Some(&mm))?.dtype(),
        DType::I32
    );
    Ok(())
}

#[test]
fn masked_mean_var_std_bf16_gt256_and_f16_gt65504_no_precision_loss_or_overflow() -> FireResult<()>
{
    // BF16 loses integer precision above 256 (257 rounds to 256). Verify exact F32 count/denom
    // accumulation for 257 and 300 valid elements plus masked-out NaNs!
    let n_valid = 257usize;
    let n_total = 300usize;
    let mut x_vals = vec![0.0f32; n_total];
    let mut m_vals = vec![false; n_total];
    for i in 0..n_total {
        if i < n_valid {
            // Alternating 1.0 and 3.0 -> sum = 129*1 + 128*3 = 513, mean = 513/257 ≈ 1.9961089
            x_vals[i] = if i % 2 == 0 { 1.0 } else { 3.0 };
            m_vals[i] = true;
        } else {
            x_vals[i] = f32::NAN;
            m_vals[i] = false;
        }
    }
    let x_bf16 = Tensor::from_f32(&x_vals, &[n_total], Device::Cpu)?
        .to_dtype(DType::BF16)?
        .with_requires_grad(true);
    let mask = Tensor::from_bool(&m_vals, &[n_total], Device::Cpu)?;

    let expected_mean = 513.0f32 / 257.0f32;
    let m_bf16 = masked_mean(&x_bf16, &[0], false, Some(&mask))?;
    assert_eq!(m_bf16.dtype(), DType::BF16);
    let m_val = m_bf16.to_dtype(DType::F32)?.to_f32_vec()?[0];
    assert!(
        (m_val - expected_mean).abs() < 0.02,
        "BF16 masked_mean(>256): got {m_val}, expected {expected_mean}"
    );

    // Critical edge case: correction = 256 on 257 valid elements!
    // In BF16, cnt=257 would round to 256 -> denom = 256 - 256 = 0 -> NaN!
    // With F32 accumulation, denom = 257 - 256 = 1 -> exact finite variance/std!
    let v_bf16 = masked_var(&x_bf16, &[0], 256, false, Some(&mask))?;
    let s_bf16 = masked_std(&x_bf16, &[0], 256, false, Some(&mask))?;
    assert_eq!(v_bf16.dtype(), DType::BF16);
    assert_eq!(s_bf16.dtype(), DType::BF16);
    let v_val = v_bf16.to_dtype(DType::F32)?.to_f32_vec()?[0];
    let s_val = s_bf16.to_dtype(DType::F32)?.to_f32_vec()?[0];
    // sum_i (x_i - mean)^2 = 129*(1 - 513/257)^2 + 128*(3 - 513/257)^2 = 256.9961...
    let expected_sq_sum: f32 = (0..n_valid)
        .map(|i| {
            let xi = if i % 2 == 0 { 1.0f32 } else { 3.0f32 };
            (xi - expected_mean).powi(2)
        })
        .sum();
    assert!(
        v_val.is_finite() && (v_val - expected_sq_sum).abs() <= 2.0,
        "BF16 masked_var(cnt=257, corr=256): got {v_val}, expected ~{expected_sq_sum}"
    );
    assert!(
        s_val.is_finite() && (s_val - expected_sq_sum.sqrt()).abs() <= 0.2,
        "BF16 masked_std(cnt=257, corr=256): got {s_val}, expected ~{}",
        expected_sq_sum.sqrt()
    );

    // Backward on BF16 masked_mean must stay finite and zero at masked NaNs.
    let gx = grad(&[&m_bf16], &[&x_bf16], None, false, false)?[0]
        .as_ref()
        .expect("bf16 grad")
        .to_dtype(DType::F32)?
        .to_f32_vec()?;
    assert!(gx.iter().all(|v| v.is_finite()));
    assert!(gx[n_valid..].iter().all(|&v| v == 0.0));

    // F16 overflows above 65504: test 70_000 valid elements of 0.5 -> mean must be 0.5,
    // var must be 0.0 (not 0.0/inf or NaN!).
    let n_f16 = 70_000usize;
    let x_f16 = Tensor::full_with_dtype(&[n_f16], 0.5, DType::F16, Device::Cpu)?;
    let m_f16 = Tensor::from_bool(&vec![true; n_f16], &[n_f16], Device::Cpu)?;
    let mf16 = masked_mean(&x_f16, &[0], false, Some(&m_f16))?;
    let vf16 = masked_var(&x_f16, &[0], 1, false, Some(&m_f16))?;
    let sf16 = masked_std(&x_f16, &[0], 1, false, Some(&m_f16))?;
    assert_eq!(mf16.dtype(), DType::F16);
    assert_eq!(vf16.dtype(), DType::F16);
    assert_eq!(sf16.dtype(), DType::F16);
    assert_f32_close(
        "F16 masked_mean(>65504)",
        &mf16.to_dtype(DType::F32)?.to_f32_vec()?,
        &[0.5],
        1e-3,
    );
    assert_f32_close(
        "F16 masked_var(>65504)",
        &vf16.to_dtype(DType::F32)?.to_f32_vec()?,
        &[0.0],
        1e-3,
    );
    assert_f32_close(
        "F16 masked_std(>65504)",
        &sf16.to_dtype(DType::F32)?.to_f32_vec()?,
        &[0.0],
        1e-3,
    );
    Ok(())
}

#[test]
fn masked_empty_axis_and_0d_var_preserve_autograd_with_zero_grad() -> FireResult<()> {
    // 1. Empty-axis masked_prod, masked_amax, masked_amin (both mask=None and mask=Some):
    //    output must require_grad and .backward() must succeed with zero gradients.
    for with_mask in [false, true] {
        let m_opt = if with_mask {
            Some(Tensor::zeros(&[2, 0, 3], DType::Bool, Device::Cpu)?)
        } else {
            None
        };

        let xp = Tensor::zeros(&[2, 0, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let out_p = masked_prod(&xp, &[1], false, m_opt.as_ref())?;
        assert!(out_p.requires_grad(), "empty masked_prod must require grad");
        assert_f32_close("empty prod", &out_p.to_f32_vec()?, &[1.0; 6], 1e-6);
        out_p.sum_dims(&[], false)?.backward()?;
        assert_eq!(xp.grad().expect("prod grad").dims(), &[2, 0, 3]);

        let xmax = Tensor::zeros(&[2, 0, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let out_max = masked_amax(&xmax, &[1], false, m_opt.as_ref())?;
        assert!(
            out_max.requires_grad(),
            "empty masked_amax must require grad"
        );
        assert_f32_close(
            "empty amax",
            &out_max.to_f32_vec()?,
            &[f32::NEG_INFINITY; 6],
            1e-6,
        );
        out_max.sum_dims(&[], false)?.backward()?;
        assert_eq!(xmax.grad().expect("amax grad").dims(), &[2, 0, 3]);

        let xmin = Tensor::zeros(&[2, 0, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let out_min = masked_amin(&xmin, &[1], false, m_opt.as_ref())?;
        assert!(
            out_min.requires_grad(),
            "empty masked_amin must require grad"
        );
        assert_f32_close(
            "empty amin",
            &out_min.to_f32_vec()?,
            &[f32::INFINITY; 6],
            1e-6,
        );
        out_min.sum_dims(&[], false)?.backward()?;
        assert_eq!(xmin.grad().expect("amin grad").dims(), &[2, 0, 3]);
    }

    // Also verify broadcasted non-empty input [2, 1, 3] with empty mask [2, 0, 3] produces
    // exact all-zero gradient of shape [2, 1, 3].
    let xb = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 1, 3], Device::Cpu)?
        .with_requires_grad(true);
    let mb = Tensor::zeros(&[2, 0, 3], DType::Bool, Device::Cpu)?;
    let pb = masked_prod(&xb, &[1], false, Some(&mb))?;
    assert!(pb.requires_grad());
    pb.sum_dims(&[], false)?.backward()?;
    assert_f32_close(
        "broadcast empty prod grad",
        &xb.grad().expect("broadcast grad").to_f32_vec()?,
        &[0.0; 6],
        1e-6,
    );

    // 2. 0-D masked_var(..., None) with correction=0 and correction=1:
    //    output must require_grad and .backward() must succeed with zero gradient.
    for correction in [0usize, 1usize] {
        let s0 = Tensor::from_f32(&[3.5], &[], Device::Cpu)?.with_requires_grad(true);
        let v0 = masked_var(&s0, &[], correction, false, None)?;
        assert!(
            v0.requires_grad(),
            "0-D masked_var(correction={correction}, None) must require grad"
        );
        let fv = v0.to_f32_vec()?[0];
        if correction == 0 {
            assert_eq!(fv, 0.0);
        } else {
            assert!(fv.is_nan());
        }
        v0.backward()?;
        let gs = s0.grad().expect("0-D var grad").to_f32_vec()?;
        assert_f32_close(&format!("0-D var grad c={correction}"), &gs, &[0.0], 1e-6);
    }
    Ok(())
}

#[test]
fn igpu_masked_norm_fractional_and_cubic_ords_zero_cpu_fallback() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }
    let dev = Device::Igpu;
    let x_vals = [1.5f32, f32::NAN, -0.5, 2.5, 0.8, 1.2, f32::NAN, -1.0];
    let m_vals = [true, false, true, true, true, true, false, true];

    for ord in [0.5f64, 1.5, 3.0] {
        let x_cpu = Tensor::from_f32(&x_vals, &[2, 4], Device::Cpu)?.with_requires_grad(true);
        let m_cpu = Tensor::from_bool(&m_vals, &[2, 4], Device::Cpu)?;
        let n_cpu = masked_norm(&x_cpu, ord, &[1], false, Some(&m_cpu))?;
        let g_cpu = grad(
            &[&n_cpu.sum_dims(&[], false)?],
            &[&x_cpu],
            None,
            false,
            false,
        )?[0]
            .as_ref()
            .expect("cpu grad")
            .to_f32_vec()?;

        let x_gpu = Tensor::from_f32(&x_vals, &[2, 4], dev)?.with_requires_grad(true);
        let m_gpu = Tensor::from_bool(&m_vals, &[2, 4], dev)?;
        let before = fire_backend::execution_stats();
        let n_gpu = masked_norm(&x_gpu, ord, &[1], false, Some(&m_gpu))?;
        let g_gpu = grad(
            &[&n_gpu.sum_dims(&[], false)?],
            &[&x_gpu],
            None,
            false,
            false,
        )?[0]
            .as_ref()
            .expect("igpu grad")
            .clone();
        let after = fire_backend::execution_stats();

        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "masked_norm(ord={ord}) forward+backward triggered CPU fallback on Device::Igpu"
        );
        assert!(
            after.igpu_ops > before.igpu_ops,
            "masked_norm(ord={ord}) expected native iGPU execution"
        );
        let g_gpu_vals = g_gpu.to_f32_vec()?;
        for (i, (&gv, &mv)) in g_gpu_vals.iter().zip(&m_vals).enumerate() {
            assert!(gv.is_finite(), "iGPU masked_norm({ord}) grad[{i}]={gv}");
            if !mv {
                assert_eq!(gv, 0.0, "iGPU masked_norm({ord}) masked grad[{i}]={gv}");
            }
        }
        assert_f32_close(
            &format!("iGPU vs CPU masked_norm(ord={ord}) fwd"),
            &n_gpu.to_f32_vec()?,
            &n_cpu.to_f32_vec()?,
            1e-4,
        );
        assert_f32_close(
            &format!("iGPU vs CPU masked_norm(ord={ord}) bwd"),
            &g_gpu_vals,
            &g_cpu,
            1e-4,
        );
    }
    Ok(())
}
