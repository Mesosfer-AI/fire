use std::f64::consts::PI;

use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{Device, FireError, FireResult, Generator};

use super::*;
use crate::special::{betaln_f64, digamma_f64, lgamma_f64, EULER_GAMMA};

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_infinite() {
            assert_eq!(g, e, "{label}[{i}]: expected {e}, got {g}");
        } else {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
                (g - e).abs()
            );
        }
    }
}

#[test]
fn normal_parity_f64_f32_and_rsample_grad() -> FireResult<()> {
    let loc = Tensor::from_f64(&[1.5, -2.0], &[2], Device::Cpu)?;
    let scale = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?;
    let dist = Normal::new(loc, scale)?;
    assert_eq!(dist.batch_shape(), &[2]);
    assert_eq!(dist.event_shape(), &[] as &[usize]);
    assert!(dist.has_rsample());

    assert_close_f64("mean", &dist.mean()?.to_f64_vec()?, &[1.5, -2.0], 1e-14);
    assert_close_f64("var", &dist.variance()?.to_f64_vec()?, &[0.25, 6.25], 1e-14);
    assert_close_f64("std", &dist.stddev()?.to_f64_vec()?, &[0.5, 2.5], 1e-14);

    let exp_ent = [
        0.5 + 0.5 * (2.0 * PI).ln() + 0.5_f64.ln(),
        0.5 + 0.5 * (2.0 * PI).ln() + 2.5_f64.ln(),
    ];
    assert_close_f64("entropy", &dist.entropy()?.to_f64_vec()?, &exp_ent, 1e-14);

    let x = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?;
    let exp_lp = [
        -0.5 * ((2.0 - 1.5) / 0.5_f64).powi(2) - 0.5_f64.ln() - 0.5 * (2.0 * PI).ln(),
        -0.5 * ((0.5 + 2.0) / 2.5_f64).powi(2) - 2.5_f64.ln() - 0.5 * (2.0 * PI).ln(),
    ];
    assert_close_f64(
        "log_prob",
        &dist.log_prob(&x)?.to_f64_vec()?,
        &exp_lp,
        1e-14,
    );

    // CDF / ICDF roundtrip
    let probs = dist.cdf(&x)?;
    let x_rt = dist.icdf(&probs)?;
    assert_close_f64("cdf_icdf_rt", &x_rt.to_f64_vec()?, &[2.0, 0.5], 1e-13);

    // F32 parity
    let dist32 = Normal::new(
        Tensor::from_f32(&[1.5, -2.0], &[2], Device::Cpu)?,
        Tensor::from_f32(&[0.5, 2.5], &[2], Device::Cpu)?,
    )?;
    let lp32 = dist32
        .log_prob(&Tensor::from_f32(&[2.0, 0.5], &[2], Device::Cpu)?)?
        .to_f64_vec()?;
    assert_close_f64("normal_f32_lp", &lp32, &exp_lp, 1e-5);

    // Reparameterized rsample gradients wrt loc and scale
    let loc_g = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let scale_g = Tensor::from_f64(&[2.0, 0.75], &[2], Device::Cpu)?.with_requires_grad(true);
    let d_g = Normal::new(loc_g.clone(), scale_g.clone())?;
    let mut rng = Generator::new(42);
    let sample = d_g.rsample(&[4], &mut rng)?;
    assert_eq!(sample.dims(), &[4, 2]);
    assert!(sample.requires_grad());
    sample.sum_dims(&[], false)?.backward()?;
    let g_loc = loc_g
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    let g_scale = scale_g
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    // d/d(loc) sum_{i=1..4} (loc + scale * eps_i) = 4.0
    assert_close_f64("rsample_grad_loc", &g_loc.to_f64_vec()?, &[4.0, 4.0], 1e-12);
    // Verify d/d(scale) = sum_i eps_i = sum_i (sample_i - loc) / scale
    let s_vals = sample.to_f64_vec()?;
    let mut exp_gs = [0.0f64; 2];
    for row in 0..4 {
        exp_gs[0] += (s_vals[row * 2] - 1.0) / 2.0;
        exp_gs[1] += (s_vals[row * 2 + 1] + 0.5) / 0.75;
    }
    assert_close_f64("rsample_grad_scale", &g_scale.to_f64_vec()?, &exp_gs, 1e-12);
    Ok(())
}

#[test]
fn uniform_parity_and_support_edges() -> FireResult<()> {
    let low = Tensor::from_f64(&[1.0, -3.0], &[2], Device::Cpu)?;
    let high = Tensor::from_f64(&[5.0, 1.0], &[2], Device::Cpu)?;
    let dist = Uniform::new(low, high)?;

    assert_close_f64("mean", &dist.mean()?.to_f64_vec()?, &[3.0, -1.0], 1e-14);
    assert_close_f64(
        "var",
        &dist.variance()?.to_f64_vec()?,
        &[16.0 / 12.0, 16.0 / 12.0],
        1e-14,
    );
    assert_close_f64(
        "entropy",
        &dist.entropy()?.to_f64_vec()?,
        &[4.0_f64.ln(), 4.0_f64.ln()],
        1e-14,
    );

    // Inside [low, high] including endpoints, -inf outside
    let x = Tensor::from_f64(&[1.0, 1.0, 3.0, -5.0, 6.0, -1.0], &[3, 2], Device::Cpu)?;
    let lp = dist.log_prob(&x)?.to_f64_vec()?;
    let neg_ln4 = -4.0_f64.ln();
    assert_close_f64(
        "uniform_lp",
        &lp,
        &[
            neg_ln4,
            neg_ln4,
            neg_ln4,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            neg_ln4,
        ],
        1e-14,
    );

    let cdf_x = Tensor::from_f64(&[0.0, -1.0, 3.0, 2.0], &[2, 2], Device::Cpu)?;
    assert_close_f64(
        "uniform_cdf",
        &dist.cdf(&cdf_x)?.to_f64_vec()?,
        &[0.0, 0.5, 0.5, 1.0],
        1e-14,
    );
    let p = Tensor::from_f64(&[0.25, 0.75], &[2], Device::Cpu)?;
    assert_close_f64(
        "uniform_icdf",
        &dist.icdf(&p)?.to_f64_vec()?,
        &[2.0, 0.0],
        1e-14,
    );

    // Reparameterized rsample gradient wrt low & high
    let lo_g = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let hi_g = Tensor::from_f64(&[4.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let d_g = Uniform::new(lo_g.clone(), hi_g.clone())?;
    let mut rng = Generator::new(7);
    let s = d_g.rsample(&[3], &mut rng)?;
    s.sum_dims(&[], false)?.backward()?;
    let g_lo = lo_g
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?
        .to_f64_vec()?;
    let g_hi = hi_g
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?
        .to_f64_vec()?;
    // d/d(low) + d/d(high) = (1 - u) + u = 1 per sample -> sum = 3.0
    assert!(((g_lo[0] + g_hi[0]) - 3.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn exponential_laplace_gumbel_parity_and_grads() -> FireResult<()> {
    // Exponential
    let rate = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?;
    let exp_d = Exponential::new(rate)?;
    assert_close_f64("exp_mean", &exp_d.mean()?.to_f64_vec()?, &[0.5, 2.0], 1e-14);
    assert_close_f64(
        "exp_var",
        &exp_d.variance()?.to_f64_vec()?,
        &[0.25, 4.0],
        1e-14,
    );
    assert_close_f64(
        "exp_ent",
        &exp_d.entropy()?.to_f64_vec()?,
        &[1.0 - 2.0_f64.ln(), 1.0 - 0.5_f64.ln()],
        1e-14,
    );
    let ex = Tensor::from_f64(&[1.5, -0.2], &[2], Device::Cpu)?;
    assert_close_f64(
        "exp_lp",
        &exp_d.log_prob(&ex)?.to_f64_vec()?,
        &[2.0_f64.ln() - 3.0, f64::NEG_INFINITY],
        1e-14,
    );
    let ep = Tensor::from_f64(&[0.3, 0.8], &[2], Device::Cpu)?;
    assert_close_f64(
        "exp_rt",
        &exp_d.cdf(&exp_d.icdf(&ep)?)?.to_f64_vec()?,
        &[0.3, 0.8],
        1e-14,
    );

    let r_g = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let d_eg = Exponential::new(r_g.clone())?;
    let mut rng = Generator::new(11);
    let s_e = d_eg.rsample(&[5], &mut rng)?;
    let s_e_vals = s_e.to_f64_vec()?;
    s_e.sum_dims(&[], false)?.backward()?;
    let gr = r_g
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?
        .to_f64_vec()?;
    // d/d(rate) (e / rate) = -e / rate^2 = -sample / rate
    let exp_gr: f64 = s_e_vals.iter().map(|&v| -v / 2.0).sum();
    assert!((gr[0] - exp_gr).abs() < 1e-12);

    // Laplace
    let lap = Laplace::new(
        Tensor::from_f64(&[1.0, -1.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[0.5, 2.0], &[2], Device::Cpu)?,
    )?;
    assert_close_f64("lap_mean", &lap.mean()?.to_f64_vec()?, &[1.0, -1.0], 1e-14);
    assert_close_f64(
        "lap_var",
        &lap.variance()?.to_f64_vec()?,
        &[0.5, 8.0],
        1e-14,
    );
    assert_close_f64(
        "lap_ent",
        &lap.entropy()?.to_f64_vec()?,
        &[1.0 + 1.0_f64.ln(), 1.0 + 4.0_f64.ln()],
        1e-14,
    );
    let lx = Tensor::from_f64(&[2.0, 1.0], &[2], Device::Cpu)?;
    assert_close_f64(
        "lap_lp",
        &lap.log_prob(&lx)?.to_f64_vec()?,
        &[-1.0_f64.ln() - 2.0, -4.0_f64.ln() - 1.0],
        1e-14,
    );
    let lp_q = Tensor::from_f64(&[0.2, 0.85], &[2], Device::Cpu)?;
    assert_close_f64(
        "lap_rt",
        &lap.cdf(&lap.icdf(&lp_q)?)?.to_f64_vec()?,
        &[0.2, 0.85],
        1e-14,
    );

    // Gumbel
    let gum = Gumbel::new(
        Tensor::from_f64(&[0.5, -2.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[1.5, 0.7], &[2], Device::Cpu)?,
    )?;
    assert_close_f64(
        "gum_mean",
        &gum.mean()?.to_f64_vec()?,
        &[0.5 + 1.5 * EULER_GAMMA, -2.0 + 0.7 * EULER_GAMMA],
        1e-14,
    );
    assert_close_f64(
        "gum_var",
        &gum.variance()?.to_f64_vec()?,
        &[(PI * PI / 6.0) * 2.25, (PI * PI / 6.0) * 0.49],
        1e-14,
    );
    assert_close_f64(
        "gum_ent",
        &gum.entropy()?.to_f64_vec()?,
        &[
            1.0 + 1.5_f64.ln() + EULER_GAMMA,
            1.0 + 0.7_f64.ln() + EULER_GAMMA,
        ],
        1e-14,
    );
    let gx = Tensor::from_f64(&[1.2, -1.0], &[2], Device::Cpu)?;
    let y0: f64 = (0.5 - 1.2) / 1.5;
    let y1: f64 = (-2.0 - (-1.0)) / 0.7;
    assert_close_f64(
        "gum_lp",
        &gum.log_prob(&gx)?.to_f64_vec()?,
        &[y0 - y0.exp() - 1.5_f64.ln(), y1 - y1.exp() - 0.7_f64.ln()],
        1e-14,
    );
    assert_close_f64(
        "gum_rt",
        &gum.cdf(&gum.icdf(&lp_q)?)?.to_f64_vec()?,
        &[0.2, 0.85],
        1e-14,
    );
    Ok(())
}

#[test]
fn gamma_and_beta_parity_gradcheck_and_sampling() -> FireResult<()> {
    // Gamma numerical parity & gradcheck
    let a = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[1.5, 0.8], &[2], Device::Cpu)?.with_requires_grad(true);
    let x = Tensor::from_f64(&[0.7, 3.2], &[2], Device::Cpu)?;
    let gam = Gamma::new(a.clone(), b.clone())?;
    assert!(gam.has_rsample());
    let a_rs = Tensor::from_f64(&[0.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let b_rs = Tensor::from_f64(&[1.5, 0.8], &[2], Device::Cpu)?.with_requires_grad(true);
    let gam_rs = Gamma::new(a_rs.clone(), b_rs.clone())?;
    let rs = gam_rs.rsample(&[4], &mut Generator::new(1))?;
    assert_eq!(rs.dims(), &[4, 2]);
    assert!(rs.requires_grad());
    rs.sum_dims(&[], false)?.backward()?;
    let ga_rs = a_rs
        .grad()
        .ok_or_else(|| FireError::BackendError("missing gamma rsample grad_a".into()))?
        .to_f64_vec()?;
    let gb_rs = b_rs
        .grad()
        .ok_or_else(|| FireError::BackendError("missing gamma rsample grad_b".into()))?
        .to_f64_vec()?;
    assert!(ga_rs.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(gb_rs.iter().all(|v| v.is_finite() && *v < 0.0));

    let exp_lp = [
        0.5 * 1.5_f64.ln() - lgamma_f64(0.5) - 0.5 * 0.7_f64.ln() - 1.5 * 0.7,
        2.5 * 0.8_f64.ln() - lgamma_f64(2.5) + 1.5 * 3.2_f64.ln() - 0.8 * 3.2,
    ];
    assert_close_f64("gamma_lp", &gam.log_prob(&x)?.to_f64_vec()?, &exp_lp, 1e-13);

    let exp_ent = [
        0.5 - 1.5_f64.ln() + lgamma_f64(0.5) + 0.5 * digamma_f64(0.5),
        2.5 - 0.8_f64.ln() + lgamma_f64(2.5) - 1.5 * digamma_f64(2.5),
    ];
    assert_close_f64("gamma_ent", &gam.entropy()?.to_f64_vec()?, &exp_ent, 1e-13);

    // Negative x -> -inf
    let neg_x = Tensor::from_f64(&[-0.1, 1.0], &[2], Device::Cpu)?;
    assert_eq!(gam.log_prob(&neg_x)?.to_f64_vec()?[0], f64::NEG_INFINITY);

    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| Gamma::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
        &[&a, &b],
        cfg,
    )?;
    gradcheck(
        |ins| Gamma::new(ins[0].clone(), ins[1].clone())?.entropy(),
        &[&a, &b],
        cfg,
    )?;

    // Marsaglia-Tsang sampling moments for both alpha < 1 and alpha >= 1
    let mut rng = Generator::new(1234);
    let samples = gam.sample(&[10_000], &mut rng)?.to_f64_vec()?;
    let (mut s0, mut s1) = (0.0, 0.0);
    for row in 0..10_000 {
        s0 += samples[row * 2];
        s1 += samples[row * 2 + 1];
    }
    assert!((s0 / 10_000.0 - 0.5 / 1.5).abs() < 0.03);
    assert!((s1 / 10_000.0 - 2.5 / 0.8).abs() < 0.08);

    // Beta numerical parity & gradcheck
    let c1 = Tensor::from_f64(&[0.6, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let c0 = Tensor::from_f64(&[1.8, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let bx = Tensor::from_f64(&[0.25, 0.7], &[2], Device::Cpu)?;
    let beta = Beta::new(c1.clone(), c0.clone())?;
    assert_close_f64(
        "beta_mean",
        &beta.mean()?.to_f64_vec()?,
        &[0.6 / 2.4, 3.0 / 5.0],
        1e-14,
    );
    assert_close_f64(
        "beta_var",
        &beta.variance()?.to_f64_vec()?,
        &[(0.6 * 1.8) / (2.4 * 2.4 * 3.4), (3.0 * 2.0) / (25.0 * 6.0)],
        1e-14,
    );
    let exp_blp = [
        -0.4 * 0.25_f64.ln() + 0.8 * 0.75_f64.ln() - betaln_f64(0.6, 1.8),
        2.0 * 0.7_f64.ln() + 1.0 * 0.3_f64.ln() - betaln_f64(3.0, 2.0),
    ];
    assert_close_f64(
        "beta_lp",
        &beta.log_prob(&bx)?.to_f64_vec()?,
        &exp_blp,
        1e-13,
    );

    let exp_bent = [
        betaln_f64(0.6, 1.8) + 0.4 * digamma_f64(0.6) - 0.8 * digamma_f64(1.8)
            + 0.4 * digamma_f64(2.4),
        betaln_f64(3.0, 2.0) - 2.0 * digamma_f64(3.0) - 1.0 * digamma_f64(2.0)
            + 3.0 * digamma_f64(5.0),
    ];
    assert_close_f64("beta_ent", &beta.entropy()?.to_f64_vec()?, &exp_bent, 1e-13);

    gradcheck(
        |ins| Beta::new(ins[0].clone(), ins[1].clone())?.log_prob(&bx),
        &[&c1, &c0],
        cfg,
    )?;
    gradcheck(
        |ins| Beta::new(ins[0].clone(), ins[1].clone())?.entropy(),
        &[&c1, &c0],
        cfg,
    )?;

    let b_samples = beta.sample(&[5_000], &mut rng)?.to_f64_vec()?;
    assert!(b_samples.iter().all(|&v| (0.0..=1.0).contains(&v)));
    let b_m0: f64 = (0..5_000).map(|i| b_samples[i * 2]).sum::<f64>() / 5_000.0;
    let b_m1: f64 = (0..5_000).map(|i| b_samples[i * 2 + 1]).sum::<f64>() / 5_000.0;
    assert!((b_m0 - 0.25).abs() < 0.025);
    assert!((b_m1 - 0.60).abs() < 0.025);
    Ok(())
}

#[test]
fn continuous_invalid_domain_rejections() -> FireResult<()> {
    let zero = Tensor::from_f32(&[0.0], &[1], Device::Cpu)?;
    let neg = Tensor::from_f32(&[-1.0], &[1], Device::Cpu)?;
    let pos = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
    let nan = Tensor::from_f32(&[f32::NAN], &[1], Device::Cpu)?;

    assert!(matches!(
        Normal::new(zero.clone(), zero.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Normal::new(zero.clone(), neg.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Normal::new(nan.clone(), pos.clone()),
        Err(FireError::InvalidArgument(_))
    ));

    assert!(matches!(
        Uniform::new(pos.clone(), pos.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Uniform::new(pos.clone(), zero.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Uniform::new(nan.clone(), pos.clone()),
        Err(FireError::InvalidArgument(_))
    ));

    assert!(matches!(
        Exponential::new(zero.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Exponential::new(neg.clone()),
        Err(FireError::InvalidArgument(_))
    ));

    assert!(matches!(
        Laplace::new(zero.clone(), zero.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Gumbel::new(zero.clone(), neg.clone()),
        Err(FireError::InvalidArgument(_))
    ));

    assert!(matches!(
        Gamma::new(zero.clone(), pos.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Gamma::new(pos.clone(), neg.clone()),
        Err(FireError::InvalidArgument(_))
    ));

    assert!(matches!(
        Beta::new(neg.clone(), pos.clone()),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Beta::new(pos.clone(), zero),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn continuous_broadcasting_and_f32_parity() -> FireResult<()> {
    // Broadcast [2, 1] with [1, 3] -> batch_shape [2, 3]
    let loc = Tensor::from_f32(&[0.0, 2.0], &[2, 1], Device::Cpu)?;
    let scale = Tensor::from_f32(&[0.5, 1.0, 2.0], &[1, 3], Device::Cpu)?;
    let n = Normal::new(loc, scale)?;
    assert_eq!(n.batch_shape(), &[2, 3]);
    assert_eq!(n.mean()?.dims(), &[2, 3]);
    assert_eq!(n.entropy()?.dims(), &[2, 3]);

    // F32 parity for Laplace, Gumbel, Gamma, Beta
    let lap32 = Laplace::new(
        Tensor::from_f32(&[1.0], &[1], Device::Cpu)?,
        Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
    )?;
    assert_close_f64(
        "lap32_lp",
        &lap32
            .log_prob(&Tensor::from_f32(&[3.0], &[1], Device::Cpu)?)?
            .to_f64_vec()?,
        &[-4.0_f64.ln() - 1.0],
        1e-5,
    );

    let gum32 = Gumbel::new(
        Tensor::from_f32(&[0.5], &[1], Device::Cpu)?,
        Tensor::from_f32(&[1.5], &[1], Device::Cpu)?,
    )?;
    assert_close_f64(
        "gum32_ent",
        &gum32.entropy()?.to_f64_vec()?,
        &[1.0 + 1.5_f64.ln() + EULER_GAMMA],
        1e-5,
    );

    let gam32 = Gamma::new(
        Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
        Tensor::from_f32(&[0.5], &[1], Device::Cpu)?,
    )?;
    assert_close_f64(
        "gam32_lp",
        &gam32
            .log_prob(&Tensor::from_f32(&[3.0], &[1], Device::Cpu)?)?
            .to_f64_vec()?,
        &[2.0 * 0.5_f64.ln() - lgamma_f64(2.0) + 3.0_f64.ln() - 1.5],
        1e-5,
    );

    let beta32 = Beta::new(
        Tensor::from_f32(&[2.0], &[1], Device::Cpu)?,
        Tensor::from_f32(&[3.0], &[1], Device::Cpu)?,
    )?;
    assert_close_f64(
        "beta32_lp",
        &beta32
            .log_prob(&Tensor::from_f32(&[0.4], &[1], Device::Cpu)?)?
            .to_f64_vec()?,
        &[0.4_f64.ln() + 2.0 * 0.6_f64.ln() - betaln_f64(2.0, 3.0)],
        1e-5,
    );

    // Meta dry-run check
    let meta_n = Normal::new(
        Tensor::zeros(&[2, 3], fire_types::DType::F32, Device::Meta)?,
        Tensor::zeros(&[2, 3], fire_types::DType::F32, Device::Meta)?,
    )?;
    assert_eq!(
        meta_n.rsample(&[4], &mut Generator::new(1))?.dims(),
        &[4, 2, 3]
    );
    Ok(())
}
