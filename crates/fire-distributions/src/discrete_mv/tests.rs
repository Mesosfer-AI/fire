use std::f64::consts::PI;

use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::*;
use crate::continuous::{Beta, Distribution};
use crate::special::{digamma_f64, lgamma_f64};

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
fn categorical_parity_gradcheck_and_zero_prob_entropy() -> FireResult<()> {
    // From unnormalized probs
    let raw_p = Tensor::from_f64(&[2.0, 3.0, 5.0], &[3], Device::Cpu)?;
    let cat = Categorical::from_probs(raw_p)?;
    assert_eq!(cat.batch_shape(), &[] as &[usize]);
    assert_eq!(cat.event_shape(), &[] as &[usize]);
    assert_close_f64("probs", &cat.probs().to_f64_vec()?, &[0.2, 0.3, 0.5], 1e-14);

    let exp_ent = -(0.2 * 0.2_f64.ln() + 0.3 * 0.3_f64.ln() + 0.5 * 0.5_f64.ln());
    assert_close_f64("ent", &cat.entropy()?.to_f64_vec()?, &[exp_ent], 1e-14);

    let idx = Tensor::from_i32(&[0, 2, 1], &[3], Device::Cpu)?;
    assert_close_f64(
        "log_prob",
        &cat.log_prob(&idx)?.to_f64_vec()?,
        &[0.2_f64.ln(), 0.5_f64.ln(), 0.3_f64.ln()],
        1e-14,
    );

    // Zero probability category: 0 * (-inf) = 0 -> entropy == 0.0
    let det_cat = Categorical::from_probs(Tensor::from_f64(&[1.0, 0.0, 0.0], &[3], Device::Cpu)?)?;
    assert_close_f64("det_ent", &det_cat.entropy()?.to_f64_vec()?, &[0.0], 1e-14);
    assert_eq!(
        det_cat
            .log_prob(&Tensor::from_i32(&[1], &[1], Device::Cpu)?)?
            .to_f64_vec()?[0],
        f64::NEG_INFINITY
    );

    // From logits with -inf and differentiable log_prob gradcheck
    let logits = Tensor::from_f64(&[0.5, -0.3, 1.2, -0.8, 0.1, 0.4], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let targets = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| Categorical::from_logits(ins[0].clone())?.log_prob(&targets),
        &[&logits],
        cfg,
    )?;

    // Sampling frequency check
    let mut rng = Generator::new(99);
    let draws = cat.sample(&[5_000], &mut rng)?;
    assert_eq!(draws.dtype(), DType::I64);
    assert_eq!(cat.mode()?.dtype(), DType::I64);
    let draws = draws.to_i64_vec()?;
    let c2 = draws.iter().filter(|&&v| v == 2).count() as f64 / 5_000.0;
    assert!((c2 - 0.5).abs() < 0.03);

    // Invalid rejections
    assert!(matches!(
        Categorical::from_probs(Tensor::from_f32(&[0.5], &[], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Categorical::from_probs(Tensor::from_f32(&[-0.1, 1.1], &[2], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Categorical::from_probs(Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        cat.log_prob(&Tensor::from_i32(&[3], &[1], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        cat.log_prob(&Tensor::from_i32(&[-1], &[1], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn bernoulli_parity_stability_and_gradcheck() -> FireResult<()> {
    let probs = Tensor::from_f64(&[0.25, 0.75], &[2], Device::Cpu)?;
    let bern = Bernoulli::from_probs(probs)?;
    assert_close_f64("mean", &bern.mean()?.to_f64_vec()?, &[0.25, 0.75], 1e-14);
    assert_close_f64(
        "var",
        &bern.variance()?.to_f64_vec()?,
        &[0.1875, 0.1875],
        1e-14,
    );
    let exp_ent = -(0.25 * 0.25_f64.ln() + 0.75 * 0.75_f64.ln());
    assert_close_f64(
        "ent",
        &bern.entropy()?.to_f64_vec()?,
        &[exp_ent, exp_ent],
        1e-14,
    );

    let y = Tensor::from_f64(&[1.0, 0.0], &[2], Device::Cpu)?;
    assert_close_f64(
        "lp",
        &bern.log_prob(&y)?.to_f64_vec()?,
        &[0.25_f64.ln(), 0.25_f64.ln()],
        1e-14,
    );

    // Stability at extreme logits and exact gradient at logit = 0.0
    let ext_logits =
        Tensor::from_f64(&[-100.0, 0.0, 100.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let ext_y = Tensor::from_f64(&[0.0, 1.0, 1.0], &[3], Device::Cpu)?;
    let ext_b = Bernoulli::from_logits(ext_logits.clone())?;
    assert_close_f64(
        "ext_lp",
        &ext_b.log_prob(&ext_y)?.to_f64_vec()?,
        &[0.0, -2.0_f64.ln(), 0.0],
        1e-14,
    );
    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| Bernoulli::from_logits(ins[0].clone())?.log_prob(&ext_y),
        &[&ext_logits],
        cfg,
    )?;

    // Invalid probs
    assert!(matches!(
        Bernoulli::from_probs(Tensor::from_f32(&[-0.01], &[1], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Bernoulli::from_probs(Tensor::from_f32(&[1.01], &[1], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn dirichlet_parity_gradcheck_and_sampling() -> FireResult<()> {
    let alpha = Tensor::from_f64(&[0.7, 1.5, 2.8], &[3], Device::Cpu)?.with_requires_grad(true);
    let dir = Dirichlet::new(alpha.clone())?;
    assert_eq!(dir.batch_shape(), &[] as &[usize]);
    assert_eq!(dir.event_shape(), &[3]);

    assert_close_f64(
        "mean",
        &dir.mean()?.to_f64_vec()?,
        &[0.7 / 5.0, 1.5 / 5.0, 2.8 / 5.0],
        1e-14,
    );
    assert_close_f64(
        "var",
        &dir.variance()?.to_f64_vec()?,
        &[
            0.7 * 4.3 / (25.0 * 6.0),
            1.5 * 3.5 / (25.0 * 6.0),
            2.8 * 2.2 / (25.0 * 6.0),
        ],
        1e-14,
    );

    let x = Tensor::from_f64(&[0.2, 0.3, 0.5], &[3], Device::Cpu)?;
    let exp_lp = -0.3 * 0.2_f64.ln() + 0.5 * 0.3_f64.ln() + 1.8 * 0.5_f64.ln() + lgamma_f64(5.0)
        - (lgamma_f64(0.7) + lgamma_f64(1.5) + lgamma_f64(2.8));
    assert_close_f64("dir_lp", &dir.log_prob(&x)?.to_f64_vec()?, &[exp_lp], 1e-13);

    let exp_ent = (lgamma_f64(0.7) + lgamma_f64(1.5) + lgamma_f64(2.8))
        - lgamma_f64(5.0)
        - (3.0 - 5.0) * digamma_f64(5.0)
        - (-0.3 * digamma_f64(0.7) + 0.5 * digamma_f64(1.5) + 1.8 * digamma_f64(2.8));
    assert_close_f64("dir_ent", &dir.entropy()?.to_f64_vec()?, &[exp_ent], 1e-13);

    // Matches Beta for K = 2
    let b_dir = Dirichlet::new(Tensor::from_f64(&[1.3, 2.7], &[2], Device::Cpu)?)?;
    let beta = Beta::new(
        Tensor::from_f64(&[1.3], &[], Device::Cpu)?,
        Tensor::from_f64(&[2.7], &[], Device::Cpu)?,
    )?;
    assert_close_f64(
        "dir_vs_beta_ent",
        &b_dir.entropy()?.to_f64_vec()?,
        &beta.entropy()?.to_f64_vec()?,
        1e-13,
    );
    assert_close_f64(
        "dir_vs_beta_lp",
        &b_dir
            .log_prob(&Tensor::from_f64(&[0.4, 0.6], &[2], Device::Cpu)?)?
            .to_f64_vec()?,
        &beta
            .log_prob(&Tensor::from_f64(&[0.4], &[], Device::Cpu)?)?
            .to_f64_vec()?,
        1e-13,
    );

    // Differentiability wrt concentration
    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| Dirichlet::new(ins[0].clone())?.log_prob(&x),
        &[&alpha],
        cfg,
    )?;
    gradcheck(
        |ins| Dirichlet::new(ins[0].clone())?.entropy(),
        &[&alpha],
        cfg,
    )?;

    // Simplex samples
    let mut rng = Generator::new(55);
    let samples = dir.sample(&[2_000], &mut rng)?.to_f64_vec()?;
    let mut sums = [0.0f64; 3];
    for row in samples.as_chunks::<3>().0 {
        let row_sum = row[0] + row[1] + row[2];
        assert!((row_sum - 1.0).abs() < 1e-12);
        assert!(row.iter().all(|&v| v >= 0.0));
        for (s, &v) in sums.iter_mut().zip(row) {
            *s += v;
        }
    }
    assert!((sums[0] / 2_000.0 - 0.14).abs() < 0.02);
    assert!((sums[2] / 2_000.0 - 0.56).abs() < 0.02);

    // Rejections: rank < 1, last dim < 2, non-positive
    assert!(matches!(
        Dirichlet::new(Tensor::from_f32(&[1.0], &[], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Dirichlet::new(Tensor::from_f32(&[1.0], &[1], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        Dirichlet::new(Tensor::from_f32(&[1.0, 0.0], &[2], Device::Cpu)?),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn multivariate_normal_cholesky_parity_gradcheck_and_rejections() -> FireResult<()> {
    let loc = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    // SPD cov = [[4.0, 1.2], [1.2, 2.25]]
    // L = [[2.0, 0.0], [0.6, sqrt(2.25 - 0.36) = sqrt(1.89)]]
    let cov =
        Tensor::from_f64(&[4.0, 1.2, 1.2, 2.25], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let mvn = MultivariateNormal::from_covariance_matrix(loc.clone(), cov.clone())?;
    assert_eq!(mvn.batch_shape(), &[] as &[usize]);
    assert_eq!(mvn.event_shape(), &[2]);
    assert!(mvn.has_rsample());

    let l11 = 1.89_f64.sqrt();
    assert_close_f64(
        "scale_tril",
        &mvn.scale_tril().to_f64_vec()?,
        &[2.0, 0.0, 0.6, l11],
        1e-14,
    );
    assert_close_f64(
        "variance",
        &mvn.variance()?.to_f64_vec()?,
        &[4.0, 2.25],
        1e-14,
    );

    let exp_ent = 0.5 * 2.0 * (1.0 + (2.0 * PI).ln()) + 2.0_f64.ln() + l11.ln();
    assert_close_f64("mvn_ent", &mvn.entropy()?.to_f64_vec()?, &[exp_ent], 1e-14);

    let x = Tensor::from_f64(&[2.0, 0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    // diff = [1.0, 1.0]; L^{-1} diff = [0.5, (1.0 - 0.3) / l11]
    let y0 = 0.5;
    let y1 = 0.7 / l11;
    let exp_lp = -0.5 * (2.0 * (2.0 * PI).ln() + y0 * y0 + y1 * y1) - (2.0_f64.ln() + l11.ln());
    assert_close_f64("mvn_lp", &mvn.log_prob(&x)?.to_f64_vec()?, &[exp_lp], 1e-14);

    // Equivalent via from_scale_tril
    let tril = Tensor::from_f64(&[2.0, 0.0, 0.6, l11], &[2, 2], Device::Cpu)?;
    let mvn_tril = MultivariateNormal::from_scale_tril(loc.detach(), tril)?;
    assert_close_f64(
        "tril_vs_cov_lp",
        &mvn_tril.log_prob(&x.detach())?.to_f64_vec()?,
        &[exp_lp],
        1e-14,
    );

    // Full gradcheck wrt loc, scale_tril, x, and SPD covariance_matrix!
    let cfg = GradcheckConfig::default();
    let tril_g =
        Tensor::from_f64(&[2.0, 0.0, 0.6, l11], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| {
            // Keep upper triangle zeroed during perturbation by masking via tril(0)
            let l = ins[1].tril(0)?;
            MultivariateNormal::from_scale_tril(ins[0].clone(), l)?.log_prob(&ins[2])
        },
        &[&loc, &tril_g, &x],
        cfg,
    )?;
    // Symmetrize perturbed matrix inside closure so finite-diff checks symmetric tangent space
    gradcheck(
        |ins| {
            let sym = ins[1]
                .add(&ins[1].transpose(-2, -1)?)?
                .mul(&Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?)?;
            MultivariateNormal::from_covariance_matrix(ins[0].clone(), sym)?.log_prob(&x.detach())
        },
        &[&loc, &cov],
        cfg,
    )?;

    // Reparameterized rsample gradient wrt loc
    let loc_r = Tensor::from_f64(&[1.0, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let mvn_r = MultivariateNormal::from_covariance_matrix(loc_r.clone(), cov.detach())?;
    let mut rng = Generator::new(77);
    let s = mvn_r.rsample(&[3], &mut rng)?;
    assert_eq!(s.dims(), &[3, 2]);
    assert!(s.requires_grad());
    s.sum_dims(&[], false)?.backward()?;
    let gl = loc_r
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?;
    assert_close_f64(
        "mvn_rsample_grad_loc",
        &gl.to_f64_vec()?,
        &[3.0, 3.0],
        1e-12,
    );

    // Reject non-SPD, non-symmetric, non-triangular inputs
    let non_pd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        MultivariateNormal::from_covariance_matrix(loc.detach(), non_pd),
        Err(FireError::InvalidArgument(_))
    ));
    let singular = Tensor::from_f64(&[1.0, 1.0, 1.0, 1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        MultivariateNormal::from_covariance_matrix(loc.detach(), singular),
        Err(FireError::InvalidArgument(_))
    ));
    let asym = Tensor::from_f64(&[2.0, 0.5, 0.0, 2.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        MultivariateNormal::from_covariance_matrix(loc.detach(), asym),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_tril = Tensor::from_f64(&[2.0, 0.1, 0.0, 2.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        MultivariateNormal::from_scale_tril(loc.detach(), bad_tril),
        Err(FireError::InvalidArgument(_))
    ));
    let neg_diag_tril = Tensor::from_f64(&[2.0, 0.0, 0.5, -1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        MultivariateNormal::from_scale_tril(loc.detach(), neg_diag_tril),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn gumbel_softmax_soft_and_straight_through_hard() -> FireResult<()> {
    let logits_s = Tensor::from_f64(&[0.5, 1.2, -0.4, -0.2, 0.3, 0.9], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let logits_h = logits_s.detach().with_requires_grad(true);
    let gumbels = Tensor::from_f64(&[0.1, -0.3, 0.4, 0.8, -0.2, 0.05], &[2, 3], Device::Cpu)?;
    let weights = Tensor::from_f64(&[0.7, -1.1, 0.4, 0.2, 0.9, -0.5], &[2, 3], Device::Cpu)?;

    let y_soft = gumbel_softmax_with_noise(&logits_s, &gumbels, 0.5, false, -1)?;
    let y_hard = gumbel_softmax_with_noise(&logits_h, &gumbels, 0.5, true, -1)?;

    // Soft sums to 1 per row
    assert_close_f64(
        "soft_row_sums",
        &y_soft.sum_dim(-1, false)?.to_f64_vec()?,
        &[1.0, 1.0],
        1e-14,
    );
    // Hard is exact one-hot matching argmax of y_soft
    let hard_vals = y_hard.to_f64_vec()?;
    assert_close_f64(
        "hard_one_hot",
        &hard_vals,
        &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        1e-14,
    );

    // Straight-through gradient must EXACTLY match soft gradient!
    y_soft.mul(&weights)?.sum_dims(&[], false)?.backward()?;
    y_hard.mul(&weights)?.sum_dims(&[], false)?.backward()?;
    let g_soft = logits_s
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?
        .to_f64_vec()?;
    let g_hard = logits_h
        .grad()
        .ok_or_else(|| FireError::BackendError("missing grad".into()))?
        .to_f64_vec()?;
    assert_close_f64("ste_grad_match", &g_hard, &g_soft, 1e-14);

    // Gradcheck soft path
    let cfg = GradcheckConfig::default();
    gradcheck(
        |ins| gumbel_softmax_with_noise(&ins[0], &gumbels, 0.5, false, -1),
        &[&logits_s.detach().with_requires_grad(true)],
        cfg,
    )?;

    // Stochastic wrapper + invalid tau rejection
    let mut rng = Generator::new(321);
    let sampled_hard = gumbel_softmax(&logits_s.detach(), 0.7, true, -1, &mut rng)?;
    assert_close_f64(
        "stochastic_hard_sums",
        &sampled_hard.sum_dim(-1, false)?.to_f64_vec()?,
        &[1.0, 1.0],
        1e-14,
    );
    assert!(matches!(
        gumbel_softmax(&logits_s.detach(), 0.0, false, -1, &mut rng),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        gumbel_softmax(&logits_s.detach(), -1.0, true, -1, &mut rng),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn batched_multivariate_normal_and_f32_parity() -> FireResult<()> {
    // Batched [2, 3] loc broadcasted with shared [3, 3] cov
    let loc = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0, 0.5, 0.0], &[2, 3], Device::Cpu)?;
    let cov = Tensor::from_f32(
        &[2.0, 0.4, 0.0, 0.4, 1.5, 0.2, 0.0, 0.2, 1.0],
        &[3, 3],
        Device::Cpu,
    )?;
    let mvn = MultivariateNormal::from_covariance_matrix(loc, cov)?;
    assert_eq!(mvn.batch_shape(), &[2]);
    assert_eq!(mvn.event_shape(), &[3]);
    assert_eq!(mvn.entropy()?.dims(), &[2]);

    let mut rng = Generator::new(88);
    let samples = mvn.rsample(&[5], &mut rng)?;
    assert_eq!(samples.dims(), &[5, 2, 3]);
    let lp = mvn.log_prob(&samples)?;
    assert_eq!(lp.dims(), &[5, 2]);
    assert!(lp.to_f64_vec()?.iter().all(|v| v.is_finite()));
    Ok(())
}
