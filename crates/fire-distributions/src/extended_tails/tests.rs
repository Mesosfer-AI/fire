use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{Device, FireError, FireResult, Generator};

use super::*;
use crate::continuous::Distribution;

fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else if e.is_infinite() {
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
fn low_rank_mvn_lkj_and_logistic_normal_parity() -> FireResult<()> {
    let mut rng = Generator::new(42);

    // 1. LowRankMultivariateNormal
    let loc = Tensor::from_f64(&[0.5, -0.2, 0.1], &[3], Device::Cpu)?;
    let cov_factor = Tensor::from_f64(&[0.6, -0.4, 0.3], &[3, 1], Device::Cpu)?;
    let cov_diag = Tensor::from_f64(&[0.5, 0.8, 0.6], &[3], Device::Cpu)?;
    let val = Tensor::from_f64(&[0.2, 0.1, -0.3], &[3], Device::Cpu)?;
    let lrmvn = LowRankMultivariateNormal::new(loc, cov_factor, cov_diag)?;
    assert_close(
        "lrmvn_lp",
        &lrmvn.log_prob(&val)?.to_f64_vec()?,
        &[-2.564_851_773_741_763],
        1e-12,
    );
    assert_close(
        "lrmvn_mean",
        &lrmvn.mean()?.to_f64_vec()?,
        &[0.5, -0.2, 0.1],
        1e-12,
    );
    assert_close(
        "lrmvn_var",
        &lrmvn.variance()?.to_f64_vec()?,
        &[0.86, 0.96, 0.69],
        1e-12,
    );
    assert_close(
        "lrmvn_ent",
        &lrmvn.entropy()?.to_f64_vec()?,
        &[3.907_031_725_432_584_6],
        1e-12,
    );
    let s = lrmvn.rsample(&[4], &mut rng)?;
    assert_eq!(s.dims(), &[4, 3]);

    // 2. LKJCholesky (re-exported)
    let lkj = LKJCholesky::new(3, Tensor::from_f64(&[2.0], &[], Device::Cpu)?)?;
    let l_val = Tensor::from_f64(
        &[1.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.36, 0.48, 0.8],
        &[3, 3],
        Device::Cpu,
    )?;
    assert_close(
        "lkj_lp",
        &lkj.log_prob(&l_val)?.to_f64_vec()?,
        &[-1.731_201_094_698_177_5],
        1e-12,
    );
    assert!(LKJCholesky::new(3, Tensor::from_f64(&[0.0], &[], Device::Cpu)?).is_err());

    // 3. LogisticNormal (re-exported)
    let lgn = LogisticNormal::new(
        Tensor::from_f64(&[0.2, -0.3], &[2], Device::Cpu)?,
        Tensor::from_f64(&[0.8, 1.1], &[2], Device::Cpu)?,
    )?;
    let y = Tensor::from_f64(&[0.25, 0.35, 0.4], &[3], Device::Cpu)?;
    assert_close(
        "lgn_lp",
        &lgn.log_prob(&y)?.to_f64_vec()?,
        &[1.344_515_493_945_496],
        1e-12,
    );
    Ok(())
}

#[test]
fn kumaraswamy_inverse_gamma_fisher_snedecor_parity() -> FireResult<()> {
    let mut rng = Generator::new(77);

    // 4. Kumaraswamy
    let kum = Kumaraswamy::new(
        Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
        Tensor::from_f64(&[3.0, 2.5], &[2], Device::Cpu)?,
    )?;
    let x_k = Tensor::from_f64(&[0.4, 0.7], &[2], Device::Cpu)?;
    assert_close(
        "kum_lp",
        &kum.log_prob(&x_k)?.to_f64_vec()?,
        &[0.526_761_963_064_344_5, -0.178_191_518_923_348_95],
        1e-12,
    );
    assert_close(
        "kum_mean",
        &kum.mean()?.to_f64_vec()?,
        &[0.457_142_857_142_857, 0.404_002_071_134_785_3],
        1e-12,
    );
    assert_close(
        "kum_var",
        &kum.variance()?.to_f64_vec()?,
        &[0.041_020_408_163_265_41, 0.048_038_779_495_063_91],
        1e-12,
    );
    assert_close(
        "kum_ent",
        &kum.entropy()?.to_f64_vec()?,
        &[-0.208_426_135_894_721_8, -0.161_631_738_133_394_04],
        1e-12,
    );
    assert_eq!(kum.rsample(&[3], &mut rng)?.dims(), &[3, 2]);

    // 5. InverseGamma
    let ig = InverseGamma::new(
        Tensor::from_f64(&[3.5, 4.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[2.0, 1.5], &[2], Device::Cpu)?,
    )?;
    let x_ig = Tensor::from_f64(&[1.2, 0.8], &[2], Device::Cpu)?;
    assert_close(
        "ig_lp",
        &ig.log_prob(&x_ig)?.to_f64_vec()?,
        &[-1.262_072_142_626_728, -0.929_181_280_224_348_9],
        1e-12,
    );
    assert_close("ig_mean", &ig.mean()?.to_f64_vec()?, &[0.8, 0.5], 1e-12);
    assert_close(
        "ig_var",
        &ig.variance()?.to_f64_vec()?,
        &[0.426_666_666_666_666_7, 0.125],
        1e-12,
    );
    assert_close(
        "ig_ent",
        &ig.entropy()?.to_f64_vec()?,
        &[0.429_915_900_003_425_83, -0.083_363_764_822_781_4],
        1e-12,
    );
    // Mean/variance infinite boundaries for concentration <= 1 and <= 2
    let ig_inf = InverseGamma::new(
        Tensor::from_f64(&[0.8, 1.5], &[2], Device::Cpu)?,
        Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?,
    )?;
    assert_close(
        "ig_inf_mean",
        &ig_inf.mean()?.to_f64_vec()?,
        &[f64::INFINITY, 2.0],
        1e-12,
    );
    assert_close(
        "ig_inf_var",
        &ig_inf.variance()?.to_f64_vec()?,
        &[f64::INFINITY, f64::INFINITY],
        0.0,
    );
    assert!(InverseGamma::new(
        Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[-1.0, 2.0], &[2], Device::Cpu)?,
    )
    .is_err());

    // 6. FisherSnedecor
    let fs = FisherSnedecor::new(
        Tensor::from_f64(&[5.0, 6.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[8.0, 10.0], &[2], Device::Cpu)?,
    )?;
    let x_fs = Tensor::from_f64(&[1.5, 0.85], &[2], Device::Cpu)?;
    assert_close(
        "fs_lp",
        &fs.log_prob(&x_fs)?.to_f64_vec()?,
        &[-1.279_781_825_390_797_8, -0.500_431_586_750_661_7],
        1e-12,
    );
    assert_close(
        "fs_mean",
        &fs.mean()?.to_f64_vec()?,
        &[1.333_333_333_333_333_3, 1.25],
        1e-12,
    );
    assert_close(
        "fs_var",
        &fs.variance()?.to_f64_vec()?,
        &[1.955_555_555_555_555_5, 1.215_277_777_777_777_7],
        1e-12,
    );
    assert!(fs.entropy().is_err());
    assert_eq!(fs.rsample(&[3], &mut rng)?.dims(), &[3, 2]);
    Ok(())
}

#[test]
fn generalized_pareto_cont_bernoulli_and_one_hot_st_parity() -> FireResult<()> {
    let mut rng = Generator::new(99);
    let cfg = GradcheckConfig::default();

    // 7. GeneralizedPareto
    let gp = GeneralizedPareto::new(
        Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[1.5, 2.0], &[2], Device::Cpu)?,
        Tensor::from_f64(&[0.2, -0.1], &[2], Device::Cpu)?,
    )?;
    let x_gp = Tensor::from_f64(&[1.2, 2.5], &[2], Device::Cpu)?;
    assert_close(
        "gp_lp",
        &gp.log_prob(&x_gp)?.to_f64_vec()?,
        &[-1.295_985_221_862_793, -1.394_801_139_831_543],
        1e-6,
    );
    assert_close(
        "gp_mean",
        &gp.mean()?.to_f64_vec()?,
        &[1.875, 2.818_181_818_181_818_3],
        1e-12,
    );
    assert_close(
        "gp_var",
        &gp.variance()?.to_f64_vec()?,
        &[5.859_375, 2.754_820_936_639_118_5],
        1e-12,
    );
    assert_close(
        "gp_ent",
        &gp.entropy()?.to_f64_vec()?,
        &[1.605_465_108_108_164_4, 1.593_147_180_559_945_4],
        1e-12,
    );

    // Exponential limit (concentration == 0)
    let gp0 = GeneralizedPareto::new(
        Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
    )?;
    assert_close(
        "gp0_lp",
        &gp0.log_prob(&Tensor::from_f64(&[1.0], &[1], Device::Cpu)?)?
            .to_f64_vec()?,
        &[-2.0_f64.ln() - 0.5],
        1e-12,
    );

    // 8. ContinuousBernoulli (both standard and Taylor unstable region near 0.5)
    let cb = ContinuousBernoulli::from_probs(Tensor::from_f64(&[0.3, 0.7], &[2], Device::Cpu)?)?;
    let x_cb = Tensor::from_f64(&[0.25, 0.8], &[2], Device::Cpu)?;
    assert_close(
        "cb_lp",
        &cb.log_prob(&x_cb)?.to_f64_vec()?,
        &[0.182_088_341_844_925_5, 0.224_453_234_864_285_7],
        1e-12,
    );
    assert_close(
        "cb_mean",
        &cb.mean()?.to_f64_vec()?,
        &[0.430_222_501_143_828_65, 0.569_777_498_856_171_2],
        1e-12,
    );
    assert_close(
        "cb_var",
        &cb.variance()?.to_f64_vec()?,
        &[0.080_425_152_206_194_28, 0.080_425_152_206_194_5],
        1e-12,
    );
    assert_close(
        "cb_ent",
        &cb.entropy()?.to_f64_vec()?,
        &[-0.029_386_202_232_129_12, -0.029_386_202_232_128_955],
        1e-12,
    );

    let cb_half = ContinuousBernoulli::from_probs(Tensor::from_f64(&[0.5], &[1], Device::Cpu)?)?;
    assert_close(
        "cb_half_mean",
        &cb_half.mean()?.to_f64_vec()?,
        &[0.5],
        1e-12,
    );
    assert_close(
        "cb_half_var",
        &cb_half.variance()?.to_f64_vec()?,
        &[1.0 / 12.0],
        1e-12,
    );
    assert_close(
        "cb_half_ent",
        &cb_half.entropy()?.to_f64_vec()?,
        &[0.0],
        1e-12,
    );

    // Gradcheck on Kumaraswamy log_prob
    let a_g = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let b_g = Tensor::from_f64(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let x_g = Tensor::from_f64(&[0.4], &[1], Device::Cpu)?;
    gradcheck(
        |ins| Kumaraswamy::new(ins[0].clone(), ins[1].clone())?.log_prob(&x_g),
        &[&a_g, &b_g],
        cfg,
    )?;

    // 9. OneHotCategoricalStraightThrough (parity + ST backward gradient)
    let probs = Tensor::from_f64(&[0.2, 0.5, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
    let ohst = OneHotCategoricalStraightThrough::from_probs(probs.clone())?;
    let v_oh = Tensor::from_f64(&[0.0, 1.0, 0.0], &[3], Device::Cpu)?;
    assert_close(
        "ohst_lp",
        &ohst.log_prob(&v_oh)?.to_f64_vec()?,
        &[0.5_f64.ln()],
        1e-12,
    );
    assert_close(
        "ohst_mean",
        &ohst.mean()?.to_f64_vec()?,
        &[0.2, 0.5, 0.3],
        1e-12,
    );
    assert_close(
        "ohst_var",
        &ohst.variance()?.to_f64_vec()?,
        &[0.16, 0.25, 0.21],
        1e-12,
    );
    assert_close(
        "ohst_ent",
        &ohst.entropy()?.to_f64_vec()?,
        &[1.029_653_014_064_573_7],
        1e-12,
    );

    let st_sample = ohst.rsample(&[2], &mut rng)?;
    assert_eq!(st_sample.dims(), &[2, 3]);
    assert!(st_sample.requires_grad());
    let w = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    st_sample.mul(&w)?.sum_dims(&[], false)?.backward()?;
    let g = probs
        .grad()
        .ok_or_else(|| FireError::BackendError("missing straight-through grad".into()))?;
    // Forward normalized probs = p / sum(p), where sum(p) = 1.0, so d(w . (p/sum(p)))/dp_i = w_i - (w . p)
    // summed over 2 samples: 2 * ([1, 2, 3] - (0.2 + 1.0 + 0.9)) = 2 * [-1.1, -0.1, 0.9] = [-2.2, -0.2, 1.8].
    assert_close("ohst_st_grad", &g.to_f64_vec()?, &[-2.2, -0.2, 1.8], 1e-12);
    Ok(())
}

fn gammainc_p_f64(a: f64, x: f64) -> f64 {
    let log_prefix = -x + a * x.ln() - crate::special::lgamma_f64(a);
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        for k in 1..12_000 {
            term *= x / (a + k as f64);
            sum += term;
            if term.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        log_prefix.exp() * sum
    } else {
        const FPMIN: f64 = 1e-30;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..2_000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        1.0 - log_prefix.exp() * h
    }
}

#[test]
fn standard_gamma_grad_matches_finite_difference_gammainc() {
    use crate::continuous::standard_gamma_grad_f64;
    use crate::special::lgamma_f64;

    let cases = [
        // Small a = 0.3 (both x < a + 1 and x >= a + 1)
        (0.3, 0.05),
        (0.3, 0.5),
        (0.3, 2.0),
        // Boundary & medium a = 1.0, 2.0, 2.5 (both regimes)
        (1.0, 1.0),
        (1.0, 2.5),
        (2.0, 3.5),
        (2.5, 1.0),
        (2.5, 3.49),
        (2.5, 3.51),
        (2.5, 8.0),
        // Large a = 20.0 (both regimes)
        (20.0, 15.0),
        (20.0, 25.0),
    ];
    for (a, x) in cases {
        let got = standard_gamma_grad_f64(a, x);
        let h = 1e-6 * a.max(1.0);
        let dp_da = (gammainc_p_f64(a + h, x) - gammainc_p_f64(a - h, x)) / (2.0 * h);
        let pdf = (-x + (a - 1.0) * x.ln() - lgamma_f64(a)).exp();
        let fd = -dp_da / pdf;
        assert!(
            got > 0.0 && (got - fd).abs() < 1e-7,
            "standard_gamma_grad({a}, {x}): got {got:.12}, fd {fd:.12}, diff={}",
            (got - fd).abs()
        );
    }

    // Edge guards
    assert_eq!(standard_gamma_grad_f64(2.0, 0.0), 0.0);
    assert_eq!(standard_gamma_grad_f64(2.0, -1.0), 0.0);
    assert_eq!(standard_gamma_grad_f64(f64::NAN, 1.0), 0.0);
    assert_eq!(standard_gamma_grad_f64(2.0, f64::INFINITY), 0.0);
}

#[test]
fn inverse_gamma_and_fisher_snedecor_rsample_unbiased_gradients() -> FireResult<()> {
    let mut rng = Generator::new(2026);

    // InverseGamma(3.5, 2.0): E[Y] = b / (a - 1) => dE/da = -0.32, dE/db = +0.40
    let ig_a = Tensor::from_f64(&[3.5], &[1], Device::Cpu)?.with_requires_grad(true);
    let ig_b = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let ig = InverseGamma::new(ig_a.clone(), ig_b.clone())?;
    let ig_samples = ig.rsample(&[20_000], &mut rng)?;
    ig_samples.mean_dims(&[], false)?.backward()?;
    let grad_a = ig_a
        .grad()
        .ok_or_else(|| FireError::BackendError("missing InverseGamma grad_a".into()))?
        .to_f64_vec()?[0];
    let grad_b = ig_b
        .grad()
        .ok_or_else(|| FireError::BackendError("missing InverseGamma grad_b".into()))?
        .to_f64_vec()?[0];
    assert!(
        (grad_a - (-0.32)).abs() < 0.025,
        "InverseGamma grad_a={grad_a} expected ~-0.32"
    );
    assert!(
        (grad_b - 0.40).abs() < 0.02,
        "InverseGamma grad_b={grad_b} expected ~0.40"
    );

    // FisherSnedecor(5.0, 10.0): E[F] = d2 / (d2 - 2) => dE/dd1 = 0.0, dE/dd2 = -2/64 = -0.03125
    let fs_d1 = Tensor::from_f64(&[5.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let fs_d2 = Tensor::from_f64(&[10.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let fs = FisherSnedecor::new(fs_d1.clone(), fs_d2.clone())?;
    let fs_samples = fs.rsample(&[20_000], &mut rng)?;
    fs_samples.mean_dims(&[], false)?.backward()?;
    let grad_d1 = fs_d1
        .grad()
        .ok_or_else(|| FireError::BackendError("missing FisherSnedecor grad_df1".into()))?
        .to_f64_vec()?[0];
    let grad_d2 = fs_d2
        .grad()
        .ok_or_else(|| FireError::BackendError("missing FisherSnedecor grad_df2".into()))?
        .to_f64_vec()?[0];
    assert!(
        grad_d1.abs() < 0.015,
        "FisherSnedecor grad_df1={grad_d1} expected ~0.0"
    );
    assert!(
        grad_d2 < 0.0 && (grad_d2 - (-0.03125)).abs() < 0.01,
        "FisherSnedecor grad_df2={grad_d2} expected ~-0.03125"
    );
    Ok(())
}

#[test]
fn tails_boundary_and_backward_safety() -> FireResult<()> {
    // Kumaraswamy::cdf backward when x >= 1 and concentration0 < 1
    let ka = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let kb = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
    let kum = Kumaraswamy::new(ka.clone(), kb.clone())?;
    let x_k = Tensor::from_f64(&[-0.5, 0.0, 1.0, 1.5], &[4], Device::Cpu)?;
    let cdf_k = kum.cdf(&x_k)?;
    assert_close(
        "kum_cdf_edges",
        &cdf_k.to_f64_vec()?,
        &[0.0, 0.0, 1.0, 1.0],
        1e-14,
    );
    cdf_k.sum_dims(&[], false)?.backward()?;
    assert_close(
        "kum_cdf_edge_grad_a",
        &ka.grad()
            .ok_or_else(|| FireError::BackendError("missing kum grad_a".into()))?
            .to_f64_vec()?,
        &[0.0],
        1e-14,
    );
    assert_close(
        "kum_cdf_edge_grad_b",
        &kb.grad()
            .ok_or_else(|| FireError::BackendError("missing kum grad_b".into()))?
            .to_f64_vec()?,
        &[0.0],
        1e-14,
    );

    // Kumaraswamy::icdf out-of-domain -> NaN, exact 0/1 edges, cancellation-free small u
    let ia = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let ib = Tensor::from_f64(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let kum_i = Kumaraswamy::new(ia.clone(), ib.clone())?;
    let u_k = Tensor::from_f64(&[-0.1, 0.0, 1e-12, 1.0, 1.1], &[5], Device::Cpu)?;
    let q_k = kum_i.icdf(&u_k)?;
    let exp_small = (-((1.0 / 3.0) * (-1e-12_f64).ln_1p()).exp_m1()).powf(0.5);
    assert_close(
        "kum_icdf_edges",
        &q_k.to_f64_vec()?,
        &[f64::NAN, 0.0, exp_small, 1.0, f64::NAN],
        1e-14,
    );
    let u_edges = Tensor::from_f64(&[0.0, 0.5, 1.0], &[3], Device::Cpu)?;
    kum_i.icdf(&u_edges)?.sum_dims(&[], false)?.backward()?;
    let g_ia = ia
        .grad()
        .ok_or_else(|| FireError::BackendError("missing kum icdf grad_a".into()))?
        .to_f64_vec()?[0];
    let g_ib = ib
        .grad()
        .ok_or_else(|| FireError::BackendError("missing kum icdf grad_b".into()))?
        .to_f64_vec()?[0];
    assert!(g_ia.is_finite() && g_ib.is_finite());

    // GeneralizedPareto::log_survival_function & cdf out-of-support + NaN
    let gp_loc = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let gp_scale = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let gp_conc = Tensor::from_f64(&[-0.5], &[1], Device::Cpu)?.with_requires_grad(true);
    // Support is [1.0, 1.0 - 2.0 / (-0.5)] = [1.0, 5.0]
    let gp = GeneralizedPareto::new(gp_loc.clone(), gp_scale.clone(), gp_conc.clone())?;
    let x_gp = Tensor::from_f64(&[0.0, 1.0, 5.0, 6.0, f64::NAN], &[5], Device::Cpu)?;
    assert_close(
        "gp_log_sf_edges",
        &gp.log_survival_function(&x_gp)?.to_f64_vec()?,
        &[0.0, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NAN],
        1e-14,
    );
    assert_close(
        "gp_cdf_edges",
        &gp.cdf(&x_gp)?.to_f64_vec()?,
        &[0.0, 0.0, 1.0, 1.0, f64::NAN],
        1e-14,
    );
    let x_out = Tensor::from_f64(&[0.0, 6.0], &[2], Device::Cpu)?;
    gp.cdf(&x_out)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "gp_cdf_out_grad_loc",
        &gp_loc
            .grad()
            .ok_or_else(|| FireError::BackendError("missing gp grad_loc".into()))?
            .to_f64_vec()?,
        &[0.0],
        1e-14,
    );
    assert_close(
        "gp_cdf_out_grad_conc",
        &gp_conc
            .grad()
            .ok_or_else(|| FireError::BackendError("missing gp grad_conc".into()))?
            .to_f64_vec()?,
        &[0.0],
        1e-14,
    );

    // GeneralizedPareto::log_prob preserves NaN when concentration == -1.0
    let gp_m1 = GeneralizedPareto::new(
        Tensor::from_f64(&[0.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[-1.0], &[1], Device::Cpu)?,
    )?;
    assert!(gp_m1
        .log_prob(&Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?)?
        .to_f64_vec()?[0]
        .is_nan());

    // ContinuousBernoulli::cdf extreme out-of-range values -> exact 0/1 & finite grads
    let cb_p = Tensor::from_f64(&[0.3], &[1], Device::Cpu)?.with_requires_grad(true);
    let cb = ContinuousBernoulli::from_probs(cb_p.clone())?;
    let x_cb = Tensor::from_f64(&[-1e4, 0.0, 1.0, 1e4], &[4], Device::Cpu)?;
    let cdf_cb = cb.cdf(&x_cb)?;
    assert_close(
        "cb_cdf_extreme",
        &cdf_cb.to_f64_vec()?,
        &[0.0, 0.0, 1.0, 1.0],
        1e-14,
    );
    cdf_cb.sum_dims(&[], false)?.backward()?;
    assert_close(
        "cb_cdf_extreme_grad",
        &cb_p
            .grad()
            .ok_or_else(|| FireError::BackendError("missing cb grad_p".into()))?
            .to_f64_vec()?,
        &[0.0],
        1e-14,
    );
    Ok(())
}
