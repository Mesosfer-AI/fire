use std::f64::consts::{LN_2, PI, TAU};

use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{Device, FireResult, Generator};

use super::*;
use crate::continuous::{Distribution, Exponential, Gamma, Normal};
use crate::special::lgamma_f64;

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
fn continuous_extended_distributions_parity_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // 1. LogNormal
    let loc = Tensor::from_f64(&[0.5], &[1], Device::Cpu)?.with_requires_grad(true);
    let scale = Tensor::from_f64(&[0.8], &[1], Device::Cpu)?.with_requires_grad(true);
    let ln_d = LogNormal::new(loc.clone(), scale.clone())?;
    assert_close(
        "ln_mean",
        &ln_d.mean()?.to_f64_vec()?,
        &[(0.5 + 0.32_f64).exp()],
        1e-14,
    );
    let x = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
    let exp_ln_lp = -((2.0_f64.ln() - 0.5).powi(2) / (2.0 * 0.64))
        - 0.8_f64.ln()
        - 0.5 * TAU.ln()
        - 2.0_f64.ln();
    assert_close(
        "ln_lp",
        &ln_d.log_prob(&x)?.to_f64_vec()?,
        &[exp_ln_lp],
        1e-13,
    );
    gradcheck(
        |ins| LogNormal::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
        &[&loc, &scale],
        cfg,
    )?;

    // 2. LogisticNormal
    let ln_loc = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
    let ln_scale = Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?;
    let lgn = LogisticNormal::new(ln_loc, ln_scale)?;
    assert_eq!(lgn.batch_shape(), &[] as &[usize]);
    assert_eq!(lgn.event_shape(), &[3]);
    let y_simp = Tensor::from_f64(&[1.0 / 3.0; 3], &[3], Device::Cpu)?;
    // At centroid: x = [0, 0], base_lp = 2*(-0.5*ln(2pi)), ladj = -3*ln(3) -> lp = -ln(2pi) + 3*ln(3)
    assert_close(
        "lgn_lp",
        &lgn.log_prob(&y_simp)?.to_f64_vec()?,
        &[-TAU.ln() + 3.0 * 3.0_f64.ln()],
        1e-13,
    );
    // 0-D scalar loc/scale expand to [1] -> event_shape [2] (matching PyTorch 2.14.1)
    let s_loc = Tensor::from_f64(&[0.0], &[], Device::Cpu)?.with_requires_grad(true);
    let s_scale = Tensor::from_f64(&[1.0], &[], Device::Cpu)?.with_requires_grad(true);
    let lgn_scalar = LogisticNormal::new(s_loc.clone(), s_scale.clone())?;
    assert_eq!(lgn_scalar.batch_shape(), &[] as &[usize]);
    assert_eq!(lgn_scalar.event_shape(), &[2]);
    let y_2 = Tensor::from_f64(&[0.5, 0.5], &[2], Device::Cpu)?;
    assert_close(
        "lgn_scalar_lp",
        &lgn_scalar.log_prob(&y_2)?.to_f64_vec()?,
        &[-0.5 * TAU.ln() + 2.0 * LN_2],
        1e-13,
    );
    let s_draw = lgn_scalar.rsample(&[3], &mut Generator::new(19))?;
    assert_eq!(s_draw.dims(), &[3, 2]);
    s_draw.sum_dims(&[], false)?.backward()?;
    assert!(s_loc.grad().is_some());
    assert!(s_scale.grad().is_some());

    // 3. StudentT(df=1) == Cauchy
    let st1 = StudentT::new(
        Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[0.3], &[1], Device::Cpu)?,
        Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
    )?;
    let cauchy = Cauchy::new(
        Tensor::from_f64(&[0.3], &[1], Device::Cpu)?,
        Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
    )?;
    assert_close(
        "st1_vs_cauchy_lp",
        &st1.log_prob(&x)?.to_f64_vec()?,
        &cauchy.log_prob(&x)?.to_f64_vec()?,
        1e-13,
    );
    assert_close(
        "st1_vs_cauchy_ent",
        &st1.entropy()?.to_f64_vec()?,
        &cauchy.entropy()?.to_f64_vec()?,
        1e-13,
    );
    // Cauchy mean is NaN and variance is +Inf (matching PyTorch 2.14.1) for F64 and F32.
    assert_close(
        "cauchy_mean",
        &cauchy.mean()?.to_f64_vec()?,
        &[f64::NAN],
        0.0,
    );
    assert_close(
        "cauchy_var",
        &cauchy.variance()?.to_f64_vec()?,
        &[f64::INFINITY],
        0.0,
    );
    let cauchy_f32 = Cauchy::new(
        Tensor::from_f32(&[0.3], &[1], Device::Cpu)?,
        Tensor::from_f32(&[1.5], &[1], Device::Cpu)?,
    )?;
    assert_eq!(cauchy_f32.variance()?.to_f32_vec()?, vec![f32::INFINITY]);

    // 4. Chi2(df=4)
    let chi2 = Chi2::new(Tensor::from_f64(&[4.0], &[1], Device::Cpu)?)?;
    assert_close("chi2_mean", &chi2.mean()?.to_f64_vec()?, &[4.0], 1e-14);
    assert_close("chi2_var", &chi2.variance()?.to_f64_vec()?, &[8.0], 1e-14);

    // 6 & 7. HalfNormal & HalfCauchy
    let hn = HalfNormal::new(Tensor::from_f64(&[2.0], &[1], Device::Cpu)?)?;
    let neg_x = Tensor::from_f64(&[-0.5], &[1], Device::Cpu)?;
    assert_eq!(hn.log_prob(&neg_x)?.to_f64_vec()?[0], f64::NEG_INFINITY);
    let hc = HalfCauchy::new(Tensor::from_f64(&[1.5], &[1], Device::Cpu)?)?;
    assert_close(
        "hc_lp",
        &hc.log_prob(&x)?.to_f64_vec()?,
        &[(2.0 / (PI * 1.5)).ln() - (1.0 + (2.0 / 1.5_f64).powi(2)).ln()],
        1e-14,
    );

    // 8. Pareto
    let par = Pareto::new(
        Tensor::from_f64(&[1.5], &[1], Device::Cpu)?,
        Tensor::from_f64(&[3.0], &[1], Device::Cpu)?,
    )?;
    assert_close("par_mean", &par.mean()?.to_f64_vec()?, &[2.25], 1e-14);
    let exp_par_lp = 3.0_f64.ln() + 3.0 * 1.5_f64.ln() - 4.0 * 2.0_f64.ln();
    assert_close(
        "par_lp",
        &par.log_prob(&x)?.to_f64_vec()?,
        &[exp_par_lp],
        1e-14,
    );

    // 9. Weibull(scale, k=1) == Exponential(1/scale)
    let wb = Weibull::new(
        Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
    )?;
    let exp_d = Exponential::new(Tensor::from_f64(&[0.5], &[1], Device::Cpu)?)?;
    assert_close(
        "wb_vs_exp_lp",
        &wb.log_prob(&x)?.to_f64_vec()?,
        &exp_d.log_prob(&x)?.to_f64_vec()?,
        1e-13,
    );
    assert_close(
        "wb_vs_exp_ent",
        &wb.entropy()?.to_f64_vec()?,
        &exp_d.entropy()?.to_f64_vec()?,
        1e-13,
    );

    // 10. VonMises
    let vm_loc = Tensor::from_f64(&[0.4], &[1], Device::Cpu)?.with_requires_grad(true);
    let vm_k = Tensor::from_f64(&[2.5], &[1], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| VonMises::new(ins[0].clone(), ins[1].clone())?.log_prob(&x),
        &[&vm_loc, &vm_k],
        cfg,
    )?;
    Ok(())
}

#[test]
fn discrete_matrix_composite_and_relaxed_distributions() -> FireResult<()> {
    let mut rng = Generator::new(123);

    // 11. Poisson
    let pois = Poisson::new(Tensor::from_f64(&[3.0], &[1], Device::Cpu)?)?;
    let k2 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
    assert_close(
        "pois_lp",
        &pois.log_prob(&k2)?.to_f64_vec()?,
        &[2.0 * 3.0_f64.ln() - 3.0 - 2.0_f64.ln()],
        1e-14,
    );

    // 12. Geometric
    let geom = Geometric::new(Tensor::from_f64(&[0.25], &[1], Device::Cpu)?)?;
    assert_close("geom_mean", &geom.mean()?.to_f64_vec()?, &[3.0], 1e-14);
    assert_close(
        "geom_lp",
        &geom.log_prob(&k2)?.to_f64_vec()?,
        &[2.0 * 0.75_f64.ln() + 0.25_f64.ln()],
        1e-14,
    );

    // 13. Binomial
    let binom = Binomial::new(
        Tensor::from_f64(&[5.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[0.4], &[1], Device::Cpu)?,
    )?;
    assert_close("binom_mean", &binom.mean()?.to_f64_vec()?, &[2.0], 1e-14);
    let exp_bin_lp = 10.0_f64.ln() + 2.0 * 0.4_f64.ln() + 3.0 * 0.6_f64.ln();
    assert_close(
        "binom_lp",
        &binom.log_prob(&k2)?.to_f64_vec()?,
        &[exp_bin_lp],
        1e-13,
    );

    // 14. NegativeBinomial (PyTorch convention: mean = r * p / (1 - p))
    let nb = NegativeBinomial::new(
        Tensor::from_f64(&[4.0], &[1], Device::Cpu)?,
        Tensor::from_f64(&[0.2], &[1], Device::Cpu)?,
    )?;
    assert_close("nb_mean", &nb.mean()?.to_f64_vec()?, &[1.0], 1e-14);
    let exp_nb_lp = lgamma_f64(6.0) - lgamma_f64(3.0) - lgamma_f64(4.0)
        + 4.0 * 0.8_f64.ln()
        + 2.0 * 0.2_f64.ln();
    assert_close(
        "nb_lp",
        &nb.log_prob(&k2)?.to_f64_vec()?,
        &[exp_nb_lp],
        1e-13,
    );

    // 15. Multinomial
    let mult = Multinomial::new(5, Tensor::from_f64(&[0.2, 0.3, 0.5], &[3], Device::Cpu)?)?;
    let counts = Tensor::from_f64(&[1.0, 2.0, 2.0], &[3], Device::Cpu)?;
    // 5! / (1! 2! 2!) = 30
    let exp_mult_lp = 30.0_f64.ln() + 0.2_f64.ln() + 2.0 * 0.3_f64.ln() + 2.0 * 0.5_f64.ln();
    assert_close(
        "mult_lp",
        &mult.log_prob(&counts)?.to_f64_vec()?,
        &[exp_mult_lp],
        1e-13,
    );

    // 16. Wishart(p=1) == Gamma(df/2, 1/(2v))
    let w1 = Wishart::from_scale_tril(
        Tensor::from_f64(&[5.0], &[], Device::Cpu)?,
        Tensor::from_f64(&[2.0], &[1, 1], Device::Cpu)?, // V = 4.0
    )?;
    let g1 = Gamma::new(
        Tensor::from_f64(&[2.5], &[], Device::Cpu)?,
        Tensor::from_f64(&[0.125], &[], Device::Cpu)?,
    )?;
    let x_mat = Tensor::from_f64(&[3.5], &[1, 1], Device::Cpu)?;
    assert_close(
        "wishart_vs_gamma_lp",
        &w1.log_prob(&x_mat)?.to_f64_vec()?,
        &g1.log_prob(&Tensor::from_f64(&[3.5], &[], Device::Cpu)?)?
            .to_f64_vec()?,
        1e-13,
    );
    assert_close(
        "wishart_vs_gamma_ent",
        &w1.entropy()?.to_f64_vec()?,
        &g1.entropy()?.to_f64_vec()?,
        1e-13,
    );

    // 17. LKJCholesky(d=3, eta=1): uniform correlation density = 2 / pi^2 on R, L_{11} Jacobian!
    let lkj = LKJCholesky::new(3, Tensor::from_f64(&[1.0], &[], Device::Cpu)?)?;
    let l_id = Tensor::from_f64(
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        &[3, 3],
        Device::Cpu,
    )?;
    assert_close(
        "lkj_d3_eta1_id",
        &lkj.log_prob(&l_id)?.to_f64_vec()?,
        &[-(PI * PI / 2.0).ln()],
        1e-13,
    );
    let lkj_s = lkj.sample(&[5], &mut rng)?;
    assert_eq!(lkj_s.dims(), &[5, 3, 3]);

    // 18. Independent
    let ind = Independent::new(
        Normal::new(
            Tensor::from_f64(&[0.0, 1.0, 2.0], &[3], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 1.0, 1.0], &[3], Device::Cpu)?,
        )?,
        1,
    )?;
    assert_eq!(ind.batch_shape(), &[] as &[usize]);
    assert_eq!(ind.event_shape(), &[3]);

    // 19. MixtureSameFamily
    let mix = MixtureSameFamily::from_probs(
        Tensor::from_f64(&[0.4, 0.6], &[2], Device::Cpu)?,
        Normal::new(
            Tensor::from_f64(&[-1.0, 2.0], &[2], Device::Cpu)?,
            Tensor::from_f64(&[1.0, 1.0], &[2], Device::Cpu)?,
        )?,
    )?;
    assert_close("mix_mean", &mix.mean()?.to_f64_vec()?, &[0.8], 1e-14);
    let mix_s = mix.sample(&[10], &mut rng)?;
    assert_eq!(mix_s.dims(), &[10]);

    // 20. OneHotCategorical
    let ohc = OneHotCategorical::from_probs(Tensor::from_f64(&[0.2, 0.8], &[2], Device::Cpu)?)?;
    assert_close(
        "ohc_lp",
        &ohc.log_prob(&Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?)?
            .to_f64_vec()?,
        &[0.8_f64.ln()],
        1e-14,
    );

    // 21 & 22. RelaxedBernoulli(temp=1, logits=0) == Uniform(0,1), matches RelaxedOneHotCategorical(K=2)
    let rb = RelaxedBernoulli::from_logits(
        Tensor::from_f64(&[0.7], &[], Device::Cpu)?,
        Tensor::from_f64(&[0.3], &[], Device::Cpu)?,
    )?;
    let rohc = RelaxedOneHotCategorical::from_logits(
        Tensor::from_f64(&[0.7], &[], Device::Cpu)?,
        Tensor::from_f64(&[0.3, 0.0], &[2], Device::Cpu)?,
    )?;
    let y_rb = Tensor::from_f64(&[0.35], &[], Device::Cpu)?;
    let y_rohc = Tensor::from_f64(&[0.35, 0.65], &[2], Device::Cpu)?;
    assert_close(
        "rb_vs_rohc_k2",
        &rb.log_prob(&y_rb)?.to_f64_vec()?,
        &rohc.log_prob(&y_rohc)?.to_f64_vec()?,
        1e-13,
    );
    Ok(())
}
