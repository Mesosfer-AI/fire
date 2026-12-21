use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::*;
use crate::continuous::{Distribution, Normal};
use crate::discrete_mv::MultivariateNormal;
use crate::special::scalar_like;

fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
            (g - e).abs()
        );
    }
}

#[test]
fn constraints_check_all_variants() -> FireResult<()> {
    let x = Tensor::from_f64(&[-1.0, 0.0, 0.5, 1.0, 2.5, f64::NAN], &[6], Device::Cpu)?;
    assert_eq!(
        Constraint::Real.check(&x)?.to_bool_vec()?,
        vec![true, true, true, true, true, false]
    );
    assert_eq!(
        Constraint::Positive.check(&x)?.to_bool_vec()?,
        vec![false, false, true, true, true, false]
    );
    assert_eq!(
        Constraint::GreaterThan(0.5).check(&x)?.to_bool_vec()?,
        vec![false, false, false, true, true, false]
    );
    assert_eq!(
        Constraint::GreaterThanEq(0.5).check(&x)?.to_bool_vec()?,
        vec![false, false, true, true, true, false]
    );
    assert_eq!(
        Constraint::LessThan(1.0).check(&x)?.to_bool_vec()?,
        vec![true, true, true, false, false, false]
    );
    assert_eq!(
        Constraint::UnitInterval.check(&x)?.to_bool_vec()?,
        vec![false, true, true, true, false, false]
    );
    assert_eq!(
        Constraint::Interval(-1.0, 0.5).check(&x)?.to_bool_vec()?,
        vec![true, true, true, false, false, false]
    );
    assert_eq!(
        Constraint::Boolean.check(&x)?.to_bool_vec()?,
        vec![false, true, false, true, false, false]
    );
    assert_eq!(
        Constraint::NonNegativeInteger.check(&x)?.to_bool_vec()?,
        vec![false, true, false, true, false, false]
    );
    assert_eq!(
        Constraint::IntegerInterval(-1, 1)
            .check(&x)?
            .to_bool_vec()?,
        vec![true, true, false, true, false, false]
    );

    let simp = Tensor::from_f64(&[0.2, 0.3, 0.5, -0.1, 0.6, 0.5], &[2, 3], Device::Cpu)?;
    assert_eq!(
        Constraint::Simplex.check(&simp)?.to_bool_vec()?,
        vec![true, false]
    );

    let chol = Tensor::from_f64(
        &[
            1.0, 0.0, 0.5, 2.0, // valid LowerCholesky
            1.0, 0.1, 0.5, 2.0, // upper non-zero
            1.0, 0.0, 0.5, -2.0, // negative diag
        ],
        &[3, 2, 2],
        Device::Cpu,
    )?;
    assert_eq!(
        Constraint::LowerCholesky.check(&chol)?.to_bool_vec()?,
        vec![true, false, false]
    );

    let spd = Tensor::from_f64(
        &[
            2.0, 0.5, 0.5, 2.0, // SPD
            1.0, 2.0, 2.0, 1.0, // indefinite
            2.0, 0.5, 0.0, 2.0, // asymmetric
        ],
        &[3, 2, 2],
        Device::Cpu,
    )?;
    assert_eq!(
        Constraint::PositiveDefinite.check(&spd)?.to_bool_vec()?,
        vec![true, false, false]
    );
    Ok(())
}

#[test]
fn all_bijective_transforms_roundtrip_ladj_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let x = Tensor::from_f64(&[-0.7, 0.2, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);

    // Exp, Sigmoid, Tanh, Softplus
    let unary: Vec<AnyTransform> = vec![
        ExpTransform.into(),
        SigmoidTransform.into(),
        TanhTransform.into(),
        SoftplusTransform.into(),
    ];
    for t in &unary {
        let y = t.call(&x)?;
        let x_rec = t.inv(&y)?;
        assert_close("roundtrip", &x_rec.to_f64_vec()?, &x.to_f64_vec()?, 1e-12);
        // Verify log_abs_det_jacobian against finite-difference derivative of call(x).
        let ladj = t.log_abs_det_jacobian(&x, &y)?.to_f64_vec()?;
        let eps = 1e-6;
        let xv = x.to_f64_vec()?;
        let xp = Tensor::from_f64(&[xv[0] + eps, xv[1] + eps, xv[2] + eps], &[3], Device::Cpu)?;
        let xm = Tensor::from_f64(&[xv[0] - eps, xv[1] - eps, xv[2] - eps], &[3], Device::Cpu)?;
        let yp = t.call(&xp)?.to_f64_vec()?;
        let ym = t.call(&xm)?.to_f64_vec()?;
        let fd_ladj: Vec<f64> = yp
            .iter()
            .zip(&ym)
            .map(|(&a, &b)| ((a - b) / (2.0 * eps)).abs().ln())
            .collect();
        assert_close("ladj_fd", &ladj, &fd_ladj, 1e-7);
        gradcheck(|ins| t.call(&ins[0]), &[&x], cfg)?;
        gradcheck(
            |ins| {
                let yy = t.call(&ins[0])?;
                t.log_abs_det_jacobian(&ins[0], &yy)
            },
            &[&x],
            cfg,
        )?;
    }

    // PowerTransform
    let xp = Tensor::from_f64(&[0.5, 1.5, 2.5], &[3], Device::Cpu)?.with_requires_grad(true);
    let p = Tensor::from_f64(&[2.5], &[], Device::Cpu)?;
    let pt = PowerTransform::new(p)?;
    let yp = pt.call(&xp)?;
    assert_close(
        "power_rt",
        &pt.inv(&yp)?.to_f64_vec()?,
        &xp.to_f64_vec()?,
        1e-12,
    );
    gradcheck(|ins| pt.call(&ins[0]), &[&xp], cfg)?;

    // StickBreakingTransform roundtrip + exact analytical ladj at origin (-3 ln 3) + gradcheck
    let sb = StickBreakingTransform;
    let x0 = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
    let y0 = sb.call(&x0)?;
    assert_close("sb_centroid", &y0.to_f64_vec()?, &[1.0 / 3.0; 3], 1e-14);
    assert_close(
        "sb_ladj_origin",
        &sb.log_abs_det_jacobian(&x0, &y0)?.to_f64_vec()?,
        &[-3.0 * 3.0_f64.ln()],
        1e-14,
    );
    let xs = Tensor::from_f64(&[-0.4, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
    let ys = sb.call(&xs)?;
    assert_close(
        "sb_rt",
        &sb.inv(&ys)?.to_f64_vec()?,
        &xs.to_f64_vec()?,
        1e-12,
    );
    gradcheck(|ins| sb.call(&ins[0]), &[&xs], cfg)?;
    gradcheck(
        |ins| {
            let yy = sb.call(&ins[0])?;
            sb.log_abs_det_jacobian(&ins[0], &yy)
        },
        &[&xs],
        cfg,
    )?;

    // LowerCholeskyTransform
    let lc = LowerCholeskyTransform;
    let xm =
        Tensor::from_f64(&[0.3, 0.0, -0.5, 0.7], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let ym = lc.call(&xm)?;
    assert_close(
        "lc_val",
        &ym.to_f64_vec()?,
        &[0.3_f64.exp(), 0.0, -0.5, 0.7_f64.exp()],
        1e-14,
    );
    assert_close(
        "lc_rt",
        &lc.inv(&ym)?.to_f64_vec()?,
        &xm.to_f64_vec()?,
        1e-12,
    );
    assert_close(
        "lc_ladj",
        &lc.log_abs_det_jacobian(&xm, &ym)?.to_f64_vec()?,
        &[1.0],
        1e-14,
    );
    gradcheck(|ins| lc.call(&ins[0].tril(0)?), &[&xm], cfg)?;

    // biject_to Interval + GreaterThan with F32 inputs
    let bij_int = biject_to(&Constraint::Interval(-2.0, 5.0))?;
    let x32 = Tensor::from_f32(&[-1.0, 0.0, 2.0], &[3], Device::Cpu)?;
    let y32 = bij_int.call(&x32)?;
    assert!(Constraint::Interval(-2.0, 5.0).check(&y32)?.all()?);
    let x32_rec = bij_int.inv(&y32)?;
    for (&a, &b) in x32_rec.to_f32_vec()?.iter().zip(&x32.to_f32_vec()?) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }

    // TransformedDistribution (LogNormal via Normal + ExpTransform) gradcheck on log_prob & rsample
    let loc = Tensor::from_f64(&[0.2, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let scale = Tensor::from_f64(&[0.8, 1.3], &[2], Device::Cpu)?.with_requires_grad(true);
    let y_pos = Tensor::from_f64(&[1.5, 0.7], &[2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |ins| {
            let td = TransformedDistribution::new(
                Normal::new(ins[0].clone(), ins[1].clone())?,
                vec![ExpTransform.into()],
            )?;
            td.log_prob(&ins[2])
        },
        &[&loc, &scale, &y_pos],
        cfg,
    )?;
    let mut rng = Generator::new(42);
    let td_rs = TransformedDistribution::new(
        Normal::new(loc.clone(), scale.clone())?,
        vec![ExpTransform.into()],
    )?;
    let s = td_rs.rsample(&[4], &mut rng)?;
    assert_eq!(s.dims(), &[4, 2]);
    assert!(s.requires_grad());
    Ok(())
}

#[test]
fn transformed_distribution_broadcast_draws_independent_samples() -> FireResult<()> {
    let mut rng = Generator::new(2026);

    // 1. Single-axis broadcast: base_batch=[1], transform param_batch=[3] -> [2, 3]
    let loc1 = Tensor::from_f64(&[0.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let scale1 = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let aff3 = AffineTransform::new(
        Tensor::zeros(&[3], DType::F64, Device::Cpu)?,
        Tensor::ones(&[3], DType::F64, Device::Cpu)?,
        0,
    )?;
    let td1 = TransformedDistribution::new(
        Normal::new(loc1.clone(), scale1.clone())?,
        vec![aff3.into()],
    )?;
    assert_eq!(td1.batch_shape(), &[3]);
    assert_eq!(td1.event_shape(), &[] as &[usize]);

    let s1 = td1.sample(&[2], &mut rng)?;
    assert_eq!(s1.dims(), &[2, 3]);
    let v1 = s1.to_f64_vec()?;
    for row in 0..2 {
        let a = v1[row * 3];
        let b = v1[row * 3 + 1];
        let c = v1[row * 3 + 2];
        assert_ne!(a, b, "row {row} col 0 == col 1 (broadcast duplicated draw)");
        assert_ne!(b, c, "row {row} col 1 == col 2 (broadcast duplicated draw)");
        assert_ne!(a, c, "row {row} col 0 == col 2 (broadcast duplicated draw)");
    }
    assert_ne!(v1[0], v1[3]);

    // Verify rsample also draws distinct samples across columns and preserves autograd.
    let rs1 = td1.rsample(&[2], &mut rng)?;
    assert_eq!(rs1.dims(), &[2, 3]);
    assert!(rs1.requires_grad());
    let rv1 = rs1.to_f64_vec()?;
    assert_ne!(rv1[0], rv1[1]);
    assert_ne!(rv1[1], rv1[2]);
    rs1.sum_dims(&[], false)?.backward()?;
    let g_loc = loc1
        .grad()
        .ok_or_else(|| FireError::BackendError("missing loc grad".into()))?
        .to_f64_vec()?;
    assert_close("td1 rsample loc grad", &g_loc, &[6.0], 1e-12);

    // 2. Multi-axis broadcast + reinterpreted_batch_ndims > 0 (StickBreakingTransform):
    // base_batch=[2, 1, 3], transform=[4, 1, 5, 3] (event_dim=1) -> batch=[4, 2, 5], event=[4]
    let base_sb = Normal::new(
        Tensor::zeros(&[2, 1, 3], DType::F64, Device::Cpu)?,
        Tensor::ones(&[2, 1, 3], DType::F64, Device::Cpu)?,
    )?;
    let aff_sb = AffineTransform::new(
        Tensor::zeros(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
        Tensor::ones(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
        1,
    )?;
    let td_sb =
        TransformedDistribution::new(base_sb, vec![aff_sb.into(), StickBreakingTransform.into()])?;
    assert_eq!(td_sb.batch_shape(), &[4, 2, 5]);
    assert_eq!(td_sb.event_shape(), &[4]);
    let s_sb = td_sb.sample(&[2], &mut rng)?;
    assert_eq!(s_sb.dims(), &[2, 4, 2, 5, 4]);
    let v_sb = s_sb.to_f64_vec()?;
    // Strides for [2, 4, 2, 5, 4]: [160, 40, 20, 4, 1]
    assert_ne!(v_sb[0], v_sb[40], "axis 1 (size 4) must draw independently");
    assert_ne!(v_sb[0], v_sb[4], "axis 3 (size 5) must draw independently");

    // 3. Multi-axis broadcast with base_dist event_dim > 0 (MultivariateNormal):
    // base_batch=[2, 1], base_event=[3], transform=[4, 1, 5, 3] -> batch=[4, 2, 5], event=[3]
    let eye3 = Tensor::from_f64(
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        &[3, 3],
        Device::Cpu,
    )?;
    let mvn = MultivariateNormal::from_scale_tril(
        Tensor::zeros(&[2, 1, 3], DType::F64, Device::Cpu)?,
        eye3,
    )?;
    let aff_mvn = AffineTransform::new(
        Tensor::zeros(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
        Tensor::ones(&[4, 1, 5, 3], DType::F64, Device::Cpu)?,
        1,
    )?;
    let td_mvn = TransformedDistribution::new(mvn, vec![aff_mvn.into()])?;
    assert_eq!(td_mvn.batch_shape(), &[4, 2, 5]);
    assert_eq!(td_mvn.event_shape(), &[3]);
    let s_mvn = td_mvn.rsample(&[2], &mut rng)?;
    assert_eq!(s_mvn.dims(), &[2, 4, 2, 5, 3]);
    let v_mvn = s_mvn.to_f64_vec()?;
    // Strides for [2, 4, 2, 5, 3]: [120, 30, 15, 3, 1]
    assert_ne!(
        v_mvn[0], v_mvn[30],
        "mvn axis 1 (size 4) must draw independently"
    );
    assert_ne!(
        v_mvn[0], v_mvn[3],
        "mvn axis 3 (size 5) must draw independently"
    );
    Ok(())
}

#[test]
fn positive_definite_transform_and_transform_to_parity() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // PyTorch 2.14.1: transform_to(positive_definite) -> PositiveDefiniteTransform,
    // while biject_to(positive_definite) errors (non-bijective).
    let pd = transform_to(&Constraint::PositiveDefinite)?;
    assert!(!pd.bijective());
    assert_eq!(pd.domain_event_dim(), 2);
    assert_eq!(pd.codomain_event_dim(), 2);
    assert!(biject_to(&Constraint::PositiveDefinite).is_err());

    let xm =
        Tensor::from_f64(&[0.3, 0.2, -0.5, 0.7], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let y = pd.call(&xm)?;
    assert!(Constraint::PositiveDefinite.check(&y)?.all()?);
    let expected_y = [
        0.6_f64.exp(),
        -0.5 * 0.3_f64.exp(),
        -0.5 * 0.3_f64.exp(),
        0.25 + 1.4_f64.exp(),
    ];
    assert_close("pd_call", &y.to_f64_vec()?, &expected_y, 1e-13);

    let x_rec = pd.inv(&y)?;
    assert_close(
        "pd_inv",
        &x_rec.to_f64_vec()?,
        &[0.3, 0.0, -0.5, 0.7],
        1e-12,
    );
    let y_rec = pd.call(&x_rec)?;
    assert_close("pd_roundtrip", &y_rec.to_f64_vec()?, &expected_y, 1e-12);
    assert!(pd.log_abs_det_jacobian(&xm, &y).is_err());

    // Differentiability check on call (unconstrained) and inv (symmetrized SPD batch).
    gradcheck(|ins| pd.call(&ins[0]), &[&xm], cfg)?;
    let spd_batch = Tensor::from_f64(
        &[2.0, 0.4, 0.4, 1.5, 3.0, -0.6, -0.6, 2.5],
        &[2, 2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |ins| {
            let half = scalar_like(0.5, &ins[0])?;
            let sym = ins[0].add(&ins[0].transpose(-2, -1)?)?.mul(&half)?;
            pd.inv(&sym)
        },
        &[&spd_batch],
        cfg,
    )?;
    Ok(())
}
