use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::grad_ext;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::ops::gradgradcheck::{gradgradcheck, GradgradcheckConfig};
use crate::ops::scalar_const_f64_like;
use crate::tensor::Tensor;

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        expected.len()
    );
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a:.12e}, expected {b:.12e}, diff={:.12e}, tol={tol:.3e}",
            (a - b).abs()
        );
    }
}

#[test]
fn addcmul_addcdiv_broadcast_gradcheck_and_second_order() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let inp = Tensor::from_f64(&[0.5, -1.0, 2.0, 0.2, 1.3, -0.7], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let t1 = Tensor::from_f64(&[1.2, -0.4, 0.9], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    let t2 = Tensor::from_f64(&[1.5, -2.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);

    gradcheck(
        |xs| xs[0].addcmul(&xs[1], &xs[2], 0.75),
        &[&inp, &t1, &t2],
        cfg,
    )?;
    gradcheck(
        |xs| xs[0].addcdiv(&xs[1], &xs[2], -0.5),
        &[&inp, &t1, &t2],
        cfg,
    )?;

    // Second-order (`create_graph = true`) verification on addcmul:
    // f(x, t1, t2) = sum(x + 1.4 * t1 * t2) => g1_t1 = 1.4 * t2, g1_t2 = 1.4 * t1
    // => d/dt1 sum(g1_t1^2 + g1_t2^2) = 2 * 1.4^2 * t1.
    let x = Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
    let a = Tensor::from_f64(&[0.5, -0.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[-0.2, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
    let y = x.addcmul(&a, &b, 1.4)?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        &[y],
        &[x.clone(), a.clone(), b.clone()],
        None,
        false,
        true,
        false,
    )?;
    let g1_a = g1[1]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing g1_a".into()))?;
    let g1_b = g1[2]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing g1_b".into()))?;
    let sq = g1_a
        .mul(g1_a)?
        .sum_dims(&[], false)?
        .add(&g1_b.mul(g1_b)?.sum_dims(&[], false)?)?;
    let g2 = grad_ext(&[sq], &[a.clone(), b.clone()], None, false, false, false)?;
    let g2_a = g2[0]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing g2_a".into()))?;
    let g2_b = g2[1]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing g2_b".into()))?;
    let k = 2.0 * 1.4 * 1.4;
    assert_close_f64(
        "addcmul.g2_a",
        &g2_a.to_f64_vec()?,
        &[0.5 * k, -0.4 * k, 0.8 * k],
        1e-11,
    );
    assert_close_f64(
        "addcmul.g2_b",
        &g2_b.to_f64_vec()?,
        &[-0.2 * k, 0.9 * k, 0.3 * k],
        1e-11,
    );
    Ok(())
}

#[test]
fn addmv_addbmm_beta0_nan_guard_and_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let inp1 = Tensor::from_f64(&[0.5, -1.2, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    let mat = Tensor::from_f64(
        &[
            1.0, -0.5, 0.2, 0.7, -0.3, 1.4, 0.6, -0.9, 0.4, 0.8, -1.1, 0.5,
        ],
        &[3, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let vec = Tensor::from_f64(&[0.3, -0.8, 1.2, 0.5], &[4], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| xs[0].addmv(&xs[1], &xs[2], 0.6, 1.4),
        &[&inp1, &mat, &vec],
        cfg,
    )?;

    let nan_v =
        Tensor::full_with_dtype(&[3], f64::NAN, DType::F64, Device::Cpu)?.with_requires_grad(true);
    let y_mv = nan_v.addmv(&mat, &vec, 0.0, 1.25)?;
    assert!(y_mv.to_f64_vec()?.iter().all(|v| v.is_finite()));
    let g_mv = grad_ext(
        &[y_mv.sum_dims(&[], false)?],
        &[nan_v.clone(), mat.clone(), vec.clone()],
        None,
        false,
        false,
        false,
    )?;
    assert_close_f64(
        "addmv.beta0.g_in",
        &g_mv[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing addmv g_in".into()))?
            .to_f64_vec()?,
        &[0.0; 3],
        0.0,
    );

    let inp2 = Tensor::from_f64(&[0.4, -0.6, 0.9, -0.2, 0.5, 0.1], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let b1 = Tensor::from_f64(
        &(0..16).map(|i| (i as f64) * 0.17 - 1.1).collect::<Vec<_>>(),
        &[2, 2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let b2 = Tensor::from_f64(
        &(0..24).map(|i| (i as f64) * 0.13 - 0.9).collect::<Vec<_>>(),
        &[2, 4, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| xs[0].addbmm(&xs[1], &xs[2], 0.8, 0.5),
        &[&inp2, &b1, &b2],
        cfg,
    )?;

    let nan_m = Tensor::full_with_dtype(&[2, 3], f64::NAN, DType::F64, Device::Cpu)?
        .with_requires_grad(true);
    let y_bmm = nan_m.addbmm(&b1, &b2, 0.0, 1.0)?;
    assert!(y_bmm.to_f64_vec()?.iter().all(|v| v.is_finite()));
    let g_bmm = grad_ext(
        &[y_bmm.sum_dims(&[], false)?],
        &[nan_m],
        None,
        false,
        false,
        false,
    )?;
    assert_close_f64(
        "addbmm.beta0.g_in",
        &g_bmm[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing addbmm g_in".into()))?
            .to_f64_vec()?,
        &[0.0; 6],
        0.0,
    );
    Ok(())
}

#[test]
fn cross_real_complex_combinations_gradient_histogramdd() -> FireResult<()> {
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&[1.2, -0.7, 0.5, -0.4, 1.6, 0.9], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let b = Tensor::from_f64(&[0.8, 1.1, -0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|xs| xs[0].linalg_cross(&xs[1], Some(-1)), &[&a, &b], cfg)?;

    let bad = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
    assert!(matches!(
        bad.linalg_cross(&bad, Some(-1)),
        Err(FireError::ShapeMismatch(_))
    ));

    // Complex cross product Wirtinger check: a = (1, 0, 0), b = (0, i, 0), c = (0, 0, i).
    let ca = Tensor::from_c128(&[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)], &[3], Device::Cpu)?
        .with_requires_grad(true);
    let cb = Tensor::from_c128(&[(0.0, 0.0), (0.0, 1.0), (0.0, 0.0)], &[3], Device::Cpu)?
        .with_requires_grad(true);
    let cc = ca.linalg_cross(&cb, None)?;
    let loss = cc.imag()?.narrow(0, 2, 1)?.squeeze_dim(0)?;
    let cg = grad_ext(&[loss], &[ca, cb], None, false, false, false)?;
    let ga_v = cg[0]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing complex cross ga".into()))?
        .to_c128_vec()?;
    let gb_v = cg[1]
        .as_ref()
        .ok_or_else(|| FireError::BackendError("missing complex cross gb".into()))?
        .to_c128_vec()?;
    assert!((ga_v[0].0 - 1.0).abs() < 1e-12 && ga_v[0].1.abs() < 1e-12);
    assert!(gb_v[1].0.abs() < 1e-12 && (gb_v[1].1 - 1.0).abs() < 1e-12);

    // Combinations
    let v4 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
    let c_no = v4.combinations(2, false)?;
    assert_eq!(c_no.dims(), &[6, 2]);
    assert_close_f64(
        "combinations.no_rep",
        &c_no.to_f64_vec()?,
        &[1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 3.0, 2.0, 4.0, 3.0, 4.0],
        1e-12,
    );
    let v3 = Tensor::from_f64(&[1.5, 2.5, 4.0], &[3], Device::Cpu)?;
    let c_rep = v3.combinations(2, true)?;
    assert_eq!(c_rep.dims(), &[6, 2]);
    assert_close_f64(
        "combinations.with_rep",
        &c_rep.to_f64_vec()?,
        &[1.5, 1.5, 1.5, 2.5, 1.5, 4.0, 2.5, 2.5, 2.5, 4.0, 4.0, 4.0],
        1e-12,
    );
    assert_eq!(v3.combinations(0, false)?.dims(), &[0]);
    assert_eq!(v3.combinations(5, false)?.dims(), &[0, 5]);

    // Cross product rejects mismatched ranks and size-1 broadcast along cross dim.
    let r1 = Tensor::zeros(&[3], DType::F64, Device::Cpu)?;
    let r2 = Tensor::zeros(&[2, 3], DType::F64, Device::Cpu)?;
    let r2_one = Tensor::zeros(&[2, 1], DType::F64, Device::Cpu)?;
    assert!(matches!(
        r2.linalg_cross(&r1, Some(-1)),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        r2.linalg_cross(&r2_one, Some(-1)),
        Err(FireError::ShapeMismatch(_))
    ));

    // Combinations empty [0, r] preserves requires_grad and produces zero grad.
    let v3_g = v3.clone_tensor()?.with_requires_grad(true);
    let c_empty = v3_g.combinations(5, false)?;
    assert_eq!(c_empty.dims(), &[0, 5]);
    assert!(c_empty.requires_grad());
    let go_empty = Tensor::zeros(&[0, 5], DType::F64, Device::Cpu)?;
    let g_empty = grad_ext(&[c_empty], &[v3_g], Some(&[go_empty]), false, false, false)?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing empty combinations grad".into()))?;
    assert_close_f64(
        "combinations.empty.grad",
        &g_empty.to_f64_vec()?,
        &[0.0; 3],
        0.0,
    );

    // Gradient (edge_order 1 and 2)
    let gx = Tensor::from_f64(
        &[1.0, 4.0, 9.0, 16.0, 2.0, 5.0, 11.0, 20.0],
        &[2, 4],
        Device::Cpu,
    )?;
    let g1 = gx.gradient(Some(&[0.5]), Some(&[1]), 1)?;
    assert_eq!(g1.len(), 1);
    assert_close_f64(
        "gradient.e1",
        &g1[0].to_f64_vec()?,
        &[6.0, 8.0, 12.0, 14.0, 6.0, 9.0, 15.0, 18.0],
        1e-12,
    );

    // Histogramdd (counts and density)
    let pts = Tensor::from_f64(
        &[0.1, 0.2, 0.4, 0.8, 0.8, 0.9, 0.6, 0.6, 0.2, 0.3],
        &[5, 2],
        Device::Cpu,
    )?;
    let (h_cnt, edges) = pts.histogramdd(&[2, 2], Some(&[(0.0, 1.0), (0.0, 1.0)]), false)?;
    assert_eq!(h_cnt.dims(), &[2, 2]);
    assert_eq!(edges.len(), 2);
    assert_close_f64(
        "histogramdd.counts",
        &h_cnt.to_f64_vec()?,
        &[2.0, 1.0, 0.0, 2.0],
        1e-12,
    );

    let pts_d = Tensor::from_f64(
        &[0.3, 0.4, 1.2, 0.6, 1.6, 1.8, 0.5, 1.5],
        &[4, 2],
        Device::Cpu,
    )?;
    let (h_den, _) = pts_d.histogramdd(&[2, 2], Some(&[(0.0, 2.0), (0.0, 2.0)]), true)?;
    assert_close_f64(
        "histogramdd.density",
        &h_den.to_f64_vec()?,
        &[0.25; 4],
        1e-12,
    );
    Ok(())
}

#[test]
fn cholesky_inverse_lu_unpack_and_linalg_polar_gradcheck() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // Cholesky inverse lower & upper + gradcheck
    let l = Tensor::from_f64(
        &[2.3, 0.0, 0.0, 0.35, 1.5, 0.0, -0.2, 0.45, 2.0],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let u = l.transpose(0, 1)?.contiguous()?.with_requires_grad(true);
    gradcheck(|xs| xs[0].tril(0)?.cholesky_inverse(false), &[&l], cfg)?;
    gradcheck(|xs| xs[0].triu(0)?.cholesky_inverse(true), &[&u], cfg)?;

    // LU unpack P @ L @ U reconstruction
    let a_mat = Tensor::from_f64(
        &[2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0],
        &[3, 3],
        Device::Cpu,
    )?;
    let (lu_data, lu_piv) = a_mat.lu_factor()?;
    let (p_opt, l_opt, u_opt) = Tensor::lu_unpack(&lu_data, &lu_piv, true, true)?;
    let p = p_opt.ok_or_else(|| FireError::BackendError("missing P".into()))?;
    let l_m = l_opt.ok_or_else(|| FireError::BackendError("missing L".into()))?;
    let u_m = u_opt.ok_or_else(|| FireError::BackendError("missing U".into()))?;
    let recon = p.matmul(&l_m)?.matmul(&u_m)?;
    assert_close_f64(
        "lu_unpack.recon",
        &recon.to_f64_vec()?,
        &a_mat.to_f64_vec()?,
        1e-11,
    );

    // Polar decomposition: square, tall, and repeated singular values (identity)
    let sq = Tensor::from_f64(
        &[2.2, 0.7, -0.4, -0.6, 1.9, 0.8, 0.5, -0.3, 2.5],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (u_sq, p_sq) = sq.linalg_polar()?;
    assert_close_f64(
        "polar.sq.recon",
        &u_sq.matmul(&p_sq)?.to_f64_vec()?,
        &sq.to_f64_vec()?,
        1e-11,
    );
    gradcheck(
        |xs| {
            let (u_p, p_p) = xs[0].linalg_polar()?;
            u_p.sum_dims(&[], false)?.add(&p_p.sum_dims(&[], false)?)
        },
        &[&sq],
        cfg,
    )?;

    let tall = Tensor::from_f64(
        &[1.8, -0.4, 0.6, 2.1, -0.9, 0.7, 0.5, -1.2],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (u_t, p_t) = tall.linalg_polar()?;
    assert_close_f64(
        "polar.tall.recon",
        &u_t.matmul(&p_t)?.to_f64_vec()?,
        &tall.to_f64_vec()?,
        1e-11,
    );
    gradcheck(
        |xs| {
            let (u_p, p_p) = xs[0].linalg_polar()?;
            let w = scalar_const_f64_like(0.5, &p_p)?;
            u_p.sum_dims(&[], false)?
                .add(&p_p.mul(&w)?.sum_dims(&[], false)?)
        },
        &[&tall],
        cfg,
    )?;

    // Repeated singular values (A = I_3): smooth finite gradient with zero NaN.
    let eye3 = Tensor::eye(3, Some(3), DType::F64, Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| {
            let (u_p, p_p) = xs[0].linalg_polar()?;
            u_p.sum_dims(&[], false)?.add(&p_p.sum_dims(&[], false)?)
        },
        &[&eye3],
        cfg,
    )?;

    // Reject wide matrix (M < N)
    let wide = Tensor::zeros(&[2, 3], DType::F64, Device::Cpu)?;
    assert!(matches!(
        wide.linalg_polar(),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn lu_unpack_complex_inf_nan_opposite_triangle_exact_zero() -> FireResult<()> {
    let piv = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;

    // Inf/NaN in upper triangle must not leak into L forward or backward.
    let lu_for_l = Tensor::from_c128(
        &[
            (f64::INFINITY, f64::NAN),
            (f64::NAN, f64::NEG_INFINITY),
            (0.5, -0.25),
            (f64::INFINITY, f64::INFINITY),
        ],
        &[2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (_, l_opt, _) = Tensor::lu_unpack(&lu_for_l, &piv, true, false)?;
    let l = l_opt.ok_or_else(|| FireError::BackendError("missing complex L".into()))?;
    let l_vals = l.to_c128_vec()?;
    assert_eq!(l_vals[0], (1.0, 0.0));
    assert_eq!(l_vals[1], (0.0, 0.0));
    assert_eq!(l_vals[2], (0.5, -0.25));
    assert_eq!(l_vals[3], (1.0, 0.0));
    let loss_l = l
        .real()?
        .sum_dims(&[], false)?
        .add(&l.imag()?.sum_dims(&[], false)?)?;
    let gl = grad_ext(&[loss_l], &[lu_for_l], None, false, false, false)?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing complex L grad".into()))?
        .to_c128_vec()?;
    assert_eq!(gl[0], (0.0, 0.0));
    assert_eq!(gl[1], (0.0, 0.0));
    assert_eq!(gl[2], (1.0, 1.0));
    assert_eq!(gl[3], (0.0, 0.0));

    // Inf/NaN in strictly lower triangle must not leak into U forward or backward.
    let lu_for_u = Tensor::from_c128(
        &[
            (2.0, 1.0),
            (-1.5, 0.5),
            (f64::INFINITY, f64::NAN),
            (3.0, -0.5),
        ],
        &[2, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (_, _, u_opt) = Tensor::lu_unpack(&lu_for_u, &piv, true, false)?;
    let u = u_opt.ok_or_else(|| FireError::BackendError("missing complex U".into()))?;
    let u_vals = u.to_c128_vec()?;
    assert_eq!(u_vals[0], (2.0, 1.0));
    assert_eq!(u_vals[1], (-1.5, 0.5));
    assert_eq!(u_vals[2], (0.0, 0.0));
    assert_eq!(u_vals[3], (3.0, -0.5));
    let loss_u = u
        .real()?
        .sum_dims(&[], false)?
        .add(&u.imag()?.sum_dims(&[], false)?)?;
    let gu = grad_ext(&[loss_u], &[lu_for_u], None, false, false, false)?[0]
        .clone()
        .ok_or_else(|| FireError::BackendError("missing complex U grad".into()))?
        .to_c128_vec()?;
    assert_eq!(gu[0], (1.0, 1.0));
    assert_eq!(gu[1], (1.0, 1.0));
    assert_eq!(gu[2], (0.0, 0.0));
    assert_eq!(gu[3], (1.0, 1.0));
    Ok(())
}

#[test]
fn linalg_polar_gradgradcheck_identity_and_tall() -> FireResult<()> {
    let cfg = GradgradcheckConfig::default();

    // Repeated singular values (A = I_3): smooth 2nd-order gradients with zero NaN.
    let eye3 = Tensor::eye(3, Some(3), DType::F64, Device::Cpu)?.with_requires_grad(true);
    gradgradcheck(
        |xs| {
            let (u, p) = xs[0].linalg_polar()?;
            Ok(vec![u, p])
        },
        &[eye3],
        None,
        cfg,
    )?;

    // Non-symmetric 3x3 square matrix.
    let sq = Tensor::from_f64(
        &[2.2, 0.7, -0.4, -0.6, 1.9, 0.8, 0.5, -0.3, 2.5],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradgradcheck(
        |xs| {
            let (u, p) = xs[0].linalg_polar()?;
            Ok(vec![u, p])
        },
        &[sq],
        None,
        cfg,
    )?;

    // Tall 4x2 matrix (exercises orthogonal-complement `solve(&p, ...)` in 2nd-order graph).
    let tall = Tensor::from_f64(
        &[1.8, -0.4, 0.6, 2.1, -0.9, 0.7, 0.5, -1.2],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradgradcheck(
        |xs| {
            let (u, p) = xs[0].linalg_polar()?;
            Ok(vec![u, p])
        },
        &[tall],
        None,
        cfg,
    )?;

    // Complex128 2nd-order finite-difference check at identity and tall 3x2 matrices.
    type ComplexPolarCase<'a> = (&'a str, Vec<(f64, f64)>, &'a [usize]);
    let cases: [ComplexPolarCase<'_>; 2] = [
        (
            "c128.eye2",
            vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
            &[2, 2],
        ),
        (
            "c128.tall3x2",
            vec![
                (1.7, -0.3),
                (0.4, 0.5),
                (-0.6, 0.8),
                (1.9, -0.2),
                (0.5, 0.4),
                (-0.7, 0.6),
            ],
            &[3, 2],
        ),
    ];
    let eps = 1e-6_f64;
    for (label, data, shape) in cases {
        let n_el = data.len();
        let w_re: Vec<f64> = (0..n_el).map(|i| 0.35 + 0.21 * (i as f64)).collect();
        let w_im: Vec<f64> = (0..n_el).map(|i| -0.4 + 0.17 * (i as f64)).collect();
        let w_re_t = Tensor::from_f64(&w_re, shape, Device::Cpu)?;
        let w_im_t = Tensor::from_f64(&w_im, shape, Device::Cpu)?;

        let eval_g1 = |vals: &[(f64, f64)], create_graph: bool| -> FireResult<(Tensor, Tensor)> {
            let a = Tensor::from_c128(vals, shape, Device::Cpu)?.with_requires_grad(true);
            let (u, p) = a.linalg_polar()?;
            let loss = u
                .real()?
                .sum_dims(&[], false)?
                .add(&u.imag()?.sum_dims(&[], false)?)?
                .add(&p.real()?.sum_dims(&[], false)?)?
                .add(&p.imag()?.sum_dims(&[], false)?)?;
            let g1 = grad_ext(
                &[loss],
                std::slice::from_ref(&a),
                None,
                false,
                create_graph,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing complex polar g1".into()))?;
            Ok((a, g1))
        };

        let (a0, g1_live) = eval_g1(&data, true)?;
        let g2_loss = g1_live
            .real()?
            .mul(&w_re_t)?
            .sum_dims(&[], false)?
            .add(&g1_live.imag()?.mul(&w_im_t)?.sum_dims(&[], false)?)?;
        let g2_ana = grad_ext(&[g2_loss], &[a0], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing complex polar g2".into()))?
            .to_c128_vec()?;

        let project = |vals: &[(f64, f64)]| -> FireResult<f64> {
            let (_, g1) = eval_g1(vals, false)?;
            let gv = g1.to_c128_vec()?;
            Ok(gv
                .iter()
                .enumerate()
                .map(|(i, &(re, im))| re * w_re[i] + im * w_im[i])
                .sum())
        };

        let mut work = data;
        for i in 0..n_el {
            let orig = work[i];
            work[i] = (orig.0 + eps, orig.1);
            let fp = project(&work)?;
            work[i] = (orig.0 - eps, orig.1);
            let fm = project(&work)?;
            let num_re = (fp - fm) / (2.0 * eps);

            work[i] = (orig.0, orig.1 + eps);
            let gp = project(&work)?;
            work[i] = (orig.0, orig.1 - eps);
            let gm = project(&work)?;
            let num_im = (gp - gm) / (2.0 * eps);
            work[i] = orig;

            assert!(
                g2_ana[i].0.is_finite() && g2_ana[i].1.is_finite(),
                "{label}[{i}]: non-finite complex 2nd grad {:?}",
                g2_ana[i]
            );
            assert!(
                (g2_ana[i].0 - num_re).abs() <= 1e-4 + 1e-3 * num_re.abs(),
                "{label}[{i}].re: ana={}, num={num_re}",
                g2_ana[i].0
            );
            assert!(
                (g2_ana[i].1 - num_im).abs() <= 1e-4 + 1e-3 * num_im.abs(),
                "{label}[{i}].im: ana={}, num={num_im}",
                g2_ana[i].1
            );
        }
    }
    Ok(())
}

#[test]
fn histogramdd_fp8_quantization_matches_linspace() -> FireResult<()> {
    for dt in [DType::F8E4M3Fn, DType::F8E5M2] {
        let pts_f32 = Tensor::from_f32(&[0.5, 0.5, 1.5, 1.5, 2.5, 0.5], &[3, 2], Device::Cpu)?;
        let pts = pts_f32.to_dtype(dt)?;
        let (hist, edges) = pts.histogramdd(&[2, 2], Some(&[(0.0, 3.0), (0.0, 2.0)]), false)?;
        assert_eq!(hist.dtype(), dt);
        assert_eq!(hist.dims(), &[2, 2]);
        assert_eq!(edges.len(), 2);
        let total: f64 = hist.to_f64_vec()?.into_iter().sum();
        assert!(
            (total - 3.0).abs() < 1e-6,
            "{dt}: expected total count 3, got {total}"
        );
    }
    Ok(())
}
