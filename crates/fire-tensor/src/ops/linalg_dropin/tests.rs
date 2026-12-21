use fire_types::{DType, Device, FireError, FireResult};

use super::helpers::batched_eye;
use super::lowrank_lobpcg::jacobi_eigh_f64;
use super::norms_products_rank::vector_norm_real_or_complex;
use super::*;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::ops::linalg_full::eigvalsh;
use crate::tensor::Tensor;

fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a:.12e}, expected {b:.12e}, diff={:.3e}, tol={tol:.3e}",
            (a - b).abs()
        );
    }
}

#[test]
fn matrix_exp_accuracy_defective_skew_and_gradcheck() -> FireResult<()> {
    // Skew-symmetric rotation matrix: exp([[0, -theta], [theta, 0]]) = [[cos, -sin], [sin, cos]]
    let theta = 1.25f64;
    let rot = Tensor::from_f64(&[0.0, -theta, theta, 0.0], &[2, 2], Device::Cpu)?;
    let exp_rot = linalg_matrix_exp(&rot)?;
    assert_close_f64(
        "matrix_exp.skew",
        &exp_rot.to_f64_vec()?,
        &[theta.cos(), -theta.sin(), theta.sin(), theta.cos()],
        1e-13,
    );

    // Defective Jordan block [[a, 1], [0, a]] -> exp(a) * [[1, 1], [0, 1]]
    let a_val = 2.0f64;
    let jordan =
        Tensor::from_f64(&[a_val, 1.0, 0.0, a_val], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let ej = linalg_matrix_exp(&jordan)?;
    let ea = a_val.exp();
    assert_close_f64(
        "matrix_exp.jordan",
        &ej.to_f64_vec()?,
        &[ea, ea, 0.0, ea],
        1e-12,
    );

    // Exact Fréchet backward gradcheck on defective AND batched non-normal matrices!
    let cfg = GradcheckConfig::default();
    gradcheck(|xs| linalg_matrix_exp(&xs[0]), &[&jordan], cfg)?;

    let batched = Tensor::from_f64(
        &[
            0.4, -1.2, 0.7, 0.3, 0.8, -0.5, -0.2, 0.6, -0.9, //
            -0.5, 0.9, -0.4, 1.1, 0.2, 0.7, -0.8, 0.3, 0.6,
        ],
        &[2, 3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(|xs| linalg_matrix_exp(&xs[0]), &[&batched], cfg)?;

    // ShapeMismatch on non-square input
    let rect = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    assert!(matches!(
        linalg_matrix_exp(&rect),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn matrix_power_rank_multi_dot_vecdot_norm_diagonal_vander() -> FireResult<()> {
    let a = Tensor::from_f64(&[2.0, 1.0, 0.5, 3.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let a0 = linalg_matrix_power(&a, 0)?;
    assert_close_f64("pow0", &a0.to_f64_vec()?, &[1.0, 0.0, 0.0, 1.0], 1e-14);
    let a3 = linalg_matrix_power(&a, 3)?;
    let am3 = linalg_matrix_power(&a, -3)?;
    assert_close_f64(
        "pow3*pow-3",
        &a3.matmul(&am3)?.to_f64_vec()?,
        &[1.0, 0.0, 0.0, 1.0],
        1e-12,
    );
    let cfg = GradcheckConfig::default();
    gradcheck(|xs| linalg_matrix_power(&xs[0], 3), &[&a], cfg)?;
    gradcheck(|xs| linalg_matrix_power(&xs[0], -2), &[&a], cfg)?;

    // matrix_rank (general + hermitian)
    let r1 = Tensor::from_f64(
        &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
        &[3, 3],
        Device::Cpu,
    )?;
    assert_eq!(
        linalg_matrix_rank(&r1, None, None, false)?.to_i64_vec()?,
        vec![1]
    );
    assert_eq!(
        linalg_matrix_rank(&r1, None, None, true)?.to_i64_vec()?,
        vec![1]
    );

    // multi_dot with 1-D endpoints
    let v0 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
    let m1 = Tensor::from_f64(&[1.0, 0.0, 2.0, 0.0, 3.0, 1.0], &[2, 3], Device::Cpu)?;
    let v2 = Tensor::from_f64(&[2.0, -1.0, 3.0], &[3], Device::Cpu)?;
    let md = linalg_multi_dot(&[&v0, &m1, &v2])?;
    assert_eq!(md.dims(), &[] as &[usize]);
    assert_close_f64("multi_dot", &md.to_f64_vec()?, &[8.0], 1e-13);

    // vecdot
    let x = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y = Tensor::from_f64(&[4.0, -5.0, 6.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let vd = linalg_vecdot(&x, &y, -1)?;
    assert_close_f64("vecdot", &vd.to_f64_vec()?, &[12.0], 1e-13);
    gradcheck(|xs| linalg_vecdot(&xs[0], &xs[1], -1), &[&x, &y], cfg)?;

    // linalg_norm vector & matrix
    assert_close_f64(
        "norm.vec2",
        &linalg_norm(&x, Some("2"), None, false)?.to_f64_vec()?,
        &[14.0f64.sqrt()],
        1e-13,
    );
    assert_close_f64(
        "norm.fro",
        &linalg_norm(&a, Some("fro"), None, false)?.to_f64_vec()?,
        &[(4.0 + 1.0 + 0.25 + 9.0f64).sqrt()],
        1e-13,
    );

    // diagonal & vander (increasing = true!)
    let d = linalg_diagonal(&a, 0, -2, -1)?;
    assert_close_f64("diag", &d.to_f64_vec()?, &[2.0, 3.0], 1e-14);
    let vx = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?;
    let vm = linalg_vander(&vx, Some(3))?;
    assert_close_f64(
        "vander.inc",
        &vm.to_f64_vec()?,
        &[1.0, 2.0, 4.0, 1.0, 3.0, 9.0],
        1e-14,
    );
    Ok(())
}

#[test]
fn geqrf_householder_product_ormqr_and_gradcheck() -> FireResult<()> {
    let a = Tensor::from_f64(
        &[
            1.2, -0.5, 0.7, //
            0.8, 1.4, -0.9, //
            -0.6, 0.3, 1.8, //
            0.4, -1.1, 0.5,
        ],
        &[4, 3],
        Device::Cpu,
    )?;
    let (h, tau) = geqrf(&a)?;
    assert_eq!(h.dims(), &[4, 3]);
    assert_eq!(tau.dims(), &[3]);

    let q = linalg_householder_product(&h, &tau)?;
    let r = h.narrow(0, 0, 3)?.triu(0)?;
    assert_close_f64(
        "geqrf.recon",
        &q.matmul(&r)?.to_f64_vec()?,
        &a.to_f64_vec()?,
        1e-12,
    );

    // ormqr matches explicit full Q @ C and Q^T @ C
    let eye4 = batched_eye(&[], 4, DType::F64, Device::Cpu)?;
    let q_full = ormqr(&h, &tau, &eye4, true, false)?;
    let c = Tensor::from_f64(
        &[1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, -0.4],
        &[4, 2],
        Device::Cpu,
    )?;
    assert_close_f64(
        "ormqr.left",
        &ormqr(&h, &tau, &c, true, false)?.to_f64_vec()?,
        &q_full.matmul(&c)?.to_f64_vec()?,
        1e-12,
    );
    assert_close_f64(
        "ormqr.left_t",
        &ormqr(&h, &tau, &c, true, true)?.to_f64_vec()?,
        &q_full.transpose(0, 1)?.matmul(&c)?.to_f64_vec()?,
        1e-12,
    );
    let c_right = c.transpose(0, 1)?.contiguous()?;
    assert_close_f64(
        "ormqr.right",
        &ormqr(&h, &tau, &c_right, false, false)?.to_f64_vec()?,
        &c_right.matmul(&q_full)?.to_f64_vec()?,
        1e-12,
    );
    assert_close_f64(
        "ormqr.right_t",
        &ormqr(&h, &tau, &c_right, false, true)?.to_f64_vec()?,
        &c_right.matmul(&q_full.transpose(0, 1)?)?.to_f64_vec()?,
        1e-12,
    );

    // Gradcheck for linalg_householder_product wrt BOTH h and tau!
    let h_rg = h.with_requires_grad(true);
    let tau_rg = tau.with_requires_grad(true);
    gradcheck(
        |xs| linalg_householder_product(&xs[0], &xs[1]),
        &[&h_rg, &tau_rg],
        GradcheckConfig::default(),
    )?;
    Ok(())
}

#[test]
fn ldl_indefinite_1x1_and_2x2_pivots_cholesky_lu_solve_ex() -> FireResult<()> {
    // 1. Indefinite tridiagonal (1x1 pivots)
    let a1 = Tensor::from_f64(
        &[2.0, 1.0, 0.0, 1.0, -3.0, 1.0, 0.0, 1.0, 4.0],
        &[3, 3],
        Device::Cpu,
    )?;
    let (ld1, piv1, info1) = linalg_ldl_factor_ex(&a1, false)?;
    assert_eq!(info1.to_i32_vec()?, vec![0]);
    let b1 = Tensor::from_f64(&[4.0, -2.0, 14.0], &[3], Device::Cpu)?;
    let x1 = linalg_ldl_solve(&ld1, &piv1, &b1, false)?;
    assert_close_f64("ldl.1x1", &x1.to_f64_vec()?, &[1.0, 2.0, 3.0], 1e-12);

    // 2. Zero-diagonal indefinite [[0, 1], [1, 0]] (forces 2x2 pivot!)
    let a2 = Tensor::from_f64(&[0.0, 1.0, 1.0, 0.0], &[2, 2], Device::Cpu)?;
    let (ld2, piv2, info2) = linalg_ldl_factor_ex(&a2, false)?;
    assert_eq!(info2.to_i32_vec()?, vec![0]);
    assert!(piv2.to_i32_vec()?.iter().all(|&p| p < 0));
    let b2 = Tensor::from_f64(&[3.0, 5.0, 7.0, 11.0], &[2, 2], Device::Cpu)?;
    let x2 = linalg_ldl_solve(&ld2, &piv2, &b2, false)?;
    assert_close_f64(
        "ldl.2x2",
        &a2.matmul(&x2)?.to_f64_vec()?,
        &b2.to_f64_vec()?,
        1e-12,
    );

    // 3. 3x3 with 2x2 pivot + row swap
    let a3 = Tensor::from_f64(
        &[0.0, 0.0, 2.0, 0.0, 1.0, 3.0, 2.0, 3.0, 0.0],
        &[3, 3],
        Device::Cpu,
    )?;
    let (ld3, piv3) = linalg_ldl_factor(&a3, false)?;
    let b3 = Tensor::from_f64(&[6.0, 11.0, 8.0], &[3], Device::Cpu)?;
    let x3 = linalg_ldl_solve(&ld3, &piv3, &b3, false)?;
    assert_close_f64("ldl.3x3_2x2", &x3.to_f64_vec()?, &[1.0, 2.0, 3.0], 1e-12);

    // 3b. 4x4 mixed 1x1 at k=0 followed by pivoted 2x2 at k=1 (verifies prior L cols stay unpermuted)
    let a4 = Tensor::from_f64(
        &[
            2.0, 1.0, 0.5, -1.0, //
            1.0, 0.5, 0.25, 4.0, //
            0.5, 0.25, 1.0, -0.5, //
            -1.0, 4.0, -0.5, 0.5,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let (ld4, piv4, info4) = linalg_ldl_factor_ex(&a4, false)?;
    assert_eq!(info4.to_i32_vec()?, vec![0]);
    let x4_true = Tensor::from_f64(&[1.0, -2.0, 3.0, 0.5], &[4], Device::Cpu)?;
    let b4 = a4.matmul(&x4_true.unsqueeze(-1)?)?.squeeze_dim(-1)?;
    let x4 = linalg_ldl_solve(&ld4, &piv4, &b4, false)?;
    assert_close_f64(
        "ldl.4x4_mixed",
        &x4.to_f64_vec()?,
        &[1.0, -2.0, 3.0, 0.5],
        1e-12,
    );

    // 4. cholesky_ex on non-SPD sets info > 0 without throwing
    let non_spd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
    let (_l_bad, info_bad) = linalg_cholesky_ex(&non_spd, false)?;
    assert_eq!(info_bad.to_i32_vec()?, vec![2]);

    // 5. cholesky_solve differentiable
    let spd = Tensor::from_f64(&[4.0, 1.0, 1.0, 3.0], &[2, 2], Device::Cpu)?;
    let (l_spd, info_ok) = linalg_cholesky_ex(&spd, false)?;
    assert_eq!(info_ok.to_i32_vec()?, vec![0]);
    let rhs = Tensor::from_f64(&[5.0, 7.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
    let x_chol = cholesky_solve(&rhs, &l_spd, false)?;
    assert_close_f64(
        "cholesky_solve",
        &spd.matmul(&x_chol)?.to_f64_vec()?,
        &[5.0, 7.0],
        1e-12,
    );
    gradcheck(
        |xs| cholesky_solve(&xs[0], &l_spd, false),
        &[&rhs],
        GradcheckConfig::default(),
    )?;

    // 6. lu_factor_ex & solve_ex on singular matrix
    let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
    let (_lu_s, _piv_s, info_lu) = linalg_lu_factor_ex(&sing)?;
    assert_eq!(info_lu.to_i32_vec()?, vec![2]);
    let (_sol_s, info_sol) = linalg_solve_ex(&sing, &rhs, true)?;
    assert_eq!(info_sol.to_i32_vec()?, vec![2]);
    Ok(())
}

#[test]
fn tensorsolve_tensorinv_lowrank_and_lobpcg() -> FireResult<()> {
    // tensorsolve & tensorinv
    let a_t = Tensor::from_f64(
        &[
            3.0, 0.2, 0.1, 0.4, //
            0.1, 2.5, -0.3, 0.2, //
            -0.2, 0.1, 4.0, 0.5, //
            0.3, -0.4, 0.2, 3.5,
        ],
        &[2, 2, 2, 2],
        Device::Cpu,
    )?;
    let b_t = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    let x_t = linalg_tensorsolve(&a_t, &b_t, None)?;
    assert_eq!(x_t.dims(), &[2, 2]);
    let a_inv = linalg_tensorinv(&a_t, 2)?;
    assert_eq!(a_inv.dims(), &[2, 2, 2, 2]);
    let prod = a_t.reshape(&[4, 4])?.matmul(&a_inv.reshape(&[4, 4])?)?;
    let mut eye4 = vec![0.0; 16];
    for i in 0..4 {
        eye4[i * 4 + i] = 1.0;
    }
    assert_close_f64("tensorinv", &prod.to_f64_vec()?, &eye4, 1e-12);

    // svd_lowrank & pca_lowrank
    let m = Tensor::from_f64(
        &[
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 10.0, //
            2.0, 3.0, 5.0,
        ],
        &[4, 3],
        Device::Cpu,
    )?;
    let (u, s, v) = svd_lowrank(&m, Some(3), 2, None)?;
    let recon = u.mul(&s.unsqueeze(-2)?)?.matmul(&v.transpose(-2, -1)?)?;
    assert_close_f64("svd_lowrank", &recon.to_f64_vec()?, &m.to_f64_vec()?, 1e-10);
    let (_up, sp, _vp) = pca_lowrank(&m, Some(2), true, 2)?;
    assert_eq!(sp.dims(), &[2]);

    // lobpcg (standard + generalized)
    let sym = Tensor::from_f64(
        &[
            5.0, 1.0, 0.2, 0.0, //
            1.0, 3.0, 0.5, 0.1, //
            0.2, 0.5, 1.0, -0.3, //
            0.0, 0.1, -0.3, -2.0,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let all_w = eigvalsh(&sym, 'L')?.to_f64_vec()?;
    let (w_lg, v_lg) = lobpcg(&sym, 2, None, None, None, true, 1e-12, 100)?;
    assert_close_f64(
        "lobpcg.largest",
        &w_lg.to_f64_vec()?,
        &[all_w[3], all_w[2]],
        1e-10,
    );
    let res_lg = sym.matmul(&v_lg)?.sub(&v_lg.mul(&w_lg.unsqueeze(-2)?)?)?;
    assert!(res_lg.to_f64_vec()?.iter().all(|v| v.abs() < 1e-9));

    let (w_sm, _) = lobpcg(&sym, 2, None, None, None, false, 1e-12, 100)?;
    assert_close_f64(
        "lobpcg.smallest",
        &w_sm.to_f64_vec()?,
        &[all_w[0], all_w[1]],
        1e-10,
    );

    let spd_b = Tensor::from_f64(
        &[
            2.0, 0.3, 0.0, 0.0, //
            0.3, 1.5, 0.2, 0.0, //
            0.0, 0.2, 2.5, 0.1, //
            0.0, 0.0, 0.1, 1.8,
        ],
        &[4, 4],
        Device::Cpu,
    )?;
    let (wg, vg) = lobpcg(&sym, 2, Some(&spd_b), None, None, true, 1e-12, 100)?;
    let res_g = sym
        .matmul(&vg)?
        .sub(&spd_b.matmul(&vg)?.mul(&wg.unsqueeze(-2)?)?)?;
    assert!(res_g.to_f64_vec()?.iter().all(|v| v.abs() < 1e-9));
    Ok(())
}

#[test]
fn wave11_remediation_matrix_exp_overflow_norm0d_ldl_singular_vander_tensorinv_and_jacobi_nan(
) -> FireResult<()> {
    // C2: huge finite entries must not overflow norm1 -> u32::MAX squaring hang
    let huge_f64 = Tensor::full_with_dtype(&[2, 2], 1.0e308, DType::F64, Device::Cpu)?;
    let exp_huge = linalg_matrix_exp(&huge_f64)?;
    assert_eq!(exp_huge.dims(), &[2, 2]);
    assert!(exp_huge
        .to_f64_vec()?
        .iter()
        .all(|v| v.is_infinite() && v.is_sign_positive()));

    let huge_c128 = Tensor::from_c128(&[(1.5e308, 1.5e308); 4], &[2, 2], Device::Cpu)?;
    let exp_huge_c = linalg_matrix_exp(&huge_c128)?;
    assert_eq!(exp_huge_c.dims(), &[2, 2]);

    let zero_m = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
    assert_close_f64(
        "matrix_exp.zero",
        &linalg_matrix_exp(&zero_m)?.to_f64_vec()?,
        &[1.0, 0.0, 0.0, 1.0],
        1e-15,
    );

    // M6: linalg_norm on 0-D scalars validates dims and preserves autograd for p == 0.0
    let s_real = Tensor::from_f64(&[-3.0], &[], Device::Cpu)?.with_requires_grad(true);
    assert_close_f64(
        "norm0d.dim0",
        &linalg_norm(&s_real, Some("2"), Some(&[0]), false)?.to_f64_vec()?,
        &[3.0],
        1e-12,
    );
    assert_close_f64(
        "norm0d.dim_neg1",
        &linalg_norm(&s_real, Some("1"), Some(&[-1]), false)?.to_f64_vec()?,
        &[3.0],
        1e-12,
    );
    assert!(linalg_norm(&s_real, None, Some(&[1]), false).is_err());
    assert!(linalg_norm(&s_real, None, Some(&[0, 0]), false).is_err());
    assert!(vector_norm_real_or_complex(&s_real, 2.0, &[0, -1], false).is_err());

    let n0_real = linalg_norm(&s_real, Some("0"), Some(&[0]), false)?;
    assert_close_f64("norm0d.p0", &n0_real.to_f64_vec()?, &[1.0], 1e-12);
    assert!(n0_real.requires_grad());
    n0_real.backward()?;
    assert_close_f64(
        "norm0d.p0.grad",
        &s_real.grad().expect("s_real p0 grad").to_f64_vec()?,
        &[0.0],
        0.0,
    );

    let s_cplx = Tensor::from_c128(&[(3.0, 4.0)], &[], Device::Cpu)?.with_requires_grad(true);
    let n0_cplx = linalg_norm(&s_cplx, Some("0"), Some(&[0]), false)?;
    assert_close_f64("norm0d.cplx.p0", &n0_cplx.to_f64_vec()?, &[1.0], 1e-12);
    assert!(n0_cplx.requires_grad());
    n0_cplx.backward()?;
    assert_eq!(
        s_cplx.grad().expect("s_cplx p0 grad").to_c128_vec()?,
        vec![(0.0, 0.0)]
    );

    // M7: linalg_ldl_factor errors when info != 0 on singular matrices (2-D and batched)
    let sing_zero = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
    assert!(matches!(
        linalg_ldl_factor(&sing_zero, false),
        Err(FireError::InvalidArgument(_))
    ));
    let sing_rank1 = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        linalg_ldl_factor(&sing_rank1, false),
        Err(FireError::InvalidArgument(_))
    ));
    let batch_sing = Tensor::from_f64(
        &[2.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        &[2, 2, 2],
        Device::Cpu,
    )?;
    assert!(matches!(
        linalg_ldl_factor(&batch_sing, false),
        Err(FireError::InvalidArgument(_))
    ));
    let meta_m = Tensor::zeros(&[2, 2], DType::F64, Device::Meta)?;
    assert!(linalg_ldl_factor(&meta_m, false).is_ok());

    // Minor #4: linalg_vander preserves zero-grad dependency for cols == 0 and cols == 1
    for cols in [0usize, 1usize] {
        let v1 = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let out1 = linalg_vander(&v1, Some(cols))?;
        assert_eq!(out1.dims(), &[3, cols]);
        assert!(out1.requires_grad());
        out1.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "vander1d.grad",
            &v1.grad().expect("v1 grad").to_f64_vec()?,
            &[0.0; 3],
            0.0,
        );

        let v2 =
            Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let out2 = linalg_vander(&v2, Some(cols))?;
        assert_eq!(out2.dims(), &[2, 2, cols]);
        assert!(out2.requires_grad());
        out2.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "vander2d.grad",
            &v2.grad().expect("v2 grad").to_f64_vec()?,
            &[0.0; 4],
            0.0,
        );
    }

    // Minor #8: jacobi_eigh_f64 returns NaN on NaN input; linalg_tensorinv allows ind == rank
    let (wn, vn) = jacobi_eigh_f64(&[f64::NAN, 0.0, 0.0, 1.0], 2);
    assert!(wn.iter().all(|v| v.is_nan()));
    assert!(vn.iter().all(|v| v.is_nan()));

    let t1 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
    assert_close_f64(
        "tensorinv.[1].ind1",
        &linalg_tensorinv(&t1, 1)?.to_f64_vec()?,
        &[0.5],
        1e-14,
    );
    let t11 = Tensor::from_f64(&[2.0], &[1, 1], Device::Cpu)?;
    let ti11 = linalg_tensorinv(&t11, 2)?;
    assert_eq!(ti11.dims(), &[1, 1]);
    assert_close_f64("tensorinv.[1,1].ind2", &ti11.to_f64_vec()?, &[0.5], 1e-14);
    let t22 = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        linalg_tensorinv(&t22, 2),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}
