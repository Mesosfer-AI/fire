use fire_types::{DType, Device, FireError, FireResult};

use super::tests_decomp::{assert_close_f64, identity_vec, make_tensor, well_conditioned_2x3x3};
use super::*;
use crate::autograd::grad_ext;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

#[test]
fn lu_lu_factor_lu_solve_f32_f64_and_gradcheck() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a_vals = well_conditioned_2x3x3();
        let a = make_tensor(&a_vals, &[2, 3, 3], dtype)?;
        let (p, l, u) = lu(&a)?;
        assert_eq!(p.dims(), &[2, 3, 3]);
        assert_eq!(l.dims(), &[2, 3, 3]);
        assert_eq!(u.dims(), &[2, 3, 3]);
        let recon = p.matmul(&l)?.matmul(&u)?;
        assert_close_f64("lu.recon", &recon.to_f64_vec()?, &a_vals, tol);

        // Rectangular 4x3 LU
        let rect_vals = vec![
            0.2, 1.5, -0.4, //
            2.1, -0.7, 0.8, //
            -1.3, 0.4, 1.9, //
            0.6, 1.1, -0.9,
        ];
        let rect = make_tensor(&rect_vals, &[4, 3], dtype)?;
        let (pr, lr, ur) = lu(&rect)?;
        assert_eq!(pr.dims(), &[4, 4]);
        assert_eq!(lr.dims(), &[4, 3]);
        assert_eq!(ur.dims(), &[3, 3]);
        assert_close_f64(
            "lu_rect.recon",
            &pr.matmul(&lr)?.matmul(&ur)?.to_f64_vec()?,
            &rect_vals,
            tol,
        );

        // lu_factor + lu_solve for all 4 (left, adjoint) combinations
        let (lu_fac, pivs) = lu_factor(&a)?;
        assert_eq!(pivs.dtype(), DType::I32);
        assert_eq!(pivs.dims(), &[2, 3]);
        let b_left = make_tensor(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 3, 2],
            dtype,
        )?;
        for adjoint in [false, true] {
            let x = lu_solve(&lu_fac, &pivs, &b_left, true, adjoint)?;
            let lhs = if adjoint {
                a.transpose(-2, -1)?.matmul(&x)?
            } else {
                a.matmul(&x)?
            };
            assert_close_f64(
                "lu_solve_left",
                &lhs.to_f64_vec()?,
                &b_left.to_f64_vec()?,
                tol,
            );
        }
        let b_right = make_tensor(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 2, 3],
            dtype,
        )?;
        for adjoint in [false, true] {
            let x = lu_solve(&lu_fac, &pivs, &b_right, false, adjoint)?;
            let lhs = if adjoint {
                x.matmul(&a.transpose(-2, -1)?)?
            } else {
                x.matmul(&a)?
            };
            assert_close_f64(
                "lu_solve_right",
                &lhs.to_f64_vec()?,
                &b_right.to_f64_vec()?,
                tol,
            );
        }
    }

    // Gradcheck for lu (square + rectangular) and lu_solve
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (_, l, u) = lu(&xs[0])?;
            l.add(&u)
        },
        &[&a],
        cfg,
    )?;

    let (lu_raw, pivs) = lu_factor(&a.detach())?;
    let lu_in = lu_raw.with_requires_grad(true);
    let b_in = Tensor::from_f64(
        &[
            1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
        ],
        &[2, 3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for adjoint in [false, true] {
        gradcheck(
            |xs| lu_solve(&xs[0], &xs[1], &xs[2], true, adjoint),
            &[&lu_in, &pivs, &b_in],
            cfg,
        )?;
    }
    Ok(())
}

#[test]
fn solve_and_solve_triangular_f32_f64_gradcheck_and_errors() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
        let b_mat = make_tensor(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 3, 2],
            dtype,
        )?;
        let x_mat = solve(&a, &b_mat)?;
        assert_eq!(x_mat.dims(), &[2, 3, 2]);
        assert_close_f64(
            "solve_mat",
            &a.matmul(&x_mat)?.to_f64_vec()?,
            &b_mat.to_f64_vec()?,
            tol,
        );

        // Vector RHS [2, 3] and broadcasted 1D vector RHS [3]
        let b_vec = make_tensor(&[1.0, -0.5, 2.0, -1.5, 0.8, 1.2], &[2, 3], dtype)?;
        let x_vec = solve(&a, &b_vec)?;
        assert_eq!(x_vec.dims(), &[2, 3]);
        assert_close_f64(
            "solve_vec",
            &a.matmul(&x_vec.unsqueeze(-1)?)?
                .squeeze_dim(-1)?
                .to_f64_vec()?,
            &b_vec.to_f64_vec()?,
            tol,
        );

        let b_1d = make_tensor(&[1.0, -2.0, 0.5], &[3], dtype)?;
        let x_1d = solve(&a, &b_1d)?;
        assert_eq!(x_1d.dims(), &[2, 3]);
        assert_close_f64(
            "solve_1d_bcast",
            &a.matmul(&x_1d.unsqueeze(-1)?)?
                .squeeze_dim(-1)?
                .to_f64_vec()?,
            &[1.0, -2.0, 0.5, 1.0, -2.0, 0.5],
            tol,
        );
    }

    // Gradcheck for solve (matrix and vector RHS)
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    let b_mat = Tensor::from_f64(
        &[
            1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
        ],
        &[2, 3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(|xs| solve(&xs[0], &xs[1]), &[&a, &b_mat], cfg)?;

    let b_vec = Tensor::from_f64(&[1.0, -0.5, 2.0, -1.5, 0.8, 1.2], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|xs| solve(&xs[0], &xs[1]), &[&a, &b_vec], cfg)?;

    // Gradcheck for solve_triangular across ALL 8 (upper, left, unitriangular) combinations
    let tri_a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    let tri_b_l = Tensor::from_f64(
        &[
            1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
        ],
        &[2, 3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let tri_b_r = Tensor::from_f64(
        &[
            1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
        ],
        &[2, 2, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    for upper in [false, true] {
        for left in [true, false] {
            for unitriangular in [false, true] {
                let b_use = if left { &tri_b_l } else { &tri_b_r };
                gradcheck(
                    |xs| solve_triangular(&xs[0], &xs[1], upper, left, unitriangular),
                    &[&tri_a, b_use],
                    cfg,
                )?;
            }
        }
    }

    // Singular error contract
    let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
    let rhs = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
    assert!(matches!(
        solve(&sing, &rhs),
        Err(FireError::InvalidArgument(_))
    ));

    let zero_diag = Tensor::from_f64(&[1.0, 0.0, 2.0, 0.0], &[2, 2], Device::Cpu)?;
    let rhs2 = Tensor::from_f64(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
    assert!(matches!(
        solve_triangular(&zero_diag, &rhs2, false, true, false),
        Err(FireError::InvalidArgument(_))
    ));

    Ok(())
}

#[test]
fn inv_and_pinv_f32_f64_gradcheck_and_errors() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
        let inv_a = inv(&a)?;
        assert_close_f64(
            "inv.a_inva",
            &a.matmul(&inv_a)?.to_f64_vec()?,
            &identity_vec(2, 3),
            tol,
        );

        // Tall 4x2 pseudoinverse: A^+ @ A == I_2
        let tall = make_tensor(&[1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1], &[4, 2], dtype)?;
        let pt = pinv(&tall, None, None, None)?;
        assert_eq!(pt.dims(), &[2, 4]);
        assert_close_f64(
            "pinv_tall.left_inv",
            &pt.matmul(&tall)?.to_f64_vec()?,
            &identity_vec(1, 2),
            tol,
        );

        // Wide 2x4 pseudoinverse: A @ A^+ == I_2
        let wide = make_tensor(&[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9], &[2, 4], dtype)?;
        let pw = pinv(&wide, None, None, None)?;
        assert_eq!(pw.dims(), &[4, 2]);
        assert_close_f64(
            "pinv_wide.right_inv",
            &wide.matmul(&pw)?.to_f64_vec()?,
            &identity_vec(1, 2),
            tol,
        );

        // Rank-deficient Moore-Penrose identity: A @ A^+ @ A == A and A^+ @ A @ A^+ == A^+
        let rd = make_tensor(&[1.0, 2.0, 2.0, 4.0], &[2, 2], dtype)?;
        let prd = pinv(&rd, None, None, None)?;
        assert_close_f64(
            "pinv_rd.mp1",
            &rd.matmul(&prd)?.matmul(&rd)?.to_f64_vec()?,
            &[1.0, 2.0, 2.0, 4.0],
            tol * 10.0,
        );
        assert_close_f64(
            "pinv_rd.mp2",
            &prd.matmul(&rd)?.matmul(&prd)?.to_f64_vec()?,
            &prd.to_f64_vec()?,
            tol * 10.0,
        );
    }

    // Gradcheck for inv and pinv (square, tall, wide)
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|xs| inv(&xs[0]), &[&a], cfg)?;
    gradcheck(|xs| pinv(&xs[0], None, None, None), &[&a], cfg)?;

    let tall = Tensor::from_f64(
        &[1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(|xs| pinv(&xs[0], None, None, None), &[&tall], cfg)?;

    let wide = Tensor::from_f64(
        &[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(|xs| pinv(&xs[0], None, None, None), &[&wide], cfg)?;

    // Singular inv error contract
    let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(inv(&sing), Err(FireError::InvalidArgument(_))));
    Ok(())
}

#[test]
fn matrix_norm_and_cond_f32_f64_and_gradcheck() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a = make_tensor(&[1.0, -2.0, 3.0, -4.0], &[2, 2], dtype)?;
        let sv = svdvals(&a)?.to_f64_vec()?;

        assert_close_f64(
            "norm.fro",
            &matrix_norm(&a, MatrixNormOrd::Fro, (-2, -1), false)?.to_f64_vec()?,
            &[30.0f64.sqrt()],
            tol,
        );
        assert_close_f64(
            "norm.nuc",
            &matrix_norm(&a, MatrixNormOrd::Nuc, (-2, -1), false)?.to_f64_vec()?,
            &[sv[0] + sv[1]],
            tol,
        );
        assert_close_f64(
            "norm.two",
            &matrix_norm(&a, MatrixNormOrd::Two, (-2, -1), false)?.to_f64_vec()?,
            &[sv[0]],
            tol,
        );
        assert_close_f64(
            "norm.neg_two",
            &matrix_norm(&a, MatrixNormOrd::NegTwo, (-2, -1), false)?.to_f64_vec()?,
            &[sv[1]],
            tol,
        );
        // Col L1 sums: |1|+|3|=4, |-2|+|-4|=6 -> One=6, NegOne=4
        assert_close_f64(
            "norm.one",
            &matrix_norm(&a, MatrixNormOrd::One, (-2, -1), false)?.to_f64_vec()?,
            &[6.0],
            tol,
        );
        assert_close_f64(
            "norm.neg_one",
            &matrix_norm(&a, MatrixNormOrd::NegOne, (-2, -1), false)?.to_f64_vec()?,
            &[4.0],
            tol,
        );
        // Row L1 sums: |1|+|-2|=3, |3|+|-4|=7 -> Inf=7, NegInf=3
        assert_close_f64(
            "norm.inf",
            &matrix_norm(&a, MatrixNormOrd::Inf, (-2, -1), false)?.to_f64_vec()?,
            &[7.0],
            tol,
        );
        assert_close_f64(
            "norm.neg_inf",
            &matrix_norm(&a, MatrixNormOrd::NegInf, (-2, -1), false)?.to_f64_vec()?,
            &[3.0],
            tol,
        );

        // Condition numbers
        assert_close_f64(
            "cond.2",
            &cond(&a, None)?.to_f64_vec()?,
            &[sv[0] / sv[1]],
            tol * 10.0,
        );
        assert_close_f64(
            "cond.-2",
            &cond(&a, Some(MatrixNormOrd::NegTwo))?.to_f64_vec()?,
            &[sv[1] / sv[0]],
            tol * 10.0,
        );
        // A^-1 = [[-2, 1], [-1.5, 0.5]], ||A||_1 = 6, ||A^-1||_1 = max(3.5, 1.5) = 3.5 => 21
        assert_close_f64(
            "cond.1",
            &cond(&a, Some(MatrixNormOrd::One))?.to_f64_vec()?,
            &[21.0],
            tol * 10.0,
        );
        // ||A||_inf = 7, ||A^-1||_inf = max(3, 2) = 3 => 21
        assert_close_f64(
            "cond.inf",
            &cond(&a, Some(MatrixNormOrd::Inf))?.to_f64_vec()?,
            &[21.0],
            tol * 10.0,
        );
    }

    // Batched keepdim + non-adjacent dims
    let b = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?;
    let n_keep = matrix_norm(&b, MatrixNormOrd::Nuc, (1, 2), true)?;
    assert_eq!(n_keep.dims(), &[2, 1, 1]);

    // Gradcheck across all 8 matrix norms + cond
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    for ord in [
        MatrixNormOrd::Fro,
        MatrixNormOrd::Nuc,
        MatrixNormOrd::One,
        MatrixNormOrd::NegOne,
        MatrixNormOrd::Two,
        MatrixNormOrd::NegTwo,
        MatrixNormOrd::Inf,
        MatrixNormOrd::NegInf,
    ] {
        gradcheck(|xs| matrix_norm(&xs[0], ord, (-2, -1), false), &[&a], cfg)?;
    }
    gradcheck(|xs| cond(&xs[0], None), &[&a], cfg)?;
    gradcheck(|xs| cond(&xs[0], Some(MatrixNormOrd::Fro)), &[&a], cfg)?;
    Ok(())
}

#[test]
fn lstsq_over_under_rank_deficient_and_gradcheck() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-11 } else { 1e-4 };

        // 1. Overdetermined 4x2 full rank: normal equations A^T (A X - B) == 0
        let a_over = make_tensor(&[1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0], &[4, 2], dtype)?;
        let b_over = make_tensor(&[1.1, 1.9, 3.2, 3.8], &[4], dtype)?;
        let res_over = lstsq(&a_over, &b_over, None)?;
        assert_eq!(res_over.solution.dims(), &[2]);
        assert_eq!(res_over.residuals.dims(), &[] as &[usize]);
        assert_eq!(res_over.rank.dtype(), DType::I64);
        assert_eq!(res_over.rank.item_i64()?, 2);
        assert_eq!(res_over.singular_values.dims(), &[2]);

        let r_vec = a_over
            .matmul(&res_over.solution.unsqueeze(-1)?)?
            .squeeze_dim(-1)?
            .sub(&b_over)?;
        let normal = a_over.transpose(0, 1)?.matmul(&r_vec.unsqueeze(-1)?)?;
        assert_close_f64("lstsq_over.normal", &normal.to_f64_vec()?, &[0.0, 0.0], tol);
        let exp_res = r_vec.mul(&r_vec)?.sum_dims(&[], false)?.to_f64_vec()?;
        assert_close_f64(
            "lstsq_over.residuals",
            &res_over.residuals.to_f64_vec()?,
            &exp_res,
            tol,
        );

        // 2. Underdetermined 2x4: minimum-norm exact fit A X == B, residuals empty [0]
        let a_under = make_tensor(&[1.0, 2.0, -1.0, 0.5, 0.5, -1.0, 2.0, 1.5], &[2, 4], dtype)?;
        let b_under = make_tensor(&[3.0, -1.0, 2.0, 4.0], &[2, 2], dtype)?;
        let res_under = lstsq(&a_under, &b_under, None)?;
        assert_eq!(res_under.solution.dims(), &[4, 2]);
        assert_eq!(res_under.residuals.dims(), &[0]);
        assert_eq!(res_under.rank.item_i64()?, 2);
        assert_close_f64(
            "lstsq_under.fit",
            &a_under.matmul(&res_under.solution)?.to_f64_vec()?,
            &b_under.to_f64_vec()?,
            tol,
        );

        // 3. Rank-deficient 3x2 (col2 = 2 * col1): rank == 1, residuals empty [0]
        let a_rd = make_tensor(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], dtype)?;
        let b_rd = make_tensor(&[5.0, 10.0, 15.0], &[3], dtype)?;
        let res_rd = lstsq(&a_rd, &b_rd, None)?;
        assert_eq!(res_rd.rank.item_i64()?, 1);
        assert_eq!(res_rd.residuals.dims(), &[0]);
        // Minimum-norm solution to x1 + 2*x2 = 5 is x = [1, 2]
        assert_close_f64(
            "lstsq_rd.min_norm",
            &res_rd.solution.to_f64_vec()?,
            &[1.0, 2.0],
            tol,
        );
    }

    // Gradcheck for lstsq (solution + residuals)
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(
        &[1.0, 0.5, 0.8, 1.7, -0.4, 1.2, 0.9, -0.6],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let b = Tensor::from_f64(
        &[1.1, -0.4, 2.3, 0.7, -1.2, 0.9, 0.5, 1.4],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let r = lstsq(&xs[0], &xs[1], None)?;
            r.solution
                .sum_dims(&[], false)?
                .add(&r.residuals.sum_dims(&[], false)?)
        },
        &[&a, &b],
        cfg,
    )?;
    Ok(())
}

#[test]
fn cond_preserves_nan_pinv_second_order_and_lstsq_negative_rcond() -> FireResult<()> {
    // 1) cond preserves genuine NaN inputs while still returning +Inf for singular non-NaN inputs.
    let mat_batch = Tensor::from_f64(
        &[
            1.0,
            2.0,
            2.0,
            4.0, // batch 0: singular -> +Inf
            1.0,
            f64::NAN,
            0.0,
            1.0, // batch 1: genuine NaN -> NaN
        ],
        &[2, 2, 2],
        Device::Cpu,
    )?;
    for ord in [MatrixNormOrd::Fro, MatrixNormOrd::One, MatrixNormOrd::Inf] {
        let c = cond(&mat_batch, Some(ord))?.to_f64_vec()?;
        assert!(
            c[0].is_infinite() && c[0].is_sign_positive(),
            "cond({ord:?}) singular batch[0] should be +Inf, got {}",
            c[0]
        );
        assert!(
            c[1].is_nan(),
            "cond({ord:?}) NaN batch[1] must preserve NaN, got {}",
            c[1]
        );
    }

    // 2) PinvBackward 2nd-order create_graph=true propagates d(pinvA)/dA accurately (square, tall, wide).
    let cases: &[(&str, &[f64], &[usize])] = &[
        ("square", &[2.0, 0.5, -0.3, 1.8], &[2, 2]),
        ("tall", &[1.2, -0.5, 0.7, 1.8, -0.9, 0.4], &[3, 2]),
        ("wide", &[1.5, -0.3, 0.8, -0.6, 1.4, -0.7], &[2, 3]),
    ];
    let eps = 1e-6_f64;
    for &(label, vals, shape) in cases {
        let w_out: Vec<f64> = (0..vals.len())
            .map(|i| ((i as f64) * 0.53 + 0.2).cos())
            .collect();
        let v_in: Vec<f64> = (0..vals.len())
            .map(|i| ((i as f64) * 0.37 - 0.1).sin())
            .collect();
        let out_shape = [shape[1], shape[0]];
        let w_t = Tensor::from_f64(&w_out, &out_shape, Device::Cpu)?;
        let v_t = Tensor::from_f64(&v_in, shape, Device::Cpu)?;

        let a = Tensor::from_f64(vals, shape, Device::Cpu)?.with_requires_grad(true);
        let y = pinv(&a, None, None, None)?
            .mul(&w_t)?
            .sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&a), None, false, true, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing pinv g1".into()))?;
        let g2 = grad_ext(
            &[g1.mul(&v_t)?.sum_dims(&[], false)?],
            std::slice::from_ref(&a),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing pinv g2".into()))?;

        let mut expected = vec![0.0_f64; vals.len()];
        for i in 0..vals.len() {
            let mut xp = vals.to_vec();
            let mut xm = vals.to_vec();
            xp[i] += eps;
            xm[i] -= eps;
            let ap = Tensor::from_f64(&xp, shape, Device::Cpu)?.with_requires_grad(true);
            let am = Tensor::from_f64(&xm, shape, Device::Cpu)?.with_requires_grad(true);
            let gp = grad_ext(
                &[pinv(&ap, None, None, None)?
                    .mul(&w_t)?
                    .sum_dims(&[], false)?],
                &[ap],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing pinv gp".into()))?
                .to_f64_vec()?;
            let gm = grad_ext(
                &[pinv(&am, None, None, None)?
                    .mul(&w_t)?
                    .sum_dims(&[], false)?],
                &[am],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing pinv gm".into()))?
                .to_f64_vec()?;
            let fp: f64 = gp.iter().zip(&v_in).map(|(p, v)| p * v).sum();
            let fm: f64 = gm.iter().zip(&v_in).map(|(m, v)| m * v).sum();
            expected[i] = (fp - fm) / (2.0 * eps);
        }
        assert_close_f64(
            &format!("pinv.g2.{label}"),
            &g2.to_f64_vec()?,
            &expected,
            1e-5,
        );
    }

    // 3) LstsqBackward normalizes negative rcond (e.g. -1.0) to default tolerance (matching rcond=None).
    let a_rd_neg = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let b_rd_neg =
        Tensor::from_f64(&[5.0, 10.0, 15.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let res_neg = lstsq(&a_rd_neg, &b_rd_neg, Some(-1.0))?;
    let grads_neg = grad_ext(
        &[res_neg.solution.sum_dims(&[], false)?],
        &[a_rd_neg, b_rd_neg],
        None,
        false,
        false,
        false,
    )?;

    let a_rd_def = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let b_rd_def =
        Tensor::from_f64(&[5.0, 10.0, 15.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let res_def = lstsq(&a_rd_def, &b_rd_def, None)?;
    let grads_def = grad_ext(
        &[res_def.solution.sum_dims(&[], false)?],
        &[a_rd_def, b_rd_def],
        None,
        false,
        false,
        false,
    )?;
    assert_close_f64(
        "lstsq.neg_rcond.ga",
        &grads_neg[0]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing ga".into()))?
            .to_f64_vec()?,
        &grads_def[0]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing ga def".into()))?
            .to_f64_vec()?,
        1e-12,
    );
    assert_close_f64(
        "lstsq.neg_rcond.gb",
        &grads_neg[1]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing gb".into()))?
            .to_f64_vec()?,
        &grads_def[1]
            .as_ref()
            .ok_or_else(|| FireError::InvalidArgument("missing gb def".into()))?
            .to_f64_vec()?,
        1e-12,
    );
    Ok(())
}

#[test]
fn inv_ex_create_graph_with_singular_batch_slice() -> FireResult<()> {
    // Batch 0: well-conditioned invertible 2x2 matrix.
    // Batch 1: singular 2x2 matrix (row 1 = 2 * row 0).
    let vals = [2.0f64, 0.5, -0.3, 1.8, 1.0, 2.0, 2.0, 4.0];
    let w = Tensor::from_f64(&[0.6, -0.4, 0.9, 1.2], &[1, 2, 2], Device::Cpu)?;
    let v = Tensor::from_f64(&[0.5, 0.8, -0.7, 0.3], &[1, 2, 2], Device::Cpu)?;

    let a = Tensor::from_f64(&vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
    let (ainv, info) = inv_ex(&a)?;
    assert_eq!(info.to_i32_vec()?[0], 0);
    assert!(info.to_i32_vec()?[1] > 0);

    let y = ainv.narrow(0, 0, 1)?.mul(&w)?.sum_dims(&[], false)?;
    let g1 = grad_ext(&[y], std::slice::from_ref(&a), None, false, true, false)?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing inv_ex g1".into()))?;
    assert!(g1.requires_grad());

    let g2 = grad_ext(
        &[g1.narrow(0, 0, 1)?.mul(&v)?.sum_dims(&[], false)?],
        std::slice::from_ref(&a),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .ok_or_else(|| FireError::InvalidArgument("missing inv_ex g2".into()))?
        .narrow(0, 0, 1)?
        .to_f64_vec()?;

    let eps = 1e-6_f64;
    let mut expected = vec![0.0_f64; 4];
    let v_vec = v.to_f64_vec()?;
    for i in 0..4 {
        let mut xp = vals;
        let mut xm = vals;
        xp[i] += eps;
        xm[i] -= eps;
        let ap = Tensor::from_f64(&xp, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let am = Tensor::from_f64(&xm, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let gp = grad_ext(
            &[inv_ex(&ap)?
                .0
                .narrow(0, 0, 1)?
                .mul(&w)?
                .sum_dims(&[], false)?],
            &[ap],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing inv_ex gp".into()))?
            .narrow(0, 0, 1)?
            .to_f64_vec()?;
        let gm = grad_ext(
            &[inv_ex(&am)?
                .0
                .narrow(0, 0, 1)?
                .mul(&w)?
                .sum_dims(&[], false)?],
            &[am],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing inv_ex gm".into()))?
            .narrow(0, 0, 1)?
            .to_f64_vec()?;
        let fp: f64 = gp.iter().zip(&v_vec).map(|(p, vi)| p * vi).sum();
        let fm: f64 = gm.iter().zip(&v_vec).map(|(m, vi)| m * vi).sum();
        expected[i] = (fp - fm) / (2.0 * eps);
    }
    assert_close_f64("inv_ex.g2.slice0", &g2, &expected, 1e-5);
    Ok(())
}
