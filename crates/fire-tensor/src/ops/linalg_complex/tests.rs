use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{grad, grad_ext, no_grad};
use crate::ops::complex_fft::{complex, imag, real};
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::ops::linalg_complex::{adjoint, eig, eigvals};
use crate::ops::linalg_full::{
    cholesky, cond, det, eigh, eigvalsh, inv, inv_ex, lstsq, lu, lu_factor, lu_solve, matrix_norm,
    pinv, qr, slogdet, solve, solve_triangular, svd, svdvals, MatrixNormOrd, QrMode,
};
use crate::tensor::Tensor;

fn assert_c128_close(label: &str, got: &[(f64, f64)], expected: &[(f64, f64)], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&(gr, gi), &(er, ei))) in got.iter().zip(expected).enumerate() {
        let err = (gr - er).hypot(gi - ei);
        assert!(
            err <= tol,
            "{label}[{i}]: got ({gr:.10e}, {gi:.10e}), expected ({er:.10e}, {ei:.10e}), diff={err:.3e} > tol={tol:.3e}"
        );
    }
}

fn assert_f64_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        let err = (g - e).abs();
        assert!(
            err <= tol,
            "{label}[{i}]: got {g:.10e}, expected {e:.10e}, diff={err:.3e} > tol={tol:.3e}"
        );
    }
}

/// Finite-difference Wirtinger gradcheck for a scalar real loss `f(re, im) -> F64 scalar`
/// where `z = complex(re, im)` is passed into the complex operation under test.
fn complex_gradcheck<F>(
    label: &str,
    data: &[(f64, f64)],
    shape: &[usize],
    eps: f64,
    tol: f64,
    f: F,
) -> FireResult<()>
where
    F: Fn(&Tensor) -> FireResult<Tensor>,
{
    let re_vals: Vec<f64> = data.iter().map(|&(r, _)| r).collect();
    let im_vals: Vec<f64> = data.iter().map(|&(_, i)| i).collect();
    let re = Tensor::from_f64(&re_vals, shape, Device::Cpu)?.with_requires_grad(true);
    let im = Tensor::from_f64(&im_vals, shape, Device::Cpu)?.with_requires_grad(true);
    let z = complex(&re, &im)?;
    let loss = f(&z)?;
    let grads = grad(&[&loss], &[&re, &im], None, false, false)?;
    let ga_re = grads[0].as_ref().expect("re grad").to_f64_vec()?;
    let ga_im = grads[1].as_ref().expect("im grad").to_f64_vec()?;

    let eval = |r: &[f64], i: &[f64]| -> FireResult<f64> {
        no_grad(|| {
            let tr = Tensor::from_f64(r, shape, Device::Cpu)?;
            let ti = Tensor::from_f64(i, shape, Device::Cpu)?;
            let tz = complex(&tr, &ti)?;
            Ok(f(&tz)?.to_f64_vec()?[0])
        })
    };

    let mut work_r = re_vals.clone();
    let mut work_i = im_vals.clone();
    for idx in 0..data.len() {
        work_r[idx] = re_vals[idx] + eps;
        let lp = eval(&work_r, &work_i)?;
        work_r[idx] = re_vals[idx] - eps;
        let lm = eval(&work_r, &work_i)?;
        work_r[idx] = re_vals[idx];
        let num_r = (lp - lm) / (2.0 * eps);
        let diff_r = (ga_re[idx] - num_r).abs();
        assert!(
            diff_r <= tol + 1e-3 * num_r.abs(),
            "{label} re[{idx}]: analytic={:.10e}, numeric={num_r:.10e}, diff={diff_r:.3e}",
            ga_re[idx]
        );

        work_i[idx] = im_vals[idx] + eps;
        let lp = eval(&work_r, &work_i)?;
        work_i[idx] = im_vals[idx] - eps;
        let lm = eval(&work_r, &work_i)?;
        work_i[idx] = im_vals[idx];
        let num_i = (lp - lm) / (2.0 * eps);
        let diff_i = (ga_im[idx] - num_i).abs();
        assert!(
            diff_i <= tol + 1e-3 * num_i.abs(),
            "{label} im[{idx}]: analytic={:.10e}, numeric={num_i:.10e}, diff={diff_i:.3e}",
            ga_im[idx]
        );
    }
    Ok(())
}

fn weighted_complex_loss(t: &Tensor) -> FireResult<Tensor> {
    let n = t.numel();
    let wr: Vec<f64> = (0..n)
        .map(|k| ((k as f64 + 1.0) * 0.61 + 0.3).sin())
        .collect();
    let wi: Vec<f64> = (0..n)
        .map(|k| ((k as f64 + 1.0) * 0.87 - 0.2).cos())
        .collect();
    let w = Tensor::from_c128(
        &wr.into_iter().zip(wi).collect::<Vec<_>>(),
        t.dims(),
        t.device(),
    )?;
    real(&t.mul(&w)?)?.sum_dims(&[], false)
}

#[test]
fn complex_matmul_forward_and_wirtinger_gradcheck_all_ranks() -> FireResult<()> {
    // 1. (1D, 1D) dot
    let a1 = [(1.0, 2.0), (-0.5, 0.7), (0.3, -1.1)];
    let b1 = [(0.4, -0.8), (1.2, 0.3), (-0.6, 0.5)];
    let tb1 = Tensor::from_c128(&b1, &[3], Device::Cpu)?;
    complex_gradcheck("matmul_1d_1d", &a1, &[3], 1e-6, 1e-5, |a| {
        weighted_complex_loss(&a.matmul(&tb1)?)
    })?;

    // 2. (1D, 2D) and (2D, 1D)
    let m23 = [
        (0.5, -0.2),
        (1.1, 0.4),
        (-0.3, 0.8),
        (0.9, 0.1),
        (-0.6, -0.5),
        (0.2, 0.7),
    ];
    let tm23 = Tensor::from_c128(&m23, &[2, 3], Device::Cpu)?;
    let tm32 = Tensor::from_c128(&m23, &[3, 2], Device::Cpu)?;
    complex_gradcheck("matmul_1d_2d_a", &a1, &[3], 1e-6, 1e-5, |a| {
        weighted_complex_loss(&a.matmul(&tm32)?)
    })?;
    complex_gradcheck("matmul_1d_2d_b", &m23, &[3, 2], 1e-6, 1e-5, |b| {
        let ta = Tensor::from_c128(&a1, &[3], Device::Cpu)?;
        weighted_complex_loss(&ta.matmul(b)?)
    })?;
    complex_gradcheck("matmul_2d_1d_a", &m23, &[2, 3], 1e-6, 1e-5, |a| {
        weighted_complex_loss(&a.matmul(&tb1)?)
    })?;
    complex_gradcheck("matmul_2d_1d_b", &b1, &[3], 1e-6, 1e-5, |b| {
        weighted_complex_loss(&tm23.matmul(b)?)
    })?;

    // 3. Batched broadcasting [2, 1, 2, 3] @ [1, 2, 3, 2] -> [2, 2, 2, 2]
    let a_b: Vec<(f64, f64)> = (0..12)
        .map(|i| ((i as f64) * 0.3 - 1.0, ((i as f64) * 0.5).cos()))
        .collect();
    let b_b: Vec<(f64, f64)> = (0..12)
        .map(|i| (((i as f64) * 0.7).sin(), (i as f64) * 0.2 - 0.8))
        .collect();
    let tb_b = Tensor::from_c128(&b_b, &[1, 2, 3, 2], Device::Cpu)?;
    let ta_b = Tensor::from_c128(&a_b, &[2, 1, 2, 3], Device::Cpu)?;
    complex_gradcheck("matmul_batched_a", &a_b, &[2, 1, 2, 3], 1e-6, 1e-5, |a| {
        weighted_complex_loss(&a.matmul(&tb_b)?)
    })?;
    complex_gradcheck("matmul_batched_b", &b_b, &[1, 2, 3, 2], 1e-6, 1e-5, |b| {
        weighted_complex_loss(&ta_b.matmul(b)?)
    })?;

    // 4. Complex64 forward check + dtype mismatch rejection
    let c64_a = Tensor::from_c64(&[(1.0, 2.0), (3.0, -1.0)], &[1, 2], Device::Cpu)?;
    let c64_b = Tensor::from_c64(&[(2.0, 1.0), (-1.0, 4.0)], &[2, 1], Device::Cpu)?;
    let prod = c64_a.matmul(&c64_b)?;
    assert_eq!(prod.dtype(), DType::Complex64);
    // (1+2i)(2+i) + (3-i)(-1+4i) = (0+5i) + (1+13i) = 1 + 18i
    assert_c128_close("c64 matmul", &prod.to_c128_vec()?, &[(1.0, 18.0)], 1e-5);

    let f32_b = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
    assert!(matches!(
        c64_a.matmul(&f32_b),
        Err(FireError::DTypeMismatch(_))
    ));
    Ok(())
}

#[test]
fn eig_and_eigvals_real_and_complex_forward_and_gradcheck() -> FireResult<()> {
    // 1. Real 2x2 rotation/shear matrix with complex conjugate eigenvalues:
    // [[1, -2], [3, 1]] => eigenvalues 1 +- i*sqrt(6)
    let rot_data = [1.0f64, -2.0, 3.0, 1.0];
    let a_real = Tensor::from_f64(&rot_data, &[2, 2], Device::Cpu)?;
    let (w, v) = eig(&a_real)?;
    assert_eq!(w.dtype(), DType::Complex128);
    assert_eq!(v.dtype(), DType::Complex128);
    assert_eq!(w.dims(), &[2]);
    assert_eq!(v.dims(), &[2, 2]);
    // Verify A @ V == V @ diag(W)
    let a_c = complex(&a_real, &Tensor::zeros_like(&a_real)?)?;
    let lhs = a_c.matmul(&v)?;
    let rhs = v.mul(&w.unsqueeze(-2)?)?;
    assert_c128_close(
        "eig real AV == VW",
        &lhs.to_c128_vec()?,
        &rhs.to_c128_vec()?,
        1e-11,
    );

    let w_only = eigvals(&a_real)?;
    assert_eq!(w_only.dtype(), DType::Complex128);
    assert_c128_close(
        "eigvals matches eig",
        &w_only.to_c128_vec()?,
        &w.to_c128_vec()?,
        1e-11,
    );

    // F32 -> Complex64 check
    let a_f32 = Tensor::from_f32(&[1.0, -2.0, 3.0, 1.0], &[2, 2], Device::Cpu)?;
    let (wf, vf) = a_f32.eig()?;
    assert_eq!(wf.dtype(), DType::Complex64);
    assert_eq!(vf.dtype(), DType::Complex64);

    // 2. Real F64 gradcheck on eigvals & eig (gauge-invariant losses)
    let a_rc = Tensor::from_f64(
        &[2.3, -1.1, 0.5, 0.8, 1.4, -0.9, -0.4, 1.2, -0.7],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let ev = eigvals(&xs[0])?;
            let r = real(&ev)?;
            let im = imag(&ev)?;
            r.square()?.add(&im.square()?)?.sum_dims(&[], false)
        },
        &[&a_rc],
        GradcheckConfig {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        },
    )?;
    gradcheck(
        |xs| {
            let (ew, ev) = eig(&xs[0])?;
            // Gauge-invariant loss depending on BOTH eigenvalues and eigenvectors:
            // sum_j |w_j|^2 + sum_{i,j} |v_{ij}|^4  (phase-invariant per eigenvector column!)
            let w_term = ew.abs()?.square()?.sum_dims(&[], false)?;
            let v_abs2 = ev.abs()?.square()?;
            let v_term = v_abs2.square()?.sum_dims(&[], false)?;
            w_term.add(&v_term)
        },
        &[&a_rc],
        GradcheckConfig {
            eps: 1e-6,
            atol: 1e-4,
            rtol: 1e-3,
        },
    )?;

    // 3. Complex128 eig & eigvals forward + Wirtinger gradcheck (distinct eigenvalues)
    let c_mat = [
        (2.1, 0.4),
        (-0.6, 0.8),
        (0.3, -0.5),
        (0.5, -0.3),
        (-1.2, 0.9),
        (0.7, 0.2),
        (-0.4, 0.6),
        (0.2, -0.7),
        (0.8, -1.3),
    ];
    let tc = Tensor::from_c128(&c_mat, &[3, 3], Device::Cpu)?;
    let (cw, cv) = eig(&tc)?;
    let lhs_c = tc.matmul(&cv)?;
    let rhs_c = cv.mul(&cw.unsqueeze(-2)?)?;
    assert_c128_close(
        "eig complex AV == VW",
        &lhs_c.to_c128_vec()?,
        &rhs_c.to_c128_vec()?,
        1e-11,
    );

    complex_gradcheck("eigvals_c128", &c_mat, &[3, 3], 1e-6, 1e-4, |a| {
        let ew = eigvals(a)?;
        let r = real(&ew)?;
        let im = imag(&ew)?;
        // Symmetric smooth real function of eigenvalues (invariant to ordering)
        r.square()?
            .mul(&r)?
            .add(&im.square()?)?
            .sum_dims(&[], false)
    })?;
    complex_gradcheck("eig_c128_wv", &c_mat, &[3, 3], 1e-6, 1e-4, |a| {
        let (ew, ev) = eig(a)?;
        let w_term = ew.abs()?.square()?.sum_dims(&[], false)?;
        let v_abs2 = ev.abs()?.square()?;
        let v_term = v_abs2.square()?.sum_dims(&[], false)?;
        w_term.add(&v_term)
    })?;

    // 4. Non-square & rank < 2 ShapeMismatch error & Meta device
    let non_sq = Tensor::from_c64(&[(1.0, 0.0); 6], &[2, 3], Device::Cpu)?;
    assert!(matches!(eig(&non_sq), Err(FireError::ShapeMismatch(_))));
    assert!(matches!(eigvals(&non_sq), Err(FireError::ShapeMismatch(_))));
    let vec_1d = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
    assert!(matches!(eig(&vec_1d), Err(FireError::ShapeMismatch(_))));
    assert!(matches!(eigvals(&vec_1d), Err(FireError::ShapeMismatch(_))));
    let meta_a = Tensor::zeros(&[2, 3, 3], DType::F32, Device::Meta)?;
    let (mw, mv) = eig(&meta_a)?;
    assert_eq!(mw.device(), Device::Meta);
    assert_eq!(mw.dtype(), DType::Complex64);
    assert_eq!(mw.dims(), &[2, 3]);
    assert_eq!(mv.dims(), &[2, 3, 3]);
    Ok(())
}

#[test]
fn complex_linalg_full_suite_forward_dtypes_and_gradchecks() -> FireResult<()> {
    // Non-singular 3x3 complex matrix
    let a_data = [
        (2.2, 0.5),
        (-0.4, 0.7),
        (0.3, -0.2),
        (0.6, -0.3),
        (1.9, -0.8),
        (-0.5, 0.4),
        (-0.2, 0.6),
        (0.4, 0.3),
        (2.5, 0.9),
    ];
    let b_data = [
        (1.0, -0.5),
        (0.3, 0.8),
        (-0.7, 0.4),
        (0.9, 0.2),
        (0.5, -1.1),
        (-0.2, 0.6),
    ];
    let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?;
    let b = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;

    // 1. Cholesky (Hermitian PD: H = A^H @ A + 0.5 I)
    let h_t = no_grad(|| -> FireResult<Tensor> {
        let eye = Tensor::from_c128(
            &[
                (0.5, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.5, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.5, 0.0),
            ],
            &[3, 3],
            Device::Cpu,
        )?;
        adjoint(&a)?.matmul(&a)?.add(&eye)
    })?;
    let l_chol = cholesky(&h_t, false)?;
    let u_chol = cholesky(&h_t, true)?;
    assert_eq!(l_chol.dtype(), DType::Complex128);
    assert_c128_close(
        "cholesky L L^H == H",
        &l_chol.matmul(&adjoint(&l_chol)?)?.to_c128_vec()?,
        &h_t.to_c128_vec()?,
        1e-11,
    );
    assert_c128_close(
        "cholesky U^H U == H",
        &adjoint(&u_chol)?.matmul(&u_chol)?.to_c128_vec()?,
        &h_t.to_c128_vec()?,
        1e-11,
    );
    // Cholesky Wirtinger gradcheck on Hermitian input built via 0.5*(Z + Z^H) + 4*I
    for upper in [false, true] {
        complex_gradcheck("cholesky", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
            let eye4 = Tensor::from_c128(
                &[
                    (4.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (4.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (4.0, 0.0),
                ],
                &[3, 3],
                Device::Cpu,
            )?;
            let herm = z.add(&adjoint(z)?)?.mul(&half)?.add(&eye4)?;
            let fac = cholesky(&herm, upper)?;
            weighted_complex_loss(&fac)
        })?;
    }

    // 2. LU, lu_factor, lu_solve
    let (p, l, u) = lu(&a)?;
    assert_eq!(p.dtype(), DType::Complex128);
    assert_c128_close(
        "lu PLU == A",
        &p.matmul(&l)?.matmul(&u)?.to_c128_vec()?,
        &a.to_c128_vec()?,
        1e-11,
    );
    let (lu_fac, piv) = lu_factor(&a)?;
    assert_eq!(piv.dtype(), DType::I32);
    let x_lus = lu_solve(&lu_fac, &piv, &b, true, false)?;
    assert_c128_close(
        "lu_solve A X == B",
        &a.matmul(&x_lus)?.to_c128_vec()?,
        &b.to_c128_vec()?,
        1e-11,
    );
    complex_gradcheck("lu", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let (_, l_t, u_t) = lu(z)?;
        weighted_complex_loss(&l_t)?.add(&weighted_complex_loss(&u_t)?)
    })?;
    complex_gradcheck("lu_factor", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let (lf, _) = lu_factor(z)?;
        weighted_complex_loss(&lf)
    })?;
    complex_gradcheck("lu_solve_b", &b_data, &[3, 2], 1e-6, 1e-4, |zb| {
        let x = lu_solve(&lu_fac, &piv, zb, true, true)?;
        weighted_complex_loss(&x)
    })?;
    complex_gradcheck("lu_solve_lu", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
        let (lf, pv) = lu_factor(za)?;
        let x = lu_solve(&lf, &pv, &b, true, false)?;
        weighted_complex_loss(&x)
    })?;

    // 3. solve & solve_triangular
    let x_sol = solve(&a, &b)?;
    assert_c128_close(
        "solve A X == B",
        &a.matmul(&x_sol)?.to_c128_vec()?,
        &b.to_c128_vec()?,
        1e-11,
    );
    complex_gradcheck("solve_a", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
        weighted_complex_loss(&solve(za, &b)?)
    })?;
    complex_gradcheck("solve_b", &b_data, &[3, 2], 1e-6, 1e-4, |zb| {
        weighted_complex_loss(&solve(&a, zb)?)
    })?;
    complex_gradcheck("solve_tri_upper", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
        weighted_complex_loss(&solve_triangular(za, &b, true, true, false)?)
    })?;
    complex_gradcheck(
        "solve_tri_lower_right",
        &a_data,
        &[3, 3],
        1e-6,
        1e-4,
        |za| {
            let bt = adjoint(&b)?;
            weighted_complex_loss(&solve_triangular(za, &bt, false, false, true)?)
        },
    )?;

    // 4. inv & inv_ex
    let a_inv = inv(&a)?;
    let (a_inv_ex, info) = inv_ex(&a)?;
    assert_eq!(info.dtype(), DType::I32);
    assert_eq!(info.to_i32_vec()?, vec![0]);
    assert_c128_close(
        "inv_ex == inv",
        &a_inv_ex.to_c128_vec()?,
        &a_inv.to_c128_vec()?,
        1e-12,
    );
    complex_gradcheck("inv", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
        weighted_complex_loss(&inv(za)?)
    })?;
    complex_gradcheck("inv_ex", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
        weighted_complex_loss(&inv_ex(za)?.0)
    })?;

    // 5. pinv (tall 3x2 and wide 2x3)
    let tall = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;
    let ptall = pinv(&tall, None, None, None)?;
    assert_eq!(ptall.dims(), &[2, 3]);
    assert_c128_close(
        "pinv A A^+ A == A",
        &tall.matmul(&ptall)?.matmul(&tall)?.to_c128_vec()?,
        &tall.to_c128_vec()?,
        1e-11,
    );
    complex_gradcheck("pinv_tall", &b_data, &[3, 2], 1e-6, 1e-4, |z| {
        weighted_complex_loss(&pinv(z, None, None, None)?)
    })?;
    complex_gradcheck("pinv_wide", &b_data, &[2, 3], 1e-6, 1e-4, |z| {
        weighted_complex_loss(&pinv(z, None, None, None)?)
    })?;

    // 6. qr (square, tall, wide)
    let (q, r) = qr(&a, QrMode::Reduced)?;
    assert_c128_close(
        "qr Q R == A",
        &q.matmul(&r)?.to_c128_vec()?,
        &a.to_c128_vec()?,
        1e-11,
    );
    // Gauge-invariant loss on QR: sum(|Q|^4) + sum(|R|^2)
    complex_gradcheck("qr_square", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let (qt, rt) = qr(z, QrMode::Reduced)?;
        let q_term = qt.abs()?.square()?.square()?.sum_dims(&[], false)?;
        let r_term = rt.abs()?.square()?.sum_dims(&[], false)?;
        q_term.add(&r_term)
    })?;
    complex_gradcheck("qr_wide", &b_data, &[2, 3], 1e-6, 1e-4, |z| {
        let (qt, rt) = qr(z, QrMode::Reduced)?;
        let q_term = qt.abs()?.square()?.square()?.sum_dims(&[], false)?;
        let r_term = rt.abs()?.square()?.sum_dims(&[], false)?;
        q_term.add(&r_term)
    })?;

    // 7. svd & svdvals (REAL F64 singular values + complex phase-coupled U @ Vh gradcheck!)
    let (u_s, s_s, vh_s) = svd(&a, false)?;
    assert_eq!(u_s.dtype(), DType::Complex128);
    assert_eq!(s_s.dtype(), DType::F64);
    assert_eq!(vh_s.dtype(), DType::Complex128);
    let sv_only = svdvals(&a)?;
    assert_eq!(sv_only.dtype(), DType::F64);
    assert_f64_close(
        "svdvals == svd.s",
        &sv_only.to_f64_vec()?,
        &s_s.to_f64_vec()?,
        1e-11,
    );
    // U @ Vh is phase-gauge-invariant AND exercises the complex diagonal j_term!
    complex_gradcheck("svd_uvh_phase", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let (ut, st, vht) = svd(z, false)?;
        let polar_factor = ut.matmul(&vht)?;
        let s_term = st.square()?.sum_dims(&[], false)?;
        weighted_complex_loss(&polar_factor)?.add(&s_term)
    })?;
    complex_gradcheck("svd_tall", &b_data, &[3, 2], 1e-6, 1e-4, |z| {
        let (ut, st, vht) = svd(z, false)?;
        weighted_complex_loss(&ut.matmul(&vht)?)?.add(&st.sum_dims(&[], false)?)
    })?;
    complex_gradcheck("svdvals", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let st = svdvals(z)?;
        st.square()?.sum_dims(&[], false)
    })?;

    // 8. eigh & eigvalsh (REAL F64 eigenvalues)
    let (ew_h, ev_h) = eigh(&h_t, 'L')?;
    assert_eq!(ew_h.dtype(), DType::F64);
    assert_eq!(ev_h.dtype(), DType::Complex128);
    let ewh_only = eigvalsh(&h_t, 'U')?;
    assert_eq!(ewh_only.dtype(), DType::F64);
    assert_f64_close(
        "eigvalsh == eigh.w",
        &ewh_only.to_f64_vec()?,
        &ew_h.to_f64_vec()?,
        1e-11,
    );
    complex_gradcheck("eigh", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
        let herm = z.add(&adjoint(z)?)?.mul(&half)?;
        let (w_t, v_t) = eigh(&herm, 'L')?;
        let w_term = w_t.square()?.sum_dims(&[], false)?;
        let v_term = v_t.abs()?.square()?.square()?.sum_dims(&[], false)?;
        w_term.add(&v_term)
    })?;
    complex_gradcheck("eigvalsh", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
        let herm = z.add(&adjoint(z)?)?.mul(&half)?;
        eigvalsh(&herm, 'U')?.square()?.sum_dims(&[], false)
    })?;

    // 9. det & slogdet (sign Complex + logabsdet REAL F64)
    let d_val = det(&a)?;
    let (sgn, logabs) = slogdet(&a)?;
    assert_eq!(d_val.dtype(), DType::Complex128);
    assert_eq!(sgn.dtype(), DType::Complex128);
    assert_eq!(logabs.dtype(), DType::F64);
    let recon_det = sgn.mul(&logabs.exp()?)?;
    assert_c128_close(
        "slogdet recon == det",
        &recon_det.to_c128_vec()?,
        &d_val.to_c128_vec()?,
        1e-11,
    );
    complex_gradcheck("det", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        weighted_complex_loss(&det(z)?)
    })?;
    complex_gradcheck("slogdet_both", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        let (s_t, l_t) = slogdet(z)?;
        weighted_complex_loss(&s_t)?.add(&l_t)
    })?;

    // 10. matrix_norm & cond (ALL return REAL F32/F64)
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
        let nrm = matrix_norm(&a, ord, (-2, -1), false)?;
        assert_eq!(
            nrm.dtype(),
            DType::F64,
            "matrix_norm({ord:?}) must be real F64"
        );
    }
    complex_gradcheck("matrix_norm_fro", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        matrix_norm(z, MatrixNormOrd::Fro, (-2, -1), false)
    })?;
    complex_gradcheck("matrix_norm_nuc", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
        matrix_norm(z, MatrixNormOrd::Nuc, (-2, -1), false)
    })?;
    let c2 = cond(&a, None)?;
    let cfro = cond(&a, Some(MatrixNormOrd::Fro))?;
    assert_eq!(c2.dtype(), DType::F64);
    assert_eq!(cfro.dtype(), DType::F64);
    complex_gradcheck("cond_two", &a_data, &[3, 3], 1e-6, 1e-4, |z| cond(z, None))?;

    // 11. lstsq (solution Complex, residuals REAL, rank I64, singular_values REAL)
    let over_a = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;
    let over_b = Tensor::from_c128(&[(1.0, 0.2), (-0.5, 0.7), (0.3, -0.4)], &[3], Device::Cpu)?;
    let ls = lstsq(&over_a, &over_b, None)?;
    assert_eq!(ls.solution.dtype(), DType::Complex128);
    assert_eq!(ls.residuals.dtype(), DType::F64);
    assert_eq!(ls.rank.dtype(), DType::I64);
    assert_eq!(ls.singular_values.dtype(), DType::F64);
    assert_eq!(ls.rank.to_i64_vec()?, vec![2]);
    complex_gradcheck("lstsq_a", &b_data, &[3, 2], 1e-6, 1e-4, |za| {
        let res = lstsq(za, &over_b, None)?;
        weighted_complex_loss(&res.solution)?
            .add(&res.residuals.sum_dims(&[], false)?)?
            .add(&res.singular_values.sum_dims(&[], false)?)
    })?;
    complex_gradcheck(
        "lstsq_b",
        &[(1.0, 0.2), (-0.5, 0.7), (0.3, -0.4)],
        &[3],
        1e-6,
        1e-4,
        |zb| {
            let res = lstsq(&over_a, zb, None)?;
            weighted_complex_loss(&res.solution)?.add(&res.residuals.sum_dims(&[], false)?)
        },
    )?;

    // 12. Complex64 return dtypes sanity
    let a64 = Tensor::from_c64(
        &[(2.0, 0.0), (0.5, 0.5), (0.5, -0.5), (3.0, 0.0)],
        &[2, 2],
        Device::Cpu,
    )?;
    assert_eq!(svdvals(&a64)?.dtype(), DType::F32);
    assert_eq!(eigvalsh(&a64, 'L')?.dtype(), DType::F32);
    assert_eq!(eigh(&a64, 'L')?.0.dtype(), DType::F32);
    assert_eq!(eigh(&a64, 'L')?.1.dtype(), DType::Complex64);
    assert_eq!(slogdet(&a64)?.0.dtype(), DType::Complex64);
    assert_eq!(slogdet(&a64)?.1.dtype(), DType::F32);
    assert_eq!(
        matrix_norm(&a64, MatrixNormOrd::Two, (-2, -1), false)?.dtype(),
        DType::F32
    );
    assert_eq!(cond(&a64, None)?.dtype(), DType::F32);

    // 13. Singular complex det adjugate backward, singular inv_ex/slogdet/cond, batched & Meta
    // Rank-1 singular 2x2 complex matrix: [[1+i, 2+2i], [2-i, 4-2i]] (col 1 = 2 * col 0)
    let sing_data = [(1.0, 1.0), (2.0, 2.0), (2.0, -1.0), (4.0, -2.0)];
    let sing = Tensor::from_c128(&sing_data, &[2, 2], Device::Cpu)?;
    let (_, sing_info) = inv_ex(&sing)?;
    assert!(
        sing_info.to_i32_vec()?[0] > 0,
        "singular inv_ex must report info > 0"
    );
    let (s_sgn, s_log) = slogdet(&sing)?;
    assert_c128_close(
        "singular slogdet sign",
        &s_sgn.to_c128_vec()?,
        &[(0.0, 0.0)],
        1e-12,
    );
    assert_eq!(s_log.to_f64_vec()?[0], f64::NEG_INFINITY);
    assert!(cond(&sing, Some(MatrixNormOrd::Fro))?.to_f64_vec()?[0].is_infinite());
    complex_gradcheck(
        "det_singular_adjugate",
        &sing_data,
        &[2, 2],
        1e-6,
        1e-4,
        |z| weighted_complex_loss(&det(z)?),
    )?;

    // Batched [2, 2, 2] complex ops + Meta shape/dtype inference
    let bat = Tensor::from_c64(
        &[
            (2.0, 0.5),
            (-0.3, 0.4),
            (0.2, -0.5),
            (1.8, 0.2),
            (1.5, -0.3),
            (0.4, 0.1),
            (-0.2, 0.6),
            (2.2, -0.4),
        ],
        &[2, 2, 2],
        Device::Cpu,
    )?;
    let (bw, bv) = eig(&bat)?;
    assert_eq!(bw.dims(), &[2, 2]);
    assert_eq!(bv.dims(), &[2, 2, 2]);
    let (bu, bs, bvh) = svd(&bat, false)?;
    assert_eq!(bu.dims(), &[2, 2, 2]);
    assert_eq!(bs.dims(), &[2, 2]);
    assert_eq!(bs.dtype(), DType::F32);
    assert_eq!(bvh.dims(), &[2, 2, 2]);

    let ma = Tensor::zeros(&[2, 3, 3], DType::Complex64, Device::Meta)?;
    let mb = Tensor::zeros(&[2, 3, 2], DType::Complex64, Device::Meta)?;
    assert_eq!(cholesky(&ma, false)?.dtype(), DType::Complex64);
    assert_eq!(lu_factor(&ma)?.1.dtype(), DType::I32);
    assert_eq!(lu(&ma)?.0.dims(), &[2, 3, 3]);
    assert_eq!(solve(&ma, &mb)?.dims(), &[2, 3, 2]);
    assert_eq!(
        solve_triangular(&ma, &mb, true, true, false)?.dims(),
        &[2, 3, 2]
    );
    assert_eq!(inv(&ma)?.dtype(), DType::Complex64);
    assert_eq!(inv_ex(&ma)?.1.dims(), &[2]);
    assert_eq!(pinv(&ma, None, None, None)?.dtype(), DType::Complex64);
    assert_eq!(qr(&ma, QrMode::Reduced)?.0.dims(), &[2, 3, 3]);
    assert_eq!(svd(&ma, false)?.1.dtype(), DType::F32);
    assert_eq!(eigh(&ma, 'L')?.0.dtype(), DType::F32);
    assert_eq!(det(&ma)?.dims(), &[2]);
    assert_eq!(slogdet(&ma)?.1.dtype(), DType::F32);
    assert_eq!(
        matrix_norm(&ma, MatrixNormOrd::Fro, (-2, -1), false)?.dtype(),
        DType::F32
    );
    assert_eq!(cond(&ma, None)?.dtype(), DType::F32);
    let mls = lstsq(&ma, &mb, None)?;
    assert_eq!(mls.solution.dtype(), DType::Complex64);
    assert_eq!(mls.residuals.dtype(), DType::F32);
    assert_eq!(mls.rank.dtype(), DType::I64);
    assert_eq!(mls.singular_values.dtype(), DType::F32);
    Ok(())
}

#[test]
fn complex_qr_non_phase_invariant_gradcheck_square_tall_wide() -> FireResult<()> {
    // Explicit Complex128/F64 finite-difference gradcheck for non-phase-invariant losses
    // on Q, R, and (Q + R) across square (3x3), tall (4x3), and wide (3x4) matrices,
    // verifying the exact PyTorch/LAPACK real-diagonal-R gauge in ComplexQrBackward.
    let sq_3x3 = [
        (2.2, 0.5),
        (-0.4, 0.7),
        (0.3, -0.2),
        (0.6, -0.3),
        (1.9, -0.8),
        (-0.5, 0.4),
        (-0.2, 0.6),
        (0.4, 0.3),
        (2.5, 0.9),
    ];
    let tall_4x3 = [
        (1.4, -0.6),
        (0.3, 0.8),
        (-0.7, 0.2),
        (0.5, 0.9),
        (-1.2, 0.4),
        (0.8, -0.3),
        (-0.4, -0.7),
        (1.6, -0.5),
        (0.2, 1.1),
        (0.9, -0.2),
        (-0.6, 0.7),
        (1.3, 0.5),
    ];
    let wide_3x4 = [
        (1.7, 0.4),
        (-0.5, 0.9),
        (0.6, -0.3),
        (-0.2, 0.8),
        (0.4, -1.1),
        (1.8, 0.3),
        (-0.7, 0.5),
        (0.9, -0.6),
        (-0.3, 0.7),
        (0.5, -0.4),
        (1.5, 0.9),
        (-0.8, 0.2),
    ];

    type QrCase<'a> = (&'a str, &'a [(f64, f64)], &'a [usize]);
    let cases: &[QrCase<'_>] = &[
        ("square_3x3", &sq_3x3, &[3, 3]),
        ("tall_4x3", &tall_4x3, &[4, 3]),
        ("wide_3x4", &wide_3x4, &[3, 4]),
    ];

    for &(name, data, shape) in cases {
        // Verify forward real-nonnegative diagonal gauge on R.
        let t = Tensor::from_c128(data, shape, Device::Cpu)?;
        let (qf, rf) = qr(&t, QrMode::Reduced)?;
        assert_c128_close(
            &format!("qr_{name}_recon"),
            &qf.matmul(&rf)?.to_c128_vec()?,
            data,
            1e-11,
        );
        let r_diag = rf.diagonal(0, -2, -1)?.to_c128_vec()?;
        for (i, &(re, im)) in r_diag.iter().enumerate() {
            assert!(
                re >= 0.0 && im.abs() <= 1e-12,
                "qr_{name} R[{i},{i}] must be real >= 0, got ({re}, {im})"
            );
        }

        // Non-phase-invariant loss on R alone.
        complex_gradcheck(&format!("qr_{name}_r_only"), data, shape, 1e-6, 1e-4, |z| {
            let (_, rt) = qr(z, QrMode::Reduced)?;
            weighted_complex_loss(&rt)
        })?;
        // Non-phase-invariant loss on Q alone.
        complex_gradcheck(&format!("qr_{name}_q_only"), data, shape, 1e-6, 1e-4, |z| {
            let (qt, _) = qr(z, QrMode::Reduced)?;
            weighted_complex_loss(&qt)
        })?;
        // Non-phase-invariant combined loss on Q and R simultaneously.
        complex_gradcheck(
            &format!("qr_{name}_q_and_r"),
            data,
            shape,
            1e-6,
            1e-4,
            |z| {
                let (qt, rt) = qr(z, QrMode::Reduced)?;
                weighted_complex_loss(&qt)?.add(&weighted_complex_loss(&rt)?)
            },
        )?;
    }
    Ok(())
}

#[test]
fn complex_inv_ex_create_graph_with_singular_batch_slice() -> FireResult<()> {
    // Slice 0: well-conditioned invertible 2x2 complex matrix.
    // Slice 1: rank-1 singular 2x2 complex matrix (col 1 = 2 * col 0).
    let vals = [
        (2.0, 0.5),
        (-0.4, 0.7),
        (0.3, -0.6),
        (1.8, -0.3),
        (1.0, 1.0),
        (2.0, 2.0),
        (2.0, -1.0),
        (4.0, -2.0),
    ];
    let re_vals: Vec<f64> = vals.iter().map(|&(r, _)| r).collect();
    let im_vals: Vec<f64> = vals.iter().map(|&(_, i)| i).collect();
    let re = Tensor::from_f64(&re_vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
    let im = Tensor::from_f64(&im_vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
    let a = complex(&re, &im)?;
    let (ainv, info) = inv_ex(&a)?;
    assert_eq!(info.to_i32_vec()?[0], 0);
    assert!(info.to_i32_vec()?[1] > 0);

    // First-order grad with create_graph=true must NOT error on singular slice 1.
    // Extract slice 0 after real/imag projection so NarrowBackward operates on F64.
    let wr = Tensor::from_f64(&[0.6, -0.3, 0.8, 0.4], &[1, 2, 2], Device::Cpu)?;
    let wi = Tensor::from_f64(&[-0.5, 0.9, -0.2, 0.7], &[1, 2, 2], Device::Cpu)?;
    let loss = real(&ainv)?
        .narrow(0, 0, 1)?
        .mul(&wr)?
        .add(&imag(&ainv)?.narrow(0, 0, 1)?.mul(&wi)?)?
        .sum_dims(&[], false)?;
    let g1 = grad_ext(&[loss], &[re.clone(), im.clone()], None, false, true, false)?;
    let g1_re = g1[0].as_ref().expect("g1_re");
    let g1_im = g1[1].as_ref().expect("g1_im");
    assert!(g1_re.requires_grad());
    assert!(g1_im.requires_grad());

    // Second-order derivative wrt slice 0 must succeed and match finite differences.
    let w = Tensor::from_f64(&[0.7, -0.4, 0.3, 1.1], &[1, 2, 2], Device::Cpu)?;
    let h_loss = g1_re
        .narrow(0, 0, 1)?
        .mul(&w)?
        .sum_dims(&[], false)?
        .add(&g1_im.narrow(0, 0, 1)?.mul(&w)?.sum_dims(&[], false)?)?;
    let g2 = grad_ext(&[h_loss], &[re, im], None, false, false, false)?;
    let g2_re_slice0 = g2[0]
        .as_ref()
        .expect("g2_re")
        .narrow(0, 0, 1)?
        .to_f64_vec()?;
    let g2_im_slice0 = g2[1]
        .as_ref()
        .expect("g2_im")
        .narrow(0, 0, 1)?
        .to_f64_vec()?;

    let eval_g1_proj = |rv: &[f64], iv: &[f64]| -> FireResult<f64> {
        let tr = Tensor::from_f64(rv, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let ti = Tensor::from_f64(iv, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let tz = complex(&tr, &ti)?;
        let (ti_inv, _) = inv_ex(&tz)?;
        let l = real(&ti_inv)?
            .narrow(0, 0, 1)?
            .mul(&wr)?
            .add(&imag(&ti_inv)?.narrow(0, 0, 1)?.mul(&wi)?)?
            .sum_dims(&[], false)?;
        let gs = grad(&[&l], &[&tr, &ti], None, false, false)?;
        let gr = gs[0].as_ref().expect("gr").narrow(0, 0, 1)?.mul(&w)?;
        let gi = gs[1].as_ref().expect("gi").narrow(0, 0, 1)?.mul(&w)?;
        Ok(gr.add(&gi)?.sum_dims(&[], false)?.to_f64_vec()?[0])
    };

    let eps = 1e-6;
    for idx in 0..4 {
        let mut rp = re_vals.clone();
        let mut rm = re_vals.clone();
        rp[idx] += eps;
        rm[idx] -= eps;
        let fd_r = (eval_g1_proj(&rp, &im_vals)? - eval_g1_proj(&rm, &im_vals)?) / (2.0 * eps);
        assert!(
            (g2_re_slice0[idx] - fd_r).abs() <= 1e-4,
            "complex inv_ex g2_re[{idx}]: got {}, fd={fd_r}",
            g2_re_slice0[idx]
        );

        let mut ip = im_vals.clone();
        let mut im_v = im_vals.clone();
        ip[idx] += eps;
        im_v[idx] -= eps;
        let fd_i = (eval_g1_proj(&re_vals, &ip)? - eval_g1_proj(&re_vals, &im_v)?) / (2.0 * eps);
        assert!(
            (g2_im_slice0[idx] - fd_i).abs() <= 1e-4,
            "complex inv_ex g2_im[{idx}]: got {}, fd={fd_i}",
            g2_im_slice0[idx]
        );
    }
    Ok(())
}

#[test]
fn complex_phase_invariance_guards_svd_eig_and_eigh() -> FireResult<()> {
    let a_data = [
        (2.2, 0.5),
        (-0.4, 0.7),
        (0.3, -0.2),
        (0.6, -0.3),
        (1.9, -0.8),
        (-0.5, 0.4),
        (-0.2, 0.6),
        (0.4, 0.3),
        (2.5, 0.9),
    ];

    // 1. ComplexSvdBackward: reject phase-dependent losses on U, Vh, and U+Vh.
    for mode in 0..3 {
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let (u, _, vh) = svd(&a, false)?;
        let loss = match mode {
            0 => weighted_complex_loss(&u)?,
            1 => weighted_complex_loss(&vh)?,
            _ => weighted_complex_loss(&u)?.add(&weighted_complex_loss(&vh)?)?,
        };
        let err = grad(&[&loss], &[&a], None, false, false)
            .expect_err("expected phase-invariance error for SVD");
        assert!(
            matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("svd_backward: The singular vectors in U and Vh are not unique")),
            "unexpected SVD error for mode {mode}: {err:?}"
        );
    }
    // Phase-invariant U-only, Vh-only, and U@Vh losses must pass.
    {
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let (u, _, _) = svd(&a, false)?;
        let loss = u.abs()?.square()?.square()?.sum_dims(&[], false)?;
        assert!(grad(&[&loss], &[&a], None, false, false)?[0].is_some());
    }
    {
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let (_, _, vh) = svd(&a, false)?;
        let loss = vh.abs()?.square()?.square()?.sum_dims(&[], false)?;
        assert!(grad(&[&loss], &[&a], None, false, false)?[0].is_some());
    }

    // 2. EigBackward: reject phase-dependent V loss on both complex and real inputs.
    {
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let (_, v) = eig(&a)?;
        let loss = weighted_complex_loss(&v)?;
        let err = grad(&[&loss], &[&a], None, false, false)
            .expect_err("expected phase-invariance error for complex eig");
        assert!(matches!(err, FireError::InvalidArgument(_)));
    }
    {
        let a_real = Tensor::from_f64(&[1.0, -2.0, 3.0, 1.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let (_, v) = eig(&a_real)?;
        let loss = weighted_complex_loss(&v)?;
        let err = grad(&[&loss], &[&a_real], None, false, false)
            .expect_err("expected phase-invariance error for real eig with complex V");
        assert!(matches!(err, FireError::InvalidArgument(_)));
    }

    // 3. ComplexEighBackward: reject phase-dependent V loss on Hermitian matrix.
    {
        let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
        let herm = a.add(&adjoint(&a)?)?.mul(&half)?;
        let (_, v) = eigh(&herm, 'L')?;
        let loss = weighted_complex_loss(&v)?;
        let err = grad(&[&loss], &[&a], None, false, false)
            .expect_err("expected phase-invariance error for complex eigh");
        assert!(matches!(err, FireError::InvalidArgument(_)));
    }

    // 4. Meta device skips value-based phase check cleanly.
    {
        let ma = Tensor::zeros(&[3, 3], DType::Complex64, Device::Meta)?.with_requires_grad(true);
        let (mu, _, mvh) = svd(&ma, false)?;
        let ml = real(&mu)?
            .sum_dims(&[], false)?
            .add(&real(&mvh)?.sum_dims(&[], false)?)?;
        assert!(grad(&[&ml], &[&ma], None, false, false)?[0].is_some());

        let (_, mv) = eig(&ma)?;
        let ml_eig = real(&mv)?.sum_dims(&[], false)?;
        assert!(grad(&[&ml_eig], &[&ma], None, false, false)?[0].is_some());

        let (_, mvh_eigh) = eigh(&ma, 'L')?;
        let ml_eigh = real(&mvh_eigh)?.sum_dims(&[], false)?;
        assert!(grad(&[&ml_eigh], &[&ma], None, false, false)?[0].is_some());
    }
    Ok(())
}
