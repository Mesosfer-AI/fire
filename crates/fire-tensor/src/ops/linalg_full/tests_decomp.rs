use fire_types::{DType, Device, FireError, FireResult};

use super::*;
use crate::autograd::{grad, grad_ext};
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

pub(super) fn make_tensor(vals: &[f64], shape: &[usize], dtype: DType) -> FireResult<Tensor> {
    let t = Tensor::from_f64(vals, shape, Device::Cpu)?;
    if dtype == DType::F64 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}

pub(super) fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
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

pub(super) fn identity_vec(batch: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; batch * n * n];
    for b in 0..batch {
        for i in 0..n {
            out[b * n * n + i * n + i] = 1.0;
        }
    }
    out
}

pub(super) fn well_conditioned_2x3x3() -> Vec<f64> {
    vec![
        // Batch 0 (distinct row/col L1 sums so max/min matrix norms have no tie kink)
        2.15, -0.7, 0.4, //
        0.5, 1.8, -0.9, //
        -0.3, 0.6, 2.4, //
        // Batch 1
        1.7, 0.85, -0.5, //
        -0.6, 2.3, 0.4, //
        0.9, -0.2, 1.9,
    ]
}

fn spd_2x3x3() -> Vec<f64> {
    vec![
        // Batch 0: symmetric positive definite
        4.2, 0.8, -0.5, //
        0.8, 3.5, 0.6, //
        -0.5, 0.6, 2.9, //
        // Batch 1: symmetric positive definite
        5.1, -0.9, 0.4, //
        -0.9, 3.8, -0.7, //
        0.4, -0.7, 4.4,
    ]
}

#[test]
fn qr_modes_f32_f64_batched_and_lapack_sign() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };

        // Tall 4x3 matrix: verify Reduced, Complete, R modes and LAPACK sign on R[0, 0]
        let a_vals = vec![
            1.0, 2.0, -1.0, //
            2.0, -1.0, 3.0, //
            -2.0, 4.0, 1.0, //
            0.5, -1.5, 2.5,
        ];
        let a = make_tensor(&a_vals, &[4, 3], dtype)?;
        let (q_red, r_red) = qr(&a, QrMode::Reduced)?;
        assert_eq!(q_red.dims(), &[4, 3]);
        assert_eq!(r_red.dims(), &[3, 3]);
        assert_eq!(q_red.dtype(), dtype);
        assert_eq!(r_red.dtype(), dtype);

        // LAPACK geqrf sign convention: since a[0,0] = +1.0 >= 0, R[0,0] == -||col0|| < 0
        let r00 = r_red.to_f64_vec()?[0];
        let col0_norm = (1.0f64 + 4.0 + 4.0 + 0.25).sqrt();
        assert!(
            (r00 - (-col0_norm)).abs() < tol,
            "R[0,0]={r00}, exp={}",
            -col0_norm
        );

        // Reconstruct Q @ R == A and Q^T @ Q == I
        assert_close_f64(
            "qr_red.recon",
            &q_red.matmul(&r_red)?.to_f64_vec()?,
            &a_vals,
            tol,
        );
        assert_close_f64(
            "qr_red.ortho",
            &q_red.transpose(-2, -1)?.matmul(&q_red)?.to_f64_vec()?,
            &identity_vec(1, 3),
            tol,
        );

        let (q_comp, r_comp) = qr(&a, QrMode::Complete)?;
        assert_eq!(q_comp.dims(), &[4, 4]);
        assert_eq!(r_comp.dims(), &[4, 3]);
        assert_close_f64(
            "qr_comp.recon",
            &q_comp.matmul(&r_comp)?.to_f64_vec()?,
            &a_vals,
            tol,
        );
        assert_close_f64(
            "qr_comp.ortho",
            &q_comp.transpose(-2, -1)?.matmul(&q_comp)?.to_f64_vec()?,
            &identity_vec(1, 4),
            tol,
        );

        let (q_empty, r_only) = qr(&a, QrMode::R)?;
        assert_eq!(q_empty.dims(), &[0]);
        assert_eq!(r_only.dims(), &[3, 3]);
        assert_close_f64(
            "qr_r.match",
            &r_only.to_f64_vec()?,
            &r_red.to_f64_vec()?,
            tol,
        );

        // Wide 3x4 matrix
        let w_vals = vec![
            -1.5, 0.7, 2.1, -0.4, //
            0.8, 1.9, -1.2, 0.6, //
            1.1, -0.5, 0.9, 2.3,
        ];
        let w = make_tensor(&w_vals, &[3, 4], dtype)?;
        let (qw, rw) = qr(&w, QrMode::Reduced)?;
        assert_eq!(qw.dims(), &[3, 3]);
        assert_eq!(rw.dims(), &[3, 4]);
        assert_close_f64(
            "qr_wide.recon",
            &qw.matmul(&rw)?.to_f64_vec()?,
            &w_vals,
            tol,
        );

        // Batched [2, 3, 3]
        let b_vals = well_conditioned_2x3x3();
        let b = make_tensor(&b_vals, &[2, 3, 3], dtype)?;
        let (qb, rb) = qr(&b, QrMode::Reduced)?;
        assert_eq!(qb.dims(), &[2, 3, 3]);
        assert_eq!(rb.dims(), &[2, 3, 3]);
        assert_close_f64(
            "qr_batch.recon",
            &qb.matmul(&rb)?.to_f64_vec()?,
            &b_vals,
            tol,
        );
        assert_close_f64(
            "qr_batch.ortho",
            &qb.transpose(-2, -1)?.matmul(&qb)?.to_f64_vec()?,
            &identity_vec(2, 3),
            tol,
        );
    }
    Ok(())
}

#[test]
fn qr_gradcheck_f64() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // Tall 4x3 Reduced
    let a_tall = Tensor::from_f64(
        &[
            1.3, -0.7, 0.4, //
            0.6, 1.9, -0.8, //
            -0.5, 0.4, 2.2, //
            0.9, -1.1, 0.7,
        ],
        &[4, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (q, r) = qr(&xs[0], QrMode::Reduced)?;
            q.mul(&q)?
                .sum_dims(&[], false)?
                .add(&r.sum_dims(&[], false)?)
        },
        &[&a_tall],
        cfg,
    )?;

    // Square batched [2, 3, 3] Complete
    let a_batch = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (q, r) = qr(&xs[0], QrMode::Complete)?;
            q.add(&r)
        },
        &[&a_batch],
        cfg,
    )?;

    // Wide 2x4 Reduced
    let a_wide = Tensor::from_f64(
        &[1.2, -0.5, 0.8, 0.3, -0.4, 1.7, 0.6, -0.9],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (q, r) = qr(&xs[0], QrMode::Reduced)?;
            let q_term = q.matmul(&r)?;
            q_term.add(&r)
        },
        &[&a_wide],
        cfg,
    )?;

    // Error contracts: Complete with M > N and mode R reject backward
    let (qc, rc) = qr(&a_tall, QrMode::Complete)?;
    let err_comp = qc
        .sum_dims(&[], false)?
        .add(&rc.sum_dims(&[], false)?)?
        .backward();
    assert!(matches!(err_comp, Err(FireError::InvalidArgument(_))));

    let (_, rr) = qr(&a_tall, QrMode::R)?;
    let err_r = rr.sum_dims(&[], false)?.backward();
    assert!(matches!(err_r, Err(FireError::InvalidArgument(_))));

    Ok(())
}

#[test]
fn svd_and_svdvals_f32_f64_batched_tall_wide() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };

        // Tall 4x2 (reduced and full)
        let tall_vals = vec![1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1];
        let tall = make_tensor(&tall_vals, &[4, 2], dtype)?;
        let (u, s, vh) = svd(&tall, false)?;
        assert_eq!(u.dims(), &[4, 2]);
        assert_eq!(s.dims(), &[2]);
        assert_eq!(vh.dims(), &[2, 2]);
        let s_vec = s.to_f64_vec()?;
        assert!(s_vec[0] >= s_vec[1] && s_vec[1] >= 0.0);
        let recon = u.mul(&s.unsqueeze(-2)?)?.matmul(&vh)?;
        assert_close_f64("svd_tall.recon", &recon.to_f64_vec()?, &tall_vals, tol);
        assert_close_f64(
            "svd_tall.u_ortho",
            &u.transpose(-2, -1)?.matmul(&u)?.to_f64_vec()?,
            &identity_vec(1, 2),
            tol,
        );
        assert_close_f64(
            "svd_tall.vh_ortho",
            &vh.matmul(&vh.transpose(-2, -1)?)?.to_f64_vec()?,
            &identity_vec(1, 2),
            tol,
        );

        let (uf, sf, vhf) = svd(&tall, true)?;
        assert_eq!(uf.dims(), &[4, 4]);
        assert_eq!(sf.dims(), &[2]);
        assert_eq!(vhf.dims(), &[2, 2]);
        assert_close_f64(
            "svd_tall_full.u_ortho",
            &uf.transpose(-2, -1)?.matmul(&uf)?.to_f64_vec()?,
            &identity_vec(1, 4),
            tol,
        );
        assert_close_f64("svdvals_match", &svdvals(&tall)?.to_f64_vec()?, &s_vec, tol);

        // Wide 2x4 (reduced and full)
        let wide_vals = vec![1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9];
        let wide = make_tensor(&wide_vals, &[2, 4], dtype)?;
        let (uw, sw, vhw) = svd(&wide, false)?;
        assert_eq!(uw.dims(), &[2, 2]);
        assert_eq!(sw.dims(), &[2]);
        assert_eq!(vhw.dims(), &[2, 4]);
        let recon_w = uw.mul(&sw.unsqueeze(-2)?)?.matmul(&vhw)?;
        assert_close_f64("svd_wide.recon", &recon_w.to_f64_vec()?, &wide_vals, tol);
        let (_, _, vhw_full) = svd(&wide, true)?;
        assert_eq!(vhw_full.dims(), &[4, 4]);
        assert_close_f64(
            "svd_wide_full.vh_ortho",
            &vhw_full
                .matmul(&vhw_full.transpose(-2, -1)?)?
                .to_f64_vec()?,
            &identity_vec(1, 4),
            tol,
        );

        // Batched [2, 3, 3]
        let b_vals = well_conditioned_2x3x3();
        let b = make_tensor(&b_vals, &[2, 3, 3], dtype)?;
        let (ub, sb, vhb) = svd(&b, false)?;
        assert_eq!(ub.dims(), &[2, 3, 3]);
        assert_eq!(sb.dims(), &[2, 3]);
        assert_eq!(vhb.dims(), &[2, 3, 3]);
        let recon_b = ub.mul(&sb.unsqueeze(-2)?)?.matmul(&vhb)?;
        assert_close_f64("svd_batch.recon", &recon_b.to_f64_vec()?, &b_vals, tol);

        // Rank-deficient matrix (exact 0 singular value)
        let rd = make_tensor(
            &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
            &[3, 3],
            dtype,
        )?;
        let (urd, srd, vhrd) = svd(&rd, false)?;
        let srd_v = srd.to_f64_vec()?;
        assert!((srd_v[0] - 14.0).abs() < tol * 10.0);
        assert!(srd_v[1].abs() < tol * 10.0);
        assert!(srd_v[2].abs() < tol * 10.0);
        assert_close_f64(
            "svd_rank1.u_ortho",
            &urd.transpose(-2, -1)?.matmul(&urd)?.to_f64_vec()?,
            &identity_vec(1, 3),
            tol,
        );
        assert_close_f64(
            "svd_rank1.recon",
            &urd.mul(&srd.unsqueeze(-2)?)?.matmul(&vhrd)?.to_f64_vec()?,
            &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
            tol * 10.0,
        );
    }
    Ok(())
}

#[test]
fn svd_and_svdvals_gradcheck_f64() -> FireResult<()> {
    let cfg = GradcheckConfig::default();

    // Batched square [2, 3, 3]: full U, S, Vh gradients
    let a_sq = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (u, s, vh) = svd(&xs[0], false)?;
            let u_sq = u.mul(&u)?.sum_dims(&[], false)?;
            let s_sum = s.sum_dims(&[], false)?;
            let v_sq = vh.mul(&vh)?.sum_dims(&[], false)?;
            u_sq.add(&s_sum)?.add(&v_sq)
        },
        &[&a_sq],
        cfg,
    )?;

    // Tall 4x2: tests (I - U U^T) gU S^{-1} V^T term
    let a_tall = Tensor::from_f64(
        &[1.4, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.2],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (u, s, vh) = svd(&xs[0], false)?;
            let w = Tensor::from_f64(
                &[0.3, -0.7, 0.5, 0.2, -0.4, 0.8, 0.6, -0.1],
                &[4, 2],
                Device::Cpu,
            )?;
            u.mul(&w)?
                .sum_dims(&[], false)?
                .add(&s.sum_dims(&[], false)?)?
                .add(&vh.sum_dims(&[], false)?)
        },
        &[&a_tall],
        cfg,
    )?;

    // Wide 2x4: tests U S^{-1} gVh (I - V V^T) term
    let a_wide = Tensor::from_f64(
        &[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    gradcheck(
        |xs| {
            let (u, s, vh) = svd(&xs[0], false)?;
            let w = Tensor::from_f64(
                &[0.2, -0.5, 0.7, -0.3, 0.6, 0.1, -0.8, 0.4],
                &[2, 4],
                Device::Cpu,
            )?;
            vh.mul(&w)?
                .sum_dims(&[], false)?
                .add(&s.sum_dims(&[], false)?)?
                .add(&u.sum_dims(&[], false)?)
        },
        &[&a_wide],
        cfg,
    )?;

    // svdvals gradient check + degenerate/zero singular value safety (no NaN!)
    gradcheck(|xs| svdvals(&xs[0]), &[&a_sq], cfg)?;

    let deg = Tensor::from_f64(
        &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        &[3, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (_, s_deg, _) = svd(&deg, false)?;
    s_deg.sum_dims(&[], false)?.backward()?;
    let g_deg = deg.grad().expect("deg grad").to_f64_vec()?;
    assert!(
        g_deg.iter().all(|v| v.is_finite()),
        "expected finite grad for degenerate S, got {g_deg:?}"
    );

    Ok(())
}

#[test]
fn cholesky_f32_f64_batched_gradcheck_and_errors() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let vals = spd_2x3x3();
        let a = make_tensor(&vals, &[2, 3, 3], dtype)?;

        let l = cholesky(&a, false)?;
        assert_eq!(l.dims(), &[2, 3, 3]);
        assert_close_f64(
            "cholesky_lower.recon",
            &l.matmul(&l.transpose(-2, -1)?)?.to_f64_vec()?,
            &vals,
            tol,
        );

        let u = cholesky(&a, true)?;
        assert_close_f64(
            "cholesky_upper.recon",
            &u.transpose(-2, -1)?.matmul(&u)?.to_f64_vec()?,
            &vals,
            tol,
        );
        assert_close_f64(
            "cholesky_upper_eq_lt",
            &u.to_f64_vec()?,
            &l.transpose(-2, -1)?.to_f64_vec()?,
            tol,
        );
    }

    // Gradcheck on symmetric parameterization 0.5 * (X + X^T) for upper=false and upper=true
    let cfg = GradcheckConfig::default();
    let x = Tensor::from_f64(&spd_2x3x3(), &[2, 3, 3], Device::Cpu)?.with_requires_grad(true);
    for upper in [false, true] {
        gradcheck(
            |xs| {
                let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
                let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
                cholesky(&sym, upper)
            },
            &[&x],
            cfg,
        )?;
    }

    // Error contracts: non-PD and non-square
    let non_pd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        cholesky(&non_pd, false),
        Err(FireError::InvalidArgument(_))
    ));
    let non_sq = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[2, 3], Device::Cpu)?;
    assert!(matches!(
        cholesky(&non_sq, false),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn eigh_and_eigvalsh_f32_f64_uplo_and_gradcheck() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let vals = spd_2x3x3();
        let a = make_tensor(&vals, &[2, 3, 3], dtype)?;
        let (w, v) = eigh(&a, 'L')?;
        assert_eq!(w.dims(), &[2, 3]);
        assert_eq!(v.dims(), &[2, 3, 3]);

        // Ascending order per batch
        let wv = w.to_f64_vec()?;
        assert!(wv[0] <= wv[1] && wv[1] <= wv[2]);
        assert!(wv[3] <= wv[4] && wv[4] <= wv[5]);

        // A == V @ diag(w) @ V^T and V^T @ V == I
        let recon = v.mul(&w.unsqueeze(-2)?)?.matmul(&v.transpose(-2, -1)?)?;
        assert_close_f64("eigh.recon", &recon.to_f64_vec()?, &vals, tol);
        assert_close_f64(
            "eigh.ortho",
            &v.transpose(-2, -1)?.matmul(&v)?.to_f64_vec()?,
            &identity_vec(2, 3),
            tol,
        );
        assert_close_f64(
            "eigvalsh.match",
            &eigvalsh(&a, 'L')?.to_f64_vec()?,
            &wv,
            tol,
        );

        // Verify UPLO='L' ignores upper triangle and UPLO='U' ignores lower triangle
        let asym = make_tensor(
            &[
                3.0, 99.0, -88.0, //
                0.5, 2.0, 77.0, //
                -0.4, 0.3, 4.0,
            ],
            &[3, 3],
            dtype,
        )?;
        let (wl, vl) = eigh(&asym, 'L')?;
        let recon_l = vl.mul(&wl.unsqueeze(-2)?)?.matmul(&vl.transpose(-2, -1)?)?;
        let expected_sym_l = vec![3.0, 0.5, -0.4, 0.5, 2.0, 0.3, -0.4, 0.3, 4.0];
        assert_close_f64("eigh_uplo_L", &recon_l.to_f64_vec()?, &expected_sym_l, tol);

        let (wu, vu) = eigh(&asym.transpose(0, 1)?, 'U')?;
        assert_close_f64("eigh_uplo_U_w", &wu.to_f64_vec()?, &wl.to_f64_vec()?, tol);
        let recon_u = vu.mul(&wu.unsqueeze(-2)?)?.matmul(&vu.transpose(-2, -1)?)?;
        assert_close_f64("eigh_uplo_U", &recon_u.to_f64_vec()?, &expected_sym_l, tol);
    }

    // Gradcheck for eigh (both w and V) and eigvalsh on symmetric parameterization
    let cfg = GradcheckConfig::default();
    let x = Tensor::from_f64(&spd_2x3x3(), &[2, 3, 3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(
        |xs| {
            let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
            let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
            let (w, v) = eigh(&sym, 'L')?;
            let v_term = v.mul(&v)?.sum_dims(&[], false)?;
            w.sum_dims(&[], false)?.add(&v_term)
        },
        &[&x],
        cfg,
    )?;
    gradcheck(
        |xs| {
            let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
            let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
            eigvalsh(&sym, 'U')
        },
        &[&x],
        cfg,
    )?;

    // Invalid uplo error contract
    let a = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(eigh(&a, 'X'), Err(FireError::InvalidArgument(_))));
    Ok(())
}

#[test]
fn det_and_slogdet_f32_f64_singular_and_gradcheck() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
        let d = det(&a)?;
        let (s, lad) = slogdet(&a)?;
        assert_eq!(d.dims(), &[2]);
        assert_eq!(s.dims(), &[2]);
        assert_eq!(lad.dims(), &[2]);

        let d_v = d.to_f64_vec()?;
        let s_v = s.to_f64_vec()?;
        let lad_v = lad.to_f64_vec()?;
        for i in 0..2 {
            assert!((s_v[i] * lad_v[i].exp() - d_v[i]).abs() < tol * d_v[i].abs().max(1.0));
        }

        // Singular matrix: det == 0, slogdet == (0, -inf)
        let sing = make_tensor(&[1.0, 2.0, 2.0, 4.0], &[2, 2], dtype)?;
        assert_eq!(det(&sing)?.to_f64_vec()?, vec![0.0]);
        let (ss, sl) = slogdet(&sing)?;
        assert_eq!(ss.to_f64_vec()?, vec![0.0]);
        assert_eq!(sl.to_f64_vec()?, vec![f64::NEG_INFINITY]);
    }

    // Gradcheck for non-singular det, rank-(n-1) singular det (adjugate!), and slogdet
    let cfg = GradcheckConfig::default();
    let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
        .with_requires_grad(true);
    gradcheck(|xs| det(&xs[0]), &[&a], cfg)?;
    gradcheck(|xs| Ok(slogdet(&xs[0])?.1), &[&a], cfg)?;

    // Singular rank-1 2x2 matrix: det([[a, b], [c, d]]) = ad - bc
    // At [[1, 2], [2, 4]], grad = [[4, -2], [-2, 1]]!
    let sing =
        Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|xs| det(&xs[0]), &[&sing], cfg)?;
    let g_sing = grad(&[&det(&sing)?], &[&sing], None, false, false)?[0]
        .clone()
        .expect("singular det grad");
    assert_close_f64(
        "det_sing.adj",
        &g_sing.to_f64_vec()?,
        &[4.0, -2.0, -2.0, 1.0],
        1e-12,
    );

    // Higher-order create_graph=true on det
    let a2 =
        Tensor::from_f64(&[2.0, 1.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let d2 = det(&a2)?;
    let g1 = grad_ext(&[d2], std::slice::from_ref(&a2), None, false, true, false)?[0]
        .clone()
        .expect("g1");
    assert_close_f64("det.g1", &g1.to_f64_vec()?, &[4.0, -3.0, -1.0, 2.0], 1e-12);
    let w = Tensor::from_f64(&[1.0, 0.0, 0.0, 0.0], &[2, 2], Device::Cpu)?;
    // d(g1[0,0])/dA = d(A[1,1])/dA = [[0, 0], [0, 1]]
    let g2 = grad_ext(
        &[g1.mul(&w)?.sum_dims(&[], false)?],
        &[a2],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");
    assert_close_f64("det.g2", &g2.to_f64_vec()?, &[0.0, 0.0, 0.0, 1.0], 1e-11);

    Ok(())
}

#[test]
fn kron_and_cross_f32_f64_gradcheck_and_errors() -> FireResult<()> {
    for dtype in [DType::F32, DType::F64] {
        let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
        let a = make_tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype)?;
        let b = make_tensor(&[0.0, 5.0, 6.0, 7.0], &[2, 2], dtype)?;
        let k = kron(&a, &b)?;
        assert_eq!(k.dims(), &[4, 4]);
        assert_close_f64(
            "kron_2x2",
            &k.to_f64_vec()?,
            &[
                0.0, 5.0, 0.0, 10.0, //
                6.0, 7.0, 12.0, 14.0, //
                0.0, 15.0, 0.0, 20.0, //
                18.0, 21.0, 24.0, 28.0,
            ],
            tol,
        );

        // Different ranks: [2, 2] kron [3] -> [2, 6]
        let v = make_tensor(&[1.0, -1.0, 2.0], &[3], dtype)?;
        let kv = kron(&a, &v)?;
        assert_eq!(kv.dims(), &[2, 6]);
        assert_close_f64(
            "kron_mixed_rank",
            &kv.to_f64_vec()?,
            &[
                1.0, -1.0, 2.0, 2.0, -2.0, 4.0, 3.0, -3.0, 6.0, 4.0, -4.0, 8.0,
            ],
            tol,
        );

        // Cross product with broadcasting: [2, 3] x [1, 3]
        let u = make_tensor(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], dtype)?;
        let w = make_tensor(&[0.0, 1.0, 0.0], &[1, 3], dtype)?;
        let c = cross(&u, &w, -1)?;
        assert_eq!(c.dims(), &[2, 3]);
        assert_close_f64(
            "cross_bcast",
            &c.to_f64_vec()?,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            tol,
        );
    }

    // Gradcheck for kron and cross
    let cfg = GradcheckConfig::default();
    let a =
        Tensor::from_f64(&[1.2, -0.5, 0.7, 2.1], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let b = Tensor::from_f64(&[-0.3, 1.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|xs| kron(&xs[0], &xs[1]), &[&a, &b], cfg)?;

    let u = Tensor::from_f64(&[1.2, -0.7, 0.5, -0.4, 1.6, 0.9], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let v = Tensor::from_f64(&[0.8, 1.1, -0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
    gradcheck(|xs| cross(&xs[0], &xs[1], -1), &[&u, &v], cfg)?;

    // Invalid cross dimension size != 3 error contract
    let bad = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
    assert!(matches!(
        cross(&bad, &bad, -1),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn meta_device_shape_inference_all_ops() -> FireResult<()> {
    let a_sq = Tensor::zeros(&[2, 3, 3], DType::F32, Device::Meta)?;
    let a_tall = Tensor::zeros(&[2, 4, 3], DType::F64, Device::Meta)?;
    let b_mat = Tensor::zeros(&[2, 3, 2], DType::F32, Device::Meta)?;
    let b_vec = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
    let b_tall = Tensor::zeros(&[2, 4, 2], DType::F64, Device::Meta)?;

    let (q, r) = qr(&a_tall, QrMode::Reduced)?;
    assert_eq!(q.dims(), &[2, 4, 3]);
    assert_eq!(r.dims(), &[2, 3, 3]);
    let (qc, rc) = qr(&a_tall, QrMode::Complete)?;
    assert_eq!(qc.dims(), &[2, 4, 4]);
    assert_eq!(rc.dims(), &[2, 4, 3]);

    let (u, s, vh) = svd(&a_tall, false)?;
    assert_eq!(u.dims(), &[2, 4, 3]);
    assert_eq!(s.dims(), &[2, 3]);
    assert_eq!(vh.dims(), &[2, 3, 3]);
    assert_eq!(svdvals(&a_tall)?.dims(), &[2, 3]);

    assert_eq!(cholesky(&a_sq, false)?.dims(), &[2, 3, 3]);
    let (lu_f, pivs) = lu_factor(&a_sq)?;
    assert_eq!(lu_f.dims(), &[2, 3, 3]);
    assert_eq!(pivs.dims(), &[2, 3]);
    let (p, l, u_lu) = lu(&a_tall)?;
    assert_eq!(p.dims(), &[2, 4, 4]);
    assert_eq!(l.dims(), &[2, 4, 3]);
    assert_eq!(u_lu.dims(), &[2, 3, 3]);
    assert_eq!(
        lu_solve(&lu_f, &pivs, &b_mat, true, false)?.dims(),
        &[2, 3, 2]
    );

    assert_eq!(solve(&a_sq, &b_mat)?.dims(), &[2, 3, 2]);
    assert_eq!(solve(&a_sq, &b_vec)?.dims(), &[2, 3]);
    assert_eq!(
        solve_triangular(&a_sq, &b_mat, true, true, false)?.dims(),
        &[2, 3, 2]
    );
    assert_eq!(inv(&a_sq)?.dims(), &[2, 3, 3]);
    assert_eq!(pinv(&a_tall, None, None, None)?.dims(), &[2, 3, 4]);

    let (w, v) = eigh(&a_sq, 'L')?;
    assert_eq!(w.dims(), &[2, 3]);
    assert_eq!(v.dims(), &[2, 3, 3]);
    assert_eq!(eigvalsh(&a_sq, 'U')?.dims(), &[2, 3]);

    assert_eq!(det(&a_sq)?.dims(), &[2]);
    let (sg, lad) = slogdet(&a_sq)?;
    assert_eq!(sg.dims(), &[2]);
    assert_eq!(lad.dims(), &[2]);

    assert_eq!(
        matrix_norm(&a_sq, MatrixNormOrd::Fro, (-2, -1), false)?.dims(),
        &[2]
    );
    assert_eq!(
        matrix_norm(&a_sq, MatrixNormOrd::Nuc, (-2, -1), true)?.dims(),
        &[2, 1, 1]
    );
    assert_eq!(cond(&a_sq, None)?.dims(), &[2]);
    assert_eq!(cond(&a_sq, Some(MatrixNormOrd::Fro))?.dims(), &[2]);

    let ls = lstsq(&a_tall, &b_tall, None)?;
    assert_eq!(ls.solution.dims(), &[2, 3, 2]);
    assert_eq!(ls.residuals.dims(), &[2, 2]);
    assert_eq!(ls.rank.dims(), &[2]);
    assert_eq!(ls.singular_values.dims(), &[2, 3]);

    assert_eq!(kron(&a_sq, &b_mat)?.dims(), &[4, 9, 6]);
    let c1 = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
    let c2 = Tensor::zeros(&[1, 3], DType::F32, Device::Meta)?;
    assert_eq!(cross(&c1, &c2, -1)?.dims(), &[2, 3]);
    Ok(())
}
