use super::factor_solve::{cnorm2, lu_factor_complex_single, C64};
use super::*;
use crate::cpu::linalg_decomp::QrMode;
use crate::meta;
use fire_types::Strides;

fn c128_buf(vals: &[(f64, f64)]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 16);
    for &(re, im) in vals {
        bytes.extend_from_slice(&re.to_le_bytes());
        bytes.extend_from_slice(&im.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn c64_buf(vals: &[(f64, f64)]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &(re, im) in vals {
        bytes.extend_from_slice(&(re as f32).to_le_bytes());
        bytes.extend_from_slice(&(im as f32).to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn f32_buf(vals: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn decode_c(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<C64>> {
    let bytes = buf.copy_to_host_bytes()?;
    let n = bytes.len() / dtype.byte_size();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(read_complex_at(&bytes, dtype, i)?);
    }
    Ok(out)
}

fn decode_real(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<f64>> {
    let bytes = buf.copy_to_host_bytes()?;
    let n = bytes.len() / dtype.byte_size();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(read_f64_at(&bytes, dtype, i)?);
    }
    Ok(out)
}

fn matmul_c(a: &[C64], b: &[C64], m: usize, k: usize, n: usize) -> Vec<C64> {
    let mut c = vec![C64::ZERO; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                c[i * n + j] = c[i * n + j].add(aip.mul(b[p * n + j]));
            }
        }
    }
    c
}

fn conj_transpose(a: &[C64], m: usize, n: usize) -> Vec<C64> {
    let mut ah = vec![C64::ZERO; n * m];
    for i in 0..m {
        for j in 0..n {
            ah[j * m + i] = a[i * n + j].conj();
        }
    }
    ah
}

fn max_diff(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.sub(*y).abs())
        .fold(0.0f64, f64::max)
}

fn eye_c(n: usize) -> Vec<C64> {
    let mut e = vec![C64::ZERO; n * n];
    for i in 0..n {
        e[i * n + i] = C64::ONE;
    }
    e
}

fn verify_eig_residual(a: &[C64], w: &[C64], v: &[C64], n: usize, tol: f64) {
    // Check A V == V diag(W) and ||v_j||_2 == 1.
    let av = matmul_c(a, v, n, n, n);
    let mut vw = vec![C64::ZERO; n * n];
    for r in 0..n {
        for c in 0..n {
            vw[r * n + c] = v[r * n + c].mul(w[c]);
        }
    }
    let err = max_diff(&av, &vw);
    assert!(err < tol, "||A V - V diag(W)||_inf = {err:e} >= {tol:e}");

    for c in 0..n {
        let col: Vec<C64> = (0..n).map(|r| v[r * n + c]).collect();
        let norm = cnorm2(&col);
        assert!(
            (norm - 1.0).abs() < tol,
            "eigenvector {c} norm = {norm} (expected 1.0)"
        );
    }
}

#[test]
fn eig_real_rotation_and_small_sizes() -> FireResult<()> {
    // 2x2 real 90-degree rotation [[0, -1], [1, 0]] -> eigenvalues +-i.
    let s2 = Shape::new(&[2, 2]);
    let st2 = Strides::contiguous(&s2);
    let a_f64 = f64_buf(&[0.0, -1.0, 1.0, 0.0])?;
    let va64 = TensorView {
        buf: &a_f64,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::F64,
    };
    let (w_b, v_opt) = run_eig(va64, true)?;
    let w = decode_c(&w_b, DType::Complex128)?;
    let v = decode_c(&v_opt.expect("eig vectors"), DType::Complex128)?;
    let a_c: Vec<C64> = [0.0, -1.0, 1.0, 0.0]
        .into_iter()
        .map(C64::from_re)
        .collect();
    verify_eig_residual(&a_c, &w, &v, 2, 1e-12);
    let mut ims: Vec<f64> = w.iter().map(|z| z.im).collect();
    ims.sort_by(f64::total_cmp);
    assert!(w[0].re.abs() < 1e-12 && w[1].re.abs() < 1e-12);
    assert!((ims[0] + 1.0).abs() < 1e-12 && (ims[1] - 1.0).abs() < 1e-12);

    // eigvals only (`compute_vectors == false`) on F32 -> Complex64.
    let a_f32 = f32_buf(&[0.0, -1.0, 1.0, 0.0])?;
    let va32 = TensorView {
        buf: &a_f32,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::F32,
    };
    let (w32_b, v32_opt) = run_eig(va32, false)?;
    assert!(v32_opt.is_none());
    let w32 = decode_c(&w32_b, DType::Complex64)?;
    let mut ims32: Vec<f64> = w32.iter().map(|z| z.im).collect();
    ims32.sort_by(f64::total_cmp);
    assert!((ims32[0] + 1.0).abs() < 1e-6 && (ims32[1] - 1.0).abs() < 1e-6);

    // N = 0 and N = 1 edge cases.
    let s0 = Shape::new(&[0, 0]);
    let st0 = Strides::contiguous(&s0);
    let b0 = c128_buf(&[])?;
    let (w0, v0) = run_eig(
        TensorView {
            buf: &b0,
            shape: &s0,
            strides: &st0,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    assert_eq!(w0.byte_len(), 0);
    assert_eq!(v0.expect("v0").byte_len(), 0);

    let s1 = Shape::new(&[1, 1]);
    let st1 = Strides::contiguous(&s1);
    let b1 = c128_buf(&[(3.5, -2.25)])?;
    let (w1, v1) = run_eig(
        TensorView {
            buf: &b1,
            shape: &s1,
            strides: &st1,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    let w1_v = decode_c(&w1, DType::Complex128)?;
    let v1_v = decode_c(&v1.expect("v1"), DType::Complex128)?;
    assert_eq!(w1_v, vec![C64::new(3.5, -2.25)]);
    assert_eq!(v1_v, vec![C64::ONE]);
    Ok(())
}

#[test]
fn eig_3x3_nonsymmetric_cyclic_complex_defective_and_batched() -> FireResult<()> {
    // 3x3 real non-symmetric with 1 real + 1 complex conjugate pair.
    let s3 = Shape::new(&[3, 3]);
    let st3 = Strides::contiguous(&s3);
    let m_real = [1.0, 2.0, 3.0, 0.0, 4.0, -5.0, 1.0, 2.0, 1.0];
    let b_real = f64_buf(&m_real)?;
    let (wr, vr) = run_eig(
        TensorView {
            buf: &b_real,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::F64,
        },
        true,
    )?;
    let a_real_c: Vec<C64> = m_real.into_iter().map(C64::from_re).collect();
    verify_eig_residual(
        &a_real_c,
        &decode_c(&wr, DType::Complex128)?,
        &decode_c(&vr.expect("vr"), DType::Complex128)?,
        3,
        1e-11,
    );

    // 3x3 cyclic permutation [[0,0,1],[1,0,0],[0,1,0]] -> cube roots of unity.
    let m_cyc = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let b_cyc = f64_buf(&m_cyc)?;
    let (wc, vc) = run_eig(
        TensorView {
            buf: &b_cyc,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::F64,
        },
        true,
    )?;
    let w_cyc = decode_c(&wc, DType::Complex128)?;
    let v_cyc = decode_c(&vc.expect("vc"), DType::Complex128)?;
    let a_cyc_c: Vec<C64> = m_cyc.into_iter().map(C64::from_re).collect();
    verify_eig_residual(&a_cyc_c, &w_cyc, &v_cyc, 3, 1e-11);
    for z in &w_cyc {
        // Every eigenvalue must satisfy z^3 == 1.
        let z3 = z.mul(*z).mul(*z);
        assert!(z3.sub(C64::ONE).abs() < 1e-11);
    }

    // 3x3 general complex matrix.
    let m_cplx = [
        (2.0, 1.0),
        (-1.0, 3.0),
        (0.5, -0.5),
        (4.0, -2.0),
        (1.0, 0.0),
        (2.0, 1.5),
        (-0.5, 1.0),
        (3.0, -1.0),
        (-2.0, 2.5),
    ];
    let b_c128 = c128_buf(&m_cplx)?;
    let (w128, v128) = run_eig(
        TensorView {
            buf: &b_c128,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    let a_cplx: Vec<C64> = m_cplx.iter().map(|&(r, i)| C64::new(r, i)).collect();
    verify_eig_residual(
        &a_cplx,
        &decode_c(&w128, DType::Complex128)?,
        &decode_c(&v128.expect("v128"), DType::Complex128)?,
        3,
        1e-11,
    );

    // Defective 3x3 Jordan block [[3, 1, 0], [0, 3, 1], [0, 0, 3]].
    let m_def = [
        (3.0, 0.0),
        (1.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (3.0, 0.0),
        (1.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (3.0, 0.0),
    ];
    let b_def = c128_buf(&m_def)?;
    let (wd, vd) = run_eig(
        TensorView {
            buf: &b_def,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    let a_def: Vec<C64> = m_def.iter().map(|&(r, i)| C64::new(r, i)).collect();
    verify_eig_residual(
        &a_def,
        &decode_c(&wd, DType::Complex128)?,
        &decode_c(&vd.expect("vd"), DType::Complex128)?,
        3,
        1e-11,
    );

    // Batched [2, 3, 3] Complex64.
    let mut batched_vals = Vec::with_capacity(18);
    batched_vals.extend_from_slice(&m_cplx);
    batched_vals.extend_from_slice(&m_def);
    let sb = Shape::new(&[2, 3, 3]);
    let stb = Strides::contiguous(&sb);
    let bb = c64_buf(&batched_vals)?;
    let (wb, vb) = run_eig(
        TensorView {
            buf: &bb,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::Complex64,
        },
        true,
    )?;
    let wb_v = decode_c(&wb, DType::Complex64)?;
    let vb_v = decode_c(&vb.expect("vb"), DType::Complex64)?;
    verify_eig_residual(&a_cplx, &wb_v[0..3], &vb_v[0..9], 3, 1e-5);
    verify_eig_residual(&a_def, &wb_v[3..6], &vb_v[9..18], 3, 1e-5);
    Ok(())
}

#[test]
fn complex_matmul_1d_2d_and_batched_broadcast() -> FireResult<()> {
    // 1D @ 1D -> scalar []
    let s1 = Shape::new(&[2]);
    let st1 = Strides::contiguous(&s1);
    let va_buf = c128_buf(&[(1.0, 2.0), (3.0, -1.0)])?;
    let vb_buf = c128_buf(&[(2.0, -1.0), (0.5, 4.0)])?;
    let (s_dot, b_dot) = run_complex_matmul(
        TensorView {
            buf: &va_buf,
            shape: &s1,
            strides: &st1,
            offset: 0,
            dtype: DType::Complex128,
        },
        TensorView {
            buf: &vb_buf,
            shape: &s1,
            strides: &st1,
            offset: 0,
            dtype: DType::Complex128,
        },
    )?;
    assert_eq!(s_dot.dims(), &[] as &[usize]);
    // (1+2i)(2-i) + (3-i)(0.5+4i) = (4+3i) + (5.5+11.5i) = (9.5, 14.5)
    let dot = decode_c(&b_dot, DType::Complex128)?;
    assert!(dot[0].sub(C64::new(9.5, 14.5)).abs() < 1e-12);

    // Broadcasted [2, 1, 2, 3] @ [1, 2, 3, 2] -> [2, 2, 2, 2]
    let sa = Shape::new(&[2, 1, 2, 3]);
    let sb = Shape::new(&[1, 2, 3, 2]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);
    let a_data: Vec<(f64, f64)> = (0..12)
        .map(|k| (k as f64 * 0.5 - 2.0, (k as f64) * 0.25))
        .collect();
    let b_data: Vec<(f64, f64)> = (0..12)
        .map(|k| (1.0 - k as f64 * 0.3, (k as f64) * 0.4 - 1.0))
        .collect();
    let ab = c64_buf(&a_data)?;
    let bb = c64_buf(&b_data)?;
    let (out_s, out_b) = run_complex_matmul(
        TensorView {
            buf: &ab,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::Complex64,
        },
        TensorView {
            buf: &bb,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::Complex64,
        },
    )?;
    assert_eq!(out_s.dims(), &[2, 2, 2, 2]);
    let out_c = decode_c(&out_b, DType::Complex64)?;
    let a_c: Vec<C64> = a_data.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b_c: Vec<C64> = b_data.iter().map(|&(r, i)| C64::new(r, i)).collect();
    for b0 in 0..2 {
        for b1 in 0..2 {
            let expected = matmul_c(
                &a_c[b0 * 6..(b0 + 1) * 6],
                &b_c[b1 * 6..(b1 + 1) * 6],
                2,
                3,
                2,
            );
            let flat_b = b0 * 2 + b1;
            assert!(max_diff(&out_c[flat_b * 4..(flat_b + 1) * 4], &expected) < 1e-5);
        }
    }

    // Meta device support.
    let m_a = meta::empty_output(&sa, DType::Complex128);
    let m_b = meta::empty_output(&sb, DType::Complex128);
    let (ms, mb) = run_complex_matmul(
        TensorView {
            buf: &m_a,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::Complex128,
        },
        TensorView {
            buf: &m_b,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::Complex128,
        },
    )?;
    assert_eq!(ms.dims(), &[2, 2, 2, 2]);
    assert_eq!(mb.device(), Device::Meta);
    assert_eq!(mb.byte_len(), 16 * 16);
    Ok(())
}

#[test]
fn complex_cholesky_lu_solve_triangular_inv_det_slogdet() -> FireResult<()> {
    // Construct Hermitian PD matrix H = M^H M + I.
    let m_vals = [
        C64::new(2.0, 1.0),
        C64::new(-1.0, 0.5),
        C64::new(0.5, -1.5),
        C64::new(1.0, -2.0),
        C64::new(3.0, 0.5),
        C64::new(-0.5, 1.0),
        C64::new(-1.5, 0.25),
        C64::new(0.75, -1.0),
        C64::new(2.5, 1.0),
    ];
    let mh = conj_transpose(&m_vals, 3, 3);
    let mut hpd = matmul_c(&mh, &m_vals, 3, 3, 3);
    for i in 0..3 {
        hpd[i * 3 + i] = hpd[i * 3 + i].add(C64::ONE);
    }

    let s3 = Shape::new(&[3, 3]);
    let st3 = Strides::contiguous(&s3);
    let hpd_pairs: Vec<(f64, f64)> = hpd.iter().map(|z| (z.re, z.im)).collect();
    let hpd_buf = c128_buf(&hpd_pairs)?;
    let vh = TensorView {
        buf: &hpd_buf,
        shape: &s3,
        strides: &st3,
        offset: 0,
        dtype: DType::Complex128,
    };

    // Cholesky lower (L L^H = H) and upper (U^H U = H).
    let l_c = decode_c(&run_complex_cholesky(vh, false)?, DType::Complex128)?;
    let u_c = decode_c(&run_complex_cholesky(vh, true)?, DType::Complex128)?;
    let llh = matmul_c(&l_c, &conj_transpose(&l_c, 3, 3), 3, 3, 3);
    let uhu = matmul_c(&conj_transpose(&u_c, 3, 3), &u_c, 3, 3, 3);
    assert!(max_diff(&llh, &hpd) < 1e-12);
    assert!(max_diff(&uhu, &hpd) < 1e-12);
    for i in 0..3 {
        assert!(l_c[i * 3 + i].re > 0.0 && l_c[i * 3 + i].im == 0.0);
        assert!(u_c[i * 3 + i].re > 0.0 && u_c[i * 3 + i].im == 0.0);
    }

    // Non-PD matrix rejected cleanly.
    let non_pd = c128_buf(&[(-1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (2.0, 0.0)])?;
    let s2 = Shape::new(&[2, 2]);
    let st2 = Strides::contiguous(&s2);
    assert!(run_complex_cholesky(
        TensorView {
            buf: &non_pd,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::Complex128,
        },
        false
    )
    .is_err());

    // General complex matrix M: LU, lu_factor, lu_solve (left/adjoint), solve, solve_triangular, inv, inv_ex, det, slogdet.
    let m_pairs: Vec<(f64, f64)> = m_vals.iter().map(|z| (z.re, z.im)).collect();
    let m_buf = c128_buf(&m_pairs)?;
    let vm = TensorView {
        buf: &m_buf,
        shape: &s3,
        strides: &st3,
        offset: 0,
        dtype: DType::Complex128,
    };

    let (p_b, l_b, u_b) = run_complex_lu(vm)?;
    let p = decode_c(&p_b, DType::Complex128)?;
    let l = decode_c(&l_b, DType::Complex128)?;
    let u = decode_c(&u_b, DType::Complex128)?;
    let plu = matmul_c(&p, &matmul_c(&l, &u, 3, 3, 3), 3, 3, 3);
    assert!(max_diff(&plu, &m_vals) < 1e-12);

    let (lu_b, piv_b) = run_complex_lu_factor(vm)?;
    let spiv = Shape::new(&[3]);
    let stpiv = Strides::contiguous(&spiv);
    let rhs_shape = Shape::new(&[3, 2]);
    let rhs_st = Strides::contiguous(&rhs_shape);
    let rhs_pairs = [
        (1.0, -1.0),
        (2.0, 0.5),
        (-0.5, 3.0),
        (1.5, -2.0),
        (0.25, 1.25),
        (-3.0, 0.0),
    ];
    let rhs_c: Vec<C64> = rhs_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let rhs_buf = c128_buf(&rhs_pairs)?;
    let vrhs = TensorView {
        buf: &rhs_buf,
        shape: &rhs_shape,
        strides: &rhs_st,
        offset: 0,
        dtype: DType::Complex128,
    };
    let vlu = TensorView {
        buf: &lu_b,
        shape: &s3,
        strides: &st3,
        offset: 0,
        dtype: DType::Complex128,
    };
    let vpiv = TensorView {
        buf: &piv_b,
        shape: &spiv,
        strides: &stpiv,
        offset: 0,
        dtype: DType::I32,
    };

    // lu_solve: A X = B and A^H X = B.
    let x_left = decode_c(
        &run_complex_lu_solve(vlu, vpiv, vrhs, true, false)?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&m_vals, &x_left, 3, 3, 2), &rhs_c) < 1e-12);

    let x_adj = decode_c(
        &run_complex_lu_solve(vlu, vpiv, vrhs, true, true)?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&mh, &x_adj, 3, 3, 2), &rhs_c) < 1e-12);

    // lu_solve right: X A = B_r and X A^H = B_r with B_r [2, 3].
    let r23_s = Shape::new(&[2, 3]);
    let r23_st = Strides::contiguous(&r23_s);
    let vr23 = TensorView {
        buf: &rhs_buf,
        shape: &r23_s,
        strides: &r23_st,
        offset: 0,
        dtype: DType::Complex128,
    };
    let x_right = decode_c(
        &run_complex_lu_solve(vlu, vpiv, vr23, false, false)?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&x_right, &m_vals, 2, 3, 3), &rhs_c) < 1e-12);

    let x_right_adj = decode_c(
        &run_complex_lu_solve(vlu, vpiv, vr23, false, true)?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&x_right_adj, &mh, 2, 3, 3), &rhs_c) < 1e-12);

    // solve: matrix RHS (left=true, left=false) + vector RHS [3].
    let sol_l = decode_c(&run_complex_solve(vm, vrhs, true)?, DType::Complex128)?;
    assert!(max_diff(&matmul_c(&m_vals, &sol_l, 3, 3, 2), &rhs_c) < 1e-12);
    let sol_r = decode_c(&run_complex_solve(vm, vr23, false)?, DType::Complex128)?;
    assert!(max_diff(&matmul_c(&sol_r, &m_vals, 2, 3, 3), &rhs_c) < 1e-12);

    let v1_s = Shape::new(&[3]);
    let v1_st = Strides::contiguous(&v1_s);
    let v1_buf = c128_buf(&[(1.0, 2.0), (-3.0, 0.5), (0.5, -1.0)])?;
    let v1_c = [C64::new(1.0, 2.0), C64::new(-3.0, 0.5), C64::new(0.5, -1.0)];
    let sol_vec = decode_c(
        &run_complex_solve(
            vm,
            TensorView {
                buf: &v1_buf,
                shape: &v1_s,
                strides: &v1_st,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&m_vals, &sol_vec, 3, 3, 1), &v1_c) < 1e-12);

    // solve_triangular using U (upper, left) and L (lower, unitriangular, right).
    let x_tri_u = decode_c(
        &run_complex_solve_triangular(
            TensorView {
                buf: &u_b,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            vrhs,
            true,
            true,
            false,
        )?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&u, &x_tri_u, 3, 3, 2), &rhs_c) < 1e-12);

    let x_tri_l = decode_c(
        &run_complex_solve_triangular(
            TensorView {
                buf: &l_b,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            vr23,
            false,
            false,
            true,
        )?,
        DType::Complex128,
    )?;
    assert!(max_diff(&matmul_c(&x_tri_l, &l, 2, 3, 3), &rhs_c) < 1e-12);

    // inv and inv_ex.
    let inv_m = decode_c(&run_complex_inv(vm)?, DType::Complex128)?;
    assert!(max_diff(&matmul_c(&m_vals, &inv_m, 3, 3, 3), &eye_c(3)) < 1e-12);

    let (inv_ex_b, info_b) = run_complex_inv_ex(vm)?;
    assert_eq!(info_b.copy_to_host_i32()?, vec![0]);
    assert!(max_diff(&decode_c(&inv_ex_b, DType::Complex128)?, &inv_m) < 1e-12);

    // Singular inv_ex returns info > 0 instead of error.
    let sing_buf = c128_buf(&[(1.0, 1.0), (2.0, 2.0), (2.0, 2.0), (4.0, 4.0)])?;
    let (_, sing_info) = run_complex_inv_ex(TensorView {
        buf: &sing_buf,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::Complex128,
    })?;
    assert!(sing_info.copy_to_host_i32()?[0] > 0);

    // det and slogdet consistency (`sign * exp(logabsdet) == det`, `logabsdet` is REAL).
    let det = decode_c(&run_complex_det(vm)?, DType::Complex128)?[0];
    let (sign_b, logabs_b) = run_complex_slogdet(vm)?;
    let sign = decode_c(&sign_b, DType::Complex128)?[0];
    let logabs = decode_real(&logabs_b, DType::F64)?[0];
    assert!((sign.abs() - 1.0).abs() < 1e-12);
    assert!(sign.scale(logabs.exp()).sub(det).abs() < 1e-11);

    // Singular slogdet: sign == 0, logabsdet == -inf.
    let (s_sign_b, s_log_b) = run_complex_slogdet(TensorView {
        buf: &sing_buf,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::Complex128,
    })?;
    assert_eq!(decode_c(&s_sign_b, DType::Complex128)?[0], C64::ZERO);
    assert_eq!(decode_real(&s_log_b, DType::F64)?[0], f64::NEG_INFINITY);
    Ok(())
}

#[test]
fn complex_qr_eigh_svd_and_lstsq_c64_and_c128() -> FireResult<()> {
    // Rectangular 4x3 complex matrix for QR, SVD, lstsq.
    let a_pairs = [
        (1.0, 2.0),
        (-0.5, 1.0),
        (2.0, -1.5),
        (0.0, -1.0),
        (3.0, 0.5),
        (-1.0, 2.0),
        (2.5, 0.25),
        (1.0, -2.0),
        (0.5, 1.0),
        (-1.5, 1.0),
        (0.5, 1.5),
        (2.0, 0.0),
    ];
    let a_c: Vec<C64> = a_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let s43 = Shape::new(&[4, 3]);
    let st43 = Strides::contiguous(&s43);

    for (dtype, tol) in [(DType::Complex64, 1e-5), (DType::Complex128, 1e-11)] {
        let real_dt = dtype.real_dtype();
        let ab = if dtype == DType::Complex64 {
            c64_buf(&a_pairs)?
        } else {
            c128_buf(&a_pairs)?
        };
        let va = TensorView {
            buf: &ab,
            shape: &s43,
            strides: &st43,
            offset: 0,
            dtype,
        };

        // QR (Reduced & Complete).
        let (qr_q_b, qr_r_b) = run_complex_qr(va, QrMode::Reduced)?;
        let q = decode_c(&qr_q_b, dtype)?;
        let r = decode_c(&qr_r_b, dtype)?;
        assert!(max_diff(&matmul_c(&conj_transpose(&q, 4, 3), &q, 3, 4, 3), &eye_c(3)) < tol);
        assert!(max_diff(&matmul_c(&q, &r, 4, 3, 3), &a_c) < tol);

        let (qc_b, rc_b) = run_complex_qr(va, QrMode::Complete)?;
        let qc = decode_c(&qc_b, dtype)?;
        let rc = decode_c(&rc_b, dtype)?;
        assert!(
            max_diff(
                &matmul_c(&conj_transpose(&qc, 4, 4), &qc, 4, 4, 4),
                &eye_c(4)
            ) < tol
        );
        assert!(max_diff(&matmul_c(&qc, &rc, 4, 4, 3), &a_c) < tol);

        // SVD (reduced & full, tall 4x3 and wide 3x4).
        let (u_b, s_b, vh_b) = run_complex_svd(va, false)?;
        let u = decode_c(&u_b, dtype)?;
        let s = decode_real(&s_b, real_dt)?;
        let vh = decode_c(&vh_b, dtype)?;
        assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] > 0.0);
        assert!(max_diff(&matmul_c(&conj_transpose(&u, 4, 3), &u, 3, 4, 3), &eye_c(3)) < tol);
        assert!(
            max_diff(
                &matmul_c(&vh, &conj_transpose(&vh, 3, 3), 3, 3, 3),
                &eye_c(3)
            ) < tol
        );
        let mut us = vec![C64::ZERO; 4 * 3];
        for i in 0..4 {
            for j in 0..3 {
                us[i * 3 + j] = u[i * 3 + j].scale(s[j]);
            }
        }
        assert!(max_diff(&matmul_c(&us, &vh, 4, 3, 3), &a_c) < tol);

        // Wide SVD (3x4, full_matrices = true).
        let s34 = Shape::new(&[3, 4]);
        let st34 = Strides::contiguous(&s34);
        let va_w = TensorView {
            buf: &ab,
            shape: &s34,
            strides: &st34,
            offset: 0,
            dtype,
        };
        let (uw_b, sw_b, vhw_b) = run_complex_svd(va_w, true)?;
        let uw = decode_c(&uw_b, dtype)?;
        let sw = decode_real(&sw_b, real_dt)?;
        let vhw = decode_c(&vhw_b, dtype)?;
        assert!(
            max_diff(
                &matmul_c(&conj_transpose(&uw, 3, 3), &uw, 3, 3, 3),
                &eye_c(3)
            ) < tol
        );
        assert!(
            max_diff(
                &matmul_c(&vhw, &conj_transpose(&vhw, 4, 4), 4, 4, 4),
                &eye_c(4)
            ) < tol
        );
        let mut sigma_mat = vec![C64::ZERO; 3 * 4];
        for i in 0..3 {
            sigma_mat[i * 4 + i] = C64::from_re(sw[i]);
        }
        let recon_w = matmul_c(&matmul_c(&uw, &sigma_mat, 3, 3, 4), &vhw, 3, 4, 4);
        assert!(max_diff(&recon_w, &a_c) < tol);

        // Overdetermined lstsq: normal equations A^H (A X - B) == 0 and residuals == ||A X - B||^2.
        let b_pairs = [(1.0, -0.5), (2.0, 1.0), (-1.0, 0.5), (0.5, 2.0)];
        let b_c: Vec<C64> = b_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let sb4 = Shape::new(&[4]);
        let stb4 = Strides::contiguous(&sb4);
        let bb = if dtype == DType::Complex64 {
            c64_buf(&b_pairs)?
        } else {
            c128_buf(&b_pairs)?
        };
        let (sol_b, res_b, rank_b, sv_b) = run_complex_lstsq(
            va,
            TensorView {
                buf: &bb,
                shape: &sb4,
                strides: &stb4,
                offset: 0,
                dtype,
            },
            None,
        )?;
        let sol = decode_c(&sol_b, dtype)?;
        let res = decode_real(&res_b, real_dt)?;
        let rank = rank_b.copy_to_host_i64()?;
        let sv = decode_real(&sv_b, real_dt)?;
        assert_eq!(rank, vec![3]);
        assert_eq!(sv.len(), 3);
        let ax = matmul_c(&a_c, &sol, 4, 3, 1);
        let diff: Vec<C64> = ax.iter().zip(&b_c).map(|(x, y)| x.sub(*y)).collect();
        let ah_diff = matmul_c(&conj_transpose(&a_c, 4, 3), &diff, 3, 4, 1);
        for z in &ah_diff {
            assert!(z.abs() < tol, "normal eq residual {z:?}");
        }
        let expected_res: f64 = diff.iter().map(|z| z.abs_sq()).sum();
        assert!((res[0] - expected_res).abs() < tol);
    }

    // Hermitian eigh (both uplo_upper = false and uplo_upper = true).
    let herm = [
        (4.0, 0.0),
        (1.0, -2.0),
        (-0.5, 1.5),
        (1.0, 2.0),
        (-1.0, 0.0),
        (2.0, -0.5),
        (-0.5, -1.5),
        (2.0, 0.5),
        (3.0, 0.0),
    ];
    let herm_c: Vec<C64> = herm.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let s3 = Shape::new(&[3, 3]);
    let st3 = Strides::contiguous(&s3);
    let hb = c128_buf(&herm)?;
    let vh = TensorView {
        buf: &hb,
        shape: &s3,
        strides: &st3,
        offset: 0,
        dtype: DType::Complex128,
    };
    for upper in [false, true] {
        let (w_b, v_b) = run_complex_eigh(vh, upper)?;
        let w = decode_real(&w_b, DType::F64)?;
        let v = decode_c(&v_b, DType::Complex128)?;
        assert!(w[0] <= w[1] && w[1] <= w[2]);
        assert!(max_diff(&matmul_c(&conj_transpose(&v, 3, 3), &v, 3, 3, 3), &eye_c(3)) < 1e-12);
        let w_c: Vec<C64> = w.into_iter().map(C64::from_re).collect();
        verify_eig_residual(&herm_c, &w_c, &v, 3, 1e-11);
    }

    Ok(())
}

#[test]
fn edge_cases_companion_6x6_subnormal_strided_triangles_and_underdetermined() -> FireResult<()> {
    // 1. Companion matrix for x^4 + 1 = 0 (all 4 roots on unit circle, zero diagonal).
    let s4 = Shape::new(&[4, 4]);
    let st4 = Strides::contiguous(&s4);
    let comp = [
        0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let b_comp = f64_buf(&comp)?;
    let (wc, vc) = run_eig(
        TensorView {
            buf: &b_comp,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::F64,
        },
        true,
    )?;
    let comp_c: Vec<C64> = comp.into_iter().map(C64::from_re).collect();
    let w_comp = decode_c(&wc, DType::Complex128)?;
    let v_comp = decode_c(&vc.expect("vc"), DType::Complex128)?;
    verify_eig_residual(&comp_c, &w_comp, &v_comp, 4, 1e-11);
    for z in &w_comp {
        let z2 = z.mul(*z);
        let z4 = z2.mul(z2);
        assert!(
            z4.add(C64::ONE).abs() < 1e-11,
            "root {z:?} failed z^4 + 1 = 0"
        );
    }

    // 2. 6x6 general non-symmetric complex matrix.
    let s6 = Shape::new(&[6, 6]);
    let st6 = Strides::contiguous(&s6);
    let mut m6_pairs = Vec::with_capacity(36);
    for i in 0..6 {
        for j in 0..6 {
            let re = ((i * 7 + j * 11 + 3) % 13) as f64 - 6.0;
            let im = ((i * 5 + j * 13 + 1) % 11) as f64 - 5.0;
            m6_pairs.push((re, im));
        }
    }
    let m6_c: Vec<C64> = m6_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b_m6 = c128_buf(&m6_pairs)?;
    let (w6_b, v6_b) = run_eig(
        TensorView {
            buf: &b_m6,
            shape: &s6,
            strides: &st6,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    verify_eig_residual(
        &m6_c,
        &decode_c(&w6_b, DType::Complex128)?,
        &decode_c(&v6_b.expect("v6"), DType::Complex128)?,
        6,
        1e-11,
    );

    // 3. Subnormal 1e-315 scaling does not overflow in eig, eigh, or svd.
    let sub = 1e-315f64;
    let s2 = Shape::new(&[2, 2]);
    let st2 = Strides::contiguous(&s2);
    let b_sub = c128_buf(&[(sub, 0.0), (0.0, 0.0), (0.0, 0.0), (2.0 * sub, 0.0)])?;
    let v_sub = TensorView {
        buf: &b_sub,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::Complex128,
    };
    let (we_sub, _) = run_eig(v_sub, true)?;
    let we_vals = decode_c(&we_sub, DType::Complex128)?;
    assert!(we_vals.iter().all(|z| z.is_finite() && z.abs() > 0.0));

    let (wh_sub, _) = run_complex_eigh(v_sub, false)?;
    let wh_vals = decode_real(&wh_sub, DType::F64)?;
    assert!(wh_vals.iter().all(|&v| v.is_finite() && v > 0.0));
    assert!(((wh_vals[0] - sub) / sub).abs() < 1e-6);

    let (_, sv_sub, _) = run_complex_svd(v_sub, true)?;
    let sv_vals = decode_real(&sv_sub, DType::F64)?;
    assert!(sv_vals.iter().all(|&v| v.is_finite() && v > 0.0));
    assert!(((sv_vals[0] - 2.0 * sub) / (2.0 * sub)).abs() < 1e-6);

    // 4. Unused triangle containing NaN is ignored by cholesky and eigh.
    let tri_nan_lower = c128_buf(&[(4.0, 0.0), (f64::NAN, f64::NAN), (1.0, 2.0), (5.0, 0.0)])?;
    let vl_nan = TensorView {
        buf: &tri_nan_lower,
        shape: &s2,
        strides: &st2,
        offset: 0,
        dtype: DType::Complex128,
    };
    let chol_l = decode_c(&run_complex_cholesky(vl_nan, false)?, DType::Complex128)?;
    assert!(chol_l.iter().all(|z| z.is_finite()));
    let (eh_w, eh_v) = run_complex_eigh(vl_nan, false)?;
    assert!(decode_real(&eh_w, DType::F64)?
        .iter()
        .all(|v| v.is_finite()));
    assert!(decode_c(&eh_v, DType::Complex128)?
        .iter()
        .all(|z| z.is_finite()));

    // 5. Rectangular wide QR (3x5, QrMode::R) and wide LU (2x4).
    let s35 = Shape::new(&[3, 5]);
    let st35 = Strides::contiguous(&s35);
    let wide_pairs: Vec<(f64, f64)> = (0..15)
        .map(|k| ((k as f64) * 0.7 - 4.0, (k as f64) * 0.3 - 2.0))
        .collect();
    let wide_c: Vec<C64> = wide_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b_wide = c128_buf(&wide_pairs)?;
    let vw = TensorView {
        buf: &b_wide,
        shape: &s35,
        strides: &st35,
        offset: 0,
        dtype: DType::Complex128,
    };
    let (q_empty, r_only) = run_complex_qr(vw, QrMode::R)?;
    assert_eq!(q_empty.byte_len(), 0);
    assert_eq!(decode_c(&r_only, DType::Complex128)?.len(), 15);

    let (pw_b, lw_b, uw_b) = run_complex_lu(vw)?;
    let pw = decode_c(&pw_b, DType::Complex128)?;
    let lw = decode_c(&lw_b, DType::Complex128)?;
    let uw = decode_c(&uw_b, DType::Complex128)?;
    let recon_lu = matmul_c(&pw, &matmul_c(&lw, &uw, 3, 3, 5), 3, 3, 5);
    assert!(max_diff(&recon_lu, &wide_c) < 1e-11);

    // 6. Underdetermined lstsq (2x4): exact A X = B with empty residuals.
    let s24 = Shape::new(&[2, 4]);
    let st24 = Strides::contiguous(&s24);
    let a24_pairs = [
        (1.0, 1.0),
        (2.0, -1.0),
        (-1.0, 0.5),
        (0.5, 2.0),
        (-2.0, 0.5),
        (1.0, 1.5),
        (3.0, -1.0),
        (0.0, 1.0),
    ];
    let a24_c: Vec<C64> = a24_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b2_pairs = [(1.0, -2.0), (3.0, 0.5)];
    let b2_c: Vec<C64> = b2_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let a24_b = c128_buf(&a24_pairs)?;
    let b2_b = c128_buf(&b2_pairs)?;
    let sb2 = Shape::new(&[2]);
    let stb2 = Strides::contiguous(&sb2);
    let (sol_u, res_u, rank_u, sv_u) = run_complex_lstsq(
        TensorView {
            buf: &a24_b,
            shape: &s24,
            strides: &st24,
            offset: 0,
            dtype: DType::Complex128,
        },
        TensorView {
            buf: &b2_b,
            shape: &sb2,
            strides: &stb2,
            offset: 0,
            dtype: DType::Complex128,
        },
        None,
    )?;
    assert_eq!(res_u.byte_len(), 0);
    assert_eq!(rank_u.copy_to_host_i64()?, vec![2]);
    assert_eq!(decode_real(&sv_u, DType::F64)?.len(), 2);
    let sol_u_c = decode_c(&sol_u, DType::Complex128)?;
    assert!(max_diff(&matmul_c(&a24_c, &sol_u_c, 2, 4, 1), &b2_c) < 1e-11);

    // 7. Non-contiguous (transposed) TensorView read test on run_complex_det.
    let t_buf = c128_buf(&[(1.0, 2.0), (3.0, -1.0), (0.0, 4.0), (2.0, 1.0)])?;
    let st_transposed = Strides::new(&[1, 2]);
    let det_t = decode_c(
        &run_complex_det(TensorView {
            buf: &t_buf,
            shape: &s2,
            strides: &st_transposed,
            offset: 0,
            dtype: DType::Complex128,
        })?,
        DType::Complex128,
    )?[0];
    // det(A^T) == det(A) = (1+2i)(2+i) - (3-i)(4i) = (0+5i) - (4+12i) = (-4, -7)
    assert!(det_t.sub(C64::new(-4.0, -7.0)).abs() < 1e-12);

    Ok(())
}

#[test]
fn stress_eig_12x12_repeated_purely_imag_poorly_scaled_and_meta_all() -> FireResult<()> {
    // 1. 12x12 general non-symmetric complex matrix: check residual, trace, and determinant.
    let n12 = 12usize;
    let s12 = Shape::new(&[n12, n12]);
    let st12 = Strides::contiguous(&s12);
    let mut pairs12 = Vec::with_capacity(n12 * n12);
    let mut trace_a = C64::ZERO;
    for i in 0..n12 {
        for j in 0..n12 {
            let seed = (i * 31 + j * 17 + 5) as f64;
            let re = (seed * 0.73).sin() * 2.5 + if i == j { 0.4 * (i as f64) } else { 0.0 };
            let im = (seed * 1.19).cos() * 2.0;
            if i == j {
                trace_a = trace_a.add(C64::new(re, im));
            }
            pairs12.push((re, im));
        }
    }
    let a12: Vec<C64> = pairs12.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b12 = c128_buf(&pairs12)?;
    let v12 = TensorView {
        buf: &b12,
        shape: &s12,
        strides: &st12,
        offset: 0,
        dtype: DType::Complex128,
    };
    let (w12_b, vec12_b) = run_eig(v12, true)?;
    let w12 = decode_c(&w12_b, DType::Complex128)?;
    let vec12 = decode_c(&vec12_b.expect("vec12"), DType::Complex128)?;
    verify_eig_residual(&a12, &w12, &vec12, n12, 1e-10);

    let sum_w = w12.iter().fold(C64::ZERO, |acc, &z| acc.add(z));
    assert!(sum_w.sub(trace_a).abs() < 1e-10, "trace mismatch");
    let prod_w = w12.iter().fold(C64::ONE, |acc, &z| acc.mul(z));
    let det12 = decode_c(&run_complex_det(v12)?, DType::Complex128)?[0];
    assert!(
        prod_w.sub(det12).abs() / det12.abs().max(1.0) < 1e-10,
        "det(A) vs prod(W) mismatch"
    );

    // 2. Rotated diagonalizable matrix with repeated eigenvalues (U diag(2, 2, -1+3i, -1+3i) U^H).
    let s4 = Shape::new(&[4, 4]);
    let st4 = Strides::contiguous(&s4);
    let seed_q = [
        (1.0, 0.5),
        (-0.5, 1.0),
        (0.25, -0.75),
        (1.5, 0.25),
        (0.5, -1.0),
        (2.0, 0.25),
        (-1.0, 0.5),
        (0.0, 1.0),
        (-0.75, 0.25),
        (0.5, 1.25),
        (1.5, -0.5),
        (-0.5, -1.0),
        (1.0, -0.5),
        (-1.0, 0.0),
        (0.5, 1.0),
        (2.0, -0.75),
    ];
    let b_sq = c128_buf(&seed_q)?;
    let (q4_b, _) = run_complex_qr(
        TensorView {
            buf: &b_sq,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::Complex128,
        },
        QrMode::Complete,
    )?;
    let q4 = decode_c(&q4_b, DType::Complex128)?;
    let q4h = conj_transpose(&q4, 4, 4);
    let mut diag4 = vec![C64::ZERO; 16];
    diag4[0] = C64::new(2.0, 0.0);
    diag4[5] = C64::new(2.0, 0.0);
    diag4[10] = C64::new(-1.0, 3.0);
    diag4[15] = C64::new(-1.0, 3.0);
    let rep_mat = matmul_c(&matmul_c(&q4, &diag4, 4, 4, 4), &q4h, 4, 4, 4);
    let rep_pairs: Vec<(f64, f64)> = rep_mat.iter().map(|z| (z.re, z.im)).collect();
    let rep_b = c128_buf(&rep_pairs)?;
    let (w_rep_b, v_rep_b) = run_eig(
        TensorView {
            buf: &rep_b,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    let w_rep = decode_c(&w_rep_b, DType::Complex128)?;
    let v_rep_buf = v_rep_b.expect("v_rep");
    let v_rep = decode_c(&v_rep_buf, DType::Complex128)?;
    verify_eig_residual(&rep_mat, &w_rep, &v_rep, 4, 1e-11);
    // Eigenvectors for diagonalizable repeated eigenvalues must remain full-rank.
    let det_v_rep = decode_c(
        &run_complex_det(TensorView {
            buf: &v_rep_buf,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::Complex128,
        })?,
        DType::Complex128,
    )?[0];
    assert!(
        det_v_rep.abs() > 0.1,
        "repeated eigenvectors collapsed: det={det_v_rep:?}"
    );

    // 3. Purely imaginary 3x3 & poorly-scaled 3x3 (balancing check).
    let s3 = Shape::new(&[3, 3]);
    let st3 = Strides::contiguous(&s3);
    let imag_pairs = [
        (0.0, 0.0),
        (0.0, 2.0),
        (0.0, 0.0),
        (0.0, 2.0),
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 0.0),
    ];
    let imag_c: Vec<C64> = imag_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b_im = c128_buf(&imag_pairs)?;
    let (wim, vim) = run_eig(
        TensorView {
            buf: &b_im,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    verify_eig_residual(
        &imag_c,
        &decode_c(&wim, DType::Complex128)?,
        &decode_c(&vim.expect("vim"), DType::Complex128)?,
        3,
        1e-11,
    );

    let scaled_pairs = [
        (1.0, 0.0),
        (1e6, 0.0),
        (0.0, 0.0),
        (1e-6, 0.0),
        (2.0, 1.0),
        (1e5, 0.0),
        (0.0, 0.0),
        (1e-5, 0.0),
        (-3.0, 0.5),
    ];
    let scaled_c: Vec<C64> = scaled_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
    let b_sc = c128_buf(&scaled_pairs)?;
    let (wsc, vsc) = run_eig(
        TensorView {
            buf: &b_sc,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        },
        true,
    )?;
    verify_eig_residual(
        &scaled_c,
        &decode_c(&wsc, DType::Complex128)?,
        &decode_c(&vsc.expect("vsc"), DType::Complex128)?,
        3,
        1e-9,
    );

    // 4. Rank-deficient overdetermined lstsq (4x3 rank 2): empty residuals and rank == 2.
    let s43 = Shape::new(&[4, 3]);
    let st43 = Strides::contiguous(&s43);
    let rd_pairs = [
        (1.0, 1.0),
        (0.0, 1.0),
        (2.0, 2.0),
        (2.0, -1.0),
        (1.0, 0.0),
        (4.0, -2.0),
        (-1.0, 2.0),
        (1.0, 1.0),
        (-2.0, 4.0),
        (0.5, 0.5),
        (-1.0, 2.0),
        (1.0, 1.0),
    ];
    let rd_b = c128_buf(&rd_pairs)?;
    let sb4 = Shape::new(&[4]);
    let stb4 = Strides::contiguous(&sb4);
    let rhs4 = c128_buf(&[(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0), (2.0, -1.0)])?;
    let (_, res_rd, rank_rd, _) = run_complex_lstsq(
        TensorView {
            buf: &rd_b,
            shape: &s43,
            strides: &st43,
            offset: 0,
            dtype: DType::Complex128,
        },
        TensorView {
            buf: &rhs4,
            shape: &sb4,
            strides: &stb4,
            offset: 0,
            dtype: DType::Complex128,
        },
        None,
    )?;
    assert_eq!(rank_rd.copy_to_host_i64()?, vec![2]);
    assert_eq!(res_rd.byte_len(), 0);

    // 5. Device::Meta coverage across all 16 public entry points.
    let sm = Shape::new(&[2, 3, 3]);
    let stm = Strides::contiguous(&sm);
    let sp = Shape::new(&[2, 3]);
    let stp = Strides::contiguous(&sp);
    let m_c = meta::empty_output(&sm, DType::Complex64);
    let m_p = meta::empty_output(&sp, DType::I32);
    let vm = TensorView {
        buf: &m_c,
        shape: &sm,
        strides: &stm,
        offset: 0,
        dtype: DType::Complex64,
    };
    let vp = TensorView {
        buf: &m_p,
        shape: &sp,
        strides: &stp,
        offset: 0,
        dtype: DType::I32,
    };
    assert_eq!(run_complex_matmul(vm, vm)?.1.device(), Device::Meta);
    assert_eq!(run_eig(vm, true)?.0.device(), Device::Meta);
    assert_eq!(run_complex_cholesky(vm, false)?.device(), Device::Meta);
    assert_eq!(run_complex_lu_factor(vm)?.0.device(), Device::Meta);
    assert_eq!(run_complex_lu(vm)?.0.device(), Device::Meta);
    assert_eq!(
        run_complex_lu_solve(vm, vp, vm, true, true)?.device(),
        Device::Meta
    );
    assert_eq!(run_complex_solve(vm, vm, true)?.device(), Device::Meta);
    assert_eq!(
        run_complex_solve_triangular(vm, vm, true, true, false)?.device(),
        Device::Meta
    );
    assert_eq!(run_complex_inv(vm)?.device(), Device::Meta);
    assert_eq!(run_complex_inv_ex(vm)?.1.device(), Device::Meta);
    assert_eq!(run_complex_det(vm)?.device(), Device::Meta);
    let (msign, mlog) = run_complex_slogdet(vm)?;
    assert_eq!(msign.byte_len(), 2 * 8);
    assert_eq!(mlog.byte_len(), 2 * 4);
    assert_eq!(
        run_complex_qr(vm, QrMode::Reduced)?.0.device(),
        Device::Meta
    );
    let (mew, mev) = run_complex_eigh(vm, false)?;
    assert_eq!(mew.byte_len(), 2 * 3 * 4);
    assert_eq!(mev.byte_len(), 2 * 9 * 8);
    let (msu, mss, msvh) = run_complex_svd(vm, false)?;
    assert_eq!(msu.byte_len(), 2 * 9 * 8);
    assert_eq!(mss.byte_len(), 2 * 3 * 4);
    assert_eq!(msvh.byte_len(), 2 * 9 * 8);
    let (msol, mres, mrank, msv) = run_complex_lstsq(vm, vm, None)?;
    assert_eq!(msol.byte_len(), 2 * 9 * 8);
    assert_eq!(mres.byte_len(), 0);
    assert_eq!(mrank.byte_len(), 2 * 8);
    assert_eq!(msv.byte_len(), 2 * 3 * 4);

    Ok(())
}

#[test]
fn complex_qr_real_diagonal_all_modes_and_shapes() -> FireResult<()> {
    let cases = [
        (
            "square_3x3",
            3,
            3,
            vec![
                (1.2, -0.7),
                (-0.5, 2.1),
                (0.8, 1.3),
                (-2.0, 0.4),
                (1.5, -1.2),
                (0.3, -0.9),
                (0.6, 1.8),
                (-1.1, -0.5),
                (2.2, 0.7),
            ],
        ),
        (
            "tall_4x3",
            4,
            3,
            vec![
                (1.0, 2.0),
                (-0.5, 1.0),
                (2.0, -1.5),
                (0.0, -1.0),
                (3.0, 0.5),
                (-1.0, 2.0),
                (2.5, 0.25),
                (1.0, -2.0),
                (0.5, 1.0),
                (-1.5, 1.0),
                (0.5, 1.5),
                (2.0, 0.0),
            ],
        ),
        (
            "wide_3x5",
            3,
            5,
            (0..15)
                .map(|idx| ((idx as f64) * 0.7 - 4.0, (idx as f64) * 0.45 - 2.5))
                .collect(),
        ),
        (
            "row_1x3",
            1,
            3,
            vec![(-1.5, 2.0), (0.5, -1.25), (3.0, 0.75)],
        ),
        (
            "real_valued_2x2",
            2,
            2,
            vec![(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)],
        ),
    ];

    for (dtype, tol) in [(DType::Complex64, 1e-5), (DType::Complex128, 1e-11)] {
        for (name, m, n, pairs) in &cases {
            let m = *m;
            let n = *n;
            let k = m.min(n);
            let shape = Shape::new(&[m, n]);
            let strides = Strides::contiguous(&shape);
            let buf = if dtype == DType::Complex64 {
                c64_buf(pairs)?
            } else {
                c128_buf(pairs)?
            };
            let a_c: Vec<C64> = if dtype == DType::Complex64 {
                pairs
                    .iter()
                    .map(|&(r, i)| C64::new((r as f32) as f64, (i as f32) as f64))
                    .collect()
            } else {
                pairs.iter().map(|&(r, i)| C64::new(r, i)).collect()
            };
            let view = TensorView {
                buf: &buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype,
            };

            let (q_red_b, r_red_b) = run_complex_qr(view, QrMode::Reduced)?;
            let q_red = decode_c(&q_red_b, dtype)?;
            let r_red = decode_c(&r_red_b, dtype)?;
            assert!(
                max_diff(&matmul_c(&q_red, &r_red, m, k, n), &a_c) < tol,
                "{name} ({dtype}) Reduced Q@R != A"
            );
            assert!(
                max_diff(
                    &matmul_c(&conj_transpose(&q_red, m, k), &q_red, k, m, k),
                    &eye_c(k)
                ) < tol,
                "{name} ({dtype}) Reduced Q^H@Q != I"
            );

            let (q_cmp_b, r_cmp_b) = run_complex_qr(view, QrMode::Complete)?;
            let q_cmp = decode_c(&q_cmp_b, dtype)?;
            let r_cmp = decode_c(&r_cmp_b, dtype)?;
            assert!(
                max_diff(&matmul_c(&q_cmp, &r_cmp, m, m, n), &a_c) < tol,
                "{name} ({dtype}) Complete Q@R != A"
            );
            assert!(
                max_diff(
                    &matmul_c(&conj_transpose(&q_cmp, m, m), &q_cmp, m, m, m),
                    &eye_c(m)
                ) < tol,
                "{name} ({dtype}) Complete Q^H@Q != I"
            );

            let (q_r_b, r_only_b) = run_complex_qr(view, QrMode::R)?;
            assert_eq!(q_r_b.byte_len(), 0);
            let r_only = decode_c(&r_only_b, dtype)?;

            for i in 0..k {
                let dr = r_red[i * n + i];
                let dc = r_cmp[i * n + i];
                let do_ = r_only[i * n + i];
                assert_eq!(dr.im, 0.0, "{name} ({dtype}) Reduced R[{i},{i}].im != 0");
                assert_eq!(dc.im, 0.0, "{name} ({dtype}) Complete R[{i},{i}].im != 0");
                assert_eq!(do_.im, 0.0, "{name} ({dtype}) R-mode R[{i},{i}].im != 0");
                assert!(dr.re >= 0.0 && dc.re >= 0.0 && do_.re >= 0.0);
            }
            assert!(max_diff(&r_only, &r_red) == 0.0);
            assert!(max_diff(&r_cmp[..k * n], &r_red) == 0.0);
        }
    }
    Ok(())
}

#[test]
fn complex_lu_det_slogdet_inv_ex_nan_propagation() -> FireResult<()> {
    let s2 = Shape::new(&[2, 2]);
    let st2 = Strides::contiguous(&s2);

    // Direct LU pivot check on [[0, 1], [NaN, 1]]: NaN must be pivoted and propagated.
    let a1_c = [C64::ZERO, C64::ONE, C64::new(f64::NAN, 0.0), C64::ONE];
    let (lu1, piv1, _) = lu_factor_complex_single(&a1_c, 2, 2);
    assert_eq!(piv1[0], 2);
    assert!(lu1[0].is_nan() && lu1[3].is_nan());

    let nan_cases: [(&str, [(f64, f64); 4]); 4] = [
        (
            "nan_below_zero_pivot",
            [(0.0, 0.0), (1.0, 0.0), (f64::NAN, 0.0), (1.0, 0.0)],
        ),
        (
            "nan_off_diag_zero_col",
            [(0.0, 0.0), (f64::NAN, 0.0), (0.0, 0.0), (1.0, 0.0)],
        ),
        (
            "imag_nan_below_zero_pivot",
            [(0.0, 0.0), (1.0, 0.0), (0.0, f64::NAN), (1.0, 0.0)],
        ),
        (
            "inf_elimination_nan_pivot",
            [
                (1.0, 0.0),
                (f64::INFINITY, 0.0),
                (1.0, 0.0),
                (f64::INFINITY, 0.0),
            ],
        ),
    ];

    for dtype in [DType::Complex64, DType::Complex128] {
        let real_dt = dtype.real_dtype();
        for (name, pairs) in &nan_cases {
            let buf = if dtype == DType::Complex64 {
                c64_buf(pairs)?
            } else {
                c128_buf(pairs)?
            };
            let view = TensorView {
                buf: &buf,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype,
            };

            let det = decode_c(&run_complex_det(view)?, dtype)?[0];
            assert!(
                det.is_nan(),
                "{name} ({dtype}): expected NaN det, got {det:?}"
            );

            let (sign_b, log_b) = run_complex_slogdet(view)?;
            let sign = decode_c(&sign_b, dtype)?[0];
            let logabs = decode_real(&log_b, real_dt)?[0];
            assert!(
                sign.is_nan() && logabs.is_nan(),
                "{name} ({dtype}): expected (NaN, NaN) slogdet, got ({sign:?}, {logabs:?})"
            );

            let (inv_b, info_b) = run_complex_inv_ex(view)?;
            let inv = decode_c(&inv_b, dtype)?;
            let info = info_b.copy_to_host_i32()?[0];
            assert_eq!(info, 0, "{name} ({dtype}): expected info == 0");
            for (idx, z) in inv.iter().enumerate() {
                assert!(
                    z.is_nan() && !z.re.is_infinite() && !z.im.is_infinite(),
                    "{name} ({dtype}): inv[{idx}] expected NaN (not inf), got {z:?}"
                );
            }
        }
    }
    Ok(())
}
