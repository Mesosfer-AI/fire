use fire_backend::cpu::linalg_decomp::QrMode;
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use super::helpers::{
    adjoint_or_t, checked_product, f64_vec_to_tensor, norm2_f64, require_matrix_shape,
    require_square_shape, shape_with_tail, validate_linalg_dtype, validate_real_linalg_float,
};
use crate::autograd::no_grad;
use crate::ops::complex_fft::{complex, imag, real};
use crate::ops::linalg_full::{qr, svd};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

fn deterministic_normal_like(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
    if dtype.is_complex() {
        let real_dt = dtype.real_dtype();
        let re_f32 = Tensor::randn(shape, 0, device)?;
        let im_f32 = Tensor::randn(shape, 1, device)?;
        let re = if real_dt == DType::F32 {
            re_f32
        } else {
            re_f32.to_dtype(real_dt)?
        };
        let im = if real_dt == DType::F32 {
            im_f32
        } else {
            im_f32.to_dtype(real_dt)?
        };
        complex(&re, &im)
    } else {
        let r_f32 = Tensor::randn(shape, 0, device)?;
        if dtype == DType::F32 {
            Ok(r_f32)
        } else {
            r_f32.to_dtype(dtype)
        }
    }
}

/// Computes a randomized low-rank SVD `(U, S, V)` such that `A - M ≈ U @ diag(S) @ V^H` using the
/// Halko-Martinsson-Tropp subspace iteration algorithm with deterministic seed `0`, matching
/// `torch.svd_lowrank`.
pub fn svd_lowrank(
    a: &Tensor,
    q: Option<usize>,
    niter: usize,
    m: Option<&Tensor>,
) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("svd_lowrank", a)?;
    let _ = require_matrix_shape(a.shape(), "svd_lowrank")?;
    let a_work = match m {
        Some(mt) => {
            validate_same_device("svd_lowrank", a, mt)?;
            validate_same_dtype("svd_lowrank", a, mt)?;
            a.sub(mt)?
        }
        None => a.clone(),
    };
    let (batch, rows, cols) = require_matrix_shape(a_work.shape(), "svd_lowrank")?;

    let q_eff = q.unwrap_or(6).min(rows.min(cols));
    let dt = a.dtype();
    let dev = a.device();
    if q_eff == 0 {
        let u_shape = shape_with_tail(batch, &[rows, 0])?;
        let s_shape = shape_with_tail(batch, &[0])?;
        let v_shape = shape_with_tail(batch, &[cols, 0])?;
        return Ok((
            Tensor::zeros(u_shape.dims(), dt, dev)?,
            Tensor::zeros(s_shape.dims(), dt.real_dtype(), dev)?,
            Tensor::zeros(v_shape.dims(), dt, dev)?,
        ));
    }

    if rows < cols {
        let (u_t, s, v_t) = svd_lowrank_tall(&adjoint_or_t(&a_work)?, q_eff, niter)?;
        return Ok((v_t, s, u_t));
    }
    svd_lowrank_tall(&a_work, q_eff, niter)
}

fn svd_lowrank_tall(a: &Tensor, q: usize, niter: usize) -> FireResult<(Tensor, Tensor, Tensor)> {
    let (batch, _rows, cols) = require_matrix_shape(a.shape(), "svd_lowrank")?;
    let r_shape = shape_with_tail(batch, &[cols, q])?;
    let r = no_grad(|| deterministic_normal_like(r_shape.dims(), a.dtype(), a.device()))?;

    let a_adj = adjoint_or_t(a)?;
    let (mut q_mat, _) = qr(&a.matmul(&r)?, QrMode::Reduced)?;
    for _ in 0..niter {
        let (q_tmp, _) = qr(&a_adj.matmul(&q_mat)?, QrMode::Reduced)?;
        let (q_next, _) = qr(&a.matmul(&q_tmp)?, QrMode::Reduced)?;
        q_mat = q_next;
    }

    let b = adjoint_or_t(&q_mat)?.matmul(a)?;
    let (u_b, s, vh) = svd(&b, false)?;
    let u = q_mat.matmul(&u_b)?;
    let v = adjoint_or_t(&vh)?;
    Ok((u, s, v))
}

/// Performs low-rank Principal Component Analysis `(U, S, V)` (centering column means when
/// `center = true`) by delegating to [`svd_lowrank`], matching `torch.pca_lowrank`.
pub fn pca_lowrank(
    a: &Tensor,
    q: Option<usize>,
    center: bool,
    niter: usize,
) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("pca_lowrank", a)?;
    let (_batch, rows, _cols) = require_matrix_shape(a.shape(), "pca_lowrank")?;
    if !center || rows == 0 {
        return svd_lowrank(a, q, niter, None);
    }
    let mean = if a.dtype().is_complex() {
        let re_mean = real(a)?.mean_dim(-2, true)?;
        let im_mean = imag(a)?.mean_dim(-2, true)?;
        complex(&re_mean, &im_mean)?
    } else {
        a.mean_dim(-2, true)?
    };
    svd_lowrank(a, q, niter, Some(&mean))
}

/// Cyclic Jacobi symmetric eigensolver in `f64` for small projected Rayleigh-Ritz matrices `r x r`.
/// Returns `(eigenvalues, eigenvectors_col_major_in_row_major_buf)` sorted ascending.
pub(super) fn jacobi_eigh_f64(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if mat.iter().any(|v| !v.is_finite()) {
        return (vec![f64::NAN; n], vec![f64::NAN; n * n]);
    }
    if n == 1 {
        return (vec![mat[0]], vec![1.0]);
    }
    let mut s = vec![0.0f64; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        s[i * n + i] = mat[i * n + i];
        max_abs = max_abs.max(s[i * n + i].abs());
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            s[i * n + j] = avg;
            s[j * n + i] = avg;
            max_abs = max_abs.max(avg.abs());
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if max_abs == 0.0 {
        return (vec![0.0f64; n], v);
    }
    for x in &mut s {
        *x /= max_abs;
    }

    for _sweep in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s[p * n + q];
                let app = s[p * n + p];
                let aqq = s[q * n + q];
                let thresh = 1e-15 * (app.abs() + aqq.abs()).max(1e-300);
                if apq.abs() <= thresh {
                    continue;
                }
                rotated = true;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let rho = sn / (1.0 + c);

                s[p * n + p] = app - t * apq;
                s[q * n + q] = aqq + t * apq;
                s[p * n + q] = 0.0;
                s[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let srp = s[r * n + p];
                    let srq = s[r * n + q];
                    let new_rp = srp - sn * (srq + rho * srp);
                    let new_rq = srq + sn * (srp - rho * srq);
                    s[r * n + p] = new_rp;
                    s[p * n + r] = new_rp;
                    s[r * n + q] = new_rq;
                    s[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp - sn * (vrq + rho * vrp);
                    v[r * n + q] = vrq + sn * (vrp - rho * vrq);
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| s[a_i * n + a_i].total_cmp(&s[b_i * n + b_i]));

    let mut w = vec![0.0f64; n];
    let mut v_sorted = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        w[new_col] = s[old_col * n + old_col] * max_abs;
        for r in 0..n {
            v_sorted[r * n + new_col] = v[r * n + old_col];
        }
    }
    (w, v_sorted)
}

/// Multiplies `mat [n, n]` by column vector `vec [n]`.
fn matvec_f64(mat: &[f64], vec: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = 0.0f64;
        let row = &mat[i * n..(i + 1) * n];
        for (j, &v) in vec.iter().enumerate() {
            sum += row[j] * v;
        }
        out[i] = sum;
    }
    out
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn apply_b_f64(b_opt: Option<&[f64]>, v: &[f64], n: usize) -> Vec<f64> {
    match b_opt {
        Some(b) => matvec_f64(b, v, n),
        None => v.to_vec(),
    }
}

/// Two-pass Modified B-Gram-Schmidt orthonormalization of column vectors against `existing`
/// B-orthonormal basis `(q_cols, bq_cols)`. Returns newly accepted `(q_new, bq_new)` columns
/// without exceeding total dimension `n`.
fn append_b_orthonormal_f64(
    candidates: &[Vec<f64>],
    b_opt: Option<&[f64]>,
    q_cols: &mut Vec<Vec<f64>>,
    bq_cols: &mut Vec<Vec<f64>>,
    n: usize,
) -> FireResult<()> {
    for cand in candidates {
        if q_cols.len() >= n {
            break;
        }
        let mut v = cand.clone();
        let bv_init = apply_b_f64(b_opt, &v, n);
        let init_sq = dot_f64(&v, &bv_init);
        if !init_sq.is_finite() || init_sq < -1e-10 {
            return Err(FireError::InvalidArgument(
                "lobpcg: B matrix is not symmetric positive-definite".into(),
            ));
        }
        let orig_norm = init_sq.max(0.0).sqrt();
        if orig_norm <= 1e-15 {
            continue;
        }

        for _pass in 0..2 {
            for (qj, bqj) in q_cols.iter().zip(bq_cols.iter()) {
                let proj = dot_f64(bqj, &v);
                for (vi, &qji) in v.iter_mut().zip(qj) {
                    *vi -= proj * qji;
                }
            }
        }
        let bv = apply_b_f64(b_opt, &v, n);
        let sq = dot_f64(&v, &bv);
        if !sq.is_finite() || sq < -1e-10 * orig_norm * orig_norm {
            return Err(FireError::InvalidArgument(
                "lobpcg: B matrix is not symmetric positive-definite".into(),
            ));
        }
        let bn = sq.max(0.0).sqrt();
        if bn > 1e-11 * orig_norm && bn > 1e-14 {
            let inv_bn = 1.0 / bn;
            for x in &mut v {
                *x *= inv_bn;
            }
            let mut bv_norm = bv;
            for x in &mut bv_norm {
                *x *= inv_bn;
            }
            q_cols.push(v);
            bq_cols.push(bv_norm);
        }
    }
    Ok(())
}

/// Runs single-matrix LOBPCG on symmetric `a [n, n]` and optional SPD `b [n, n]`.
#[allow(clippy::too_many_arguments)]
fn lobpcg_single_f64(
    a_raw: &[f64],
    b_raw: Option<&[f64]>,
    x_init: Option<(&[f64], usize)>,
    n: usize,
    k: usize,
    m_target: usize,
    largest: bool,
    tol: f64,
    niter: usize,
) -> FireResult<(Vec<f64>, Vec<f64>)> {
    // Symmetrize A and B cleanly.
    let mut a = vec![0.0f64; n * n];
    let mut norm_a_sq = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a_raw[i * n + j] + a_raw[j * n + i]);
            a[i * n + j] = v;
            norm_a_sq += v * v;
        }
    }
    let norm_a = norm_a_sq.sqrt();

    let (b_sym, norm_b) = match b_raw {
        Some(br) => {
            let mut bs = vec![0.0f64; n * n];
            let mut nb_sq = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let v = 0.5 * (br[i * n + j] + br[j * n + i]);
                    bs[i * n + j] = v;
                    nb_sq += v * v;
                }
            }
            (Some(bs), nb_sq.sqrt())
        }
        None => (None, (n as f64).sqrt()),
    };
    let b_ref = b_sym.as_deref();

    // Build initial subspace X (m columns, B-orthonormal).
    let mut init_cols: Vec<Vec<f64>> = Vec::new();
    let m = if let Some((x_buf, x_cols)) = x_init {
        for c in 0..x_cols {
            let mut col = Vec::with_capacity(n);
            for r in 0..n {
                col.push(x_buf[r * x_cols + c]);
            }
            init_cols.push(col);
        }
        x_cols
    } else {
        let mut rng = Generator::new(0);
        for _ in 0..m_target {
            let mut col = Vec::with_capacity(n);
            for _ in 0..n {
                col.push(f64::from(rng.next_normal_f32()));
            }
            init_cols.push(col);
        }
        m_target
    };

    let mut x_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut bx_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    append_b_orthonormal_f64(&init_cols, b_ref, &mut x_cols, &mut bx_cols, n)?;
    // Complete with standard basis vectors if initial X was rank-deficient.
    for basis in 0..n {
        if x_cols.len() >= m {
            break;
        }
        let mut e = vec![0.0f64; n];
        e[basis] = 1.0;
        append_b_orthonormal_f64(&[e], b_ref, &mut x_cols, &mut bx_cols, n)?;
    }
    let m_eff = x_cols.len();
    if m_eff < k {
        return Err(FireError::InvalidArgument(format!(
            "lobpcg: initial basis rank ({m_eff}) is less than requested k ({k})"
        )));
    }

    // Helper: Rayleigh-Ritz projection on B-orthonormal basis `q_cols`.
    let rayleigh_ritz = |q_cols: &[Vec<f64>]| -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        let r = q_cols.len();
        let aq_cols: Vec<Vec<f64>> = q_cols.iter().map(|q| matvec_f64(&a, q, n)).collect();
        let mut h = vec![0.0f64; r * r];
        for i in 0..r {
            for j in i..r {
                let v = dot_f64(&q_cols[i], &aq_cols[j]);
                h[i * r + j] = v;
                h[j * r + i] = v;
            }
        }
        let (mut vals, mut vecs) = jacobi_eigh_f64(&h, r);
        if largest {
            vals.reverse();
            for row in 0..r {
                for c in 0..(r / 2) {
                    vecs.swap(row * r + c, row * r + (r - 1 - c));
                }
            }
        }
        (vals, vecs, aq_cols)
    };

    // Initial Rayleigh-Ritz on X.
    let (vals0, vecs0, ax0) = rayleigh_ritz(&x_cols);
    let mut lambda = vals0[..m_eff].to_vec();
    let mut x_next = vec![vec![0.0f64; n]; m_eff];
    let mut ax_cols = vec![vec![0.0f64; n]; m_eff];
    let mut bx_next = vec![vec![0.0f64; n]; m_eff];
    for c in 0..m_eff {
        for j in 0..m_eff {
            let coef = vecs0[j * m_eff + c];
            for i in 0..n {
                x_next[c][i] += coef * x_cols[j][i];
                ax_cols[c][i] += coef * ax0[j][i];
                bx_next[c][i] += coef * bx_cols[j][i];
            }
        }
    }
    x_cols = x_next;
    bx_cols = bx_next;

    let mut p_cols: Vec<Vec<f64>> = Vec::new();

    for _iter in 0..niter {
        // Compute residuals R_i = A x_i - lambda_i B x_i for i in 0..m_eff.
        let mut active_w: Vec<Vec<f64>> = Vec::new();
        let mut all_k_converged = true;
        for c in 0..m_eff {
            let mut r_vec = vec![0.0f64; n];
            let lam = lambda[c];
            for i in 0..n {
                r_vec[i] = ax_cols[c][i] - lam * bx_cols[c][i];
            }
            let rn = norm2_f64(&r_vec);
            let thresh = tol * (norm_a + lam.abs() * norm_b).max(1.0);
            if rn > thresh {
                if c < k {
                    all_k_converged = false;
                }
                active_w.push(r_vec);
            }
        }
        if all_k_converged {
            break;
        }

        // Build B-orthonormal trial subspace Q = orth_B([X, W, P]).
        let mut q_cols = x_cols.clone();
        let mut bq_cols = bx_cols.clone();
        append_b_orthonormal_f64(&active_w, b_ref, &mut q_cols, &mut bq_cols, n)?;
        if !p_cols.is_empty() {
            append_b_orthonormal_f64(&p_cols, b_ref, &mut q_cols, &mut bq_cols, n)?;
        }
        let r = q_cols.len();
        if r == m_eff {
            break;
        }

        let (vals, vecs, aq_cols) = rayleigh_ritz(&q_cols);
        lambda = vals[..m_eff].to_vec();

        let mut new_x = vec![vec![0.0f64; n]; m_eff];
        let mut new_ax = vec![vec![0.0f64; n]; m_eff];
        let mut new_bx = vec![vec![0.0f64; n]; m_eff];
        let mut new_p = vec![vec![0.0f64; n]; m_eff];

        for c in 0..m_eff {
            for j in 0..r {
                let coef = vecs[j * r + c];
                for i in 0..n {
                    new_x[c][i] += coef * q_cols[j][i];
                    new_ax[c][i] += coef * aq_cols[j][i];
                    new_bx[c][i] += coef * bq_cols[j][i];
                }
                if j >= m_eff {
                    for i in 0..n {
                        new_p[c][i] += coef * q_cols[j][i];
                    }
                }
            }
        }
        x_cols = new_x;
        ax_cols = new_ax;
        bx_cols = new_bx;
        p_cols = new_p;
    }

    let out_w = lambda[..k].to_vec();
    let mut out_v = vec![0.0f64; n * k];
    for c in 0..k {
        for r in 0..n {
            out_v[r * k + c] = x_cols[c][r];
        }
    }
    Ok((out_w, out_v))
}

/// Computes the `k` largest or smallest eigenpairs `(eigenvalues [..., k], eigenvectors [..., N, k])`
/// of symmetric matrices `A` (or generalized symmetric-definite `A v = lambda B v`) via Locally
/// Optimal Block Preconditioned Conjugate Gradient (LOBPCG), matching `torch.lobpcg`.
#[allow(clippy::too_many_arguments)]
pub fn lobpcg(
    a: &Tensor,
    k: usize,
    b: Option<&Tensor>,
    x: Option<&Tensor>,
    n: Option<usize>,
    largest: bool,
    tol: f64,
    niter: usize,
) -> FireResult<(Tensor, Tensor)> {
    validate_real_linalg_float("lobpcg", a)?;
    let (a_batch, mat_n) = require_square_shape(a.shape(), "lobpcg")?;
    if k > mat_n {
        return Err(FireError::InvalidArgument(format!(
            "lobpcg: requested k ({k}) exceeds matrix size ({mat_n})"
        )));
    }
    if tol.is_nan() {
        return Err(FireError::InvalidArgument(
            "lobpcg: tol cannot be NaN".into(),
        ));
    }

    let mut out_batch_shape = Shape::try_new(a_batch)?;
    if let Some(bt) = b {
        validate_same_device("lobpcg", a, bt)?;
        validate_same_dtype("lobpcg", a, bt)?;
        let (b_batch, bn) = require_square_shape(bt.shape(), "lobpcg")?;
        if bn != mat_n {
            return Err(FireError::ShapeMismatch(format!(
                "lobpcg: B shape {} must match A size {mat_n}",
                bt.shape()
            )));
        }
        out_batch_shape = Shape::broadcast(&out_batch_shape, &Shape::try_new(b_batch)?)?;
    }
    let mut x_cols = 0usize;
    if let Some(xt) = x {
        validate_same_device("lobpcg", a, xt)?;
        validate_same_dtype("lobpcg", a, xt)?;
        let (x_batch, xn, xm) = require_matrix_shape(xt.shape(), "lobpcg")?;
        if xn != mat_n {
            return Err(FireError::ShapeMismatch(format!(
                "lobpcg: X.size(-2) ({xn}) must match A size ({mat_n})"
            )));
        }
        if xm < k {
            return Err(FireError::InvalidArgument(format!(
                "lobpcg: X.size(-1) ({xm}) must be >= k ({k})"
            )));
        }
        x_cols = xm;
        out_batch_shape = Shape::broadcast(&out_batch_shape, &Shape::try_new(x_batch)?)?;
    }

    let out_batch = out_batch_shape.dims();
    let w_shape = shape_with_tail(out_batch, &[k])?;
    let v_shape = shape_with_tail(out_batch, &[mat_n, k])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || k == 0 || mat_n == 0 || w_shape.numel() == 0 {
        return Ok((
            Tensor::zeros(w_shape.dims(), dt, dev)?,
            Tensor::zeros(v_shape.dims(), dt, dev)?,
        ));
    }

    let eff_tol = if tol <= 0.0 {
        finfo(dt)?.eps.sqrt()
    } else {
        tol
    };
    let m_target = n.unwrap_or(k).max(k).min(mat_n);

    let a_exp_shape = shape_with_tail(out_batch, &[mat_n, mat_n])?;
    let a_exp = if a.dims() == a_exp_shape.dims() {
        a.clone()
    } else {
        a.expand(a_exp_shape.dims())?
    };
    let b_vals_opt = match b {
        Some(bt) => {
            let b_exp = if bt.dims() == a_exp_shape.dims() {
                bt.clone()
            } else {
                bt.expand(a_exp_shape.dims())?
            };
            Some(b_exp.to_f64_vec()?)
        }
        None => None,
    };
    let x_vals_opt = match x {
        Some(xt) => {
            let x_exp_shape = shape_with_tail(out_batch, &[mat_n, x_cols])?;
            let x_exp = if xt.dims() == x_exp_shape.dims() {
                xt.clone()
            } else {
                xt.expand(x_exp_shape.dims())?
            };
            Some(x_exp.to_f64_vec()?)
        }
        None => None,
    };

    let batch_count = checked_product(out_batch, "lobpcg")?;
    let mat_size = mat_n * mat_n;
    let x_mat = mat_n * x_cols;
    let v_mat = mat_n * k;
    crate::record_host_fallback(dev);

    let a_vals = a_exp.to_f64_vec()?;
    let mut w_all = vec![0.0f64; w_shape.checked_numel()?];
    let mut v_all = vec![0.0f64; v_shape.checked_numel()?];

    for bi in 0..batch_count {
        let a_slice = &a_vals[bi * mat_size..(bi + 1) * mat_size];
        let b_slice = b_vals_opt
            .as_deref()
            .map(|bv| &bv[bi * mat_size..(bi + 1) * mat_size]);
        let x_slice = x_vals_opt
            .as_deref()
            .map(|xv| (&xv[bi * x_mat..(bi + 1) * x_mat], x_cols));
        let (wb, vb) = lobpcg_single_f64(
            a_slice, b_slice, x_slice, mat_n, k, m_target, largest, eff_tol, niter,
        )?;
        w_all[bi * k..(bi + 1) * k].copy_from_slice(&wb);
        v_all[bi * v_mat..(bi + 1) * v_mat].copy_from_slice(&vb);
    }

    Ok((
        f64_vec_to_tensor(&w_all, w_shape.dims(), dt, dev)?,
        f64_vec_to_tensor(&v_all, v_shape.dims(), dt, dev)?,
    ))
}
