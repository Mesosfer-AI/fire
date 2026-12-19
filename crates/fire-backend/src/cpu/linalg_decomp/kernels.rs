use fire_types::{FireError, FireResult};

use super::{LuSolveOpts, QrMode, TriSolveOpts};

// Core single-matrix f64 numerical algorithms

/// Overflow/underflow-safe Euclidean norm of a slice (Blue's / LAPACK `dnrm2` style).
pub(super) fn norm2(x: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    let mut has_inf = false;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() {
            has_inf = true;
            continue;
        }
        let a = v.abs();
        if a > 0.0 {
            if scale < a {
                let r = scale / a;
                ssq = 1.0 + ssq * r * r;
                scale = a;
            } else {
                let r = a / scale;
                ssq += r * r;
            }
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    scale * ssq.sqrt()
}

/// Householder QR on a single `m x n` row-major matrix `a` using LAPACK `dgeqrf` / `dlarfg`
/// sign convention (`alpha = if x0 >= 0.0 { -norm } else { norm }`).
///
/// Returns `(q_opt, r)` where:
/// - `QrMode::Reduced`: `Q [m, k]`, `R [k, n]`
/// - `QrMode::Complete`: `Q [m, m]`, `R [m, n]`
/// - `QrMode::R`: `Q []`, `R [k, n]`
pub(super) fn qr_single(a: &[f64], m: usize, n: usize, mode: QrMode) -> (Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let r_rows = match mode {
        QrMode::Complete => m,
        QrMode::Reduced | QrMode::R => k,
    };
    let q_cols = match mode {
        QrMode::Complete => m,
        QrMode::Reduced => k,
        QrMode::R => 0,
    };

    // Working copy of A (`m x n`), overwritten in place with R in upper triangle and
    // Householder reflector tails below the diagonal.
    let mut work = a.to_vec();
    let mut taus = vec![0.0f64; k];
    let mut col_tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        col_tail.clear();
        for i in (j + 1)..m {
            col_tail.push(work[i * n + j]);
        }
        let tail_norm = norm2(&col_tail);
        if tail_norm == 0.0 {
            taus[j] = 0.0;
            continue;
        }
        let full_norm = x0.hypot(tail_norm);
        // LAPACK `dlarfg` sign convention: beta = -copysign(norm, x0)
        let alpha = if x0 >= 0.0 { -full_norm } else { full_norm };
        let tau = (alpha - x0) / alpha;
        let denom = x0 - alpha;
        taus[j] = tau;
        work[j * n + j] = alpha;
        for i in (j + 1)..m {
            work[i * n + j] /= denom;
        }

        // Apply H_j = I - tau * v * v^T from the left to trailing columns (j+1)..n
        for col in (j + 1)..n {
            let mut dot = work[j * n + col];
            for i in (j + 1)..m {
                dot += work[i * n + j] * work[i * n + col];
            }
            let s = tau * dot;
            work[j * n + col] -= s;
            for i in (j + 1)..m {
                work[i * n + col] -= s * work[i * n + j];
            }
        }
    }

    // Extract clean upper-triangular R of shape `r_rows x n`.
    let mut r_mat = vec![0.0f64; r_rows * n];
    for i in 0..r_rows {
        for col in i..n {
            r_mat[i * n + col] = work[i * n + col];
        }
    }

    if mode == QrMode::R {
        return (Vec::new(), r_mat);
    }

    // Accumulate Q (`m x q_cols`) by applying H_j in reverse order to I[:, :q_cols] (`dorgqr`).
    let mut q_mat = vec![0.0f64; m * q_cols];
    for i in 0..m.min(q_cols) {
        q_mat[i * q_cols + i] = 1.0;
    }

    for j in (0..k).rev() {
        let tau = taus[j];
        if tau == 0.0 {
            continue;
        }
        for col in j..q_cols {
            let mut dot = q_mat[j * q_cols + col];
            for i in (j + 1)..m {
                dot += work[i * n + j] * q_mat[i * q_cols + col];
            }
            let s = tau * dot;
            q_mat[j * q_cols + col] -= s;
            for i in (j + 1)..m {
                q_mat[i * q_cols + col] -= s * work[i * n + j];
            }
        }
    }

    (q_mat, r_mat)
}

/// One-sided Hestenes-Jacobi SVD on a square `n x n` row-major matrix `mat`.
/// Returns `(u [n, n], s [n], vh [n, n])` with `s` sorted descending (`s >= 0`) and
/// orthonormal `u`, `vh` such that `u @ diag(s) @ vh == mat`.
fn svd_square_jacobi(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let v = mat[0];
        if v.is_nan() {
            return (vec![f64::NAN], vec![f64::NAN], vec![f64::NAN]);
        }
        if v >= 0.0 {
            return (vec![1.0], vec![v], vec![1.0]);
        }
        return (vec![1.0], vec![-v], vec![-1.0]);
    }

    let mut max_abs = 0.0f64;
    for &x in mat {
        if !x.is_finite() {
            return (
                vec![f64::NAN; n * n],
                vec![f64::NAN; n],
                vec![f64::NAN; n * n],
            );
        }
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return (eye.clone(), vec![0.0f64; n], eye);
    }

    let mut b: Vec<f64> = mat.iter().map(|&x| x / max_abs).collect();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    const MAX_SWEEPS: usize = 64;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                let thresh = TOL * alpha.sqrt() * beta.sqrt();
                if gamma.abs() <= thresh {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = c * bp - s * bq;
                    b[i * n + q] = s * bp + c * bq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    // Column norms give scaled singular values.
    let mut norms = vec![0.0f64; n];
    let mut col_buf = vec![0.0f64; n];
    for j in 0..n {
        for i in 0..n {
            col_buf[i] = b[i * n + j];
        }
        norms[j] = norm2(&col_buf);
    }

    // Sort indices in descending order of singular value.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_idx, &b_idx| norms[b_idx].total_cmp(&norms[a_idx]));

    let mut s_vals = vec![0.0f64; n];
    let mut u_mat = vec![0.0f64; n * n];
    let mut vh_mat = vec![0.0f64; n * n];

    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        s_vals[new_col] = sig * max_abs;
        // Row `new_col` of Vh is column `old_col` of V.
        for i in 0..n {
            vh_mat[new_col * n + i] = v[i * n + old_col];
        }
    }

    // Build orthonormal U columns with two-pass Modified Gram-Schmidt and nullspace completion
    // for zero/numerically-zero singular values.
    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        let mut candidate = vec![0.0f64; n];
        let mut accepted = false;
        if sig > 0.0 {
            let inv_sig = 1.0 / sig;
            for i in 0..n {
                candidate[i] = b[i * n + old_col] * inv_sig;
            }
            for _pass in 0..2 {
                for prev in 0..new_col {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += u_mat[i * n + prev] * candidate[i];
                    }
                    for i in 0..n {
                        candidate[i] -= dot * u_mat[i * n + prev];
                    }
                }
            }
            let rn = norm2(&candidate);
            if rn > 0.5 {
                let inv_rn = 1.0 / rn;
                for i in 0..n {
                    u_mat[i * n + new_col] = candidate[i] * inv_rn;
                }
                accepted = true;
            }
        }
        if !accepted {
            // Pick standard basis vector with maximal projection onto the orthogonal complement.
            let mut best_norm = -1.0f64;
            let mut best_vec = vec![0.0f64; n];
            for basis in 0..n {
                candidate.fill(0.0);
                candidate[basis] = 1.0;
                for _pass in 0..2 {
                    for prev in 0..new_col {
                        let mut dot = 0.0f64;
                        for i in 0..n {
                            dot += u_mat[i * n + prev] * candidate[i];
                        }
                        for i in 0..n {
                            candidate[i] -= dot * u_mat[i * n + prev];
                        }
                    }
                }
                let rn = norm2(&candidate);
                if rn > best_norm {
                    best_norm = rn;
                    best_vec.copy_from_slice(&candidate);
                }
            }
            if best_norm > 0.0 {
                let inv_rn = 1.0 / best_norm;
                for i in 0..n {
                    u_mat[i * n + new_col] = best_vec[i] * inv_rn;
                }
            } else {
                u_mat[new_col * n + new_col] = 1.0;
            }
        }
    }

    (u_mat, s_vals, vh_mat)
}

/// Canonicalizes SVD singular vector signs: for each `j in 0..k`, ensures the largest-magnitude
/// element in column `j` of `U` is non-negative by simultaneously negating column `j` of `U`
/// and row `j` of `Vh`. This preserves `U @ diag(S) @ Vh == A` and keeps `(U, Vh)` smooth under
/// small input perturbations.
fn canonicalize_svd_signs(
    u: &mut [f64],
    m: usize,
    u_cols: usize,
    vh: &mut [f64],
    vh_rows: usize,
    n: usize,
    k: usize,
) {
    for j in 0..k {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for i in 0..m {
                u[i * u_cols + j] = -u[i * u_cols + j];
            }
            for col in 0..n {
                vh[j * n + col] = -vh[j * n + col];
            }
        }
    }
    for j in k..u_cols {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for i in 0..m {
                u[i * u_cols + j] = -u[i * u_cols + j];
            }
        }
    }
    for j in k..vh_rows {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for col in 0..n {
            let val = vh[j * n + col];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for col in 0..n {
                vh[j * n + col] = -vh[j * n + col];
            }
        }
    }
}

/// SVD on a single `m x n` matrix with `m >= n`.
fn svd_tall_single(
    a: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
    compute_uv: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n);
    let u_cols = if full_matrices { m } else { n };
    if n == 0 {
        let mut u = Vec::new();
        if compute_uv && full_matrices {
            u = vec![0.0f64; m * m];
            for i in 0..m {
                u[i * m + i] = 1.0;
            }
        }
        return (u, Vec::new(), Vec::new());
    }

    if m == n {
        let (mut u, s, mut vh) = svd_square_jacobi(a, n);
        if !compute_uv {
            return (Vec::new(), s, Vec::new());
        }
        canonicalize_svd_signs(&mut u, m, n, &mut vh, n, n, n);
        return (u, s, vh);
    }

    // QR pre-reduction: A = Q @ [R_sq; 0] with R_sq [n, n]
    let qr_mode = if !compute_uv {
        QrMode::R
    } else if full_matrices {
        QrMode::Complete
    } else {
        QrMode::Reduced
    };
    let (q, r) = qr_single(a, m, n, qr_mode);
    // Top n x n block of R (for Complete mode R has m rows, top n rows are R_sq)
    let r_sq = &r[..n * n];
    let (u_r, s, mut vh) = svd_square_jacobi(r_sq, n);
    if !compute_uv {
        return (Vec::new(), s, Vec::new());
    }

    // U[:, :n] = Q[:, :n] @ U_r; if full_matrices, U[:, n:] = Q[:, n:]
    let mut u = vec![0.0f64; m * u_cols];
    for i in 0..m {
        for col in 0..n {
            let mut sum = 0.0f64;
            for l in 0..n {
                sum += q[i * u_cols + l] * u_r[l * n + col];
            }
            u[i * u_cols + col] = sum;
        }
        if full_matrices {
            for col in n..m {
                u[i * u_cols + col] = q[i * u_cols + col];
            }
        }
    }
    canonicalize_svd_signs(&mut u, m, u_cols, &mut vh, n, n, n);
    (u, s, vh)
}

/// General single-matrix SVD handling both `m >= n` and `m < n`.
pub(super) fn svd_single(
    a: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
    compute_uv: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m >= n {
        return svd_tall_single(a, m, n, full_matrices, compute_uv);
    }
    // Wide matrix (`m < n`): compute SVD of A^T (`n x m`), then transpose factors back.
    let mut at = vec![0.0f64; n * m];
    for i in 0..m {
        for j in 0..n {
            at[j * m + i] = a[i * n + j];
        }
    }
    let (u_t, s, vh_t) = svd_tall_single(&at, n, m, full_matrices, compute_uv);
    if !compute_uv {
        return (Vec::new(), s, Vec::new());
    }
    let vh_rows = if full_matrices { n } else { m };
    // U = Vh_t^T (`m x m`)
    let mut u = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            u[i * m + j] = vh_t[j * m + i];
        }
    }
    // Vh = U_t^T (`vh_rows x n`) where U_t is `n x vh_rows`
    let mut vh = vec![0.0f64; vh_rows * n];
    for i in 0..vh_rows {
        for j in 0..n {
            vh[i * n + j] = u_t[j * vh_rows + i];
        }
    }
    canonicalize_svd_signs(&mut u, m, m, &mut vh, vh_rows, n, m);
    (u, s, vh)
}

/// Cholesky decomposition on a single `n x n` symmetric positive-definite matrix.
/// Reads ONLY the lower triangle when `upper == false`, or ONLY the upper triangle when `upper == true`.
pub(super) fn cholesky_single(
    a: &[f64],
    n: usize,
    upper: bool,
    batch_idx: usize,
) -> FireResult<Vec<f64>> {
    let mut out = vec![0.0f64; n * n];
    if !upper {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..j {
                let v = out[j * n + k];
                sum += v * v;
            }
            let diag = a[j * n + j] - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {j}, pivot={diag})"
                )));
            }
            let ljj = diag.sqrt();
            out[j * n + j] = ljj;
            for i in (j + 1)..n {
                let mut s = 0.0f64;
                for k in 0..j {
                    s += out[i * n + k] * out[j * n + k];
                }
                out[i * n + j] = (a[i * n + j] - s) / ljj;
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f64;
            for k in 0..i {
                let v = out[k * n + i];
                sum += v * v;
            }
            let diag = a[i * n + i] - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {i}, pivot={diag})"
                )));
            }
            let uii = diag.sqrt();
            out[i * n + i] = uii;
            for j in (i + 1)..n {
                let mut s = 0.0f64;
                for k in 0..i {
                    s += out[k * n + i] * out[k * n + j];
                }
                out[i * n + j] = (a[i * n + j] - s) / uii;
            }
        }
    }
    Ok(out)
}

/// Partial-pivoting LU factorization (`P @ L @ U = A`, LAPACK `dgetrf` convention) on `m x n`.
/// Returns `(lu [m, n], pivots_1based [min(m, n)], swap_count)`.
pub(super) fn lu_factor_single(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<i32>, usize) {
    let k = m.min(n);
    let mut lu = a.to_vec();
    let mut pivots = vec![0i32; k];
    let mut swaps = 0usize;

    for j in 0..k {
        let mut best_row = j;
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..m {
            let cand = lu[i * n + j].abs();
            if cand > best_abs {
                best_abs = cand;
                best_row = i;
            }
        }
        pivots[j] = (best_row + 1) as i32;
        if best_row != j {
            swaps += 1;
            for c in 0..n {
                lu.swap(j * n + c, best_row * n + c);
            }
        }
        let diag = lu[j * n + j];
        if diag != 0.0 {
            for i in (j + 1)..m {
                let lij = lu[i * n + j] / diag;
                lu[i * n + j] = lij;
                for c in (j + 1)..n {
                    lu[i * n + c] -= lij * lu[j * n + c];
                }
            }
        }
    }

    (lu, pivots, swaps)
}

/// Unpacks `(LU [m, n], pivots_1based [k])` into `(P [m, m], L [m, k], U [k, n])` such that
/// `P @ L @ U == A`.
pub(super) fn lu_unpack_single(
    lu: &[f64],
    pivots: &[i32],
    m: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let mut perm: Vec<usize> = (0..m).collect();
    for (j, &p1) in pivots.iter().enumerate() {
        let p = (p1 - 1) as usize;
        if p < m && p != j {
            perm.swap(j, p);
        }
    }
    let mut p_mat = vec![0.0f64; m * m];
    for (col, &row) in perm.iter().enumerate() {
        p_mat[row * m + col] = 1.0;
    }

    let mut l_mat = vec![0.0f64; m * k];
    for i in 0..m {
        for j in 0..k {
            if i == j {
                l_mat[i * k + j] = 1.0;
            } else if i > j {
                l_mat[i * k + j] = lu[i * n + j];
            }
        }
    }

    let mut u_mat = vec![0.0f64; k * n];
    for i in 0..k {
        for j in i..n {
            u_mat[i * n + j] = lu[i * n + j];
        }
    }

    (p_mat, l_mat, u_mat)
}

/// Solves a square linear system using packed LU (`lu [n, n]`, 1-based `pivots [n]`) on RHS `b`.
/// - `left = true, adjoint = false`: `A X = B` (`B [n, nrhs]`)
/// - `left = true, adjoint = true`: `A^T X = B` (`B [n, nrhs]`)
/// - `left = false, adjoint = false`: `X A = B` (`B [m, n]`)
/// - `left = false, adjoint = true`: `X A^T = B` (`B [m, n]`)
pub(super) fn lu_solve_single(
    lu: &[f64],
    pivots: &[i32],
    b: &[f64],
    opts: LuSolveOpts,
    op: &str,
) -> FireResult<Vec<f64>> {
    let LuSolveOpts {
        n,
        b_rows,
        b_cols,
        left,
        adjoint,
        batch_idx,
    } = opts;
    // Validate pivots and singularity up front.
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 < 1 || (p1 as usize) > n {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pivot[{j}] = {p1} out of range 1..={n} at batch index {batch_idx}"
            )));
        }
        let diag = lu[j * n + j];
        if diag == 0.0 || !diag.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: singular matrix at batch index {batch_idx} (zero or non-finite pivot at index {j})"
            )));
        }
    }

    if !left {
        // X A = B  <=>  A^T X^T = B^T
        // X A^T = B  <=>  A X^T = B^T
        let mut bt = vec![0.0f64; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bt[c * b_rows + r] = b[r * n + c];
            }
        }
        let xt = lu_solve_single(
            lu,
            pivots,
            &bt,
            LuSolveOpts {
                n,
                b_rows: n,
                b_cols: b_rows,
                left: true,
                adjoint: !adjoint,
                batch_idx,
            },
            op,
        )?;
        let mut x = vec![0.0f64; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                x[r * n + c] = xt[c * b_rows + r];
            }
        }
        return Ok(x);
    }

    let nrhs = b_cols;
    let mut x = b.to_vec();
    if n == 0 || nrhs == 0 {
        return Ok(x);
    }

    if !adjoint {
        // 1. Apply P^T: swap rows j and pivots[j]-1 in forward order
        for (j, &p1) in pivots.iter().enumerate() {
            let p = (p1 - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        // 2. Forward solve L Y = P^T B (L unit lower-triangular)
        for i in 0..n {
            for k in 0..i {
                let lik = lu[i * n + k];
                if lik != 0.0 {
                    for c in 0..nrhs {
                        x[i * nrhs + c] -= lik * x[k * nrhs + c];
                    }
                }
            }
        }
        // 3. Back solve U X = Y (U upper-triangular)
        for i in (0..n).rev() {
            let diag = lu[i * n + i];
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in (i + 1)..n {
                    sum -= lu[i * n + k] * x[k * nrhs + c];
                }
                x[i * nrhs + c] = sum / diag;
            }
        }
    } else {
        // A^T X = U^T L^T P^T X = B
        // 1. Forward solve U^T Z = B
        for i in 0..n {
            let diag = lu[i * n + i];
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in 0..i {
                    sum -= lu[k * n + i] * x[k * nrhs + c];
                }
                x[i * nrhs + c] = sum / diag;
            }
        }
        // 2. Back solve L^T Y = Z (L^T unit upper-triangular)
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki = lu[k * n + i];
                if lki != 0.0 {
                    for c in 0..nrhs {
                        x[i * nrhs + c] -= lki * x[k * nrhs + c];
                    }
                }
            }
        }
        // 3. Apply P: swap rows j and pivots[j]-1 in reverse order
        for j in (0..n).rev() {
            let p = (pivots[j] - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
    }

    Ok(x)
}

/// Triangular solve on a single pair `(A [n, n], B [b_rows, b_cols])`.
pub(super) fn solve_triangular_single(
    a: &[f64],
    b: &[f64],
    opts: TriSolveOpts,
) -> FireResult<Vec<f64>> {
    let TriSolveOpts {
        n,
        b_rows,
        b_cols,
        upper,
        left,
        unitriangular,
        batch_idx,
    } = opts;
    if !unitriangular {
        for i in 0..n {
            let d = a[i * n + i];
            if d == 0.0 || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "solve_triangular: singular triangular matrix at batch index {batch_idx} \
                     (diagonal[{i}] = {d})"
                )));
            }
        }
    }

    let mut x = b.to_vec();
    if n == 0 || b_rows == 0 || b_cols == 0 {
        return Ok(x);
    }

    if left {
        let nrhs = b_cols;
        if !upper {
            // Lower triangular: A X = B
            for i in 0..n {
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in 0..i {
                        sum -= a[i * n + k] * x[k * nrhs + c];
                    }
                    x[i * nrhs + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[i * n + i]
                    };
                }
            }
        } else {
            // Upper triangular: A X = B
            for i in (0..n).rev() {
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in (i + 1)..n {
                        sum -= a[i * n + k] * x[k * nrhs + c];
                    }
                    x[i * nrhs + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[i * n + i]
                    };
                }
            }
        }
    } else {
        // Right solve: X A = B (`X` and `B` have shape `m x n`)
        let m = b_rows;
        if !upper {
            // A lower triangular => solve columns from n-1 down to 0
            for r in 0..m {
                for c in (0..n).rev() {
                    let mut sum = x[r * n + c];
                    for k in (c + 1)..n {
                        sum -= x[r * n + k] * a[k * n + c];
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[c * n + c]
                    };
                }
            }
        } else {
            // A upper triangular => solve columns from 0 up to n-1
            for r in 0..m {
                for c in 0..n {
                    let mut sum = x[r * n + c];
                    for k in 0..c {
                        sum -= x[r * n + k] * a[k * n + c];
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[c * n + c]
                    };
                }
            }
        }
    }

    Ok(x)
}

/// Cyclic Jacobi symmetric eigendecomposition reading ONLY lower (`upper == false`) or upper
/// (`upper == true`) triangle of `a [n, n]`. Returns ascending eigenvalues `w [n]` and
/// orthonormal eigenvectors `v [n, n]` (`A = V @ diag(w) @ V^T`).
pub(super) fn eigh_single(
    a: &[f64],
    n: usize,
    upper: bool,
    compute_v: bool,
) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let val = a[0];
        let v = if compute_v {
            vec![if val.is_nan() { f64::NAN } else { 1.0 }]
        } else {
            Vec::new()
        };
        return (vec![val], v);
    }

    // Symmetrize reading ONLY the requested triangle.
    let mut s = vec![0.0f64; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let diag = a[i * n + i];
        if !diag.is_finite() {
            return (
                vec![f64::NAN; n],
                if compute_v {
                    vec![f64::NAN; n * n]
                } else {
                    Vec::new()
                },
            );
        }
        s[i * n + i] = diag;
        max_abs = max_abs.max(diag.abs());
        for j in (i + 1)..n {
            let val = if upper { a[i * n + j] } else { a[j * n + i] };
            if !val.is_finite() {
                return (
                    vec![f64::NAN; n],
                    if compute_v {
                        vec![f64::NAN; n * n]
                    } else {
                        Vec::new()
                    },
                );
            }
            s[i * n + j] = val;
            s[j * n + i] = val;
            max_abs = max_abs.max(val.abs());
        }
    }

    if max_abs == 0.0 {
        let mut v = Vec::new();
        if compute_v {
            v = vec![0.0f64; n * n];
            for i in 0..n {
                v[i * n + i] = 1.0;
            }
        }
        return (vec![0.0f64; n], v);
    }

    for x in &mut s {
        *x /= max_abs;
    }

    let mut v = if compute_v {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        eye
    } else {
        Vec::new()
    };

    const MAX_SWEEPS: usize = 100;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s[p * n + q];
                let app = s[p * n + p];
                let aqq = s[q * n + q];
                let thresh = TOL * (app.abs() + aqq.abs()).max(1e-300);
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

                if compute_v {
                    for r in 0..n {
                        let vrp = v[r * n + p];
                        let vrq = v[r * n + q];
                        v[r * n + p] = vrp - sn * (vrq + rho * vrp);
                        v[r * n + q] = vrq + sn * (vrp - rho * vrq);
                    }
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
    for (new_idx, &old_idx) in order.iter().enumerate() {
        w[new_idx] = s[old_idx * n + old_idx] * max_abs;
    }

    if !compute_v {
        return (w, Vec::new());
    }

    let mut v_sorted = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        let mut max_c = -1.0f64;
        let mut max_val = 0.0f64;
        for r in 0..n {
            let val = v[r * n + old_col];
            let ab = val.abs();
            if ab > max_c {
                max_c = ab;
                max_val = val;
            }
        }
        let sign = if max_val < 0.0 { -1.0 } else { 1.0 };
        for r in 0..n {
            v_sorted[r * n + new_col] = sign * v[r * n + old_col];
        }
    }

    (w, v_sorted)
}
