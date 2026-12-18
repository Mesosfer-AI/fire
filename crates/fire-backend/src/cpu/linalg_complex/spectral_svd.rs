use fire_types::{finfo, DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use crate::{ensure_same_device, meta, record_meta_op, StorageBuffer, TensorView};

use super::factor_solve::{
    apply_givens_left, apply_givens_right, cnorm2, complex_givens, eigvals_2x2,
    householder_unit_reflector, qr_complex_single, C64,
};
use super::{
    checked_product, eig_output_dtype, encode_c64_to_device, encode_f64_to_device,
    encode_i64_to_device, ensure_complex_dtype, ensure_compute_device_ready, read_any_view_c64,
    record_device_op, require_matrix_shape, require_square_shape, shape_with_tail,
};

// Core single-matrix complex numerical algorithms

/// Radix-2 diagonal similarity balancing `B = D^{-1} A D` (EISPACK/LAPACK `zgebal` style).
/// Returns diagonal scale factors `d` (`d[i] = 2^k`) so eigenvectors transform back via `v[i] *= d[i]`.
fn balance_complex_matrix(h: &mut [C64], n: usize) -> Vec<f64> {
    let mut d = vec![1.0f64; n];
    if n <= 1 {
        return d;
    }
    const RADIX: f64 = 2.0;
    const SQRDX: f64 = RADIX * RADIX;
    const MAX_SWEEPS: usize = 20;

    for _ in 0..MAX_SWEEPS {
        let mut converged = true;
        for i in 0..n {
            let mut c = 0.0f64;
            let mut r = 0.0f64;
            for j in 0..n {
                if j != i {
                    c += h[j * n + i].abs();
                    r += h[i * n + j].abs();
                }
            }
            if c == 0.0 || r == 0.0 || !c.is_finite() || !r.is_finite() {
                continue;
            }
            let s = c + r;
            let mut f = 1.0f64;
            let mut g = r / RADIX;
            while c < g {
                f *= RADIX;
                c *= SQRDX;
            }
            g = r * RADIX;
            while c >= g {
                f /= RADIX;
                c /= SQRDX;
            }
            if (c + r) / f < 0.95 * s {
                let inv_f = 1.0 / f;
                d[i] *= f;
                converged = false;
                for j in 0..n {
                    h[i * n + j] = h[i * n + j].scale(inv_f);
                }
                for j in 0..n {
                    h[j * n + i] = h[j * n + i].scale(f);
                }
            }
        }
        if converged {
            break;
        }
    }
    d
}

/// Reduces a complex `n x n` matrix `h` in place to upper Hessenberg form `U^H A U` via
/// Hermitian unitary Householder reflections. If `u_opt` is `Some(u)`, accumulates `U <- U P`.
fn hessenberg_reduce_complex(h: &mut [C64], mut u_opt: Option<&mut [C64]>, n: usize) {
    if n <= 2 {
        return;
    }
    let mut col_vec = Vec::with_capacity(n);
    for k in 0..(n - 2) {
        let start = k + 1;
        let len = n - start;
        col_vec.clear();
        for i in start..n {
            col_vec.push(h[i * n + k]);
        }
        let Some((u, alpha)) = householder_unit_reflector(&col_vec) else {
            continue;
        };

        // Left multiply: H[start..n, k..n] <- (I - 2 u u^H) H[start..n, k..n]
        for j in (k + 1)..n {
            let mut dot = C64::ZERO;
            for (r, &ur) in u.iter().enumerate().take(len) {
                dot = dot.add(ur.conj().mul(h[(start + r) * n + j]));
            }
            let factor = dot.scale(2.0);
            for (r, &ur) in u.iter().enumerate().take(len) {
                let idx = (start + r) * n + j;
                h[idx] = h[idx].sub(ur.mul(factor));
            }
        }
        h[start * n + k] = alpha;
        for i in (start + 1)..n {
            h[i * n + k] = C64::ZERO;
        }

        // Right multiply: H[0..n, start..n] <- H[0..n, start..n] (I - 2 u u^H)
        for i in 0..n {
            let row = i * n;
            let mut dot = C64::ZERO;
            for r in 0..len {
                dot = dot.add(h[row + start + r].mul(u[r]));
            }
            let factor = dot.scale(2.0);
            for r in 0..len {
                h[row + start + r] = h[row + start + r].sub(factor.mul(u[r].conj()));
            }
        }

        // Accumulate U <- U (I - 2 u u^H)
        if let Some(ref mut u_mat) = u_opt {
            for i in 0..n {
                let row = i * n;
                let mut dot = C64::ZERO;
                for r in 0..len {
                    dot = dot.add(u_mat[row + start + r].mul(u[r]));
                }
                let factor = dot.scale(2.0);
                for r in 0..len {
                    u_mat[row + start + r] = u_mat[row + start + r].sub(factor.mul(u[r].conj()));
                }
            }
        }
    }
}

/// Analytically triangularizes an active 2x2 diagonal block at indices `(lo, lo + 1)` of `h`
/// via a single unitary Givens similarity transformation `G^H H G`.
fn triangularize_2x2_block(h: &mut [C64], u_opt: Option<&mut [C64]>, n: usize, lo: usize) {
    let hi = lo + 1;
    let a = h[lo * n + lo];
    let b = h[lo * n + hi];
    let c_ent = h[hi * n + lo];
    let d = h[hi * n + hi];

    if c_ent.is_zero() {
        return;
    }

    let half_diff = a.sub(d).scale(0.5);
    let mut disc = half_diff.mul(half_diff).add(b.mul(c_ent)).sqrt();
    if half_diff.re * disc.re + half_diff.im * disc.im < 0.0 {
        disc = disc.neg();
    }
    // `lam1 - d = half_diff + disc` has no cancellation.
    let lam1_minus_d = half_diff.add(disc);
    let lam1_minus_a = if !lam1_minus_d.is_zero() {
        b.mul(c_ent).div(lam1_minus_d)
    } else {
        disc.sub(half_diff)
    };

    // Two candidate eigenvectors for `lam1`: `[b, lam1 - a]` and `[lam1 - d, c]`.
    let n1 = b.abs().hypot(lam1_minus_a.abs());
    let n2 = lam1_minus_d.abs().hypot(c_ent.abs());
    let (v0, v1) = if n1 >= n2 {
        (b, lam1_minus_a)
    } else {
        (lam1_minus_d, c_ent)
    };

    let (gc, gs) = complex_givens(v0, v1);
    apply_givens_left(h, n, lo, hi, lo, gc, gs);
    apply_givens_right(h, n, lo, hi, hi + 1, gc, gs);
    h[hi * n + lo] = C64::ZERO;
    if let Some(u_mat) = u_opt {
        apply_givens_right(u_mat, n, lo, hi, n, gc, gs);
    }
}

/// General non-symmetric complex eigensolver on a single `n x n` matrix `a`.
///
/// 1. Scales by max-abs and radix-2 balances `A`.
/// 2. Reduces to complex upper Hessenberg form `H = U^H A_bal U`.
/// 3. Runs implicit single-shift complex QR iteration with Wilkinson shifts, exact 2x2 complex
///    Schur splitting, and complex exceptional shifts to produce upper-triangular Schur form `T`.
/// 4. If `compute_vectors`, computes right eigenvectors of `T` by guarded back-substitution,
///    maps back `V = D U Y`, normalizes each column to unit 2-norm, and canonicalizes phase.
fn eig_single(a: &[C64], n: usize, compute_vectors: bool) -> FireResult<(Vec<C64>, Vec<C64>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut scale = 0.0f64;
    for &z in a {
        if !z.is_finite() {
            return Ok((
                vec![C64::NAN; n],
                if compute_vectors {
                    vec![C64::NAN; n * n]
                } else {
                    Vec::new()
                },
            ));
        }
        let mag = z.abs();
        if mag > scale {
            scale = mag;
        }
    }
    if n == 1 {
        let v = if compute_vectors {
            vec![C64::ONE]
        } else {
            Vec::new()
        };
        return Ok((vec![a[0]], v));
    }
    if scale == 0.0 {
        let mut v = Vec::new();
        if compute_vectors {
            v = vec![C64::ZERO; n * n];
            for i in 0..n {
                v[i * n + i] = C64::ONE;
            }
        }
        return Ok((vec![C64::ZERO; n], v));
    }

    let mut h: Vec<C64> = a.iter().map(|&z| z.div_re(scale)).collect();
    let d_bal = balance_complex_matrix(&mut h, n);

    let mut u_mat = if compute_vectors {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        eye
    } else {
        Vec::new()
    };

    hessenberg_reduce_complex(
        &mut h,
        if compute_vectors {
            Some(u_mat.as_mut_slice())
        } else {
            None
        },
        n,
    );

    // Compute Frobenius norm of Hessenberg matrix for deflation fallback.
    let norm_h = cnorm2(&h).max(1e-300);
    let max_iters = 60usize.saturating_mul(n).max(120);
    let mut total_iters = 0usize;
    let mut iters_since_deflation = 0usize;
    let mut hi = n - 1;

    while hi > 0 {
        // Deflation scan from `hi` down to `1`.
        let mut lo = 0usize;
        for i in (1..=hi).rev() {
            let sub = h[i * n + (i - 1)].abs();
            let diag_sum = h[(i - 1) * n + (i - 1)].abs() + h[i * n + i].abs();
            let ref_scale = if diag_sum > 0.0 { diag_sum } else { norm_h };
            if sub <= f64::EPSILON * ref_scale || sub <= 1e-300 {
                h[i * n + (i - 1)] = C64::ZERO;
                lo = i;
                break;
            }
        }

        if lo == hi {
            hi -= 1;
            iters_since_deflation = 0;
            continue;
        }

        if hi == lo + 1 {
            triangularize_2x2_block(
                &mut h,
                if compute_vectors {
                    Some(u_mat.as_mut_slice())
                } else {
                    None
                },
                n,
                lo,
            );
            iters_since_deflation = 0;
            hi = hi.saturating_sub(2);
            continue;
        }

        if total_iters >= max_iters {
            return Err(FireError::BackendError(
                "eig: complex QR iteration failed to converge".into(),
            ));
        }

        total_iters += 1;
        iters_since_deflation += 1;

        // Choose shift: Wilkinson shift on trailing 2x2 block, or complex exceptional shift
        // when stagnating or encountering a zero-shift cyclic symmetry.
        let h_m1_m1 = h[(hi - 1) * n + (hi - 1)];
        let h_m1_h = h[(hi - 1) * n + hi];
        let h_h_m1 = h[hi * n + (hi - 1)];
        let h_h_h = h[hi * n + hi];

        let (lam1, lam2) = eigvals_2x2(h_m1_m1, h_m1_h, h_h_m1, h_h_h);
        let mut mu = if lam1.sub(h_h_h).abs() <= lam2.sub(h_h_h).abs() {
            lam1
        } else {
            lam2
        };

        let trigger_exceptional = iters_since_deflation.is_multiple_of(10)
            || (iters_since_deflation >= 3
                && iters_since_deflation % 10 == 3
                && mu.abs() <= 1e-12 * norm_h);
        if trigger_exceptional {
            let s = h_h_m1.abs() + h[(hi - 1) * n + (hi - 2)].abs();
            let mag = if s > 0.0 { s } else { norm_h };
            let phase_idx = (total_iters + iters_since_deflation / 10) % 4;
            let shift_dir = match phase_idx {
                0 => C64::new(0.75, 0.4375),
                1 => C64::new(-0.4375, 0.75),
                2 => C64::new(0.25, -0.875),
                _ => C64::new(-0.75, -0.4375),
            };
            mu = h_h_h.add(shift_dir.scale(mag));
        }

        // Implicit single-shift QR step via Givens bulge chasing on `H[lo..=hi, lo..=hi]`.
        let x0 = h[lo * n + lo].sub(mu);
        let y0 = h[(lo + 1) * n + lo];
        let (c0, s0) = complex_givens(x0, y0);
        apply_givens_left(&mut h, n, lo, lo + 1, lo, c0, s0);
        apply_givens_right(&mut h, n, lo, lo + 1, (lo + 3).min(hi + 1), c0, s0);
        if compute_vectors {
            apply_givens_right(&mut u_mat, n, lo, lo + 1, n, c0, s0);
        }

        for k in (lo + 1)..hi {
            let xk = h[k * n + (k - 1)];
            let yk = h[(k + 1) * n + (k - 1)];
            let (ck, sk) = complex_givens(xk, yk);
            apply_givens_left(&mut h, n, k, k + 1, k - 1, ck, sk);
            h[(k + 1) * n + (k - 1)] = C64::ZERO;
            apply_givens_right(&mut h, n, k, k + 1, (k + 3).min(hi + 1), ck, sk);
            if compute_vectors {
                apply_givens_right(&mut u_mat, n, k, k + 1, n, ck, sk);
            }
        }
    }

    // Zero strict lower triangle for clean Schur matrix T.
    for i in 1..n {
        for j in 0..i {
            h[i * n + j] = C64::ZERO;
        }
    }

    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        w.push(h[i * n + i].scale(scale));
    }

    if !compute_vectors {
        return Ok((w, Vec::new()));
    }

    // Compute right eigenvectors of upper-triangular Schur matrix T (`(T - lambda_j I) y = 0`).
    let norm_t = cnorm2(&h).max(1e-300);
    let smin = (f64::EPSILON * norm_t).max(1e-300);
    let mut v_out = vec![C64::ZERO; n * n];
    let mut y = vec![C64::ZERO; n];
    let mut v_col = vec![C64::ZERO; n];

    for j in 0..n {
        for elem in y.iter_mut().take(j) {
            *elem = C64::ZERO;
        }
        y[j] = C64::ONE;
        let lam = h[j * n + j];

        for i in (0..j).rev() {
            let mut rhs = C64::ZERO;
            for k in (i + 1)..=j {
                rhs = rhs.sub(h[i * n + k].mul(y[k]));
            }
            let diag = h[i * n + i].sub(lam);
            let diag_abs = diag.abs();
            if diag_abs <= smin {
                if rhs.abs() <= 16.0 * smin {
                    y[i] = C64::ZERO;
                } else {
                    let perturbed = if diag_abs == 0.0 {
                        C64::from_re(smin)
                    } else {
                        diag.scale(smin / diag_abs)
                    };
                    y[i] = rhs.div(perturbed);
                }
            } else {
                y[i] = rhs.div(diag);
            }

            // Rescale active tail if growth risks overflow (defective / near-defective blocks).
            let yi_abs = y[i].abs();
            if yi_abs > 1e100 && yi_abs.is_finite() {
                for elem in y.iter_mut().take(j + 1).skip(i) {
                    *elem = elem.div_re(yi_abs);
                }
            }
        }

        let y_norm = cnorm2(&y[..=j]);
        if y_norm > 0.0 && y_norm.is_finite() {
            for elem in y.iter_mut().take(j + 1) {
                *elem = elem.div_re(y_norm);
            }
        }

        // Transform back: v_col = D_bal * U[:, 0..=j] * y[0..=j].
        for r in 0..n {
            let row = r * n;
            let mut acc = C64::ZERO;
            for k in 0..=j {
                acc = acc.add(u_mat[row + k].mul(y[k]));
            }
            v_col[r] = acc.scale(d_bal[r]);
        }

        // Normalize eigenvector to unit 2-norm and canonicalize phase so max entry is real positive.
        let v_norm = cnorm2(&v_col);
        if v_norm > 0.0 && v_norm.is_finite() {
            let mut max_abs = -1.0f64;
            let mut max_val = C64::ONE;
            for elem in &mut v_col {
                *elem = elem.div_re(v_norm);
                let mag = elem.abs();
                if mag > max_abs {
                    max_abs = mag;
                    max_val = *elem;
                }
            }
            let phase_conj = if max_abs > 0.0 {
                max_val.conj().div_re(max_abs)
            } else {
                C64::ONE
            };
            for r in 0..n {
                v_out[r * n + j] = v_col[r].mul(phase_conj);
            }
        } else {
            v_out[j * n + j] = C64::ONE;
        }
    }

    Ok((w, v_out))
}

/// Complex cyclic Jacobi Hermitian eigendecomposition reading ONLY the lower (`uplo_upper == false`)
/// or upper (`uplo_upper == true`) triangle of `a [n, n]`.
/// Returns ascending real eigenvalues `w [n]` and unitary eigenvectors `v [n, n]` (`A V = V diag(W)`).
fn eigh_complex_single(a: &[C64], n: usize, uplo_upper: bool) -> (Vec<f64>, Vec<C64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let d = a[0];
        if !d.is_finite() {
            return (vec![f64::NAN], vec![C64::NAN]);
        }
        return (vec![d.re], vec![C64::ONE]);
    }

    // Build explicit Hermitian matrix from ONLY the requested triangle; diagonal is real.
    let mut h = vec![C64::ZERO; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let diag = a[i * n + i];
        if !diag.is_finite() {
            return (vec![f64::NAN; n], vec![C64::NAN; n * n]);
        }
        h[i * n + i] = C64::from_re(diag.re);
        max_abs = max_abs.max(diag.re.abs());
        for j in (i + 1)..n {
            let val = if uplo_upper {
                a[i * n + j]
            } else {
                a[j * n + i].conj()
            };
            if !val.is_finite() {
                return (vec![f64::NAN; n], vec![C64::NAN; n * n]);
            }
            h[i * n + j] = val;
            h[j * n + i] = val.conj();
            max_abs = max_abs.max(val.abs());
        }
    }

    if max_abs == 0.0 {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        return (vec![0.0; n], eye);
    }

    for z in &mut h {
        *z = z.div_re(max_abs);
    }

    let mut v = vec![C64::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    const MAX_SWEEPS: usize = 100;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = h[p * n + q];
                let mag = apq.abs();
                let app = h[p * n + p].re;
                let aqq = h[q * n + q].re;
                let thresh = TOL * (app.abs() + aqq.abs()).max(1e-300);
                if mag <= thresh {
                    continue;
                }
                rotated = true;
                let phase = apq.div_re(mag);
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let s1 = phase.scale(sn);
                let s1_c = s1.conj();

                h[p * n + p] = C64::from_re(app - t * mag);
                h[q * n + q] = C64::from_re(aqq + t * mag);
                h[p * n + q] = C64::ZERO;
                h[q * n + p] = C64::ZERO;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let srp = h[r * n + p];
                    let srq = h[r * n + q];
                    let new_rp = srp.scale(c).sub(srq.mul(s1_c));
                    let new_rq = srp.mul(s1).add(srq.scale(c));
                    h[r * n + p] = new_rp;
                    h[p * n + r] = new_rp.conj();
                    h[r * n + q] = new_rq;
                    h[q * n + r] = new_rq.conj();
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp.scale(c).sub(vrq.mul(s1_c));
                    v[r * n + q] = vrp.mul(s1).add(vrq.scale(c));
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&ai, &bi| h[ai * n + ai].re.total_cmp(&h[bi * n + bi].re));

    let mut w = vec![0.0f64; n];
    let mut v_sorted = vec![C64::ZERO; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        w[new_col] = h[old_col * n + old_col].re * max_abs;
        let mut max_c = -1.0f64;
        let mut max_val = C64::ONE;
        for r in 0..n {
            let val = v[r * n + old_col];
            let ab = val.abs();
            if ab > max_c {
                max_c = ab;
                max_val = val;
            }
        }
        let phase_conj = if max_c > 0.0 {
            max_val.conj().div_re(max_c)
        } else {
            C64::ONE
        };
        for r in 0..n {
            v_sorted[r * n + new_col] = v[r * n + old_col].mul(phase_conj);
        }
    }

    (w, v_sorted)
}

/// One-sided complex Hestenes-Jacobi SVD on a square `n x n` complex matrix `mat`.
/// Returns `(U [n, n], S [n] real descending >= 0, Vh [n, n])` satisfying `U @ diag(S) @ Vh == mat`.
fn svd_square_complex_jacobi(mat: &[C64], n: usize) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let z = mat[0];
        if !z.is_finite() {
            return (vec![C64::NAN], vec![f64::NAN], vec![C64::NAN]);
        }
        let r = z.abs();
        if r == 0.0 {
            return (vec![C64::ONE], vec![0.0], vec![C64::ONE]);
        }
        return (vec![C64::ONE], vec![r], vec![z.div_re(r)]);
    }

    let mut max_abs = 0.0f64;
    for &z in mat {
        if !z.is_finite() {
            return (
                vec![C64::NAN; n * n],
                vec![f64::NAN; n],
                vec![C64::NAN; n * n],
            );
        }
        let mag = z.abs();
        if mag > max_abs {
            max_abs = mag;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        return (eye.clone(), vec![0.0f64; n], eye);
    }

    let mut b: Vec<C64> = mat.iter().map(|&z| z.div_re(max_abs)).collect();
    let mut v = vec![C64::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    const MAX_SWEEPS: usize = 64;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = C64::ZERO;
                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    alpha += bp.abs_sq();
                    beta += bq.abs_sq();
                    gamma = gamma.add(bp.conj().mul(bq));
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                let mag = gamma.abs();
                let thresh = TOL * alpha.sqrt() * beta.sqrt();
                if mag <= thresh {
                    continue;
                }
                rotated = true;
                let phase = gamma.div_re(mag);
                let zeta = (beta - alpha) / (2.0 * mag);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let s1 = phase.scale(sn);
                let s1_c = s1.conj();

                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = bp.scale(c).sub(bq.mul(s1_c));
                    b[i * n + q] = bp.mul(s1).add(bq.scale(c));
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = vp.scale(c).sub(vq.mul(s1_c));
                    v[i * n + q] = vp.mul(s1).add(vq.scale(c));
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut norms = vec![0.0f64; n];
    let mut col_buf = vec![C64::ZERO; n];
    for j in 0..n {
        for i in 0..n {
            col_buf[i] = b[i * n + j];
        }
        norms[j] = cnorm2(&col_buf);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&ai, &bi| norms[bi].total_cmp(&norms[ai]));

    let mut s_vals = vec![0.0f64; n];
    let mut u_mat = vec![C64::ZERO; n * n];
    let mut vh_mat = vec![C64::ZERO; n * n];

    for (new_col, &old_col) in order.iter().enumerate() {
        s_vals[new_col] = norms[old_col] * max_abs;
        // Row `new_col` of Vh is `conj(col old_col of V)`.
        for i in 0..n {
            vh_mat[new_col * n + i] = v[i * n + old_col].conj();
        }
    }

    // Build orthonormal U columns via two-pass complex Modified Gram-Schmidt with nullspace completion.
    let mut candidate = vec![C64::ZERO; n];
    let mut best_vec = vec![C64::ZERO; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        let mut accepted = false;
        if sig > 0.0 {
            for i in 0..n {
                candidate[i] = b[i * n + old_col].div_re(sig);
            }
            for _pass in 0..2 {
                for prev in 0..new_col {
                    let mut dot = C64::ZERO;
                    for i in 0..n {
                        dot = dot.add(u_mat[i * n + prev].conj().mul(candidate[i]));
                    }
                    for i in 0..n {
                        candidate[i] = candidate[i].sub(dot.mul(u_mat[i * n + prev]));
                    }
                }
            }
            let rn = cnorm2(&candidate);
            if rn > 0.5 {
                for i in 0..n {
                    u_mat[i * n + new_col] = candidate[i].div_re(rn);
                }
                accepted = true;
            }
        }
        if !accepted {
            let mut best_norm = -1.0f64;
            for basis in 0..n {
                candidate.fill(C64::ZERO);
                candidate[basis] = C64::ONE;
                for _pass in 0..2 {
                    for prev in 0..new_col {
                        let mut dot = C64::ZERO;
                        for i in 0..n {
                            dot = dot.add(u_mat[i * n + prev].conj().mul(candidate[i]));
                        }
                        for i in 0..n {
                            candidate[i] = candidate[i].sub(dot.mul(u_mat[i * n + prev]));
                        }
                    }
                }
                let rn = cnorm2(&candidate);
                if rn > best_norm {
                    best_norm = rn;
                    best_vec.copy_from_slice(&candidate);
                }
            }
            if best_norm > 0.0 {
                for i in 0..n {
                    u_mat[i * n + new_col] = best_vec[i].div_re(best_norm);
                }
            } else {
                u_mat[new_col * n + new_col] = C64::ONE;
            }
        }
    }

    (u_mat, s_vals, vh_mat)
}

/// Canonicalizes complex SVD phases so the largest-magnitude element of each column of `U` (and
/// remaining rows of `Vh`) is real positive, while keeping `U @ diag(S) @ Vh == A` exact.
fn canonicalize_complex_svd_phases(
    u: &mut [C64],
    m: usize,
    u_cols: usize,
    vh: &mut [C64],
    vh_rows: usize,
    n: usize,
    k: usize,
) {
    for j in 0..k {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase = max_val.div_re(max_abs);
            let phase_c = phase.conj();
            for i in 0..m {
                u[i * u_cols + j] = u[i * u_cols + j].mul(phase_c);
            }
            for col in 0..n {
                vh[j * n + col] = vh[j * n + col].mul(phase);
            }
        }
    }
    for j in k..u_cols {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase_c = max_val.conj().div_re(max_abs);
            for i in 0..m {
                u[i * u_cols + j] = u[i * u_cols + j].mul(phase_c);
            }
        }
    }
    for j in k..vh_rows {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for col in 0..n {
            let val = vh[j * n + col];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase_c = max_val.conj().div_re(max_abs);
            for col in 0..n {
                vh[j * n + col] = vh[j * n + col].mul(phase_c);
            }
        }
    }
}

/// Complex SVD on a tall or square `m x n` matrix (`m >= n`).
fn svd_complex_tall_single(
    a: &[C64],
    m: usize,
    n: usize,
    full_matrices: bool,
) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    let u_cols = if full_matrices { m } else { n };
    if n == 0 {
        let mut u = Vec::new();
        if full_matrices {
            u = vec![C64::ZERO; m * m];
            for i in 0..m {
                u[i * m + i] = C64::ONE;
            }
        }
        return (u, Vec::new(), Vec::new());
    }

    if m == n {
        let (mut u, s, mut vh) = svd_square_complex_jacobi(a, n);
        canonicalize_complex_svd_phases(&mut u, m, n, &mut vh, n, n, n);
        return (u, s, vh);
    }

    // Complex QR pre-reduction: A = Q @ [R_sq; 0] with R_sq [n, n].
    let qr_mode = if full_matrices {
        QrMode::Complete
    } else {
        QrMode::Reduced
    };
    let (q, r) = qr_complex_single(a, m, n, qr_mode);
    let r_sq = &r[..n * n];
    let (u_r, s, mut vh) = svd_square_complex_jacobi(r_sq, n);

    let mut u = vec![C64::ZERO; m * u_cols];
    for i in 0..m {
        for col in 0..n {
            let mut sum = C64::ZERO;
            for l in 0..n {
                sum = sum.add(q[i * u_cols + l].mul(u_r[l * n + col]));
            }
            u[i * u_cols + col] = sum;
        }
        if full_matrices {
            for col in n..m {
                u[i * u_cols + col] = q[i * u_cols + col];
            }
        }
    }
    canonicalize_complex_svd_phases(&mut u, m, u_cols, &mut vh, n, n, n);
    (u, s, vh)
}

/// General single-matrix complex SVD handling both `m >= n` and `m < n`.
fn svd_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
    full_matrices: bool,
) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    if m >= n {
        return svd_complex_tall_single(a, m, n, full_matrices);
    }
    // Wide matrix (`m < n`): compute SVD of `A^H` (`n x m`), then conjugate-transpose factors back.
    // A^H = U_h diag(S) Vh_h  =>  A = Vh_h^H diag(S) U_h^H.
    let mut ah = vec![C64::ZERO; n * m];
    for i in 0..m {
        for j in 0..n {
            ah[j * m + i] = a[i * n + j].conj();
        }
    }
    let (u_h, s, vh_h) = svd_complex_tall_single(&ah, n, m, full_matrices);
    let vh_rows = if full_matrices { n } else { m };
    let mut u = vec![C64::ZERO; m * m];
    for i in 0..m {
        for j in 0..m {
            u[i * m + j] = vh_h[j * m + i].conj();
        }
    }
    let mut vh = vec![C64::ZERO; vh_rows * n];
    for i in 0..vh_rows {
        for j in 0..n {
            vh[i * n + j] = u_h[j * vh_rows + i].conj();
        }
    }
    canonicalize_complex_svd_phases(&mut u, m, m, &mut vh, vh_rows, n, m);
    (u, s, vh)
}

// General Non-Symmetric Eigenvalue Decomposition (`eig` / `eigvals`)

/// Dispatches general batched non-symmetric eigendecomposition (`eig` when `compute_vectors == true`,
/// `eigvals` when `compute_vectors == false`).
///
/// Accepts both real (`F32`, `F64`) and complex (`Complex64`, `Complex128`) square matrices
/// `[..., N, N]`. Outputs always have dtype `Complex64` (for `F32`/`Complex64`) or `Complex128`
/// (for `F64`/`Complex128`), with eigenvalues shape `[..., N]` and optional eigenvectors `[..., N, N]`.
pub fn run_eig(
    a: TensorView<'_>,
    compute_vectors: bool,
) -> FireResult<(StorageBuffer, Option<StorageBuffer>)> {
    let op = if compute_vectors { "eig" } else { "eigvals" };
    let out_dtype = eig_output_dtype(a.dtype, op)?;
    let (batch, n) = require_square_shape(a.shape, op)?;

    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        let w_buf = meta::empty_output(&w_shape, out_dtype);
        let v_buf = compute_vectors.then(|| meta::empty_output(&v_shape, out_dtype));
        return Ok((w_buf, v_buf));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, op)?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: matrix size overflow")))?;
    let a_vals = read_any_view_c64(a, op)?;
    let mut w_all = vec![C64::ZERO; w_shape.checked_numel()?];
    let mut v_all = if compute_vectors {
        vec![C64::ZERO; v_shape.checked_numel()?]
    } else {
        Vec::new()
    };

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (wb, vb) = eig_single(a_slice, n, compute_vectors)?;
        if n > 0 {
            w_all[b * n..(b + 1) * n].copy_from_slice(&wb);
        }
        if compute_vectors && mat_size > 0 {
            v_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&vb);
        }
    }

    let w_buf = encode_c64_to_device(dev, out_dtype, &w_all, op)?;
    let v_buf = if compute_vectors {
        Some(encode_c64_to_device(dev, out_dtype, &v_all, op)?)
    } else {
        None
    };
    record_device_op(dev);
    Ok((w_buf, v_buf))
}

/// Dispatches batched Hermitian eigendecomposition returning `(W [REAL F32/F64 ascending],
/// V [Complex64/Complex128 unitary])` satisfying `A V = V diag(W)` and `V^H V = I`.
pub fn run_complex_eigh(
    a: TensorView<'_>,
    uplo_upper: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_eigh")?;
    let (batch, n) = require_square_shape(a.shape, "complex_eigh")?;
    let real_dtype = a.dtype.real_dtype();

    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&w_shape, real_dtype),
            meta::empty_output(&v_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_eigh")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_eigh: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_eigh")?;
    let mut w_all = vec![0.0f64; w_shape.checked_numel()?];
    let mut v_all = vec![C64::ZERO; v_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (wb, vb) = eigh_complex_single(a_slice, n, uplo_upper);
        if n > 0 {
            w_all[b * n..(b + 1) * n].copy_from_slice(&wb);
        }
        if mat_size > 0 {
            v_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&vb);
        }
    }

    let w_buf = encode_f64_to_device(dev, real_dtype, &w_all, "complex_eigh")?;
    let v_buf = encode_c64_to_device(dev, a.dtype, &v_all, "complex_eigh")?;
    record_device_op(dev);
    Ok((w_buf, v_buf))
}

/// Dispatches batched complex SVD returning `(U [Complex], S [REAL F32/F64 descending], Vh [Complex])`
/// satisfying `U @ diag(S) @ Vh = A`, `U^H U = I`, and `Vh Vh^H = I`.
pub fn run_complex_svd(
    a: TensorView<'_>,
    full_matrices: bool,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_svd")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_svd")?;
    let k = m.min(n);
    let real_dtype = a.dtype.real_dtype();

    let u_shape = shape_with_tail(batch, &[m, if full_matrices { m } else { k }])?;
    let s_shape = shape_with_tail(batch, &[k])?;
    let vh_shape = shape_with_tail(batch, &[if full_matrices { n } else { k }, n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&u_shape, a.dtype),
            meta::empty_output(&s_shape, real_dtype),
            meta::empty_output(&vh_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_svd")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_svd: matrix size overflow".into()))?;
    let u_numel = u_shape.checked_numel()?;
    let s_numel = s_shape.checked_numel()?;
    let vh_numel = vh_shape.checked_numel()?;
    let u_mat_size = u_numel.checked_div(batch_count).unwrap_or(0);
    let vh_mat_size = vh_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_c64(a, "complex_svd")?;
    let mut u_all = vec![C64::ZERO; u_numel];
    let mut s_all = vec![0.0f64; s_numel];
    let mut vh_all = vec![C64::ZERO; vh_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (ub, sb, vhb) = svd_complex_single(a_slice, m, n, full_matrices);
        if u_mat_size > 0 {
            u_all[b * u_mat_size..(b + 1) * u_mat_size].copy_from_slice(&ub);
        }
        if k > 0 {
            s_all[b * k..(b + 1) * k].copy_from_slice(&sb);
        }
        if vh_mat_size > 0 {
            vh_all[b * vh_mat_size..(b + 1) * vh_mat_size].copy_from_slice(&vhb);
        }
    }

    let u_buf = encode_c64_to_device(dev, a.dtype, &u_all, "complex_svd")?;
    let s_buf = encode_f64_to_device(dev, real_dtype, &s_all, "complex_svd")?;
    let vh_buf = encode_c64_to_device(dev, a.dtype, &vh_all, "complex_svd")?;
    record_device_op(dev);
    Ok((u_buf, s_buf, vh_buf))
}

/// Dispatches SVD-based batched minimum-norm complex least squares `lstsq(A, B, rcond)`.
/// Returns `(solution [Complex], residuals [REAL F32/F64], rank [I64], singular_values [REAL F32/F64])`.
pub fn run_complex_lstsq(
    a: TensorView<'_>,
    b: TensorView<'_>,
    rcond: Option<f64>,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "complex_lstsq")?;
    ensure_complex_dtype(a.dtype, "complex_lstsq")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lstsq: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, m, n) = require_matrix_shape(a.shape, "complex_lstsq")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lstsq: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape, "complex_lstsq")?
    };
    if b_rows != m {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lstsq: A has {m} rows, incompatible with B shape {}",
            b.shape
        )));
    }

    let k = m.min(n);
    let real_dtype = a.dtype.real_dtype();
    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

    let sol_shape = if vec_rhs {
        shape_with_tail(out_batch_shape.dims(), &[n])?
    } else {
        shape_with_tail(out_batch_shape.dims(), &[n, b_cols])?
    };
    let rank_shape = Shape::try_new(a_batch)?;
    let sv_shape = shape_with_tail(a_batch, &[k])?;

    let dev = a.device();
    if dev == Device::Meta {
        let res_shape = if m > n {
            if vec_rhs {
                out_batch_shape.clone()
            } else {
                shape_with_tail(out_batch_shape.dims(), &[b_cols])?
            }
        } else {
            Shape::new(&[0])
        };
        record_meta_op();
        return Ok((
            meta::empty_output(&sol_shape, a.dtype),
            meta::empty_output(&res_shape, real_dtype),
            meta::empty_output(&rank_shape, DType::I64),
            meta::empty_output(&sv_shape, real_dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let eps = finfo(a.dtype)?.eps;
    let eff_rcond = match rcond {
        Some(r) if r >= 0.0 => r,
        _ => eps * (m.max(n) as f64),
    };

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: A matrix size overflow".into())
    })?;
    let b_mat_size = m.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: B matrix size overflow".into())
    })?;
    let x_mat_size = n.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: solution matrix size overflow".into())
    })?;

    let a_vals = read_any_view_c64(a, "complex_lstsq")?;
    let b_vals = read_any_view_c64(b, "complex_lstsq")?;

    struct ComplexLstsqSvdSlice {
        u: Vec<C64>,
        s: Vec<f64>,
        vh: Vec<C64>,
        cutoff: f64,
    }

    let mut svd_cache: Vec<ComplexLstsqSvdSlice> = Vec::with_capacity(a_batch_count);
    let mut rank_all = vec![0i64; rank_shape.checked_numel()?];
    let mut sv_all = vec![0.0f64; sv_shape.checked_numel()?];
    let mut all_full_col_rank = m > n;

    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (u, s, vh) = svd_complex_single(a_slice, m, n, false);
        let s_max = s.first().copied().unwrap_or(0.0);
        let cutoff = eff_rcond * s_max;
        let mut r_cnt = 0usize;
        for &sv in &s {
            if sv > cutoff {
                r_cnt += 1;
            }
        }
        rank_all[ai] = r_cnt as i64;
        if r_cnt != n {
            all_full_col_rank = false;
        }
        if k > 0 {
            sv_all[ai * k..(ai + 1) * k].copy_from_slice(&s);
        }
        svd_cache.push(ComplexLstsqSvdSlice { u, s, vh, cutoff });
    }

    let compute_residuals = all_full_col_rank && a_batch_count > 0;
    let res_shape = if compute_residuals {
        if vec_rhs {
            out_batch_shape.clone()
        } else {
            shape_with_tail(out_batch_shape.dims(), &[b_cols])?
        }
    } else {
        Shape::new(&[0])
    };

    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;

    let mut sol_all = vec![C64::ZERO; sol_shape.checked_numel()?];
    let mut res_all = vec![0.0f64; res_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let ComplexLstsqSvdSlice { u, s, vh, cutoff } = &svd_cache[idx_a];

        // 1. scaled_uhb = diag(s_inv) @ U^H @ B  (shape k x b_cols).
        let mut scaled_uhb = vec![C64::ZERO; k * b_cols];
        for r in 0..k {
            if s[r] > *cutoff {
                let sr = s[r];
                for c in 0..b_cols {
                    let mut sum = C64::ZERO;
                    for i in 0..m {
                        sum = sum.add(u[i * k + r].conj().mul(b_slice[i * b_cols + c]));
                    }
                    scaled_uhb[r * b_cols + c] = sum.div_re(sr);
                }
            }
        }

        // 2. X = Vh^H @ scaled_uhb  (shape n x b_cols).
        let x_dst = &mut sol_all[bi * x_mat_size..(bi + 1) * x_mat_size];
        for i in 0..n {
            for c in 0..b_cols {
                let mut sum = C64::ZERO;
                for r in 0..k {
                    sum = sum.add(vh[r * n + i].conj().mul(scaled_uhb[r * b_cols + c]));
                }
                x_dst[i * b_cols + c] = sum;
            }
        }

        // 3. Residuals: ||A X - B||_2^2 per column when m > n and full column rank.
        if compute_residuals && b_cols > 0 {
            for c in 0..b_cols {
                let mut sq_sum = 0.0f64;
                for i in 0..m {
                    let mut ax = C64::ZERO;
                    for j in 0..n {
                        ax = ax.add(a_slice[i * n + j].mul(x_dst[j * b_cols + c]));
                    }
                    let diff = ax.sub(b_slice[i * b_cols + c]);
                    sq_sum += diff.abs_sq();
                }
                res_all[bi * b_cols + c] = sq_sum;
            }
        }
    }

    let sol_buf = encode_c64_to_device(dev, a.dtype, &sol_all, "complex_lstsq")?;
    let res_buf = encode_f64_to_device(dev, real_dtype, &res_all, "complex_lstsq")?;
    let rank_buf = encode_i64_to_device(dev, &rank_all, "complex_lstsq")?;
    let sv_buf = encode_f64_to_device(dev, real_dtype, &sv_all, "complex_lstsq")?;
    record_device_op(dev);

    Ok((sol_buf, res_buf, rank_buf, sv_buf))
}
