use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use crate::{ensure_same_device, meta, record_meta_op, StorageBuffer, TensorView};

use super::{
    checked_product, encode_c64_to_device, encode_f64_to_device, encode_i32_to_device,
    ensure_complex_dtype, ensure_compute_device_ready, read_any_view_c64, read_any_view_i32,
    record_device_op, require_matrix_shape, require_square_shape, shape_with_tail,
};

// Internal double-precision complex scalar arithmetic (`C64`)

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct C64 {
    pub(super) re: f64,
    pub(super) im: f64,
}

impl C64 {
    pub(super) const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub(super) const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub(super) const NAN: Self = Self {
        re: f64::NAN,
        im: f64::NAN,
    };

    #[inline]
    pub(super) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(super) const fn from_re(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub(super) const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(super) const fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub(super) fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(super) fn div_re(self, s: f64) -> Self {
        Self {
            re: self.re / s,
            im: self.im / s,
        }
    }

    #[inline]
    pub(super) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub(super) fn abs_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(super) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    pub(super) fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    #[inline]
    pub(super) fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// Overflow-safe complex division (Smith's algorithm).
    #[inline]
    pub(super) fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            if rhs.re == 0.0 {
                return Self::new(self.re / 0.0, self.im / 0.0);
            }
            let r = rhs.im / rhs.re;
            let d = rhs.re + rhs.im * r;
            Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = rhs.re / rhs.im;
            let d = rhs.im + rhs.re * r;
            Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }

    /// Principal complex square root avoiding catastrophic cancellation.
    #[inline]
    pub(super) fn sqrt(self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return Self::ZERO;
        }
        let r = self.abs();
        if !r.is_finite() {
            return Self::NAN;
        }
        if self.re >= 0.0 {
            let t = (0.5 * (r + self.re)).sqrt();
            Self::new(t, self.im / (2.0 * t))
        } else {
            let t = (0.5 * (r - self.re)).sqrt();
            let re = self.im.abs() / (2.0 * t);
            let im = if self.im < 0.0 { -t } else { t };
            Self::new(re, im)
        }
    }
}

/// Overflow/underflow-safe Euclidean 2-norm `sqrt(sum(|z|^2))` (LAPACK `dznrm2` style).
pub(super) fn cnorm2(x: &[C64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    let mut has_inf = false;
    for &z in x {
        if z.is_nan() {
            return f64::NAN;
        }
        let parts = [z.re, z.im];
        for v in parts {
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
    }
    if has_inf {
        return f64::INFINITY;
    }
    scale * ssq.sqrt()
}

#[derive(Clone, Copy)]
struct LuSolveOpts {
    n: usize,
    b_rows: usize,
    b_cols: usize,
    left: bool,
    adjoint: bool,
    batch_idx: usize,
}

#[derive(Clone, Copy)]
struct TriSolveOpts {
    n: usize,
    b_rows: usize,
    b_cols: usize,
    upper: bool,
    left: bool,
    unitriangular: bool,
    batch_idx: usize,
}

// Complex Householder & Givens primitives

/// Builds a Hermitian unitary Householder reflector `P = I - 2 u u^H` (`||u||_2 == 1`)
/// mapping `x` to `alpha * e_0`, returning `Some((u, alpha))` when `x[1..]` has nonzero norm
/// or `None` when `x` is already aligned with `e_0`.
pub(super) fn householder_unit_reflector(x: &[C64]) -> Option<(Vec<C64>, C64)> {
    if x.len() <= 1 {
        return None;
    }
    let tail_norm = cnorm2(&x[1..]);
    if tail_norm == 0.0 || !tail_norm.is_finite() {
        return None;
    }
    let x0 = x[0];
    let x0_abs = x0.abs();
    let sigma = x0_abs.hypot(tail_norm);
    if sigma == 0.0 || !sigma.is_finite() {
        return None;
    }
    let u_phase = if x0_abs == 0.0 {
        C64::ONE
    } else {
        x0.div_re(x0_abs)
    };
    let alpha = u_phase.scale(-sigma);

    let mut u = Vec::with_capacity(x.len());
    u.push(x0.sub(alpha));
    u.extend_from_slice(&x[1..]);
    let u_norm = cnorm2(&u);
    if u_norm == 0.0 || !u_norm.is_finite() {
        return None;
    }
    for elem in &mut u {
        *elem = elem.div_re(u_norm);
    }
    Some((u, alpha))
}

/// Computes a unitary 2x2 Givens rotation `G = [[c, -conj(s)], [s, conj(c)]]` such that
/// `G^H * [x; y] = [r; 0]` with `r >= 0`. Returns `(c, s)`.
#[inline]
pub(super) fn complex_givens(x: C64, y: C64) -> (C64, C64) {
    let r = x.abs().hypot(y.abs());
    if r == 0.0 || !r.is_finite() {
        return (C64::ONE, C64::ZERO);
    }
    (x.div_re(r), y.div_re(r))
}

/// Applies `G^H` from the left to rows `(r0, r1)` of an `n`-column matrix `h` over columns `col_start..n`.
/// Here `G = [[c, -conj(s)], [s, conj(c)]]`, so `G^H = [[conj(c), conj(s)], [-s, c]]`.
#[inline]
pub(super) fn apply_givens_left(
    h: &mut [C64],
    n: usize,
    r0: usize,
    r1: usize,
    col_start: usize,
    c: C64,
    s: C64,
) {
    let cc = c.conj();
    let sc = s.conj();
    let neg_s = s.neg();
    let row0 = r0 * n;
    let row1 = r1 * n;
    for j in col_start..n {
        let a = h[row0 + j];
        let b = h[row1 + j];
        h[row0 + j] = cc.mul(a).add(sc.mul(b));
        h[row1 + j] = neg_s.mul(a).add(c.mul(b));
    }
}

/// Applies `G = [[c, -conj(s)], [s, conj(c)]]` from the right to columns `(c0, c1)` of an
/// `n`-column matrix `m` over rows `0..row_end`.
#[inline]
pub(super) fn apply_givens_right(
    m: &mut [C64],
    n: usize,
    c0: usize,
    c1: usize,
    row_end: usize,
    c: C64,
    s: C64,
) {
    let cc = c.conj();
    let neg_sc = s.conj().neg();
    for i in 0..row_end {
        let base = i * n;
        let a = m[base + c0];
        let b = m[base + c1];
        m[base + c0] = a.mul(c).add(b.mul(s));
        m[base + c1] = a.mul(neg_sc).add(b.mul(cc));
    }
}

/// Computes the two eigenvalues of a 2x2 complex matrix `[[a, b], [c, d]]` without
/// catastrophic cancellation.
#[inline]
pub(super) fn eigvals_2x2(a: C64, b: C64, c: C64, d: C64) -> (C64, C64) {
    let half_diff = a.sub(d).scale(0.5);
    let mut disc = half_diff.mul(half_diff).add(b.mul(c)).sqrt();
    // Choose sign of `disc` aligned with `half_diff` so `half_diff + disc` has no cancellation.
    if half_diff.re * disc.re + half_diff.im * disc.im < 0.0 {
        disc = disc.neg();
    }
    let half_tr = a.add(d).scale(0.5);
    let lam1 = half_tr.add(disc);
    let lam2 = half_tr.sub(disc);
    (lam1, lam2)
}

/// Complex Hermitian positive-definite Cholesky decomposition (`L L^H = A` or `U^H U = A`).
/// Reads ONLY the lower triangle when `upper == false`, or ONLY the upper triangle when `upper == true`.
fn cholesky_complex_single(
    a: &[C64],
    n: usize,
    upper: bool,
    batch_idx: usize,
) -> FireResult<Vec<C64>> {
    let mut out = vec![C64::ZERO; n * n];
    if !upper {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..j {
                sum += out[j * n + k].abs_sq();
            }
            let a_jj = a[j * n + j];
            let diag = if a_jj.is_finite() {
                a_jj.re - sum
            } else {
                f64::NAN
            };
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "complex_cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {j}, pivot={diag})"
                )));
            }
            let ljj = diag.sqrt();
            out[j * n + j] = C64::from_re(ljj);
            for i in (j + 1)..n {
                let mut s = C64::ZERO;
                for k in 0..j {
                    s = s.add(out[i * n + k].mul(out[j * n + k].conj()));
                }
                out[i * n + j] = a[i * n + j].sub(s).div_re(ljj);
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f64;
            for k in 0..i {
                sum += out[k * n + i].abs_sq();
            }
            let a_ii = a[i * n + i];
            let diag = if a_ii.is_finite() {
                a_ii.re - sum
            } else {
                f64::NAN
            };
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "complex_cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {i}, pivot={diag})"
                )));
            }
            let uii = diag.sqrt();
            out[i * n + i] = C64::from_re(uii);
            for j in (i + 1)..n {
                let mut s = C64::ZERO;
                for k in 0..i {
                    s = s.add(out[k * n + i].conj().mul(out[k * n + j]));
                }
                out[i * n + j] = a[i * n + j].sub(s).div_re(uii);
            }
        }
    }
    Ok(out)
}

/// Partial-pivoting complex LU factorization (`P @ L @ U = A`, LAPACK `zgetrf` convention).
/// Returns `(lu [m, n], pivots_1based [min(m, n)], swap_count)`.
pub(super) fn lu_factor_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
) -> (Vec<C64>, Vec<i32>, usize) {
    let k = m.min(n);
    let mut lu = a.to_vec();
    let mut pivots = vec![0i32; k];
    let mut swaps = 0usize;

    for j in 0..k {
        let mut best_row = j;
        let mut best_is_nan = lu[j * n + j].is_nan();
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..m {
            let elem = lu[i * n + j];
            let cand_is_nan = elem.is_nan();
            let cand = elem.abs();
            if (cand_is_nan && !best_is_nan) || (!best_is_nan && cand > best_abs) {
                best_abs = cand;
                best_is_nan = cand_is_nan;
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
        if !diag.is_zero() || diag.is_nan() {
            for i in (j + 1)..m {
                let lij = lu[i * n + j].div(diag);
                lu[i * n + j] = lij;
                for c in (j + 1)..n {
                    let prod = lij.mul(lu[j * n + c]);
                    lu[i * n + c] = lu[i * n + c].sub(prod);
                }
            }
        }
    }

    (lu, pivots, swaps)
}

/// Unpacks `(LU [m, n], pivots_1based [k])` into `(P [m, m], L [m, k], U [k, n])` satisfying
/// `P @ L @ U == A`.
fn lu_unpack_complex_single(
    lu: &[C64],
    pivots: &[i32],
    m: usize,
    n: usize,
) -> (Vec<C64>, Vec<C64>, Vec<C64>) {
    let k = m.min(n);
    let mut perm: Vec<usize> = (0..m).collect();
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 >= 1 {
            let p = (p1 - 1) as usize;
            if p < m && p != j {
                perm.swap(j, p);
            }
        }
    }
    let mut p_mat = vec![C64::ZERO; m * m];
    for (col, &row) in perm.iter().enumerate() {
        p_mat[row * m + col] = C64::ONE;
    }

    let mut l_mat = vec![C64::ZERO; m * k];
    for i in 0..m {
        for j in 0..k {
            if i == j {
                l_mat[i * k + j] = C64::ONE;
            } else if i > j {
                l_mat[i * k + j] = lu[i * n + j];
            }
        }
    }

    let mut u_mat = vec![C64::ZERO; k * n];
    for i in 0..k {
        for j in i..n {
            u_mat[i * n + j] = lu[i * n + j];
        }
    }

    (p_mat, l_mat, u_mat)
}

/// Solves a complex square linear system from packed LU (`lu [n, n]`, 1-based `pivots [n]`):
/// - `left = true,  adjoint = false`: `A X = B` (`B [n, nrhs]`)
/// - `left = true,  adjoint = true`:  `A^H X = B` (`B [n, nrhs]`)
/// - `left = false, adjoint = false`: `X A = B` (`B [m, n]`) <=> `A^H X^H = B^H`
/// - `left = false, adjoint = true`:  `X A^H = B` (`B [m, n]`) <=> `A X^H = B^H`
fn lu_solve_complex_single(
    lu: &[C64],
    pivots: &[i32],
    b: &[C64],
    opts: LuSolveOpts,
    op: &str,
) -> FireResult<Vec<C64>> {
    let LuSolveOpts {
        n,
        b_rows,
        b_cols,
        left,
        adjoint,
        batch_idx,
    } = opts;
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 < 1 || (p1 as usize) > n {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pivot[{j}] = {p1} out of range 1..={n} at batch index {batch_idx}"
            )));
        }
        let diag = lu[j * n + j];
        if diag.is_zero() || !diag.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: singular matrix at batch index {batch_idx} (zero or non-finite pivot at index {j})"
            )));
        }
    }

    if !left {
        // Conjugate-transpose both sides:
        //   X A = B    <=> A^H X^H = B^H
        //   X A^H = B  <=> A   X^H = B^H
        let mut bh = vec![C64::ZERO; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bh[c * b_rows + r] = b[r * n + c].conj();
            }
        }
        let xh = lu_solve_complex_single(
            lu,
            pivots,
            &bh,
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
        let mut x = vec![C64::ZERO; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                x[r * n + c] = xh[c * b_rows + r].conj();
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
        // 1. Apply P^T: swap rows j and pivots[j]-1 in forward order.
        for (j, &p1) in pivots.iter().enumerate() {
            let p = (p1 - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        // 2. Forward solve L Y = P^T B (unit lower-triangular).
        for i in 0..n {
            for k in 0..i {
                let lik = lu[i * n + k];
                if !lik.is_zero() {
                    for c in 0..nrhs {
                        let prod = lik.mul(x[k * nrhs + c]);
                        x[i * nrhs + c] = x[i * nrhs + c].sub(prod);
                    }
                }
            }
        }
        // 3. Back solve U X = Y (upper-triangular).
        for i in (0..n).rev() {
            let diag = lu[i * n + i];
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in (i + 1)..n {
                    sum = sum.sub(lu[i * n + k].mul(x[k * nrhs + c]));
                }
                x[i * nrhs + c] = sum.div(diag);
            }
        }
    } else {
        // A^H X = U^H L^H P^T X = B.
        // 1. Forward solve U^H Z = B.
        for i in 0..n {
            let diag = lu[i * n + i].conj();
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in 0..i {
                    sum = sum.sub(lu[k * n + i].conj().mul(x[k * nrhs + c]));
                }
                x[i * nrhs + c] = sum.div(diag);
            }
        }
        // 2. Back solve L^H Y = Z (unit upper-triangular).
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki_c = lu[k * n + i].conj();
                if !lki_c.is_zero() {
                    for c in 0..nrhs {
                        let prod = lki_c.mul(x[k * nrhs + c]);
                        x[i * nrhs + c] = x[i * nrhs + c].sub(prod);
                    }
                }
            }
        }
        // 3. Apply P: swap rows j and pivots[j]-1 in reverse order.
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

/// Complex triangular solve on a single pair `(A [n, n], B [b_rows, b_cols])`.
fn solve_triangular_complex_single(
    a: &[C64],
    b: &[C64],
    opts: TriSolveOpts,
) -> FireResult<Vec<C64>> {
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
            if d.is_zero() || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "complex_solve_triangular: singular triangular matrix at batch index {batch_idx} \
                     (diagonal[{i}] = ({}, {}))",
                    d.re, d.im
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
            for i in 0..n {
                let diag = a[i * n + i];
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in 0..i {
                        sum = sum.sub(a[i * n + k].mul(x[k * nrhs + c]));
                    }
                    x[i * nrhs + c] = if unitriangular { sum } else { sum.div(diag) };
                }
            }
        } else {
            for i in (0..n).rev() {
                let diag = a[i * n + i];
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in (i + 1)..n {
                        sum = sum.sub(a[i * n + k].mul(x[k * nrhs + c]));
                    }
                    x[i * nrhs + c] = if unitriangular { sum } else { sum.div(diag) };
                }
            }
        }
    } else {
        let m = b_rows;
        if !upper {
            for r in 0..m {
                for c in (0..n).rev() {
                    let mut sum = x[r * n + c];
                    for k in (c + 1)..n {
                        sum = sum.sub(x[r * n + k].mul(a[k * n + c]));
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum.div(a[c * n + c])
                    };
                }
            }
        } else {
            for r in 0..m {
                for c in 0..n {
                    let mut sum = x[r * n + c];
                    for k in 0..c {
                        sum = sum.sub(x[r * n + k].mul(a[k * n + c]));
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum.div(a[c * n + c])
                    };
                }
            }
        }
    }

    Ok(x)
}

/// Complex Householder QR on a single `m x n` matrix (`Q^H Q = I`, `Q R = A`).
pub(super) fn qr_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
    mode: QrMode,
) -> (Vec<C64>, Vec<C64>) {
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

    let mut work = a.to_vec();
    let mut reflectors: Vec<Option<Vec<C64>>> = Vec::with_capacity(k);
    let mut col_buf = Vec::with_capacity(m);

    for j in 0..k {
        col_buf.clear();
        for i in j..m {
            col_buf.push(work[i * n + j]);
        }
        let refl = householder_unit_reflector(&col_buf);
        if let Some((u, alpha)) = refl {
            let len = m - j;
            work[j * n + j] = alpha;
            for i in (j + 1)..m {
                work[i * n + j] = C64::ZERO;
            }
            for col in (j + 1)..n {
                let mut dot = C64::ZERO;
                for (r, &ur) in u.iter().enumerate().take(len) {
                    dot = dot.add(ur.conj().mul(work[(j + r) * n + col]));
                }
                let factor = dot.scale(2.0);
                for (r, &ur) in u.iter().enumerate().take(len) {
                    let idx = (j + r) * n + col;
                    work[idx] = work[idx].sub(ur.mul(factor));
                }
            }
            reflectors.push(Some(u));
        } else {
            reflectors.push(None);
        }
    }

    let mut r_mat = vec![C64::ZERO; r_rows * n];
    for i in 0..r_rows {
        for j in i..n {
            r_mat[i * n + j] = work[i * n + j];
        }
    }

    let mut q_mat = if mode == QrMode::R {
        Vec::new()
    } else {
        let mut q = vec![C64::ZERO; m * q_cols];
        for i in 0..m.min(q_cols) {
            q[i * q_cols + i] = C64::ONE;
        }

        // Q = P_0 P_1 ... P_{k-1} with P_j = P_j^H = I - 2 u_j u_j^H.
        for j in (0..k).rev() {
            let Some(ref u) = reflectors[j] else {
                continue;
            };
            let len = m - j;
            for col in j..q_cols {
                let mut dot = C64::ZERO;
                for (r, &ur) in u.iter().enumerate().take(len) {
                    dot = dot.add(ur.conj().mul(q[(j + r) * q_cols + col]));
                }
                let factor = dot.scale(2.0);
                for (r, &ur) in u.iter().enumerate().take(len) {
                    let idx = (j + r) * q_cols + col;
                    q[idx] = q[idx].sub(ur.mul(factor));
                }
            }
        }
        q
    };

    // Enforce PyTorch/LAPACK real diagonal gauge (`Im(R_ii) == 0.0`, `Re(R_ii) >= 0.0`)
    // via unitary diagonal phase scaling `Q <- Q D`, `R <- D^H R` (`|d_i| == 1`).
    for i in 0..k {
        let diag = r_mat[i * n + i];
        let mag = diag.abs();
        if mag > 0.0 && mag.is_finite() && (diag.im != 0.0 || diag.re < 0.0) {
            let d = diag.div_re(mag);
            let d_conj = d.conj();
            r_mat[i * n + i] = C64::from_re(mag);
            for j in (i + 1)..n {
                r_mat[i * n + j] = r_mat[i * n + j].mul(d_conj);
            }
            if q_cols > 0 {
                for row in 0..m {
                    q_mat[row * q_cols + i] = q_mat[row * q_cols + i].mul(d);
                }
            }
        } else if diag.im == 0.0 && diag.re.is_finite() {
            r_mat[i * n + i].im = 0.0;
        }
    }

    (q_mat, r_mat)
}

// Complex Batched Broadcasted Matmul

struct ComplexMatmulPlan {
    out_shape: Shape,
    batch_shape: Shape,
    a_batch_shape: Shape,
    b_batch_shape: Shape,
    m: usize,
    k: usize,
    n: usize,
}

fn build_complex_matmul_plan(a: &Shape, b: &Shape) -> FireResult<ComplexMatmulPlan> {
    if a.rank() == 0 || b.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_matmul: requires at least 1D tensors, got {a} and {b}"
        )));
    }
    let a_was_1d = a.rank() == 1;
    let b_was_1d = b.rank() == 1;
    let a_dims = a.dims();
    let b_dims = b.dims();

    let (a_batch, m, k_a) = if a_was_1d {
        (&[] as &[usize], 1usize, a_dims[0])
    } else {
        (
            &a_dims[..a.rank() - 2],
            a_dims[a.rank() - 2],
            a_dims[a.rank() - 1],
        )
    };
    let (b_batch, k_b, n) = if b_was_1d {
        (&[] as &[usize], b_dims[0], 1usize)
    } else {
        (
            &b_dims[..b.rank() - 2],
            b_dims[b.rank() - 2],
            b_dims[b.rank() - 1],
        )
    };

    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "complex_matmul: inner dimension mismatch: {a} vs {b} ({k_a} != {k_b})"
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

    let mut out_dims = Vec::with_capacity(batch_shape.rank() + 2);
    out_dims.extend_from_slice(batch_shape.dims());
    if !a_was_1d {
        out_dims.push(m);
    }
    if !b_was_1d {
        out_dims.push(n);
    }
    let out_shape = Shape::try_new(&out_dims)?;

    Ok(ComplexMatmulPlan {
        out_shape,
        batch_shape,
        a_batch_shape,
        b_batch_shape,
        m,
        k: k_a,
        n,
    })
}

/// Dispatches 1D/2D/N-D batched broadcasted complex matrix multiplication matching `torch.matmul`
/// shape rules for `Complex64` and `Complex128` across CPU, iGPU host-fallback, and Meta devices.
pub fn run_complex_matmul(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "complex_matmul")?;
    ensure_complex_dtype(a.dtype, "complex_matmul")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_matmul: LHS dtype {} does not match RHS dtype {}",
            a.dtype, b.dtype
        )));
    }
    let plan = build_complex_matmul_plan(a.shape, b.shape)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            plan.out_shape.clone(),
            meta::empty_output(&plan.out_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let out_numel = plan.out_shape.checked_numel()?;
    let batch_total = plan.batch_shape.checked_numel()?;
    if batch_total == 0 || plan.m == 0 || plan.n == 0 || plan.k == 0 {
        let zeros = vec![C64::ZERO; out_numel];
        let out_buf = encode_c64_to_device(dev, a.dtype, &zeros, "complex_matmul")?;
        record_device_op(dev);
        return Ok((plan.out_shape, out_buf));
    }

    let a_vals = read_any_view_c64(a, "complex_matmul")?;
    let b_vals = read_any_view_c64(b, "complex_matmul")?;

    let a_bstrides =
        Strides::contiguous(&plan.a_batch_shape).expand(&plan.a_batch_shape, &plan.batch_shape)?;
    let b_bstrides =
        Strides::contiguous(&plan.b_batch_shape).expand(&plan.b_batch_shape, &plan.batch_shape)?;

    let m = plan.m;
    let k = plan.k;
    let n = plan.n;
    let a_mat_size = m.checked_mul(k).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: LHS matrix size overflow".into())
    })?;
    let b_mat_size = k.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: RHS matrix size overflow".into())
    })?;
    let c_mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: output matrix size overflow".into())
    })?;

    let mut out_all = vec![C64::ZERO; out_numel];
    for bi in 0..batch_total {
        let ia = a_bstrides.offset_for_flat(&plan.batch_shape, 0, bi);
        let ib = b_bstrides.offset_for_flat(&plan.batch_shape, 0, bi);
        let a_slice = &a_vals[ia * a_mat_size..(ia + 1) * a_mat_size];
        let b_slice = &b_vals[ib * b_mat_size..(ib + 1) * b_mat_size];
        let c_slice = &mut out_all[bi * c_mat_size..(bi + 1) * c_mat_size];

        for i in 0..m {
            let a_row = i * k;
            let c_row = i * n;
            for p in 0..k {
                let aip = a_slice[a_row + p];
                let b_row = p * n;
                for j in 0..n {
                    c_slice[c_row + j] = c_slice[c_row + j].add(aip.mul(b_slice[b_row + j]));
                }
            }
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_matmul")?;
    record_device_op(dev);
    Ok((plan.out_shape, out_buf))
}

// Complex Linear Algebra Decompositions & Solvers

/// Dispatches batched Hermitian positive-definite Cholesky decomposition (`L L^H = A` or
/// `U^H U = A`) for `Complex64`/`Complex128`, rejecting non-PD matrices with `InvalidArgument`.
pub fn run_complex_cholesky(a: TensorView<'_>, upper: bool) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_cholesky")?;
    let (batch, n) = require_square_shape(a.shape, "complex_cholesky")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_cholesky")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_cholesky: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_cholesky")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let fac = cholesky_complex_single(a_slice, n, upper, b)?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&fac);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_cholesky")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex partial-pivoting LU factorization returning `(LU, pivots_1based_i32)`.
pub fn run_complex_lu_factor(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_lu_factor")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_lu_factor")?;
    let k = m.min(n);
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(batch, &[k])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&lu_shape, a.dtype),
            meta::empty_output(&piv_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_lu_factor")?;
    let mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_factor: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_lu_factor")?;
    let mut lu_all = vec![C64::ZERO; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, m, n);
        if mat_size > 0 {
            lu_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lu);
        }
        if k > 0 {
            piv_all[b * k..(b + 1) * k].copy_from_slice(&piv);
        }
    }

    let lu_buf = encode_c64_to_device(dev, a.dtype, &lu_all, "complex_lu_factor")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "complex_lu_factor")?;
    record_device_op(dev);
    Ok((lu_buf, piv_buf))
}

/// Dispatches batched unpacked complex LU factorization returning `(P, L, U)` in the input
/// complex dtype, satisfying `P @ L @ U == A`.
pub fn run_complex_lu(
    a: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_lu")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_lu")?;
    let k = m.min(n);

    let p_shape = shape_with_tail(batch, &[m, m])?;
    let l_shape = shape_with_tail(batch, &[m, k])?;
    let u_shape = shape_with_tail(batch, &[k, n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&p_shape, a.dtype),
            meta::empty_output(&l_shape, a.dtype),
            meta::empty_output(&u_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_lu")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: matrix size overflow".into()))?;
    let p_mat_size = m
        .checked_mul(m)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: P matrix size overflow".into()))?;
    let l_mat_size = m
        .checked_mul(k)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: L matrix size overflow".into()))?;
    let u_mat_size = k
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: U matrix size overflow".into()))?;

    let a_vals = read_any_view_c64(a, "complex_lu")?;
    let mut p_all = vec![C64::ZERO; p_shape.checked_numel()?];
    let mut l_all = vec![C64::ZERO; l_shape.checked_numel()?];
    let mut u_all = vec![C64::ZERO; u_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, m, n);
        let (pb, lb, ub) = lu_unpack_complex_single(&lu, &piv, m, n);
        if p_mat_size > 0 {
            p_all[b * p_mat_size..(b + 1) * p_mat_size].copy_from_slice(&pb);
        }
        if l_mat_size > 0 {
            l_all[b * l_mat_size..(b + 1) * l_mat_size].copy_from_slice(&lb);
        }
        if u_mat_size > 0 {
            u_all[b * u_mat_size..(b + 1) * u_mat_size].copy_from_slice(&ub);
        }
    }

    let p_buf = encode_c64_to_device(dev, a.dtype, &p_all, "complex_lu")?;
    let l_buf = encode_c64_to_device(dev, a.dtype, &l_all, "complex_lu")?;
    let u_buf = encode_c64_to_device(dev, a.dtype, &u_all, "complex_lu")?;
    record_device_op(dev);
    Ok((p_buf, l_buf, u_buf))
}

/// Dispatches batched complex `lu_solve(LU, pivots, B, left, adjoint)` with batch broadcasting.
/// When `adjoint == true`, solves with the conjugate transpose `A^H`.
pub fn run_complex_lu_solve(
    lu: TensorView<'_>,
    pivots: TensorView<'_>,
    b: TensorView<'_>,
    left: bool,
    adjoint: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(lu.device(), pivots.device(), "complex_lu_solve")?;
    ensure_same_device(lu.device(), b.device(), "complex_lu_solve")?;
    ensure_complex_dtype(lu.dtype, "complex_lu_solve")?;
    if lu.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lu_solve: LU dtype {} does not match B dtype {}",
            lu.dtype, b.dtype
        )));
    }
    if pivots.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lu_solve: pivots must have dtype I32, got {}",
            pivots.dtype
        )));
    }

    let (lu_batch, n) = require_square_shape(lu.shape, "complex_lu_solve")?;
    let expected_piv = shape_with_tail(lu_batch, &[n])?;
    if pivots.shape != &expected_piv {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve: expected pivots shape {expected_piv}, got {}",
            pivots.shape
        )));
    }
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "complex_lu_solve")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve(left=true): A has size {n}x{n}, but B has shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve(left=false): A has size {n}x{n}, but B has shape {}",
            b.shape
        )));
    }

    let lu_batch_shape = Shape::new(lu_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&lu_batch_shape, &b_batch_shape)?;
    let out_shape = shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?;

    let dev = lu.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, lu.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let lu_st = Strides::contiguous(&lu_batch_shape).expand(&lu_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;
    let lu_mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_solve: LU matrix size overflow".into())
    })?;
    let b_mat_size = b_rows.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_solve: B matrix size overflow".into())
    })?;

    let lu_vals = read_any_view_c64(lu, "complex_lu_solve")?;
    let piv_vals = read_any_view_i32(pivots, "complex_lu_solve")?;
    let b_vals = read_any_view_c64(b, "complex_lu_solve")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_lu = lu_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_vals[idx_lu * lu_mat_size..(idx_lu + 1) * lu_mat_size];
        let piv_slice = &piv_vals[idx_lu * n..(idx_lu + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_complex_single(
            lu_slice,
            piv_slice,
            b_slice,
            LuSolveOpts {
                n,
                b_rows,
                b_cols,
                left,
                adjoint,
                batch_idx: bi,
            },
            "complex_lu_solve",
        )?;
        if b_mat_size > 0 {
            out_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let out_buf = encode_c64_to_device(dev, lu.dtype, &out_all, "complex_lu_solve")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex linear solve (`A X = B` when `left == true`, `X A = B` when
/// `left == false`), supporting both vector (`[..., N]`) and matrix (`[..., N, K]` / `[..., M, N]`)
/// right-hand sides with batch broadcasting.
pub fn run_complex_solve(
    a: TensorView<'_>,
    b: TensorView<'_>,
    left: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_solve")?;
    ensure_complex_dtype(a.dtype, "complex_solve")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_solve: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "complex_solve")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        let vec_len = dims[r - 1];
        if left {
            (&dims[..r - 1], vec_len, 1usize)
        } else {
            (&dims[..r - 1], 1usize, vec_len)
        }
    } else {
        require_matrix_shape(b.shape, "complex_solve")?
    };
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve(left=true): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve(left=false): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;
    let x_shape = if vec_rhs {
        shape_with_tail(out_batch_shape.dims(), &[n])?
    } else {
        shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&x_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: matrix size overflow".into()))?;
    let b_mat_size = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: RHS size overflow".into()))?;

    let a_vals = read_any_view_c64(a, "complex_solve")?;
    let b_vals = read_any_view_c64(b, "complex_solve")?;

    let mut lu_all = vec![C64::ZERO; a.shape.checked_numel()?];
    let piv_numel = a_batch_count
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: pivot size overflow".into()))?;
    let mut piv_all = vec![0i32; piv_numel];

    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        for j in 0..n {
            let d = lu[j * n + j];
            if d.is_zero() || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "complex_solve: singular matrix at batch index {ai} (pivot[{j}] = ({}, {}))",
                    d.re, d.im
                )));
            }
        }
        if a_mat_size > 0 {
            lu_all[ai * a_mat_size..(ai + 1) * a_mat_size].copy_from_slice(&lu);
        }
        if n > 0 {
            piv_all[ai * n..(ai + 1) * n].copy_from_slice(&piv);
        }
    }

    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;
    let mut x_all = vec![C64::ZERO; x_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_all[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let piv_slice = &piv_all[idx_a * n..(idx_a + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_complex_single(
            lu_slice,
            piv_slice,
            b_slice,
            LuSolveOpts {
                n,
                b_rows,
                b_cols,
                left,
                adjoint: false,
                batch_idx: bi,
            },
            "complex_solve",
        )?;
        if b_mat_size > 0 {
            x_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let x_buf = encode_c64_to_device(dev, a.dtype, &x_all, "complex_solve")?;
    record_device_op(dev);
    Ok(x_buf)
}

/// Dispatches batched complex triangular solve (`A X = B` or `X A = B`) with batch broadcasting.
pub fn run_complex_solve_triangular(
    a: TensorView<'_>,
    b: TensorView<'_>,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_solve_triangular")?;
    ensure_complex_dtype(a.dtype, "complex_solve_triangular")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_solve_triangular: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "complex_solve_triangular")?;
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "complex_solve_triangular")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve_triangular(left=true): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve_triangular(left=false): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;
    let out_shape = shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_solve_triangular: matrix size overflow".into())
    })?;
    let b_mat_size = b_rows.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_solve_triangular: RHS size overflow".into())
    })?;
    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;

    let a_vals = read_any_view_c64(a, "complex_solve_triangular")?;
    let b_vals = read_any_view_c64(b, "complex_solve_triangular")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = solve_triangular_complex_single(
            a_slice,
            b_slice,
            TriSolveOpts {
                n,
                b_rows,
                b_cols,
                upper,
                left,
                unitriangular,
                batch_idx: bi,
            },
        )?;
        if b_mat_size > 0 {
            out_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_solve_triangular")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex matrix inverse rejecting singular matrices with `InvalidArgument`.
pub fn run_complex_inv(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_inv")?;
    let (batch, n) = require_square_shape(a.shape, "complex_inv")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_inv")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_inv: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_inv")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    let mut eye = vec![C64::ZERO; mat_size];
    for i in 0..n {
        eye[i * n + i] = C64::ONE;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        let inv_b = lu_solve_complex_single(
            &lu,
            &piv,
            &eye,
            LuSolveOpts {
                n,
                b_rows: n,
                b_cols: n,
                left: true,
                adjoint: false,
                batch_idx: b,
            },
            "complex_inv",
        )?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_inv")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex matrix inverse without erroring on singular slices, returning
/// `(inv [Complex], info [I32])` where singular slices have `info > 0`.
pub fn run_complex_inv_ex(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_inv_ex")?;
    let (batch, n) = require_square_shape(a.shape, "complex_inv_ex")?;
    let inv_shape = a.shape.clone();
    let info_shape = Shape::try_new(batch)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&inv_shape, a.dtype),
            meta::empty_output(&info_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_inv_ex")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_inv_ex: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_inv_ex")?;
    let mut inv_all = vec![C64::ZERO; inv_shape.checked_numel()?];
    let mut info_all = vec![0i32; info_shape.checked_numel()?];

    let mut eye = vec![C64::ZERO; mat_size];
    for i in 0..n {
        eye[i * n + i] = C64::ONE;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            info_all[b] = 0;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::NAN);
            }
            continue;
        }
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        let mut singular_idx = 0i32;
        let mut has_nan_pivot = false;
        for j in 0..n {
            let d = lu[j * n + j];
            if d.is_nan() {
                has_nan_pivot = true;
                break;
            }
            if singular_idx == 0 && (d.is_zero() || !d.is_finite()) {
                singular_idx = (j + 1) as i32;
            }
        }
        if has_nan_pivot {
            info_all[b] = 0;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::NAN);
            }
            continue;
        }
        info_all[b] = singular_idx;
        if singular_idx == 0 {
            let inv_b = lu_solve_complex_single(
                &lu,
                &piv,
                &eye,
                LuSolveOpts {
                    n,
                    b_rows: n,
                    b_cols: n,
                    left: true,
                    adjoint: false,
                    batch_idx: b,
                },
                "complex_inv_ex",
            )?;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
            }
        } else if mat_size > 0 {
            inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::new(f64::INFINITY, 0.0));
        }
    }

    let inv_buf = encode_c64_to_device(dev, a.dtype, &inv_all, "complex_inv_ex")?;
    let info_buf = encode_i32_to_device(dev, &info_all, "complex_inv_ex")?;
    record_device_op(dev);
    Ok((inv_buf, info_buf))
}

/// Dispatches batched LU-based complex determinant returning buffer of shape `batch` in `a.dtype`.
pub fn run_complex_det(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_det")?;
    let (batch, n) = require_square_shape(a.shape, "complex_det")?;
    let det_shape = Shape::try_new(batch)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&det_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_det")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_det: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_det")?;
    let mut det_all = vec![C64::ONE; det_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            det_all[b] = C64::NAN;
            continue;
        }
        let (lu, _, swaps) = lu_factor_complex_single(a_slice, n, n);
        let mut prod = if swaps.is_multiple_of(2) {
            C64::ONE
        } else {
            C64::from_re(-1.0)
        };
        for i in 0..n {
            prod = prod.mul(lu[i * n + i]);
        }
        det_all[b] = prod;
    }

    let det_buf = encode_c64_to_device(dev, a.dtype, &det_all, "complex_det")?;
    record_device_op(dev);
    Ok(det_buf)
}

/// Dispatches batched complex `slogdet` returning `(sign [Complex], logabsdet [REAL F32/F64])`.
/// For non-singular matrices, `sign = det / |det|` (unit modulus) and `logabsdet = ln(|det|)`.
/// For singular matrices, `sign = 0 + 0i` and `logabsdet = -inf`.
pub fn run_complex_slogdet(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_slogdet")?;
    let (batch, n) = require_square_shape(a.shape, "complex_slogdet")?;
    let out_shape = Shape::try_new(batch)?;
    let real_dtype = a.dtype.real_dtype();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&out_shape, a.dtype),
            meta::empty_output(&out_shape, real_dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_slogdet")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_slogdet: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_slogdet")?;
    let out_numel = out_shape.checked_numel()?;
    let mut sign_all = vec![C64::ONE; out_numel];
    let mut logabs_all = vec![0.0f64; out_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::NAN;
            continue;
        }
        let (lu, _, swaps) = lu_factor_complex_single(a_slice, n, n);
        let mut sgn = if swaps.is_multiple_of(2) {
            C64::ONE
        } else {
            C64::from_re(-1.0)
        };
        let mut log_sum = 0.0f64;
        let mut has_nan = false;
        let mut is_zero = false;
        let mut has_inf = false;

        for i in 0..n {
            let d = lu[i * n + i];
            if d.is_nan() {
                has_nan = true;
                break;
            }
            let mag = d.abs();
            if mag == 0.0 {
                is_zero = true;
            } else if mag.is_infinite() {
                has_inf = true;
            } else {
                sgn = sgn.mul(d.div_re(mag));
                log_sum += mag.ln();
            }
        }

        if has_nan || (is_zero && has_inf) {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::NAN;
        } else if is_zero {
            sign_all[b] = C64::ZERO;
            logabs_all[b] = f64::NEG_INFINITY;
        } else if has_inf {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::INFINITY;
        } else {
            let s_mag = sgn.abs();
            sign_all[b] = if s_mag > 0.0 {
                sgn.div_re(s_mag)
            } else {
                C64::ONE
            };
            logabs_all[b] = log_sum;
        }
    }

    let sign_buf = encode_c64_to_device(dev, a.dtype, &sign_all, "complex_slogdet")?;
    let logabs_buf = encode_f64_to_device(dev, real_dtype, &logabs_all, "complex_slogdet")?;
    record_device_op(dev);
    Ok((sign_buf, logabs_buf))
}

/// Dispatches batched complex Householder QR decomposition returning `(Q, R)` in `a.dtype`,
/// satisfying `Q^H Q = I` and `Q R = A`.
pub fn run_complex_qr(
    a: TensorView<'_>,
    mode: QrMode,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_qr")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_qr")?;
    let k = m.min(n);

    let q_shape = match mode {
        QrMode::Reduced => shape_with_tail(batch, &[m, k])?,
        QrMode::Complete => shape_with_tail(batch, &[m, m])?,
        QrMode::R => Shape::new(&[0]),
    };
    let r_shape = match mode {
        QrMode::Reduced | QrMode::R => shape_with_tail(batch, &[k, n])?,
        QrMode::Complete => shape_with_tail(batch, &[m, n])?,
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&q_shape, a.dtype),
            meta::empty_output(&r_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_qr")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_qr: matrix size overflow".into()))?;
    let q_numel = q_shape.checked_numel()?;
    let r_numel = r_shape.checked_numel()?;
    let q_mat_size = q_numel.checked_div(batch_count).unwrap_or(0);
    let r_mat_size = r_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_c64(a, "complex_qr")?;
    let mut q_all = vec![C64::ZERO; q_numel];
    let mut r_all = vec![C64::ZERO; r_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (qb, rb) = qr_complex_single(a_slice, m, n, mode);
        if mode != QrMode::R && q_mat_size > 0 {
            q_all[b * q_mat_size..(b + 1) * q_mat_size].copy_from_slice(&qb);
        }
        if r_mat_size > 0 {
            r_all[b * r_mat_size..(b + 1) * r_mat_size].copy_from_slice(&rb);
        }
    }

    let q_buf = encode_c64_to_device(dev, a.dtype, &q_all, "complex_qr")?;
    let r_buf = encode_c64_to_device(dev, a.dtype, &r_all, "complex_qr")?;
    record_device_op(dev);
    Ok((q_buf, r_buf))
}
