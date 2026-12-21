mod cholesky_lu_solve;
mod qr_inv_det;

#[cfg(test)]
pub(super) use cholesky_lu_solve::lu_factor_complex_single;
pub use cholesky_lu_solve::{
    run_complex_cholesky, run_complex_lu, run_complex_lu_factor, run_complex_lu_solve,
    run_complex_matmul, run_complex_solve, run_complex_solve_triangular,
};
pub(super) use qr_inv_det::qr_complex_single;
pub use qr_inv_det::{
    run_complex_det, run_complex_inv, run_complex_inv_ex, run_complex_qr, run_complex_slogdet,
};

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
