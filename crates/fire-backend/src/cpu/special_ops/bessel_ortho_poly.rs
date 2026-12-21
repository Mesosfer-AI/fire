//! Modified/ordinary Bessel functions and orthogonal polynomial scalar recurrences.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

use crate::dispatch_comp_special::OrthoPolyKind;

use super::gamma_erf_zeta::LN_PI;

const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;

#[inline]
fn i0_series_f64(ax: f64) -> f64 {
    let t = 0.25 * ax * ax;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=100usize {
        let kf = k as f64;
        term *= t / (kf * kf);
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

#[inline]
fn i1_series_f64(ax: f64) -> f64 {
    let t = 0.25 * ax * ax;
    let mut term = 0.5 * ax;
    let mut sum = term;
    for k in 1..=100usize {
        let kf = k as f64;
        term *= t / (kf * (kf + 1.0));
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

#[inline]
fn i0e_asymp_f64(ax: f64) -> f64 {
    let inv_8x = 1.0 / (8.0 * ax);
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=60usize {
        let f = (2 * k - 1) as f64;
        let next_term = term * (f * f) * inv_8x / (k as f64);
        if next_term > term {
            break;
        }
        sum += next_term;
        term = next_term;
        if term <= sum * 1e-16 {
            break;
        }
    }
    sum / (2.0 * PI * ax).sqrt()
}

#[inline]
fn i1e_asymp_f64(ax: f64) -> f64 {
    let inv_8x = 1.0 / (8.0 * ax);
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=60usize {
        let f = (2 * k - 1) as f64;
        let next_term = term * (f * f - 4.0) * inv_8x / (k as f64);
        if k > 1 && next_term.abs() > term.abs() {
            break;
        }
        sum += next_term;
        term = next_term;
        if term.abs() <= sum.abs() * 1e-16 {
            break;
        }
    }
    sum / (2.0 * PI * ax).sqrt()
}

/// Computes exponentially scaled modified Bessel function `i0e(x) = exp(-|x|) * I_0(x)`.
#[inline]
pub fn i0e_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return 0.0;
    }
    if ax <= 20.0 {
        (-ax).exp() * i0_series_f64(ax)
    } else {
        i0e_asymp_f64(ax)
    }
}

/// Computes modified Bessel function of the first kind `I_0(x)` (even).
#[inline]
pub fn i0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return f64::INFINITY;
    }
    if ax <= 20.0 {
        i0_series_f64(ax)
    } else {
        let scaled = i0e_asymp_f64(ax);
        let half_exp = (0.5 * ax).exp();
        half_exp * (scaled * half_exp)
    }
}

/// Computes exponentially scaled modified Bessel function `i1e(x) = exp(-|x|) * I_1(x)` (odd).
#[inline]
pub fn i1e_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax.is_infinite() {
        return sign * 0.0;
    }
    if ax <= 20.0 {
        sign * (-ax).exp() * i1_series_f64(ax)
    } else {
        sign * i1e_asymp_f64(ax)
    }
}

/// Computes modified Bessel function of the first kind `I_1(x)` (odd).
#[inline]
pub fn i1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax.is_infinite() {
        return sign * f64::INFINITY;
    }
    if ax <= 20.0 {
        sign * i1_series_f64(ax)
    } else {
        let scaled = i1e_asymp_f64(ax);
        let half_exp = (0.5 * ax).exp();
        sign * half_exp * (scaled * half_exp)
    }
}

/// Evaluates `(J_0(x), J_1(x), Y_0(x), Y_1(x))` for `0 < x <= 22.0` via Maclaurin series (small `x`)
/// or Miller's backward recurrence + Neumann series.
fn bessel_jy_small_mid_f64(x: f64) -> (f64, f64, f64, f64) {
    if x < 1.0e-3 {
        let t = 0.25 * x * x;
        let t2 = t * t;
        let t3 = t2 * t;
        let j0 = 1.0 - t + 0.25 * t2 - (1.0 / 36.0) * t3;
        let j1 = 0.5 * x * (1.0 - 0.5 * t + (1.0 / 12.0) * t2 - (1.0 / 144.0) * t3);
        let c = (0.5 * x).ln() + EULER_GAMMA;
        let y0 = (2.0 / PI) * (c * j0 + t - 0.375 * t2 + (11.0 / 216.0) * t3);
        let y1_poly = 1.0 - 1.25 * t + (5.0 / 18.0) * t2 - (47.0 / 1728.0) * t3;
        let y1 = (2.0 / PI) * (c * j1 - 1.0 / x - 0.25 * x * y1_poly);
        return (j0, j1, y0, y1);
    }

    let m_even = 2 * ((x as usize) + 18);
    let mut j_next: f64 = 0.0;
    let mut j_curr: f64 = 1.0e-200;
    let mut norm: f64 = 0.0;
    let mut y0_sum: f64 = 0.0;
    let mut y1_sum: f64 = 0.0;
    let mut j1_unscaled: f64 = 0.0;

    for k in (1..=m_even).rev() {
        if j_curr.abs() > 1.0e100 {
            j_curr *= 1.0e-100;
            j_next *= 1.0e-100;
            norm *= 1.0e-100;
            y0_sum *= 1.0e-100;
            y1_sum *= 1.0e-100;
        }
        if k.is_multiple_of(2) {
            let m = k / 2;
            norm += 2.0 * j_curr;
            let sign = if m.is_multiple_of(2) { 1.0 } else { -1.0 };
            y0_sum += (sign / (m as f64)) * j_curr;
        } else if k >= 3 {
            let m = (k - 1) / 2;
            let mf = m as f64;
            let sign = if m.is_multiple_of(2) { -1.0 } else { 1.0 };
            y1_sum += sign * ((2.0 * mf + 1.0) / (mf * (mf + 1.0))) * j_curr;
        } else {
            j1_unscaled = j_curr;
        }
        let j_prev = (2.0 * (k as f64) / x) * j_curr - j_next;
        j_next = j_curr;
        j_curr = j_prev;
    }

    let j0_unscaled = j_curr;
    norm += j0_unscaled;
    let inv_norm = 1.0 / norm;
    let j0 = j0_unscaled * inv_norm;
    let j1 = j1_unscaled * inv_norm;
    let c = (0.5 * x).ln() + EULER_GAMMA;
    let y0 = (2.0 / PI) * (c * j0 - 2.0 * y0_sum * inv_norm);
    let y1 = (2.0 / PI) * ((c - 1.0) * j1 - j0 / x + y1_sum * inv_norm);
    (j0, j1, y0, y1)
}

/// Evaluates Hankel asymptotic modulus polynomials `(P_nu(x), Q_nu(x))` for `x > 22.0`.
#[inline]
fn hankel_pq_f64(nu: f64, x: f64) -> (f64, f64) {
    let mu = 4.0 * nu * nu;
    let inv_8x = 1.0 / (8.0 * x);
    let inv_8x2 = inv_8x * inv_8x;
    let mut p = 1.0;
    let mut q = (mu - 1.0) * inv_8x;
    let mut term_p = 1.0;
    let mut term_q = q;
    for k in 1..=30usize {
        let k2 = (2 * k) as f64;
        let a = (4 * k - 3) as f64;
        let b = (4 * k - 1) as f64;
        let c = (4 * k + 1) as f64;
        let f1 = mu - a * a;
        let f2 = mu - b * b;
        let next_p = -term_p * f1 * f2 * inv_8x2 / ((k2 - 1.0) * k2);
        if next_p.abs() > term_p.abs() {
            break;
        }
        p += next_p;
        term_p = next_p;
        let f3 = mu - c * c;
        let next_q = -term_q * f2 * f3 * inv_8x2 / (k2 * (k2 + 1.0));
        if next_q.abs() <= term_q.abs() {
            q += next_q;
            term_q = next_q;
        }
        if term_p.abs() < 1.0e-17 && term_q.abs() < 1.0e-17 {
            break;
        }
    }
    (p, q)
}

/// Evaluates `(J_0(x), J_1(x), Y_0(x), Y_1(x))` for `x > 22.0` via Hankel asymptotic expansion.
fn bessel_jy_asymp_f64(x: f64) -> (f64, f64, f64, f64) {
    let scale = (2.0 / (PI * x)).sqrt();
    let (sx, cx) = x.sin_cos();
    let c0 = (cx + sx) * FRAC_1_SQRT_2;
    let s0 = (sx - cx) * FRAC_1_SQRT_2;
    let (p0, q0) = hankel_pq_f64(0.0, x);
    let j0 = scale * (p0 * c0 - q0 * s0);
    let y0 = scale * (p0 * s0 + q0 * c0);

    let c1 = s0;
    let s1 = -c0;
    let (p1, q1) = hankel_pq_f64(1.0, x);
    let j1 = scale * (p1 * c1 - q1 * s1);
    let y1 = scale * (p1 * s1 + q1 * c1);
    (j0, j1, y0, y1)
}

/// Computes Bessel function of the first kind `J_0(x)` (even).
#[inline]
pub fn bessel_j0_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 1.0;
    }
    if ax <= 22.0 {
        bessel_jy_small_mid_f64(ax).0
    } else {
        bessel_jy_asymp_f64(ax).0
    }
}

/// Computes Bessel function of the first kind `J_1(x)` (odd).
#[inline]
pub fn bessel_j1_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    let mag = if ax <= 22.0 {
        bessel_jy_small_mid_f64(ax).1
    } else {
        bessel_jy_asymp_f64(ax).1
    };
    sign * mag
}

/// Computes Bessel function of the second kind `Y_0(x)` (`-inf` at `0`, `NaN` for `x < 0`).
#[inline]
pub fn bessel_y0_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x <= 22.0 {
        bessel_jy_small_mid_f64(x).2
    } else {
        bessel_jy_asymp_f64(x).2
    }
}

/// Computes Bessel function of the second kind `Y_1(x)` (`-inf` at `0`, `NaN` for `x < 0`).
#[inline]
pub fn bessel_y1_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x <= 22.0 {
        bessel_jy_small_mid_f64(x).3
    } else {
        bessel_jy_asymp_f64(x).3
    }
}

/// Evaluates Chebyshev `U_n(x)` for small-to-moderate `n` via 3-term recurrence.
#[inline]
fn chebyshev_u_recur_f64(x: f64, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let mut prev2 = 1.0;
    let mut prev1 = 2.0 * x;
    if n == 1 {
        return prev1;
    }
    let two_x = 2.0 * x;
    for _ in 2..=n {
        if prev1.is_nan() {
            return f64::NAN;
        }
        let curr = two_x * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    prev1
}

/// Evaluates an orthogonal polynomial (or its exact division-free first derivative when `deriv = true`)
/// for signed degree `n: i64` in double precision, matching PyTorch `ATen/native/Math.h`.
///
/// Negative degrees return `0.0` elementwise (both forward and derivative).
/// `hermite_limit` enforces PyTorch's `getHermitianLimit<T>()` (`512` for `F64`, `128` for `F32`/`F16`/`BF16`).
pub(super) fn ortho_poly_i64_f64(
    kind: OrthoPolyKind,
    x: f64,
    n: i64,
    deriv: bool,
    hermite_limit: i64,
) -> f64 {
    if n < 0 {
        return 0.0;
    }
    if n == 0 {
        return if deriv { 0.0 } else { 1.0 };
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let nf = n as f64;
    match kind {
        OrthoPolyKind::ChebyshevT => {
            let ax = x.abs();
            if ax == 1.0 {
                if deriv {
                    let mag = nf * nf;
                    return if x > 0.0 || ((n - 1) & 1) == 0 {
                        mag
                    } else {
                        -mag
                    };
                }
                return if x > 0.0 || (n & 1) == 0 { 1.0 } else { -1.0 };
            }
            if x.is_infinite() {
                let even = if deriv {
                    ((n - 1) & 1) == 0
                } else {
                    (n & 1) == 0
                };
                return if x > 0.0 || even {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            if ax < 1.0 && n > 6 {
                let theta = x.acos();
                if !deriv {
                    return (nf * theta).cos();
                }
                let s = theta.sin();
                if s != 0.0 {
                    return nf * (nf * theta).sin() / s;
                }
                let mag = nf * nf;
                return if x > 0.0 || ((n - 1) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
            }
            if ax > 1.0 && n > 256 {
                let t = ax.acosh();
                if !deriv {
                    let mag = (nf * t).cosh();
                    return if x > 0.0 || (n & 1) == 0 { mag } else { -mag };
                }
                let sh = t.sinh();
                let mag = nf * (nf * t).sinh() / sh;
                return if x > 0.0 || ((n - 1) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
            }
            let nu = n as usize;
            if deriv {
                // T_n'(x) = n * U_{n-1}(x) (division-free everywhere including x = +-1)
                return nf * chebyshev_u_recur_f64(x, nu - 1);
            }
            if nu == 1 {
                return x;
            }
            let mut prev2 = 1.0;
            let mut prev1 = x;
            let two_x = 2.0 * x;
            for _ in 2..=nu {
                if prev1.is_nan() {
                    return f64::NAN;
                }
                let curr = two_x * prev1 - prev2;
                prev2 = prev1;
                prev1 = curr;
            }
            prev1
        }
        OrthoPolyKind::ChebyshevU => {
            let ax = x.abs();
            if ax == 1.0 {
                if !deriv {
                    let mag = nf + 1.0;
                    return if x > 0.0 || (n & 1) == 0 { mag } else { -mag };
                }
                let mag = nf * (nf + 1.0) * (nf + 2.0) / 3.0;
                return if x > 0.0 || ((n - 1) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
            }
            if x.is_infinite() {
                let even = if deriv {
                    ((n - 1) & 1) == 0
                } else {
                    (n & 1) == 0
                };
                return if x > 0.0 || even {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            if !deriv && ax < 1.0 && n > 8 {
                let theta = x.acos();
                let s = theta.sin();
                if s != 0.0 {
                    return ((nf + 1.0) * theta).sin() / s;
                }
                let mag = nf + 1.0;
                return if x > 0.0 || (n & 1) == 0 { mag } else { -mag };
            }
            if n > 256 {
                let np1 = nf + 1.0;
                if ax < 1.0 {
                    let theta = x.acos();
                    let s = theta.sin();
                    if s > 1.0e-6 {
                        let u = (np1 * theta).sin() / s;
                        return (x * u - np1 * (np1 * theta).cos()) / (s * s);
                    }
                    let mag = nf * (nf + 1.0) * (nf + 2.0) / 3.0;
                    return if x > 0.0 || ((n - 1) & 1) == 0 {
                        mag
                    } else {
                        -mag
                    };
                }
                let t = ax.acosh();
                let sh = t.sinh();
                let arg = np1 * t;
                if !deriv {
                    let mag = arg.sinh() / sh;
                    return if x > 0.0 || (n & 1) == 0 { mag } else { -mag };
                }
                let mag = if arg > 700.0 {
                    f64::INFINITY
                } else {
                    (np1 * arg.cosh() - ax * arg.sinh() / sh) / (sh * sh)
                };
                return if x > 0.0 || ((n - 1) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
            }
            let nu = n as usize;
            if !deriv {
                return chebyshev_u_recur_f64(x, nu);
            }
            if nu == 1 {
                return 2.0;
            }
            // Differentiated recurrence: U_k'(x) = 2*U_{k-1}(x) + 2x*U_{k-1}'(x) - U_{k-2}'(x)
            let mut u_prev2 = 1.0;
            let mut u_prev1 = 2.0 * x;
            let mut du_prev2 = 0.0f64;
            let mut du_prev1 = 2.0f64;
            let two_x = 2.0 * x;
            for _ in 2..=nu {
                if u_prev1.is_nan() || du_prev1.is_nan() {
                    return f64::NAN;
                }
                let u_curr = two_x * u_prev1 - u_prev2;
                let du_curr = 2.0 * u_prev1 + two_x * du_prev1 - du_prev2;
                u_prev2 = u_prev1;
                u_prev1 = u_curr;
                du_prev2 = du_prev1;
                du_prev1 = du_curr;
            }
            du_prev1
        }
        OrthoPolyKind::HermiteH => {
            if n > hermite_limit {
                return f64::NAN;
            }
            if deriv {
                // H_n'(x) = 2*n * H_{n-1}(x)
                return 2.0
                    * nf
                    * ortho_poly_i64_f64(OrthoPolyKind::HermiteH, x, n - 1, false, hermite_limit);
            }
            if n == 1 {
                return 2.0 * x;
            }
            let nu = n as usize;
            let mut prev2 = 1.0;
            let mut prev1 = 2.0 * x;
            let two_x = 2.0 * x;
            for k in 2..=nu {
                if prev1.is_nan() {
                    return f64::NAN;
                }
                let curr = two_x * prev1 - 2.0 * ((k - 1) as f64) * prev2;
                prev2 = prev1;
                prev1 = curr;
            }
            prev1
        }
        OrthoPolyKind::HermiteHe => {
            if n > hermite_limit {
                return f64::NAN;
            }
            if deriv {
                // He_n'(x) = n * He_{n-1}(x)
                return nf
                    * ortho_poly_i64_f64(OrthoPolyKind::HermiteHe, x, n - 1, false, hermite_limit);
            }
            if n == 1 {
                return x;
            }
            let nu = n as usize;
            let mut prev2 = 1.0;
            let mut prev1 = x;
            for k in 2..=nu {
                if prev1.is_nan() {
                    return f64::NAN;
                }
                let curr = x * prev1 - ((k - 1) as f64) * prev2;
                prev2 = prev1;
                prev1 = curr;
            }
            prev1
        }
        OrthoPolyKind::LaguerreL => {
            if n == 1 {
                return if deriv { -1.0 } else { 1.0 - x };
            }
            if x == 0.0 {
                return if deriv { -nf } else { 1.0 };
            }
            if x.is_infinite() {
                if x > 0.0 {
                    return if (n & 1) == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                return if deriv {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
            if n > 100_000 {
                if x < 0.0 {
                    let ax = -x;
                    let nx = nf * ax;
                    let log_mag =
                        2.0 * nx.sqrt() - 0.5 * ax - 0.5 * LN_2 - 0.5 * LN_PI - 0.25 * nx.ln();
                    return if deriv {
                        -(log_mag + 0.5 * (nf / ax).ln()).exp()
                    } else {
                        log_mag.exp()
                    };
                }
                let nx = nf * x;
                let s = nx.sqrt();
                let env = (0.5 * x).exp() / (PI.sqrt() * nx.powf(0.25));
                let phase = 2.0 * s - 0.25 * PI;
                return if deriv {
                    -env * (nf / x).sqrt() * phase.sin()
                } else {
                    env * phase.cos()
                };
            }
            let nu = n as usize;
            let mut prev2 = 1.0;
            let mut prev1 = 1.0 - x;
            // L_n'(x) = -sum_{j=0..n-1} L_j(x) (division-free everywhere including x = 0)
            let mut sum_prev = prev2 + prev1;
            for k in 2..=nu {
                if prev1.is_nan() {
                    return f64::NAN;
                }
                let kf = k as f64;
                let curr = ((2.0 * kf - 1.0 - x) * prev1 - (kf - 1.0) * prev2) / kf;
                if k < nu {
                    sum_prev += curr;
                }
                prev2 = prev1;
                prev1 = curr;
            }
            if deriv {
                -sum_prev
            } else {
                prev1
            }
        }
        OrthoPolyKind::LegendreP => {
            let ax = x.abs();
            if ax == 1.0 {
                if !deriv {
                    return if x > 0.0 || (n & 1) == 0 { 1.0 } else { -1.0 };
                }
                let mag = 0.5 * nf * (nf + 1.0);
                return if x > 0.0 || ((n - 1) & 1) == 0 {
                    mag
                } else {
                    -mag
                };
            }
            if n == 1 {
                return if deriv { 1.0 } else { x };
            }
            if x.is_infinite() {
                let even = if deriv {
                    ((n - 1) & 1) == 0
                } else {
                    (n & 1) == 0
                };
                return if x > 0.0 || even {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            if n > 100_000 {
                if ax < 1.0 {
                    let theta = x.acos();
                    let s = theta.sin();
                    let phase = (nf + 0.5) * theta - 0.25 * PI;
                    return if deriv {
                        (2.0 * nf / (PI * s * s * s)).sqrt() * phase.sin()
                    } else {
                        (2.0 / (PI * nf * s)).sqrt() * phase.cos()
                    };
                }
                let t = ax.acosh();
                let sh = t.sinh();
                let log_mag = (nf + 0.5) * t - 0.5 * (2.0 * PI * nf * sh).ln();
                if deriv {
                    let mag = (log_mag + (nf / sh).ln()).exp();
                    return if x > 0.0 || ((n - 1) & 1) == 0 {
                        mag
                    } else {
                        -mag
                    };
                }
                let mag = log_mag.exp();
                return if x > 0.0 || (n & 1) == 0 { mag } else { -mag };
            }
            let nu = n as usize;
            // Forward P_k and division-free Bonnet derivative P_k'(x) = k*P_{k-1}(x) + x*P_{k-1}'(x)
            let mut p_prev2 = 1.0;
            let mut p_prev1 = x;
            let mut dp_prev1 = 1.0;
            for k in 2..=nu {
                if p_prev1.is_nan() {
                    return f64::NAN;
                }
                let kf = k as f64;
                let p_curr = ((2.0 * kf - 1.0) * x * p_prev1 - (kf - 1.0) * p_prev2) / kf;
                if deriv {
                    dp_prev1 = kf * p_prev1 + x * dp_prev1;
                }
                p_prev2 = p_prev1;
                p_prev1 = p_curr;
            }
            if deriv {
                dp_prev1
            } else {
                p_prev1
            }
        }
    }
}

/// Evaluates an orthogonal polynomial (or its exact division-free first derivative when `deriv = true`)
/// via 3-term recurrences in double precision.
pub fn ortho_poly_f64(kind: OrthoPolyKind, x: f64, n: usize, deriv: bool) -> f64 {
    let n_i64 = i64::try_from(n).unwrap_or(i64::MAX);
    ortho_poly_i64_f64(kind, x, n_i64, deriv, 512)
}
