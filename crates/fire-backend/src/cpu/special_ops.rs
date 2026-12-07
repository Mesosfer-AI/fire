//! Wave 10 Group 19 CPU special math kernels (`fire.special`).
//!
//! All scalar implementations operate in IEEE-754 double precision (`f64`) using
//! Lanczos/Stirling gamma approximations, Miller/Hankel Bessel evaluations,
//! Laplace continued fractions, Modified Lentz incomplete gamma, Euler-Maclaurin
//! Hurwitz zeta summation, and division-free 3-term orthogonal polynomial recurrences.
//! Zero `unsafe` code and zero panics in production paths.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI};
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::elementwise::erfc_f64;
use crate::cpu::{ensure_float_dtype, is_aligned_4, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_comp_special::{OrthoPolyKind, SpecialBinaryOp, SpecialUnaryOp};
use crate::TensorView;

const FRAC_1_SQRT_PI: f64 = 0.5 * FRAC_2_SQRT_PI;
const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const LN_PI: f64 = 1.144_729_885_849_400_2;

/// Even Bernoulli numbers `B_{2k}` for `k = 1..=10`.
const BERNOULLI_2K: [f64; 10] = [
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
    -3617.0 / 510.0,
    43867.0 / 798.0,
    -174611.0 / 330.0,
];

/// Paul Godfrey Lanczos `g = 7, N = 9` double-precision coefficients for `Gamma(z + 1)`.
const LANCZOS_G7: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

// ============================================================================
// Pure Scalar f64 Special Math Functions
// ============================================================================

/// Computes the Stirling correction term `ln(Gamma(x)) - ((x - 0.5)*ln(x) - x + 0.5*ln(2*pi))`
/// for `x >= 12.0`.
#[inline]
fn stirling_lgamma_corr(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0
        + inv2
            * (-1.0 / 360.0
                + inv2
                    * (1.0 / 1260.0
                        + inv2
                            * (-1.0 / 1680.0
                                + inv2 * (1.0 / 1188.0 - inv2 * (691.0 / 360_360.0))))))
}

/// Computes `ln(Gamma(x))` for strictly positive finite `x > 0`.
fn lgamma_pos_f64(x: f64) -> f64 {
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x < 0.5 {
        return lgamma_pos_f64(x + 1.0) - x.ln();
    }
    if x >= 20.0 {
        return (x - 0.5) * x.ln() - x + HALF_LN_2PI + stirling_lgamma_corr(x);
    }
    let z = x - 1.0;
    let mut sum = LANCZOS_G7[0];
    for (idx, &coeff) in LANCZOS_G7.iter().enumerate().skip(1) {
        sum += coeff / (z + idx as f64);
    }
    let t = z + 7.5;
    HALF_LN_2PI + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Computes `ln(|Gamma(x)|)` in double precision, matching `torch.lgamma`.
#[inline]
pub fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x > 0.0 {
        return lgamma_pos_f64(x);
    }
    let fl = x.floor();
    if x == fl {
        return f64::INFINITY;
    }
    let r = x - fl;
    let r_sym = if r > 0.5 { 1.0 - r } else { r };
    let sin_pi_r = (PI * r_sym).sin();
    if sin_pi_r == 0.0 {
        return f64::INFINITY;
    }
    LN_PI - sin_pi_r.ln() - lgamma_pos_f64(1.0 - x)
}

/// Computes `digamma(x) = d/dx ln(Gamma(x))` for strictly positive finite `x > 0`.
fn digamma_pos_f64(x: f64) -> f64 {
    let mut acc = 0.0;
    let mut z = x;
    while z < 12.0 {
        acc -= 1.0 / z;
        z += 1.0;
    }
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    let asymp = z.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 120.0
                        + inv2
                            * (1.0 / 252.0
                                + inv2
                                    * (-1.0 / 240.0
                                        + inv2
                                            * (1.0 / 132.0
                                                + inv2
                                                    * (-691.0 / 32760.0 + inv2 * (1.0 / 12.0)))))));
    acc + asymp
}

/// Computes the digamma function `psi(x)` in double precision, matching `torch.digamma`.
#[inline]
pub fn digamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x > 0.0 {
        return digamma_pos_f64(x);
    }
    let fl = x.floor();
    if x == fl {
        return f64::NAN;
    }
    let r = x - fl;
    let cot_pi_x = if r == 0.5 {
        0.0
    } else if r < 0.5 {
        let a = PI * r;
        a.cos() / a.sin()
    } else {
        let a = PI * (1.0 - r);
        -(a.cos() / a.sin())
    };
    digamma_pos_f64(1.0 - x) - PI * cot_pi_x
}

/// Computes `trigamma(x) = psi^(1)(x)` for strictly positive finite `x > 0`.
fn trigamma_pos_f64(x: f64) -> f64 {
    let mut acc = 0.0;
    let mut z = x;
    while z < 12.0 {
        acc += 1.0 / (z * z);
        z += 1.0;
    }
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    let asymp = inv
        + 0.5 * inv2
        + inv
            * inv2
            * (BERNOULLI_2K[0]
                + inv2
                    * (BERNOULLI_2K[1]
                        + inv2
                            * (BERNOULLI_2K[2]
                                + inv2
                                    * (BERNOULLI_2K[3]
                                        + inv2
                                            * (BERNOULLI_2K[4]
                                                + inv2
                                                    * (BERNOULLI_2K[5]
                                                        + inv2 * BERNOULLI_2K[6]))))));
    acc + asymp
}

/// Computes the trigamma function `psi^(1)(x)` in double precision, matching `torch.special.polygamma(1, x)`.
#[inline]
pub fn trigamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { f64::NAN };
    }
    if x > 0.0 {
        return trigamma_pos_f64(x);
    }
    let fl = x.floor();
    if x == fl {
        return f64::INFINITY;
    }
    let r = x - fl;
    let r_sym = if r > 0.5 { 1.0 - r } else { r };
    let ratio = PI / (PI * r_sym).sin();
    ratio * ratio - trigamma_pos_f64(1.0 - x)
}

/// Evaluates the polynomial `P_n(u)` satisfying `d^n/dx^n cot(pi*x) = (-pi)^n * P_n(cot(pi*x))`,
/// where `P_0(u) = u` and `P_{k+1}(u) = (1 + u^2) * P_k'(u)`.
fn cot_deriv_poly_f64(n: usize, u: f64) -> f64 {
    if u == 0.0 && n.is_multiple_of(2) {
        return 0.0;
    }
    if n > 170 {
        // Leading coefficient n! exceeds f64::MAX and |pi^(n+1) * P_n(u)| overflows f64
        // for all representable nonzero u (and all odd n at u = 0); return signed infinity
        // matching the parity of u^(n+1) without O(n^2) allocation.
        let sign = if u < 0.0 && !(n + 1).is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        return sign * f64::INFINITY;
    }
    let mut coeffs = Vec::with_capacity(n + 2);
    coeffs.push(0.0);
    coeffs.push(1.0);
    for _ in 0..n {
        let mut next = vec![0.0; coeffs.len() + 1];
        for (j, &c) in coeffs.iter().enumerate().skip(1) {
            let jc = (j as f64) * c;
            next[j - 1] += jc;
            next[j + 1] += jc;
        }
        coeffs = next;
    }
    let mut val = 0.0;
    for &c in coeffs.iter().rev() {
        val = val * u + c;
    }
    val
}

/// Computes `x^s * zeta(s, x)` for finite `s > 1` and `x > 0` without premature underflow/overflow.
fn scaled_zeta_pos_f64(s: f64, q: f64) -> f64 {
    let target = (2.0 + 0.5 * s).max(12.0);
    let mut total = 0.0;
    let mut a = q;
    let mut direct_steps = 0usize;
    while a < target && direct_steps < 512 {
        let ratio = q / a;
        let term = ratio.powf(s);
        total += term;
        a += 1.0;
        direct_steps += 1;
        let tail_bound = (q / a).powf(s) * a / (s - 1.0);
        if total > 0.0 && tail_bound <= total * 1e-17 {
            return total;
        }
    }
    let inv_a = 1.0 / a;
    let inv_a2 = inv_a * inv_a;
    let scaled_a = (q / a).powf(s);
    let mut res = total + scaled_a * a / (s - 1.0) + 0.5 * scaled_a;

    let mut t = scaled_a * inv_a * s * 0.5;
    let mut prev_abs = f64::INFINITY;
    for (idx, &b2k) in BERNOULLI_2K.iter().enumerate() {
        let j = (idx + 1) as f64;
        let contrib = b2k * t;
        let abs_c = contrib.abs();
        if abs_c > prev_abs {
            break;
        }
        res += contrib;
        prev_abs = abs_c;
        if abs_c <= res.abs() * 1e-16 {
            break;
        }
        let two_j = 2.0 * j;
        t *= (s + two_j - 1.0) * (s + two_j) / ((two_j + 1.0) * (two_j + 2.0)) * inv_a2;
    }
    res
}

/// Computes the Hurwitz zeta function `zeta(x, q) = sum_{k=0..inf} (k + q)^(-x)` for finite `x > 1, q > 0`.
fn zeta_pos_f64(x: f64, q: f64) -> f64 {
    // Fast direct summation for large exponent `x` where series decays rapidly.
    if x > 100.0 {
        let mut total = 0.0;
        for k in 0..256usize {
            let a = q + k as f64;
            let term = a.powf(-x);
            total += term;
            let next_a = a + 1.0;
            let tail = next_a.powf(1.0 - x) / (x - 1.0);
            if total > 0.0 && tail <= total * 1e-17 {
                return total;
            }
        }
    }

    let target = (2.0 + 0.5 * x).max(12.0);
    let mut total = 0.0;
    let mut a = q;
    let mut direct_steps = 0usize;
    while a < target && direct_steps < 512 {
        let term = a.powf(-x);
        total += term;
        a += 1.0;
        direct_steps += 1;
        let tail_bound = a.powf(1.0 - x) / (x - 1.0);
        if total > 0.0 && tail_bound <= total * 1e-17 {
            return total;
        }
    }
    let inv_a = 1.0 / a;
    let inv_a2 = inv_a * inv_a;
    let a_neg_x = a.powf(-x);
    let mut res = total + a_neg_x * a / (x - 1.0) + 0.5 * a_neg_x;

    let mut t = a_neg_x * inv_a * x * 0.5;
    let mut prev_abs = f64::INFINITY;
    for (idx, &b2k) in BERNOULLI_2K.iter().enumerate() {
        let j = (idx + 1) as f64;
        let contrib = b2k * t;
        let abs_c = contrib.abs();
        if abs_c > prev_abs {
            break;
        }
        res += contrib;
        prev_abs = abs_c;
        if abs_c <= res.abs() * 1e-16 {
            break;
        }
        let two_j = 2.0 * j;
        t *= (x + two_j - 1.0) * (x + two_j) / ((two_j + 1.0) * (two_j + 2.0)) * inv_a2;
    }
    res
}

/// Computes `polygamma(n, x)` for `n >= 2` and strictly positive finite `x > 0`.
fn polygamma_ge2_pos_f64(n: usize, x: f64) -> f64 {
    let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    let s = (n + 1) as f64;
    // Use unscaled direct factorial path when neither `n!` nor `x^-(n+1)` risks overflow/underflow.
    if n <= 20 && (s * x.ln().abs()) < 200.0 {
        let mut fact = 1.0;
        for k in 2..=n {
            fact *= k as f64;
        }
        return sign * fact * zeta_pos_f64(s, x);
    }
    let scaled = scaled_zeta_pos_f64(s, x);
    let log_mag = lgamma_pos_f64(s) - s * x.ln() + scaled.ln();
    sign * log_mag.exp()
}

/// Computes the polygamma function `psi^(n)(x)` in double precision, matching `torch.special.polygamma`.
pub fn polygamma_f64(n: usize, x: f64) -> f64 {
    if n == 0 {
        return digamma_f64(x);
    }
    if n == 1 {
        return trigamma_f64(x);
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let sign_n = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    let pole_inf = if n.is_multiple_of(2) {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { pole_inf };
    }
    if x > 0.0 {
        return polygamma_ge2_pos_f64(n, x);
    }
    let fl = x.floor();
    if x == fl {
        return pole_inf;
    }
    let r = x - fl;
    let u = if r == 0.5 {
        0.0
    } else if r < 0.5 {
        let a = PI * r;
        a.cos() / a.sin()
    } else {
        let a = PI * (1.0 - r);
        -(a.cos() / a.sin())
    };
    let poly_u = cot_deriv_poly_f64(n, u);
    let refl = if poly_u == 0.0 {
        0.0
    } else {
        (-sign_n) * PI.powf((n + 1) as f64) * poly_u
    };
    if refl.is_infinite() {
        return refl;
    }
    sign_n * polygamma_ge2_pos_f64(n, 1.0 - x) + refl
}

/// Computes elementwise entropy `entr(x)` (`x > 0 => -x*ln(x)`, `x == 0 => 0`, `x < 0 => -inf`).
#[inline]
pub fn entr_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        if x.is_infinite() {
            f64::NEG_INFINITY
        } else {
            -x * x.ln()
        }
    } else if x == 0.0 {
        0.0
    } else {
        f64::NEG_INFINITY
    }
}

/// Computes overflow-safe logistic sigmoid `expit(x) = 1 / (1 + exp(-x))`.
#[inline]
pub fn expit_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Computes the scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` in double precision.
#[inline]
pub fn erfcx_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if x < 0.0 {
        let ax = -x;
        if ax > 26.65 {
            return f64::INFINITY;
        }
        return 2.0 * (x * x).exp() - erfcx_f64(ax);
    }
    if x < 2.0 {
        return (x * x).exp() * erfc_f64(x);
    }
    if x >= 1.0e8 {
        return FRAC_1_SQRT_PI / x;
    }
    if x >= 1.0e4 {
        let inv_x2 = 1.0 / (x * x);
        return (FRAC_1_SQRT_PI / x) * (1.0 - 0.5 * inv_x2 * (1.0 - 1.5 * inv_x2));
    }
    // Backward evaluation of Laplace's all-positive continued fraction:
    // erfcx(x) = 1 / (sqrt(pi) * (x + 0.5/(x + 1.0/(x + 1.5/(x + ...)))))
    let n = ((210.0 / (x * x)) as usize + 16).max(12);
    let mut v = x;
    for k in (1..=n).rev() {
        v = x + (0.5 * (k as f64)) / v;
    }
    FRAC_1_SQRT_PI / v
}

/// Computes the standard normal CDF `ndtr(x) = 0.5 * erfc(-x / sqrt(2))`.
#[inline]
pub fn ndtr_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    0.5 * erfc_f64(-x * FRAC_1_SQRT_2)
}

/// Computes `ln(ndtr(x))` with asymptotic precision in both tails (accurate at `x = -20` and `x = +20`).
#[inline]
pub fn log_ndtr_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            0.0
        };
    }
    if x < -1.0 {
        -0.5 * x * x - LN_2 + erfcx_f64(-x * FRAC_1_SQRT_2).ln()
    } else if x <= 5.0 {
        ndtr_f64(x).ln()
    } else {
        (-0.5 * erfc_f64(x * FRAC_1_SQRT_2)).ln_1p()
    }
}

/// Computes normalized `sinc(x) = sin(pi * x) / (pi * x)` with Taylor expansion for `|x| < 1e-4`.
#[inline]
pub fn sinc_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < 1.0e-4 {
        let px = PI * x;
        let px2 = px * px;
        1.0 - px2 / 6.0 + (px2 * px2) / 120.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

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

/// Computes scalar `logit(x, eps)` after `eps` has been validated in `[0.0, 0.5]`.
#[inline]
pub fn logit_f64(x: f64, eps: Option<f64>) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let p = match eps {
        Some(e) => x.clamp(e, 1.0 - e),
        None => x,
    };
    if !(0.0..=1.0).contains(&p) {
        f64::NAN
    } else if p == 0.0 {
        f64::NEG_INFINITY
    } else if p == 1.0 {
        f64::INFINITY
    } else if p < 0.5 {
        p.ln() - (-p).ln_1p()
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// Computes multivariate log-gamma `multigammaln(x, p)` for `p >= 1`.
#[inline]
pub fn multigammaln_f64(x: f64, p: usize) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let pf = p as f64;
    let mut sum = 0.25 * pf * (pf - 1.0) * LN_PI;
    for j in 0..p {
        sum += lgamma_f64(x - 0.5 * (j as f64));
    }
    sum
}

/// Computes `xlogy(a, b)`: `0.0` if `a == 0 && !b.is_nan()`, else `a * ln(b)`.
#[inline]
pub fn xlogy_f64(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::NAN
    } else if a == 0.0 {
        0.0
    } else {
        a * b.ln()
    }
}

/// Computes `xlog1py(a, b)`: `0.0` if `a == 0 && !b.is_nan()`, else `a * ln1p(b)`.
#[inline]
pub fn xlog1py_f64(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::NAN
    } else if a == 0.0 {
        0.0
    } else {
        a * b.ln_1p()
    }
}

/// Computes cancellation-free `ln(x^a * exp(-x) / Gamma(a))` for finite `a > 0, x > 0`.
#[inline]
fn gammainc_log_prefactor_f64(a: f64, x: f64) -> f64 {
    if a >= 20.0 {
        // a*ln(x) - x - ((a - 0.5)*ln(a) - a + 0.5*ln(2*pi) + stirling_corr(a))
        // = a*ln(x/a) + (a - x) + 0.5*ln(a) - 0.5*ln(2*pi) - stirling_corr(a)
        let diff = (x - a) / a;
        let ratio_term = if diff.abs() < 0.25 {
            a * diff.ln_1p() + (a - x)
        } else {
            a * (x / a).ln() + (a - x)
        };
        ratio_term + 0.5 * a.ln() - HALF_LN_2PI - stirling_lgamma_corr(a)
    } else {
        a * x.ln() - x - lgamma_pos_f64(a)
    }
}

/// Temme uniform asymptotic expansion coefficients `d[k][n]` (DLMF 8.12.3/8.12.4),
/// matching PyTorch `_igam_helper_asymptotic_series` in `torch/headeronly/native/Math.h`.
#[allow(clippy::excessive_precision)]
const TEMME_D: [[f64; 25]; 25] = [
    [
        -3.3333333333333333e-1,
        8.3333333333333333e-2,
        -1.4814814814814815e-2,
        1.1574074074074074e-3,
        3.527336860670194e-4,
        -1.7875514403292181e-4,
        3.9192631785224378e-5,
        -2.1854485106799922e-6,
        -1.85406221071516e-6,
        8.296711340953086e-7,
        -1.7665952736826079e-7,
        6.7078535434014986e-9,
        1.0261809784240308e-8,
        -4.3820360184533532e-9,
        9.1476995822367902e-10,
        -2.551419399494625e-11,
        -5.8307721325504251e-11,
        2.4361948020667416e-11,
        -5.0276692801141756e-12,
        1.1004392031956135e-13,
        3.3717632624009854e-13,
        -1.3923887224181621e-13,
        2.8534893807047443e-14,
        -5.1391118342425726e-16,
        -1.9752288294349443e-15,
    ],
    [
        -1.8518518518518519e-3,
        -3.4722222222222222e-3,
        2.6455026455026455e-3,
        -9.9022633744855967e-4,
        2.0576131687242798e-4,
        -4.0187757201646091e-7,
        -1.8098550334489978e-5,
        7.6491609160811101e-6,
        -1.6120900894563446e-6,
        4.6471278028074343e-9,
        1.378633446915721e-7,
        -5.752545603517705e-8,
        1.1951628599778147e-8,
        -1.7543241719747648e-11,
        -1.0091543710600413e-9,
        4.1627929918425826e-10,
        -8.5639070264929806e-11,
        6.0672151016047586e-14,
        7.1624989648114854e-12,
        -2.9331866437714371e-12,
        5.9966963656836887e-13,
        -2.1671786527323314e-16,
        -4.9783399723692616e-14,
        2.0291628823713425e-14,
        -4.13125571381061e-15,
    ],
    [
        4.1335978835978836e-3,
        -2.6813271604938272e-3,
        7.7160493827160494e-4,
        2.0093878600823045e-6,
        -1.0736653226365161e-4,
        5.2923448829120125e-5,
        -1.2760635188618728e-5,
        3.4235787340961381e-8,
        1.3721957309062933e-6,
        -6.298992138380055e-7,
        1.4280614206064242e-7,
        -2.0477098421990866e-10,
        -1.4092529910867521e-8,
        6.228974084922022e-9,
        -1.3670488396617113e-9,
        9.4283561590146782e-13,
        1.2872252400089318e-10,
        -5.5645956134363321e-11,
        1.1975935546366981e-11,
        -4.1689782251838635e-15,
        -1.0940640427884594e-12,
        4.6622399463901357e-13,
        -9.905105763906906e-14,
        1.8931876768373515e-17,
        8.8592218725911273e-15,
    ],
    [
        6.4943415637860082e-4,
        2.2947209362139918e-4,
        -4.6918949439525571e-4,
        2.6772063206283885e-4,
        -7.5618016718839764e-5,
        -2.3965051138672967e-7,
        1.1082654115347302e-5,
        -5.6749528269915966e-6,
        1.4230900732435884e-6,
        -2.7861080291528142e-11,
        -1.6958404091930277e-7,
        8.0994649053880824e-8,
        -1.9111168485973654e-8,
        2.3928620439808118e-12,
        2.0620131815488798e-9,
        -9.4604966618551322e-10,
        2.1541049775774908e-10,
        -1.388823336813903e-14,
        -2.1894761681963939e-11,
        9.7909989511716851e-12,
        -2.1782191880180962e-12,
        6.2088195734079014e-17,
        2.126978363279737e-13,
        -9.3446887915174333e-14,
        2.0453671226782849e-14,
    ],
    [
        -8.618882909167117e-4,
        7.8403922172006663e-4,
        -2.9907248030319018e-4,
        -1.4638452578843418e-6,
        6.6414982154651222e-5,
        -3.9683650471794347e-5,
        1.1375726970678419e-5,
        2.5074972262375328e-10,
        -1.6954149536558306e-6,
        8.9075075322053097e-7,
        -2.2929348340008049e-7,
        2.956794137544049e-11,
        2.8865829742708784e-8,
        -1.4189739437803219e-8,
        3.4463580499464897e-9,
        -2.3024517174528067e-13,
        -3.9409233028046405e-10,
        1.8602338968504502e-10,
        -4.356323005056618e-11,
        1.2786001016296231e-15,
        4.6792750266579195e-12,
        -2.1492464706134829e-12,
        4.9088156148096522e-13,
        -6.3385914848915603e-18,
        -5.0453320690800944e-14,
    ],
    [
        -3.3679855336635815e-4,
        -6.9728137583658578e-5,
        2.7727532449593921e-4,
        -1.9932570516188848e-4,
        6.7977804779372078e-5,
        1.419062920643967e-7,
        -1.3594048189768693e-5,
        8.0184702563342015e-6,
        -2.2914811765080952e-6,
        -3.252473551298454e-10,
        3.4652846491085265e-7,
        -1.8447187191171343e-7,
        4.8240967037894181e-8,
        -1.7989466721743515e-14,
        -6.3061945000135234e-9,
        3.1624176287745679e-9,
        -7.8409242536974293e-10,
        5.1926791652540407e-15,
        9.3589442423067836e-11,
        -4.5134262161632782e-11,
        1.0799129993116827e-11,
        -3.661886712685252e-17,
        -1.210902069055155e-12,
        5.6807435849905643e-13,
        -1.3249659916340829e-13,
    ],
    [
        5.3130793646399222e-4,
        -5.9216643735369388e-4,
        2.7087820967180448e-4,
        7.9023532326603279e-7,
        -8.1539693675619688e-5,
        5.6116827531062497e-5,
        -1.8329116582843376e-5,
        -3.0796134506033048e-9,
        3.4651553688036091e-6,
        -2.0291327396058604e-6,
        5.7887928631490037e-7,
        2.338630673826657e-13,
        -8.8286007463304835e-8,
        4.7435958880408128e-8,
        -1.2545415020710382e-8,
        8.6496488580102925e-14,
        1.6846058979264063e-9,
        -8.5754928235775947e-10,
        2.1598224929232125e-10,
        -7.6132305204761539e-16,
        -2.6639822008536144e-11,
        1.3065700536611057e-11,
        -3.1799163902367977e-12,
        4.7109761213674315e-18,
        3.6902800842763467e-13,
    ],
    [
        3.4436760689237767e-4,
        5.1717909082605922e-5,
        -3.3493161081142236e-4,
        2.812695154763237e-4,
        -1.0976582244684731e-4,
        -1.2741009095484485e-7,
        2.7744451511563644e-5,
        -1.8263488805711333e-5,
        5.7876949497350524e-6,
        4.9387589339362704e-10,
        -1.0595367014026043e-6,
        6.1667143761104075e-7,
        -1.7562973359060462e-7,
        -1.2974473287015439e-12,
        2.695423606288966e-8,
        -1.4578352908731271e-8,
        3.887645959386175e-9,
        -3.8810022510194121e-17,
        -5.3279941738772867e-10,
        2.7437977643314845e-10,
        -6.9957960920705679e-11,
        2.5899863874868481e-17,
        8.8566890996696381e-12,
        -4.403168815871311e-12,
        1.0865561947091654e-12,
    ],
    [
        -6.5262391859530942e-4,
        8.3949872067208728e-4,
        -4.3829709854172101e-4,
        -6.969091458420552e-7,
        1.6644846642067548e-4,
        -1.2783517679769219e-4,
        4.6299532636913043e-5,
        4.5579098679227077e-9,
        -1.0595271125805195e-5,
        6.7833429048651666e-6,
        -2.1075476666258804e-6,
        -1.7213731432817145e-11,
        3.7735877416110979e-7,
        -2.1867506700122867e-7,
        6.2202288040189269e-8,
        6.5977038267330006e-16,
        -9.5903864974256858e-9,
        5.2132144922808078e-9,
        -1.3991589583935709e-9,
        5.382058999060575e-16,
        1.9484714275467745e-10,
        -1.0127287556389682e-10,
        2.6077347197254926e-11,
        -5.0904186999932993e-18,
        -3.3721464474854592e-12,
    ],
    [
        -5.9676129019274625e-4,
        -7.2048954160200106e-5,
        6.7823088376673284e-4,
        -6.4014752602627585e-4,
        2.7750107634328704e-4,
        1.8197008380465151e-7,
        -8.4795071170685032e-5,
        6.105192082501531e-5,
        -2.1073920183404862e-5,
        -8.8585890141255994e-10,
        4.5284535953805377e-6,
        -2.8427815022504408e-6,
        8.7082341778646412e-7,
        3.6886101871706965e-12,
        -1.5344695190702061e-7,
        8.862466778790695e-8,
        -2.5184812301826817e-8,
        -1.0225912098215092e-14,
        3.8969470758154777e-9,
        -2.1267304792235635e-9,
        5.7370135528051385e-10,
        -1.887749850169741e-19,
        -8.0931538694657866e-11,
        4.2382723283449199e-11,
        -1.1002224534207726e-11,
    ],
    [
        1.3324454494800656e-3,
        -1.9144384985654775e-3,
        1.1089369134596637e-3,
        9.932404122642299e-7,
        -5.0874501293093199e-4,
        4.2735056665392884e-4,
        -1.6858853767910799e-4,
        -8.1301893922784998e-9,
        4.5284402370562147e-5,
        -3.127053674781734e-5,
        1.044986828530338e-5,
        4.8435226265680926e-11,
        -2.1482565873456258e-6,
        1.329369701097492e-6,
        -4.0295693092101029e-7,
        -1.7567877666323291e-13,
        7.0145043163668257e-8,
        -4.040787734999483e-8,
        1.1474026743371963e-8,
        3.9642746853563325e-18,
        -1.7804938269892714e-9,
        9.7480262548731646e-10,
        -2.6405338676507616e-10,
        5.794875163403742e-18,
        3.7647749553543836e-11,
    ],
    [
        1.579727660730835e-3,
        1.6251626278391582e-4,
        -2.0633421035543276e-3,
        2.1389686185689098e-3,
        -1.0108559391263003e-3,
        -3.9912705529919201e-7,
        3.6235025084764691e-4,
        -2.8143901463712154e-4,
        1.0449513336495887e-4,
        2.1211418491830297e-9,
        -2.5779417251947842e-5,
        1.7281818956040463e-5,
        -5.6413773872904282e-6,
        -1.1024320105776174e-11,
        1.1223224418895175e-6,
        -6.8693396379526735e-7,
        2.0653236975414887e-7,
        4.6714772409838506e-14,
        -3.5609886164949055e-8,
        2.0470855345905963e-8,
        -5.8091738633283358e-9,
        -1.332821287582869e-16,
        9.0354604391335133e-10,
        -4.9598782517330834e-10,
        1.3481607129399749e-10,
    ],
    [
        -4.0725121195140166e-3,
        6.4033628338080698e-3,
        -4.0410161081676618e-3,
        -2.183732802866233e-6,
        2.1740441801254639e-3,
        -1.9700440518418892e-3,
        8.3595469747962458e-4,
        1.9445447567109655e-8,
        -2.5779387120421696e-4,
        1.9009987368139304e-4,
        -6.7696499937438965e-5,
        -1.4440629666426572e-10,
        1.5712512518742269e-5,
        -1.0304008744776893e-5,
        3.304517767401387e-6,
        7.9829760242325709e-13,
        -6.4097794149313004e-7,
        3.8894624761300056e-7,
        -1.1618347644948869e-7,
        -2.816808630596451e-15,
        1.9878012911297093e-8,
        -1.1407719956357511e-8,
        3.2355857064185555e-9,
        4.1759468293455945e-20,
        -5.0423112718105824e-10,
    ],
    [
        -5.9475779383993003e-3,
        -5.4016476789260452e-4,
        8.7910413550767898e-3,
        -9.8576315587856125e-3,
        5.0134695031021538e-3,
        1.2807521786221875e-6,
        -2.0626019342754683e-3,
        1.7109128573523058e-3,
        -6.7695312714133799e-4,
        -6.9011545676562133e-9,
        1.8855128143995902e-4,
        -1.3395215663491969e-4,
        4.6263183033528039e-5,
        4.0034230613321351e-11,
        -1.0255652921494033e-5,
        6.612086372797651e-6,
        -2.0913022027253008e-6,
        -2.0951775649603837e-13,
        3.9756029041993247e-7,
        -2.3956211978815887e-7,
        7.1182883382145864e-8,
        8.925574873053455e-16,
        -1.2101547235064676e-8,
        6.9350618248334386e-9,
        -1.9661464453856102e-9,
    ],
    [
        1.7402027787522711e-2,
        -2.9527880945699121e-2,
        2.0045875571402799e-2,
        7.0289515966903407e-6,
        -1.2375421071343148e-2,
        1.1976293444235254e-2,
        -5.4156038466518525e-3,
        -6.3290893396418616e-8,
        1.8855118129005065e-3,
        -1.473473274825001e-3,
        5.5515810097708387e-4,
        5.2406834412550662e-10,
        -1.4357913535784836e-4,
        9.9181293224943297e-5,
        -3.3460834749478311e-5,
        -3.5755837291098993e-12,
        7.1560851960630076e-6,
        -4.5516802628155526e-6,
        1.4236576649271475e-6,
        1.8803149082089664e-14,
        -2.6623403898929211e-7,
        1.5950642189595716e-7,
        -4.7187514673841102e-8,
        -6.5107872958755177e-17,
        7.9795091026746235e-9,
    ],
    [
        3.0249124160905891e-2,
        2.4817436002649977e-3,
        -4.9939134373457022e-2,
        5.9915643009307869e-2,
        -3.2483207601623391e-2,
        -5.7212968652103441e-6,
        1.5085251778569354e-2,
        -1.3261324005088445e-2,
        5.5515262632426148e-3,
        3.0263182257030016e-8,
        -1.7229548406756723e-3,
        1.2893570099929637e-3,
        -4.6845138348319876e-4,
        -1.830259937893045e-10,
        1.1449739014822654e-4,
        -7.7378565221244477e-5,
        2.5625836246985201e-5,
        1.0766165333192814e-12,
        -5.3246809282422621e-6,
        3.349634863064464e-6,
        -1.0381253128684018e-6,
        -5.608909920621128e-15,
        1.9150821930676591e-7,
        -1.1418365800203486e-7,
        3.3654425209171788e-8,
    ],
    [
        -9.9051020880159045e-2,
        1.7954011706123486e-1,
        -1.2989606383463778e-1,
        -3.1478872752284357e-5,
        9.0510635276848131e-2,
        -9.2828824411184397e-2,
        4.4412112839877808e-2,
        2.7779236316835888e-7,
        -1.7229543805449697e-2,
        1.4182925050891573e-2,
        -5.6214161633747336e-3,
        -2.39598509186381e-9,
        1.6029634366079908e-3,
        -1.1606784674435773e-3,
        4.1001337768153873e-4,
        1.8365800754090661e-11,
        -9.5844256563655903e-5,
        6.3643062337764708e-5,
        -2.076250624489065e-5,
        -1.1806020912804483e-13,
        4.2131808239120649e-6,
        -2.6262241337012467e-6,
        8.0770620494930662e-7,
        6.0125912123632725e-16,
        -1.4729737374018841e-7,
    ],
    [
        -1.9994542198219728e-1,
        -1.5056113040026424e-2,
        3.6470239469348489e-1,
        -4.6435192311733545e-1,
        2.6640934719197893e-1,
        3.4038266027147191e-5,
        -1.3784338709329624e-1,
        1.276467178337056e-1,
        -5.6213828755200985e-2,
        -1.753150885483011e-7,
        1.9235592956768113e-2,
        -1.5088821281095315e-2,
        5.7401854451350123e-3,
        1.0622382710310225e-9,
        -1.5335082692563998e-3,
        1.0819320643228214e-3,
        -3.7372510193945659e-4,
        -6.6170909729031985e-12,
        8.4263617380909628e-5,
        -5.5150706827483479e-5,
        1.7769536448348069e-5,
        3.8827923210205533e-14,
        -3.53513697488768e-6,
        2.1865832130045269e-6,
        -6.6812849447625594e-7,
    ],
    [
        7.2438608504029431e-1,
        -1.3918010932653375,
        1.0654143352413968,
        1.876173868950258e-4,
        -8.2705501176152696e-1,
        8.9352433347828414e-1,
        -4.4971003995291339e-1,
        -1.6107401567546652e-6,
        1.9235590165271091e-1,
        -1.6597702160042609e-1,
        6.8882222681814333e-2,
        1.3910091724608687e-8,
        -2.146911561508663e-2,
        1.6228980898865892e-2,
        -5.9796016172584256e-3,
        -1.1287469112826745e-10,
        1.5167451119784857e-3,
        -1.0478634293553899e-3,
        3.5539072889126421e-4,
        8.1704322111801517e-13,
        -7.7773013442452395e-5,
        5.0291413897007722e-5,
        -1.6035083867000518e-5,
        1.2469354315487605e-14,
        3.1369106244517615e-6,
    ],
    [
        1.6668949727276811,
        1.165462765994632e-1,
        -3.3288393225018906,
        4.4692325482864037,
        -2.6977693045875807,
        -2.600667859891061e-4,
        1.5389017615694539,
        -1.4937962361134612,
        6.8881964633233148e-1,
        1.3077482004552385e-6,
        -2.5762963325596288e-1,
        2.1097676102125449e-1,
        -8.3714408359219882e-2,
        -7.7920428881354753e-9,
        2.4267923064833599e-2,
        -1.7813678334552311e-2,
        6.3970330388900056e-3,
        4.9430807090480523e-11,
        -1.5554602758465635e-3,
        1.0561196919903214e-3,
        -3.5277184460472902e-4,
        9.3002334645022459e-14,
        7.5285855026557172e-5,
        -4.8186515569156351e-5,
        1.5227271505597605e-5,
    ],
    [
        -6.6188298861372935,
        1.3397985455142589e1,
        -1.0789350606845146e1,
        -1.4352254537875018e-3,
        9.2333694596189809,
        -1.0456552819547769e1,
        5.5105526029033471,
        1.2024439690716742e-5,
        -2.5762961164755816,
        2.3207442745387179,
        -1.0045728797216284,
        -1.0207833290021914e-7,
        3.3975092171169466e-1,
        -2.6720517450757468e-1,
        1.0235252851562706e-1,
        8.4329730484871625e-10,
        -2.7998284958442595e-2,
        2.0066274144976813e-2,
        -7.0554368915086242e-3,
        1.9402238183698188e-12,
        1.6562888105449611e-3,
        -1.1082898580743683e-3,
        3.654545161310169e-4,
        -5.1290032026971794e-11,
        -7.6340103696869031e-5,
    ],
    [
        -1.7112706061976095e1,
        -1.1208044642899116,
        3.7131966511885444e1,
        -5.2298271025348962e1,
        3.3058589696624618e1,
        2.4791298976200222e-3,
        -2.061089403411526e1,
        2.088672775145582e1,
        -1.0045703956517752e1,
        -1.2238783449063012e-5,
        4.0770134274221141,
        -3.473667358470195,
        1.4329352617312006,
        7.1359914411879712e-8,
        -4.4797257159115612e-1,
        3.4112666080644461e-1,
        -1.2699786326594923e-1,
        -2.8953677269081528e-10,
        3.3125776278259863e-2,
        -2.3274087021036101e-2,
        8.0399993503648882e-3,
        -1.177805216235265e-9,
        -1.8321624891071668e-3,
        1.2108282933588665e-3,
        -3.9479941246822517e-4,
    ],
    [
        7.389033153567425e1,
        -1.5680141270402273e2,
        1.322177542759164e2,
        1.3692876877324546e-2,
        -1.2366496885920151e2,
        1.4620689391062729e2,
        -8.0365587724865346e1,
        -1.1259851148881298e-4,
        4.0770132196179938e1,
        -3.8210340013273034e1,
        1.719522294277362e1,
        9.3519707955168356e-7,
        -6.2716159907747034,
        5.1168999071852637,
        -2.0319658112299095,
        -4.9507215582761543e-9,
        5.9626397294332597e-1,
        -4.4220765337238094e-1,
        1.6079998700166273e-1,
        -2.4733786203223402e-8,
        -4.0307574759979762e-2,
        2.7849050747097869e-2,
        -9.4751858992054221e-3,
        6.419922235909132e-6,
        2.1250180774699461e-3,
    ],
    [
        2.1216837098382522e2,
        1.3107863022633868e1,
        -4.9698285932871748e2,
        7.3121595266969204e2,
        -4.8213821720890847e2,
        -2.8817248692894889e-2,
        3.2616720302947102e2,
        -3.4389340280087117e2,
        1.7195193870816232e2,
        1.4038077378096158e-4,
        -7.52594195897599e1,
        6.651969984520934e1,
        -2.8447519748152462e1,
        -7.613702615875391e-7,
        9.5402237105304373,
        -7.5175301113311376,
        2.8943997568871961,
        -4.6612194999538201e-7,
        -8.0615149598794088e-1,
        5.8483006570631029e-1,
        -2.0845408972964956e-1,
        1.4765818959305817e-4,
        5.1000433863753019e-2,
        -3.3066252141883665e-2,
        1.5109265210467774e-2,
    ],
    [
        -9.8959643098322368e2,
        2.1925555360905233e3,
        -1.9283586782723356e3,
        -1.5925738122215253e-1,
        1.9569985945919857e3,
        -2.4072514765081556e3,
        1.3756149959336496e3,
        1.2920735237496668e-3,
        -7.525941715948055e2,
        7.3171668742208716e2,
        -3.4137023466220065e2,
        -9.9857390260608043e-6,
        1.3356313181291573e2,
        -1.1276295161252794e2,
        4.6310396098204458e1,
        -7.9237387133614756e-6,
        -1.4510726927018646e1,
        1.1111771248100563e1,
        -4.1690817945270892,
        3.1008219800117808e-3,
        1.1220095449981468,
        -7.6052379926149916e-1,
        3.6262236505085254e-1,
        2.216867741940747e-1,
        4.8683443692930507e-1,
    ],
];

/// Computes Temme's uniform asymptotic expansion (DLMF 8.12.3/8.12.4, matching PyTorch
/// `_igam_helper_asymptotic_series`) for large `a` near `x ~= a`.
fn gammainc_asymp_f64(a: f64, x: f64, is_igam: bool) -> f64 {
    const MACHEP: f64 = 1.110_223_024_625_156_5e-16;
    let sigma = (x - a) / a;
    let eta = if sigma == 0.0 {
        0.0
    } else if sigma.abs() < 1.0e-3 {
        let poly = 1.0
            + sigma
                * (-2.0 / 3.0
                    + sigma
                        * (0.5
                            + sigma
                                * (-0.4
                                    + sigma * (1.0 / 3.0 + sigma * (-2.0 / 7.0 + sigma * 0.25)))));
        sigma * poly.sqrt()
    } else {
        let mag = (-2.0 * (sigma.ln_1p() - sigma)).max(0.0).sqrt();
        if sigma > 0.0 {
            mag
        } else {
            -mag
        }
    };

    let sgn = if is_igam { -1.0 } else { 1.0 };
    let z = eta * (0.5 * a).sqrt();
    let mut res = 0.5 * erfc_f64(sgn * z);

    let mut etapow = [0.0f64; 25];
    etapow[0] = 1.0;
    let mut maxpow = 0usize;
    let mut sum = 0.0f64;
    let mut afac = 1.0f64;
    let mut absoldterm = f64::INFINITY;

    for row in &TEMME_D {
        let mut ck = row[0];
        for (n, &d_kn) in row.iter().enumerate().skip(1) {
            if n > maxpow {
                etapow[n] = eta * etapow[n - 1];
                maxpow = n;
            }
            let ckterm = d_kn * etapow[n];
            ck += ckterm;
            if ckterm.abs() < MACHEP * ck.abs() {
                break;
            }
        }
        let term = ck * afac;
        let absterm = term.abs();
        if absterm > absoldterm {
            break;
        }
        sum += term;
        if absterm < MACHEP * sum.abs() {
            break;
        }
        absoldterm = absterm;
        afac /= a;
    }

    res += sgn * (-z * z).exp() * sum / ((2.0 * PI).sqrt() * a.sqrt());
    res.clamp(0.0, 1.0)
}

/// Computes regularized lower and upper incomplete gamma `(P(a, x), Q(a, x))` for finite `a > 0, x > 0`.
fn gammainc_pair_f64(a: f64, x: f64) -> (f64, f64) {
    let log_pre = gammainc_log_prefactor_f64(a, x);
    let pre = log_pre.exp();
    if pre == 0.0 {
        return if x < a + 1.0 { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    if x < a + 1.0 {
        // Power series for lower incomplete gamma P(a, x)
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..4000usize {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term <= sum * 1.0e-16 {
                break;
            }
        }
        let p = (pre * sum).clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        // Modified Lentz continued fraction directly for upper tail Q(a, x)
        const TINY: f64 = 1.0e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = if b.abs() < TINY { 1.0 / TINY } else { 1.0 / b };
        let mut h = d;
        for i in 1..=2000usize {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1.0e-15 {
                break;
            }
        }
        let q = (pre * h).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

/// Computes the regularized lower incomplete gamma function `P(a, x)` in double precision.
#[inline]
pub fn gammainc_f64(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 1.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 0.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0.0 };
    }
    if x.is_infinite() {
        return 1.0;
    }
    if a >= 20.0 && ((x - a).abs() / a) < 0.3 {
        return gammainc_asymp_f64(a, x, true);
    }
    gammainc_pair_f64(a, x).0
}

/// Computes the regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)` in double precision.
#[inline]
pub fn gammaincc_f64(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 1.0;
    }
    if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1.0 };
    }
    if x.is_infinite() {
        return 0.0;
    }
    if a >= 20.0 && ((x - a).abs() / a) < 0.3 {
        return gammainc_asymp_f64(a, x, false);
    }
    gammainc_pair_f64(a, x).1
}

/// Computes the Hurwitz zeta function `zeta(x, q) = sum_{k=0..inf} (k + q)^(-x)` in double precision,
/// matching PyTorch `torch/headeronly/native/Math.h` domain semantics.
#[inline]
pub fn zeta_f64(x: f64, q: f64) -> f64 {
    if x.is_nan() || q.is_nan() || x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return f64::INFINITY;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        if x != x.floor() {
            return f64::NAN;
        }
        let m_f = (-q).ceil();
        let is_odd = x < (1u64 << 53) as f64 && ((x as u64) & 1) != 0;
        let sign = if is_odd { -1.0 } else { 1.0 };
        let r = q + m_f;
        if is_odd && r == 0.5 {
            return zeta_pos_f64(x, 1.0 - q);
        }
        let shifted = if m_f <= 64.0 {
            let m = m_f as usize;
            let mut acc = 0.0;
            for k in 0..m {
                let base = -(q + k as f64);
                acc += sign * base.powf(-x);
            }
            acc
        } else {
            sign * (zeta_pos_f64(x, 1.0 - r) - zeta_pos_f64(x, 1.0 - q))
        };
        let tail = zeta_pos_f64(x, r);
        if shifted.is_infinite()
            && tail.is_infinite()
            && shifted.is_sign_positive() != tail.is_sign_positive()
        {
            return if r < 0.5 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        return shifted + tail;
    }
    if q.is_infinite() {
        return 0.0;
    }
    if x.is_infinite() {
        return if q < 1.0 {
            f64::INFINITY
        } else if q == 1.0 {
            1.0
        } else {
            0.0
        };
    }
    zeta_pos_f64(x, q)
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
fn ortho_poly_i64_f64(kind: OrthoPolyKind, x: f64, n: i64, deriv: bool, hermite_limit: i64) -> f64 {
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

/// Applies a [`SpecialUnaryOp`] to a double-precision scalar.
#[inline]
pub fn apply_special_unary_f64(op: SpecialUnaryOp, x: f64) -> f64 {
    match op {
        SpecialUnaryOp::Entr => entr_f64(x),
        SpecialUnaryOp::Expit => expit_f64(x),
        SpecialUnaryOp::Exp2 => x.exp2(),
        SpecialUnaryOp::Erfcx => erfcx_f64(x),
        SpecialUnaryOp::Ndtr => ndtr_f64(x),
        SpecialUnaryOp::LogNdtr => log_ndtr_f64(x),
        SpecialUnaryOp::Sinc => sinc_f64(x),
        SpecialUnaryOp::I0 => i0_f64(x),
        SpecialUnaryOp::I0e => i0e_f64(x),
        SpecialUnaryOp::I1 => i1_f64(x),
        SpecialUnaryOp::I1e => i1e_f64(x),
        SpecialUnaryOp::BesselJ0 => bessel_j0_f64(x),
        SpecialUnaryOp::BesselJ1 => bessel_j1_f64(x),
        SpecialUnaryOp::BesselY0 => bessel_y0_f64(x),
        SpecialUnaryOp::BesselY1 => bessel_y1_f64(x),
    }
}

/// Applies a [`SpecialBinaryOp`] to a pair of double-precision scalars.
#[inline]
pub fn apply_special_binary_f64(op: SpecialBinaryOp, a: f64, b: f64) -> f64 {
    match op {
        SpecialBinaryOp::Xlogy => xlogy_f64(a, b),
        SpecialBinaryOp::Xlog1py => xlog1py_f64(a, b),
        SpecialBinaryOp::Gammainc => gammainc_f64(a, b),
        SpecialBinaryOp::Gammaincc => gammaincc_f64(a, b),
        SpecialBinaryOp::Zeta => zeta_f64(a, b),
    }
}

// ============================================================================
// Parameter & Dtype Validators (Shared Across CPU / iGPU / Meta Dispatchers)
// ============================================================================

/// Validates optional `eps` parameter for `logit` (must lie in `[0.0, 0.5]`).
#[inline]
pub(crate) fn validate_logit_eps(eps: Option<f64>) -> FireResult<()> {
    if let Some(e) = eps {
        if e.is_nan() || !(0.0..=0.5).contains(&e) {
            return Err(FireError::InvalidArgument(format!(
                "special_logit: eps must be in [0.0, 0.5], got {e}"
            )));
        }
    }
    Ok(())
}

/// Validates dimension parameter `p >= 1` for `multigammaln`.
#[inline]
pub(crate) fn validate_multigammaln_p(p: usize) -> FireResult<()> {
    if p < 1 {
        return Err(FireError::InvalidArgument(
            "special_multigammaln: dimension p must be >= 1".into(),
        ));
    }
    Ok(())
}

/// Validates integer degree dtype (`I32`, `I64`, `I8`, `U8`) for orthogonal polynomial kernels.
#[inline]
pub(crate) fn ensure_ortho_degree_dtype(dtype: DType) -> FireResult<()> {
    match dtype {
        DType::I32 | DType::I64 | DType::I8 | DType::U8 => Ok(()),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: degree tensor n must have integer dtype (I32/I64/I8/U8), got {other}"
        ))),
    }
}

/// Reads an integer element (`I32`, `I64`, `I8`, `U8`) at `elem_idx` as `i64` with bounds checks.
#[inline]
fn read_int_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} overflows byte offset in special_ortho_poly"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} overflows byte end in special_ortho_poly"
        ))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Integer element index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::I32 => Ok(i64::from(i32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ])),
        DType::I8 => Ok(i64::from(bytes[start] as i8)),
        DType::U8 => Ok(i64::from(bytes[start])),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: unsupported integer dtype {other}"
        ))),
    }
}

// ============================================================================
// CPU Tensor Kernels
// ============================================================================

/// Shared unary elementwise runner evaluating `f` in `f64` precision across all floating dtypes.
fn map_unary_f64<F>(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    op_name: &str,
    f: F,
) -> FireResult<PooledCpuBuffer>
where
    F: Fn(f64) -> f64,
{
    ensure_float_dtype(x.dtype, op_name)?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op_name}: output byte size overflows usize"))
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && is_aligned_4(src_buf) {
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "{op_name}: contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = f(f64::from(v)) as f32;
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "{op_name}: strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = f(f64::from(v)) as f32;
            }
        }
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let contiguous = x.is_contiguous();
    for flat in 0..numel {
        let idx = if contiguous {
            x.offset
                .checked_add(flat)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_f64_at(src_bytes, x.dtype, idx)?;
        write_f64_at(dst_bytes, x.dtype, flat, f(v))?;
    }
    Ok(out)
}

/// Runs a [`SpecialUnaryOp`] on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_unary(
    pool: &Arc<CpuSlabPool>,
    op: SpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    map_unary_f64(pool, x, "special_unary", |v| apply_special_unary_f64(op, v))
}

/// Runs `logit(x, eps)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_logit(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    eps: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    validate_logit_eps(eps)?;
    map_unary_f64(pool, x, "special_logit", |v| logit_f64(v, eps))
}

/// Runs `polygamma(n, x)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_polygamma(
    pool: &Arc<CpuSlabPool>,
    n: usize,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    map_unary_f64(pool, x, "special_polygamma", |v| polygamma_f64(n, v))
}

/// Runs `multigammaln(x, p)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_multigammaln(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    p: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_multigammaln_p(p)?;
    map_unary_f64(pool, x, "special_multigammaln", |v| multigammaln_f64(v, p))
}

/// Runs a broadcasted [`SpecialBinaryOp`] on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_binary(
    pool: &Arc<CpuSlabPool>,
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "special_binary: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "special_binary")?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel.checked_mul(a.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("special_binary: output byte size overflows usize".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();
        if dense_same_shape {
            let a_end = a.offset.checked_add(numel).ok_or_else(|| {
                FireError::OutOfBounds("special_binary: LHS offset overflow".into())
            })?;
            let b_end = b.offset.checked_add(numel).ok_or_else(|| {
                FireError::OutOfBounds("special_binary: RHS offset overflow".into())
            })?;
            if a_end > a_s.len() || b_end > b_s.len() {
                return Err(FireError::OutOfBounds(
                    "special_binary: contiguous view exceeds storage length".into(),
                ));
            }
            for ((o, &av), &bv) in dst
                .iter_mut()
                .zip(&a_s[a.offset..a_end])
                .zip(&b_s[b.offset..b_end])
            {
                *o = apply_special_binary_f64(op, f64::from(av), f64::from(bv)) as f32;
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
                let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
                let av = *a_s.get(ia).ok_or_else(|| {
                    FireError::OutOfBounds(format!("special_binary: LHS index {ia} out of bounds"))
                })?;
                let bv = *b_s.get(ib).ok_or_else(|| {
                    FireError::OutOfBounds(format!("special_binary: RHS index {ib} out of bounds"))
                })?;
                *o = apply_special_binary_f64(op, f64::from(av), f64::from(bv)) as f32;
            }
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_f64_at(a_bytes, a.dtype, ia)?;
        let bv = read_f64_at(b_bytes, b.dtype, ib)?;
        write_f64_at(
            dst_bytes,
            a.dtype,
            flat,
            apply_special_binary_f64(op, av, bv),
        )?;
    }
    Ok(out)
}

/// Runs a broadcasted orthogonal polynomial evaluation (`deriv = false`) or exact division-free
/// derivative (`deriv = true`) on CPU, returning `0.0` elementwise for `n < 0` per PyTorch.
pub(crate) fn run_special_ortho_poly(
    pool: &Arc<CpuSlabPool>,
    kind: OrthoPolyKind,
    x: TensorView<'_>,
    n_view: TensorView<'_>,
    out_shape: &Shape,
    deriv: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "special_ortho_poly")?;
    ensure_ortho_degree_dtype(n_view.dtype)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&n_view)?;
    let x_strides = x.strides.expand(x.shape, out_shape)?;
    let n_strides = n_view.strides.expand(n_view.shape, out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("special_ortho_poly: output byte size overflows usize".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let n_bytes = n_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let hermite_limit: i64 = if x.dtype == DType::F64 { 512 } else { 128 };
    for flat in 0..numel {
        let ix = x_strides.offset_for_flat(out_shape, x.offset, flat);
        let in_idx = n_strides.offset_for_flat(out_shape, n_view.offset, flat);
        let nv = read_int_at(n_bytes, n_view.dtype, in_idx)?;
        let res = if nv < 0 {
            0.0
        } else {
            let xv = read_f64_at(x_bytes, x.dtype, ix)?;
            ortho_poly_i64_f64(kind, xv, nv, deriv, hermite_limit)
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}
