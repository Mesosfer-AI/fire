use std::f64::consts::{FRAC_PI_4, PI};
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{FireResult, Shape};

use crate::cpu::special_ops::{i0_f64, i1_f64};
use crate::cpu::{ensure_float_dtype, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_dropin::{DropinChebKind, DropinSpecialUnaryOp};
use crate::TensorView;

use super::super::{
    checked_out_bytes, ensure_chebyshev_degree_dtype, read_i128_any, view_elem_offset,
};

const EULER_GAMMA: f64 = std::f64::consts::EULER_GAMMA;
const AIRY_C1: f64 = 0.355_028_053_887_817_2;
const AIRY_C2: f64 = 0.258_819_403_792_806_8;
const SQRT_PI: f64 = 1.772_453_850_905_516;

/// Exact double-precision `K_0(x)` for `0 < x <= 2.0` via Maclaurin-harmonic series.
#[inline]
fn k0_small_f64(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut term = 1.0;
    let mut h_k = 0.0;
    let mut sum = 0.0;
    for k in 1..=30usize {
        let kf = k as f64;
        term *= t / (kf * kf);
        h_k += 1.0 / kf;
        let contrib = h_k * term;
        let next = sum + contrib;
        if next == sum {
            break;
        }
        sum = next;
    }
    -((0.5 * x).ln() + EULER_GAMMA) * i0_f64(x) + sum
}

/// Exact double-precision `K_1(x)` for `0 < x <= 2.0` via Maclaurin-harmonic series.
#[inline]
fn k1_small_f64(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut term = 1.0;
    let mut h_k = 0.0;
    let mut sum = 1.0; // k = 0: (H_0 + H_1) * 1 / (0! 1!) = 1.0
    for k in 1..=30usize {
        let kf = k as f64;
        h_k += 1.0 / kf;
        let h_kp1 = h_k + 1.0 / (kf + 1.0);
        term *= t / (kf * (kf + 1.0));
        let contrib = (h_k + h_kp1) * term;
        let next = sum + contrib;
        if next == sum {
            break;
        }
        sum = next;
    }
    (1.0 / x) + ((0.5 * x).ln() + EULER_GAMMA) * i1_f64(x) - 0.25 * x * sum
}

/// Exact double-precision `e^x * K_0(x)` for `x >= 2.0` via exponentially convergent
/// trapezoidal quadrature of the Gaussian-damped integral representation (`< 1e-15` rel error).
#[inline]
fn k0e_large_f64(x: f64) -> f64 {
    const H: f64 = 0.25;
    let mut sum = 0.5f64;
    for k in 1..=26usize {
        let u = (k as f64) * H;
        let u2 = u * u;
        let w = (-u2).exp();
        sum += w / (1.0 + (0.5 * u2) / x).sqrt();
    }
    (2.0f64.sqrt() / x.sqrt()) * H * sum
}

/// Exact double-precision `e^x * K_1(x)` for `x >= 2.0` via exponentially convergent
/// trapezoidal quadrature of the Gaussian-damped integral representation (`< 1e-15` rel error).
#[inline]
fn k1e_large_f64(x: f64) -> f64 {
    const H: f64 = 0.25;
    let mut sum = 0.5f64;
    for k in 1..=26usize {
        let u = (k as f64) * H;
        let u2 = u * u;
        let w = (-u2).exp();
        sum += w * (1.0 + u2 / x) / (1.0 + (0.5 * u2) / x).sqrt();
    }
    (2.0f64.sqrt() / x.sqrt()) * H * sum
}

/// Modified Bessel function of the second kind, order 0: `K_0(x)`.
#[inline]
pub fn modified_bessel_k0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        k0_small_f64(x)
    } else if x > 745.0 {
        0.0
    } else {
        (-x).exp() * k0e_large_f64(x)
    }
}

/// Modified Bessel function of the second kind, order 1: `K_1(x)`.
#[inline]
pub fn modified_bessel_k1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        k1_small_f64(x)
    } else if x > 745.0 {
        0.0
    } else {
        (-x).exp() * k1e_large_f64(x)
    }
}

/// Exponentially scaled modified Bessel function of the second kind, order 0: `e^x K_0(x)`.
#[inline]
pub fn scaled_modified_bessel_k0_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        x.exp() * k0_small_f64(x)
    } else {
        k0e_large_f64(x)
    }
}

/// Exponentially scaled modified Bessel function of the second kind, order 1: `e^x K_1(x)`.
#[inline]
pub fn scaled_modified_bessel_k1_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        x.exp() * k1_small_f64(x)
    } else {
        k1e_large_f64(x)
    }
}

/// Spherical Bessel function of the first kind, order 0: `j_0(x) = sin(x) / x` (`j_0(0) = 1`).
#[inline]
pub fn spherical_bessel_j0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    if ax < 1.0e-4 {
        let x2 = x * x;
        1.0 - x2 / 6.0 + (x2 * x2) / 120.0
    } else {
        x.sin() / x
    }
}

/// Airy function of the first kind `Ai(x)` accurate to `< 1e-10` across all `f64`.
#[inline]
pub fn airy_ai_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x >= 2.0 {
        // Exact all-positive integral from Ai(x) = (1/pi)*sqrt(x/3)*K_{1/3}(zeta), zero cancellation.
        let sqrt_x = x.sqrt();
        let zeta = (2.0 / 3.0) * x * sqrt_x;
        if zeta > 745.0 {
            return 0.0;
        }
        const H: f64 = 0.25;
        let inv_sqrt_2z = 1.0 / (2.0 * zeta).sqrt();
        let mut sum = 0.5f64;
        for k in 1..=26usize {
            let u = (k as f64) * H;
            let u2 = u * u;
            let s = u * inv_sqrt_2z;
            let root = (1.0 + s * s).sqrt();
            let r = (s + root).cbrt();
            let r2 = r * r;
            let cosh_23 = 0.5 * (r2 + 1.0 / r2);
            sum += (-u2).exp() * cosh_23 / root;
        }
        return ((-zeta).exp() / (PI * sqrt_x.sqrt())) * H * sum;
    }
    if x >= -6.8 {
        // Exact Maclaurin series Ai(x) = c1 * f(x) - c2 * g(x) (safe in f64 on [-6.8, 2.0)).
        let x3 = x * x * x;
        let mut f_term = 1.0;
        let mut g_term = x;
        let mut sum = AIRY_C1 * f_term - AIRY_C2 * g_term;
        for k in 1..=80usize {
            let k3 = (3 * k) as f64;
            f_term *= x3 / ((k3 - 1.0) * k3);
            g_term *= x3 / (k3 * (k3 + 1.0));
            let delta = AIRY_C1 * f_term - AIRY_C2 * g_term;
            let next = sum + delta;
            if next == sum && f_term.abs() < 1e-18 && g_term.abs() < 1e-18 {
                break;
            }
            sum = next;
        }
        return sum;
    }
    // Oscillatory asymptotic expansion for x < -5.5 (DLMF 9.7.9).
    let z = -x;
    let sqrt_z = z.sqrt();
    let zeta = (2.0 / 3.0) * z * sqrt_z;
    let inv_zeta = 1.0 / zeta;
    let mut p_sum = 1.0f64;
    let mut q_sum = 0.0f64;
    let mut term = 1.0f64;
    let mut prev_abs = f64::INFINITY;
    for k in 1..=40usize {
        let kf = k as f64;
        let next_term = term * ((6.0 * kf - 5.0) * (6.0 * kf - 1.0)) / (72.0 * kf) * inv_zeta;
        let abs_nt = next_term.abs();
        if abs_nt > prev_abs {
            break;
        }
        prev_abs = abs_nt;
        term = next_term;
        let m = k / 2;
        let sign = if (m & 1) == 0 { 1.0 } else { -1.0 };
        if (k & 1) == 0 {
            p_sum += sign * term;
        } else {
            q_sum += sign * term;
        }
        if abs_nt <= 1e-16 {
            break;
        }
    }
    let phase = zeta + FRAC_PI_4;
    (phase.sin() * p_sum - phase.cos() * q_sum) / (SQRT_PI * sqrt_z.sqrt())
}

/// Derivative of the Airy function of the first kind `Ai'(x)` accurate to `< 2e-12` across `f64`.
#[inline]
pub fn airy_ai_prime_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x >= 2.0 {
        // Exact all-positive integral from Ai'(x) = -(x / (pi * sqrt(3))) * K_{2/3}(zeta).
        let sqrt_x = x.sqrt();
        let zeta = (2.0 / 3.0) * x * sqrt_x;
        if zeta > 745.0 {
            return 0.0;
        }
        const H: f64 = 0.25;
        let inv_sqrt_2z = 1.0 / (2.0 * zeta).sqrt();
        let mut sum = 0.5f64;
        for k in 1..=26usize {
            let u = (k as f64) * H;
            let u2 = u * u;
            let s = u * inv_sqrt_2z;
            let root = (1.0 + s * s).sqrt();
            let r = (s + root).cbrt();
            let r2 = r * r;
            let r4 = r2 * r2;
            let cosh_43 = 0.5 * (r4 + 1.0 / r4);
            sum += (-u2).exp() * cosh_43 / root;
        }
        return -(sqrt_x.sqrt() * (-zeta).exp() / PI) * H * sum;
    }
    if x >= -6.8 {
        // Term-by-term derivative of the Maclaurin series Ai'(x) = c1 * f'(x) - c2 * g'(x).
        let x3 = x * x * x;
        let mut fp_term = 0.5 * x * x;
        let mut gp_term = 1.0;
        let mut sum = AIRY_C1 * fp_term - AIRY_C2 * gp_term;
        for k in 1..=90usize {
            let k3 = (3 * k) as f64;
            fp_term *= x3 / (k3 * (k3 + 2.0));
            gp_term *= x3 / ((k3 - 2.0) * k3);
            let delta = AIRY_C1 * fp_term - AIRY_C2 * gp_term;
            let next = sum + delta;
            if next == sum && fp_term.abs() < 1e-18 && gp_term.abs() < 1e-18 {
                break;
            }
            sum = next;
        }
        return sum;
    }
    // Oscillatory asymptotic expansion for x < -6.8 (DLMF 9.7.10).
    let z = -x;
    let sqrt_z = z.sqrt();
    let zeta = (2.0 / 3.0) * z * sqrt_z;
    let inv_zeta = 1.0 / zeta;
    let mut p_sum = 1.0f64;
    let mut q_sum = 0.0f64;
    let mut u_term = 1.0f64;
    let mut prev_abs = f64::INFINITY;
    for k in 1..=50usize {
        let kf = k as f64;
        let u_next = u_term * ((6.0 * kf - 5.0) * (6.0 * kf - 1.0)) / (72.0 * kf) * inv_zeta;
        let v_term = -((6.0 * kf + 1.0) / (6.0 * kf - 1.0)) * u_next;
        let abs_vt = v_term.abs();
        if abs_vt > prev_abs {
            break;
        }
        prev_abs = abs_vt;
        u_term = u_next;
        let m = k / 2;
        let sign = if (m & 1) == 0 { 1.0 } else { -1.0 };
        if (k & 1) == 0 {
            p_sum += sign * v_term;
        } else {
            q_sum += sign * v_term;
        }
        if abs_vt <= 1e-16 {
            break;
        }
    }
    let phase = zeta + FRAC_PI_4;
    -(sqrt_z.sqrt() / SQRT_PI) * (phase.cos() * p_sum + phase.sin() * q_sum)
}

/// Applies a [`DropinSpecialUnaryOp`] to a double-precision scalar.
#[inline]
pub fn apply_dropin_special_unary_f64(op: DropinSpecialUnaryOp, x: f64) -> f64 {
    match op {
        DropinSpecialUnaryOp::ModifiedBesselI0 => i0_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselI1 => i1_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselK0 => modified_bessel_k0_f64(x),
        DropinSpecialUnaryOp::ModifiedBesselK1 => modified_bessel_k1_f64(x),
        DropinSpecialUnaryOp::ScaledModifiedBesselK0 => scaled_modified_bessel_k0_f64(x),
        DropinSpecialUnaryOp::ScaledModifiedBesselK1 => scaled_modified_bessel_k1_f64(x),
        DropinSpecialUnaryOp::SphericalBesselJ0 => spherical_bessel_j0_f64(x),
        DropinSpecialUnaryOp::AiryAi => airy_ai_f64(x),
        DropinSpecialUnaryOp::AiryAiPrime => airy_ai_prime_f64(x),
    }
}

/// Evaluates [`DropinSpecialUnaryOp`] elementwise on CPU across all floating-point dtypes.
pub fn run_dropin_special_unary(
    pool: &Arc<CpuSlabPool>,
    op: DropinSpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "dropin_special_unary")?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "dropin_special_unary")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let idx = view_elem_offset(&x, flat);
        let v = read_f64_at(src_bytes, x.dtype, idx)?;
        write_f64_at(
            dst_bytes,
            x.dtype,
            flat,
            apply_dropin_special_unary_f64(op, v),
        )?;
    }
    Ok(out)
}

/// Evaluates a Chebyshev polynomial family (`V`, `W`, `ShiftedT`, `ShiftedU`, `ShiftedV`,
/// `ShiftedW`) in double precision (`n < 0 => 0.0`).
pub fn eval_dropin_chebyshev_f64(kind: DropinChebKind, x: f64, n: i64) -> f64 {
    if n < 0 {
        return 0.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if n == 0 {
        return 1.0;
    }

    let u = match kind {
        DropinChebKind::V | DropinChebKind::W => x,
        DropinChebKind::ShiftedT
        | DropinChebKind::ShiftedU
        | DropinChebKind::ShiftedV
        | DropinChebKind::ShiftedW => 2.0 * x - 1.0,
    };

    if u.is_infinite() {
        return if u > 0.0 || (n & 1) == 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }

    let nf = n as f64;
    let odd_neg = if (n & 1) == 0 { 1.0 } else { -1.0 };

    // Fast analytic closed form for large degrees n > 256.
    if n > 256 {
        let au = u.abs();
        match kind {
            DropinChebKind::ShiftedT => {
                if au <= 1.0 {
                    return (nf * u.acos()).cos();
                }
                let arg = nf * au.acosh();
                let mag = if arg > 709.0 {
                    f64::INFINITY
                } else {
                    arg.cosh()
                };
                return if u > 0.0 { mag } else { odd_neg * mag };
            }
            DropinChebKind::ShiftedU => {
                if au < 1.0 {
                    let theta = u.acos();
                    let s = theta.sin();
                    if s.abs() > 1.0e-7 {
                        return ((nf + 1.0) * theta).sin() / s;
                    }
                    return if u >= 0.0 {
                        nf + 1.0
                    } else {
                        odd_neg * (nf + 1.0)
                    };
                }
                if au == 1.0 {
                    return if u > 0.0 {
                        nf + 1.0
                    } else {
                        odd_neg * (nf + 1.0)
                    };
                }
                let t = au.acosh();
                let arg = (nf + 1.0) * t;
                let mag = if arg > 709.0 {
                    f64::INFINITY
                } else {
                    arg.sinh() / t.sinh()
                };
                return if u > 0.0 { mag } else { odd_neg * mag };
            }
            DropinChebKind::V | DropinChebKind::ShiftedV => {
                if u == 1.0 {
                    return 1.0;
                }
                if u == -1.0 {
                    return odd_neg * (2.0 * nf + 1.0);
                }
                if au < 1.0 {
                    let theta = u.acos();
                    let c = (0.5 * theta).cos();
                    if c.abs() > 1.0e-7 {
                        return ((nf + 0.5) * theta).cos() / c;
                    }
                    return odd_neg * (2.0 * nf + 1.0);
                }
                let t = au.acosh();
                let arg = (nf + 0.5) * t;
                if arg > 709.0 {
                    return if u > 0.0 {
                        f64::INFINITY
                    } else {
                        odd_neg * f64::INFINITY
                    };
                }
                return if u > 0.0 {
                    arg.cosh() / (0.5 * t).cosh()
                } else {
                    odd_neg * arg.sinh() / (0.5 * t).sinh()
                };
            }
            DropinChebKind::W | DropinChebKind::ShiftedW => {
                if u == 1.0 {
                    return 2.0 * nf + 1.0;
                }
                if u == -1.0 {
                    return odd_neg;
                }
                if au < 1.0 {
                    let theta = u.acos();
                    let s = (0.5 * theta).sin();
                    if s.abs() > 1.0e-7 {
                        return ((nf + 0.5) * theta).sin() / s;
                    }
                    return 2.0 * nf + 1.0;
                }
                let t = au.acosh();
                let arg = (nf + 0.5) * t;
                if arg > 709.0 {
                    return if u > 0.0 {
                        f64::INFINITY
                    } else {
                        odd_neg * f64::INFINITY
                    };
                }
                return if u > 0.0 {
                    arg.sinh() / (0.5 * t).sinh()
                } else {
                    odd_neg * arg.cosh() / (0.5 * t).cosh()
                };
            }
        }
    }

    let mut prev2 = 1.0f64;
    let mut prev1 = match kind {
        DropinChebKind::ShiftedT => u,
        DropinChebKind::ShiftedU => 2.0 * u,
        DropinChebKind::V | DropinChebKind::ShiftedV => 2.0 * u - 1.0,
        DropinChebKind::W | DropinChebKind::ShiftedW => 2.0 * u + 1.0,
    };
    if n == 1 {
        return prev1;
    }
    let two_u = 2.0 * u;
    for _ in 2..=(n as usize) {
        let curr = two_u * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    prev1
}

/// Evaluates broadcasted Chebyshev polynomial families (`V`, `W`, `ShiftedT`/`U`/`V`/`W`) on CPU.
pub fn run_dropin_chebyshev(
    pool: &Arc<CpuSlabPool>,
    kind: DropinChebKind,
    x: TensorView<'_>,
    n: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "dropin_chebyshev")?;
    ensure_chebyshev_degree_dtype(n.dtype)?;
    let x_strides = x.strides.expand(x.shape, out_shape)?;
    let n_strides = n.strides.expand(n.shape, out_shape)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&n)?;
    let numel = out_shape.checked_numel()?;
    let mut out = pool.alloc_zeroed(checked_out_bytes(numel, x.dtype, "dropin_chebyshev")?)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let n_bytes = n_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let dense =
        x.shape == out_shape && n.shape == out_shape && x.is_contiguous() && n.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x_strides.offset_for_flat(out_shape, x.offset, flat)
        };
        let in_idx = if dense {
            n.offset + flat
        } else {
            n_strides.offset_for_flat(out_shape, n.offset, flat)
        };
        let res = if n.dtype.is_floating_point() {
            let nf = read_f64_at(n_bytes, n.dtype, in_idx)?;
            if nf.is_nan() || nf.is_infinite() {
                f64::NAN
            } else if nf < 0.0 {
                0.0
            } else {
                let xv = read_f64_at(x_bytes, x.dtype, ix)?;
                eval_dropin_chebyshev_f64(kind, xv, nf as i64)
            }
        } else {
            let nv = read_i128_any(n_bytes, n.dtype, in_idx, "dropin_chebyshev")?;
            if nv < 0 {
                0.0
            } else {
                let xv = read_f64_at(x_bytes, x.dtype, ix)?;
                let n_clamped = nv.min(i128::from(i64::MAX)) as i64;
                eval_dropin_chebyshev_f64(kind, xv, n_clamped)
            }
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}
