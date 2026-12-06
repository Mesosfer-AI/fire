//! Wave 10 Group 19 OpenCL 1.2/3.0 zero-fallback iGPU kernels for `fire.special`.
//!
//! All kernels target strict portable OpenCL C 1.2/3.0 (strictly `float` compute with
//! zero `double` / `cl_khr_fp64` and zero `cl_khr_fp16`), use 64-bit `ulong` element
//! indexing, and execute natively on `Device::Igpu` for `F32`, `F16`, and `BF16` with
//! `cpu_fallback_ops == 0`.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::special_ops::{
    ensure_ortho_degree_dtype, validate_logit_eps, validate_multigammaln_p,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, pack_u32_6, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds,
    IgpuContext,
};
use crate::{OrthoPolyKind, SpecialBinaryOp, SpecialUnaryOp, TensorView};

// ============================================================================
// OpenCL C 1.2 / 3.0 Shared Special Math Headers (Strictly `float`, Zero Recursion)
// ============================================================================

macro_rules! special_gamma_zeta_header_str {
    () => {
        r#"
#define FIRE_PI 3.1415926535897932f
#define FIRE_HALF_LN_2PI 0.9189385332046727f
#define FIRE_LN_PI 1.1447298858494002f
#define FIRE_EULER_GAMMA 0.5772156649015329f
#define FIRE_FRAC_1_SQRT_2 0.7071067811865475f
#define FIRE_FRAC_1_SQRT_PI 0.5641895835477563f
#define FIRE_LN_2 0.6931471805599453f

static inline float fire_stirling_corr_f(float x) {
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    return inv * (0.08333333333333333f + inv2 * (-0.002777777777777778f + inv2 * (0.0007936507936507937f - inv2 * 0.0005952380952380953f)));
}

static inline float fire_lgamma_pos_f(float x) {
    if (x == 1.0f || x == 2.0f) return 0.0f;
    float shift = 0.0f;
    if (x < 0.5f) {
        shift = -log(x);
        x += 1.0f;
    }
    if (x >= 12.0f) {
        return shift + (x - 0.5f) * log(x) - x + FIRE_HALF_LN_2PI + fire_stirling_corr_f(x);
    }
    float z = x - 1.0f;
    float s = 0.9999999999998099f
        + 676.5203681218851f / (z + 1.0f)
        - 1259.1392167224028f / (z + 2.0f)
        + 771.3234287776531f / (z + 3.0f)
        - 176.6150291621406f / (z + 4.0f)
        + 12.507343278686905f / (z + 5.0f)
        - 0.13857109526572012f / (z + 6.0f)
        + 9.984369578019572e-6f / (z + 7.0f)
        + 1.5056327351493116e-7f / (z + 8.0f);
    float t = z + 7.5f;
    return shift + FIRE_HALF_LN_2PI + (z + 0.5f) * log(t) - t + log(s);
}

static inline float fire_lgamma_f(float x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return INFINITY;
    if (x > 0.0f) return fire_lgamma_pos_f(x);
    float fl = floor(x);
    if (x == fl) return INFINITY;
    float r = x - fl;
    float r_sym = (r > 0.5f) ? (1.0f - r) : r;
    float s = sin(FIRE_PI * r_sym);
    if (s == 0.0f) return INFINITY;
    return FIRE_LN_PI - log(s) - fire_lgamma_pos_f(1.0f - x);
}

static inline float fire_zeta_pos_f(float x, float q) {
    const float b2k[7] = {
        0.16666666666666666f,
        -0.03333333333333333f,
        0.023809523809523808f,
        -0.03333333333333333f,
        0.07575757575757576f,
        -0.2531135531135531f,
        1.1666666666666667f
    };
    if (x > 40.0f) {
        float total = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float a = q + (float)k;
            float term = pow(a, -x);
            total += term;
            float tail = pow(a + 1.0f, 1.0f - x) / (x - 1.0f);
            if (total > 0.0f && tail <= total * 1.0e-8f) {
                return total;
            }
        }
    }
    float target = fmax(8.0f, 2.0f + 0.5f * x);
    float total = 0.0f;
    float a = q;
    int steps = 0;
    while (a < target && steps < 256) {
        total += pow(a, -x);
        a += 1.0f;
        steps += 1;
        float tail = pow(a, 1.0f - x) / (x - 1.0f);
        if (total > 0.0f && tail <= total * 1.0e-8f) {
            return total;
        }
    }
    float inv_a = 1.0f / a;
    float inv_a2 = inv_a * inv_a;
    float a_neg_x = pow(a, -x);
    float res = total + a_neg_x * a / (x - 1.0f) + 0.5f * a_neg_x;
    float t = a_neg_x * inv_a * x * 0.5f;
    float prev_abs = INFINITY;
    for (int idx = 0; idx < 7; ++idx) {
        float j = (float)(idx + 1);
        float contrib = b2k[idx] * t;
        float abs_c = fabs(contrib);
        if (abs_c > prev_abs) break;
        res += contrib;
        prev_abs = abs_c;
        if (abs_c <= fabs(res) * 1.0e-7f) break;
        float two_j = 2.0f * j;
        t *= (x + two_j - 1.0f) * (x + two_j) / ((two_j + 1.0f) * (two_j + 2.0f)) * inv_a2;
    }
    return res;
}

static inline float fire_scaled_zeta_pos_f(float s, float q) {
    const float b2k[7] = {
        0.16666666666666666f,
        -0.03333333333333333f,
        0.023809523809523808f,
        -0.03333333333333333f,
        0.07575757575757576f,
        -0.2531135531135531f,
        1.1666666666666667f
    };
    float target = fmax(8.0f, 2.0f + 0.5f * s);
    float total = 0.0f;
    float a = q;
    int steps = 0;
    while (a < target && steps < 256) {
        total += pow(q / a, s);
        a += 1.0f;
        steps += 1;
        float tail = pow(q / a, s) * a / (s - 1.0f);
        if (total > 0.0f && tail <= total * 1.0e-8f) {
            return total;
        }
    }
    float inv_a = 1.0f / a;
    float inv_a2 = inv_a * inv_a;
    float scaled_a = pow(q / a, s);
    float res = total + scaled_a * a / (s - 1.0f) + 0.5f * scaled_a;
    float t = scaled_a * inv_a * s * 0.5f;
    float prev_abs = INFINITY;
    for (int idx = 0; idx < 7; ++idx) {
        float j = (float)(idx + 1);
        float contrib = b2k[idx] * t;
        float abs_c = fabs(contrib);
        if (abs_c > prev_abs) break;
        res += contrib;
        prev_abs = abs_c;
        if (abs_c <= fabs(res) * 1.0e-7f) break;
        float two_j = 2.0f * j;
        t *= (s + two_j - 1.0f) * (s + two_j) / ((two_j + 1.0f) * (two_j + 2.0f)) * inv_a2;
    }
    return res;
}
"#
    };
}

// ============================================================================
// 1. Special Unary Kernel (15 ops)
// ============================================================================

const SPECIAL_UNARY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define FIRE_PI 3.1415926535897932f
#define FIRE_EULER_GAMMA 0.5772156649015329f
#define FIRE_FRAC_1_SQRT_2 0.7071067811865475f
#define FIRE_FRAC_1_SQRT_PI 0.5641895835477563f
#define FIRE_LN_2 0.6931471805599453f

static inline float fire_erfcx_nonneg_f(float x) {
    if (x == 0.0f) return 1.0f;
    if (isinf(x)) return 0.0f;
    if (x < 2.0f) {
        return exp(x * x) * erfc(x);
    }
    if (x >= 1.0e4f) {
        return FIRE_FRAC_1_SQRT_PI / x;
    }
    int n = (int)(60.0f / (x * x)) + 10;
    if (n < 10) n = 10;
    if (n > 36) n = 36;
    float v = x;
    for (int k = n; k >= 1; --k) {
        v = x + (0.5f * (float)k) / v;
    }
    return FIRE_FRAC_1_SQRT_PI / v;
}

static inline float fire_erfcx_f(float x) {
    if (isnan(x)) return NAN;
    if (x >= 0.0f) return fire_erfcx_nonneg_f(x);
    float ax = -x;
    if (ax > 9.45f) return INFINITY;
    return 2.0f * exp(x * x) - fire_erfcx_nonneg_f(ax);
}

static inline float fire_log_ndtr_f(float x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return (x < 0.0f) ? -INFINITY : 0.0f;
    if (x < -1.0f) {
        return -0.5f * x * x - FIRE_LN_2 + log(fire_erfcx_nonneg_f(-x * FIRE_FRAC_1_SQRT_2));
    } else if (x <= 5.0f) {
        return log(0.5f * erfc(-x * FIRE_FRAC_1_SQRT_2));
    } else {
        return log1p(-0.5f * erfc(x * FIRE_FRAC_1_SQRT_2));
    }
}

static inline float fire_sinc_f(float x) {
    if (isnan(x) || isinf(x)) return NAN;
    float ax = fabs(x);
    if (ax < 1.0e-3f) {
        float px = FIRE_PI * x;
        float px2 = px * px;
        return 1.0f - px2 * (1.0f / 6.0f) + (px2 * px2) * (1.0f / 120.0f);
    }
    return sinpi(x) / (FIRE_PI * x);
}

static inline float fire_i0_series_f(float ax) {
    float t = 0.25f * ax * ax;
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 40; ++k) {
        float kf = (float)k;
        term *= t / (kf * kf);
        float next = sum + term;
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

static inline float fire_i1_series_f(float ax) {
    float t = 0.25f * ax * ax;
    float term = 0.5f * ax;
    float sum = term;
    for (int k = 1; k <= 40; ++k) {
        float kf = (float)k;
        term *= t / (kf * (kf + 1.0f));
        float next = sum + term;
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

static inline float fire_i0e_asymp_f(float ax) {
    float inv_8x = 1.0f / (8.0f * ax);
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 24; ++k) {
        float f = (float)(2 * k - 1);
        float nt = term * (f * f) * inv_8x / (float)k;
        if (nt > term) break;
        sum += nt;
        term = nt;
        if (term <= sum * 1.0e-7f) break;
    }
    return sum / sqrt(2.0f * FIRE_PI * ax);
}

static inline float fire_i1e_asymp_f(float ax) {
    float inv_8x = 1.0f / (8.0f * ax);
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 24; ++k) {
        float f = (float)(2 * k - 1);
        float nt = term * (f * f - 4.0f) * inv_8x / (float)k;
        if (k > 1 && fabs(nt) > fabs(term)) break;
        sum += nt;
        term = nt;
        if (fabs(term) <= fabs(sum) * 1.0e-7f) break;
    }
    return sum / sqrt(2.0f * FIRE_PI * ax);
}

static inline float2 fire_hankel_pq_f(float nu, float x) {
    float mu = 4.0f * nu * nu;
    float inv_8x = 1.0f / (8.0f * x);
    float inv_8x2 = inv_8x * inv_8x;
    float p = 1.0f;
    float q = (mu - 1.0f) * inv_8x;
    float term_p = 1.0f;
    float term_q = q;
    for (int k = 1; k <= 14; ++k) {
        float k2 = (float)(2 * k);
        float a = (float)(4 * k - 3);
        float b = (float)(4 * k - 1);
        float c = (float)(4 * k + 1);
        float f1 = mu - a * a;
        float f2 = mu - b * b;
        float np = -term_p * f1 * f2 * inv_8x2 / ((k2 - 1.0f) * k2);
        if (fabs(np) > fabs(term_p)) break;
        p += np;
        term_p = np;
        float f3 = mu - c * c;
        float nq = -term_q * f2 * f3 * inv_8x2 / (k2 * (k2 + 1.0f));
        if (fabs(nq) <= fabs(term_q)) {
            q += nq;
            term_q = nq;
        }
        if (fabs(term_p) < 1.0e-8f && fabs(term_q) < 1.0e-8f) break;
    }
    return (float2)(p, q);
}

// Evaluates (J0, J1, Y0, Y1) for positive finite x > 0.
static inline float4 fire_bessel_jy_pos_f(float x) {
    if (x < 1.0e-2f) {
        float t = 0.25f * x * x;
        float t2 = t * t;
        float j0 = 1.0f - t + 0.25f * t2;
        float j1 = 0.5f * x * (1.0f - 0.5f * t + (1.0f / 12.0f) * t2);
        float c = log(0.5f * x) + FIRE_EULER_GAMMA;
        float y0 = (2.0f / FIRE_PI) * (c * j0 + t - 0.375f * t2);
        float y1 = (2.0f / FIRE_PI) * (c * j1 - 1.0f / x - 0.25f * x * (1.0f - 1.25f * t + (5.0f / 18.0f) * t2));
        return (float4)(j0, j1, y0, y1);
    }
    if (x <= 12.0f) {
        int m_even = 2 * ((int)x + 10);
        float j_next = 0.0f;
        float j_curr = 1.0e-25f;
        float norm = 0.0f;
        float y0_sum = 0.0f;
        float y1_sum = 0.0f;
        float j1_u = 0.0f;
        for (int k = m_even; k >= 1; --k) {
            if (fabs(j_curr) > 1.0e15f) {
                j_curr *= 1.0e-20f;
                j_next *= 1.0e-20f;
                norm *= 1.0e-20f;
                y0_sum *= 1.0e-20f;
                y1_sum *= 1.0e-20f;
            }
            if ((k & 1) == 0) {
                int m = k >> 1;
                norm += 2.0f * j_curr;
                float sg = ((m & 1) == 0) ? 1.0f : -1.0f;
                y0_sum += (sg / (float)m) * j_curr;
            } else if (k >= 3) {
                int m = (k - 1) >> 1;
                float mf = (float)m;
                float sg = ((m & 1) == 0) ? -1.0f : 1.0f;
                y1_sum += sg * ((2.0f * mf + 1.0f) / (mf * (mf + 1.0f))) * j_curr;
            } else {
                j1_u = j_curr;
            }
            float j_prev = (2.0f * (float)k / x) * j_curr - j_next;
            j_next = j_curr;
            j_curr = j_prev;
        }
        float j0_u = j_curr;
        norm += j0_u;
        float inv_norm = 1.0f / norm;
        float j0 = j0_u * inv_norm;
        float j1 = j1_u * inv_norm;
        float c = log(0.5f * x) + FIRE_EULER_GAMMA;
        float y0 = (2.0f / FIRE_PI) * (c * j0 - 2.0f * y0_sum * inv_norm);
        float y1 = (2.0f / FIRE_PI) * ((c - 1.0f) * j1 - j0 / x + y1_sum * inv_norm);
        return (float4)(j0, j1, y0, y1);
    }
    float scale = sqrt(2.0f / (FIRE_PI * x));
    float cx = cos(x);
    float sx = sin(x);
    float c0 = (cx + sx) * FIRE_FRAC_1_SQRT_2;
    float s0 = (sx - cx) * FIRE_FRAC_1_SQRT_2;
    float2 pq0 = fire_hankel_pq_f(0.0f, x);
    float j0 = scale * (pq0.x * c0 - pq0.y * s0);
    float y0 = scale * (pq0.x * s0 + pq0.y * c0);
    float2 pq1 = fire_hankel_pq_f(1.0f, x);
    float j1 = scale * (pq1.x * s0 + pq1.y * c0);
    float y1 = scale * (-pq1.x * c0 + pq1.y * s0);
    return (float4)(j0, j1, y0, y1);
}

__kernel void special_unary_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res = v;
    switch (op_code) {
        case 0u: // Entr
            if (isnan(v)) res = NAN;
            else if (v > 0.0f) res = isinf(v) ? -INFINITY : (-v * log(v));
            else if (v == 0.0f) res = 0.0f;
            else res = -INFINITY;
            break;
        case 1u: // Expit
            if (isnan(v)) res = NAN;
            else if (v >= 0.0f) res = 1.0f / (1.0f + exp(-v));
            else { float e = exp(v); res = e / (1.0f + e); }
            break;
        case 2u: // Exp2
            res = exp2(v);
            break;
        case 3u: // Erfcx
            res = fire_erfcx_f(v);
            break;
        case 4u: // Ndtr
            res = isnan(v) ? NAN : (0.5f * erfc(-v * FIRE_FRAC_1_SQRT_2));
            break;
        case 5u: // LogNdtr
            res = fire_log_ndtr_f(v);
            break;
        case 6u: // Sinc
            res = fire_sinc_f(v);
            break;
        case 7u: { // I0
            if (isnan(v)) res = NAN;
            else {
                float ax = fabs(v);
                if (isinf(ax)) res = INFINITY;
                else if (ax <= 12.0f) res = fire_i0_series_f(ax);
                else {
                    float sc = fire_i0e_asymp_f(ax);
                    float he = exp(0.5f * ax);
                    res = he * (sc * he);
                }
            }
            break;
        }
        case 8u: { // I0e
            if (isnan(v)) res = NAN;
            else {
                float ax = fabs(v);
                if (isinf(ax)) res = 0.0f;
                else if (ax <= 12.0f) res = exp(-ax) * fire_i0_series_f(ax);
                else res = fire_i0e_asymp_f(ax);
            }
            break;
        }
        case 9u: { // I1
            if (isnan(v)) res = NAN;
            else if (v == 0.0f) res = v;
            else {
                float sg = signbit(v) ? -1.0f : 1.0f;
                float ax = fabs(v);
                if (isinf(ax)) res = sg * INFINITY;
                else if (ax <= 12.0f) res = sg * fire_i1_series_f(ax);
                else {
                    float sc = fire_i1e_asymp_f(ax);
                    float he = exp(0.5f * ax);
                    res = sg * he * (sc * he);
                }
            }
            break;
        }
        case 10u: { // I1e
            if (isnan(v)) res = NAN;
            else if (v == 0.0f) res = v;
            else {
                float sg = signbit(v) ? -1.0f : 1.0f;
                float ax = fabs(v);
                if (isinf(ax)) res = sg * 0.0f;
                else if (ax <= 12.0f) res = sg * exp(-ax) * fire_i1_series_f(ax);
                else res = sg * fire_i1e_asymp_f(ax);
            }
            break;
        }
        case 11u: { // BesselJ0
            if (isnan(v) || isinf(v)) res = NAN;
            else if (v == 0.0f) res = 1.0f;
            else res = fire_bessel_jy_pos_f(fabs(v)).x;
            break;
        }
        case 12u: { // BesselJ1
            if (isnan(v) || isinf(v)) res = NAN;
            else if (v == 0.0f) res = v;
            else {
                float sg = signbit(v) ? -1.0f : 1.0f;
                res = sg * fire_bessel_jy_pos_f(fabs(v)).y;
            }
            break;
        }
        case 13u: { // BesselY0
            if (isnan(v) || isinf(v) || v < 0.0f) res = NAN;
            else if (v == 0.0f) res = -INFINITY;
            else res = fire_bessel_jy_pos_f(v).z;
            break;
        }
        case 14u: { // BesselY1
            if (isnan(v) || isinf(v) || v < 0.0f) res = NAN;
            else if (v == 0.0f) res = -INFINITY;
            else res = fire_bessel_jy_pos_f(v).w;
            break;
        }
        default: break;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

// ============================================================================
// 2. Parameterized Unary Kernels: logit, polygamma, multigammaln
// ============================================================================

const SPECIAL_LOGIT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void special_logit_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint has_eps,
    const float eps,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res;
    if (isnan(v)) {
        res = NAN;
    } else {
        float p = v;
        if (has_eps != 0u) {
            float hi = 1.0f - eps;
            if (p < eps) p = eps;
            else if (p > hi) p = hi;
        }
        if (p < 0.0f || p > 1.0f) {
            res = NAN;
        } else if (p == 0.0f) {
            res = -INFINITY;
        } else if (p == 1.0f) {
            res = INFINITY;
        } else if (p < 0.5f) {
            res = log(p) - log1p(-p);
        } else {
            res = log(p / (1.0f - p));
        }
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

const SPECIAL_POLYGAMMA_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_gamma_zeta_header_str!(),
    r#"
static inline float fire_digamma_pos_f(float x) {
    float acc = 0.0f;
    float z = x;
    while (z < 8.0f) {
        acc -= 1.0f / z;
        z += 1.0f;
    }
    float inv = 1.0f / z;
    float inv2 = inv * inv;
    float asymp = log(z) - 0.5f * inv
        - inv2 * (0.08333333333333333f + inv2 * (-0.008333333333333333f
            + inv2 * (0.003968253968253968f - inv2 * 0.004166666666666667f)));
    return acc + asymp;
}

static inline float fire_digamma_f(float x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return (x > 0.0f) ? INFINITY : NAN;
    if (x == 0.0f) return signbit(x) ? INFINITY : -INFINITY;
    if (x > 0.0f) return fire_digamma_pos_f(x);
    float fl = floor(x);
    if (x == fl) return NAN;
    float r = x - fl;
    float cot_val;
    if (r == 0.5f) {
        cot_val = 0.0f;
    } else if (r < 0.5f) {
        float a = FIRE_PI * r;
        cot_val = cos(a) / sin(a);
    } else {
        float a = FIRE_PI * (1.0f - r);
        cot_val = -cos(a) / sin(a);
    }
    return fire_digamma_pos_f(1.0f - x) - FIRE_PI * cot_val;
}

static inline float fire_trigamma_pos_f(float x) {
    float acc = 0.0f;
    float z = x;
    while (z < 8.0f) {
        acc += 1.0f / (z * z);
        z += 1.0f;
    }
    float inv = 1.0f / z;
    float inv2 = inv * inv;
    float asymp = inv + 0.5f * inv2
        + inv * inv2 * (0.16666666666666666f + inv2 * (-0.03333333333333333f
            + inv2 * (0.023809523809523808f - inv2 * 0.03333333333333333f)));
    return acc + asymp;
}

static inline float fire_trigamma_f(float x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return (x > 0.0f) ? 0.0f : NAN;
    if (x > 0.0f) return fire_trigamma_pos_f(x);
    float fl = floor(x);
    if (x == fl) return INFINITY;
    float r = x - fl;
    float r_sym = (r > 0.5f) ? (1.0f - r) : r;
    float ratio = FIRE_PI / sin(FIRE_PI * r_sym);
    return ratio * ratio - fire_trigamma_pos_f(1.0f - x);
}

static inline float fire_cot_deriv_poly_f(uint n, float u) {
    if (u == 0.0f && ((n & 1u) == 0u)) return 0.0f;
    if (n > 32u) {
        // Magnitude exceeds f32::MAX; return signed infinity matching u^(n+1).
        float sg = ((u < 0.0f) && (((n + 1u) & 1u) != 0u)) ? -1.0f : 1.0f;
        return sg * INFINITY;
    }
    float coeffs[36];
    float next[36];
    coeffs[0] = 0.0f;
    coeffs[1] = 1.0f;
    uint len = 2u;
    for (uint step = 0u; step < n; ++step) {
        uint nlen = len + 1u;
        for (uint j = 0u; j < nlen; ++j) next[j] = 0.0f;
        for (uint j = 1u; j < len; ++j) {
            float jc = (float)j * coeffs[j];
            next[j - 1u] += jc;
            next[j + 1u] += jc;
        }
        for (uint j = 0u; j < nlen; ++j) coeffs[j] = next[j];
        len = nlen;
    }
    float val = 0.0f;
    for (int j = (int)len - 1; j >= 0; --j) {
        val = val * u + coeffs[j];
    }
    return val;
}

static inline float fire_polygamma_ge2_pos_f(uint n, float x) {
    float sign = ((n & 1u) == 0u) ? -1.0f : 1.0f;
    float s = (float)(n + 1u);
    if (n <= 12u && (s * fabs(log(x))) < 50.0f) {
        float fact = 1.0f;
        for (uint k = 2u; k <= n; ++k) fact *= (float)k;
        return sign * fact * fire_zeta_pos_f(s, x);
    }
    float scaled = fire_scaled_zeta_pos_f(s, x);
    float log_mag = fire_lgamma_pos_f(s) - s * log(x) + log(scaled);
    return sign * exp(log_mag);
}

static inline float fire_polygamma_f(uint n, float x) {
    if (n == 0u) return fire_digamma_f(x);
    if (n == 1u) return fire_trigamma_f(x);
    if (isnan(x)) return NAN;
    float sign_n = ((n & 1u) == 0u) ? 1.0f : -1.0f;
    float pole_inf = ((n & 1u) == 0u) ? -INFINITY : INFINITY;
    if (isinf(x)) return (x > 0.0f) ? 0.0f : pole_inf;
    if (x > 0.0f) return fire_polygamma_ge2_pos_f(n, x);
    float fl = floor(x);
    if (x == fl) return pole_inf;
    float r = x - fl;
    float u;
    if (r == 0.5f) {
        u = 0.0f;
    } else if (r < 0.5f) {
        float a = FIRE_PI * r;
        u = cos(a) / sin(a);
    } else {
        float a = FIRE_PI * (1.0f - r);
        u = -cos(a) / sin(a);
    }
    float poly_u = fire_cot_deriv_poly_f(n, u);
    float refl = (poly_u == 0.0f) ? 0.0f : ((-sign_n) * pow(FIRE_PI, (float)(n + 1u)) * poly_u);
    if (isinf(refl)) return refl;
    return sign_n * fire_polygamma_ge2_pos_f(n, 1.0f - x) + refl;
}

__kernel void special_polygamma_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint n,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    store_elem(out, gid, dtype_code, fire_polygamma_f(n, v));
}
"#
);

const SPECIAL_MULTIGAMMALN_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_gamma_zeta_header_str!(),
    r#"
__kernel void special_multigammaln_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint p,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res;
    if (isnan(v)) {
        res = NAN;
    } else {
        float pf = (float)p;
        res = 0.25f * pf * (pf - 1.0f) * FIRE_LN_PI;
        for (uint j = 0u; j < p; ++j) {
            res += fire_lgamma_f(v - 0.5f * (float)j);
        }
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

// ============================================================================
// 3. Special Binary Kernels (Dense + Broadcast up to Rank 6)
// ============================================================================

macro_rules! special_binary_eval_str {
    () => {
        r#"
__constant float FIRE_TEMME_D[10][14] = {
    {
        -3.3333333333333333e-1f,  8.3333333333333333e-2f,  -1.4814814814814815e-2f,
        1.1574074074074074e-3f,   3.527336860670194e-4f,   -1.7875514403292181e-4f,
        3.9192631785224378e-5f,   -2.1854485106799922e-6f, -1.85406221071516e-6f,
        8.296711340953086e-7f,    -1.7665952736826079e-7f, 6.7078535434014986e-9f,
        1.0261809784240308e-8f,   -4.3820360184533532e-9f
    },
    {
        -1.8518518518518519e-3f,  -3.4722222222222222e-3f, 2.6455026455026455e-3f,
        -9.9022633744855967e-4f,  2.0576131687242798e-4f,  -4.0187757201646091e-7f,
        -1.8098550334489978e-5f,  7.6491609160811101e-6f,  -1.6120900894563446e-6f,
        4.6471278028074343e-9f,   1.378633446915721e-7f,   -5.752545603517705e-8f,
        1.1951628599778147e-8f,   -1.7543241719747648e-11f
    },
    {
        4.1335978835978836e-3f,   -2.6813271604938272e-3f, 7.7160493827160494e-4f,
        2.0093878600823045e-6f,   -1.0736653226365161e-4f, 5.2923448829120125e-5f,
        -1.2760635188618728e-5f,  3.4235787340961381e-8f,  1.3721957309062933e-6f,
        -6.298992138380055e-7f,   1.4280614206064242e-7f,  -2.0477098421990866e-10f,
        -1.4092529910867521e-8f,  6.228974084922022e-9f
    },
    {
        6.4943415637860082e-4f,   2.2947209362139918e-4f,  -4.6918949439525571e-4f,
        2.6772063206283885e-4f,   -7.5618016718839764e-5f, -2.3965051138672967e-7f,
        1.1082654115347302e-5f,   -5.6749528269915966e-6f, 1.4230900732435884e-6f,
        -2.7861080291528142e-11f, -1.6958404091930277e-7f, 8.0994649053880824e-8f,
        -1.9111168485973654e-8f,  2.3928620439808118e-12f
    },
    {
        -8.618882909167117e-4f,   7.8403922172006663e-4f,  -2.9907248030319018e-4f,
        -1.4638452578843418e-6f,  6.6414982154651222e-5f,  -3.9683650471794347e-5f,
        1.1375726970678419e-5f,   2.5074972262375328e-10f, -1.6954149536558306e-6f,
        8.9075075322053097e-7f,   -2.2929348340008049e-7f, 2.956794137544049e-11f,
        2.8865829742708784e-8f,   -1.4189739437803219e-8f
    },
    {
        -3.3679855336635815e-4f,  -6.9728137583658578e-5f, 2.7727532449593921e-4f,
        -1.9932570516188848e-4f,  6.7977804779372078e-5f,  1.419062920643967e-7f,
        -1.3594048189768693e-5f,  8.0184702563342015e-6f,  -2.2914811765080952e-6f,
        -3.252473551298454e-10f,  3.4652846491085265e-7f,  -1.8447187191171343e-7f,
        4.8240967037894181e-8f,   -1.7989466721743515e-14f
    },
    {
        5.3130793646399222e-4f,   -5.9216643735369388e-4f, 2.7087820967180448e-4f,
        7.9023532326603279e-7f,   -8.1539693675619688e-5f, 5.6116827531062497e-5f,
        -1.8329116582843376e-5f,  -3.0796134506033048e-9f, 3.4651553688036091e-6f,
        -2.0291327396058604e-6f,  5.7887928631490037e-7f,  2.338630673826657e-13f,
        -8.8286007463304835e-8f,  4.7435958880408128e-8f
    },
    {
        3.4436760689237767e-4f,   5.1717909082605922e-5f,  -3.3493161081142236e-4f,
        2.812695154763237e-4f,    -1.0976582244684731e-4f, -1.2741009095484485e-7f,
        2.7744451511563644e-5f,   -1.8263488805711333e-5f, 5.7876949497350524e-6f,
        4.9387589339362704e-10f,  -1.0595367014026043e-6f, 6.1667143761104075e-7f,
        -1.7562973359060462e-7f,  -1.2974473287015439e-12f
    },
    {
        -6.5262391859530942e-4f,  8.3949872067208728e-4f,  -4.3829709854172101e-4f,
        -6.969091458420552e-7f,   1.6644846642067548e-4f,  -1.2783517679769219e-4f,
        4.6299532636913043e-5f,   4.5579098679227077e-9f,  -1.0595271125805195e-5f,
        6.7833429048651666e-6f,   -2.1075476666258804e-6f, -1.7213731432817145e-11f,
        3.7735877416110979e-7f,   -2.1867506700122867e-7f
    },
    {
        -5.9676129019274625e-4f,  -7.2048954160200106e-5f, 6.7823088376673284e-4f,
        -6.4014752602627585e-4f,  2.7750107634328704e-4f,  1.8197008380465151e-7f,
        -8.4795071170685032e-5f,  6.105192082501531e-5f,   -2.1073920183404862e-5f,
        -8.8585890141255994e-10f, 4.5284535953805377e-6f,  -2.8427815022504408e-6f,
        8.7082341778646412e-7f,   3.6886101871706965e-12f
    }
};

static inline float fire_gammainc_asymp_f(float a, float x, int is_igam) {
    const float MACHEP = 5.9604644775390625e-8f;
    float sigma = (x - a) / a;
    float eta;
    if (sigma == 0.0f) {
        eta = 0.0f;
    } else if (fabs(sigma) < 1.0e-2f) {
        float poly = 1.0f + sigma * (-0.66666667f + sigma * (0.5f + sigma * (-0.4f
            + sigma * (0.33333333f + sigma * (-0.28571429f + sigma * 0.25f)))));
        eta = sigma * sqrt(poly);
    } else {
        float mag = sqrt(fmax(0.0f, -2.0f * (log1p(sigma) - sigma)));
        eta = (sigma > 0.0f) ? mag : -mag;
    }

    float sgn = (is_igam != 0) ? -1.0f : 1.0f;
    float z = eta * sqrt(0.5f * a);
    float res = 0.5f * erfc(sgn * z);

    float etapow[14];
    etapow[0] = 1.0f;
    int maxpow = 0;
    float sum = 0.0f;
    float afac = 1.0f;
    float absoldterm = INFINITY;

    for (int k = 0; k < 10; ++k) {
        float ck = FIRE_TEMME_D[k][0];
        for (int n = 1; n < 14; ++n) {
            if (n > maxpow) {
                etapow[n] = eta * etapow[n - 1];
                maxpow = n;
            }
            float ckterm = FIRE_TEMME_D[k][n] * etapow[n];
            ck += ckterm;
            if (fabs(ckterm) < MACHEP * fabs(ck)) break;
        }
        float term = ck * afac;
        float absterm = fabs(term);
        if (absterm > absoldterm) break;
        sum += term;
        if (absterm < MACHEP * fabs(sum)) break;
        absoldterm = absterm;
        afac /= a;
    }

    res += sgn * exp(-z * z) * sum / (sqrt(2.0f * FIRE_PI) * sqrt(a));
    return clamp(res, 0.0f, 1.0f);
}

static inline float fire_gammainc_log_pre_f(float a, float x) {
    if (a >= 12.0f) {
        float diff = (x - a) / a;
        float ratio_term = (fabs(diff) < 0.25f)
            ? (a * log1p(diff) + (a - x))
            : (a * log(x / a) + (a - x));
        return ratio_term + 0.5f * log(a) - FIRE_HALF_LN_2PI - fire_stirling_corr_f(a);
    }
    return a * log(x) - x - fire_lgamma_pos_f(a);
}

static inline float2 fire_gammainc_pair_f(float a, float x) {
    float pre = exp(fire_gammainc_log_pre_f(a, x));
    if (pre == 0.0f) {
        return (x < a + 1.0f) ? (float2)(0.0f, 1.0f) : (float2)(1.0f, 0.0f);
    }
    if (x < a + 1.0f) {
        float ap = a;
        float term = 1.0f / a;
        float sum = term;
        for (int i = 0; i < 1000; ++i) {
            ap += 1.0f;
            term *= x / ap;
            sum += term;
            if (term <= sum * 1.0e-7f) break;
        }
        float p = clamp(pre * sum, 0.0f, 1.0f);
        return (float2)(p, 1.0f - p);
    } else {
        const float TINY = 1.0e-30f;
        float b = x + 1.0f - a;
        float c = 1.0f / TINY;
        float d = (fabs(b) < TINY) ? (1.0f / TINY) : (1.0f / b);
        float h = d;
        for (int i = 1; i <= 500; ++i) {
            float fi = (float)i;
            float an = -fi * (fi - a);
            b += 2.0f;
            d = an * d + b;
            if (fabs(d) < TINY) d = TINY;
            c = b + an / c;
            if (fabs(c) < TINY) c = TINY;
            d = 1.0f / d;
            float del = d * c;
            h *= del;
            if (fabs(del - 1.0f) <= 1.0e-7f) break;
        }
        float q = clamp(pre * h, 0.0f, 1.0f);
        return (float2)(1.0f - q, q);
    }
}

static inline float fire_zeta_f(float x, float q) {
    if (isnan(x) || isnan(q) || x < 1.0f) return NAN;
    if (x == 1.0f) return INFINITY;
    if (q <= 0.0f) {
        if (q == floor(q)) return INFINITY;
        if (isinf(x)) return INFINITY;
        if (x != floor(x)) return NAN;
        float m_f = ceil(-q);
        int is_odd = (x < 16777216.0f) && ((((uint)x) & 1u) != 0u);
        float sign = is_odd ? -1.0f : 1.0f;
        float r = q + m_f;
        if (is_odd && r == 0.5f) {
            return fire_zeta_pos_f(x, 1.0f - q);
        }
        float shifted;
        if (m_f <= 64.0f) {
            int m = (int)m_f;
            float acc = 0.0f;
            for (int k = 0; k < m; ++k) {
                float base = -(q + (float)k);
                acc += sign * pow(base, -x);
            }
            shifted = acc;
        } else {
            shifted = sign * (fire_zeta_pos_f(x, 1.0f - r) - fire_zeta_pos_f(x, 1.0f - q));
        }
        float tail = fire_zeta_pos_f(x, r);
        if (isinf(shifted) && isinf(tail) && ((shifted > 0.0f) != (tail > 0.0f))) {
            return (r < 0.5f) ? INFINITY : -INFINITY;
        }
        return shifted + tail;
    }
    if (isinf(q)) return 0.0f;
    if (isinf(x)) return (q < 1.0f) ? INFINITY : ((q == 1.0f) ? 1.0f : 0.0f);
    return fire_zeta_pos_f(x, q);
}

static inline float fire_eval_special_binary_f(uint op_code, float av, float bv) {
    switch (op_code) {
        case 0u: // Xlogy
            if (isnan(bv)) return NAN;
            if (av == 0.0f) return 0.0f;
            return av * log(bv);
        case 1u: // Xlog1py
            if (isnan(bv)) return NAN;
            if (av == 0.0f) return 0.0f;
            return av * log1p(bv);
        case 2u: // Gammainc P(a, x)
            if (isnan(av) || isnan(bv) || av < 0.0f || bv < 0.0f) return NAN;
            if (av == 0.0f) return (bv > 0.0f) ? 1.0f : NAN;
            if (bv == 0.0f) return 0.0f;
            if (isinf(av)) return isinf(bv) ? NAN : 0.0f;
            if (isinf(bv)) return 1.0f;
            if (av >= 20.0f && (fabs(bv - av) / av) < 0.3f) {
                return fire_gammainc_asymp_f(av, bv, 1);
            }
            return fire_gammainc_pair_f(av, bv).x;
        case 3u: // Gammaincc Q(a, x)
            if (isnan(av) || isnan(bv) || av < 0.0f || bv < 0.0f) return NAN;
            if (av == 0.0f) return (bv > 0.0f) ? 0.0f : NAN;
            if (bv == 0.0f) return 1.0f;
            if (isinf(av)) return isinf(bv) ? NAN : 1.0f;
            if (isinf(bv)) return 0.0f;
            if (av >= 20.0f && (fabs(bv - av) / av) < 0.3f) {
                return fire_gammainc_asymp_f(av, bv, 0);
            }
            return fire_gammainc_pair_f(av, bv).y;
        case 4u: // Zeta(x, q)
            return fire_zeta_f(av, bv);
        default:
            return NAN;
    }
}
"#
    };
}

const SPECIAL_BINARY_DENSE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_gamma_zeta_header_str!(),
    special_binary_eval_str!(),
    r#"
__kernel void special_binary_dense_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float av = load_elem(a, (ulong)a_off + gid, dtype_code);
    float bv = load_elem(b, (ulong)b_off + gid, dtype_code);
    store_elem(out, gid, dtype_code, fire_eval_special_binary_f(op_code, av, bv));
}
"#
);

const SPECIAL_BINARY_BROADCAST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_gamma_zeta_header_str!(),
    special_binary_eval_str!(),
    r#"
__kernel void special_binary_broadcast_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint a_s[6] = {as0, as1, as2, as3, as4, as5};
    uint b_s[6] = {bs0, bs1, bs2, bs3, bs4, bs5};
    uint rem = (uint)gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        ia += (ulong)coord * (ulong)a_s[i];
        ib += (ulong)coord * (ulong)b_s[i];
    }
    float av = load_elem(a, ia, dtype_code);
    float bv = load_elem(b, ib, dtype_code);
    store_elem(out, gid, dtype_code, fire_eval_special_binary_f(op_code, av, bv));
}
"#
);

// ============================================================================
// 4. Orthogonal Polynomial Kernels (Dense + Broadcast up to Rank 6)
// ============================================================================

macro_rules! special_ortho_poly_eval_str {
    () => {
        r#"
#define FIRE_ORTHO_PI 3.1415926535897932f
#define FIRE_ORTHO_LN_2 0.6931471805599453f
#define FIRE_ORTHO_LN_PI 1.1447298858494002f

static inline long load_int_any(const __global uchar* buf, ulong idx, int int_code) {
    if (int_code == 0) return (long)(((const __global int*)buf)[idx]);
    if (int_code == 1) return ((const __global long*)buf)[idx];
    if (int_code == 2) return (long)(((const __global char*)buf)[idx]);
    return (long)buf[idx];
}

static inline float fire_chebyshev_u_recur_f(float x, uint n) {
    if (n == 0u) return 1.0f;
    float prev2 = 1.0f;
    float prev1 = 2.0f * x;
    if (n == 1u) return prev1;
    float two_x = 2.0f * x;
    for (uint k = 2u; k <= n; ++k) {
        if (isnan(prev1)) return NAN;
        float curr = two_x * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1;
}

static inline float fire_hermite_h_f(float x, uint n) {
    if (n == 0u) return 1.0f;
    if (n == 1u) return 2.0f * x;
    float prev2 = 1.0f;
    float prev1 = 2.0f * x;
    float two_x = 2.0f * x;
    for (uint k = 2u; k <= n; ++k) {
        if (isnan(prev1)) return NAN;
        float curr = two_x * prev1 - 2.0f * (float)(k - 1u) * prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1;
}

static inline float fire_hermite_he_f(float x, uint n) {
    if (n == 0u) return 1.0f;
    if (n == 1u) return x;
    float prev2 = 1.0f;
    float prev1 = x;
    for (uint k = 2u; k <= n; ++k) {
        if (isnan(prev1)) return NAN;
        float curr = x * prev1 - (float)(k - 1u) * prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1;
}

static inline float fire_eval_ortho_poly_f(uint kind_code, float x, long n, uint deriv) {
    if (n < 0L) return 0.0f;
    if (n == 0L) return (deriv != 0u) ? 0.0f : 1.0f;
    if (isnan(x)) return NAN;
    float nf = (float)n;
    switch (kind_code) {
        case 0u: { // ChebyshevT
            float ax = fabs(x);
            if (ax == 1.0f) {
                if (deriv != 0u) {
                    float mag = nf * nf;
                    return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
                }
                return (x > 0.0f || ((n & 1L) == 0L)) ? 1.0f : -1.0f;
            }
            if (isinf(x)) {
                int even = (deriv != 0u) ? (((n - 1L) & 1L) == 0L) : ((n & 1L) == 0L);
                return (x > 0.0f || even) ? INFINITY : -INFINITY;
            }
            if (ax < 1.0f && n > 6L) {
                float theta = acos(x);
                if (deriv == 0u) return cos(nf * theta);
                float s = sin(theta);
                if (s != 0.0f) return nf * sin(nf * theta) / s;
                float mag = nf * nf;
                return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
            }
            if (ax > 1.0f && n > 256L) {
                float t = acosh(ax);
                if (deriv == 0u) {
                    float mag = cosh(nf * t);
                    return (x > 0.0f || ((n & 1L) == 0L)) ? mag : -mag;
                }
                float sh = sinh(t);
                float mag = nf * sinh(nf * t) / sh;
                return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
            }
            uint nu = (uint)n;
            if (deriv != 0u) return nf * fire_chebyshev_u_recur_f(x, nu - 1u);
            if (nu == 1u) return x;
            float prev2 = 1.0f;
            float prev1 = x;
            float two_x = 2.0f * x;
            for (uint k = 2u; k <= nu; ++k) {
                if (isnan(prev1)) return NAN;
                float curr = two_x * prev1 - prev2;
                prev2 = prev1;
                prev1 = curr;
            }
            return prev1;
        }
        case 1u: { // ChebyshevU
            float ax = fabs(x);
            if (ax == 1.0f) {
                if (deriv == 0u) {
                    float mag = nf + 1.0f;
                    return (x > 0.0f || ((n & 1L) == 0L)) ? mag : -mag;
                }
                float mag = nf * (nf + 1.0f) * (nf + 2.0f) / 3.0f;
                return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
            }
            if (isinf(x)) {
                int even = (deriv != 0u) ? (((n - 1L) & 1L) == 0L) : ((n & 1L) == 0L);
                return (x > 0.0f || even) ? INFINITY : -INFINITY;
            }
            if (deriv == 0u && ax < 1.0f && n > 8L) {
                float theta = acos(x);
                float s = sin(theta);
                if (s != 0.0f) return sin((nf + 1.0f) * theta) / s;
                float mag = nf + 1.0f;
                return (x > 0.0f || ((n & 1L) == 0L)) ? mag : -mag;
            }
            if (n > 256L) {
                float np1 = nf + 1.0f;
                if (ax < 1.0f) {
                    float theta = acos(x);
                    float s = sin(theta);
                    if (s > 1.0e-3f) {
                        float u = sin(np1 * theta) / s;
                        return (x * u - np1 * cos(np1 * theta)) / (s * s);
                    }
                    float mag = nf * (nf + 1.0f) * (nf + 2.0f) / 3.0f;
                    return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
                }
                float t = acosh(ax);
                float sh = sinh(t);
                float arg = np1 * t;
                if (deriv == 0u) {
                    float mag = sinh(arg) / sh;
                    return (x > 0.0f || ((n & 1L) == 0L)) ? mag : -mag;
                }
                float mag = (arg > 85.0f)
                    ? INFINITY
                    : ((np1 * cosh(arg) - ax * sinh(arg) / sh) / (sh * sh));
                return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
            }
            uint nu = (uint)n;
            if (deriv == 0u) return fire_chebyshev_u_recur_f(x, nu);
            if (nu == 1u) return 2.0f;
            float u2 = 1.0f;
            float u1 = 2.0f * x;
            float du2 = 0.0f;
            float du1 = 2.0f;
            float two_x = 2.0f * x;
            for (uint k = 2u; k <= nu; ++k) {
                if (isnan(u1) || isnan(du1)) return NAN;
                float u0 = two_x * u1 - u2;
                float du0 = 2.0f * u1 + two_x * du1 - du2;
                u2 = u1; u1 = u0;
                du2 = du1; du1 = du0;
            }
            return du1;
        }
        case 2u: // HermiteH (PyTorch getHermitianLimit<float>() == 128)
            if (n > 128L) return NAN;
            return (deriv != 0u)
                ? (2.0f * nf * fire_hermite_h_f(x, (uint)(n - 1L)))
                : fire_hermite_h_f(x, (uint)n);
        case 3u: // HermiteHe (PyTorch getHermitianLimit<float>() == 128)
            if (n > 128L) return NAN;
            return (deriv != 0u)
                ? (nf * fire_hermite_he_f(x, (uint)(n - 1L)))
                : fire_hermite_he_f(x, (uint)n);
        case 4u: { // LaguerreL
            if (n == 1L) return (deriv != 0u) ? -1.0f : (1.0f - x);
            if (x == 0.0f) return (deriv != 0u) ? -nf : 1.0f;
            if (isinf(x)) {
                if (x > 0.0f) return ((n & 1L) == 0L) ? INFINITY : -INFINITY;
                return (deriv != 0u) ? -INFINITY : INFINITY;
            }
            if (n > 100000L) {
                if (x < 0.0f) {
                    float ax = -x;
                    float nx = nf * ax;
                    float log_mag = 2.0f * sqrt(nx) - 0.5f * ax - 0.5f * FIRE_ORTHO_LN_2
                        - 0.5f * FIRE_ORTHO_LN_PI - 0.25f * log(nx);
                    return (deriv != 0u)
                        ? -exp(log_mag + 0.5f * log(nf / ax))
                        : exp(log_mag);
                }
                float nx = nf * x;
                float s = sqrt(nx);
                float env = exp(0.5f * x) / (sqrt(FIRE_ORTHO_PI) * pow(nx, 0.25f));
                float phase = 2.0f * s - 0.25f * FIRE_ORTHO_PI;
                return (deriv != 0u)
                    ? (-env * sqrt(nf / x) * sin(phase))
                    : (env * cos(phase));
            }
            uint nu = (uint)n;
            float prev2 = 1.0f;
            float prev1 = 1.0f - x;
            float sum_prev = prev2 + prev1;
            for (uint k = 2u; k <= nu; ++k) {
                if (isnan(prev1)) return NAN;
                float kf = (float)k;
                float curr = ((2.0f * kf - 1.0f - x) * prev1 - (kf - 1.0f) * prev2) / kf;
                if (k < nu) sum_prev += curr;
                prev2 = prev1;
                prev1 = curr;
            }
            return (deriv != 0u) ? -sum_prev : prev1;
        }
        case 5u: { // LegendreP
            float ax = fabs(x);
            if (ax == 1.0f) {
                if (deriv == 0u) return (x > 0.0f || ((n & 1L) == 0L)) ? 1.0f : -1.0f;
                float mag = 0.5f * nf * (nf + 1.0f);
                return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
            }
            if (n == 1L) return (deriv != 0u) ? 1.0f : x;
            if (isinf(x)) {
                int even = (deriv != 0u) ? (((n - 1L) & 1L) == 0L) : ((n & 1L) == 0L);
                return (x > 0.0f || even) ? INFINITY : -INFINITY;
            }
            if (n > 100000L) {
                if (ax < 1.0f) {
                    float theta = acos(x);
                    float s = sin(theta);
                    float phase = (nf + 0.5f) * theta - 0.25f * FIRE_ORTHO_PI;
                    return (deriv != 0u)
                        ? (sqrt(2.0f * nf / (FIRE_ORTHO_PI * s * s * s)) * sin(phase))
                        : (sqrt(2.0f / (FIRE_ORTHO_PI * nf * s)) * cos(phase));
                }
                float t = acosh(ax);
                float sh = sinh(t);
                float log_mag = (nf + 0.5f) * t - 0.5f * log(2.0f * FIRE_ORTHO_PI * nf * sh);
                if (deriv != 0u) {
                    float mag = exp(log_mag + log(nf / sh));
                    return (x > 0.0f || (((n - 1L) & 1L) == 0L)) ? mag : -mag;
                }
                float mag = exp(log_mag);
                return (x > 0.0f || ((n & 1L) == 0L)) ? mag : -mag;
            }
            uint nu = (uint)n;
            float p2 = 1.0f;
            float p1 = x;
            float dp1 = 1.0f;
            for (uint k = 2u; k <= nu; ++k) {
                if (isnan(p1)) return NAN;
                float kf = (float)k;
                float p0 = ((2.0f * kf - 1.0f) * x * p1 - (kf - 1.0f) * p2) / kf;
                if (deriv != 0u) dp1 = kf * p1 + x * dp1;
                p2 = p1;
                p1 = p0;
            }
            return (deriv != 0u) ? dp1 : p1;
        }
        default:
            return NAN;
    }
}
"#
    };
}

const SPECIAL_ORTHO_POLY_DENSE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_ortho_poly_eval_str!(),
    r#"
__kernel void special_ortho_poly_dense_float(
    const __global uchar* x,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const uint kind_code,
    const uint deriv,
    const int x_dtype_code,
    const int n_int_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long nv = load_int_any(n_buf, (ulong)n_off + gid, n_int_code);
    float res = (nv < 0L)
        ? 0.0f
        : fire_eval_ortho_poly_f(kind_code, load_elem(x, (ulong)x_off + gid, x_dtype_code), nv, deriv);
    store_elem(out, gid, x_dtype_code, res);
}
"#
);

const SPECIAL_ORTHO_POLY_BROADCAST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    special_ortho_poly_eval_str!(),
    r#"
__kernel void special_ortho_poly_broadcast_float(
    const __global uchar* x,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint x_off,
    const uint n_off,
    const uint kind_code,
    const uint deriv,
    const int x_dtype_code,
    const int n_int_code,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3, const uint xs4, const uint xs5,
    const uint ns0, const uint ns1, const uint ns2, const uint ns3, const uint ns4, const uint ns5
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint x_s[6] = {xs0, xs1, xs2, xs3, xs4, xs5};
    uint n_s[6] = {ns0, ns1, ns2, ns3, ns4, ns5};
    uint rem = (uint)gid;
    ulong ix = (ulong)x_off;
    ulong in_idx = (ulong)n_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        ix += (ulong)coord * (ulong)x_s[i];
        in_idx += (ulong)coord * (ulong)n_s[i];
    }
    long nv = load_int_any(n_buf, in_idx, n_int_code);
    float res = (nv < 0L)
        ? 0.0f
        : fire_eval_ortho_poly_f(kind_code, load_elem(x, ix, x_dtype_code), nv, deriv);
    store_elem(out, gid, x_dtype_code, res);
}
"#
);

// ============================================================================
// Opcode & Dtype Encoders
// ============================================================================

#[inline]
const fn special_unary_op_code(op: SpecialUnaryOp) -> u32 {
    match op {
        SpecialUnaryOp::Entr => 0,
        SpecialUnaryOp::Expit => 1,
        SpecialUnaryOp::Exp2 => 2,
        SpecialUnaryOp::Erfcx => 3,
        SpecialUnaryOp::Ndtr => 4,
        SpecialUnaryOp::LogNdtr => 5,
        SpecialUnaryOp::Sinc => 6,
        SpecialUnaryOp::I0 => 7,
        SpecialUnaryOp::I0e => 8,
        SpecialUnaryOp::I1 => 9,
        SpecialUnaryOp::I1e => 10,
        SpecialUnaryOp::BesselJ0 => 11,
        SpecialUnaryOp::BesselJ1 => 12,
        SpecialUnaryOp::BesselY0 => 13,
        SpecialUnaryOp::BesselY1 => 14,
    }
}

#[inline]
const fn special_binary_op_code(op: SpecialBinaryOp) -> u32 {
    match op {
        SpecialBinaryOp::Xlogy => 0,
        SpecialBinaryOp::Xlog1py => 1,
        SpecialBinaryOp::Gammainc => 2,
        SpecialBinaryOp::Gammaincc => 3,
        SpecialBinaryOp::Zeta => 4,
    }
}

#[inline]
const fn ortho_poly_kind_code(kind: OrthoPolyKind) -> u32 {
    match kind {
        OrthoPolyKind::ChebyshevT => 0,
        OrthoPolyKind::ChebyshevU => 1,
        OrthoPolyKind::HermiteH => 2,
        OrthoPolyKind::HermiteHe => 3,
        OrthoPolyKind::LaguerreL => 4,
        OrthoPolyKind::LegendreP => 5,
    }
}

#[inline]
fn ortho_int_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: unsupported integer dtype {other}"
        ))),
    }
}

// ============================================================================
// IgpuContext Host Launchers
// ============================================================================

impl IgpuContext {
    /// Runs a [`SpecialUnaryOp`] natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_unary(
        &self,
        op: SpecialUnaryOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_unary: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_unary numel")?;
        let code = special_unary_op_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "special_unary_float",
            SPECIAL_UNARY_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, code)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `logit(x, eps)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_logit(
        &self,
        x: TensorView<'_>,
        eps: Option<f64>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_logit_eps(eps)?;
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_logit: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_logit numel")?;
        let (has_eps, eps_f32) = match eps {
            Some(e) => (1u32, e as f32),
            None => (0u32, 0.0f32),
        };

        let (cu, hit) = self.launch_cached_kernel(
            "special_logit_float",
            SPECIAL_LOGIT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, has_eps)?;
                ctx.set_arg_f32(k, 5, eps_f32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `polygamma(n, x)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_polygamma(
        &self,
        n: usize,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let order_u32 = to_u32(n, "special_polygamma n")?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_polygamma: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_polygamma numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "special_polygamma_float",
            SPECIAL_POLYGAMMA_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, order_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `multigammaln(x, p)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_multigammaln(
        &self,
        x: TensorView<'_>,
        p: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_multigammaln_p(p)?;
        let dtype_code = float_dtype_code(x.dtype)?;
        let p_u32 = to_u32(p, "special_multigammaln p")?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_multigammaln: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_multigammaln numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "special_multigammaln_float",
            SPECIAL_MULTIGAMMALN_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, p_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs a broadcasted [`SpecialBinaryOp`] natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_binary(
        &self,
        op: SpecialBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(a.dtype)?;
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "special_binary: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        let elem_size = a.dtype.byte_size();
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, elem_size, b_buf.len())?;

        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_binary: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_binary numel")?;
        let code = special_binary_op_code(op);

        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "special_binary a_off")?;
            let b_off = to_u32(b.offset, "special_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "special_binary_dense_float",
                SPECIAL_BINARY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, code)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 6 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "special_binary a_off")?;
            let b_off = to_u32(b.offset, "special_binary b_off")?;
            let dims6 = pack_u32_6(out_shape.dims(), "special_binary dims")?;
            let as6 = pack_u32_6(a_strides.as_slice(), "special_binary a_strides")?;
            let bs6 = pack_u32_6(b_strides.as_slice(), "special_binary b_strides")?;
            let rank = to_u32(out_shape.rank(), "special_binary rank")?;
            let (cu, hit) = self.launch_cached_kernel(
                "special_binary_broadcast_float",
                SPECIAL_BINARY_BROADCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_u32(k, 7, code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims6[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, as6[i])?;
                        ctx.set_arg_u32(k, (21 + i) as u32, bs6[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 6 broadcast path: materialize both expanded views on device, then run dense kernel.
        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "special_binary_dense_float",
            SPECIAL_BINARY_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs a broadcasted orthogonal polynomial evaluation (`deriv = false`) or exact division-free
    /// derivative (`deriv = true`) natively on OpenCL iGPU (`F32`/`F16`/`BF16`, `n` in `I32`/`I64`/`I8`/`U8`).
    pub(crate) fn run_special_ortho_poly(
        &self,
        kind: OrthoPolyKind,
        x: TensorView<'_>,
        n_view: TensorView<'_>,
        out_shape: &Shape,
        deriv: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let x_dtype_code = float_dtype_code(x.dtype)?;
        ensure_ortho_degree_dtype(n_view.dtype)?;
        let n_int_code = ortho_int_code(n_view.dtype)?;
        let x_elem_size = x.dtype.byte_size();
        let n_elem_size = n_view.dtype.byte_size();

        let x_strides = x.strides.expand(x.shape, out_shape)?;
        let n_strides = n_view.strides.expand(n_view.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let n_buf = require_igpu_buf(&n_view)?;
        validate_view_bounds(x.offset, out_shape, &x_strides, x_elem_size, x_buf.len())?;
        validate_view_bounds(
            n_view.offset,
            out_shape,
            &n_strides,
            n_elem_size,
            n_buf.len(),
        )?;

        let out_bytes = numel.checked_mul(x_elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_ortho_poly: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_ortho_poly numel")?;
        let kind_code = ortho_poly_kind_code(kind);
        let deriv_u32 = u32::from(deriv);

        let dense_same_shape = x.shape == out_shape
            && n_view.shape == out_shape
            && x.is_contiguous()
            && n_view.is_contiguous();

        let (cu, hit) = if dense_same_shape {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "special_ortho_poly x_off")?;
            let n_off = to_u32(n_view.offset, "special_ortho_poly n_off")?;
            self.launch_cached_kernel(
                "special_ortho_poly_dense_float",
                SPECIAL_ORTHO_POLY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, n_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, kind_code)?;
                    ctx.set_arg_u32(k, 7, deriv_u32)?;
                    ctx.set_arg_i32(k, 8, x_dtype_code)?;
                    ctx.set_arg_i32(k, 9, n_int_code)
                },
            )?
        } else if out_shape.rank() <= 6 {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "special_ortho_poly x_off")?;
            let n_off = to_u32(n_view.offset, "special_ortho_poly n_off")?;
            let dims6 = pack_u32_6(out_shape.dims(), "special_ortho_poly dims")?;
            let xs6 = pack_u32_6(x_strides.as_slice(), "special_ortho_poly x_strides")?;
            let ns6 = pack_u32_6(n_strides.as_slice(), "special_ortho_poly n_strides")?;
            let rank = to_u32(out_shape.rank(), "special_ortho_poly rank")?;
            self.launch_cached_kernel(
                "special_ortho_poly_broadcast_float",
                SPECIAL_ORTHO_POLY_BROADCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, n_off)?;
                    ctx.set_arg_u32(k, 7, kind_code)?;
                    ctx.set_arg_u32(k, 8, deriv_u32)?;
                    ctx.set_arg_i32(k, 9, x_dtype_code)?;
                    ctx.set_arg_i32(k, 10, n_int_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(k, (11 + i) as u32, dims6[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, xs6[i])?;
                        ctx.set_arg_u32(k, (23 + i) as u32, ns6[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let (x_mat, _, _) =
                self.strided_copy_any(x_buf, x_elem_size, x.offset, out_shape, &x_strides)?;
            let (n_mat, _, _) =
                self.strided_copy_any(n_buf, n_elem_size, n_view.offset, out_shape, &n_strides)?;
            let x_mem = require_raw_mem(&x_mat)?;
            let n_mem = require_raw_mem(&n_mat)?;
            self.launch_cached_kernel(
                "special_ortho_poly_dense_float",
                SPECIAL_ORTHO_POLY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, 0)?;
                    ctx.set_arg_u32(k, 4, 0)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, kind_code)?;
                    ctx.set_arg_u32(k, 7, deriv_u32)?;
                    ctx.set_arg_i32(k, 8, x_dtype_code)?;
                    ctx.set_arg_i32(k, 9, n_int_code)
                },
            )?
        };

        Ok((out, cu, hit))
    }
}
