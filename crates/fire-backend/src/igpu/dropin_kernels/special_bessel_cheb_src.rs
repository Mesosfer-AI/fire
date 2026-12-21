use crate::igpu::kernels::dtype_conv_header_str;

pub(crate) const SEGMENT_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void segment_reduce_fwd_f32(
    const __global uchar* data,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* out,
    const uint d_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const float init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    uint off = offsets[s];
    float init_q = dropin_quantize_float(init_val, dtype_code);

    float res;
    if (len == 0u) {
        if (has_init != 0u) {
            res = init_q;
        } else if (mode == 0u) {
            res = 0.0f;
        } else if (mode == 1u) {
            res = 1.0f;
        } else if (mode == 2u) {
            res = NAN;
        } else if (mode == 3u) {
            res = -INFINITY;
        } else {
            res = INFINITY;
        }
    } else if (mode == 0u) {
        float acc = (has_init != 0u) ? init_q : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += load_elem(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 1u) {
        float acc = (has_init != 0u) ? init_q : 1.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc *= load_elem(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 2u) {
        float acc = (has_init != 0u) ? init_q : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += load_elem(data, pos, dtype_code);
        }
        res = acc / (float)len;
    } else if (mode == 3u) {
        float acc = (has_init != 0u) ? init_q : -INFINITY;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, pos, dtype_code);
            if (isnan(acc) || isnan(v)) acc = NAN;
            else if (v > acc) acc = v;
        }
        res = acc;
    } else {
        float acc = (has_init != 0u) ? init_q : INFINITY;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, pos, dtype_code);
            if (isnan(acc) || isnan(v)) acc = NAN;
            else if (v < acc) acc = v;
        }
        res = acc;
    }
    store_elem(out, gid, dtype_code, res);
}

static inline long dropin_int_min_for_code(int code) {
    if (code == 7) return (-9223372036854775807L - 1L);
    if (code == 3) return -2147483648L;
    if (code == 4) return -128L;
    return 0L;
}

static inline long dropin_int_max_for_code(int code) {
    if (code == 7) return 9223372036854775807L;
    if (code == 3) return 2147483647L;
    if (code == 4) return 127L;
    if (code == 5) return 255L;
    return 1L;
}

__kernel void segment_reduce_fwd_i64(
    const __global uchar* data,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* out,
    const uint d_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const long init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    uint off = offsets[s];
    long dtype_min = dropin_int_min_for_code(dtype_code);
    long dtype_max = dropin_int_max_for_code(dtype_code);

    long res;
    if (len == 0u) {
        if (has_init != 0u) {
            res = init_val;
        } else if (mode == 0u) {
            res = 0L;
        } else if (mode == 1u) {
            res = 1L;
        } else if (mode == 3u) {
            res = dtype_min;
        } else if (mode == 4u) {
            res = dtype_max;
        } else {
            res = 0L;
        }
    } else if (mode == 0u) {
        long acc = (has_init != 0u) ? init_val : 0L;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += dropin_load_i64(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 1u) {
        long acc = (has_init != 0u) ? init_val : 1L;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc *= dropin_load_i64(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 3u) {
        long acc = (has_init != 0u) ? init_val : dtype_min;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            long v = dropin_load_i64(data, pos, dtype_code);
            if (v > acc) acc = v;
        }
        res = acc;
    } else {
        long acc = (has_init != 0u) ? init_val : dtype_max;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            long v = dropin_load_i64(data, pos, dtype_code);
            if (v < acc) acc = v;
        }
        res = acc;
    }
    dropin_store_i64(out, gid, dtype_code, res);
}

__kernel void segment_reduce_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* data,
    const __global uchar* output,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* grad_data,
    const uint g_off,
    const uint d_off,
    const uint o_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const float init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    if (len == 0u) return;
    uint off = offsets[s];

    float g = load_elem(grad_out, (ulong)g_off + gid, dtype_code);
    float ov = load_elem(output, (ulong)o_off + gid, dtype_code);
    float init_q = dropin_quantize_float(init_val, dtype_code);

    if (mode == 0u) {
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            store_elem(grad_data, d_pos, dtype_code, g);
        }
    } else if (mode == 2u) {
        float g_scaled = g / (float)len;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            store_elem(grad_data, d_pos, dtype_code, g_scaled);
        }
    } else if (mode == 3u || mode == 4u) {
        int ov_nan = isnan(ov);
        uint ties = (has_init != 0u && ((isnan(init_q) && ov_nan) || (init_q == ov))) ? 1u : 0u;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            if ((isnan(v) && ov_nan) || (v == ov)) ties += 1u;
        }
        float share = (ties > 0u) ? (g / (float)ties) : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            float gv = (((isnan(v) && ov_nan) || (v == ov)) && ties > 0u) ? share : 0.0f;
            store_elem(grad_data, d_pos, dtype_code, gv);
        }
    } else {
        float iv = (has_init != 0u) ? init_q : 1.0f;
        uint zc = (iv == 0.0f) ? 1u : 0u;
        float nzp = (iv == 0.0f) ? 1.0f : iv;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            if (v == 0.0f) zc += 1u;
            else nzp *= v;
        }
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            float prod_other;
            if (isfinite(nzp) && isfinite(v)) {
                if (v == 0.0f) {
                    prod_other = (zc == 1u) ? nzp : 0.0f;
                } else {
                    prod_other = (zc > 0u) ? 0.0f : (nzp / v);
                }
            } else {
                prod_other = iv;
                for (uint j = 0u; j < len; ++j) {
                    if (j == k) continue;
                    ulong j_pos = (o * (ulong)axis_len + (ulong)(off + j)) * (ulong)inner + i;
                    prod_other *= load_elem(data, (ulong)d_off + j_pos, dtype_code);
                }
            }
            store_elem(grad_data, d_pos, dtype_code, g * prod_other);
        }
    }
}
"#
);

pub(crate) const DROPIN_SPECIAL_UNARY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define DROPIN_PI 3.1415926535897932f
#define DROPIN_FRAC_PI_4 0.7853981633974483f
#define DROPIN_EULER_GAMMA 0.5772156649015329f
#define DROPIN_SQRT_2 1.4142135623730951f
#define DROPIN_SQRT_PI 1.7724538509055160f
#define DROPIN_AIRY_C1 0.35502805388781724f
#define DROPIN_AIRY_C2 0.2588194037928068f

static inline float dropin_i0_series_f(float ax) {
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

static inline float dropin_i1_series_f(float ax) {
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

static inline float dropin_i0e_asymp_f(float ax) {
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
    return sum / sqrt(2.0f * DROPIN_PI * ax);
}

static inline float dropin_i1e_asymp_f(float ax) {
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
    return sum / sqrt(2.0f * DROPIN_PI * ax);
}

static inline float dropin_i0_f(float v) {
    if (isnan(v)) return NAN;
    float ax = fabs(v);
    if (isinf(ax)) return INFINITY;
    if (ax <= 12.0f) return dropin_i0_series_f(ax);
    float sc = dropin_i0e_asymp_f(ax);
    float he = exp(0.5f * ax);
    return he * (sc * he);
}

static inline float dropin_i1_f(float v) {
    if (isnan(v)) return NAN;
    if (v == 0.0f) return v;
    float sg = ((as_uint(v) & 0x80000000u) != 0u) ? -1.0f : 1.0f;
    float ax = fabs(v);
    if (isinf(ax)) return sg * INFINITY;
    if (ax <= 12.0f) return sg * dropin_i1_series_f(ax);
    float sc = dropin_i1e_asymp_f(ax);
    float he = exp(0.5f * ax);
    return sg * he * (sc * he);
}

static inline float dropin_k0_small_f(float x) {
    float t = 0.25f * x * x;
    float term = 1.0f;
    float h_k = 0.0f;
    float sum = 0.0f;
    for (int k = 1; k <= 16; ++k) {
        float kf = (float)k;
        term *= t / (kf * kf);
        h_k += 1.0f / kf;
        float next = sum + h_k * term;
        if (next == sum) break;
        sum = next;
    }
    return -(log(0.5f * x) + DROPIN_EULER_GAMMA) * dropin_i0_series_f(x) + sum;
}

static inline float dropin_k1_small_f(float x) {
    float t = 0.25f * x * x;
    float term = 1.0f;
    float h_k = 0.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 16; ++k) {
        float kf = (float)k;
        h_k += 1.0f / kf;
        float h_kp1 = h_k + 1.0f / (kf + 1.0f);
        term *= t / (kf * (kf + 1.0f));
        float next = sum + (h_k + h_kp1) * term;
        if (next == sum) break;
        sum = next;
    }
    return (1.0f / x) + (log(0.5f * x) + DROPIN_EULER_GAMMA) * dropin_i1_series_f(x) - 0.25f * x * sum;
}

static inline float dropin_k0e_large_f(float x) {
    const float H = 0.35f;
    float sum = 0.5f;
    for (int k = 1; k <= 14; ++k) {
        float u = (float)k * H;
        float u2 = u * u;
        sum += exp(-u2) / sqrt(1.0f + (0.5f * u2) / x);
    }
    return (DROPIN_SQRT_2 / sqrt(x)) * H * sum;
}

static inline float dropin_k1e_large_f(float x) {
    const float H = 0.35f;
    float sum = 0.5f;
    for (int k = 1; k <= 14; ++k) {
        float u = (float)k * H;
        float u2 = u * u;
        sum += exp(-u2) * (1.0f + u2 / x) / sqrt(1.0f + (0.5f * u2) / x);
    }
    return (DROPIN_SQRT_2 / sqrt(x)) * H * sum;
}

static inline float dropin_airy_ai_f(float x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x >= 2.0f) {
        float sqrt_x = sqrt(x);
        float zeta = (2.0f / 3.0f) * x * sqrt_x;
        if (zeta > 103.0f) return 0.0f;
        const float H = 0.35f;
        float inv_sqrt_2z = 1.0f / sqrt(2.0f * zeta);
        float sum = 0.5f;
        for (int k = 1; k <= 14; ++k) {
            float u = (float)k * H;
            float u2 = u * u;
            float s = u * inv_sqrt_2z;
            float root = sqrt(1.0f + s * s);
            float r = cbrt(s + root);
            float r2 = r * r;
            float cosh_23 = 0.5f * (r2 + 1.0f / r2);
            sum += exp(-u2) * cosh_23 / root;
        }
        return (exp(-zeta) / (DROPIN_PI * sqrt(sqrt_x))) * H * sum;
    }
    if (x >= -4.5f) {
        float x3 = x * x * x;
        float f_term = 1.0f;
        float g_term = x;
        float sum_hi = DROPIN_AIRY_C1 * f_term - DROPIN_AIRY_C2 * g_term;
        float sum_lo = 0.0f;
        for (int k = 1; k <= 40; ++k) {
            float k3 = (float)(3 * k);
            f_term *= x3 / ((k3 - 1.0f) * k3);
            g_term *= x3 / (k3 * (k3 + 1.0f));
            float delta = DROPIN_AIRY_C1 * f_term - DROPIN_AIRY_C2 * g_term;
            float s_new = sum_hi + delta;
            float v_tmp = s_new - sum_hi;
            float err = (sum_hi - (s_new - v_tmp)) + (delta - v_tmp);
            sum_hi = s_new;
            sum_lo += err;
            if (fabs(f_term) < 1.0e-10f && fabs(g_term) < 1.0e-10f) break;
        }
        return sum_hi + sum_lo;
    }
    float z = -x;
    float sqrt_z = sqrt(z);
    float zeta = (2.0f / 3.0f) * z * sqrt_z;
    float inv_zeta = 1.0f / zeta;
    float p_sum = 1.0f;
    float q_sum = 0.0f;
    float term = 1.0f;
    float prev_abs = INFINITY;
    for (int k = 1; k <= 24; ++k) {
        float kf = (float)k;
        float nt = term * ((6.0f * kf - 5.0f) * (6.0f * kf - 1.0f)) / (72.0f * kf) * inv_zeta;
        float abs_nt = fabs(nt);
        if (abs_nt > prev_abs) break;
        prev_abs = abs_nt;
        term = nt;
        int m = k >> 1;
        float sg = ((m & 1) == 0) ? 1.0f : -1.0f;
        if ((k & 1) == 0) {
            p_sum += sg * term;
        } else {
            q_sum += sg * term;
        }
        if (abs_nt <= 1.0e-8f) break;
    }
    float phase = zeta + DROPIN_FRAC_PI_4;
    return (sin(phase) * p_sum - cos(phase) * q_sum) / (DROPIN_SQRT_PI * sqrt(sqrt_z));
}

static inline float dropin_airy_ai_prime_f(float x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x >= 2.0f) {
        float sqrt_x = sqrt(x);
        float zeta = (2.0f / 3.0f) * x * sqrt_x;
        if (zeta > 103.0f) return 0.0f;
        const float H = 0.35f;
        float inv_sqrt_2z = 1.0f / sqrt(2.0f * zeta);
        float sum = 0.5f;
        for (int k = 1; k <= 14; ++k) {
            float u = (float)k * H;
            float u2 = u * u;
            float s = u * inv_sqrt_2z;
            float root = sqrt(1.0f + s * s);
            float r = cbrt(s + root);
            float r2 = r * r;
            float r4 = r2 * r2;
            float cosh_43 = 0.5f * (r4 + 1.0f / r4);
            sum += exp(-u2) * cosh_43 / root;
        }
        return -(sqrt(sqrt_x) * exp(-zeta) / DROPIN_PI) * H * sum;
    }
    if (x >= -4.0f) {
        float x3 = x * x * x;
        float fp_term = 0.5f * x * x;
        float gp_term = 1.0f;
        float sum_hi = DROPIN_AIRY_C1 * fp_term - DROPIN_AIRY_C2 * gp_term;
        float sum_lo = 0.0f;
        for (int k = 1; k <= 40; ++k) {
            float k3 = (float)(3 * k);
            fp_term *= x3 / (k3 * (k3 + 2.0f));
            gp_term *= x3 / ((k3 - 2.0f) * k3);
            float delta = DROPIN_AIRY_C1 * fp_term - DROPIN_AIRY_C2 * gp_term;
            float s_new = sum_hi + delta;
            float v_tmp = s_new - sum_hi;
            float err = (sum_hi - (s_new - v_tmp)) + (delta - v_tmp);
            sum_hi = s_new;
            sum_lo += err;
            if (fabs(fp_term) < 1.0e-10f && fabs(gp_term) < 1.0e-10f) break;
        }
        return sum_hi + sum_lo;
    }
    float z = -x;
    float sqrt_z = sqrt(z);
    float zeta = (2.0f / 3.0f) * z * sqrt_z;
    float inv_zeta = 1.0f / zeta;
    float p_sum = 1.0f;
    float q_sum = 0.0f;
    float u_term = 1.0f;
    float prev_abs = INFINITY;
    for (int k = 1; k <= 24; ++k) {
        float kf = (float)k;
        float u_next = u_term * ((6.0f * kf - 5.0f) * (6.0f * kf - 1.0f)) / (72.0f * kf) * inv_zeta;
        float v_term = -((6.0f * kf + 1.0f) / (6.0f * kf - 1.0f)) * u_next;
        float abs_vt = fabs(v_term);
        if (abs_vt > prev_abs) break;
        prev_abs = abs_vt;
        u_term = u_next;
        int m = k >> 1;
        float sg = ((m & 1) == 0) ? 1.0f : -1.0f;
        if ((k & 1) == 0) {
            p_sum += sg * v_term;
        } else {
            q_sum += sg * v_term;
        }
        if (abs_vt <= 1.0e-8f) break;
    }
    float phase = zeta + DROPIN_FRAC_PI_4;
    return -(sqrt(sqrt_z) / DROPIN_SQRT_PI) * (cos(phase) * p_sum + sin(phase) * q_sum);
}

__kernel void dropin_special_unary_float(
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
    if (op_code == 0u) {
        res = dropin_i0_f(v);
    } else if (op_code == 1u) {
        res = dropin_i1_f(v);
    } else if (op_code == 2u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = dropin_k0_small_f(v);
        else res = (v > 103.0f) ? 0.0f : (exp(-v) * dropin_k0e_large_f(v));
    } else if (op_code == 3u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = dropin_k1_small_f(v);
        else res = (v > 103.0f) ? 0.0f : (exp(-v) * dropin_k1e_large_f(v));
    } else if (op_code == 4u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = exp(v) * dropin_k0_small_f(v);
        else res = dropin_k0e_large_f(v);
    } else if (op_code == 5u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = exp(v) * dropin_k1_small_f(v);
        else res = dropin_k1e_large_f(v);
    } else if (op_code == 6u) {
        if (isnan(v)) res = NAN;
        else if (isinf(v)) res = 0.0f;
        else if (v == 0.0f) res = 1.0f;
        else if (fabs(v) < 1.0e-3f) {
            float v2 = v * v;
            res = 1.0f - v2 * (1.0f / 6.0f) + (v2 * v2) * (1.0f / 120.0f);
        } else {
            res = sin(v) / v;
        }
    } else if (op_code == 7u) {
        res = dropin_airy_ai_f(v);
    } else {
        res = dropin_airy_ai_prime_f(v);
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(crate) const DROPIN_CHEBYSHEV_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline float dropin_eval_cheb(uint kind_code, float x, long n) {
    if (n < 0L) return 0.0f;
    if (isnan(x)) return NAN;
    if (n == 0L) return 1.0f;

    float u = (kind_code >= 2u) ? (2.0f * x - 1.0f) : x;
    if (isinf(u)) {
        return (u > 0.0f || ((n & 1L) == 0L)) ? INFINITY : -INFINITY;
    }
    float nf = (float)n;
    float odd_neg = ((n & 1L) == 0L) ? 1.0f : -1.0f;

    if (n > 256L) {
        float au = fabs(u);
        if (kind_code == 2u) { // ShiftedT
            if (au <= 1.0f) return cos(nf * acos(u));
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float arg = nf * log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float mag = (arg > 88.0f) ? INFINITY : cosh(arg);
            return (u > 0.0f) ? mag : (odd_neg * mag);
        } else if (kind_code == 3u) { // ShiftedU
            if (au < 1.0f) {
                float th = acos(u);
                float s = sin(th);
                if (fabs(s) > 1.0e-5f) return sin((nf + 1.0f) * th) / s;
                return (u >= 0.0f) ? (nf + 1.0f) : (odd_neg * (nf + 1.0f));
            }
            if (au == 1.0f) return (u > 0.0f) ? (nf + 1.0f) : (odd_neg * (nf + 1.0f));
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 1.0f) * t;
            float mag = (arg > 88.0f) ? INFINITY : (sinh(arg) / sinh(t));
            return (u > 0.0f) ? mag : (odd_neg * mag);
        } else if (kind_code == 0u || kind_code == 4u) { // V / ShiftedV
            if (u == 1.0f) return 1.0f;
            if (u == -1.0f) return odd_neg * (2.0f * nf + 1.0f);
            if (au < 1.0f) {
                float th = acos(u);
                float c = cos(0.5f * th);
                if (fabs(c) > 1.0e-5f) return cos((nf + 0.5f) * th) / c;
                return odd_neg * (2.0f * nf + 1.0f);
            }
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 0.5f) * t;
            if (arg > 88.0f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            return (u > 0.0f) ? (cosh(arg) / cosh(0.5f * t)) : (odd_neg * sinh(arg) / sinh(0.5f * t));
        } else { // W / ShiftedW
            if (u == 1.0f) return 2.0f * nf + 1.0f;
            if (u == -1.0f) return odd_neg;
            if (au < 1.0f) {
                float th = acos(u);
                float s = sin(0.5f * th);
                if (fabs(s) > 1.0e-5f) return sin((nf + 0.5f) * th) / s;
                return 2.0f * nf + 1.0f;
            }
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 0.5f) * t;
            if (arg > 88.0f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            return (u > 0.0f) ? (sinh(arg) / sinh(0.5f * t)) : (odd_neg * cosh(arg) / cosh(0.5f * t));
        }
    }

    float prev2 = 1.0f;
    float prev1;
    if (kind_code == 2u) {
        prev1 = u;
    } else if (kind_code == 3u) {
        prev1 = 2.0f * u;
    } else if (kind_code == 0u || kind_code == 4u) {
        prev1 = 2.0f * u - 1.0f;
    } else {
        prev1 = 2.0f * u + 1.0f;
    }
    if (n == 1L) return prev1;
    float two_u = 2.0f * u;
    int nu = (int)n;
    for (int k = 2; k <= nu; ++k) {
        float curr = two_u * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1;
}

static inline float dropin_eval_cheb_elem(
    const __global uchar* x_buf,
    ulong ix,
    int x_code,
    const __global uchar* n_buf,
    ulong in_idx,
    int n_code,
    uint kind_code
) {
    if (dropin_is_float_code(n_code) != 0) {
        float nf = load_elem(n_buf, in_idx, n_code);
        if (isnan(nf) || isinf(nf)) return NAN;
        if (nf < 0.0f) return 0.0f;
        float xv = load_elem(x_buf, ix, x_code);
        long n;
        if (nf >= 9223372036854775808.0f) n = 9223372036854775807L;
        else if (nf <= -9223372036854775808.0f) n = (-9223372036854775807L - 1L);
        else n = (long)nf;
        return dropin_eval_cheb(kind_code, xv, n);
    }
    long nv = dropin_load_i64(n_buf, in_idx, n_code);
    if (nv < 0L) return 0.0f;
    float xv = load_elem(x_buf, ix, x_code);
    return dropin_eval_cheb(kind_code, xv, nv);
}

__kernel void dropin_chebyshev_dense(
    const __global uchar* x_buf,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const uint kind_code,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float res = dropin_eval_cheb_elem(
        x_buf, (ulong)x_off + gid, x_code,
        n_buf, (ulong)n_off + gid, n_code,
        kind_code
    );
    store_elem(out, gid, x_code, res);
}

__kernel void dropin_chebyshev_bcast(
    const __global uchar* x_buf,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint x_off,
    const uint n_off,
    const uint kind_code,
    const int x_code,
    const int n_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint ns0, const uint ns1, const uint ns2, const uint ns3,
    const uint ns4, const uint ns5, const uint ns6, const uint ns7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint x_s[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint n_s[8] = {ns0, ns1, ns2, ns3, ns4, ns5, ns6, ns7};

    ulong rem = gid;
    ulong ix = (ulong)x_off;
    ulong in_idx = (ulong)n_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ix += c * (ulong)x_s[d];
        in_idx += c * (ulong)n_s[d];
    }
    float res = dropin_eval_cheb_elem(x_buf, ix, x_code, n_buf, in_idx, n_code, kind_code);
    store_elem(out, gid, x_code, res);
}
"#
);
