use crate::igpu::kernels::dtype_conv_header_str;

pub(crate) const CUMEXTREMUM_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cumextremum_fwd_any(
    const __global uchar* x,
    __global uchar* vals_out,
    __global long* idx_out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_max,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;
    ulong base_in = (ulong)x_off + base_out;

    if (dtype_code <= 2) {
        float best = load_elem(x, base_in, dtype_code);
        long best_idx = 0L;
        store_elem(vals_out, base_out, dtype_code, best);
        idx_out[base_out] = 0L;
        for (uint k = 1u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            float v = load_elem(x, base_in + step, dtype_code);
            if (!isnan(best)) {
                if (isnan(v)) {
                    best = v;
                    best_idx = (long)k;
                } else if ((is_max != 0u && v >= best) || (is_max == 0u && v <= best)) {
                    best = v;
                    best_idx = (long)k;
                }
            }
            store_elem(vals_out, base_out + step, dtype_code, best);
            idx_out[base_out + step] = best_idx;
        }
    } else {
        long best = load_int_i64(x, base_in, dtype_code);
        long best_idx = 0L;
        store_int_i64(vals_out, base_out, dtype_code, best);
        idx_out[base_out] = 0L;
        for (uint k = 1u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            long v = load_int_i64(x, base_in + step, dtype_code);
            int c = cmp_int_any(v, dtype_code, best, dtype_code);
            if ((is_max != 0u && c >= 0) || (is_max == 0u && c <= 0)) {
                best = v;
                best_idx = (long)k;
            }
            store_int_i64(vals_out, base_out + step, dtype_code, best);
            idx_out[base_out + step] = best_idx;
        }
    }
}
"#
);

pub(crate) const CUMEXTREMUM_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cumextremum_bwd_f32acc(
    const __global uchar* grad_values,
    const __global uchar* indices,
    __global float* grad_acc,
    volatile __global uint* oob_flag,
    const uint g_off,
    const uint i_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = base_out + (ulong)k * (ulong)inner;
        long idx = load_index(indices, (ulong)i_off + pos, idx_is_i64);
        if (idx < 0L || idx >= (long)axis_len) {
            atomic_or(oob_flag, 1u);
            continue;
        }
        float g = load_elem(grad_values, (ulong)g_off + pos, dtype_code);
        ulong dst = base_out + (ulong)idx * (ulong)inner;
        grad_acc[dst] += g;
    }
}
"#
);

pub(crate) const LOGCUMSUMEXP_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void logcumsumexp_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;
    ulong base_in = (ulong)x_off + base_out;

    float m = load_elem(x, base_in, dtype_code);
    float s_m1 = 0.0f;
    store_elem(out, base_out, dtype_code, m);

    for (uint k = 1u; k < axis_len; ++k) {
        ulong step = (ulong)k * (ulong)inner;
        float v = load_elem(x, base_in + step, dtype_code);
        float y;
        if (isnan(m) || isnan(v)) {
            m = NAN;
            y = NAN;
        } else if (m == INFINITY || v == INFINITY) {
            m = INFINITY;
            y = INFINITY;
        } else if (v == -INFINITY) {
            y = (m == -INFINITY) ? -INFINITY : (m + log1p(s_m1));
        } else if (m == -INFINITY) {
            m = v;
            s_m1 = 0.0f;
            y = v;
        } else if (v > m) {
            s_m1 = (1.0f + s_m1) * exp(m - v);
            m = v;
            y = m + log1p(s_m1);
        } else {
            s_m1 += exp(v - m);
            y = m + log1p(s_m1);
        }
        store_elem(out, base_out + step, dtype_code, y);
    }
}
"#
);

pub(crate) const LOGCUMSUMEXP_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void logcumsumexp_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* out_fwd,
    __global uchar* grad_in,
    const uint g_off,
    const uint x_off,
    const uint o_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (gid >= total) return;

    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base_out = o * (ulong)axis_len * (ulong)inner + i;

    float acc_m = -INFINITY;
    float acc_s = 0.0f;
    uint saw_pos_inf_nz = 0u;
    uint saw_neg_inf_nz = 0u;

    for (int k = (int)axis_len - 1; k >= 0; --k) {
        ulong pos = base_out + (ulong)k * (ulong)inner;
        float g = load_elem(grad_out, (ulong)g_off + pos, dtype_code);
        float xv = load_elem(x, (ulong)x_off + pos, dtype_code);
        float yv = load_elem(out_fwd, (ulong)o_off + pos, dtype_code);

        if (isnan(g) || isnan(yv)) {
            acc_m = NAN;
            acc_s = NAN;
        } else if (!isnan(acc_m)) {
            float e = -yv;
            if (e == -INFINITY) {
                if (isinf(g)) {
                    acc_m = NAN;
                    acc_s = NAN;
                }
                if (g != 0.0f) {
                    saw_pos_inf_nz = 1u;
                }
            } else if (g != 0.0f) {
                if (e == INFINITY) {
                    saw_neg_inf_nz = 1u;
                }
                if (acc_s == 0.0f || acc_m == -INFINITY) {
                    acc_m = e;
                    acc_s = g;
                } else if (e == INFINITY) {
                    if (acc_m == INFINITY) {
                        acc_s += g;
                    } else {
                        acc_m = INFINITY;
                        acc_s = g;
                    }
                } else if (acc_m == INFINITY) {
                    // Finite term negligible next to +inf shift.
                } else if (e > acc_m) {
                    acc_s = acc_s * exp(acc_m - e) + g;
                    acc_m = e;
                } else {
                    acc_s += g * exp(e - acc_m);
                }
            }
        }

        float gi;
        if (isnan(acc_m) || isnan(acc_s) || isnan(xv)
            || (xv == INFINITY && saw_pos_inf_nz != 0u)
            || (xv == -INFINITY && saw_neg_inf_nz != 0u)) {
            gi = NAN;
        } else if (acc_s == 0.0f) {
            gi = 0.0f;
        } else if (xv == -INFINITY && acc_m < INFINITY) {
            gi = 0.0f;
        } else {
            gi = acc_s * exp(xv + acc_m);
        }
        store_elem(grad_in, pos, dtype_code, gi);
    }
}
"#
);

pub(crate) const COMP_FLOAT_BIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float fire_nextafter_f32(float a, float b) {
    if (isnan(a) || isnan(b)) return NAN;
    if (a == b) return b;
    uint ab = as_uint(a);
    if (a == 0.0f) {
        return (b > 0.0f) ? as_float(1u) : as_float(0x80000001u);
    }
    int away = ((a > 0.0f && b > a) || (a < 0.0f && b < a)) ? 1 : 0;
    return as_float(away != 0 ? (ab + 1u) : (ab - 1u));
}

static inline ushort fire_nextafter_u16(ushort a_bits, ushort b_bits, ushort exp_inf, ushort qnan) {
    ushort a_abs = (ushort)(a_bits & (ushort)0x7FFFu);
    ushort b_abs = (ushort)(b_bits & (ushort)0x7FFFu);
    if (a_abs > exp_inf || b_abs > exp_inf) return qnan;
    if (a_bits == b_bits || (a_abs == (ushort)0u && b_abs == (ushort)0u)) return b_bits;
    if (a_abs == (ushort)0u) {
        return ((b_bits & (ushort)0x8000u) != (ushort)0u) ? (ushort)0x8001u : (ushort)0x0001u;
    }
    int a_neg = ((a_bits & (ushort)0x8000u) != (ushort)0u) ? 1 : 0;
    int b_neg = ((b_bits & (ushort)0x8000u) != (ushort)0u) ? 1 : 0;
    int a_gt_b;
    if (a_neg != b_neg) {
        a_gt_b = (a_neg == 0) ? 1 : 0;
    } else if (a_neg != 0) {
        a_gt_b = (a_abs < b_abs) ? 1 : 0;
    } else {
        a_gt_b = (a_abs > b_abs) ? 1 : 0;
    }
    int away = ((a_neg == 0 && a_gt_b == 0) || (a_neg != 0 && a_gt_b != 0)) ? 1 : 0;
    return (ushort)(away != 0 ? (a_bits + (ushort)1u) : (a_bits - (ushort)1u));
}

static inline void eval_store_comp_float_bin(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    ulong pos_a,
    ulong pos_b,
    ulong out_pos,
    uint op_code,
    int dtype_code
) {
    if (op_code == 2u) {
        // Nextafter exact in input dtype (F32 / F16 / BF16)
        if (dtype_code == 0) {
            float av = ((const __global float*)a)[pos_a];
            float bv = ((const __global float*)b)[pos_b];
            ((__global float*)out)[out_pos] = fire_nextafter_f32(av, bv);
        } else if (dtype_code == 1) {
            ushort ab = ((const __global ushort*)a)[pos_a];
            ushort bb = ((const __global ushort*)b)[pos_b];
            ((__global ushort*)out)[out_pos] = fire_nextafter_u16(ab, bb, (ushort)0x7C00u, (ushort)0x7E00u);
        } else {
            ushort ab = ((const __global ushort*)a)[pos_a];
            ushort bb = ((const __global ushort*)b)[pos_b];
            ((__global ushort*)out)[out_pos] = fire_nextafter_u16(ab, bb, (ushort)0x7F80u, (ushort)0x7FC0u);
        }
        return;
    }
    float av = load_elem(a, pos_a, dtype_code);
    float bv = load_elem(b, pos_b, dtype_code);
    float res;
    if (op_code == 0u) {
        if (isinf(av) || isinf(bv)) {
            res = INFINITY;
        } else if (isnan(av) || isnan(bv)) {
            res = NAN;
        } else {
            res = hypot(av, bv);
        }
    } else if (op_code == 1u) {
        res = as_float((as_uint(av) & 0x7FFFFFFFu) | (as_uint(bv) & 0x80000000u));
    } else {
        // Heaviside
        if (isnan(av)) {
            res = NAN;
        } else if (av < 0.0f) {
            res = 0.0f;
        } else if (av > 0.0f) {
            res = 1.0f;
        } else {
            res = bv;
        }
    }
    store_elem(out, out_pos, dtype_code, res);
}

__kernel void comp_float_bin_dense(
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
    eval_store_comp_float_bin(a, b, out, (ulong)a_off + gid, (ulong)b_off + gid, gid, op_code, dtype_code);
}

__kernel void comp_float_bin_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint ast[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint bst[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong pos_a = (ulong)a_off;
    ulong pos_b = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_a += coord * (ulong)ast[i];
        pos_b += coord * (ulong)bst[i];
    }
    eval_store_comp_float_bin(a, b, out, pos_a, pos_b, gid, op_code, dtype_code);
}
"#
);

pub(crate) const FREXP_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void frexp_float(
    const __global uchar* x,
    __global uchar* mant_out,
    __global int* exp_out,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;

    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    uint bits = as_uint(v);
    uint sign = bits & 0x80000000u;
    int exp = (int)((bits >> 23u) & 0xFFu);
    uint frac = bits & 0x007FFFFFu;

    float mant;
    int out_exp;
    if (exp == 0xFF || (exp == 0 && frac == 0u)) {
        mant = v;
        out_exp = 0;
    } else if (exp == 0) {
        // Subnormal: multiply by 2^24 to normalize.
        float scaled = v * 16777216.0f;
        uint sbits = as_uint(scaled);
        int sexp = (int)((sbits >> 23u) & 0xFFu);
        uint sfrac = sbits & 0x007FFFFFu;
        mant = as_float(sign | (126u << 23u) | sfrac);
        out_exp = sexp - 126 - 24;
    } else {
        mant = as_float(sign | (126u << 23u) | frac);
        out_exp = exp - 126;
    }
    store_elem(mant_out, gid, dtype_code, mant);
    exp_out[gid] = out_exp;
}
"#
);

pub(crate) const LDEXP_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float fire_ldexp_f32(float x, long e) {
    if (isnan(x) || isinf(x) || x == 0.0f || e == 0L) return x;
    uint bits = as_uint(x);
    uint sign = bits & 0x80000000u;
    int k = (int)((bits >> 23u) & 0xFFu);
    if (k == 0) {
        // Normalize subnormal losslessly by multiplying by 2^24.
        x *= 16777216.0f;
        bits = as_uint(x);
        k = (int)((bits >> 23u) & 0xFFu) - 24;
    }
    uint frac = bits & 0x007FFFFFu;
    if (e > 512L) e = 512L;
    if (e < -512L) e = -512L;
    int new_k = k + (int)e;
    if (new_k >= 255) {
        return as_float(sign | 0x7F800000u);
    }
    if (new_k >= 1) {
        return as_float(sign | ((uint)new_k << 23u) | frac);
    }
    if (new_k < -25) {
        return as_float(sign);
    }
    // Single subnormal rounding: place in guaranteed normal range `new_k + 26 in 1..=26`,
    // then perform exactly one multiply by 2^-26.
    float norm = as_float(sign | ((uint)(new_k + 26) << 23u) | frac);
    return norm * as_float((uint)(127 - 26) << 23u);
}

__kernel void ldexp_dense(
    const __global uchar* x,
    const __global uchar* exp_buf,
    __global uchar* out,
    const uint x_off,
    const uint e_off,
    const uint numel,
    const int x_dtype,
    const int e_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float xv = load_elem(x, (ulong)x_off + gid, x_dtype);
    long ev = load_int_i64(exp_buf, (ulong)e_off + gid, e_dtype);
    if (e_dtype == 13) {
        ulong ue = (ulong)ev;
        ev = (ue > 512UL) ? 512L : (long)ue;
    }
    store_elem(out, gid, x_dtype, fire_ldexp_f32(xv, ev));
}

__kernel void ldexp_bcast(
    const __global uchar* x,
    const __global uchar* exp_buf,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint x_off,
    const uint e_off,
    const int x_dtype,
    const int e_dtype,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint es0, const uint es1, const uint es2, const uint es3,
    const uint es4, const uint es5, const uint es6, const uint es7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint xst[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint est[8] = {es0, es1, es2, es3, es4, es5, es6, es7};

    ulong rem = gid;
    ulong pos_x = (ulong)x_off;
    ulong pos_e = (ulong)e_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_x += coord * (ulong)xst[i];
        pos_e += coord * (ulong)est[i];
    }
    float xv = load_elem(x, pos_x, x_dtype);
    long ev = load_int_i64(exp_buf, pos_e, e_dtype);
    if (e_dtype == 13) {
        ulong ue = (ulong)ev;
        ev = (ue > 512UL) ? 512L : (long)ue;
    }
    store_elem(out, gid, x_dtype, fire_ldexp_f32(xv, ev));
}
"#
);

pub(crate) const COMP_INT_BIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline ulong fire_abs_to_u64(long v, int dtype_code) {
    if (dtype_code == 4) {
        char c = (char)v;
        return (c < (char)0) ? (ulong)(-(int)c) : (ulong)(int)c;
    } else if (dtype_code == 5) {
        return (ulong)(uchar)v;
    } else if (dtype_code == 10) {
        short s = (short)v;
        return (s < (short)0) ? (ulong)(-(int)s) : (ulong)(int)s;
    } else if (dtype_code == 11) {
        return (ulong)(ushort)v;
    } else if (dtype_code == 3) {
        int x = (int)v;
        return (x < 0) ? (ulong)(-(long)x) : (ulong)(long)x;
    } else if (dtype_code == 12) {
        return (ulong)(uint)v;
    } else if (dtype_code == 13) {
        return (ulong)v;
    } else {
        return (v < 0L) ? (0UL - (ulong)v) : (ulong)v;
    }
}

static inline ulong fire_gcd_u64(ulong a, ulong b) {
    while (b != 0UL) {
        ulong t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline long eval_comp_int_bin(long a, long b, uint op_code, int dtype_code) {
    if (op_code == 0u) {
        return (long)fire_gcd_u64(fire_abs_to_u64(a, dtype_code), fire_abs_to_u64(b, dtype_code));
    } else if (op_code == 1u) {
        ulong ua = fire_abs_to_u64(a, dtype_code);
        ulong ub = fire_abs_to_u64(b, dtype_code);
        if (ua == 0UL || ub == 0UL) return 0L;
        ulong g = fire_gcd_u64(ua, ub);
        return (long)((ua / g) * ub);
    } else if (op_code == 2u) {
        return (dtype_code == 6) ? (((a != 0L) && (b != 0L)) ? 1L : 0L) : (a & b);
    } else if (op_code == 3u) {
        return (dtype_code == 6) ? (((a != 0L) || (b != 0L)) ? 1L : 0L) : (a | b);
    } else if (op_code == 4u) {
        return (dtype_code == 6) ? (((a != 0L) != (b != 0L)) ? 1L : 0L) : (a ^ b);
    } else if (op_code == 5u) {
        // BitwiseLeftShift (cast to unsigned before shift to avoid UB)
        if (dtype_code == 4) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(char)((uchar)((char)a) << (uint)b);
        } else if (dtype_code == 5) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(uchar)(((uchar)a) << (uint)b);
        } else if (dtype_code == 10) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(short)((ushort)((short)a) << (uint)b);
        } else if (dtype_code == 11) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(ushort)(((ushort)a) << (uint)b);
        } else if (dtype_code == 3) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(int)(((uint)(int)a) << (uint)b);
        } else if (dtype_code == 12) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(ulong)(((uint)a) << (uint)b);
        } else if (dtype_code == 13) {
            if ((ulong)b >= 64UL) return 0L;
            return (long)(((ulong)a) << (uint)(ulong)b);
        } else {
            if (b < 0L || b >= 64L) return 0L;
            return (long)(((ulong)a) << (uint)b);
        }
    } else if (op_code == 6u) {
        // BitwiseRightShift (arithmetic on signed I8/I16/I32/I64 clamping <0 or >=bitwidth to bitwidth-1; logical on U8/U16/U32/U64)
        if (dtype_code == 4) {
            char x = (char)a;
            if (b < 0L || b >= 8L) return (x < (char)0) ? -1L : 0L;
            return (long)(char)(x >> (int)b);
        } else if (dtype_code == 5) {
            if (b < 0L || b >= 8L) return 0L;
            return (long)(uchar)(((uchar)a) >> (uint)b);
        } else if (dtype_code == 10) {
            short x = (short)a;
            if (b < 0L || b >= 16L) return (x < (short)0) ? -1L : 0L;
            return (long)(short)(x >> (int)b);
        } else if (dtype_code == 11) {
            if (b < 0L || b >= 16L) return 0L;
            return (long)(ushort)(((ushort)a) >> (uint)b);
        } else if (dtype_code == 3) {
            int x = (int)a;
            if (b < 0L || b >= 32L) return (x < 0) ? -1L : 0L;
            return (long)(x >> (int)b);
        } else if (dtype_code == 12) {
            if (b < 0L || b >= 32L) return 0L;
            return (long)(ulong)(((uint)a) >> (uint)b);
        } else if (dtype_code == 13) {
            if ((ulong)b >= 64UL) return 0L;
            return (long)(((ulong)a) >> (uint)(ulong)b);
        } else {
            if (b < 0L || b >= 64L) return (a < 0L) ? -1L : 0L;
            return a >> (int)b;
        }
    } else {
        // Exact two's-complement wrapping subtraction (`a.wrapping_sub(b)`) via unsigned arithmetic.
        return (long)((ulong)a - (ulong)b);
    }
}

__kernel void comp_int_bin_dense(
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
    long av = load_int_i64(a, (ulong)a_off + gid, dtype_code);
    long bv = load_int_i64(b, (ulong)b_off + gid, dtype_code);
    store_int_i64(out, gid, dtype_code, eval_comp_int_bin(av, bv, op_code, dtype_code));
}

__kernel void comp_int_bin_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint ast[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint bst[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong pos_a = (ulong)a_off;
    ulong pos_b = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong coord = rem % (ulong)dims[i];
        rem /= (ulong)dims[i];
        pos_a += coord * (ulong)ast[i];
        pos_b += coord * (ulong)bst[i];
    }
    long av = load_int_i64(a, pos_a, dtype_code);
    long bv = load_int_i64(b, pos_b, dtype_code);
    store_int_i64(out, gid, dtype_code, eval_comp_int_bin(av, bv, op_code, dtype_code));
}
"#
);

pub(crate) const BITWISE_NOT_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void bitwise_not_any(
    const __global uchar* a,
    __global uchar* out,
    const uint a_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = load_int_i64(a, (ulong)a_off + gid, dtype_code);
    long res = (dtype_code == 6) ? ((v == 0L) ? 1L : 0L) : (~v);
    store_int_i64(out, gid, dtype_code, res);
}
"#
);
