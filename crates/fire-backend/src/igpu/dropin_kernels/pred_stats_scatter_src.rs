use crate::igpu::kernels::dtype_conv_header_str;

pub(crate) const DROPIN_PRED_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void dropin_pred_any(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong idx = (ulong)x_off + gid;
    uchar res = (uchar)0u;
    if (dropin_is_float_code(dtype_code) != 0) {
        float v = load_elem(x, idx, dtype_code);
        if (op_code == 0u) {
            res = isfinite(v) ? (uchar)1u : (uchar)0u;
        } else if (op_code == 1u) {
            res = (isinf(v) && v > 0.0f) ? (uchar)1u : (uchar)0u;
        } else if (op_code == 2u) {
            res = (isinf(v) && v < 0.0f) ? (uchar)1u : (uchar)0u;
        } else {
            res = ((as_uint(v) & 0x80000000u) != 0u) ? (uchar)1u : (uchar)0u;
        }
    } else {
        if (op_code == 0u) {
            res = (uchar)1u;
        } else if (op_code == 3u) {
            if (dtype_code == 5 || dtype_code == 6) {
                res = (uchar)0u;
            } else {
                long iv = dropin_load_i64(x, idx, dtype_code);
                res = (iv < 0L) ? (uchar)1u : (uchar)0u;
            }
        } else {
            res = (uchar)0u;
        }
    }
    out[gid] = res;
}
"#
);

pub(crate) const LOGICAL_XOR_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline uint dropin_truthy(const __global uchar* buf, ulong idx, int code) {
    if (dropin_is_float_code(code) != 0) {
        return (load_elem(buf, idx, code) != 0.0f) ? 1u : 0u;
    }
    return (dropin_load_i64(buf, idx, code) != 0L) ? 1u : 0u;
}

__kernel void logical_xor_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const int a_code,
    const int b_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint ta = dropin_truthy(a, (ulong)a_off + gid, a_code);
    uint tb = dropin_truthy(b, (ulong)b_off + gid, b_code);
    out[gid] = (uchar)(ta ^ tb);
}

__kernel void logical_xor_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const int a_code,
    const int b_code,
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
    uint a_s[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint b_s[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ia += c * (ulong)a_s[d];
        ib += c * (ulong)b_s[d];
    }
    uint ta = dropin_truthy(a, ia, a_code);
    uint tb = dropin_truthy(b, ib, b_code);
    out[gid] = (uchar)(ta ^ tb);
}
"#
);

pub(crate) const ISCLOSE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline float2 dropin_two_sum(float a, float b) {
    float s = a + b;
    if (isinf(s) || isnan(s)) return (float2)(s, 0.0f);
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return (float2)(s, e);
}

static inline float2 dropin_dd_add(float2 acc, float x) {
    float2 se = dropin_two_sum(acc.x, x);
    if (isinf(se.x) || isnan(se.x)) return (float2)(se.x, 0.0f);
    return dropin_two_sum(se.x, acc.y + se.y);
}

static inline uchar dropin_eval_isclose(
    const __global uchar* a,
    ulong ia,
    int a_code,
    const __global uchar* b,
    ulong ib,
    int b_code,
    float rtol,
    float atol,
    uint equal_nan
) {
    if (dropin_is_float_code(a_code) == 0 && dropin_is_float_code(b_code) == 0) {
        uint diff_hi = 0u;
        ulong diff_lo = 0UL;
        ulong abs_b = 0UL;
        if (a_code == 10 && b_code == 10) {
            ulong au = ((const __global ulong*)a)[ia];
            ulong bu = ((const __global ulong*)b)[ib];
            if (au == bu) return (uchar)1u;
            diff_lo = (au >= bu) ? (au - bu) : (bu - au);
            abs_b = bu;
        } else if (a_code == 10) {
            ulong au = ((const __global ulong*)a)[ia];
            long bi = dropin_load_i64(b, ib, b_code);
            if (bi >= 0L) {
                ulong bu = (ulong)bi;
                if (au == bu) return (uchar)1u;
                diff_lo = (au >= bu) ? (au - bu) : (bu - au);
                abs_b = bu;
            } else {
                ulong bu_abs = 0UL - (ulong)bi;
                diff_lo = au + bu_abs;
                diff_hi = (diff_lo < au) ? 1u : 0u;
                abs_b = bu_abs;
            }
        } else if (b_code == 10) {
            long ai = dropin_load_i64(a, ia, a_code);
            ulong bu = ((const __global ulong*)b)[ib];
            abs_b = bu;
            if (ai >= 0L) {
                ulong au = (ulong)ai;
                if (au == bu) return (uchar)1u;
                diff_lo = (au >= bu) ? (au - bu) : (bu - au);
            } else {
                ulong au_abs = 0UL - (ulong)ai;
                diff_lo = bu + au_abs;
                diff_hi = (diff_lo < bu) ? 1u : 0u;
            }
        } else {
            long ai = dropin_load_i64(a, ia, a_code);
            long bi = dropin_load_i64(b, ib, b_code);
            if (ai == bi) return (uchar)1u;
            diff_lo = (ai >= bi) ? ((ulong)ai - (ulong)bi) : ((ulong)bi - (ulong)ai);
            abs_b = (bi >= 0L) ? (ulong)bi : (0UL - (ulong)bi);
        }
        if (isinf(rtol)) {
            return (abs_b > 0UL) ? (uchar)1u : (uchar)0u;
        }
        if (rtol == 0.0f || abs_b == 0UL) {
            if (isinf(atol) || atol >= 36893488147419103232.0f) return (uchar)1u;
            if (diff_hi == 0u) {
                if (atol >= 18446744073709551616.0f) return (uchar)1u;
                return (diff_lo <= (ulong)floor(atol)) ? (uchar)1u : (uchar)0u;
            }
            if (atol < 18446744073709551616.0f) return (uchar)0u;
            ulong rem_atol = (ulong)(atol - 18446744073709551616.0f);
            return (diff_lo <= rem_atol) ? (uchar)1u : (uchar)0u;
        }
        ulong b_lo = abs_b & 0x3FFFFFUL;
        ulong b_mid = (abs_b >> 22) & 0x3FFFFFUL;
        ulong b_hi = abs_b >> 44;
        float p_hi = rtol * ((float)b_hi * 17592186044416.0f);
        float p_mid = rtol * ((float)b_mid * 4194304.0f);
        float p_lo = rtol * (float)b_lo;
        float2 acc = dropin_two_sum(p_hi, p_mid);
        acc = dropin_dd_add(acc, p_lo);
        acc = dropin_dd_add(acc, atol);
        if (isnan(acc.x)) return (uchar)0u;
        if (isinf(acc.x) || acc.x >= 36893488147419103232.0f) return (uchar)1u;
        uint bound_hi = 0u;
        ulong bound_lo = 0UL;
        float frac_x = 0.0f;
        if (acc.x >= 18446744073709551616.0f) {
            bound_hi = 1u;
            bound_lo = (ulong)(acc.x - 18446744073709551616.0f);
        } else {
            float f_hi = floor(acc.x);
            bound_lo = (ulong)f_hi;
            frac_x = acc.x - f_hi;
        }
        float rem = frac_x + acc.y;
        float f_rem = floor(rem);
        if (f_rem >= 0.0f) {
            if (isinf(f_rem) || f_rem >= 18446744073709551616.0f) return (uchar)1u;
            ulong add_u = (ulong)f_rem;
            ulong new_lo = bound_lo + add_u;
            if (new_lo < bound_lo) {
                bound_hi += 1u;
            }
            bound_lo = new_lo;
        } else {
            float sub_f = -f_rem;
            if (isinf(sub_f) || sub_f >= 18446744073709551616.0f) return (uchar)0u;
            ulong sub_u = (ulong)sub_f;
            if (sub_u <= bound_lo) {
                bound_lo -= sub_u;
            } else if (bound_hi > 0u) {
                bound_hi -= 1u;
                bound_lo = bound_lo - sub_u;
            } else {
                return (uchar)0u;
            }
        }
        return (diff_hi < bound_hi || (diff_hi == bound_hi && diff_lo <= bound_lo))
            ? (uchar)1u
            : (uchar)0u;
    }
    float av = dropin_load_any_f32(a, ia, a_code);
    float bv = dropin_load_any_f32(b, ib, b_code);
    if (equal_nan != 0u && isnan(av) && isnan(bv)) return (uchar)1u;
    if (av == bv) return (uchar)1u;
    if (isfinite(av) && isfinite(bv)) {
        return (fabs(av - bv) <= (atol + rtol * fabs(bv))) ? (uchar)1u : (uchar)0u;
    }
    return (uchar)0u;
}

__kernel void isclose_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const float rtol,
    const float atol,
    const uint equal_nan,
    const int a_code,
    const int b_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    out[gid] = dropin_eval_isclose(
        a, (ulong)a_off + gid, a_code,
        b, (ulong)b_off + gid, b_code,
        rtol, atol, equal_nan
    );
}

__kernel void isclose_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const float rtol,
    const float atol,
    const uint equal_nan,
    const int a_code,
    const int b_code,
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
    uint a_s[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint b_s[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};

    ulong rem = gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ia += c * (ulong)a_s[d];
        ib += c * (ulong)b_s[d];
    }
    out[gid] = dropin_eval_isclose(a, ia, a_code, b, ib, b_code, rtol, atol, equal_nan);
}
"#
);

pub(crate) const ORDER_STATS_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline int pair_lt_f32(float va, uint ia, float vb, uint ib) {
    int na = isnan(va);
    int nb = isnan(vb);
    if (na != nb) return nb;
    if (na != 0) return (ia < ib) ? 1 : 0;
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

static inline void sift_down_pairs_f32(
    __global float* vals,
    __global uint* idxs,
    ulong base,
    uint start,
    uint end_excl
) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        float sv = vals[base + (ulong)swap_idx];
        uint si = idxs[base + (ulong)swap_idx];

        float cv = vals[base + (ulong)child];
        uint ci = idxs[base + (ulong)child];
        if (pair_lt_f32(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            float rv = vals[base + (ulong)right];
            uint ri = idxs[base + (ulong)right];
            if (pair_lt_f32(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + (ulong)root];
        uint ti = idxs[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        idxs[base + (ulong)root] = idxs[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        idxs[base + (ulong)swap_idx] = ti;
        root = swap_idx;
    }
}

static inline void heapsort_pairs_f32(
    __global float* vals,
    __global uint* idxs,
    ulong base,
    uint n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_pairs_f32(vals, idxs, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        float tv = vals[base];
        uint ti = idxs[base];
        vals[base] = vals[base + (ulong)end];
        idxs[base] = idxs[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        idxs[base + (ulong)end] = ti;
        sift_down_pairs_f32(vals, idxs, base, 0u, end);
    }
}

static inline int pair_lt_i64(long va, uint ia, long vb, uint ib) {
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

static inline void sift_down_pairs_i64(
    __global long* vals,
    __global uint* idxs,
    ulong base,
    uint start,
    uint end_excl
) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        long sv = vals[base + (ulong)swap_idx];
        uint si = idxs[base + (ulong)swap_idx];

        long cv = vals[base + (ulong)child];
        uint ci = idxs[base + (ulong)child];
        if (pair_lt_i64(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            long rv = vals[base + (ulong)right];
            uint ri = idxs[base + (ulong)right];
            if (pair_lt_i64(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        long tv = vals[base + (ulong)root];
        uint ti = idxs[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        idxs[base + (ulong)root] = idxs[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        idxs[base + (ulong)swap_idx] = ti;
        root = swap_idx;
    }
}

static inline void heapsort_pairs_i64(
    __global long* vals,
    __global uint* idxs,
    ulong base,
    uint n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_pairs_i64(vals, idxs, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        long tv = vals[base];
        uint ti = idxs[base];
        vals[base] = vals[base + (ulong)end];
        idxs[base] = idxs[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        idxs[base + (ulong)end] = ti;
        sift_down_pairs_i64(vals, idxs, base, 0u, end);
    }
}

static inline void sift_down_vals_f32(__global float* vals, ulong base, uint start, uint end_excl) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        float sv = vals[base + (ulong)swap_idx];
        float cv = vals[base + (ulong)child];
        if (sv < cv) {
            swap_idx = child;
            sv = cv;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            float rv = vals[base + (ulong)right];
            if (sv < rv) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        root = swap_idx;
    }
}

static inline void heapsort_vals_f32(__global float* vals, ulong base, uint n) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_vals_f32(vals, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        float tv = vals[base];
        vals[base] = vals[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        sift_down_vals_f32(vals, base, 0u, end);
    }
}

__kernel void median_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint ignore_nan,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    uint valid = 0u;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(v)) {
            if (ignore_nan == 0u) {
                store_elem(out_v, sid, dtype_code, NAN);
                out_i[sid] = (long)k;
                return;
            }
        } else {
            scratch_v[s_base + (ulong)valid] = v;
            scratch_i[s_base + (ulong)valid] = k;
            valid += 1u;
        }
    }
    if (valid == 0u) {
        store_elem(out_v, sid, dtype_code, NAN);
        out_i[sid] = 0L;
        return;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, valid);
    uint mid = (valid - 1u) >> 1u;
    store_elem(out_v, sid, dtype_code, scratch_v[s_base + (ulong)mid]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)mid];
}

__kernel void median_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);
    uint mid = (axis_len - 1u) >> 1u;
    dropin_store_i64(out_v, sid, dtype_code, scratch_v[s_base + (ulong)mid]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)mid];
}

__kernel void kthvalue_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint target_idx,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = load_elem(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, axis_len);
    store_elem(out_v, sid, dtype_code, scratch_v[s_base + (ulong)target_idx]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)target_idx];
}

__kernel void kthvalue_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint target_idx,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);
    dropin_store_i64(out_v, sid, dtype_code, scratch_v[s_base + (ulong)target_idx]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)target_idx];
}

__kernel void mode_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = load_elem(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, axis_len);

    uint best_count = 0u;
    float best_val = scratch_v[s_base];
    uint best_idx = scratch_i[s_base];
    uint p = 0u;
    while (p < axis_len) {
        float cur_v = scratch_v[s_base + (ulong)p];
        uint last_idx = scratch_i[s_base + (ulong)p];
        uint cnt = 1u;
        if (!isnan(cur_v)) {
            while (p + cnt < axis_len && scratch_v[s_base + (ulong)(p + cnt)] == cur_v) {
                last_idx = scratch_i[s_base + (ulong)(p + cnt)];
                cnt += 1u;
            }
        }
        if (cnt > best_count) {
            best_count = cnt;
            best_val = cur_v;
            best_idx = last_idx;
        }
        p += cnt;
    }
    store_elem(out_v, sid, dtype_code, best_val);
    out_i[sid] = (long)best_idx;
}

__kernel void mode_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);

    uint best_count = 0u;
    long best_val = scratch_v[s_base];
    uint best_idx = scratch_i[s_base];
    uint p = 0u;
    while (p < axis_len) {
        long cur_v = scratch_v[s_base + (ulong)p];
        uint last_idx = scratch_i[s_base + (ulong)p];
        uint cnt = 1u;
        while (p + cnt < axis_len && scratch_v[s_base + (ulong)(p + cnt)] == cur_v) {
            last_idx = scratch_i[s_base + (ulong)(p + cnt)];
            cnt += 1u;
        }
        if (cnt > best_count) {
            best_count = cnt;
            best_val = cur_v;
            best_idx = last_idx;
        }
        p += cnt;
    }
    dropin_store_i64(out_v, sid, dtype_code, best_val);
    out_i[sid] = (long)best_idx;
}

__kernel void quantile_dim_f32(
    const __global uchar* x,
    const __global float* qs,
    __global float* scratch_v,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint num_qs,
    const uint interp_code,
    const uint ignore_nan,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    uint valid = 0u;
    int saw_nan = 0;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(v)) {
            saw_nan = 1;
            if (ignore_nan == 0u) break;
        } else {
            scratch_v[s_base + (ulong)valid] = v;
            valid += 1u;
        }
    }
    if ((ignore_nan == 0u && saw_nan != 0) || valid == 0u) {
        for (uint qi = 0u; qi < num_qs; ++qi) {
            store_elem(out, (ulong)qi * slices + sid, dtype_code, NAN);
        }
        return;
    }
    heapsort_vals_f32(scratch_v, s_base, valid);

    for (uint qi = 0u; qi < num_qs; ++qi) {
        float q = qs[qi];
        float pos_f = q * (float)(valid - 1u);
        uint lo = (uint)floor(pos_f);
        if (lo >= valid) lo = valid - 1u;
        uint hi = (uint)ceil(pos_f);
        if (hi >= valid) hi = valid - 1u;
        float frac = pos_f - (float)lo;
        float vlo = scratch_v[s_base + (ulong)lo];
        float vhi = scratch_v[s_base + (ulong)hi];
        float res;
        if (interp_code == 0u) {
            if (lo == hi || frac == 0.0f || vlo == vhi) {
                res = vlo;
            } else if (frac == 1.0f) {
                res = vhi;
            } else {
                float diff = vhi - vlo;
                res = isinf(diff) ? ((1.0f - frac) * vlo + frac * vhi) : (vlo + frac * diff);
            }
        } else if (interp_code == 1u) {
            res = vlo;
        } else if (interp_code == 2u) {
            res = vhi;
        } else if (interp_code == 3u) {
            res = (lo == hi) ? vlo : (0.5f * vlo + 0.5f * vhi);
        } else {
            uint ni = (uint)rint(pos_f);
            if (ni >= valid) ni = valid - 1u;
            res = scratch_v[s_base + (ulong)ni];
        }
        store_elem(out, (ulong)qi * slices + sid, dtype_code, res);
    }
}
"#
);

pub(crate) const NAN_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void nan_reduce_dim_f32(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_mean,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float sum = 0.0f;
    uint count = 0u;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (!isnan(v)) {
            sum += v;
            count += 1u;
        }
    }
    float res = (is_mean != 0u) ? ((count == 0u) ? NAN : (sum / (float)count)) : sum;
    store_elem(out, sid, dtype_code, res);
}

__kernel void nan_reduce_dim_i64(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    long sum = 0L;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        sum += dropin_load_i64(x, pos, dtype_code);
    }
    dropin_store_i64(out, sid, dtype_code, sum);
}

__kernel void dropin_fill_f32(
    __global uchar* out,
    const uint numel,
    const float val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    store_elem(out, gid, dtype_code, val);
}

__kernel void dropin_fill_i64(
    __global uchar* out,
    const uint numel,
    const long val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dropin_store_i64(out, gid, dtype_code, val);
}
"#
);

pub(crate) const SCATTER_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void dropin_copy_to_f32(
    const __global uchar* src,
    __global float* dst,
    const uint src_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dst[gid] = load_elem(src, (ulong)src_off + gid, dtype_code);
}

__kernel void dropin_init_extrema_grad_in_f32(
    const __global uchar* grad_out,
    const __global uchar* output,
    __global float* dst,
    const uint g_off,
    const uint out_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float ov = load_elem(output, (ulong)out_off + gid, dtype_code);
    float g = load_elem(grad_out, (ulong)g_off + gid, dtype_code);
    dst[gid] = isnan(ov) ? NAN : g;
}

__kernel void dropin_copy_to_i64(
    const __global uchar* src,
    __global long* dst,
    const uint src_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dst[gid] = dropin_load_i64(src, (ulong)src_off + gid, dtype_code);
}

__kernel void dropin_cast_f32_to_float(
    const __global float* src,
    __global uchar* dst,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    store_elem(dst, gid, dtype_code, src[gid]);
}

__kernel void dropin_scatter_fwd_f32(
    const __global uchar* index,
    const __global uchar* src,
    __global float* acc,
    __global uint* counts,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
        uint c = counts[dst_pos];
        if (c == 0u && include_self == 0u) {
            acc[dst_pos] = sv;
        } else {
            float cur = acc[dst_pos];
            if (mode == 0u || mode == 2u) {
                acc[dst_pos] = cur + sv;
            } else if (mode == 1u) {
                acc[dst_pos] = cur * sv;
            } else if (mode == 3u) {
                if (isnan(cur) || isnan(sv)) acc[dst_pos] = NAN;
                else if (sv > cur) acc[dst_pos] = sv;
            } else {
                if (isnan(cur) || isnan(sv)) acc[dst_pos] = NAN;
                else if (sv < cur) acc[dst_pos] = sv;
            }
        }
        counts[dst_pos] = c + 1u;
    }
}

__kernel void dropin_scatter_finalize_f32(
    const __global float* acc,
    const __global uint* counts,
    __global uchar* out,
    const uint numel,
    const uint mode,
    const uint include_self,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = acc[gid];
    if (mode == 2u) {
        uint c = counts[gid];
        if (c > 0u) {
            v /= (float)(c + include_self);
        }
    }
    store_elem(out, gid, dtype_code, v);
}

__kernel void dropin_scatter_fwd_i64(
    const __global uchar* index,
    const __global uchar* src,
    __global long* acc,
    __global uint* counts,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        long sv = dropin_load_i64(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
        uint c = counts[dst_pos];
        if (c == 0u && include_self == 0u) {
            acc[dst_pos] = sv;
        } else {
            long cur = acc[dst_pos];
            if (mode == 0u || mode == 2u) {
                acc[dst_pos] = cur + sv;
            } else if (mode == 1u) {
                acc[dst_pos] = cur * sv;
            } else if (mode == 3u) {
                if (sv > cur) acc[dst_pos] = sv;
            } else {
                if (sv < cur) acc[dst_pos] = sv;
            }
        }
        counts[dst_pos] = c + 1u;
    }
}

__kernel void dropin_scatter_finalize_i64(
    const __global long* acc,
    const __global uint* counts,
    __global uchar* out,
    const uint numel,
    const uint mode,
    const uint include_self,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = acc[gid];
    if (mode == 2u) {
        uint c = counts[gid];
        if (c > 0u) {
            v /= (long)(c + include_self);
        }
    }
    dropin_store_i64(out, gid, dtype_code, v);
}

__kernel void dropin_scatter_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* input,
    const __global uchar* output,
    const __global uchar* index,
    const __global uchar* src,
    __global float* grad_in,
    __global float* grad_src,
    __global uint* counts,
    __global uint* aux_cnt,
    __global float* nz_prod,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint g_off,
    const uint in_off,
    const uint out_off,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    // Pass A: validate indices and collect per-dst counts / ties / product stats.
    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        uint c = counts[dst_pos];
        if (c == 0u) {
            if (mode == 1u || mode == 3u || mode == 4u) {
                aux_cnt[dst_pos] = 0u;
            }
            if (mode == 1u) {
                nz_prod[dst_pos] = 1.0f;
            }
        }
        counts[dst_pos] = c + 1u;

        if (mode == 3u || mode == 4u) {
            float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
            float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
            if (sv == ov) {
                aux_cnt[dst_pos] += 1u;
            }
        } else if (mode == 1u) {
            float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
            if (sv == 0.0f) {
                aux_cnt[dst_pos] += 1u;
            } else {
                nz_prod[dst_pos] *= sv;
            }
        }
    }

    // Pass B: finalize grad_in for every touched destination slot in this slice.
    for (uint dst_d = 0u; dst_d < in_dim_size; ++dst_d) {
        ulong dst_pos = in_base + (ulong)dst_d * in_dim_stride;
        uint c = counts[dst_pos];
        if (c == 0u) continue;
        float g = load_elem(grad_out, (ulong)g_off + dst_pos, dtype_code);
        if (mode == 0u) {
            if (include_self == 0u) {
                grad_in[dst_pos] = 0.0f;
            }
        } else if (mode == 2u) {
            grad_in[dst_pos] = (include_self != 0u) ? (g / (float)(c + 1u)) : 0.0f;
        } else if (mode == 3u || mode == 4u) {
            if (include_self != 0u) {
                float iv = load_elem(input, (ulong)in_off + dst_pos, dtype_code);
                float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
                if (isnan(ov)) {
                    grad_in[dst_pos] = NAN;
                } else {
                    if (iv == ov) {
                        aux_cnt[dst_pos] += 1u;
                    }
                    uint tc = aux_cnt[dst_pos];
                    grad_in[dst_pos] = (iv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
                }
            } else {
                grad_in[dst_pos] = 0.0f;
            }
        } else {
            if (include_self != 0u) {
                float iv = load_elem(input, (ulong)in_off + dst_pos, dtype_code);
                if (iv == 0.0f) {
                    aux_cnt[dst_pos] += 1u;
                } else {
                    nz_prod[dst_pos] *= iv;
                }
                float nzp = nz_prod[dst_pos];
                uint zc = aux_cnt[dst_pos];
                float prod_other;
                if (isfinite(nzp) && isfinite(iv)) {
                    if (iv == 0.0f) {
                        prod_other = (zc == 1u) ? nzp : 0.0f;
                    } else {
                        prod_other = (zc > 0u) ? 0.0f : (nzp / iv);
                    }
                } else {
                    prod_other = 1.0f;
                    for (uint k = 0u; k < idx_dim_len; ++k) {
                        long r = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
                        if ((uint)r == dst_d) {
                            prod_other *= load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
                        }
                    }
                }
                grad_in[dst_pos] = g * prod_other;
            } else {
                grad_in[dst_pos] = 0.0f;
            }
        }
    }

    // Pass C: compute grad_src for every scattered element in this slice.
    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        uint dst_d = (uint)raw;
        ulong dst_pos = in_base + (ulong)dst_d * in_dim_stride;
        ulong src_pos = src_base + (ulong)k * src_dim_stride;
        float g = load_elem(grad_out, (ulong)g_off + dst_pos, dtype_code);
        float gs = 0.0f;
        if (mode == 0u) {
            gs = g;
        } else if (mode == 2u) {
            gs = g / (float)(counts[dst_pos] + include_self);
        } else if (mode == 3u || mode == 4u) {
            float sv = load_elem(src, (ulong)src_off + src_pos, dtype_code);
            float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
            if (isnan(ov)) {
                gs = NAN;
            } else {
                uint tc = aux_cnt[dst_pos];
                gs = (sv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
            }
        } else {
            float sv = load_elem(src, (ulong)src_off + src_pos, dtype_code);
            float nzp = nz_prod[dst_pos];
            uint zc = aux_cnt[dst_pos];
            float prod_other;
            if (isfinite(nzp) && isfinite(sv)) {
                if (sv == 0.0f) {
                    prod_other = (zc == 1u) ? nzp : 0.0f;
                } else {
                    prod_other = (zc > 0u) ? 0.0f : (nzp / sv);
                }
            } else {
                prod_other = (include_self != 0u)
                    ? load_elem(input, (ulong)in_off + dst_pos, dtype_code)
                    : 1.0f;
                for (uint j = 0u; j < idx_dim_len; ++j) {
                    if (j == k) continue;
                    long rj = load_index(index, (ulong)idx_off + idx_base + (ulong)j * idx_dim_stride, idx_is_i64);
                    if ((uint)rj == dst_d) {
                        prod_other *= load_elem(src, (ulong)src_off + src_base + (ulong)j * src_dim_stride, dtype_code);
                    }
                }
            }
            gs = g * prod_other;
        }
        grad_src[src_pos] = gs;
    }
}
"#
);
