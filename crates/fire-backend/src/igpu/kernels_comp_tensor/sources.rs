use crate::igpu::kernels::dtype_conv_header_str;

macro_rules! comp_tensor_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline long load_int_i64(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 7) {
        return ((const __global long*)buf)[idx];
    } else if (dtype_code == 13) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else if (dtype_code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (dtype_code == 12) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (dtype_code == 10) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (dtype_code == 11) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (dtype_code == 4) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (dtype_code == 5) {
        return (long)buf[idx];
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}

static inline void store_int_i64(__global uchar* buf, ulong idx, int dtype_code, long val) {
    if (dtype_code == 7) {
        ((__global long*)buf)[idx] = val;
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (ulong)val;
    } else if (dtype_code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (dtype_code == 12) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (dtype_code == 10) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (dtype_code == 11) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (dtype_code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (dtype_code == 5) {
        buf[idx] = (uchar)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1u : (uchar)0u;
    }
}

static inline float load_any_f32(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2) {
        return load_elem(buf, idx, dtype_code);
    }
    if (dtype_code == 13) {
        return (float)(((const __global ulong*)buf)[idx]);
    }
    return (float)load_int_i64(buf, idx, dtype_code);
}

static inline void store_any_f32(__global uchar* buf, ulong idx, int dtype_code, float val) {
    if (dtype_code <= 2) {
        store_elem(buf, idx, dtype_code, val);
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (val <= 0.0f || isnan(val)) ? 0UL : (ulong)val;
    } else {
        store_int_i64(buf, idx, dtype_code, (long)val);
    }
}

static inline float quantize_float_code(float v, int dtype_code) {
    if (dtype_code == 1) {
        return fire_f16_to_f32(fire_f32_to_f16(v));
    } else if (dtype_code == 2) {
        return fire_bf16_to_f32(fire_f32_to_bf16(v));
    }
    return v;
}

// Exact comparison between signed 64-bit `long` and non-NaN IEEE-754 `float` without casting `long` to `float`.
// Returns -1 if i < f, 0 if i == f, +1 if i > f.
static inline int cmp_i64_f32(long i, float f) {
    const float TWO_63 = as_float(0x5F000000u);
    const float NEG_TWO_63 = as_float(0xDF000000u);
    const long MIN_I64 = (-9223372036854775807L - 1L);
    if (f >= TWO_63) {
        return -1;
    }
    if (f < NEG_TWO_63) {
        return 1;
    }
    if (f == NEG_TWO_63) {
        return (i == MIN_I64) ? 0 : 1;
    }
    float fl = floor(f);
    long fl_i = (long)fl;
    if (fl == f) {
        return (i < fl_i) ? -1 : ((i > fl_i) ? 1 : 0);
    }
    return (i <= fl_i) ? -1 : 1;
}

// Exact comparison between unsigned 64-bit `ulong` and non-NaN IEEE-754 `float`.
static inline int cmp_u64_f32(ulong u, float f) {
    const float TWO_64 = as_float(0x5F800000u);
    if (f >= TWO_64) {
        return -1;
    }
    if (f < 0.0f) {
        return 1;
    }
    float fl = floor(f);
    ulong fl_u = (ulong)fl;
    if (fl == f) {
        return (u < fl_u) ? -1 : ((u > fl_u) ? 1 : 0);
    }
    return (u <= fl_u) ? -1 : 1;
}

static inline int cmp_int_f32_any(long raw, int code, float f) {
    if (code == 13) {
        return cmp_u64_f32((ulong)raw, f);
    }
    return cmp_i64_f32(raw, f);
}

static inline int cmp_int_any(long a, int a_code, long b, int b_code) {
    if (a_code == 13 && b_code == 13) {
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (a_code == 13) {
        if (b < 0L) return 1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (b_code == 13) {
        if (a < 0L) return -1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}
"#
        )
    };
}

pub(super) const CDIST_FWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void cdist_fwd_float(
    const __global uchar* x1,
    const __global uchar* x2,
    __global uchar* out,
    const __global uint* batch_meta,
    const uint x1_off,
    const uint x2_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong pr = (ulong)p_rows * (ulong)r_rows;
    ulong total = (ulong)batch_numel * pr;
    if (gid >= total) return;

    ulong b = gid / pr;
    ulong rem = gid % pr;
    ulong i = rem / (ulong)r_rows;
    ulong j = rem % (ulong)r_rows;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong row1 = (ulong)x1_off + (b1 * (ulong)p_rows + i) * (ulong)m_cols;
    ulong row2 = (ulong)x2_off + (b2 * (ulong)r_rows + j) * (ulong)m_cols;

    float res = 0.0f;
    if (p_mode == 0u) {
        float cnt = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float diff = load_elem(x1, row1 + (ulong)k, dtype_code)
                       - load_elem(x2, row2 + (ulong)k, dtype_code);
            if (isnan(diff)) {
                cnt = NAN;
                break;
            }
            if (diff != 0.0f) {
                cnt += 1.0f;
            }
        }
        res = cnt;
    } else if (p_mode == 1u) {
        float sum = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float diff = load_elem(x1, row1 + (ulong)k, dtype_code)
                       - load_elem(x2, row2 + (ulong)k, dtype_code);
            sum += fabs(diff);
        }
        res = sum;
    } else if (p_mode == 3u) {
        float mv = 0.0f;
        for (uint k = 0u; k < m_cols; ++k) {
            float d = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                         - load_elem(x2, row2 + (ulong)k, dtype_code));
            if (isnan(d)) {
                mv = NAN;
                break;
            }
            if (d > mv) {
                mv = d;
            }
        }
        res = mv;
    } else {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (uint k = 0u; k < m_cols; ++k) {
            float d = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                         - load_elem(x2, row2 + (ulong)k, dtype_code));
            if (isnan(d)) {
                has_nan = 1;
                break;
            }
            if (d > max_abs) {
                max_abs = d;
            }
        }
        if (has_nan != 0) {
            res = NAN;
        } else if (isinf(max_abs)) {
            res = INFINITY;
        } else if (max_abs == 0.0f) {
            res = 0.0f;
        } else if (p_mode == 2u) {
            float s = 0.0f;
            for (uint k = 0u; k < m_cols; ++k) {
                float r = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                             - load_elem(x2, row2 + (ulong)k, dtype_code)) / max_abs;
                s += r * r;
            }
            res = max_abs * sqrt(s);
        } else {
            float s = 0.0f;
            for (uint k = 0u; k < m_cols; ++k) {
                float r = fabs(load_elem(x1, row1 + (ulong)k, dtype_code)
                             - load_elem(x2, row2 + (ulong)k, dtype_code)) / max_abs;
                if (r > 0.0f) {
                    s += pow(r, p_val);
                }
            }
            res = max_abs * pow(s, 1.0f / p_val);
        }
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

pub(super) const CDIST_BWD_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline float cdist_bwd_contrib(
    float g,
    float diff,
    float d,
    uint p_mode,
    float p_val,
    int dtype_code
) {
    if (d == 0.0f) {
        return 0.0f;
    }
    float sgn = isnan(diff) ? NAN : ((diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f));
    if (p_mode == 1u) {
        return g * sgn;
    } else if (p_mode == 2u) {
        return g * diff / d;
    } else if (p_mode == 3u) {
        float abs_q = quantize_float_code(fabs(diff), dtype_code);
        if (abs_q == d && diff != 0.0f) {
            return g * sgn;
        } else if (isnan(diff) || isnan(d)) {
            return NAN;
        }
        return 0.0f;
    } else {
        if (diff == 0.0f) {
            return 0.0f;
        }
        return g * sgn * pow(fabs(diff) / d, p_val - 1.0f);
    }
}

__kernel void cdist_bwd_x1_float(
    const __global uchar* grad_out,
    const __global uchar* x1,
    const __global uchar* x2,
    const __global uchar* dist,
    __global uchar* gx1_out,
    const __global uint* batch_meta,
    const uint g_off,
    const uint x1_off,
    const uint x2_off,
    const uint d_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const uint use_atomic_f32,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong pm = (ulong)p_rows * (ulong)m_cols;
    ulong total = (ulong)batch_numel * pm;
    if (gid >= total) return;

    ulong b = gid / pm;
    ulong rem = gid % pm;
    ulong i = rem / (ulong)m_cols;
    ulong k = rem % (ulong)m_cols;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong x1_idx = (b1 * (ulong)p_rows + i) * (ulong)m_cols + k;
    float x1_val = load_elem(x1, (ulong)x1_off + x1_idx, dtype_code);
    ulong out_row = (b * (ulong)p_rows + i) * (ulong)r_rows;
    ulong x2_b_base = (ulong)x2_off + (b2 * (ulong)r_rows) * (ulong)m_cols;

    float acc = 0.0f;
    for (uint j = 0u; j < r_rows; ++j) {
        ulong out_pos = out_row + (ulong)j;
        float g = load_elem(grad_out, (ulong)g_off + out_pos, dtype_code);
        float d = load_elem(dist, (ulong)d_off + out_pos, dtype_code);
        if (d == 0.0f) continue;
        float x2_val = load_elem(x2, x2_b_base + (ulong)j * (ulong)m_cols + k, dtype_code);
        acc += cdist_bwd_contrib(g, x1_val - x2_val, d, p_mode, p_val, dtype_code);
    }

    if (use_atomic_f32 != 0u) {
        atomic_add_f32(((volatile __global float*)gx1_out) + x1_idx, acc);
    } else {
        store_elem(gx1_out, x1_idx, dtype_code, acc);
    }
}

__kernel void cdist_bwd_x2_float(
    const __global uchar* grad_out,
    const __global uchar* x1,
    const __global uchar* x2,
    const __global uchar* dist,
    __global uchar* gx2_out,
    const __global uint* batch_meta,
    const uint g_off,
    const uint x1_off,
    const uint x2_off,
    const uint d_off,
    const uint batch_rank,
    const uint batch_numel,
    const uint p_rows,
    const uint r_rows,
    const uint m_cols,
    const uint p_mode,
    const float p_val,
    const uint use_atomic_f32,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong rm = (ulong)r_rows * (ulong)m_cols;
    ulong total = (ulong)batch_numel * rm;
    if (gid >= total) return;

    ulong b = gid / rm;
    ulong rem = gid % rm;
    ulong j = rem / (ulong)m_cols;
    ulong k = rem % (ulong)m_cols;

    ulong b1 = 0UL;
    ulong b2 = 0UL;
    if (batch_rank > 0u) {
        ulong tmp = b;
        for (int d = (int)batch_rank - 1; d >= 0; --d) {
            uint dim = batch_meta[d];
            ulong coord = tmp % (ulong)dim;
            tmp /= (ulong)dim;
            b1 += coord * (ulong)batch_meta[batch_rank + (uint)d];
            b2 += coord * (ulong)batch_meta[2u * batch_rank + (uint)d];
        }
    }

    ulong x2_idx = (b2 * (ulong)r_rows + j) * (ulong)m_cols + k;
    float x2_val = load_elem(x2, (ulong)x2_off + x2_idx, dtype_code);
    ulong out_b_base = b * (ulong)p_rows * (ulong)r_rows;
    ulong x1_b_base = (ulong)x1_off + (b1 * (ulong)p_rows) * (ulong)m_cols;

    float acc = 0.0f;
    for (uint i = 0u; i < p_rows; ++i) {
        ulong out_pos = out_b_base + (ulong)i * (ulong)r_rows + j;
        float g = load_elem(grad_out, (ulong)g_off + out_pos, dtype_code);
        float d = load_elem(dist, (ulong)d_off + out_pos, dtype_code);
        if (d == 0.0f) continue;
        float x1_val = load_elem(x1, x1_b_base + (ulong)i * (ulong)m_cols + k, dtype_code);
        acc -= cdist_bwd_contrib(g, x1_val - x2_val, d, p_mode, p_val, dtype_code);
    }

    if (use_atomic_f32 != 0u) {
        atomic_add_f32(((volatile __global float*)gx2_out) + x2_idx, acc);
    } else {
        store_elem(gx2_out, x2_idx, dtype_code, acc);
    }
}
"#
);

pub(super) const SEARCHSORTED_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void searchsorted_any(
    const __global uchar* boundaries,
    const __global uchar* values,
    __global uchar* out,
    const uint b_off,
    const uint v_off,
    const uint seq_len,
    const uint vals_per_row,
    const uint total_vals,
    const uint is_1d,
    const uint right,
    const uint out_int32,
    const int b_dtype,
    const int v_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_vals) return;

    ulong row_idx = (is_1d != 0u) ? 0UL : (gid / (ulong)vals_per_row);
    ulong row_base = (ulong)b_off + row_idx * (ulong)seq_len;

    uint lo = 0u;
    uint hi = seq_len;

    if (b_dtype >= 3 && v_dtype >= 3) {
        long val = load_int_i64(values, (ulong)v_off + gid, v_dtype);
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1u);
            long bv = load_int_i64(boundaries, row_base + (ulong)mid, b_dtype);
            int c = cmp_int_any(bv, b_dtype, val, v_dtype);
            if ((right != 0u) ? (c <= 0) : (c < 0)) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
    } else if (b_dtype <= 2 && v_dtype <= 2) {
        float val = load_elem(values, (ulong)v_off + gid, v_dtype);
        if (isnan(val)) {
            lo = seq_len;
        } else {
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                float bv = load_elem(boundaries, row_base + (ulong)mid, b_dtype);
                if (isnan(bv)) {
                    hi = mid;
                } else if (right != 0u) {
                    if (bv <= val) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                } else {
                    if (bv < val) {
                        lo = mid + 1u;
                    } else {
                        hi = mid;
                    }
                }
            }
        }
    } else if (b_dtype >= 3) {
        // Int/Bool boundaries vs Float values: exact cmp_int_f32_any (no 24-bit truncation).
        float val = load_elem(values, (ulong)v_off + gid, v_dtype);
        if (isnan(val)) {
            lo = seq_len;
        } else {
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                long bv = load_int_i64(boundaries, row_base + (ulong)mid, b_dtype);
                int c = cmp_int_f32_any(bv, b_dtype, val);
                if ((right != 0u) ? (c <= 0) : (c < 0)) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
        }
    } else {
        // Float boundaries vs Int/Bool values: exact -cmp_int_f32_any (no 24-bit truncation).
        long val = load_int_i64(values, (ulong)v_off + gid, v_dtype);
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1u);
            float bv = load_elem(boundaries, row_base + (ulong)mid, b_dtype);
            if (isnan(bv)) {
                hi = mid;
            } else {
                int c = -cmp_int_f32_any(val, v_dtype, bv);
                if ((right != 0u) ? (c <= 0) : (c < 0)) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
        }
    }

    if (out_int32 != 0u) {
        ((__global int*)out)[gid] = (int)lo;
    } else {
        ((__global long*)out)[gid] = (long)lo;
    }
}
"#
);

pub(super) const HIST_MINMAX_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
#define HIST_MM_WG 64
__kernel void hist_minmax_stage1(
    const __global uchar* x,
    __global uint* partials,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint gid_grp = get_group_id(0);
    uint ngrps = get_num_groups(0);

    float lmin = INFINITY;
    float lmax = -INFINITY;
    uint has_fin = 0u;
    uint has_inf = 0u;

    ulong stride = (ulong)ngrps * (ulong)lsize;
    for (ulong idx = (ulong)gid_grp * (ulong)lsize + (ulong)lid; idx < (ulong)numel; idx += stride) {
        float v = load_any_f32(x, (ulong)x_off + idx, dtype_code);
        if (isnan(v)) continue;
        if (isinf(v)) {
            has_inf = 1u;
            continue;
        }
        has_fin = 1u;
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }

    __local float s_min[HIST_MM_WG];
    __local float s_max[HIST_MM_WG];
    __local uint s_fin[HIST_MM_WG];
    __local uint s_inf[HIST_MM_WG];

    s_min[lid] = lmin;
    s_max[lid] = lmax;
    s_fin[lid] = has_fin;
    s_inf[lid] = has_inf;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint off = lsize >> 1u; off > 0u; off >>= 1u) {
        if (lid < off) {
            if (s_fin[lid + off] != 0u) {
                if (s_fin[lid] == 0u || s_min[lid + off] < s_min[lid]) s_min[lid] = s_min[lid + off];
                if (s_fin[lid] == 0u || s_max[lid + off] > s_max[lid]) s_max[lid] = s_max[lid + off];
                s_fin[lid] = 1u;
            }
            s_inf[lid] |= s_inf[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        uint base = gid_grp * 4u;
        partials[base + 0u] = as_uint(s_min[0]);
        partials[base + 1u] = as_uint(s_max[0]);
        partials[base + 2u] = s_fin[0];
        partials[base + 3u] = s_inf[0];
    }
}

__kernel void hist_minmax_int_stage1(
    const __global uchar* x,
    __global long* partials,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint gid_grp = get_group_id(0);
    uint ngrps = get_num_groups(0);

    long lmin = 9223372036854775807L;
    long lmax = (-9223372036854775807L - 1L);
    uint has_any = 0u;

    ulong stride = (ulong)ngrps * (ulong)lsize;
    for (ulong idx = (ulong)gid_grp * (ulong)lsize + (ulong)lid; idx < (ulong)numel; idx += stride) {
        long v = load_int_i64(x, (ulong)x_off + idx, dtype_code);
        if (has_any == 0u) {
            lmin = v;
            lmax = v;
            has_any = 1u;
        } else {
            if (cmp_int_any(v, dtype_code, lmin, dtype_code) < 0) lmin = v;
            if (cmp_int_any(v, dtype_code, lmax, dtype_code) > 0) lmax = v;
        }
    }

    __local long s_min[HIST_MM_WG];
    __local long s_max[HIST_MM_WG];
    __local uint s_any[HIST_MM_WG];

    s_min[lid] = lmin;
    s_max[lid] = lmax;
    s_any[lid] = has_any;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint off = lsize >> 1u; off > 0u; off >>= 1u) {
        if (lid < off) {
            if (s_any[lid + off] != 0u) {
                if (s_any[lid] == 0u || cmp_int_any(s_min[lid + off], dtype_code, s_min[lid], dtype_code) < 0) s_min[lid] = s_min[lid + off];
                if (s_any[lid] == 0u || cmp_int_any(s_max[lid + off], dtype_code, s_max[lid], dtype_code) > 0) s_max[lid] = s_max[lid + off];
                s_any[lid] = 1u;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        uint base = gid_grp * 3u;
        partials[base + 0u] = s_min[0];
        partials[base + 1u] = s_max[0];
        partials[base + 2u] = (long)s_any[0];
    }
}
"#
);

pub(super) const HISTC_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
static inline int u128_mul_le(ulong a, ulong b, ulong c, ulong d) {
    ulong ab_hi = mul_hi(a, b);
    ulong ab_lo = a * b;
    ulong cd_hi = mul_hi(c, d);
    ulong cd_lo = c * d;
    return (ab_hi < cd_hi || (ab_hi == cd_hi && ab_lo <= cd_lo)) ? 1 : 0;
}

__kernel void histc_count_int(
    const __global uchar* x,
    volatile __global uint* counts,
    const uint x_off,
    const uint numel,
    const uint bins,
    const long lo_i,
    const long hi_i,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = load_int_i64(x, (ulong)x_off + gid, dtype_code);
    if (cmp_int_any(v, dtype_code, lo_i, dtype_code) < 0 || cmp_int_any(v, dtype_code, hi_i, dtype_code) > 0) return;
    uint b;
    if (lo_i == hi_i) {
        b = bins >> 1u;
    } else if (v == hi_i) {
        b = bins - 1u;
    } else {
        ulong off_u = (ulong)v - (ulong)lo_i;
        ulong span_u = (ulong)hi_i - (ulong)lo_i;
        ulong bins_u = (ulong)bins;
        if (off_u <= (0xFFFFFFFFFFFFFFFFUL / bins_u)) {
            ulong bi = (off_u * bins_u) / span_u;
            b = (bi >= bins_u) ? (bins - 1u) : (uint)bi;
        } else {
            uint left = 0u;
            uint right = bins;
            while (left + 1u < right) {
                uint mid = left + ((right - left) >> 1u);
                if (u128_mul_le((ulong)mid, span_u, off_u, bins_u) != 0) {
                    left = mid;
                } else {
                    right = mid;
                }
            }
            b = left;
        }
    }
    atomic_inc(&counts[b]);
}

__kernel void histc_count_any(
    const __global uchar* x,
    volatile __global uint* counts,
    const uint x_off,
    const uint numel,
    const uint bins,
    const float lo,
    const float hi,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_any_f32(x, (ulong)x_off + gid, dtype_code);
    if (isnan(v) || v < lo || v > hi) return;
    uint b;
    if (v == hi) {
        b = bins - 1u;
    } else {
        float scaled = ((v - lo) * (float)bins) / (hi - lo);
        int bi = (int)floor(scaled);
        if (bi < 0) {
            b = 0u;
        } else if ((uint)bi >= bins) {
            b = bins - 1u;
        } else {
            b = (uint)bi;
        }
    }
    atomic_inc(&counts[b]);
}

__kernel void histc_cast_counts(
    const __global uint* counts,
    __global uchar* out,
    const uint bins,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)bins) return;
    uint c = counts[gid];
    if (dtype_code <= 2) {
        store_elem(out, gid, dtype_code, (float)c);
    } else {
        store_int_i64(out, gid, dtype_code, (long)c);
    }
}
"#
);

pub(super) const HISTOGRAM_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void hist_linspace_edges(
    __global uchar* edges,
    const uint num_bins,
    const float lo,
    const float hi,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid > (ulong)num_bins) return;
    float e;
    if (gid == 0UL) {
        e = lo;
    } else if (gid == (ulong)num_bins) {
        e = hi;
    } else {
        e = lo + (hi - lo) * ((float)gid / (float)num_bins);
    }
    store_elem(edges, gid, dtype_code, e);
}

__kernel void hist_validate_edges(
    const __global uchar* edges,
    volatile __global uint* err_flag,
    const uint e_off,
    const uint num_edges,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)num_edges) return;
    float cur = load_elem(edges, (ulong)e_off + gid, dtype_code);
    if (isnan(cur) || isinf(cur)) {
        atomic_or(err_flag, 1u);
        return;
    }
    if (gid > 0UL) {
        float prev = load_elem(edges, (ulong)e_off + gid - 1UL, dtype_code);
        if (cur < prev) {
            atomic_or(err_flag, 2u);
        }
    }
}

__kernel void hist_accum_edges(
    const __global uchar* x,
    const __global uchar* edges,
    const __global uchar* weight,
    volatile __global float* hist_f32,
    const uint x_off,
    const uint e_off,
    const uint w_off,
    const uint numel,
    const uint num_bins,
    const uint has_weight,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float lo = load_elem(edges, (ulong)e_off, dtype_code);
    float hi = load_elem(edges, (ulong)e_off + (ulong)num_bins, dtype_code);
    if (isnan(v) || v < lo || v > hi) return;

    uint b;
    if (v == hi) {
        b = num_bins - 1u;
    } else {
        // Upper-bound search in edges[0..num_bins+1]: first u where edges[u] > v, then bin = u - 1.
        uint left = 0u;
        uint right = num_bins + 1u;
        while (left < right) {
            uint mid = left + ((right - left) >> 1u);
            float ev = load_elem(edges, (ulong)e_off + (ulong)mid, dtype_code);
            if (ev <= v) {
                left = mid + 1u;
            } else {
                right = mid;
            }
        }
        b = (left == 0u) ? 0u : ((left - 1u >= num_bins) ? (num_bins - 1u) : (left - 1u));
    }

    float w = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + gid, dtype_code) : 1.0f;
    atomic_add_f32(&hist_f32[b], w);
}

__kernel void hist_apply_density(
    const __global float* hist_in_f32,
    __global uchar* hist_out,
    const __global uchar* edges,
    const uint e_off,
    const uint num_bins,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)num_bins) return;
    float total = 0.0f;
    for (uint k = 0u; k < num_bins; ++k) {
        total += hist_in_f32[k];
    }
    float e0 = load_elem(edges, (ulong)e_off + gid, dtype_code);
    float e1 = load_elem(edges, (ulong)e_off + gid + 1UL, dtype_code);
    float val = hist_in_f32[gid] / (total * (e1 - e0));
    store_elem(hist_out, gid, dtype_code, val);
}
"#
);

pub(super) const ISIN_SRC: &str = concat!(
    comp_tensor_header_str!(),
    r#"
__kernel void fill_u8_val(__global uchar* out, const uint numel, const uint val) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    out[gid] = (uchar)val;
}

__kernel void isin_any(
    const __global uchar* elements,
    const __global uchar* test_elements,
    __global uchar* out,
    const uint e_off,
    const uint t_off,
    const uint n,
    const uint m,
    const uint invert,
    const int e_dtype,
    const int t_dtype
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)n) return;

    uint found = 0u;
    if (e_dtype >= 3 && t_dtype >= 3) {
        long ev = load_int_i64(elements, (ulong)e_off + gid, e_dtype);
        for (uint j = 0u; j < m; ++j) {
            long tv = load_int_i64(test_elements, (ulong)t_off + (ulong)j, t_dtype);
            if (cmp_int_any(ev, e_dtype, tv, t_dtype) == 0) {
                found = 1u;
                break;
            }
        }
    } else if (e_dtype <= 2 && t_dtype <= 2) {
        float ev = load_elem(elements, (ulong)e_off + gid, e_dtype);
        if (!isnan(ev)) {
            for (uint j = 0u; j < m; ++j) {
                float tv = load_elem(test_elements, (ulong)t_off + (ulong)j, t_dtype);
                if (ev == tv) {
                    found = 1u;
                    break;
                }
            }
        }
    } else if (e_dtype >= 3) {
        long ev = load_int_i64(elements, (ulong)e_off + gid, e_dtype);
        for (uint j = 0u; j < m; ++j) {
            float tv = load_elem(test_elements, (ulong)t_off + (ulong)j, t_dtype);
            if (!isnan(tv) && cmp_int_f32_any(ev, e_dtype, tv) == 0) {
                found = 1u;
                break;
            }
        }
    } else {
        float ev = load_elem(elements, (ulong)e_off + gid, e_dtype);
        if (!isnan(ev)) {
            for (uint j = 0u; j < m; ++j) {
                long tv = load_int_i64(test_elements, (ulong)t_off + (ulong)j, t_dtype);
                if (cmp_int_f32_any(tv, t_dtype, ev) == 0) {
                    found = 1u;
                    break;
                }
            }
        }
    }
    out[gid] = (uchar)((found ^ (invert != 0u ? 1u : 0u)) != 0u ? 1u : 0u);
}
"#
);

pub(super) const CUMEXTREMUM_FWD_SRC: &str = concat!(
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

pub(super) const CUMEXTREMUM_BWD_SRC: &str = concat!(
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

pub(super) const LOGCUMSUMEXP_FWD_SRC: &str = concat!(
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

pub(super) const LOGCUMSUMEXP_BWD_SRC: &str = concat!(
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

pub(super) const COMP_FLOAT_BIN_SRC: &str = concat!(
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

pub(super) const FREXP_SRC: &str = concat!(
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

pub(super) const LDEXP_SRC: &str = concat!(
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

pub(super) const COMP_INT_BIN_SRC: &str = concat!(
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

pub(super) const BITWISE_NOT_SRC: &str = concat!(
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
