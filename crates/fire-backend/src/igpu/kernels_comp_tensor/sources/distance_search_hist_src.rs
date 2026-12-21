use crate::igpu::kernels::dtype_conv_header_str;

pub(crate) const CDIST_FWD_SRC: &str = concat!(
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

pub(crate) const CDIST_BWD_SRC: &str = concat!(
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

pub(crate) const SEARCHSORTED_SRC: &str = concat!(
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

pub(crate) const HIST_MINMAX_SRC: &str = concat!(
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

pub(crate) const HISTC_SRC: &str = concat!(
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

pub(crate) const HISTOGRAM_SRC: &str = concat!(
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

pub(crate) const ISIN_SRC: &str = concat!(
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
