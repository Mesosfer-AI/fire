use crate::igpu::kernels::{dtype_conv_header_str, DTYPE_CONV_HEADER};

pub(super) const CLAMP_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void clamp_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint has_min,
    const float min_val,
    const uint has_max,
    const float max_val,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    if (!isnan(v)) {
        if (has_min != 0u) {
            if (isnan(min_val)) {
                v = NAN;
            } else if (v < min_val) {
                v = min_val;
            }
        }
        if (has_max != 0u && !isnan(v)) {
            if (isnan(max_val)) {
                v = NAN;
            } else if (v > max_val) {
                v = max_val;
            }
        }
    }
    store_elem(out, (ulong)gid, dtype_code, v);
}
"#
);

/// Unified work-group-parallel multi-axis reduction kernel (rank <= 8 inline metadata) supporting:
/// `0=Sum, 1=Mean, 2=Var(correction), 3=Max, 4=L0, 5=L1, 6=L2, 7=L+inf, 8=L-inf, 9=Lp(ord)`.
pub(super) const REDUCE_EXT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define REDUCE_EXT_WG 64
__kernel void reduce_ext_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint out_numel,
    const uint red_numel,
    const uint kept_rank,
    const uint red_rank,
    const uint op_mode,
    const uint correction,
    const float ord,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint out_idx = get_group_id(0);
    if (out_idx >= out_numel) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint strides[8] = {s0, s1, s2, s3, s4, s5, s6, s7};

    uint rem = out_idx;
    ulong base_pos = (ulong)x_off;
    for (int i = (int)kept_rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        base_pos += (ulong)coord * (ulong)strides[i];
    }

    __local float l_val[REDUCE_EXT_WG];
    __local float l_cnt[REDUCE_EXT_WG];
    __local float l_m2[REDUCE_EXT_WG];

    float acc = 0.0f;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (uint k = lid; k < red_numel; k += lsize) {
        uint krem = k;
        ulong pos = base_pos;
        for (int j = (int)red_rank - 1; j >= 0; --j) {
            uint slot = kept_rank + (uint)j;
            uint dim = dims[slot];
            uint coord = krem % dim;
            krem /= dim;
            pos += (ulong)coord * (ulong)strides[slot];
        }
        float v = load_elem(x, pos, dtype_code);
        if (op_mode == 0u || op_mode == 1u) {
            acc += v;
        } else if (op_mode == 2u) {
            cnt += 1.0f;
            float delta = v - mean;
            mean += delta / cnt;
            m2 += delta * (v - mean);
        } else if (op_mode == 3u) {
            if (cnt == 0.0f) {
                acc = v;
                cnt = 1.0f;
            } else if (isnan(v) || (!isnan(acc) && v > acc)) {
                acc = v;
            }
        } else if (op_mode == 4u) {
            acc += (v != 0.0f) ? 1.0f : 0.0f;
        } else if (op_mode == 5u) {
            acc += fabs(v);
        } else if (op_mode == 6u) {
            acc += v * v;
        } else if (op_mode == 7u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av > acc)) {
                acc = av;
            }
        } else if (op_mode == 8u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av < acc)) {
                acc = av;
            }
        } else {
            float av = fabs(v);
            float term = isnan(av)
                ? NAN
                : ((av == 0.0f) ? ((ord < 0.0f) ? INFINITY : 0.0f) : pow(av, ord));
            acc += term;
        }
    }

    l_val[lid] = (op_mode == 2u) ? mean : acc;
    l_cnt[lid] = cnt;
    l_m2[lid] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            if (op_mode == 2u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    if (ca == 0.0f) {
                        l_cnt[lid] = cb;
                        l_val[lid] = l_val[lid + stride];
                        l_m2[lid] = l_m2[lid + stride];
                    } else {
                        float ma = l_val[lid];
                        float mb = l_val[lid + stride];
                        float m2a = l_m2[lid];
                        float m2b = l_m2[lid + stride];
                        float tot = ca + cb;
                        float delta = mb - ma;
                        l_val[lid] = ma + delta * (cb / tot);
                        l_m2[lid] = m2a + m2b + delta * delta * (ca * cb / tot);
                        l_cnt[lid] = tot;
                    }
                }
            } else if (op_mode == 3u || op_mode == 7u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb > va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else if (op_mode == 8u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb < va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else {
                l_val[lid] += l_val[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float res = l_val[0];
        if (op_mode == 1u) {
            res = l_val[0] / (float)red_numel;
        } else if (op_mode == 2u) {
            res = (red_numel <= correction) ? NAN : (l_m2[0] / (float)(red_numel - correction));
        } else if (op_mode == 6u) {
            res = sqrt(l_val[0]);
        } else if (op_mode == 9u) {
            float a = l_val[0];
            if (isnan(a)) {
                res = NAN;
            } else if (a == 0.0f) {
                res = (ord < 0.0f) ? INFINITY : 0.0f;
            } else if (isinf(a)) {
                res = (ord < 0.0f) ? 0.0f : INFINITY;
            } else {
                res = pow(a, 1.0f / ord);
            }
        }
        store_elem(out, (ulong)out_idx, dtype_code, res);
    }
}
"#
);

/// Arbitrary-rank (> 8) multi-axis reduction reading packed `[dims[rank], strides[rank]]` from device metadata.
pub(super) const REDUCE_EXT_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define REDUCE_EXT_WG 64
__kernel void reduce_ext_nd_float(
    const __global uchar* x,
    __global uchar* out,
    const __global uint* meta,
    const uint x_off,
    const uint out_numel,
    const uint red_numel,
    const uint kept_rank,
    const uint red_rank,
    const uint op_mode,
    const uint correction,
    const float ord,
    const int dtype_code
) {
    uint out_idx = get_group_id(0);
    if (out_idx >= out_numel) return;
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    uint total_rank = kept_rank + red_rank;

    uint rem = out_idx;
    ulong base_pos = (ulong)x_off;
    for (int i = (int)kept_rank - 1; i >= 0; --i) {
        uint dim = meta[i];
        uint coord = rem % dim;
        rem /= dim;
        base_pos += (ulong)coord * (ulong)meta[total_rank + (uint)i];
    }

    __local float l_val[REDUCE_EXT_WG];
    __local float l_cnt[REDUCE_EXT_WG];
    __local float l_m2[REDUCE_EXT_WG];

    float acc = 0.0f;
    float cnt = 0.0f;
    float mean = 0.0f;
    float m2 = 0.0f;

    for (uint k = lid; k < red_numel; k += lsize) {
        uint krem = k;
        ulong pos = base_pos;
        for (int j = (int)red_rank - 1; j >= 0; --j) {
            uint slot = kept_rank + (uint)j;
            uint dim = meta[slot];
            uint coord = krem % dim;
            krem /= dim;
            pos += (ulong)coord * (ulong)meta[total_rank + slot];
        }
        float v = load_elem(x, pos, dtype_code);
        if (op_mode == 0u || op_mode == 1u) {
            acc += v;
        } else if (op_mode == 2u) {
            cnt += 1.0f;
            float delta = v - mean;
            mean += delta / cnt;
            m2 += delta * (v - mean);
        } else if (op_mode == 3u) {
            if (cnt == 0.0f) {
                acc = v;
                cnt = 1.0f;
            } else if (isnan(v) || (!isnan(acc) && v > acc)) {
                acc = v;
            }
        } else if (op_mode == 4u) {
            acc += (v != 0.0f) ? 1.0f : 0.0f;
        } else if (op_mode == 5u) {
            acc += fabs(v);
        } else if (op_mode == 6u) {
            acc += v * v;
        } else if (op_mode == 7u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av > acc)) {
                acc = av;
            }
        } else if (op_mode == 8u) {
            float av = fabs(v);
            if (cnt == 0.0f) {
                acc = av;
                cnt = 1.0f;
            } else if (isnan(av) || (!isnan(acc) && av < acc)) {
                acc = av;
            }
        } else {
            float av = fabs(v);
            float term = isnan(av)
                ? NAN
                : ((av == 0.0f) ? ((ord < 0.0f) ? INFINITY : 0.0f) : pow(av, ord));
            acc += term;
        }
    }

    l_val[lid] = (op_mode == 2u) ? mean : acc;
    l_cnt[lid] = cnt;
    l_m2[lid] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            if (op_mode == 2u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    if (ca == 0.0f) {
                        l_cnt[lid] = cb;
                        l_val[lid] = l_val[lid + stride];
                        l_m2[lid] = l_m2[lid + stride];
                    } else {
                        float ma = l_val[lid];
                        float mb = l_val[lid + stride];
                        float m2a = l_m2[lid];
                        float m2b = l_m2[lid + stride];
                        float tot = ca + cb;
                        float delta = mb - ma;
                        l_val[lid] = ma + delta * (cb / tot);
                        l_m2[lid] = m2a + m2b + delta * delta * (ca * cb / tot);
                        l_cnt[lid] = tot;
                    }
                }
            } else if (op_mode == 3u || op_mode == 7u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb > va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else if (op_mode == 8u) {
                float ca = l_cnt[lid];
                float cb = l_cnt[lid + stride];
                if (cb > 0.0f) {
                    float va = l_val[lid];
                    float vb = l_val[lid + stride];
                    if (ca == 0.0f || isnan(vb) || (!isnan(va) && vb < va)) {
                        l_val[lid] = vb;
                        l_cnt[lid] = 1.0f;
                    }
                }
            } else {
                l_val[lid] += l_val[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        float res = l_val[0];
        if (op_mode == 1u) {
            res = l_val[0] / (float)red_numel;
        } else if (op_mode == 2u) {
            res = (red_numel <= correction) ? NAN : (l_m2[0] / (float)(red_numel - correction));
        } else if (op_mode == 6u) {
            res = sqrt(l_val[0]);
        } else if (op_mode == 9u) {
            float a = l_val[0];
            if (isnan(a)) {
                res = NAN;
            } else if (a == 0.0f) {
                res = (ord < 0.0f) ? INFINITY : 0.0f;
            } else if (isinf(a)) {
                res = (ord < 0.0f) ? 0.0f : INFINITY;
            } else {
                res = pow(a, 1.0f / ord);
            }
        }
        store_elem(out, (ulong)out_idx, dtype_code, res);
    }
}
"#
);

pub(super) const MIN_DIM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void min_dim_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global long* idxs_out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint write_vals,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    float best = load_elem(x, base, dtype_code);
    uint best_idx = 0u;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        if ((!isnan(best) && isnan(v)) || (v < best)) {
            best = v;
            best_idx = k;
        }
    }
    if (write_vals != 0u) {
        store_elem(vals_out, idx, dtype_code, best);
    }
    idxs_out[idx] = (long)best_idx;
}
"#
);

pub(super) const MAX_DIM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_dim_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global long* idxs_out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    float best = load_elem(x, base, dtype_code);
    uint best_idx = 0u;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        if ((!isnan(best) && isnan(v)) || (v > best)) {
            best = v;
            best_idx = k;
        }
    }
    store_elem(vals_out, idx, dtype_code, best);
    idxs_out[idx] = (long)best_idx;
}
"#
);

pub(super) fn matmul_nd_tiled_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
__kernel void matmul_nd_tiled_float(
    const __global uchar* A,
    const __global uchar* B,
    __global uchar* C,
    const uint batch,
    const uint batch_rank,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_r, const uint sb_c,
    const int dtype_code,
    const uint bd0, const uint bd1, const uint bd2, const uint bd3, const uint bd4, const uint bd5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;
    uint b_idx = get_group_id(2);
    if (b_idx >= batch) return;

    uint bdims[6] = {{bd0, bd1, bd2, bd3, bd4, bd5}};
    uint a_bs[6] = {{as0, as1, as2, as3, as4, as5}};
    uint b_bs[6] = {{bs0, bs1, bs2, bs3, bs4, bs5}};

    ulong a_batch_base = (ulong)a_off;
    ulong b_batch_base = (ulong)b_off;
    uint rem = b_idx;
    for (int i = (int)batch_rank - 1; i >= 0; --i) {{
        uint dim = bdims[i];
        uint coord = rem % dim;
        rem /= dim;
        a_batch_base += (ulong)coord * (ulong)a_bs[i];
        b_batch_base += (ulong)coord * (ulong)b_bs[i];
    }}

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_elem(A, a_batch_base + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, dtype_code)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_elem(B, b_batch_base + (ulong)b_row * (ulong)sb_r + (ulong)col * (ulong)sb_c, dtype_code)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        store_elem(C, (ulong)b_idx * (ulong)M * (ulong)N + (ulong)row * (ulong)N + (ulong)col, dtype_code, acc);
    }}
}}
"#
    )
}

pub(super) fn addmm_tiled_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
__kernel void addmm_tiled_float(
    const __global uchar* bias,
    const __global uchar* A,
    const __global uchar* B,
    __global uchar* C,
    const uint M,
    const uint N,
    const uint K,
    const uint bias_off, const uint sb_r, const uint sb_c,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sm_r, const uint sm_c,
    const float beta,
    const float alpha,
    const int dtype_code
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_elem(A, (ulong)a_off + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, dtype_code)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_elem(B, (ulong)b_off + (ulong)b_row * (ulong)sm_r + (ulong)col * (ulong)sm_c, dtype_code)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        float res = (K > 0u && alpha != 0.0f) ? (alpha * acc) : 0.0f;
        if (beta != 0.0f) {{
            ulong b_pos = (ulong)bias_off + (ulong)row * (ulong)sb_r + (ulong)col * (ulong)sb_c;
            res += beta * load_elem(bias, b_pos, dtype_code);
        }}
        store_elem(C, (ulong)row * (ulong)N + (ulong)col, dtype_code, res);
    }}
}}
"#
    )
}

pub(super) const OUTER_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void outer_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint sa,
    const uint b_off,
    const uint sb,
    const uint M,
    const uint N,
    const int dtype_code
) {
    uint col = get_global_id(0);
    uint row = get_global_id(1);
    if (row >= M || col >= N) return;
    float av = load_elem(a, (ulong)a_off + (ulong)row * (ulong)sa, dtype_code);
    float bv = load_elem(b, (ulong)b_off + (ulong)col * (ulong)sb, dtype_code);
    store_elem(out, (ulong)row * (ulong)N + (ulong)col, dtype_code, av * bv);
}
"#
);
