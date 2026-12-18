use crate::igpu::kernels::dtype_conv_header_str;

// `meta` layout (44 `uint` entries):
//   [0]  B            [1]  H_q          [2]  H_kv         [3]  T_q
//   [4]  T_k          [5]  D            [6]  D_v          [7]  score_mod_code
//   [8]  window (as u32 bitcast of i32)
//   [9]  q_off        [10] k_off        [11] v_off        [12] go_off
//   [13] o_off        [14] lse_off
//   [15] has_bias     [16] bias_off     [17] bias_s0      [18] bias_s1
//   [19] bias_s2      [20] bias_s3
//   [21] has_bmask    [22] bmask_off    [23] bmask_s0     [24] bmask_s1
//   [25] bmask_s2     [26] bmask_s3
//   [27] has_docs     [28] doc_off      [29] doc_sb       [30] doc_st
//   [31] has_slopes   [32] slope_off    [33] slope_sb     [34] slope_sh
//   [35] q_code       [36] bias_code    [37] doc_code     [38] slope_code
//   [39] lse_code
//   [40] bmask_qm     [41] bmask_kvm    [42] bmask_bq     [43] bmask_bkv

macro_rules! w14_flex_attn_mask_helper_str {
    () => {
        r#"
static inline int w14_flex_is_masked(
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uint* meta,
    ulong b,
    uint h_q,
    uint qi,
    uint kj
) {
    uint score_mod = meta[7];
    if (score_mod == 1u || score_mod == 5u) {
        if (kj > qi) return 1;
    } else if (score_mod == 2u) {
        int win = (int)meta[8];
        if ((long)kj > (long)qi || ((long)qi - (long)kj) >= (long)win) return 1;
    } else if (score_mod == 6u) {
        if (meta[27] != 0u) {
            ulong d_off = (ulong)meta[28];
            ulong d_sb = (ulong)meta[29];
            ulong d_st = (ulong)meta[30];
            int d_code = (int)meta[37];
            long dq = w14_load_int64(doc_ids, d_off + b * d_sb + (ulong)qi * d_st, d_code);
            long dk = w14_load_int64(doc_ids, d_off + b * d_sb + (ulong)kj * d_st, d_code);
            if (dq != dk) return 1;
        }
    }
    if (meta[21] != 0u) {
        uint qm = meta[40];
        uint kvm = meta[41];
        uint bq = meta[42];
        uint bkv = meta[43];
        uint qb = 0u;
        if (qm > 0u) {
            uint q_div = qi / bq;
            qb = (q_div < qm) ? q_div : (qm - 1u);
        }
        uint kvb = 0u;
        if (kvm > 0u) {
            uint k_div = kj / bkv;
            kvb = (k_div < kvm) ? k_div : (kvm - 1u);
        }
        ulong bm_idx = (ulong)meta[22]
            + b * (ulong)meta[23]
            + (ulong)h_q * (ulong)meta[24]
            + (ulong)qb * (ulong)meta[25]
            + (ulong)kvb * (ulong)meta[26];
        if (block_mask[bm_idx] == (uchar)0u) return 1;
    }
    return 0;
}
"#
    };
}

/// Portable OpenCL 1.2/3.0 FlexAttention forward kernel (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
/// Outputs `O [B, H_q, T_q, D_v]` in `q.dtype` and `LSE [B, H_q, T_q]` in `F64` for `F64` inputs,
/// else `F32`.
pub(crate) const FLEX_ATTN_FWD_SRC: &str = concat!(
    w14_conv_header_str!(),
    w14_flex_attn_mask_helper_str!(),
    r#"
#define W14_FLEX_WG 64
__kernel void w14_flex_attn_fwd(
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* O,
    __global uchar* LSE,
    const __global uint* meta,
    const float scale,
    const float softcap
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint score_mod = meta[7];
    ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
    ulong k_bh = (ulong)meta[10] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)meta[11] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong o_base = bhq_qi * (ulong)D_v;
    int q_code = (int)meta[35];
    int lse_code = (int)meta[39];

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    float slope_val = 0.0f;
    if (score_mod == 3u) {
        if (meta[31] != 0u) {
            ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
            slope_val = w14_load_f32(slopes_buf, s_idx, (int)meta[38]);
        } else {
            slope_val = exp2(-8.0f * (float)(h_q + 1u) / (float)((H_q > 0u) ? H_q : 1u));
        }
    }

    __local float red_buf[W14_FLEX_WG];

    if (T_k == 0u || D_v == 0u) {
        for (uint dv = lid; dv < D_v; dv += lsize) {
            w14_store_f32(O, o_base + (ulong)dv, q_code, 0.0f);
        }
        if (lid == 0u) {
            w14_store_f32(LSE, bhq_qi, lse_code, -INFINITY);
        }
        return;
    }

    for (uint dv_base = 0u; dv_base < D_v; dv_base += lsize) {
        uint dv = dv_base + lid;
        float m_i = -INFINITY;
        float l_i = 0.0f;
        float acc = 0.0f;

        for (uint kj = 0u; kj < T_k; ++kj) {
            if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                continue;
            }
            float raw_dot = 0.0f;
            if (D > 0u) {
                ulong k_base = k_bh + (ulong)kj * (ulong)D;
                float partial = 0.0f;
                for (uint d = lid; d < D; d += lsize) {
                    float qv = w14_load_f32(Q, q_base + (ulong)d, q_code);
                    float kv = w14_load_f32(K, k_base + (ulong)d, q_code);
                    partial = fma(qv, kv, partial);
                }
                red_buf[lid] = partial;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        red_buf[lid] += red_buf[lid + s];
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                raw_dot = red_buf[0];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            float score = raw_dot * scale;
            if (score_mod == 3u) {
                score += slope_val * (float)((long)kj - (long)qi);
            } else if (score_mod == 4u || score_mod == 5u) {
                score = softcap * tanh(score / softcap);
            }
            if (has_bias != 0u) {
                ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                    + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                score += w14_load_f32(bias_buf, b_idx, bias_code);
            }
            if (isinf(score) && score < 0.0f) {
                continue;
            }

            float new_m = (isnan(m_i) || isnan(score)) ? NAN : fmax(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - new_m);
            float w = (new_m == -INFINITY) ? 0.0f : exp(score - new_m);
            l_i = l_i * alpha + w;
            m_i = new_m;

            if (dv < D_v) {
                float vv = w14_load_f32(V, v_bh + (ulong)kj * (ulong)D_v + (ulong)dv, q_code);
                acc = acc * alpha + w * vv;
            }
        }

        if (dv < D_v) {
            float val = (l_i > 0.0f || isnan(l_i)) ? (acc / l_i) : 0.0f;
            w14_store_f32(O, o_base + (ulong)dv, q_code, val);
        }
        if (dv_base == 0u && lid == 0u) {
            float lse_v = (l_i > 0.0f || isnan(l_i)) ? (m_i + log(l_i)) : -INFINITY;
            w14_store_f32(LSE, bhq_qi, lse_code, lse_v);
        }
    }
}
"#
);

/// Portable OpenCL 1.2/3.0 zero-atomic FlexAttention analytical backward kernels
/// (`delta`, `dq`, `dkv`, `dbias`) covering all 8 `score_mod_code` modes (including `sech^2`
/// softcap derivative and broadcast-reduced `dbias`).
pub(crate) const FLEX_ATTN_BWD_SRC: &str = concat!(
    w14_conv_header_str!(),
    w14_flex_attn_mask_helper_str!(),
    r#"
#define W14_FLEX_WG 64

__kernel void w14_flex_attn_bwd_delta(
    const __global uchar* grad_out,
    const __global uchar* O,
    __global float* delta_out,
    const __global uint* meta
) {
    ulong row = (ulong)get_global_id(0);
    ulong total_rows = (ulong)meta[0] * (ulong)meta[1] * (ulong)meta[3];
    if (row >= total_rows) return;
    uint D_v = meta[6];
    ulong go_off = (ulong)meta[12];
    ulong o_off = (ulong)meta[13];
    int q_code = (int)meta[35];
    ulong base = row * (ulong)D_v;
    float acc = 0.0f;
    for (uint dv = 0u; dv < D_v; ++dv) {
        float g = w14_load_f32(grad_out, go_off + base + (ulong)dv, q_code);
        float o = w14_load_f32(O, o_off + base + (ulong)dv, q_code);
        acc = fma(g, o, acc);
    }
    delta_out[row] = acc;
}

__kernel void w14_flex_attn_bwd_dq(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global float* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_q,
    const __global uint* meta,
    const float scale,
    const float softcap
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows || D == 0u) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint score_mod = meta[7];
    ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
    ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;
    ulong k_bh = (ulong)meta[10] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)meta[11] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong dq_base = bhq_qi * (ulong)D;
    int q_code = (int)meta[35];

    float lse_i = w14_load_f32(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
    float delta_i = delta_buf[bhq_qi];

    if (isinf(lse_i) && lse_i < 0.0f) {
        for (uint d = lid; d < D; d += lsize) {
            w14_store_f32(grad_q, dq_base + (ulong)d, q_code, 0.0f);
        }
        return;
    }

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    float slope_val = 0.0f;
    if (score_mod == 3u) {
        if (meta[31] != 0u) {
            ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
            slope_val = w14_load_f32(slopes_buf, s_idx, (int)meta[38]);
        } else {
            slope_val = exp2(-8.0f * (float)(h_q + 1u) / (float)((H_q > 0u) ? H_q : 1u));
        }
    }

    __local float red_s[W14_FLEX_WG];
    __local float red_dp[W14_FLEX_WG];

    for (uint d_base = 0u; d_base < D; d_base += lsize) {
        uint d_out = d_base + lid;
        float dq_acc = 0.0f;

        for (uint kj = 0u; kj < T_k; ++kj) {
            if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                continue;
            }
            ulong k_base = k_bh + (ulong)kj * (ulong)D;
            ulong v_base = v_bh + (ulong)kj * (ulong)D_v;
            float ps = 0.0f;
            for (uint d = lid; d < D; d += lsize) {
                ps = fma(
                    w14_load_f32(Q, q_base + (ulong)d, q_code),
                    w14_load_f32(K, k_base + (ulong)d, q_code),
                    ps
                );
            }
            float pdp = 0.0f;
            for (uint dv = lid; dv < D_v; dv += lsize) {
                pdp = fma(
                    w14_load_f32(grad_out, go_base + (ulong)dv, q_code),
                    w14_load_f32(V, v_base + (ulong)dv, q_code),
                    pdp
                );
            }
            red_s[lid] = ps;
            red_dp[lid] = pdp;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    red_s[lid] += red_s[lid + s];
                    red_dp[lid] += red_dp[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float s_raw = red_s[0] * scale;
            float dp = red_dp[0];
            barrier(CLK_LOCAL_MEM_FENCE);

            float score = s_raw;
            float mod_deriv = 1.0f;
            if (score_mod == 3u) {
                score += slope_val * (float)((long)kj - (long)qi);
            } else if (score_mod == 4u || score_mod == 5u) {
                float th = tanh(s_raw / softcap);
                score = softcap * th;
                mod_deriv = 1.0f - th * th;
            }
            if (has_bias != 0u) {
                ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                    + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                score += w14_load_f32(bias_buf, b_idx, bias_code);
            }
            if (isinf(score) && score < 0.0f) {
                continue;
            }

            float p = exp(score - lse_i);
            float ds = p * (dp - delta_i);
            float ds_raw = ds * mod_deriv;
            if (d_out < D) {
                float kv = w14_load_f32(K, k_base + (ulong)d_out, q_code);
                dq_acc = fma(scale * ds_raw, kv, dq_acc);
            }
        }
        if (d_out < D) {
            w14_store_f32(grad_q, dq_base + (ulong)d_out, q_code, dq_acc);
        }
    }
}

__kernel void w14_flex_attn_bwd_dkv(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global float* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_k,
    __global uchar* grad_v,
    const __global uint* meta,
    const float scale,
    const float softcap
) {
    ulong bhkv_kj = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_kv = (ulong)B * (ulong)H_kv * (ulong)T_k;
    if (bhkv_kj >= total_kv) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint kj = (uint)(bhkv_kj % (ulong)T_k);
    ulong bhkv = bhkv_kj / (ulong)T_k;
    uint h_kv = (uint)(bhkv % (ulong)H_kv);
    ulong b = bhkv / (ulong)H_kv;
    uint gqa_group = H_q / H_kv;
    uint hq_start = h_kv * gqa_group;

    uint score_mod = meta[7];
    ulong k_base = (ulong)meta[10] + bhkv_kj * (ulong)D;
    ulong v_base = (ulong)meta[11] + bhkv_kj * (ulong)D_v;
    ulong dk_base = bhkv_kj * (ulong)D;
    ulong dv_base = bhkv_kj * (ulong)D_v;
    int q_code = (int)meta[35];

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    __local float red_s[W14_FLEX_WG];
    __local float red_dp[W14_FLEX_WG];

    uint max_d = (D > D_v) ? D : D_v;
    if (max_d == 0u) return;

    for (uint d_base = 0u; d_base < max_d; d_base += lsize) {
        uint d_idx = d_base + lid;
        float dk_acc = 0.0f;
        float dv_acc = 0.0f;

        for (uint gh = 0u; gh < gqa_group; ++gh) {
            uint h_q = hq_start + gh;
            ulong bhq = b * (ulong)H_q + (ulong)h_q;

            float slope_val = 0.0f;
            if (score_mod == 3u) {
                if (meta[31] != 0u) {
                    ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
                    slope_val = w14_load_f32(slopes_buf, s_idx, (int)meta[38]);
                } else {
                    slope_val = exp2(-8.0f * (float)(h_q + 1u) / (float)((H_q > 0u) ? H_q : 1u));
                }
            }

            for (uint qi = 0u; qi < T_q; ++qi) {
                if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                    continue;
                }
                ulong bhq_qi = bhq * (ulong)T_q + (ulong)qi;
                float lse_i = w14_load_f32(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
                if (isinf(lse_i) && lse_i < 0.0f) continue;
                float delta_i = delta_buf[bhq_qi];

                ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
                ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;

                float ps = 0.0f;
                for (uint d = lid; d < D; d += lsize) {
                    ps = fma(
                        w14_load_f32(Q, q_base + (ulong)d, q_code),
                        w14_load_f32(K, k_base + (ulong)d, q_code),
                        ps
                    );
                }
                float pdp = 0.0f;
                for (uint dv = lid; dv < D_v; dv += lsize) {
                    pdp = fma(
                        w14_load_f32(grad_out, go_base + (ulong)dv, q_code),
                        w14_load_f32(V, v_base + (ulong)dv, q_code),
                        pdp
                    );
                }
                red_s[lid] = ps;
                red_dp[lid] = pdp;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        red_s[lid] += red_s[lid + s];
                        red_dp[lid] += red_dp[lid + s];
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                float s_raw = red_s[0] * scale;
                float dp = red_dp[0];
                barrier(CLK_LOCAL_MEM_FENCE);

                float score = s_raw;
                float mod_deriv = 1.0f;
                if (score_mod == 3u) {
                    score += slope_val * (float)((long)kj - (long)qi);
                } else if (score_mod == 4u || score_mod == 5u) {
                    float th = tanh(s_raw / softcap);
                    score = softcap * th;
                    mod_deriv = 1.0f - th * th;
                }
                if (has_bias != 0u) {
                    ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                        + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                    score += w14_load_f32(bias_buf, b_idx, bias_code);
                }
                if (isinf(score) && score < 0.0f) {
                    continue;
                }

                float p = exp(score - lse_i);
                float ds = p * (dp - delta_i);
                float ds_raw = ds * mod_deriv;

                if (d_idx < D) {
                    float qv = w14_load_f32(Q, q_base + (ulong)d_idx, q_code);
                    dk_acc = fma(scale * ds_raw, qv, dk_acc);
                }
                if (d_idx < D_v) {
                    float gv = w14_load_f32(grad_out, go_base + (ulong)d_idx, q_code);
                    dv_acc = fma(p, gv, dv_acc);
                }
            }
        }

        if (d_idx < D) {
            w14_store_f32(grad_k, dk_base + (ulong)d_idx, q_code, dk_acc);
        }
        if (d_idx < D_v) {
            w14_store_f32(grad_v, dv_base + (ulong)d_idx, q_code, dv_acc);
        }
    }
}

__kernel void w14_flex_attn_bwd_dbias(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global float* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_bias,
    const __global uint* meta,
    const uint b0,
    const uint b1,
    const uint b2,
    const uint b3,
    const float scale,
    const float softcap
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_bias = (ulong)b0 * (ulong)b1 * (ulong)b2 * (ulong)b3;
    if (gid >= total_bias) return;

    uint ik = (uint)(gid % (ulong)b3);
    ulong tmp = gid / (ulong)b3;
    uint iq = (uint)(tmp % (ulong)b2);
    tmp /= (ulong)b2;
    uint ih = (uint)(tmp % (ulong)b1);
    uint ib = (uint)(tmp / (ulong)b1);

    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    uint score_mod = meta[7];
    uint gqa_group = H_q / H_kv;
    int q_code = (int)meta[35];
    int bias_code = (int)meta[36];

    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];

    uint b_lo = (b0 == 1u) ? 0u : ib;
    uint b_hi = (b0 == 1u) ? B : (ib + 1u);
    uint h_lo = (b1 == 1u) ? 0u : ih;
    uint h_hi = (b1 == 1u) ? H_q : (ih + 1u);
    uint q_lo = (b2 == 1u) ? 0u : iq;
    uint q_hi = (b2 == 1u) ? T_q : (iq + 1u);
    uint k_lo = (b3 == 1u) ? 0u : ik;
    uint k_hi = (b3 == 1u) ? T_k : (ik + 1u);

    float acc = 0.0f;
    for (uint bi = b_lo; bi < b_hi; ++bi) {
        for (uint h_q = h_lo; h_q < h_hi; ++h_q) {
            uint h_kv = h_q / gqa_group;
            ulong bhq = (ulong)bi * (ulong)H_q + (ulong)h_q;
            ulong k_bh = (ulong)meta[10] + ((ulong)bi * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
            ulong v_bh = (ulong)meta[11] + ((ulong)bi * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;

            float slope_val = 0.0f;
            if (score_mod == 3u) {
                if (meta[31] != 0u) {
                    ulong s_idx = (ulong)meta[32] + (ulong)bi * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
                    slope_val = w14_load_f32(slopes_buf, s_idx, (int)meta[38]);
                } else {
                    slope_val = exp2(-8.0f * (float)(h_q + 1u) / (float)((H_q > 0u) ? H_q : 1u));
                }
            }

            for (uint qi = q_lo; qi < q_hi; ++qi) {
                ulong bhq_qi = bhq * (ulong)T_q + (ulong)qi;
                float lse_i = w14_load_f32(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
                if (isinf(lse_i) && lse_i < 0.0f) continue;
                float delta_i = delta_buf[bhq_qi];
                ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
                ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;

                for (uint kj = k_lo; kj < k_hi; ++kj) {
                    if (w14_flex_is_masked(block_mask, doc_ids, meta, (ulong)bi, h_q, qi, kj) != 0) {
                        continue;
                    }
                    ulong k_base = k_bh + (ulong)kj * (ulong)D;
                    ulong v_base = v_bh + (ulong)kj * (ulong)D_v;
                    float dot_qk = 0.0f;
                    for (uint d = 0u; d < D; ++d) {
                        dot_qk = fma(
                            w14_load_f32(Q, q_base + (ulong)d, q_code),
                            w14_load_f32(K, k_base + (ulong)d, q_code),
                            dot_qk
                        );
                    }
                    float dp = 0.0f;
                    for (uint dv = 0u; dv < D_v; ++dv) {
                        dp = fma(
                            w14_load_f32(grad_out, go_base + (ulong)dv, q_code),
                            w14_load_f32(V, v_base + (ulong)dv, q_code),
                            dp
                        );
                    }
                    float score = dot_qk * scale;
                    if (score_mod == 3u) {
                        score += slope_val * (float)((long)kj - (long)qi);
                    } else if (score_mod == 4u || score_mod == 5u) {
                        score = softcap * tanh(score / softcap);
                    }
                    ulong b_idx = bias_off + (ulong)bi * bias_s0 + (ulong)h_q * bias_s1
                        + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                    score += w14_load_f32(bias_buf, b_idx, bias_code);
                    if (isinf(score) && score < 0.0f) continue;
                    float p = exp(score - lse_i);
                    acc += p * (dp - delta_i);
                }
            }
        }
    }
    w14_store_f32(grad_bias, gid, bias_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` FlexAttention forward kernel (compiled ONLY when `supports_fp64()`).
pub(crate) const FLEX_ATTN_FWD_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    w14_flex_attn_mask_helper_str!(),
    r#"
#define W14_FLEX_WG 64
__kernel void w14_flex_attn_fwd_fp64(
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* O,
    __global uchar* LSE,
    const __global uint* meta,
    const float scale_f32,
    const float softcap_f32
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint score_mod = meta[7];
    ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
    ulong k_bh = (ulong)meta[10] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)meta[11] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong o_base = bhq_qi * (ulong)D_v;
    int q_code = (int)meta[35];
    int lse_code = (int)meta[39];

    double scale = (double)scale_f32;
    double softcap = (double)softcap_f32;

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    double slope_val = 0.0;
    if (score_mod == 3u) {
        if (meta[31] != 0u) {
            ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
            slope_val = w14_load_f64(slopes_buf, s_idx, (int)meta[38]);
        } else {
            slope_val = exp2(-8.0 * (double)(h_q + 1u) / (double)((H_q > 0u) ? H_q : 1u));
        }
    }

    __local double red_buf[W14_FLEX_WG];

    if (T_k == 0u || D_v == 0u) {
        for (uint dv = lid; dv < D_v; dv += lsize) {
            w14_store_f64(O, o_base + (ulong)dv, q_code, 0.0);
        }
        if (lid == 0u) {
            w14_store_f64(LSE, bhq_qi, lse_code, -(double)INFINITY);
        }
        return;
    }

    for (uint dv_base = 0u; dv_base < D_v; dv_base += lsize) {
        uint dv = dv_base + lid;
        double m_i = -(double)INFINITY;
        double l_i = 0.0;
        double acc = 0.0;

        for (uint kj = 0u; kj < T_k; ++kj) {
            if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                continue;
            }
            double raw_dot = 0.0;
            if (D > 0u) {
                ulong k_base = k_bh + (ulong)kj * (ulong)D;
                double partial = 0.0;
                for (uint d = lid; d < D; d += lsize) {
                    double qv = w14_load_f64(Q, q_base + (ulong)d, q_code);
                    double kv = w14_load_f64(K, k_base + (ulong)d, q_code);
                    partial = fma(qv, kv, partial);
                }
                red_buf[lid] = partial;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        red_buf[lid] += red_buf[lid + s];
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                raw_dot = red_buf[0];
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            double score = raw_dot * scale;
            if (score_mod == 3u) {
                score += slope_val * (double)((long)kj - (long)qi);
            } else if (score_mod == 4u || score_mod == 5u) {
                score = softcap * tanh(score / softcap);
            }
            if (has_bias != 0u) {
                ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                    + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                score += w14_load_f64(bias_buf, b_idx, bias_code);
            }
            if (isinf(score) && score < 0.0) {
                continue;
            }

            double new_m = (isnan(m_i) || isnan(score)) ? (double)NAN : fmax(m_i, score);
            double alpha = (m_i == -(double)INFINITY) ? 0.0 : exp(m_i - new_m);
            double w = (new_m == -(double)INFINITY) ? 0.0 : exp(score - new_m);
            l_i = l_i * alpha + w;
            m_i = new_m;

            if (dv < D_v) {
                double vv = w14_load_f64(V, v_bh + (ulong)kj * (ulong)D_v + (ulong)dv, q_code);
                acc = acc * alpha + w * vv;
            }
        }

        if (dv < D_v) {
            double val = (l_i > 0.0 || isnan(l_i)) ? (acc / l_i) : 0.0;
            w14_store_f64(O, o_base + (ulong)dv, q_code, val);
        }
        if (dv_base == 0u && lid == 0u) {
            double lse_d = (l_i > 0.0 || isnan(l_i)) ? (m_i + log(l_i)) : -(double)INFINITY;
            w14_store_f64(LSE, bhq_qi, lse_code, lse_d);
        }
    }
}
"#
);

/// Optional native `cl_khr_fp64` FlexAttention backward kernels (compiled ONLY when `supports_fp64()`).
pub(crate) const FLEX_ATTN_BWD_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    w14_flex_attn_mask_helper_str!(),
    r#"
#define W14_FLEX_WG 64

__kernel void w14_flex_attn_bwd_delta_fp64(
    const __global uchar* grad_out,
    const __global uchar* O,
    __global double* delta_out,
    const __global uint* meta
) {
    ulong row = (ulong)get_global_id(0);
    ulong total_rows = (ulong)meta[0] * (ulong)meta[1] * (ulong)meta[3];
    if (row >= total_rows) return;
    uint D_v = meta[6];
    ulong go_off = (ulong)meta[12];
    ulong o_off = (ulong)meta[13];
    int q_code = (int)meta[35];
    ulong base = row * (ulong)D_v;
    double acc = 0.0;
    for (uint dv = 0u; dv < D_v; ++dv) {
        double g = w14_load_f64(grad_out, go_off + base + (ulong)dv, q_code);
        double o = w14_load_f64(O, o_off + base + (ulong)dv, q_code);
        acc = fma(g, o, acc);
    }
    delta_out[row] = acc;
}

__kernel void w14_flex_attn_bwd_dq_fp64(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global double* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_q,
    const __global uint* meta,
    const float scale_f32,
    const float softcap_f32
) {
    ulong bhq_qi = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_rows = (ulong)B * (ulong)H_q * (ulong)T_q;
    if (bhq_qi >= total_rows || D == 0u) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint qi = (uint)(bhq_qi % (ulong)T_q);
    ulong bhq = bhq_qi / (ulong)T_q;
    uint h_q = (uint)(bhq % (ulong)H_q);
    ulong b = bhq / (ulong)H_q;
    uint gqa_group = H_q / H_kv;
    uint h_kv = h_q / gqa_group;

    uint score_mod = meta[7];
    ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
    ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;
    ulong k_bh = (ulong)meta[10] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
    ulong v_bh = (ulong)meta[11] + (b * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;
    ulong dq_base = bhq_qi * (ulong)D;
    int q_code = (int)meta[35];

    double scale = (double)scale_f32;
    double softcap = (double)softcap_f32;
    double lse_i = w14_load_f64(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
    double delta_i = delta_buf[bhq_qi];

    if (isinf(lse_i) && lse_i < 0.0) {
        for (uint d = lid; d < D; d += lsize) {
            w14_store_f64(grad_q, dq_base + (ulong)d, q_code, 0.0);
        }
        return;
    }

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    double slope_val = 0.0;
    if (score_mod == 3u) {
        if (meta[31] != 0u) {
            ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
            slope_val = w14_load_f64(slopes_buf, s_idx, (int)meta[38]);
        } else {
            slope_val = exp2(-8.0 * (double)(h_q + 1u) / (double)((H_q > 0u) ? H_q : 1u));
        }
    }

    __local double red_s[W14_FLEX_WG];
    __local double red_dp[W14_FLEX_WG];

    for (uint d_base = 0u; d_base < D; d_base += lsize) {
        uint d_out = d_base + lid;
        double dq_acc = 0.0;

        for (uint kj = 0u; kj < T_k; ++kj) {
            if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                continue;
            }
            ulong k_base = k_bh + (ulong)kj * (ulong)D;
            ulong v_base = v_bh + (ulong)kj * (ulong)D_v;
            double ps = 0.0;
            for (uint d = lid; d < D; d += lsize) {
                ps = fma(
                    w14_load_f64(Q, q_base + (ulong)d, q_code),
                    w14_load_f64(K, k_base + (ulong)d, q_code),
                    ps
                );
            }
            double pdp = 0.0;
            for (uint dv = lid; dv < D_v; dv += lsize) {
                pdp = fma(
                    w14_load_f64(grad_out, go_base + (ulong)dv, q_code),
                    w14_load_f64(V, v_base + (ulong)dv, q_code),
                    pdp
                );
            }
            red_s[lid] = ps;
            red_dp[lid] = pdp;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                if (lid < s) {
                    red_s[lid] += red_s[lid + s];
                    red_dp[lid] += red_dp[lid + s];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            double s_raw = red_s[0] * scale;
            double dp = red_dp[0];
            barrier(CLK_LOCAL_MEM_FENCE);

            double score = s_raw;
            double mod_deriv = 1.0;
            if (score_mod == 3u) {
                score += slope_val * (double)((long)kj - (long)qi);
            } else if (score_mod == 4u || score_mod == 5u) {
                double th = tanh(s_raw / softcap);
                score = softcap * th;
                mod_deriv = 1.0 - th * th;
            }
            if (has_bias != 0u) {
                ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                    + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                score += w14_load_f64(bias_buf, b_idx, bias_code);
            }
            if (isinf(score) && score < 0.0) {
                continue;
            }

            double p = exp(score - lse_i);
            double ds = p * (dp - delta_i);
            double ds_raw = ds * mod_deriv;
            if (d_out < D) {
                double kv = w14_load_f64(K, k_base + (ulong)d_out, q_code);
                dq_acc = fma(scale * ds_raw, kv, dq_acc);
            }
        }
        if (d_out < D) {
            w14_store_f64(grad_q, dq_base + (ulong)d_out, q_code, dq_acc);
        }
    }
}

__kernel void w14_flex_attn_bwd_dkv_fp64(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global double* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_k,
    __global uchar* grad_v,
    const __global uint* meta,
    const float scale_f32,
    const float softcap_f32
) {
    ulong bhkv_kj = (ulong)get_group_id(0);
    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    ulong total_kv = (ulong)B * (ulong)H_kv * (ulong)T_k;
    if (bhkv_kj >= total_kv) return;

    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);

    uint kj = (uint)(bhkv_kj % (ulong)T_k);
    ulong bhkv = bhkv_kj / (ulong)T_k;
    uint h_kv = (uint)(bhkv % (ulong)H_kv);
    ulong b = bhkv / (ulong)H_kv;
    uint gqa_group = H_q / H_kv;
    uint hq_start = h_kv * gqa_group;

    uint score_mod = meta[7];
    ulong k_base = (ulong)meta[10] + bhkv_kj * (ulong)D;
    ulong v_base = (ulong)meta[11] + bhkv_kj * (ulong)D_v;
    ulong dk_base = bhkv_kj * (ulong)D;
    ulong dv_base = bhkv_kj * (ulong)D_v;
    int q_code = (int)meta[35];

    double scale = (double)scale_f32;
    double softcap = (double)softcap_f32;

    uint has_bias = meta[15];
    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];
    int bias_code = (int)meta[36];

    __local double red_s[W14_FLEX_WG];
    __local double red_dp[W14_FLEX_WG];

    uint max_d = (D > D_v) ? D : D_v;
    if (max_d == 0u) return;

    for (uint d_base = 0u; d_base < max_d; d_base += lsize) {
        uint d_idx = d_base + lid;
        double dk_acc = 0.0;
        double dv_acc = 0.0;

        for (uint gh = 0u; gh < gqa_group; ++gh) {
            uint h_q = hq_start + gh;
            ulong bhq = b * (ulong)H_q + (ulong)h_q;

            double slope_val = 0.0;
            if (score_mod == 3u) {
                if (meta[31] != 0u) {
                    ulong s_idx = (ulong)meta[32] + b * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
                    slope_val = w14_load_f64(slopes_buf, s_idx, (int)meta[38]);
                } else {
                    slope_val = exp2(-8.0 * (double)(h_q + 1u) / (double)((H_q > 0u) ? H_q : 1u));
                }
            }

            for (uint qi = 0u; qi < T_q; ++qi) {
                if (w14_flex_is_masked(block_mask, doc_ids, meta, b, h_q, qi, kj) != 0) {
                    continue;
                }
                ulong bhq_qi = bhq * (ulong)T_q + (ulong)qi;
                double lse_i = w14_load_f64(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
                if (isinf(lse_i) && lse_i < 0.0) continue;
                double delta_i = delta_buf[bhq_qi];

                ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
                ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;

                double ps = 0.0;
                for (uint d = lid; d < D; d += lsize) {
                    ps = fma(
                        w14_load_f64(Q, q_base + (ulong)d, q_code),
                        w14_load_f64(K, k_base + (ulong)d, q_code),
                        ps
                    );
                }
                double pdp = 0.0;
                for (uint dv = lid; dv < D_v; dv += lsize) {
                    pdp = fma(
                        w14_load_f64(grad_out, go_base + (ulong)dv, q_code),
                        w14_load_f64(V, v_base + (ulong)dv, q_code),
                        pdp
                    );
                }
                red_s[lid] = ps;
                red_dp[lid] = pdp;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
                    if (lid < s) {
                        red_s[lid] += red_s[lid + s];
                        red_dp[lid] += red_dp[lid + s];
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                double s_raw = red_s[0] * scale;
                double dp = red_dp[0];
                barrier(CLK_LOCAL_MEM_FENCE);

                double score = s_raw;
                double mod_deriv = 1.0;
                if (score_mod == 3u) {
                    score += slope_val * (double)((long)kj - (long)qi);
                } else if (score_mod == 4u || score_mod == 5u) {
                    double th = tanh(s_raw / softcap);
                    score = softcap * th;
                    mod_deriv = 1.0 - th * th;
                }
                if (has_bias != 0u) {
                    ulong b_idx = bias_off + b * bias_s0 + (ulong)h_q * bias_s1
                        + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                    score += w14_load_f64(bias_buf, b_idx, bias_code);
                }
                if (isinf(score) && score < 0.0) {
                    continue;
                }

                double p = exp(score - lse_i);
                double ds = p * (dp - delta_i);
                double ds_raw = ds * mod_deriv;

                if (d_idx < D) {
                    double qv = w14_load_f64(Q, q_base + (ulong)d_idx, q_code);
                    dk_acc = fma(scale * ds_raw, qv, dk_acc);
                }
                if (d_idx < D_v) {
                    double gv = w14_load_f64(grad_out, go_base + (ulong)d_idx, q_code);
                    dv_acc = fma(p, gv, dv_acc);
                }
            }
        }

        if (d_idx < D) {
            w14_store_f64(grad_k, dk_base + (ulong)d_idx, q_code, dk_acc);
        }
        if (d_idx < D_v) {
            w14_store_f64(grad_v, dv_base + (ulong)d_idx, q_code, dv_acc);
        }
    }
}

__kernel void w14_flex_attn_bwd_dbias_fp64(
    const __global uchar* grad_out,
    const __global uchar* Q,
    const __global uchar* K,
    const __global uchar* V,
    const __global uchar* LSE,
    const __global double* delta_buf,
    const __global uchar* bias_buf,
    const __global uchar* block_mask,
    const __global uchar* doc_ids,
    const __global uchar* slopes_buf,
    __global uchar* grad_bias,
    const __global uint* meta,
    const uint b0,
    const uint b1,
    const uint b2,
    const uint b3,
    const float scale_f32,
    const float softcap_f32
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_bias = (ulong)b0 * (ulong)b1 * (ulong)b2 * (ulong)b3;
    if (gid >= total_bias) return;

    uint ik = (uint)(gid % (ulong)b3);
    ulong tmp = gid / (ulong)b3;
    uint iq = (uint)(tmp % (ulong)b2);
    tmp /= (ulong)b2;
    uint ih = (uint)(tmp % (ulong)b1);
    uint ib = (uint)(tmp / (ulong)b1);

    uint B = meta[0];
    uint H_q = meta[1];
    uint H_kv = meta[2];
    uint T_q = meta[3];
    uint T_k = meta[4];
    uint D = meta[5];
    uint D_v = meta[6];
    uint score_mod = meta[7];
    uint gqa_group = H_q / H_kv;
    int q_code = (int)meta[35];
    int bias_code = (int)meta[36];

    double scale = (double)scale_f32;
    double softcap = (double)softcap_f32;

    ulong bias_off = (ulong)meta[16];
    ulong bias_s0 = (ulong)meta[17];
    ulong bias_s1 = (ulong)meta[18];
    ulong bias_s2 = (ulong)meta[19];
    ulong bias_s3 = (ulong)meta[20];

    uint b_lo = (b0 == 1u) ? 0u : ib;
    uint b_hi = (b0 == 1u) ? B : (ib + 1u);
    uint h_lo = (b1 == 1u) ? 0u : ih;
    uint h_hi = (b1 == 1u) ? H_q : (ih + 1u);
    uint q_lo = (b2 == 1u) ? 0u : iq;
    uint q_hi = (b2 == 1u) ? T_q : (iq + 1u);
    uint k_lo = (b3 == 1u) ? 0u : ik;
    uint k_hi = (b3 == 1u) ? T_k : (ik + 1u);

    double acc = 0.0;
    for (uint bi = b_lo; bi < b_hi; ++bi) {
        for (uint h_q = h_lo; h_q < h_hi; ++h_q) {
            uint h_kv = h_q / gqa_group;
            ulong bhq = (ulong)bi * (ulong)H_q + (ulong)h_q;
            ulong k_bh = (ulong)meta[10] + ((ulong)bi * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D;
            ulong v_bh = (ulong)meta[11] + ((ulong)bi * (ulong)H_kv + (ulong)h_kv) * (ulong)T_k * (ulong)D_v;

            double slope_val = 0.0;
            if (score_mod == 3u) {
                if (meta[31] != 0u) {
                    ulong s_idx = (ulong)meta[32] + (ulong)bi * (ulong)meta[33] + (ulong)h_q * (ulong)meta[34];
                    slope_val = w14_load_f64(slopes_buf, s_idx, (int)meta[38]);
                } else {
                    slope_val = exp2(-8.0 * (double)(h_q + 1u) / (double)((H_q > 0u) ? H_q : 1u));
                }
            }

            for (uint qi = q_lo; qi < q_hi; ++qi) {
                ulong bhq_qi = bhq * (ulong)T_q + (ulong)qi;
                double lse_i = w14_load_f64(LSE, (ulong)meta[14] + bhq_qi, (int)meta[39]);
                if (isinf(lse_i) && lse_i < 0.0) continue;
                double delta_i = delta_buf[bhq_qi];
                ulong q_base = (ulong)meta[9] + bhq_qi * (ulong)D;
                ulong go_base = (ulong)meta[12] + bhq_qi * (ulong)D_v;

                for (uint kj = k_lo; kj < k_hi; ++kj) {
                    if (w14_flex_is_masked(block_mask, doc_ids, meta, (ulong)bi, h_q, qi, kj) != 0) {
                        continue;
                    }
                    ulong k_base = k_bh + (ulong)kj * (ulong)D;
                    ulong v_base = v_bh + (ulong)kj * (ulong)D_v;
                    double dot_qk = 0.0;
                    for (uint d = 0u; d < D; ++d) {
                        dot_qk = fma(
                            w14_load_f64(Q, q_base + (ulong)d, q_code),
                            w14_load_f64(K, k_base + (ulong)d, q_code),
                            dot_qk
                        );
                    }
                    double dp = 0.0;
                    for (uint dv = 0u; dv < D_v; ++dv) {
                        dp = fma(
                            w14_load_f64(grad_out, go_base + (ulong)dv, q_code),
                            w14_load_f64(V, v_base + (ulong)dv, q_code),
                            dp
                        );
                    }
                    double score = dot_qk * scale;
                    if (score_mod == 3u) {
                        score += slope_val * (double)((long)kj - (long)qi);
                    } else if (score_mod == 4u || score_mod == 5u) {
                        score = softcap * tanh(score / softcap);
                    }
                    ulong b_idx = bias_off + (ulong)bi * bias_s0 + (ulong)h_q * bias_s1
                        + (ulong)qi * bias_s2 + (ulong)kj * bias_s3;
                    score += w14_load_f64(bias_buf, b_idx, bias_code);
                    if (isinf(score) && score < 0.0) continue;
                    double p = exp(score - lse_i);
                    acc += p * (dp - delta_i);
                }
            }
        }
    }
    w14_store_f64(grad_bias, gid, bias_code, acc);
}
"#
);
