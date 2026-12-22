//! Standalone NVRTC CUDA C++ kernels for zero-sync KV-cache write, Split-K Flash-Decoding
//! (`fire_cuda_flash_decode_splitk` + `fire_cuda_flash_decode_combine`), and device-cursor
//! KV-cache prefill (`fire_cuda_kv_prefill_fwd`).

use crate::cuda::kernels::cuda_dtype_header_str;

macro_rules! cuda_kv_decode_helpers_str {
    () => {
        r#"
__device__ __forceinline__ float fire_kv_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float fire_kv_max_nan(float a, float b) {
    if (isnan(a) || isnan(b)) return a + b;
    return (a > b) ? a : b;
}

__device__ __forceinline__ float fire_kv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int MAX_C>
__device__ __forceinline__ void fire_kv_online_attn_cta(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    unsigned long long q_base,
    unsigned long long q_sd,
    unsigned long long k_bh_base,
    unsigned long long k_st,
    unsigned long long k_sd,
    unsigned long long v_bh_base,
    unsigned long long v_st,
    unsigned long long v_sd,
    unsigned long long k_begin,
    unsigned long long k_end,
    unsigned int head_dim,
    float scale,
    int dtype_code,
    int write_final,
    unsigned char* __restrict__ out,
    unsigned long long out_row_base,
    float* __restrict__ lse,
    unsigned long long lse_idx,
    float* __restrict__ partials,
    unsigned long long part_base,
    float* s_m,
    float* s_l,
    float* s_o
) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    float q_reg[MAX_C];
    float o_w[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        unsigned int d = lane + (unsigned int)(c * 32);
        if (d < head_dim) {
            unsigned long long q_idx =
                q_base + ((q_sd == 1ULL) ? (unsigned long long)d : (unsigned long long)d * q_sd);
            q_reg[c] = fire_load_elem(q, q_idx, dtype_code);
        } else {
            q_reg[c] = 0.0f;
        }
        o_w[c] = 0.0f;
    }

    float m_w = fire_kv_neg_inf();
    float l_w = 0.0f;
    int any_valid = 0;

    for (unsigned long long k_idx = k_begin + (unsigned long long)warp_id;
         k_idx < k_end;
         k_idx += 4ULL) {
        unsigned long long k_row = k_bh_base + k_idx * k_st;
        float partial = 0.0f;
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            unsigned int d = lane + (unsigned int)(c * 32);
            if (d < head_dim) {
                unsigned long long ke = k_row
                    + ((k_sd == 1ULL) ? (unsigned long long)d : (unsigned long long)d * k_sd);
                partial += q_reg[c] * fire_load_elem(k, ke, dtype_code);
            }
        }
        float score = fire_kv_warp_sum(partial) * scale;
        if (isinf(score) && score < 0.0f) {
            continue;
        }
        unsigned long long v_row = v_bh_base + k_idx * v_st;
        if (any_valid == 0) {
            m_w = score;
            if (isnan(score)) {
                l_w = score;
                #pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    unsigned int d = lane + (unsigned int)(c * 32);
                    if (d < head_dim) {
                        o_w[c] = score;
                    }
                }
            } else {
                l_w = 1.0f;
                #pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    unsigned int d = lane + (unsigned int)(c * 32);
                    if (d < head_dim) {
                        unsigned long long ve = v_row
                            + ((v_sd == 1ULL) ? (unsigned long long)d
                                              : (unsigned long long)d * v_sd);
                        o_w[c] = fire_load_elem(v, ve, dtype_code);
                    }
                }
            }
            any_valid = 1;
        } else {
            float m_new = fire_kv_max_nan(m_w, score);
            float alpha = expf(m_w - m_new);
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                unsigned int d = lane + (unsigned int)(c * 32);
                if (d < head_dim) {
                    unsigned long long ve = v_row
                        + ((v_sd == 1ULL) ? (unsigned long long)d : (unsigned long long)d * v_sd);
                    o_w[c] = o_w[c] * alpha + p * fire_load_elem(v, ve, dtype_code);
                }
            }
            m_w = m_new;
        }
    }

    if (lane == 0u) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        unsigned int d = lane + (unsigned int)(c * 32);
        if (d < head_dim) {
            s_o[warp_id * 256u + d] = o_w[c];
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        float m_cta = fire_kv_neg_inf();
        int any_cta = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float mw = s_m[w];
            float lw = s_l[w];
            if (lw > 0.0f || isnan(lw) || isnan(mw)) {
                m_cta = (any_cta == 0) ? mw : fire_kv_max_nan(m_cta, mw);
                any_cta = 1;
            }
        }
        float l_cta = 0.0f;
        float o_cta[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            o_cta[c] = 0.0f;
        }
        if (any_cta != 0) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float mw = s_m[w];
                float lw = s_l[w];
                if (lw > 0.0f || isnan(lw) || isnan(mw)) {
                    float sw = expf(mw - m_cta);
                    l_cta += lw * sw;
                    #pragma unroll
                    for (int c = 0; c < MAX_C; ++c) {
                        unsigned int d = lane + (unsigned int)(c * 32);
                        if (d < head_dim) {
                            o_cta[c] += s_o[w * 256u + d] * sw;
                        }
                    }
                }
            }
        }
        int valid_out = (any_cta != 0 && (l_cta > 0.0f || isnan(l_cta) || isnan(m_cta))) ? 1 : 0;
        if (write_final != 0) {
            float inv_l = (valid_out != 0) ? (1.0f / l_cta) : 0.0f;
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                unsigned int d = lane + (unsigned int)(c * 32);
                if (d < head_dim) {
                    float ov = (valid_out != 0) ? (o_cta[c] * inv_l) : 0.0f;
                    fire_store_elem(out, out_row_base + (unsigned long long)d, dtype_code, ov);
                }
            }
            if (lse != 0 && lane == 0u) {
                lse[lse_idx] = (valid_out != 0) ? (m_cta + logf(l_cta)) : fire_kv_neg_inf();
            }
        } else {
            if (lane == 0u) {
                partials[part_base + 0ULL] = (valid_out != 0) ? m_cta : fire_kv_neg_inf();
                partials[part_base + 1ULL] = (valid_out != 0) ? l_cta : 0.0f;
            }
            #pragma unroll
            for (int c = 0; c < MAX_C; ++c) {
                unsigned int d = lane + (unsigned int)(c * 32);
                if (d < head_dim) {
                    partials[part_base + 2ULL + (unsigned long long)d] =
                        (valid_out != 0) ? o_cta[c] : 0.0f;
                }
            }
        }
    }
}
"#
    };
}

/// Standalone NVRTC source for `fire_cuda_kv_cache_write` (33 args).
pub(super) const CUDA_KV_CACHE_WRITE_SRC: &str = r#"
extern "C" __global__ void fire_cuda_kv_cache_write(
    const unsigned char* __restrict__ k_new,
    const unsigned char* __restrict__ v_new,
    unsigned char* __restrict__ k_cache,
    unsigned char* __restrict__ v_cache,
    const int* __restrict__ cache_seqlens,
    unsigned long long kn_off,
    unsigned long long vn_off,
    unsigned long long kc_off,
    unsigned long long vc_off,
    unsigned long long pos_off,
    unsigned long long b_dim,
    unsigned long long t_q,
    unsigned long long t_max,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long kn_s0,
    unsigned long long kn_s1,
    unsigned long long kn_s2,
    unsigned long long kn_s3,
    unsigned long long vn_s0,
    unsigned long long vn_s1,
    unsigned long long vn_s2,
    unsigned long long vn_s3,
    unsigned long long kc_s0,
    unsigned long long kc_s1,
    unsigned long long kc_s2,
    unsigned long long kc_s3,
    unsigned long long vc_s0,
    unsigned long long vc_s1,
    unsigned long long vc_s2,
    unsigned long long vc_s3,
    unsigned long long pos_s0,
    unsigned int elem_bytes
) {
    unsigned long long total = b_dim * t_q * h_kv * d_dim;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
             + (unsigned long long)threadIdx.x;
         idx < total;
         idx += step) {
        unsigned long long d = idx % d_dim;
        unsigned long long tmp = idx / d_dim;
        unsigned long long h = tmp % h_kv;
        tmp /= h_kv;
        unsigned long long t = tmp % t_q;
        unsigned long long b = tmp / t_q;

        int pos_b = cache_seqlens[pos_off + b * pos_s0];
        if (pos_b < 0) continue;
        unsigned long long dst_t = (unsigned long long)pos_b + t;
        if (dst_t >= t_max) continue;

        unsigned long long kn_idx = kn_off + b * kn_s0 + t * kn_s1 + h * kn_s2 + d * kn_s3;
        unsigned long long vn_idx = vn_off + b * vn_s0 + t * vn_s1 + h * vn_s2 + d * vn_s3;
        unsigned long long kc_idx = kc_off + b * kc_s0 + dst_t * kc_s1 + h * kc_s2 + d * kc_s3;
        unsigned long long vc_idx = vc_off + b * vc_s0 + dst_t * vc_s1 + h * vc_s2 + d * vc_s3;
        if (elem_bytes == 4u) {
            ((unsigned int*)k_cache)[kc_idx] = ((const unsigned int*)k_new)[kn_idx];
            ((unsigned int*)v_cache)[vc_idx] = ((const unsigned int*)v_new)[vn_idx];
        } else {
            ((unsigned short*)k_cache)[kc_idx] = ((const unsigned short*)k_new)[kn_idx];
            ((unsigned short*)v_cache)[vc_idx] = ((const unsigned short*)v_new)[vn_idx];
        }
    }
}
"#;

/// Standalone NVRTC source for `fire_cuda_flash_decode_splitk` (35 args),
/// `fire_cuda_flash_decode_combine` (10 args), and `fire_cuda_kv_prefill_fwd` (33 args).
pub(super) const CUDA_KV_DECODE_ATTN_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_kv_decode_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_decode_splitk(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const int* __restrict__ cache_seqlens,
    unsigned char* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ partials,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long pos_off,
    unsigned long long q_sb,
    unsigned long long q_sh,
    unsigned long long q_sd,
    unsigned long long k_sb,
    unsigned long long k_st,
    unsigned long long k_sh,
    unsigned long long k_sd,
    unsigned long long v_sb,
    unsigned long long v_st,
    unsigned long long v_sh,
    unsigned long long v_sd,
    unsigned long long pos_s0,
    unsigned long long out_sb,
    unsigned long long out_sh,
    unsigned long long t_max,
    unsigned long long added_len,
    unsigned long long window_tokens,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int num_splits,
    float scale,
    int dtype_code
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 256];

    unsigned int split_idx = blockIdx.x;
    unsigned int h_q = blockIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || h_q >= num_heads || split_idx >= num_splits
        || head_dim == 0u || head_dim > 256u || num_kv_heads == 0u) {
        return;
    }

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h_q / gqa_ratio;

    unsigned long long end_k = t_max;
    if (cache_seqlens != 0) {
        int pos_b = cache_seqlens[pos_off + (unsigned long long)b * pos_s0];
        long long end_ll = (long long)pos_b + (long long)added_len;
        if (end_ll < 0LL) end_ll = 0LL;
        if (end_ll > (long long)t_max) end_ll = (long long)t_max;
        end_k = (unsigned long long)end_ll;
    }
    unsigned long long start_k = 0ULL;
    if (window_tokens > 0ULL && end_k > window_tokens) {
        start_k = end_k - window_tokens;
    }

    unsigned long long total_k = (end_k > start_k) ? (end_k - start_k) : 0ULL;
    unsigned long long ns = (unsigned long long)num_splits;
    unsigned long long chunk = (total_k + ns - 1ULL) / ns;
    unsigned long long k_begin = start_k + (unsigned long long)split_idx * chunk;
    unsigned long long k_end = k_begin + chunk;
    if (k_begin > end_k) k_begin = end_k;
    if (k_end > end_k) k_end = end_k;

    unsigned long long q_base = q_off + (unsigned long long)b * q_sb + (unsigned long long)h_q * q_sh;
    unsigned long long k_bh_base = k_off + (unsigned long long)b * k_sb + (unsigned long long)h_kv * k_sh;
    unsigned long long v_bh_base = v_off + (unsigned long long)b * v_sb + (unsigned long long)h_kv * v_sh;
    unsigned long long out_row_base = (unsigned long long)b * out_sb + (unsigned long long)h_q * out_sh;
    unsigned long long lse_idx = (unsigned long long)b * num_heads + (unsigned long long)h_q;
    unsigned long long slot_stride = (unsigned long long)head_dim + 2ULL;
    unsigned long long part_base = (lse_idx * ns + (unsigned long long)split_idx) * slot_stride;
    int write_final = (num_splits == 1u) ? 1 : 0;

    if (head_dim <= 128u) {
        fire_kv_online_attn_cta<4>(
            q, k, v, q_base, q_sd, k_bh_base, k_st, k_sd, v_bh_base, v_st, v_sd,
            k_begin, k_end, head_dim, scale, dtype_code, write_final,
            out, out_row_base, lse, lse_idx, partials, part_base, s_m, s_l, s_o);
    } else {
        fire_kv_online_attn_cta<8>(
            q, k, v, q_base, q_sd, k_bh_base, k_st, k_sd, v_bh_base, v_st, v_sd,
            k_begin, k_end, head_dim, scale, dtype_code, write_final,
            out, out_row_base, lse, lse_idx, partials, part_base, s_m, s_l, s_o);
    }
}

template <int MAX_C>
__device__ __forceinline__ void fire_kv_combine_impl(
    const float* __restrict__ partials,
    unsigned char* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long head_base,
    unsigned long long slot_stride,
    unsigned long long out_base,
    unsigned long long lse_idx,
    unsigned int head_dim,
    unsigned int num_splits,
    int dtype_code
) {
    unsigned int lane = threadIdx.x & 31u;
    float m_all = fire_kv_neg_inf();
    int any_valid = 0;
    for (unsigned int s = 0u; s < num_splits; ++s) {
        unsigned long long slot = head_base + (unsigned long long)s * slot_stride;
        float ms = partials[slot + 0ULL];
        float ls = partials[slot + 1ULL];
        if (ls > 0.0f || isnan(ls) || isnan(ms)) {
            m_all = (any_valid == 0) ? ms : fire_kv_max_nan(m_all, ms);
            any_valid = 1;
        }
    }
    float l_all = 0.0f;
    float o_all[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        o_all[c] = 0.0f;
    }
    if (any_valid != 0) {
        for (unsigned int s = 0u; s < num_splits; ++s) {
            unsigned long long slot = head_base + (unsigned long long)s * slot_stride;
            float ms = partials[slot + 0ULL];
            float ls = partials[slot + 1ULL];
            if (ls > 0.0f || isnan(ls) || isnan(ms)) {
                float sw = expf(ms - m_all);
                l_all += ls * sw;
                #pragma unroll
                for (int c = 0; c < MAX_C; ++c) {
                    unsigned int d = lane + (unsigned int)(c * 32);
                    if (d < head_dim) {
                        o_all[c] += partials[slot + 2ULL + (unsigned long long)d] * sw;
                    }
                }
            }
        }
    }
    int valid_out = (any_valid != 0 && (l_all > 0.0f || isnan(l_all) || isnan(m_all))) ? 1 : 0;
    float inv_l = (valid_out != 0) ? (1.0f / l_all) : 0.0f;
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        unsigned int d = lane + (unsigned int)(c * 32);
        if (d < head_dim) {
            float ov = (valid_out != 0) ? (o_all[c] * inv_l) : 0.0f;
            fire_store_elem(out, out_base + (unsigned long long)d, dtype_code, ov);
        }
    }
    if (lse != 0 && lane == 0u) {
        lse[lse_idx] = (valid_out != 0) ? (m_all + logf(l_all)) : fire_kv_neg_inf();
    }
}

extern "C" __global__ void fire_cuda_flash_decode_combine(
    const float* __restrict__ partials,
    unsigned char* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long out_sb,
    unsigned long long out_sh,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int head_dim,
    unsigned int num_splits,
    int dtype_code
) {
    unsigned int h_q = blockIdx.x;
    unsigned int b = blockIdx.y;
    if (b >= batch || h_q >= num_heads || num_splits == 0u || head_dim == 0u || head_dim > 256u) {
        return;
    }
    unsigned long long lse_idx = (unsigned long long)b * num_heads + (unsigned long long)h_q;
    unsigned long long slot_stride = (unsigned long long)head_dim + 2ULL;
    unsigned long long head_base = lse_idx * (unsigned long long)num_splits * slot_stride;
    unsigned long long out_base = (unsigned long long)b * out_sb + (unsigned long long)h_q * out_sh;
    if (head_dim <= 128u) {
        fire_kv_combine_impl<4>(
            partials, out, lse, head_base, slot_stride, out_base, lse_idx,
            head_dim, num_splits, dtype_code);
    } else {
        fire_kv_combine_impl<8>(
            partials, out, lse, head_base, slot_stride, out_base, lse_idx,
            head_dim, num_splits, dtype_code);
    }
}

extern "C" __global__ void fire_cuda_kv_prefill_fwd(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k_cache,
    const unsigned char* __restrict__ v_cache,
    const int* __restrict__ cache_seqlens,
    unsigned char* __restrict__ out,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long pos_off,
    unsigned long long q_sb,
    unsigned long long q_st,
    unsigned long long q_sh,
    unsigned long long q_sd,
    unsigned long long k_sb,
    unsigned long long k_st,
    unsigned long long k_sh,
    unsigned long long k_sd,
    unsigned long long v_sb,
    unsigned long long v_st,
    unsigned long long v_sh,
    unsigned long long v_sd,
    unsigned long long pos_s0,
    unsigned long long t_max,
    unsigned long long added_len,
    unsigned long long window_tokens,
    unsigned int batch,
    unsigned int t_q,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    int causal,
    float scale,
    int dtype_code
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 256];

    unsigned int qi = blockIdx.x;
    unsigned int h_q = blockIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || h_q >= num_heads || qi >= t_q
        || head_dim == 0u || head_dim > 256u || num_kv_heads == 0u) {
        return;
    }

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h_q / gqa_ratio;

    int pos_b = cache_seqlens[pos_off + (unsigned long long)b * pos_s0];
    long long end_ll = (long long)pos_b + (long long)added_len;
    if (end_ll < 0LL) end_ll = 0LL;
    if (end_ll > (long long)t_max) end_ll = (long long)t_max;
    unsigned long long end_pos = (unsigned long long)end_ll;

    unsigned long long key_end = end_pos;
    if (causal != 0) {
        long long q_end_ll = (long long)pos_b + (long long)qi + 1LL;
        if (q_end_ll < 0LL) q_end_ll = 0LL;
        unsigned long long q_end = (unsigned long long)q_end_ll;
        if (q_end < key_end) key_end = q_end;
    }
    unsigned long long start_k = 0ULL;
    if (causal != 0 && window_tokens > 0ULL && key_end > window_tokens) {
        start_k = key_end - window_tokens;
    }

    unsigned long long q_base = q_off
        + (unsigned long long)b * q_sb
        + (unsigned long long)qi * q_st
        + (unsigned long long)h_q * q_sh;
    unsigned long long k_bh_base = k_off
        + (unsigned long long)b * k_sb
        + (unsigned long long)h_kv * k_sh;
    unsigned long long v_bh_base = v_off
        + (unsigned long long)b * v_sb
        + (unsigned long long)h_kv * v_sh;
    unsigned long long out_row_base =
        (((unsigned long long)b * t_q + (unsigned long long)qi) * num_heads
         + (unsigned long long)h_q) * (unsigned long long)head_dim;

    if (head_dim <= 128u) {
        fire_kv_online_attn_cta<4>(
            q, k_cache, v_cache, q_base, q_sd, k_bh_base, k_st, k_sd, v_bh_base, v_st, v_sd,
            start_k, key_end, head_dim, scale, dtype_code, 1,
            out, out_row_base, (float*)0, 0ULL, (float*)0, 0ULL, s_m, s_l, s_o);
    } else {
        fire_kv_online_attn_cta<8>(
            q, k_cache, v_cache, q_base, q_sd, k_bh_base, k_st, k_sd, v_bh_base, v_st, v_sd,
            start_k, key_end, head_dim, scale, dtype_code, 1,
            out, out_row_base, (float*)0, 0ULL, (float*)0, 0ULL, s_m, s_l, s_o);
    }
}
"#
);
