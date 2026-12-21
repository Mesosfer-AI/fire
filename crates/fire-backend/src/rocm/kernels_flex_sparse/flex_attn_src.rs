//! Standalone HIPRTC ROCm C++ kernels for FlexAttention (fwd/bwd), channels-last 2D/3D
//! permutations, and `as_strided_scatter`.

/// Shared standalone HIP device helpers for Wave 14 FlexAttention kernels (zero `#include`).
macro_rules! hip_wave14_flex_helpers_str {
    () => {
        r#"
__device__ __forceinline__ float fire_w14_u32_to_f32(unsigned int u) {
    union { unsigned int i; float f; } x;
    x.i = u;
    return x.f;
}

__device__ __forceinline__ unsigned int fire_w14_f32_to_u32(float f) {
    union { unsigned int i; float f; } x;
    x.f = f;
    return x.i;
}

__device__ __forceinline__ float fire_w14_neg_inf() {
    return fire_w14_u32_to_f32(0xFF800000u);
}

__device__ __forceinline__ int fire_w14_isinf_f32(float v) {
    return (fire_w14_f32_to_u32(v) & 0x7FFFFFFFu) == 0x7F800000u;
}

__device__ __forceinline__ int fire_w14_isnan_f32(float v) {
    return (fire_w14_f32_to_u32(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ long long fire_w14_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) {
        return ((const long long*)buf)[idx];
    }
    return (long long)(((const int*)buf)[idx]);
}

__device__ __forceinline__ int fire_w14_flex_unmasked(
    unsigned int b,
    unsigned int h,
    unsigned int q_idx,
    unsigned int kv_idx,
    unsigned int score_mod_code,
    unsigned int window_size,
    unsigned int prefix_len,
    const unsigned char* block_mask,
    unsigned long long bm_off,
    unsigned long long bm_b_stride,
    unsigned long long bm_h_stride,
    unsigned int num_q_blocks,
    unsigned int num_k_blocks,
    unsigned int block_size_q,
    unsigned int block_size_k,
    const unsigned char* doc_ids,
    unsigned long long doc_off,
    unsigned long long doc_b_stride,
    unsigned int doc_seq_len,
    int doc_is_i64
) {
    if (score_mod_code == 1u || score_mod_code == 5u) {
        if (kv_idx > q_idx) return 0;
    } else if (score_mod_code == 2u) {
        if (kv_idx > q_idx) return 0;
        if (window_size > 0u && (q_idx - kv_idx) >= window_size) return 0;
    } else if (score_mod_code == 7u) {
        if (kv_idx > q_idx && kv_idx >= prefix_len) return 0;
    }

    if (score_mod_code == 6u && doc_ids != 0) {
        if (q_idx >= doc_seq_len || kv_idx >= doc_seq_len) return 0;
        unsigned long long row_base = doc_off + (unsigned long long)b * doc_b_stride;
        long long q_doc = fire_w14_load_idx(doc_ids, row_base + (unsigned long long)q_idx, doc_is_i64);
        long long k_doc = fire_w14_load_idx(doc_ids, row_base + (unsigned long long)kv_idx, doc_is_i64);
        if (q_doc != k_doc) return 0;
    }

    if (block_mask != 0) {
        if (block_size_q == 0u || block_size_k == 0u || num_q_blocks == 0u || num_k_blocks == 0u) return 0;
        unsigned int qb = q_idx / block_size_q;
        unsigned int kb = kv_idx / block_size_k;
        if (qb >= num_q_blocks) qb = num_q_blocks - 1u;
        if (kb >= num_k_blocks) kb = num_k_blocks - 1u;
        unsigned long long bm_pos = bm_off
            + (unsigned long long)b * bm_b_stride
            + (unsigned long long)h * bm_h_stride
            + (unsigned long long)qb * (unsigned long long)num_k_blocks
            + (unsigned long long)kb;
        if (block_mask[bm_pos] == (unsigned char)0u) return 0;
    }

    return 1;
}

__device__ __forceinline__ float fire_w14_flex_score_mod(
    float raw_score,
    float bias_val,
    unsigned int b,
    unsigned int h,
    unsigned int num_heads,
    unsigned int q_idx,
    unsigned int kv_idx,
    unsigned int score_mod_code,
    float softcap,
    const float* slopes,
    unsigned long long slopes_off,
    unsigned long long slopes_b_stride,
    unsigned long long slopes_h_stride,
    float* out_pre_softcap
) {
    float base = raw_score;
    *out_pre_softcap = raw_score;
    if (score_mod_code == 3u) {
        float slope;
        if (slopes != 0) {
            slope = slopes[slopes_off
                + (unsigned long long)b * slopes_b_stride
                + (unsigned long long)h * slopes_h_stride];
        } else {
            unsigned int denom = (num_heads > 0u) ? num_heads : 1u;
            slope = exp2f(-8.0f * (float)(h + 1u) / (float)denom);
        }
        float delta = (float)((long long)kv_idx - (long long)q_idx);
        base = raw_score + slope * delta;
    } else if ((score_mod_code == 4u || score_mod_code == 5u) && softcap > 0.0f) {
        base = softcap * tanhf(raw_score / softcap);
    }
    return base + bias_val;
}
"#
    };
}

// 1. FlexAttention Forward (`fire_rocm_flex_attention_fwd_f32`)

/// Standalone HIPRTC ROCm kernel for FlexAttention forward (`fire_rocm_flex_attention_fwd_f32`)
/// supporting all 8 `score_mod_code` modes, optional `bias`/`block_mask`/`doc_ids`/`slopes`,
/// GQA (`num_heads % num_kv_heads == 0`), online softmax, and exact all-masked row semantics
/// (`out = 0.0`, `lse = -inf`).
pub const HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC: &str = concat!(
    hip_wave14_flex_helpers_str!(),
    r#"
extern "C" __global__ void fire_rocm_flex_attention_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ block_mask,
    const unsigned char* __restrict__ doc_ids,
    const float* __restrict__ slopes,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long bias_off,
    unsigned long long bm_off,
    unsigned long long doc_off,
    unsigned long long slopes_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int head_dim_v,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    float softcap,
    unsigned int prefix_len,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned long long bm_b_stride,
    unsigned long long bm_h_stride,
    unsigned int num_q_blocks,
    unsigned int num_k_blocks,
    unsigned int block_size_q,
    unsigned int block_size_k,
    unsigned long long doc_b_stride,
    unsigned int doc_seq_len,
    int doc_is_i64,
    unsigned long long slopes_b_stride,
    unsigned long long slopes_h_stride
) {
    const unsigned int TILE_K = 32u;
    __shared__ float s_red[256];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ float s_alpha;
    __shared__ float s_m_shared;
    __shared__ float s_l_shared;

    unsigned int q_idx = blockIdx.x;
    unsigned int h = blockIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || h >= num_heads || q_idx >= seq_q || head_dim == 0u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    if (bdim == 0u || bdim > 256u) return;

    unsigned int group = (num_heads >= num_kv_heads) ? (num_heads / num_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    unsigned int kv_h = h / group;
    if (kv_h >= num_kv_heads) kv_h = num_kv_heads - 1u;

    unsigned long long row_id = ((unsigned long long)b * (unsigned long long)num_heads + (unsigned long long)h)
        * (unsigned long long)seq_q + (unsigned long long)q_idx;
    unsigned long long q_base = q_off + row_id * (unsigned long long)head_dim;
    unsigned long long out_base = row_id * (unsigned long long)head_dim_v;
    unsigned long long k_head_base = ((unsigned long long)b * (unsigned long long)num_kv_heads + (unsigned long long)kv_h)
        * (unsigned long long)seq_k * (unsigned long long)head_dim;
    unsigned long long v_head_base = ((unsigned long long)b * (unsigned long long)num_kv_heads + (unsigned long long)kv_h)
        * (unsigned long long)seq_k * (unsigned long long)head_dim_v;

    float neg_inf = fire_w14_neg_inf();

    if (seq_k == 0u || head_dim_v == 0u) {
        for (unsigned int d = tid; d < head_dim_v; d += bdim) {
            out[out_base + (unsigned long long)d] = 0.0f;
        }
        if (tid == 0u) {
            lse[row_id] = neg_inf;
        }
        return;
    }

    for (unsigned int d_base = 0u; d_base < head_dim_v; d_base += bdim) {
        unsigned int d = d_base + tid;
        float acc = 0.0f;
        if (tid == 0u) {
            s_m_shared = neg_inf;
            s_l_shared = 0.0f;
        }
        __syncthreads();

        for (unsigned int k_start = 0u; k_start < seq_k; k_start += TILE_K) {
            unsigned int tile_len = seq_k - k_start;
            if (tile_len > TILE_K) tile_len = TILE_K;

            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kv_idx = k_start + tk;
                int unmasked = fire_w14_flex_unmasked(
                    b, h, q_idx, kv_idx, score_mod_code, window_size, prefix_len,
                    block_mask, bm_off, bm_b_stride, bm_h_stride,
                    num_q_blocks, num_k_blocks, block_size_q, block_size_k,
                    doc_ids, doc_off, doc_b_stride, doc_seq_len, doc_is_i64
                );
                if (unmasked == 0) {
                    if (tid == 0u) s_scores[tk] = neg_inf;
                    __syncthreads();
                    continue;
                }

                unsigned long long k_row = k_off + k_head_base + (unsigned long long)kv_idx * (unsigned long long)head_dim;
                float partial = 0.0f;
                for (unsigned int kd = tid; kd < head_dim; kd += bdim) {
                    partial += q[q_base + (unsigned long long)kd] * k[k_row + (unsigned long long)kd];
                }
                s_red[tid] = partial;
                __syncthreads();
                for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride && (tid + stride) < bdim) {
                        s_red[tid] += s_red[tid + stride];
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    float bias_val = 0.0f;
                    if (bias != 0) {
                        unsigned long long b_idx = bias_off
                            + (unsigned long long)b * bias_b_stride
                            + (unsigned long long)h * bias_h_stride
                            + (unsigned long long)q_idx * bias_q_stride
                            + (unsigned long long)kv_idx * bias_k_stride;
                        bias_val = bias[b_idx];
                    }
                    float pre_sc = 0.0f;
                    s_scores[tk] = fire_w14_flex_score_mod(
                        s_red[0] * scale, bias_val, b, h, num_heads, q_idx, kv_idx,
                        score_mod_code, softcap, slopes, slopes_off,
                        slopes_b_stride, slopes_h_stride, &pre_sc
                    );
                }
                __syncthreads();
            }

            if (tid == 0u) {
                float m_old = s_m_shared;
                float m_new = m_old;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float sc = s_scores[tk];
                    int sc_nan = fire_w14_isnan_f32(sc);
                    if (sc_nan != 0 || (sc != neg_inf && fire_w14_isnan_f32(m_new) == 0 && (m_new == neg_inf || sc > m_new))) {
                        m_new = sc;
                    }
                }
                float alpha = (m_old == neg_inf || m_new == neg_inf) ? 0.0f : expf(m_old - m_new);
                float l_new = s_l_shared * alpha;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float sc = s_scores[tk];
                    float p = (sc == neg_inf || m_new == neg_inf) ? 0.0f : expf(sc - m_new);
                    s_probs[tk] = p;
                    l_new += p;
                }
                s_alpha = alpha;
                s_m_shared = m_new;
                s_l_shared = l_new;
            }
            __syncthreads();

            if (d < head_dim_v) {
                float pv = 0.0f;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float p = s_probs[tk];
                    if (p != 0.0f) {
                        unsigned long long v_row = v_off + v_head_base
                            + (unsigned long long)(k_start + tk) * (unsigned long long)head_dim_v;
                        pv += p * v[v_row + (unsigned long long)d];
                    }
                }
                acc = acc * s_alpha + pv;
            }
            __syncthreads();
        }

        int valid_or_nan = ((s_l_shared > 0.0f && s_m_shared != neg_inf)
            || fire_w14_isnan_f32(s_l_shared) != 0
            || fire_w14_isnan_f32(s_m_shared) != 0) ? 1 : 0;
        if (d < head_dim_v) {
            if (valid_or_nan != 0) {
                out[out_base + (unsigned long long)d] = acc / s_l_shared;
            } else {
                out[out_base + (unsigned long long)d] = 0.0f;
            }
        }
        if (d_base == 0u && tid == 0u) {
            if (valid_or_nan != 0) {
                lse[row_id] = s_m_shared + logf(s_l_shared);
            } else {
                lse[row_id] = neg_inf;
            }
        }
        __syncthreads();
    }
}
"#
);

// 2. FlexAttention Backward (`fire_rocm_flex_attention_bwd_f32`)

/// Standalone HIPRTC ROCm kernel for FlexAttention backward (`fire_rocm_flex_attention_bwd_f32`)
/// computing analytical `dq`, `dk`, `dv`, and optional `dbias` via `atomicAdd`, including exact
/// `sech^2(pre / softcap)` derivative for logit softcapping and all-masked row zero-gradient guard.
pub const HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC: &str = concat!(
    hip_wave14_flex_helpers_str!(),
    r#"
extern "C" __global__ void fire_rocm_flex_attention_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ block_mask,
    const unsigned char* __restrict__ doc_ids,
    const float* __restrict__ slopes,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dbias,
    unsigned long long go_off,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long out_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned long long bm_off,
    unsigned long long doc_off,
    unsigned long long slopes_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int head_dim_v,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    float softcap,
    unsigned int prefix_len,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned long long bm_b_stride,
    unsigned long long bm_h_stride,
    unsigned int num_q_blocks,
    unsigned int num_k_blocks,
    unsigned int block_size_q,
    unsigned int block_size_k,
    unsigned long long doc_b_stride,
    unsigned int doc_seq_len,
    int doc_is_i64,
    unsigned long long slopes_b_stride,
    unsigned long long slopes_h_stride
) {
    const unsigned int TILE_K = 32u;
    __shared__ float s_red[256];
    __shared__ float s_p[32];
    __shared__ float s_ds_pre[32];
    __shared__ float s_delta;

    unsigned int q_idx = blockIdx.x;
    unsigned int h = blockIdx.y;
    unsigned int b = blockIdx.z;
    if (b >= batch || h >= num_heads || q_idx >= seq_q || head_dim == 0u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    if (bdim == 0u || bdim > 256u) return;

    unsigned int group = (num_heads >= num_kv_heads) ? (num_heads / num_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    unsigned int kv_h = h / group;
    if (kv_h >= num_kv_heads) kv_h = num_kv_heads - 1u;

    unsigned long long row_id = ((unsigned long long)b * (unsigned long long)num_heads + (unsigned long long)h)
        * (unsigned long long)seq_q + (unsigned long long)q_idx;
    unsigned long long q_row_off = row_id * (unsigned long long)head_dim;
    unsigned long long o_row_off = row_id * (unsigned long long)head_dim_v;
    unsigned long long k_head_base = ((unsigned long long)b * (unsigned long long)num_kv_heads + (unsigned long long)kv_h)
        * (unsigned long long)seq_k * (unsigned long long)head_dim;
    unsigned long long v_head_base = ((unsigned long long)b * (unsigned long long)num_kv_heads + (unsigned long long)kv_h)
        * (unsigned long long)seq_k * (unsigned long long)head_dim_v;

    for (unsigned int d = tid; d < head_dim; d += bdim) {
        dq[q_row_off + (unsigned long long)d] = 0.0f;
    }

    float lse_val = lse[lse_off + row_id];
    float neg_inf = fire_w14_neg_inf();
    if (seq_k == 0u || head_dim_v == 0u || lse_val == neg_inf || (fire_w14_isinf_f32(lse_val) != 0 && lse_val < 0.0f)) {
        return;
    }

    // D = dot(grad_out, out)
    float d_partial = 0.0f;
    for (unsigned int d = tid; d < head_dim_v; d += bdim) {
        d_partial += grad_out[go_off + o_row_off + (unsigned long long)d]
            * out[out_off + o_row_off + (unsigned long long)d];
    }
    s_red[tid] = d_partial;
    __syncthreads();
    for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && (tid + stride) < bdim) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        s_delta = s_red[0];
    }
    __syncthreads();

    int has_softcap = ((score_mod_code == 4u || score_mod_code == 5u) && softcap > 0.0f) ? 1 : 0;

    for (unsigned int k_start = 0u; k_start < seq_k; k_start += TILE_K) {
        unsigned int tile_len = seq_k - k_start;
        if (tile_len > TILE_K) tile_len = TILE_K;

        for (unsigned int tk = 0u; tk < tile_len; ++tk) {
            unsigned int kv_idx = k_start + tk;
            int unmasked = fire_w14_flex_unmasked(
                b, h, q_idx, kv_idx, score_mod_code, window_size, prefix_len,
                block_mask, bm_off, bm_b_stride, bm_h_stride,
                num_q_blocks, num_k_blocks, block_size_q, block_size_k,
                doc_ids, doc_off, doc_b_stride, doc_seq_len, doc_is_i64
            );
            if (unmasked == 0) {
                if (tid == 0u) {
                    s_p[tk] = 0.0f;
                    s_ds_pre[tk] = 0.0f;
                }
                __syncthreads();
                continue;
            }

            unsigned long long k_off_row = k_head_base + (unsigned long long)kv_idx * (unsigned long long)head_dim;
            unsigned long long v_off_row = v_head_base + (unsigned long long)kv_idx * (unsigned long long)head_dim_v;

            // Compute Q.K dot product
            float qk_part = 0.0f;
            for (unsigned int d = tid; d < head_dim; d += bdim) {
                qk_part += q[q_off + q_row_off + (unsigned long long)d]
                    * k[k_off + k_off_row + (unsigned long long)d];
            }
            s_red[tid] = qk_part;
            __syncthreads();
            for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride && (tid + stride) < bdim) {
                    s_red[tid] += s_red[tid + stride];
                }
                __syncthreads();
            }
            float qk_dot = s_red[0];
            __syncthreads();

            // Compute dO.V dot product
            float dov_part = 0.0f;
            for (unsigned int d = tid; d < head_dim_v; d += bdim) {
                dov_part += grad_out[go_off + o_row_off + (unsigned long long)d]
                    * v[v_off + v_off_row + (unsigned long long)d];
            }
            s_red[tid] = dov_part;
            __syncthreads();
            for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride && (tid + stride) < bdim) {
                    s_red[tid] += s_red[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0u) {
                float dp = s_red[0];
                unsigned long long b_rel = (unsigned long long)b * bias_b_stride
                    + (unsigned long long)h * bias_h_stride
                    + (unsigned long long)q_idx * bias_q_stride
                    + (unsigned long long)kv_idx * bias_k_stride;
                float bias_val = (bias != 0) ? bias[bias_off + b_rel] : 0.0f;
                float pre_sc = 0.0f;
                float mod_sc = fire_w14_flex_score_mod(
                    qk_dot * scale, bias_val, b, h, num_heads, q_idx, kv_idx,
                    score_mod_code, softcap, slopes, slopes_off,
                    slopes_b_stride, slopes_h_stride, &pre_sc
                );
                float p = expf(mod_sc - lse_val);
                float ds_mod = p * (dp - s_delta);
                float ds_pre = ds_mod;
                if (has_softcap != 0) {
                    float t = tanhf(pre_sc / softcap);
                    float sech2 = 1.0f - t * t;
                    ds_pre = ds_mod * sech2;
                }
                s_p[tk] = p;
                s_ds_pre[tk] = ds_pre;
                if (dbias != 0) {
                    atomicAdd(&dbias[b_rel], ds_mod);
                }
            }
            __syncthreads();
        }

        for (unsigned int d = tid; d < head_dim; d += bdim) {
            float qv = q[q_off + q_row_off + (unsigned long long)d];
            float dq_acc = 0.0f;
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned long long k_pos = k_head_base
                    + (unsigned long long)(k_start + tk) * (unsigned long long)head_dim
                    + (unsigned long long)d;
                float ds_s = s_ds_pre[tk] * scale;
                if (ds_s != 0.0f) {
                    dq_acc += ds_s * k[k_off + k_pos];
                    atomicAdd(&dk[k_pos], ds_s * qv);
                }
            }
            dq[q_row_off + (unsigned long long)d] += dq_acc;
        }
        for (unsigned int d = tid; d < head_dim_v; d += bdim) {
            float dov = grad_out[go_off + o_row_off + (unsigned long long)d];
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                float p = s_p[tk];
                if (p != 0.0f) {
                    unsigned long long v_pos = v_head_base
                        + (unsigned long long)(k_start + tk) * (unsigned long long)head_dim_v
                        + (unsigned long long)d;
                    atomicAdd(&dv[v_pos], p * dov);
                }
            }
        }
        __syncthreads();
    }
}
"#
);

// 3. Channels-Last 2D Permutation (`fire_rocm_channels_last_2d_permute`)

/// Standalone HIPRTC ROCm kernel for generic byte-width 4D NCHW <-> NHWC permutation
/// (`to_channels_last != 0` converts `[N, C, H, W]` -> `[N, H, W, C]`; `0` converts reverse).
pub const HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC: &str = r#"
extern "C" __global__ void fire_rocm_channels_last_2d_permute(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int height,
    unsigned int width,
    unsigned int elem_bytes,
    int to_channels_last
) {
    if (n_batch == 0u || channels == 0u || height == 0u || width == 0u || elem_bytes == 0u) {
        return;
    }
    unsigned long long total = (unsigned long long)n_batch
        * (unsigned long long)channels
        * (unsigned long long)height
        * (unsigned long long)width;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long eb = (unsigned long long)elem_bytes;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned long long src_elem;
        if (to_channels_last != 0) {
            // dst is [N, H, W, C], src is [N, C, H, W]
            unsigned int c = (unsigned int)(tmp % (unsigned long long)channels);
            tmp /= (unsigned long long)channels;
            unsigned int w = (unsigned int)(tmp % (unsigned long long)width);
            tmp /= (unsigned long long)width;
            unsigned int h = (unsigned int)(tmp % (unsigned long long)height);
            tmp /= (unsigned long long)height;
            unsigned int n = (unsigned int)tmp;
            src_elem = ((((unsigned long long)n * (unsigned long long)channels + (unsigned long long)c)
                * (unsigned long long)height + (unsigned long long)h)
                * (unsigned long long)width + (unsigned long long)w);
        } else {
            // dst is [N, C, H, W], src is [N, H, W, C]
            unsigned int w = (unsigned int)(tmp % (unsigned long long)width);
            tmp /= (unsigned long long)width;
            unsigned int h = (unsigned int)(tmp % (unsigned long long)height);
            tmp /= (unsigned long long)height;
            unsigned int c = (unsigned int)(tmp % (unsigned long long)channels);
            tmp /= (unsigned long long)channels;
            unsigned int n = (unsigned int)tmp;
            src_elem = ((((unsigned long long)n * (unsigned long long)height + (unsigned long long)h)
                * (unsigned long long)width + (unsigned long long)w)
                * (unsigned long long)channels + (unsigned long long)c);
        }
        unsigned long long sb = (src_off + src_elem) * eb;
        unsigned long long db = gid * eb;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[db + (unsigned long long)k] = src[sb + (unsigned long long)k];
        }
    }
}
"#;

// 4. Channels-Last 3D Permutation (`fire_rocm_channels_last_3d_permute`)

/// Standalone HIPRTC ROCm kernel for generic byte-width 5D NCDHW <-> NDHWC permutation
/// (`to_channels_last != 0` converts `[N, C, D, H, W]` -> `[N, D, H, W, C]`; `0` converts reverse).
pub const HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC: &str = r#"
extern "C" __global__ void fire_rocm_channels_last_3d_permute(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned int n_batch,
    unsigned int channels,
    unsigned int depth,
    unsigned int height,
    unsigned int width,
    unsigned int elem_bytes,
    int to_channels_last
) {
    if (n_batch == 0u || channels == 0u || depth == 0u || height == 0u || width == 0u || elem_bytes == 0u) {
        return;
    }
    unsigned long long total = (unsigned long long)n_batch
        * (unsigned long long)channels
        * (unsigned long long)depth
        * (unsigned long long)height
        * (unsigned long long)width;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long eb = (unsigned long long)elem_bytes;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned long long src_elem;
        if (to_channels_last != 0) {
            // dst is [N, D, H, W, C], src is [N, C, D, H, W]
            unsigned int c = (unsigned int)(tmp % (unsigned long long)channels);
            tmp /= (unsigned long long)channels;
            unsigned int w = (unsigned int)(tmp % (unsigned long long)width);
            tmp /= (unsigned long long)width;
            unsigned int h = (unsigned int)(tmp % (unsigned long long)height);
            tmp /= (unsigned long long)height;
            unsigned int d = (unsigned int)(tmp % (unsigned long long)depth);
            tmp /= (unsigned long long)depth;
            unsigned int n = (unsigned int)tmp;
            src_elem = (((((unsigned long long)n * (unsigned long long)channels + (unsigned long long)c)
                * (unsigned long long)depth + (unsigned long long)d)
                * (unsigned long long)height + (unsigned long long)h)
                * (unsigned long long)width + (unsigned long long)w);
        } else {
            // dst is [N, C, D, H, W], src is [N, D, H, W, C]
            unsigned int w = (unsigned int)(tmp % (unsigned long long)width);
            tmp /= (unsigned long long)width;
            unsigned int h = (unsigned int)(tmp % (unsigned long long)height);
            tmp /= (unsigned long long)height;
            unsigned int d = (unsigned int)(tmp % (unsigned long long)depth);
            tmp /= (unsigned long long)depth;
            unsigned int c = (unsigned int)(tmp % (unsigned long long)channels);
            tmp /= (unsigned long long)channels;
            unsigned int n = (unsigned int)tmp;
            src_elem = (((((unsigned long long)n * (unsigned long long)depth + (unsigned long long)d)
                * (unsigned long long)height + (unsigned long long)h)
                * (unsigned long long)width + (unsigned long long)w)
                * (unsigned long long)channels + (unsigned long long)c);
        }
        unsigned long long sb = (src_off + src_elem) * eb;
        unsigned long long db = gid * eb;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[db + (unsigned long long)k] = src[sb + (unsigned long long)k];
        }
    }
}
"#;

// 5. Arbitrary Rank <= 8 Strided Scatter (`fire_rocm_as_strided_scatter`)

/// Standalone HIPRTC ROCm kernel for `as_strided_scatter` (arbitrary rank `<= 8`, generic
/// byte-width across all 17 dtypes, scattering into a cloned base buffer with bounds checking).
pub const HIP_WAVE14_AS_STRIDED_SCATTER_SRC: &str = r#"
extern "C" __global__ void fire_rocm_as_strided_scatter(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned long long dst_off,
    unsigned long long dst_numel,
    unsigned long long src_numel,
    unsigned int rank,
    unsigned int elem_bytes,
    unsigned long long sz0,
    unsigned long long sz1,
    unsigned long long sz2,
    unsigned long long sz3,
    unsigned long long sz4,
    unsigned long long sz5,
    unsigned long long sz6,
    unsigned long long sz7,
    unsigned long long ds0,
    unsigned long long ds1,
    unsigned long long ds2,
    unsigned long long ds3,
    unsigned long long ds4,
    unsigned long long ds5,
    unsigned long long ds6,
    unsigned long long ds7,
    unsigned long long ss0,
    unsigned long long ss1,
    unsigned long long ss2,
    unsigned long long ss3,
    unsigned long long ss4,
    unsigned long long ss5,
    unsigned long long ss6,
    unsigned long long ss7
) {
    if (rank > 8u || elem_bytes == 0u || src_numel == 0ULL) return;
    unsigned long long sizes[8] = { sz0, sz1, sz2, sz3, sz4, sz5, sz6, sz7 };
    unsigned long long d_strides[8] = { ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7 };
    unsigned long long s_strides[8] = { ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7 };

    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long eb = (unsigned long long)elem_bytes;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < src_numel;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned long long d_pos = dst_off;
        unsigned long long s_pos = src_off;
        for (int d = (int)rank - 1; d >= 0; --d) {
            unsigned long long sz = sizes[d];
            if (sz == 0ULL) return;
            unsigned long long coord = tmp % sz;
            tmp /= sz;
            d_pos += coord * d_strides[d];
            s_pos += coord * s_strides[d];
        }
        if (d_pos < dst_numel) {
            unsigned long long db = d_pos * eb;
            unsigned long long sb = s_pos * eb;
            for (unsigned int k = 0u; k < elem_bytes; ++k) {
                dst[db + (unsigned long long)k] = src[sb + (unsigned long long)k];
            }
        }
    }
}
"#;
