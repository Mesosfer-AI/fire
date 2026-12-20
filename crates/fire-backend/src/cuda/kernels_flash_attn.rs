//! FlashAttention-2 forward/backward, SM75 attention backward (`include_str!("attention_sm75.cu")`),
//! fused attention softmax forward/backward, and extended cross-entropy backward CUDA kernels.

use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_strided_compare::{
    CUDA_P2_ARANGE_SRC, CUDA_P2_CAST_STRIDED_SRC, CUDA_P2_COMPARE_BROADCAST_SRC,
    CUDA_P2_COMPARE_SCALAR_SRC, CUDA_P2_FLOAT_PRED_SRC, CUDA_P2_LOGICAL_BINARY_SRC,
    CUDA_P2_LOGICAL_UNARY_SRC, CUDA_P2_MASKED_FILL_STRIDED_SRC, CUDA_P2_REDUCE_BLOCK_SRC,
    CUDA_P2_REDUCE_STAGE1_SRC, CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
    CUDA_P2_STRIDED_TO_DENSE_SRC, CUDA_P2_WHERE_BROADCAST_SRC,
};

/// Shared FlashAttention-2 warp-shuffle & masking helpers (`#include`-free).
macro_rules! cuda_p2_flash_helpers_str {
    () => {
        r#"
__device__ __forceinline__ float fire_p2_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float fire_p2_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ int fire_p2_flash_unmasked(
    unsigned int q_idx,
    unsigned int kv_idx,
    unsigned int score_mod_code,
    unsigned int window_size
) {
    if (score_mod_code == 1u) {
        return (kv_idx <= q_idx) ? 1 : 0;
    }
    if (score_mod_code == 2u) {
        if (kv_idx > q_idx) return 0;
        if (window_size > 0u && (q_idx - kv_idx) >= window_size) return 0;
        return 1;
    }
    return 1;
}
"#
    };
}

// 4. Shared-Memory Tiled FlashAttention-2 Forward & Atomic-Free Backward

/// Standalone NVRTC shared-memory tiled FlashAttention-2 forward kernel (`head_dim <= 128`,
/// direct `F32`/`F16`/`BF16` load/store, `Noop`/`Causal`/`SlidingWindow`/`BiasTensor`, GQA,
/// causal/window loop pruning, and exact all-masked row semantics `out = 0.0`, `lse = -INFINITY`).
pub const CUDA_P2_FLASH_ATTN_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_fwd_p2(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BC = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_k[16 * 132];
    __shared__ float s_v[16 * 132];

    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    if (b >= batch || h >= num_heads || seq_q == 0u || head_dim == 0u || head_dim > 128u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_q_min = blockIdx.x * 4u;
    if (block_q_min >= seq_q) return;
    unsigned int block_q_max = (block_q_min + 3u < seq_q) ? (block_q_min + 3u) : (seq_q - 1u);
    unsigned int q_idx = block_q_min + warp_id;
    int q_active = (q_idx < seq_q) ? 1 : 0;

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h / gqa_ratio;

    unsigned long long q_head_base = q_off + (((unsigned long long)b * num_heads + h) * seq_q) * head_dim;
    unsigned long long kv_head_base_k = k_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long kv_head_base_v = v_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long out_head_base = (((unsigned long long)b * num_heads + h) * seq_q) * head_dim;
    unsigned long long lse_head_base = ((unsigned long long)b * num_heads + h) * seq_q;
    unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

    float q_reg[4];
    float o_acc[4];
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        q_reg[c] = (q_active != 0 && d < head_dim)
            ? (fire_load_elem(q, q_head_base + (unsigned long long)q_idx * head_dim + d, dtype_code) * scale)
            : 0.0f;
        o_acc[c] = 0.0f;
    }

    unsigned int kv_start = 0u;
    unsigned int kv_end = seq_k;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        unsigned long long end_u64 = (unsigned long long)block_q_max + 1ULL;
        kv_end = (end_u64 < (unsigned long long)seq_k) ? (unsigned int)end_u64 : seq_k;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long qmin_plus1 = (unsigned long long)block_q_min + 1ULL;
            if (qmin_plus1 > (unsigned long long)window_size) {
                unsigned long long st = qmin_plus1 - (unsigned long long)window_size;
                kv_start = (st < (unsigned long long)kv_end) ? (unsigned int)st : kv_end;
            }
        }
    }

    float m_i = fire_p2_neg_inf();
    float l_i = 0.0f;
    int any_valid = 0;

    for (unsigned int kv_base = kv_start; kv_base < kv_end; kv_base += BC) {
        unsigned int tile_len = (kv_base + BC <= kv_end) ? BC : (kv_end - kv_base);
        unsigned int total_tile = tile_len * head_dim;
        for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
            unsigned int tk = idx / head_dim;
            unsigned int d = idx - tk * head_dim;
            unsigned long long kv_pos = (unsigned long long)(kv_base + tk) * head_dim + d;
            s_k[tk * D_STRIDE + d] = fire_load_elem(k, kv_head_base_k + kv_pos, dtype_code);
            s_v[tk * D_STRIDE + d] = fire_load_elem(v, kv_head_base_v + kv_pos, dtype_code);
        }
        __syncthreads();

        if (q_active != 0) {
            unsigned long long bias_row_base = bias_bh_base + (unsigned long long)q_idx * bias_q_stride;
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kv_idx = kv_base + tk;
                if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                    continue;
                }
                const float* k_row = &s_k[tk * D_STRIDE];
                float partial = 0.0f;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        partial += q_reg[c] * k_row[d];
                    }
                }
                float score = fire_p2_warp_sum(partial);
                if (has_bias != 0) {
                    score += fire_load_elem(bias, bias_row_base + (unsigned long long)kv_idx * bias_k_stride, bias_dtype_code);
                }
                if (isinf(score) && score < 0.0f) {
                    continue;
                }
                const float* v_row = &s_v[tk * D_STRIDE];
                if (any_valid == 0) {
                    m_i = score;
                    if (isnan(score)) {
                        l_i = score;
                        for (unsigned int c = 0u; c < 4u; ++c) {
                            unsigned int d = lane + c * 32u;
                            if (d < head_dim) {
                                o_acc[c] = score;
                            }
                        }
                    } else {
                        l_i = 1.0f;
                        for (unsigned int c = 0u; c < 4u; ++c) {
                            unsigned int d = lane + c * 32u;
                            if (d < head_dim) {
                                o_acc[c] = v_row[d];
                            }
                        }
                    }
                    any_valid = 1;
                } else {
                    float m_new = (isnan(m_i) || isnan(score)) ? (m_i + score) : fmaxf(m_i, score);
                    float alpha = expf(m_i - m_new);
                    float p = expf(score - m_new);
                    l_i = l_i * alpha + p;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            o_acc[c] = o_acc[c] * alpha + p * v_row[d];
                        }
                    }
                    m_i = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_active != 0) {
        int valid_out = (any_valid != 0 && (l_i > 0.0f || isnan(l_i) || isnan(m_i))) ? 1 : 0;
        float inv_l = (valid_out != 0) ? (1.0f / l_i) : 0.0f;
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                float ov = (valid_out != 0) ? (o_acc[c] * inv_l) : 0.0f;
                fire_store_elem(out, out_head_base + (unsigned long long)q_idx * head_dim + d, dtype_code, ov);
            }
        }
        if (lane == 0u) {
            lse[lse_head_base + q_idx] = (valid_out != 0) ? (m_i + logf(l_i)) : fire_p2_neg_inf();
        }
    }
}
"#
);

/// Standalone NVRTC FlashAttention-2 backward prepass computing `delta[b, h, q] = dot(dO[q], O[q])`.
pub const CUDA_P2_FLASH_ATTN_BWD_PREP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_prep_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
    float* __restrict__ delta,
    unsigned long long go_off,
    unsigned long long o_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int head_dim,
    int dtype_code
) {
    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned int q_idx = blockIdx.x * 4u + warp_id;
    if (b >= batch || h >= num_heads || q_idx >= seq_q || head_dim == 0u || head_dim > 128u) {
        return;
    }

    unsigned long long row_rel = (((unsigned long long)b * num_heads + h) * seq_q + q_idx) * head_dim;
    float acc = 0.0f;
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (d < head_dim) {
            float gv = fire_load_elem(grad_out, go_off + row_rel + d, dtype_code);
            float ov = fire_load_elem(out, o_off + row_rel + d, dtype_code);
            acc += gv * ov;
        }
    }
    float total = fire_p2_warp_sum(acc);
    if (lane == 0u) {
        delta[((unsigned long long)b * num_heads + h) * seq_q + q_idx] = total;
    }
}
"#
);

/// Standalone NVRTC atomic-free KV-centric FlashAttention-2 backward kernel computing `dK` and `dV`
/// directly in `F32`/`F16`/`BF16` with causal/sliding-window pruning and GQA accumulation.
pub const CUDA_P2_FLASH_ATTN_BWD_DKV_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_dkv_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ delta,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ dk,
    unsigned char* __restrict__ dv,
    unsigned long long go_off,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BR = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_q[16 * 132];
    __shared__ float s_do[16 * 132];
    __shared__ float s_lse[16];
    __shared__ float s_delta[16];

    unsigned int b = blockIdx.z;
    unsigned int h_kv = blockIdx.y;
    if (b >= batch || h_kv >= num_kv_heads || seq_k == 0u || head_dim == 0u || head_dim > 128u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_kv_min = blockIdx.x * 4u;
    if (block_kv_min >= seq_k) return;
    unsigned int block_kv_max = (block_kv_min + 3u < seq_k) ? (block_kv_min + 3u) : (seq_k - 1u);
    unsigned int kv_idx = block_kv_min + warp_id;
    int kv_active = (kv_idx < seq_k) ? 1 : 0;

    unsigned long long kv_head_rel = ((unsigned long long)b * num_kv_heads + h_kv) * seq_k * head_dim;
    float k_reg[4];
    float v_reg[4];
    float dk_acc[4];
    float dv_acc[4];
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (kv_active != 0 && d < head_dim) {
            unsigned long long pos = kv_head_rel + (unsigned long long)kv_idx * head_dim + d;
            k_reg[c] = fire_load_elem(k, k_off + pos, dtype_code);
            v_reg[c] = fire_load_elem(v, v_off + pos, dtype_code);
        } else {
            k_reg[c] = 0.0f;
            v_reg[c] = 0.0f;
        }
        dk_acc[c] = 0.0f;
        dv_acc[c] = 0.0f;
    }

    unsigned int q_start = 0u;
    unsigned int q_end = seq_q;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        q_start = (block_kv_min < seq_q) ? block_kv_min : seq_q;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long max_q = (unsigned long long)block_kv_max + (unsigned long long)window_size;
            q_end = (max_q < (unsigned long long)seq_q) ? (unsigned int)max_q : seq_q;
        }
    }

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    for (unsigned int g = 0u; g < gqa_ratio; ++g) {
        unsigned int h = h_kv * gqa_ratio + g;
        unsigned long long bh_q_seq = ((unsigned long long)b * num_heads + h) * seq_q;
        unsigned long long q_head_base = q_off + bh_q_seq * head_dim;
        unsigned long long go_head_base = go_off + bh_q_seq * head_dim;
        unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

        for (unsigned int q_base = q_start; q_base < q_end; q_base += BR) {
            unsigned int tile_q = (q_base + BR <= q_end) ? BR : (q_end - q_base);
            unsigned int total_tile = tile_q * head_dim;
            for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
                unsigned int tq = idx / head_dim;
                unsigned int d = idx - tq * head_dim;
                unsigned long long rel = (unsigned long long)(q_base + tq) * head_dim + d;
                s_q[tq * D_STRIDE + d] = fire_load_elem(q, q_head_base + rel, dtype_code);
                s_do[tq * D_STRIDE + d] = fire_load_elem(grad_out, go_head_base + rel, dtype_code);
            }
            if (tid < tile_q) {
                s_lse[tid] = lse[lse_off + bh_q_seq + (unsigned long long)(q_base + tid)];
                s_delta[tid] = delta[bh_q_seq + (unsigned long long)(q_base + tid)];
            }
            __syncthreads();

            if (kv_active != 0) {
                unsigned long long bias_k_col = bias_bh_base + (unsigned long long)kv_idx * bias_k_stride;
                for (unsigned int tq = 0u; tq < tile_q; ++tq) {
                    unsigned int q_idx = q_base + tq;
                    if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                        continue;
                    }
                    float lse_q = s_lse[tq];
                    if (isinf(lse_q) && lse_q < 0.0f) {
                        continue;
                    }
                    const float* q_row = &s_q[tq * D_STRIDE];
                    const float* do_row = &s_do[tq * D_STRIDE];
                    float p_qk = 0.0f;
                    float p_dov = 0.0f;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            p_qk += q_row[d] * k_reg[c];
                            p_dov += do_row[d] * v_reg[c];
                        }
                    }
                    float dot_qk = fire_p2_warp_sum(p_qk);
                    float dot_dov = fire_p2_warp_sum(p_dov);
                    float score = dot_qk * scale;
                    if (has_bias != 0) {
                        score += fire_load_elem(bias, bias_k_col + (unsigned long long)q_idx * bias_q_stride, bias_dtype_code);
                    }
                    if (isinf(score) && score < 0.0f) {
                        continue;
                    }
                    float p = expf(score - lse_q);
                    float ds = p * (dot_dov - s_delta[tq]) * scale;
                    for (unsigned int c = 0u; c < 4u; ++c) {
                        unsigned int d = lane + c * 32u;
                        if (d < head_dim) {
                            dv_acc[c] += p * do_row[d];
                            dk_acc[c] += ds * q_row[d];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (kv_active != 0) {
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                unsigned long long out_pos = kv_head_rel + (unsigned long long)kv_idx * head_dim + d;
                fire_store_elem(dk, out_pos, dtype_code, dk_acc[c]);
                fire_store_elem(dv, out_pos, dtype_code, dv_acc[c]);
            }
        }
    }
}
"#
);

/// Standalone NVRTC atomic-free Q-centric FlashAttention-2 backward kernel computing `dQ`
/// directly in `F32`/`F16`/`BF16` with causal/sliding-window pruning and GQA support.
pub const CUDA_P2_FLASH_ATTN_BWD_DQ_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_flash_attn_bwd_dq_p2(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ delta,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ dq,
    unsigned long long go_off,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long v_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int num_kv_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    float scale,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride
) {
    const unsigned int BC = 16u;
    const unsigned int D_STRIDE = 132u;
    __shared__ float s_k[16 * 132];
    __shared__ float s_v[16 * 132];

    unsigned int b = blockIdx.z;
    unsigned int h = blockIdx.y;
    if (b >= batch || h >= num_heads || seq_q == 0u || head_dim == 0u || head_dim > 128u || num_kv_heads == 0u) {
        return;
    }

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    unsigned int block_q_min = blockIdx.x * 4u;
    if (block_q_min >= seq_q) return;
    unsigned int block_q_max = (block_q_min + 3u < seq_q) ? (block_q_min + 3u) : (seq_q - 1u);
    unsigned int q_idx = block_q_min + warp_id;
    int q_active = (q_idx < seq_q) ? 1 : 0;

    unsigned int gqa_ratio = num_heads / num_kv_heads;
    unsigned int h_kv = h / gqa_ratio;

    unsigned long long bh_q_seq = ((unsigned long long)b * num_heads + h) * seq_q;
    unsigned long long q_head_rel = bh_q_seq * head_dim;
    unsigned long long kv_head_base_k = k_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long kv_head_base_v = v_off + (((unsigned long long)b * num_kv_heads + h_kv) * seq_k) * head_dim;
    unsigned long long bias_bh_base = bias_off + (unsigned long long)b * bias_b_stride + (unsigned long long)h * bias_h_stride;

    float q_reg[4];
    float do_reg[4];
    float dq_acc[4];
    float lse_q = fire_p2_neg_inf();
    float delta_q = 0.0f;
    int row_valid = 0;
    if (q_active != 0) {
        lse_q = lse[lse_off + bh_q_seq + q_idx];
        delta_q = delta[bh_q_seq + q_idx];
        row_valid = (isinf(lse_q) && lse_q < 0.0f) ? 0 : 1;
    }
    for (unsigned int c = 0u; c < 4u; ++c) {
        unsigned int d = lane + c * 32u;
        if (q_active != 0 && d < head_dim) {
            unsigned long long rel = q_head_rel + (unsigned long long)q_idx * head_dim + d;
            q_reg[c] = fire_load_elem(q, q_off + rel, dtype_code);
            do_reg[c] = fire_load_elem(grad_out, go_off + rel, dtype_code);
        } else {
            q_reg[c] = 0.0f;
            do_reg[c] = 0.0f;
        }
        dq_acc[c] = 0.0f;
    }

    unsigned int kv_start = 0u;
    unsigned int kv_end = seq_k;
    if (score_mod_code == 1u || score_mod_code == 2u) {
        unsigned long long end_u64 = (unsigned long long)block_q_max + 1ULL;
        kv_end = (end_u64 < (unsigned long long)seq_k) ? (unsigned int)end_u64 : seq_k;
        if (score_mod_code == 2u && window_size > 0u) {
            unsigned long long qmin_plus1 = (unsigned long long)block_q_min + 1ULL;
            if (qmin_plus1 > (unsigned long long)window_size) {
                unsigned long long st = qmin_plus1 - (unsigned long long)window_size;
                kv_start = (st < (unsigned long long)kv_end) ? (unsigned int)st : kv_end;
            }
        }
    }

    for (unsigned int kv_base = kv_start; kv_base < kv_end; kv_base += BC) {
        unsigned int tile_len = (kv_base + BC <= kv_end) ? BC : (kv_end - kv_base);
        unsigned int total_tile = tile_len * head_dim;
        for (unsigned int idx = tid; idx < total_tile; idx += 128u) {
            unsigned int tk = idx / head_dim;
            unsigned int d = idx - tk * head_dim;
            unsigned long long kv_pos = (unsigned long long)(kv_base + tk) * head_dim + d;
            s_k[tk * D_STRIDE + d] = fire_load_elem(k, kv_head_base_k + kv_pos, dtype_code);
            s_v[tk * D_STRIDE + d] = fire_load_elem(v, kv_head_base_v + kv_pos, dtype_code);
        }
        __syncthreads();

        if (row_valid != 0) {
            unsigned long long bias_row_base = bias_bh_base + (unsigned long long)q_idx * bias_q_stride;
            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kv_idx = kv_base + tk;
                if (fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) == 0) {
                    continue;
                }
                const float* k_row = &s_k[tk * D_STRIDE];
                const float* v_row = &s_v[tk * D_STRIDE];
                float p_qk = 0.0f;
                float p_dov = 0.0f;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        p_qk += q_reg[c] * k_row[d];
                        p_dov += do_reg[c] * v_row[d];
                    }
                }
                float dot_qk = fire_p2_warp_sum(p_qk);
                float dot_dov = fire_p2_warp_sum(p_dov);
                float score = dot_qk * scale;
                if (has_bias != 0) {
                    score += fire_load_elem(bias, bias_row_base + (unsigned long long)kv_idx * bias_k_stride, bias_dtype_code);
                }
                if (isinf(score) && score < 0.0f) {
                    continue;
                }
                float p = expf(score - lse_q);
                float ds = p * (dot_dov - delta_q) * scale;
                for (unsigned int c = 0u; c < 4u; ++c) {
                    unsigned int d = lane + c * 32u;
                    if (d < head_dim) {
                        dq_acc[c] += ds * k_row[d];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_active != 0) {
        for (unsigned int c = 0u; c < 4u; ++c) {
            unsigned int d = lane + c * 32u;
            if (d < head_dim) {
                fire_store_elem(dq, q_head_rel + (unsigned long long)q_idx * head_dim + d, dtype_code, dq_acc[c]);
            }
        }
    }
}
"#
);

// 5. Wave 3 (`P3`) cuBLAS Attention Softmax Fwd/Bwd, Half2 Embedding Bwd, & Async CE Bwd

/// Standalone NVRTC single-pass block-per-row masked softmax kernel (`fire_cuda_attn_softmax_fwd_p3`)
/// operating in-place on `S = scale * (Q @ K^T)` from `cuBLAS` (`F32`/`F16`/`BF16`), writing `P`
/// in-place and `LSE` (`F32`), with register caching for `seq_k <= 1024`, mask-first `Inf`/`NaN`
/// isolation, and exact all-masked `-inf` row handling.
pub const CUDA_P3_ATTN_SOFTMAX_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_p3_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (b > a) ? b : a;
}

// Exact D12 specialization. Keep the reference pairing t,t+256 and both
// levels of its FP32 reduction tree. Invalid entries never participate.
extern "C" __global__ void fire_cuda_attn_softmax512(
    const float* __restrict__ scores, unsigned short* __restrict__ probs,
    const unsigned char* __restrict__ bias, float* __restrict__ lse,
    unsigned long long bias_off, unsigned int batch, unsigned int num_heads,
    unsigned int seq_q, unsigned int seq_k, unsigned int mask, unsigned int window_size,
    int has_bias, int scores_dtype_code, int probs_dtype_code, int bias_dtype_code,
    unsigned long long bs, unsigned long long hs, unsigned long long qs,
    unsigned long long ks, unsigned int query_start, unsigned int full_seq_q,
    unsigned long long lse_off
) {
    __shared__ float maxima[8], sums[8];
    const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned row = blockIdx.x, q = row & 511, head = row >> 9;
    const unsigned long long offset = (unsigned long long)row * 512 + t;
    unsigned long long base = 0;
    if (has_bias)
        base = bias_off + (head / num_heads)*bs + (head % num_heads)*hs + q*qs;
    float s[2];
    bool valid[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned col = t + j*256;
        float v = fire_p2_neg_inf();
        if (fire_p2_flash_unmasked(q, col, mask, window_size)) {
            if (has_bias) {
                float b = fire_load_elem(bias, base + col*ks, bias_dtype_code);
                if (b != fire_p2_neg_inf()) v = scores[offset + j*256] + b;
            } else {
                v = scores[offset + j*256];
            }
        }
        s[j] = v;
        valid[j] = v != fire_p2_neg_inf();
    }
    float mx = fire_p3_max_nan(s[0], s[1]);
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        mx = fire_p3_max_nan(mx, __shfl_down_sync(0xffffffffu, mx, d));
    if (!lane) maxima[warp] = mx;
    __syncthreads();
    if (!warp) {
        mx = lane < 8 ? maxima[lane] : fire_p2_neg_inf();
        #pragma unroll
        for (int d = 4; d; d >>= 1)
            mx = fire_p3_max_nan(mx, __shfl_down_sync(0xffffffffu, mx, d));
        if (!lane) maxima[0] = mx;
    }
    __syncthreads();
    mx = maxima[0];
    float a = valid[0] ? expf(s[0]-mx) : 0.f;
    float b = valid[1] ? expf(s[1]-mx) : 0.f;
    float sum = a+b;
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = lane < 8 ? sums[lane] : 0.f;
        #pragma unroll
        for (int d = 4; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) sums[0] = sum;
    }
    __syncthreads();
    sum = sums[0];
    const bool empty = mx == fire_p2_neg_inf();
    const float inv = empty ? 0.f : 1.f/sum;
    if (!t) lse[lse_off + row] = empty ? fire_p2_neg_inf() : mx + logf(sum);
    float p0 = valid[0] ? a*inv : 0.f;
    float p1 = valid[1] ? b*inv : 0.f;
    probs[offset] = (probs_dtype_code == 2) ? fire_f32_to_bf16(p0) : fire_f32_to_f16(p0);
    probs[offset+256] = (probs_dtype_code == 2) ? fire_f32_to_bf16(p1) : fire_f32_to_f16(p1);
}

extern "C" __global__ void fire_cuda_attn_softmax_fwd_p3(
    const unsigned char* scores,
    unsigned char* probs,
    const unsigned char* __restrict__ bias,
    float* __restrict__ lse,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int scores_dtype_code,
    int probs_dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned int query_start,
    unsigned int full_seq_q,
    unsigned long long lse_off
) {
    __shared__ float s_val[8];
    __shared__ float s_sum[8];
    __shared__ int s_has[8];

    unsigned long long total_rows =
        (unsigned long long)batch * (unsigned long long)num_heads * (unsigned long long)seq_q;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        // Scores are compact. O, dO and logsumexp retain their full head pitch.
        const unsigned long long full_row = (row / seq_q) * full_seq_q + query_start + row % seq_q;
        unsigned int q_idx = query_start + (unsigned int)(row % (unsigned long long)seq_q);
        unsigned long long tmp = row / (unsigned long long)seq_q;
        unsigned int h = (unsigned int)(tmp % (unsigned long long)num_heads);
        unsigned int b = (unsigned int)(tmp / (unsigned long long)num_heads);
        unsigned long long row_base = row * (unsigned long long)seq_k;
        unsigned long long bias_row_base = (has_bias != 0)
            ? (bias_off
                + (unsigned long long)b * bias_b_stride
                + (unsigned long long)h * bias_h_stride
                + (unsigned long long)q_idx * bias_q_stride)
            : 0ULL;

        float reg_s[4];
        unsigned char reg_ok[4];
        float local_max = fire_p2_neg_inf();
        int has_val = 0;

        unsigned int c_idx = 0u;
        for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
            int ok = fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size);
            float sc = fire_p2_neg_inf();
            if (ok != 0) {
                if (has_bias != 0) {
                    float bv = fire_load_elem(
                        bias,
                        bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                        bias_dtype_code
                    );
                    if (isinf(bv) && bv < 0.0f) {
                        ok = 0;
                    } else {
                        sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (isinf(sc) && sc < 0.0f) {
                            ok = 0;
                        }
                    }
                } else {
                    sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code);
                    if (isinf(sc) && sc < 0.0f) {
                        ok = 0;
                    }
                }
            }
            if (seq_k <= 1024u) {
                reg_s[c_idx] = sc;
                reg_ok[c_idx] = (unsigned char)ok;
            }
            if (ok != 0) {
                if (has_val == 0) {
                    local_max = sc;
                    has_val = 1;
                } else {
                    local_max = fire_p3_max_nan(local_max, sc);
                }
            }
            c_idx += 1u;
        }

        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, local_max, off);
            int oh = __shfl_down_sync(0xffffffffu, has_val, off);
            if (oh != 0) {
                if (has_val == 0) {
                    local_max = ov;
                    has_val = 1;
                } else {
                    local_max = fire_p3_max_nan(local_max, ov);
                }
            }
        }
        if (lane == 0u) {
            s_val[warp_id] = local_max;
            s_has[warp_id] = has_val;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wv = (lane < 8u) ? s_val[lane] : fire_p2_neg_inf();
            int wh = (lane < 8u) ? s_has[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, wv, off);
                int oh = __shfl_down_sync(0xffffffffu, wh, off);
                if (oh != 0) {
                    if (wh == 0) {
                        wv = ov;
                        wh = 1;
                    } else {
                        wv = fire_p3_max_nan(wv, ov);
                    }
                }
            }
            if (lane == 0u) {
                s_val[0] = wv;
                s_has[0] = wh;
            }
        }
        __syncthreads();

        int any_valid = s_has[0];
        float row_max = s_val[0];

        if (any_valid == 0) {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, 0.0f);
            }
            if (tid == 0u) {
                lse[lse_off + full_row] = fire_p2_neg_inf();
            }
            __syncthreads();
            continue;
        }

        float local_sum = 0.0f;
        if (seq_k <= 1024u) {
            c_idx = 0u;
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                if (reg_ok[c_idx] != 0u) {
                    float w = expf(reg_s[c_idx] - row_max);
                    reg_s[c_idx] = w;
                    local_sum += w;
                } else {
                    reg_s[c_idx] = 0.0f;
                }
                c_idx += 1u;
            }
        } else {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                int ok = fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size);
                if (ok != 0) {
                    float bv = 0.0f;
                    if (has_bias != 0) {
                        bv = fire_load_elem(
                            bias,
                            bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                            bias_dtype_code
                        );
                        if (isinf(bv) && bv < 0.0f) {
                            ok = 0;
                        }
                    }
                    if (ok != 0) {
                        float sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (!(isinf(sc) && sc < 0.0f)) {
                            local_sum += expf(sc - row_max);
                        }
                    }
                }
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0u) {
            s_sum[warp_id] = local_sum;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                ws += __shfl_down_sync(0xffffffffu, ws, off);
            }
            if (lane == 0u) {
                s_sum[0] = ws;
            }
        }
        __syncthreads();

        float sum_exp = s_sum[0];
        int valid_out = (sum_exp > 0.0f || isnan(sum_exp) || isnan(row_max)) ? 1 : 0;
        float inv_sum = (valid_out != 0) ? (1.0f / sum_exp) : 0.0f;
        if (tid == 0u) {
            lse[lse_off + full_row] = (valid_out != 0) ? (row_max + logf(sum_exp)) : fire_p2_neg_inf();
        }

        if (seq_k <= 1024u) {
            c_idx = 0u;
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                float pv = (reg_ok[c_idx] != 0u && valid_out != 0) ? (reg_s[c_idx] * inv_sum) : 0.0f;
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, pv);
                c_idx += 1u;
            }
        } else {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                float pv = 0.0f;
                if (valid_out != 0 && fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) != 0) {
                    int ok = 1;
                    float bv = 0.0f;
                    if (has_bias != 0) {
                        bv = fire_load_elem(
                            bias,
                            bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                            bias_dtype_code
                        );
                        if (isinf(bv) && bv < 0.0f) {
                            ok = 0;
                        }
                    }
                    if (ok != 0) {
                        float sc = fire_load_elem(scores, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                        if (!(isinf(sc) && sc < 0.0f)) {
                            pv = expf(sc - row_max) * inv_sum;
                        }
                    }
                }
                fire_store_elem(probs, row_base + (unsigned long long)kv_idx, probs_dtype_code, pv);
            }
        }
        __syncthreads();
    }
}
"#
);

/// Opt-in Turing MMA backward. Built only on a compatible live device.
pub(crate) const CUDA_SM75_ATTN_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    include_str!("attention_sm75.cu")
);

/// Standalone NVRTC fused attention backward softmax kernel (`fire_cuda_attn_softmax_bwd_p3`)
/// computing `delta = dot(dO, O)` per row in registers and overwriting `dP -> P` and
/// `S -> dS_unscaled = P * (dP - delta)` in a single pass (`scale` applied in `cuBLAS` `alpha`).
pub const CUDA_P3_ATTN_SOFTMAX_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_p2_flash_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_attn_softmax_bwd_p3(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ out,
    const float* __restrict__ lse,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ s_and_ds,
    const unsigned char* dp_in,
    unsigned char* p_out,
    unsigned long long go_off,
    unsigned long long o_off,
    unsigned long long lse_off,
    unsigned long long bias_off,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int seq_q,
    unsigned int seq_k,
    unsigned int head_dim,
    unsigned int score_mod_code,
    unsigned int window_size,
    int has_bias,
    int q_dtype_code,
    int scores_dtype_code,
    int bias_dtype_code,
    unsigned long long bias_b_stride,
    unsigned long long bias_h_stride,
    unsigned long long bias_q_stride,
    unsigned long long bias_k_stride,
    unsigned int query_start,
    unsigned int full_seq_q,
    const unsigned short* q_half, const unsigned short* k_half,
    float* q_float, float* k_float,
    unsigned long long q_off, unsigned long long k_off
) {
    __shared__ float s_delta[8];

    unsigned long long total_rows =
        (unsigned long long)batch * (unsigned long long)num_heads * (unsigned long long)seq_q;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        // Scores are compact. O, dO and logsumexp retain their full head pitch.
        const unsigned long long full_row = (row / seq_q) * full_seq_q + query_start + row % seq_q;
        unsigned long long o_row_base = full_row * (unsigned long long)head_dim;
        // Untiled MHA has one CTA per Q and K row. Pack both FP32 GEMM
        // operands before mask handling, including entirely masked rows.
        if (q_float != nullptr) {
            for (unsigned int d=tid; d<head_dim; d+=256u) {
                unsigned long long i=o_row_base+d;
                q_float[i]=(q_dtype_code==2) ? fire_bf16_to_f32(q_half[q_off+i]) : fire_f16_to_f32(q_half[q_off+i]);
                k_float[i]=(q_dtype_code==2) ? fire_bf16_to_f32(k_half[k_off+i]) : fire_f16_to_f32(k_half[k_off+i]);
            }
        }
        float local_dot = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += 256u) {
            float g = fire_load_elem(grad_out, go_off + o_row_base + (unsigned long long)d, q_dtype_code);
            float o = fire_load_elem(out, o_off + o_row_base + (unsigned long long)d, q_dtype_code);
            local_dot += g * o;
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0u) {
            s_delta[warp_id] = local_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wd = (lane < 8u) ? s_delta[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                wd += __shfl_down_sync(0xffffffffu, wd, off);
            }
            if (lane == 0u) {
                s_delta[0] = wd;
            }
        }
        __syncthreads();

        float delta = s_delta[0];
        float lse_q = lse[lse_off + full_row];
        unsigned long long row_base = row * (unsigned long long)seq_k;
        // Each CTA owns an entire dP row. FP16 P occupies the first half of
        // that FP32 row, so different CTAs never touch the same storage.
        const bool pack = q_dtype_code != scores_dtype_code;
        const unsigned long long p_base = pack ? 2ULL * row_base : row_base;

        if (isinf(lse_q) && lse_q < 0.0f) {
            for (unsigned int kv_idx = tid; kv_idx < seq_k; kv_idx += 256u) {
                fire_store_elem(p_out, p_base + kv_idx, q_dtype_code, 0.0f);
                fire_store_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned int q_idx = query_start + (unsigned int)(row % (unsigned long long)seq_q);
        unsigned long long tmp = row / (unsigned long long)seq_q;
        unsigned int h = (unsigned int)(tmp % (unsigned long long)num_heads);
        unsigned int b = (unsigned int)(tmp / (unsigned long long)num_heads);
        unsigned long long bias_row_base = (has_bias != 0)
            ? (bias_off
                + (unsigned long long)b * bias_b_stride
                + (unsigned long long)h * bias_h_stride
                + (unsigned long long)q_idx * bias_q_stride)
            : 0ULL;

        for (unsigned long long tile = 0; tile < seq_k; tile += 256ULL) {
            unsigned int kv_idx = (unsigned int)(tile + tid);
            float p = 0.0f;
            float ds = 0.0f;
            if (kv_idx < seq_k && fire_p2_flash_unmasked(q_idx, kv_idx, score_mod_code, window_size) != 0) {
                int ok = 1;
                float bv = 0.0f;
                if (has_bias != 0) {
                    bv = fire_load_elem(
                        bias,
                        bias_row_base + (unsigned long long)kv_idx * bias_k_stride,
                        bias_dtype_code
                    );
                    if (isinf(bv) && bv < 0.0f) {
                        ok = 0;
                    }
                }
                if (ok != 0) {
                    float sc = fire_load_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code) + bv;
                    if (!(isinf(sc) && sc < 0.0f)) {
                        float dp = fire_load_elem(dp_in, row_base + (unsigned long long)kv_idx, scores_dtype_code);
                        p = expf(sc - lse_q);
                        ds = p * (dp - delta);
                    }
                }
            }
            // Only tile zero can overwrite dP in its own tile. Every later
            // packed write lands in a previous tile, so fence all reads first.
            if (pack) __syncthreads();
            if (kv_idx >= seq_k) continue;
            fire_store_elem(p_out, p_base + kv_idx, q_dtype_code, p);
            fire_store_elem(s_and_ds, row_base + (unsigned long long)kv_idx, scores_dtype_code, ds);
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC asynchronous warp-shuffle extended cross-entropy backward kernel
/// (`fire_cuda_ce_ext_bwd_p3`) reading `*valid_count_ptr` directly on device with zero host sync.
pub const CUDA_P3_CE_EXT_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_p3_ce_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (b > a) ? b : a;
}

extern "C" __global__ void fire_cuda_ce_ext_bwd_p3(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    const unsigned long long* __restrict__ valid_count_ptr,
    unsigned char* __restrict__ grad_logits,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[8];
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long valid_count =
        (red_mode == 1u && valid_count_ptr != 0) ? valid_count_ptr[0] : 1ULL;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned long long out_base = r * vocab;
        if (target == ignore_index
            || target < 0LL
            || (unsigned long long)target >= vocab
            || (red_mode == 1u && valid_count == 0ULL)) {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned long long in_base = l_off + r * vocab;

        // Pass 1: warp-shuffle row max with NaN propagation.
        float local_max = __uint_as_float(0xFF800000u);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_max = fire_p3_ce_max_nan(local_max, v);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fire_p3_ce_max_nan(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0u) {
            s_buf[warp_id] = local_max;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float wm = (lane < 8u) ? s_buf[lane] : __uint_as_float(0xFF800000u);
            for (int off = 4; off > 0; off >>= 1) {
                wm = fire_p3_ce_max_nan(wm, __shfl_down_sync(0xffffffffu, wm, off));
            }
            if (lane == 0u) {
                s_buf[0] = wm;
            }
        }
        __syncthreads();
        float row_max = s_buf[0];

        // Pass 2: warp-shuffle sum_exp.
        float local_sum = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_sum += expf(v - row_max);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0u) {
            s_sum[warp_id] = local_sum;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                ws += __shfl_down_sync(0xffffffffu, ws, off);
            }
            if (lane == 0u) {
                s_sum[0] = ws;
            }
        }
        __syncthreads();
        float sum_exp = s_sum[0];

        float row_scale = 0.0f;
        if (red_mode == 0u) {
            row_scale = fire_load_elem(grad_out, go_off + r, dtype_code) * ext_scale;
        } else if (red_mode == 1u) {
            row_scale = (fire_load_elem(grad_out, go_off, dtype_code) / (float)valid_count) * ext_scale;
        } else {
            row_scale = fire_load_elem(grad_out, go_off, dtype_code) * ext_scale;
        }

        float inv_sum = 1.0f / sum_exp;
        float smooth_w = label_smoothing / (float)vocab;
        float target_w = 1.0f - label_smoothing;
        unsigned long long target_u = (unsigned long long)target;

        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float z = fire_load_elem(logits, in_base + c, dtype_code);
            float p = expf(z - row_max) * inv_sum;
            float q = (c == target_u) ? (smooth_w + target_w) : smooth_w;
            fire_store_elem(grad_logits, out_base + c, dtype_code, row_scale * (p - q));
        }
        __syncthreads();
    }
}
"#
);

/// Returns Wave 2/3 (`P2`/`P3`) standalone NVRTC `(entry_name, source)` pairs (not added to
/// `cuda_full_kernel_catalog()` so the 80-kernel catalog invariant remains unchanged).
pub fn p2_cuda_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "fire_cuda_strided_to_dense_p2",
            CUDA_P2_STRIDED_TO_DENSE_SRC,
        ),
        ("fire_cuda_cast_strided_p2", CUDA_P2_CAST_STRIDED_SRC),
        ("fire_cuda_pack_head128", CUDA_P2_STRIDED_TO_DENSE_SRC),
        ("fire_cuda_attn_softmax512", CUDA_P3_ATTN_SOFTMAX_FWD_SRC),
        (
            "fire_cuda_compare_broadcast_p2",
            CUDA_P2_COMPARE_BROADCAST_SRC,
        ),
        ("fire_cuda_compare_scalar_p2", CUDA_P2_COMPARE_SCALAR_SRC),
        ("fire_cuda_logical_unary_p2", CUDA_P2_LOGICAL_UNARY_SRC),
        ("fire_cuda_logical_binary_p2", CUDA_P2_LOGICAL_BINARY_SRC),
        ("fire_cuda_float_pred_p2", CUDA_P2_FLOAT_PRED_SRC),
        ("fire_cuda_where_broadcast_p2", CUDA_P2_WHERE_BROADCAST_SRC),
        (
            "fire_cuda_masked_fill_strided_p2",
            CUDA_P2_MASKED_FILL_STRIDED_SRC,
        ),
        ("fire_cuda_arange_p2", CUDA_P2_ARANGE_SRC),
        ("fire_cuda_reduce_axis_block_p2", CUDA_P2_REDUCE_BLOCK_SRC),
        (
            "fire_cuda_reduce_sum_squares_strided_p2",
            CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
        ),
        ("fire_cuda_reduce_stage1_p2", CUDA_P2_REDUCE_STAGE1_SRC),
        ("fire_cuda_flash_attn_fwd_p2", CUDA_P2_FLASH_ATTN_FWD_SRC),
        (
            "fire_cuda_flash_attn_bwd_prep_p2",
            CUDA_P2_FLASH_ATTN_BWD_PREP_SRC,
        ),
        (
            "fire_cuda_flash_attn_bwd_dkv_p2",
            CUDA_P2_FLASH_ATTN_BWD_DKV_SRC,
        ),
        (
            "fire_cuda_flash_attn_bwd_dq_p2",
            CUDA_P2_FLASH_ATTN_BWD_DQ_SRC,
        ),
        (
            "fire_cuda_attn_softmax_fwd_p3",
            CUDA_P3_ATTN_SOFTMAX_FWD_SRC,
        ),
        (
            "fire_cuda_attn_softmax_bwd_p3",
            CUDA_P3_ATTN_SOFTMAX_BWD_SRC,
        ),
        ("fire_cuda_ce_ext_bwd_p3", CUDA_P3_CE_EXT_BWD_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_balanced_delimiters(entry: &str, src: &str) {
        let mut stack: Vec<char> = Vec::new();
        let mut in_string = false;
        let mut escape = false;
        let mut chars = src.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_string {
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            if ch == '"' {
                in_string = true;
                continue;
            }
            if ch == '/' && chars.peek() == Some(&'/') {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            match ch {
                '{' | '(' | '[' => stack.push(ch),
                '}' | ')' | ']' => {
                    let expected = match ch {
                        '}' => '{',
                        ')' => '(',
                        ']' => '[',
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        stack.pop(),
                        Some(expected),
                        "unbalanced delimiter '{ch}' in P2 CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in P2 CUDA kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in P2 CUDA kernel '{entry}'"
        );
    }

    #[test]
    fn p2_cuda_catalog_has_22_unique_standalone_balanced_kernels() {
        let cat = p2_cuda_kernel_catalog();
        assert_eq!(cat.len(), 22);
        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(seen.insert(entry), "duplicate P2 kernel '{entry}'");
            assert!(
                !src.contains("#include"),
                "P2 CUDA kernel '{entry}' must have zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "P2 CUDA kernel '{entry}' missing expected signature '{sig}'"
            );
            assert_balanced_delimiters(entry, src);
        }
    }
}
