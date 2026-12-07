//! Wave 14 standalone HIPRTC ROCm C++ kernels (+12 catalog kernels, total `68 -> 80`),
//! mirroring CUDA Wave 14 1-to-1 in standalone `#include`-free AMD HIP C++.
//!
//! Every kernel source compiles standalone through AMD HIPRTC with zero `#include` directives,
//! zero external ROCm/HIP SDK header dependencies, 64-bit `unsigned long long` element indexing,
//! and explicit division/bounds guards.

/// FlexAttention `score_mod_code` modes supported by [`HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC`]
/// and [`HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum RocmFlexScoreMod {
    /// Identity score modification (`score_out = score + optional_bias`).
    #[default]
    Identity = 0,
    /// Lower-triangular causal mask (`kv_idx <= q_idx`).
    Causal = 1,
    /// Causal sliding-window mask (`kv_idx <= q_idx && (q_idx - kv_idx) < window_size`).
    SlidingWindow = 2,
    /// ALiBi linear distance bias (`score + slopes[h] * (kv_idx - q_idx)`).
    Alibi = 3,
    /// Logit softcapping (`softcap * tanh(score / softcap)`), analytical `sech^2` backward.
    Softcap = 4,
    /// Causal mask combined with logit softcapping (`softcap * tanh(score / softcap)`).
    CausalSoftcap = 5,
    /// Packed-sequence document mask (`doc_ids[b, q_idx] == doc_ids[b, kv_idx]`).
    DocumentMask = 6,
    /// Prefix-LM mask (`kv_idx <= q_idx || kv_idx < prefix_len`).
    PrefixLm = 7,
}

impl RocmFlexScoreMod {
    /// Returns the integer `score_mod_code` passed to the FlexAttention HIP kernels.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Converts a raw `u32` code (`0..=7`) back into a [`RocmFlexScoreMod`].
    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Identity),
            1 => Some(Self::Causal),
            2 => Some(Self::SlidingWindow),
            3 => Some(Self::Alibi),
            4 => Some(Self::Softcap),
            5 => Some(Self::CausalSoftcap),
            6 => Some(Self::DocumentMask),
            7 => Some(Self::PrefixLm),
            _ => None,
        }
    }
}

/// Operation mode for [`HIP_WAVE14_RRELU_THRESHOLD_F32_SRC`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RocmRreluThresholdMode {
    /// `out[i] = (x[i] > threshold) ? x[i] : value`.
    ThresholdFwd = 0,
    /// `grad_in[i] = (x[i] > threshold) ? grad_out[i] : 0.0f`.
    ThresholdBwd = 1,
    /// Randomized Leaky ReLU forward (training uniform `[lower, upper)` or eval midpoint slope).
    RreluFwd = 2,
    /// Randomized Leaky ReLU backward using saved noise (or midpoint slope in eval mode).
    RreluBwd = 3,
    /// Stream-safe FP32 zero-fill helper used during HIP Graph capture without host sync.
    ZeroF32 = 4,
}

impl RocmRreluThresholdMode {
    /// Returns the integer opcode passed to `fire_rocm_rrelu_threshold_f32`.
    #[inline]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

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

// ============================================================================
// 1. FlexAttention Forward (`fire_rocm_flex_attention_fwd_f32`)
// ============================================================================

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

// ============================================================================
// 2. FlexAttention Backward (`fire_rocm_flex_attention_bwd_f32`)
// ============================================================================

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

// ============================================================================
// 3. Channels-Last 2D Permutation (`fire_rocm_channels_last_2d_permute`)
// ============================================================================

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

// ============================================================================
// 4. Channels-Last 3D Permutation (`fire_rocm_channels_last_3d_permute`)
// ============================================================================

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

// ============================================================================
// 5. Arbitrary Rank <= 8 Strided Scatter (`fire_rocm_as_strided_scatter`)
// ============================================================================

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

// ============================================================================
// 6. Temporal-Batch-Channel Convolution Forward (`fire_rocm_conv_tbc_fwd_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for `conv_tbc` forward (`[T_in, B, C_in] * [K, C_in, C_out] + [C_out]`).
pub const HIP_WAVE14_CONV_TBC_FWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_rocm_conv_tbc_fwd_f32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long in_off,
    unsigned long long w_off,
    unsigned long long b_off,
    unsigned int t_in,
    unsigned int batch,
    unsigned int c_in,
    unsigned int k_size,
    unsigned int c_out,
    unsigned int t_out,
    unsigned int pad
) {
    if (t_out == 0u || batch == 0u || c_out == 0u) return;
    unsigned long long total = (unsigned long long)t_out * (unsigned long long)batch * (unsigned long long)c_out;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long bc_in = (unsigned long long)batch * (unsigned long long)c_in;
    unsigned long long ci_co = (unsigned long long)c_in * (unsigned long long)c_out;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int oc = (unsigned int)(tmp % (unsigned long long)c_out);
        tmp /= (unsigned long long)c_out;
        unsigned int b = (unsigned int)(tmp % (unsigned long long)batch);
        tmp /= (unsigned long long)batch;
        unsigned int to = (unsigned int)tmp;

        float acc = (bias != 0) ? bias[b_off + (unsigned long long)oc] : 0.0f;
        for (unsigned int k = 0u; k < k_size; ++k) {
            long long ti = (long long)to + (long long)k - (long long)pad;
            if (ti < 0LL || ti >= (long long)t_in) continue;
            unsigned long long x_base = in_off + (unsigned long long)ti * bc_in
                + (unsigned long long)b * (unsigned long long)c_in;
            unsigned long long w_base = w_off + (unsigned long long)k * ci_co + (unsigned long long)oc;
            for (unsigned int ic = 0u; ic < c_in; ++ic) {
                acc += input[x_base + (unsigned long long)ic]
                    * weight[w_base + (unsigned long long)ic * (unsigned long long)c_out];
            }
        }
        out[gid] = acc;
    }
}
"#;

// ============================================================================
// 7. Temporal-Batch-Channel Convolution Backward (`fire_rocm_conv_tbc_bwd_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for atomic-free `conv_tbc` backward:
/// `mode == 0` -> `grad_input [T_in, B, C_in]`,
/// `mode == 1` -> `grad_weight [K, C_in, C_out]`,
/// `mode == 2` -> `grad_bias [C_out]`.
pub const HIP_WAVE14_CONV_TBC_BWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_rocm_conv_tbc_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ grad_dst,
    unsigned long long go_off,
    unsigned long long in_off,
    unsigned long long w_off,
    unsigned int t_in,
    unsigned int batch,
    unsigned int c_in,
    unsigned int k_size,
    unsigned int c_out,
    unsigned int t_out,
    unsigned int pad,
    unsigned int mode
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long bc_in = (unsigned long long)batch * (unsigned long long)c_in;
    unsigned long long bc_out = (unsigned long long)batch * (unsigned long long)c_out;
    unsigned long long ci_co = (unsigned long long)c_in * (unsigned long long)c_out;

    if (mode == 0u) {
        if (t_in == 0u || batch == 0u || c_in == 0u) return;
        unsigned long long total = (unsigned long long)t_in * bc_in;
        for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             gid < total;
             gid += step) {
            unsigned long long tmp = gid;
            unsigned int ic = (unsigned int)(tmp % (unsigned long long)c_in);
            tmp /= (unsigned long long)c_in;
            unsigned int b = (unsigned int)(tmp % (unsigned long long)batch);
            tmp /= (unsigned long long)batch;
            unsigned int ti = (unsigned int)tmp;

            float acc = 0.0f;
            for (unsigned int k = 0u; k < k_size; ++k) {
                long long to = (long long)ti + (long long)pad - (long long)k;
                if (to < 0LL || to >= (long long)t_out) continue;
                unsigned long long go_base = go_off + (unsigned long long)to * bc_out
                    + (unsigned long long)b * (unsigned long long)c_out;
                unsigned long long w_base = w_off + (unsigned long long)k * ci_co
                    + (unsigned long long)ic * (unsigned long long)c_out;
                for (unsigned int oc = 0u; oc < c_out; ++oc) {
                    acc += grad_out[go_base + (unsigned long long)oc]
                        * weight[w_base + (unsigned long long)oc];
                }
            }
            grad_dst[gid] = acc;
        }
    } else if (mode == 1u) {
        if (k_size == 0u || c_in == 0u || c_out == 0u) return;
        unsigned long long total = (unsigned long long)k_size * ci_co;
        for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             gid < total;
             gid += step) {
            unsigned long long tmp = gid;
            unsigned int oc = (unsigned int)(tmp % (unsigned long long)c_out);
            tmp /= (unsigned long long)c_out;
            unsigned int ic = (unsigned int)(tmp % (unsigned long long)c_in);
            tmp /= (unsigned long long)c_in;
            unsigned int k = (unsigned int)tmp;

            float acc = 0.0f;
            for (unsigned int to = 0u; to < t_out; ++to) {
                long long ti = (long long)to + (long long)k - (long long)pad;
                if (ti < 0LL || ti >= (long long)t_in) continue;
                unsigned long long x_t = in_off + (unsigned long long)ti * bc_in + (unsigned long long)ic;
                unsigned long long go_t = go_off + (unsigned long long)to * bc_out + (unsigned long long)oc;
                for (unsigned int b = 0u; b < batch; ++b) {
                    acc += input[x_t + (unsigned long long)b * (unsigned long long)c_in]
                        * grad_out[go_t + (unsigned long long)b * (unsigned long long)c_out];
                }
            }
            grad_dst[gid] = acc;
        }
    } else if (mode == 2u) {
        if (c_out == 0u) return;
        for (unsigned long long oc = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             oc < (unsigned long long)c_out;
             oc += step) {
            float acc = 0.0f;
            for (unsigned int to = 0u; to < t_out; ++to) {
                unsigned long long go_t = go_off + (unsigned long long)to * bc_out + oc;
                for (unsigned int b = 0u; b < batch; ++b) {
                    acc += grad_out[go_t + (unsigned long long)b * (unsigned long long)c_out];
                }
            }
            grad_dst[oc] = acc;
        }
    }
}
"#;

// ============================================================================
// 8. Fractional Max Pool 2D (& Companion 3D) Forward (`fire_rocm_fractional_max_pool2d_fwd_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for 2D (and companion 3D) fractional max pooling forward using
/// the exact PyTorch `generate_intervals` formula and 64-bit signed (`long long` / `i64`) indices.
pub const HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC: &str = r#"
__device__ __forceinline__ float fire_w14_pool_u32_to_f32(unsigned int u) {
    union { unsigned int i; float f; } x;
    x.i = u;
    return x.f;
}

__device__ __forceinline__ int fire_w14_pool_isnan_f32(float v) {
    union { unsigned int i; float f; } x;
    x.f = v;
    return (x.i & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ unsigned int fire_w14_frac_pool_start(
    float sample,
    unsigned int out_idx,
    unsigned int input_size,
    unsigned int output_size,
    unsigned int pool_size
) {
    if (input_size < pool_size) return 0u;
    unsigned int max_start = input_size - pool_size;
    if (output_size <= 1u || (out_idx + 1u) >= output_size) {
        return max_start;
    }
    float alpha = (float)max_start / (float)(output_size - 1u);
    long long offset = (long long)(sample * alpha);
    long long v = (long long)(((float)out_idx + sample) * alpha) - offset;
    if (v < 0LL) v = 0LL;
    if (v > (long long)max_start) v = (long long)max_start;
    return (unsigned int)v;
}

extern "C" __global__ void fire_rocm_fractional_max_pool2d_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ random_samples,
    float* __restrict__ out,
    long long* __restrict__ indices,
    unsigned long long x_off,
    unsigned long long rs_off,
    unsigned int planes,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int kh,
    unsigned int kw
) {
    if (planes == 0u || h_out == 0u || w_out == 0u || kh == 0u || kw == 0u) return;
    if (h_in < kh || w_in < kw) return;

    unsigned long long out_hw = (unsigned long long)h_out * (unsigned long long)w_out;
    unsigned long long in_hw = (unsigned long long)h_in * (unsigned long long)w_in;
    unsigned long long total = (unsigned long long)planes * out_hw;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int ow = (unsigned int)(tmp % (unsigned long long)w_out);
        tmp /= (unsigned long long)w_out;
        unsigned int oh = (unsigned int)(tmp % (unsigned long long)h_out);
        unsigned long long p = tmp / (unsigned long long)h_out;

        // PyTorch FractionalMaxPool2d sample ordering: [..., 0] = width, [..., 1] = height.
        float u_w = random_samples[rs_off + p * 2ULL];
        float u_h = random_samples[rs_off + p * 2ULL + 1ULL];
        unsigned int h0 = fire_w14_frac_pool_start(u_h, oh, h_in, h_out, kh);
        unsigned int w0 = fire_w14_frac_pool_start(u_w, ow, w_in, w_out, kw);

        unsigned long long in_base = x_off + p * in_hw;
        float best_val = fire_w14_pool_u32_to_f32(0xFF800000u);
        long long best_idx = (long long)((unsigned long long)h0 * (unsigned long long)w_in + (unsigned long long)w0);
        int first = 1;

        for (unsigned int ih = h0; ih < h0 + kh; ++ih) {
            unsigned long long row_off = (unsigned long long)ih * (unsigned long long)w_in;
            for (unsigned int iw = w0; iw < w0 + kw; ++iw) {
                unsigned long long flat = row_off + (unsigned long long)iw;
                float v = x[in_base + flat];
                if (first != 0 || v > best_val || fire_w14_pool_isnan_f32(v) != 0) {
                    best_val = v;
                    best_idx = (long long)flat;
                    first = 0;
                }
            }
        }
        out[gid] = best_val;
        indices[gid] = best_idx;
    }
}

extern "C" __global__ void fire_rocm_fractional_max_pool3d_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ random_samples,
    float* __restrict__ out,
    long long* __restrict__ indices,
    unsigned long long x_off,
    unsigned long long rs_off,
    unsigned int planes,
    unsigned int d_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int d_out,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int kd,
    unsigned int kh,
    unsigned int kw
) {
    if (planes == 0u || d_out == 0u || h_out == 0u || w_out == 0u || kd == 0u || kh == 0u || kw == 0u) return;
    if (d_in < kd || h_in < kh || w_in < kw) return;

    unsigned long long in_hw = (unsigned long long)h_in * (unsigned long long)w_in;
    unsigned long long in_dhw = (unsigned long long)d_in * in_hw;
    unsigned long long out_dhw = (unsigned long long)d_out * (unsigned long long)h_out * (unsigned long long)w_out;
    unsigned long long total = (unsigned long long)planes * out_dhw;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long tmp = gid;
        unsigned int ow = (unsigned int)(tmp % (unsigned long long)w_out);
        tmp /= (unsigned long long)w_out;
        unsigned int oh = (unsigned int)(tmp % (unsigned long long)h_out);
        tmp /= (unsigned long long)h_out;
        unsigned int od = (unsigned int)(tmp % (unsigned long long)d_out);
        unsigned long long p = tmp / (unsigned long long)d_out;

        // PyTorch FractionalMaxPool3d sample ordering: [..., 0] = depth, [..., 1] = height, [..., 2] = width.
        float u_d = random_samples[rs_off + p * 3ULL];
        float u_h = random_samples[rs_off + p * 3ULL + 1ULL];
        float u_w = random_samples[rs_off + p * 3ULL + 2ULL];
        unsigned int d0 = fire_w14_frac_pool_start(u_d, od, d_in, d_out, kd);
        unsigned int h0 = fire_w14_frac_pool_start(u_h, oh, h_in, h_out, kh);
        unsigned int w0 = fire_w14_frac_pool_start(u_w, ow, w_in, w_out, kw);

        unsigned long long in_base = x_off + p * in_dhw;
        float best_val = fire_w14_pool_u32_to_f32(0xFF800000u);
        long long best_idx = (long long)((unsigned long long)d0 * in_hw
            + (unsigned long long)h0 * (unsigned long long)w_in
            + (unsigned long long)w0);
        int first = 1;

        for (unsigned int id = d0; id < d0 + kd; ++id) {
            unsigned long long d_off = (unsigned long long)id * in_hw;
            for (unsigned int ih = h0; ih < h0 + kh; ++ih) {
                unsigned long long h_off = d_off + (unsigned long long)ih * (unsigned long long)w_in;
                for (unsigned int iw = w0; iw < w0 + kw; ++iw) {
                    unsigned long long flat = h_off + (unsigned long long)iw;
                    float v = x[in_base + flat];
                    if (first != 0 || v > best_val || fire_w14_pool_isnan_f32(v) != 0) {
                        best_val = v;
                        best_idx = (long long)flat;
                        first = 0;
                    }
                }
            }
        }
        out[gid] = best_val;
        indices[gid] = best_idx;
    }
}
"#;

// ============================================================================
// 9. Fractional Max Pool 2D/3D Backward (`fire_rocm_fractional_max_pool2d_bwd_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for fractional max pool scatter-add backward via `atomicAdd`
/// (operates on flattened `(planes, in_spatial)` and `(planes, out_spatial)` planes for 2D & 3D).
pub const HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC: &str = r#"
extern "C" __global__ void fire_rocm_fractional_max_pool2d_bwd_f32(
    const float* __restrict__ grad_out,
    const long long* __restrict__ indices,
    float* __restrict__ grad_in,
    unsigned long long go_off,
    unsigned long long idx_off,
    unsigned int planes,
    unsigned long long in_spatial,
    unsigned long long out_spatial
) {
    if (planes == 0u || in_spatial == 0ULL || out_spatial == 0ULL) return;
    unsigned long long total = (unsigned long long)planes * out_spatial;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long p = gid / out_spatial;
        long long idx = indices[idx_off + gid];
        if (idx >= 0LL && (unsigned long long)idx < in_spatial) {
            unsigned long long dst_pos = p * in_spatial + (unsigned long long)idx;
            atomicAdd(&grad_in[dst_pos], grad_out[go_off + gid]);
        }
    }
}
"#;

// ============================================================================
// 10. Block Sparse Row (BSR) SpMM (`fire_rocm_bsr_spmm_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for Block CSR SpMM `C [M, N] = A_bsr [M, K] @ B [K, N]`
/// supporting both `I32` and `I64` compressed row/column index arrays.
pub const HIP_WAVE14_BSR_SPMM_F32_SRC: &str = r#"
__device__ __forceinline__ long long fire_w14_bsr_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) return ((const long long*)buf)[idx];
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_rocm_bsr_spmm_f32(
    const unsigned char* __restrict__ crow_indices,
    const unsigned char* __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ dense_b,
    float* __restrict__ out,
    unsigned long long crow_off,
    unsigned long long col_off,
    unsigned long long val_off,
    unsigned long long b_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int br,
    unsigned int bc,
    unsigned long long nnzb,
    int idx_is_i64
) {
    if (m == 0u || n == 0u || br == 0u || bc == 0u) return;
    unsigned int kb = (bc > 0u) ? (k / bc) : 0u;
    unsigned long long total = (unsigned long long)m * (unsigned long long)n;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long blk_elems = (unsigned long long)br * (unsigned long long)bc;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned int row = (unsigned int)(gid / (unsigned long long)n);
        unsigned int col = (unsigned int)(gid % (unsigned long long)n);
        unsigned int br_idx = row / br;
        unsigned int r_in_blk = row % br;

        long long row_start = fire_w14_bsr_load_idx(crow_indices, crow_off + (unsigned long long)br_idx, idx_is_i64);
        long long row_end = fire_w14_bsr_load_idx(crow_indices, crow_off + (unsigned long long)br_idx + 1ULL, idx_is_i64);
        if (row_start < 0LL) row_start = 0LL;
        if (row_end < row_start) row_end = row_start;
        if ((unsigned long long)row_end > nnzb) row_end = (long long)nnzb;

        float acc = 0.0f;
        for (long long b_idx = row_start; b_idx < row_end; ++b_idx) {
            long long cb_idx = fire_w14_bsr_load_idx(col_indices, col_off + (unsigned long long)b_idx, idx_is_i64);
            if (cb_idx < 0LL || (unsigned long long)cb_idx >= (unsigned long long)kb) continue;
            unsigned long long k_base = (unsigned long long)cb_idx * (unsigned long long)bc;
            unsigned long long v_base = val_off
                + (unsigned long long)b_idx * blk_elems
                + (unsigned long long)r_in_blk * (unsigned long long)bc;
            for (unsigned int c_in_blk = 0u; c_in_blk < bc; ++c_in_blk) {
                unsigned long long k_pos = k_base + (unsigned long long)c_in_blk;
                if (k_pos < (unsigned long long)k) {
                    acc += values[v_base + (unsigned long long)c_in_blk]
                        * dense_b[b_off + k_pos * (unsigned long long)n + (unsigned long long)col];
                }
            }
        }
        out[gid] = acc;
    }
}
"#;

// ============================================================================
// 11. Sampled AddMM CSR / SDDMM (`fire_rocm_sampled_addmm_csr_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel for CSR Sampled Dense-Dense Matrix Multiplication (`sampled_addmm`):
/// `out_vals[nz] = alpha * dot(mat1[row, :], mat2[:, col]) + beta * input_vals[nz]`
/// at every non-zero CSR coordinate `(row, col)` using O(log M) binary search over `crow_indices`.
pub const HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC: &str = r#"
__device__ __forceinline__ long long fire_w14_csr_load_idx(
    const unsigned char* buf,
    unsigned long long idx,
    int is_i64
) {
    if (is_i64 != 0) return ((const long long*)buf)[idx];
    return (long long)(((const int*)buf)[idx]);
}

extern "C" __global__ void fire_rocm_sampled_addmm_csr_f32(
    const unsigned char* __restrict__ crow_indices,
    const unsigned char* __restrict__ col_indices,
    const float* __restrict__ values,
    const float* __restrict__ mat1,
    const float* __restrict__ mat2,
    float* __restrict__ out_values,
    unsigned long long crow_off,
    unsigned long long col_off,
    unsigned long long val_off,
    unsigned long long m1_off,
    unsigned long long m2_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned long long nnz,
    float alpha,
    float beta,
    int idx_is_i64
) {
    if (m == 0u || n == 0u || nnz == 0ULL) return;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long nz = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         nz < nnz;
         nz += step) {
        // Binary search largest row in 0..m with crow_indices[row] <= nz.
        unsigned long long lo = 0ULL;
        unsigned long long hi = (unsigned long long)m;
        while (lo + 1ULL < hi) {
            unsigned long long mid = lo + ((hi - lo) >> 1ULL);
            long long c_mid = fire_w14_csr_load_idx(crow_indices, crow_off + mid, idx_is_i64);
            if (c_mid <= (long long)nz) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        unsigned long long row = lo;
        long long col_raw = fire_w14_csr_load_idx(col_indices, col_off + nz, idx_is_i64);

        float dot = 0.0f;
        if (alpha != 0.0f && col_raw >= 0LL && (unsigned long long)col_raw < (unsigned long long)n) {
            unsigned long long col = (unsigned long long)col_raw;
            unsigned long long m1_row = m1_off + row * (unsigned long long)k;
            for (unsigned int kk = 0u; kk < k; ++kk) {
                dot += mat1[m1_row + (unsigned long long)kk]
                    * mat2[m2_off + (unsigned long long)kk * (unsigned long long)n + col];
            }
        }

        float a_term = (alpha == 0.0f) ? 0.0f : (alpha * dot);
        float b_term = (beta == 0.0f) ? 0.0f : (beta * values[val_off + nz]);
        out_values[nz] = a_term + b_term;
    }
}
"#;

// ============================================================================
// 12. Unified RReLU & Threshold Fwd/Bwd (`fire_rocm_rrelu_threshold_f32`)
// ============================================================================

/// Standalone HIPRTC ROCm kernel unifying `threshold` forward/backward and `rrelu` forward/backward
/// (plus stream-safe `ZeroF32` mode for HIP Graph capture zeroing without host synchronization).
pub const HIP_WAVE14_RRELU_THRESHOLD_F32_SRC: &str = r#"
__device__ __forceinline__ float fire_w14_splitmix_uniform(
    unsigned long long seed,
    unsigned long long idx,
    float lower,
    float upper
) {
    unsigned long long z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    double u = (double)(z >> 11u) * (1.0 / 9007199254740992.0);
    float val = (float)((double)lower + u * ((double)upper - (double)lower));
    if (lower < upper && val >= upper) {
        val = lower + 0.9999999f * (upper - lower);
    }
    return val;
}

extern "C" __global__ void fire_rocm_rrelu_threshold_f32(
    const float* __restrict__ x,
    const float* __restrict__ grad_out,
    float* __restrict__ noise_io,
    float* __restrict__ out,
    unsigned long long x_off,
    unsigned long long go_off,
    unsigned long long noise_off,
    unsigned long long n,
    unsigned int mode,
    float param0,
    float param1,
    int training,
    int use_provided_noise,
    unsigned long long seed
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < n;
         gid += step) {
        if (mode == 0u) {
            // ThresholdFwd: param0 = threshold, param1 = value
            float xv = x[x_off + gid];
            out[gid] = (xv > param0) ? xv : param1;
        } else if (mode == 1u) {
            // ThresholdBwd: param0 = threshold
            float xv = x[x_off + gid];
            out[gid] = (xv > param0) ? grad_out[go_off + gid] : 0.0f;
        } else if (mode == 2u) {
            // RreluFwd: param0 = lower, param1 = upper
            float xv = x[x_off + gid];
            if (xv > 0.0f) {
                out[gid] = xv;
                if (noise_io != 0 && use_provided_noise == 0) {
                    noise_io[gid] = 1.0f;
                }
            } else {
                float slope;
                if (training == 0 || param0 == param1) {
                    slope = 0.5f * (param0 + param1);
                    if (noise_io != 0 && use_provided_noise == 0) {
                        noise_io[gid] = slope;
                    }
                } else if (use_provided_noise != 0 && noise_io != 0) {
                    slope = noise_io[noise_off + gid];
                } else {
                    slope = fire_w14_splitmix_uniform(seed, gid, param0, param1);
                    if (noise_io != 0) {
                        noise_io[gid] = slope;
                    }
                }
                out[gid] = xv * slope;
            }
        } else if (mode == 3u) {
            // RreluBwd: param0 = midpoint slope fallback when noise_io == NULL
            float xv = x[x_off + gid];
            float go = grad_out[go_off + gid];
            if (xv > 0.0f) {
                out[gid] = go;
            } else {
                float slope = (noise_io != 0) ? noise_io[noise_off + gid] : param0;
                out[gid] = go * slope;
            }
        } else if (mode == 4u) {
            // ZeroF32: stream-safe zero initialization during HIP Graph capture
            out[gid] = 0.0f;
        }
    }
}
"#;

/// Canonical fixed-size array of all 12 Wave 14 standalone HIPRTC ROCm C++
/// `(entry_symbol_name, source)` kernel pairs expanding the ROCm catalog from `68 -> 80`.
pub const WAVE14_ROCM_KERNELS: [(&str, &str); 12] = [
    (
        "fire_rocm_flex_attention_fwd_f32",
        HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
    ),
    (
        "fire_rocm_flex_attention_bwd_f32",
        HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    ),
    (
        "fire_rocm_channels_last_2d_permute",
        HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    ),
    (
        "fire_rocm_channels_last_3d_permute",
        HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
    ),
    (
        "fire_rocm_as_strided_scatter",
        HIP_WAVE14_AS_STRIDED_SCATTER_SRC,
    ),
    (
        "fire_rocm_conv_tbc_fwd_f32",
        HIP_WAVE14_CONV_TBC_FWD_F32_SRC,
    ),
    (
        "fire_rocm_conv_tbc_bwd_f32",
        HIP_WAVE14_CONV_TBC_BWD_F32_SRC,
    ),
    (
        "fire_rocm_fractional_max_pool2d_fwd_f32",
        HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
    ),
    (
        "fire_rocm_fractional_max_pool2d_bwd_f32",
        HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    ),
    ("fire_rocm_bsr_spmm_f32", HIP_WAVE14_BSR_SPMM_F32_SRC),
    (
        "fire_rocm_sampled_addmm_csr_f32",
        HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
    ),
    (
        "fire_rocm_rrelu_threshold_f32",
        HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
    ),
];

/// Returns all 12 Wave 14 standalone HIPRTC ROCm C++ `(entry_symbol_name, source)` pairs.
pub fn wave14_rocm_kernel_catalog() -> Vec<(&'static str, &'static str)> {
    WAVE14_ROCM_KERNELS.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::{rocm_full_kernel_catalog, rocm_kernel_catalog_count};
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
                    let top = stack.pop();
                    assert_eq!(
                        top,
                        Some(expected),
                        "unbalanced delimiter '{ch}' in Wave 14 ROCm kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(
            !in_string,
            "unterminated string literal in Wave 14 ROCm kernel '{entry}'"
        );
        assert!(
            stack.is_empty(),
            "unclosed delimiter(s) {stack:?} in Wave 14 ROCm kernel '{entry}'"
        );
    }

    fn assert_valid_entry_signature(entry: &str, src: &str) {
        assert!(!src.is_empty(), "empty HIP source for '{entry}'");
        assert!(
            !src.contains("#include"),
            "Wave 14 ROCm kernel '{entry}' must compile standalone via HIPRTC with zero #include directives"
        );
        assert!(
            !src.contains("int64_t") && !src.contains("INFINITY"),
            "Wave 14 ROCm kernel '{entry}' must avoid stdint/math header macros in standalone HIPRTC source"
        );
        assert!(
            !src.contains("TODO") && !src.contains("FIXME"),
            "Wave 14 ROCm kernel '{entry}' must not contain placeholders"
        );
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        let sig_pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("Wave 14 ROCm kernel '{entry}' missing signature '{sig}'"));
        let after_sig = &src[sig_pos + sig.len()..];
        let close_paren = after_sig
            .find(')')
            .unwrap_or_else(|| panic!("Wave 14 ROCm kernel '{entry}' parameter list missing ')'"));
        let params = after_sig[..close_paren].trim();
        assert!(
            !params.is_empty(),
            "Wave 14 ROCm kernel '{entry}' must declare typed parameters"
        );
        let after_params = after_sig[close_paren + 1..].trim_start();
        assert!(
            after_params.starts_with('{'),
            "Wave 14 ROCm kernel '{entry}' signature must be followed by a function body"
        );
        assert_balanced_delimiters(entry, src);
    }

    #[test]
    fn wave14_rocm_catalog_has_12_unique_standalone_balanced_kernels() {
        assert_eq!(WAVE14_ROCM_KERNELS.len(), 12);
        let cat = wave14_rocm_kernel_catalog();
        assert_eq!(cat.len(), 12);

        let mut seen = HashSet::new();
        for &(entry, src) in &cat {
            assert!(
                seen.insert(entry),
                "duplicate Wave 14 ROCm kernel entry '{entry}'"
            );
            assert_valid_entry_signature(entry, src);
        }

        // Verify companion 3D fractional max pool entry point is also standalone and valid.
        assert_valid_entry_signature(
            "fire_rocm_fractional_max_pool3d_fwd_f32",
            HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
        );
    }

    #[test]
    fn full_rocm_catalog_reaches_80_unique_standalone_kernels() {
        let full = rocm_full_kernel_catalog();
        assert_eq!(full.len(), 80);
        assert_eq!(rocm_kernel_catalog_count(), 80);

        let mut unique = HashSet::new();
        for &(entry, src) in &full {
            assert!(
                unique.insert(entry),
                "duplicate kernel entry '{entry}' in rocm_full_kernel_catalog"
            );
            assert!(!src.contains("#include"));
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(src.contains(&sig), "missing signature '{sig}'");
            assert_balanced_delimiters(entry, src);
        }
    }
}
