#![forbid(unsafe_code)]
//! Wave 14 Group 35C portable OpenCL 1.2/3.0 native zero-fallback iGPU C kernels:
//! - FlexAttention (`score_mod` 0..=7, `block_mask`, `doc_ids`, `slopes`, broadcast `bias`, GQA) fwd + analytical bwd
//! - Generic strided byte scatter (`channels_last_permute`, `as_strided_scatter`) for all 17 dtypes (1..16 bytes) & any rank
//! - `conv_tbc` forward + exact zero-atomic backward (`dx`, `dw`, `db`)
//! - `fractional_max_pool2d` & `fractional_max_pool3d` forward (`I64` indices) + scatter-add backward
//! - `threshold` forward + backward (including pure-`ulong` IEEE-754 exact `F64` path)
//! - `rrelu` forward + backward
//! - `bsr_spmm` (Block Sparse Row SpMM)
//! - `sampled_addmm_csr` (CSR Sampled AddMM with `O(log M)` row lookup)
//! - `semi_structured_2_4_mm` (2:4 semi-structured sparse-dense MatMul)
//!
//! Portability invariants (Intel UHD OpenCL 3.0 NEO + Linux `pocl`):
//! - ZERO `cl_khr_fp16`, ZERO `cl_intel_*`, ZERO `ULL`/`LL`/`long long` suffixes (`UL`/`L`/`ulong`/`long` only).
//! - Default kernels use 32-bit `float` + pure-`ulong` IEEE-754 software `F16`/`BF16`/`FP8`/`F64`
//!   load/store helpers so `F32`, `F16`, `BF16`, `F8*`, and `F64` ALL run with `cpu_fallback_ops == 0`
//!   even on devices without `cl_khr_fp64`.
//! - Optional `*_FP64_SRC` kernels are isolated behind `#pragma OPENCL EXTENSION cl_khr_fp64 : enable`
//!   and compiled ONLY when `IgpuContext::supports_fp64()` is `true`.

use fire_types::{DType, FireError, FireResult};

use crate::igpu::kernels::dtype_conv_header_str;

// ============================================================================
// Unified Dtype Codes for Wave 14 OpenCL Kernels
// ============================================================================

/// Maps floating-point / FP8 dtypes to Wave 14 kernel codes:
/// `0 = F32, 1 = F16, 2 = BF16, 3 = F64 (pure-ulong software fallback), 8 = F8E4M3Fn, 9 = F8E5M2`.
#[inline]
pub(crate) fn w14_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F64 => Ok(3),
        DType::F8E4M3Fn => Ok(8),
        DType::F8E5M2 => Ok(9),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU Wave 14 float kernel requires F32/F16/BF16/F64/FP8, got {other}"
        ))),
    }
}

/// Maps integer / Bool dtypes (e.g. `doc_ids`) to Wave 14 integer codes:
/// `0=I32, 1=I64, 2=I8, 3=U8, 4=I16, 5=U16, 6=U32, 7=U64, 8=Bool`.
#[inline]
pub(crate) fn w14_int_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::I16 => Ok(4),
        DType::U16 => Ok(5),
        DType::U32 => Ok(6),
        DType::U64 => Ok(7),
        DType::Bool => Ok(8),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU Wave 14 integer kernel requires an integer or Bool dtype, got {other}"
        ))),
    }
}

// ============================================================================
// Shared Portable OpenCL C 1.2/3.0 Conversion Preamble (Zero cl_khr_fp64/fp16)
// ============================================================================

macro_rules! w14_conv_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline ulong w14_f32_to_f64_bits(float v) {
    uint u = as_uint(v);
    ulong sign = ((ulong)(u & 0x80000000u)) << 32UL;
    uint e_bits = (u >> 23u) & 0xFFu;
    uint frac = u & 0x007FFFFFu;
    if (e_bits == 0xFFu) {
        if (frac == 0u) return sign | 0x7FF0000000000000UL;
        return sign | 0x7FF8000000000000UL | (((ulong)frac) << 29UL);
    }
    if (e_bits == 0u) {
        if (frac == 0u) return sign;
        uint m_bits = frac;
        int e_val = -126;
        while ((m_bits & 0x00800000u) == 0u) {
            m_bits <<= 1u;
            e_val -= 1;
        }
        m_bits &= 0x007FFFFFu;
        return sign | (((ulong)(uint)(e_val + 1023)) << 52UL) | (((ulong)m_bits) << 29UL);
    }
    return sign | (((ulong)(e_bits + 896u)) << 52UL) | (((ulong)frac) << 29UL);
}

static inline float w14_f64_bits_to_f32(ulong bits) {
    uint sign = (uint)((bits >> 32UL) & 0x80000000UL);
    int e_bits = (int)((bits >> 52UL) & 0x7FFUL);
    ulong frac = bits & 0x000FFFFFFFFFFFFFUL;
    if (e_bits == 0x7FF) {
        if (frac == 0UL) return as_float(sign | 0x7F800000u);
        return as_float(sign | 0x7FC00000u | (uint)(frac >> 29UL));
    }
    if (e_bits == 0) return as_float(sign);
    int new_e = e_bits - 1023 + 127;
    if (new_e >= 255) return as_float(sign | 0x7F800000u);
    if (new_e <= 0) {
        if (new_e < -23) return as_float(sign);
        uint drop = 29u + (uint)(1 - new_e);
        ulong full_m = frac | 0x0010000000000000UL;
        ulong kept = full_m >> (ulong)drop;
        ulong tie_bit = 1UL << (ulong)(drop - 1u);
        ulong rem = full_m & ((1UL << (ulong)drop) - 1UL);
        if (rem > tie_bit || (rem == tie_bit && (kept & 1UL) != 0UL)) kept += 1UL;
        return as_float(sign | (uint)kept);
    }
    uint mant = (uint)(frac >> 29UL);
    ulong rem = frac & 0x1FFFFFFFUL;
    ulong tie_bit = 0x10000000UL;
    if (rem > tie_bit || (rem == tie_bit && (mant & 1u) != 0u)) {
        mant += 1u;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0u;
            new_e += 1;
            if (new_e >= 255) return as_float(sign | 0x7F800000u);
        }
    }
    return as_float(sign | (((uint)new_e) << 23u) | mant);
}

static inline float w14_load_f32(const __global uchar* buf, ulong idx, int code) {
    if (code == 3) {
        return w14_f64_bits_to_f32(((const __global ulong*)buf)[idx]);
    }
    return load_elem(buf, idx, code);
}

static inline void w14_store_f32(__global uchar* buf, ulong idx, int code, float val) {
    if (code == 3) {
        ((__global ulong*)buf)[idx] = w14_f32_to_f64_bits(val);
        return;
    }
    store_elem(buf, idx, code, val);
}

static inline long w14_load_int64(const __global uchar* buf, ulong idx, int int_code) {
    if (int_code == 0) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (int_code == 1) {
        return ((const __global long*)buf)[idx];
    } else if (int_code == 2) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (int_code == 3) {
        return (long)(buf[idx]);
    } else if (int_code == 4) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (int_code == 5) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (int_code == 6) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (int_code == 7) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}
"#
        )
    };
}

macro_rules! w14_fp64_header_str {
    () => {
        concat!(
            "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n",
            dtype_conv_header_str!(),
            r#"
static inline double w14_load_f64(const __global uchar* buf, ulong idx, int code) {
    if (code == 3) {
        return ((const __global double*)buf)[idx];
    }
    return (double)load_elem(buf, idx, code);
}

static inline void w14_store_f64(__global uchar* buf, ulong idx, int code, double val) {
    if (code == 3) {
        ((__global double*)buf)[idx] = val;
        return;
    }
    store_elem(buf, idx, code, (float)val);
}

static inline long w14_load_int64(const __global uchar* buf, ulong idx, int int_code) {
    if (int_code == 0) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (int_code == 1) {
        return ((const __global long*)buf)[idx];
    } else if (int_code == 2) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (int_code == 3) {
        return (long)(buf[idx]);
    } else if (int_code == 4) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (int_code == 5) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (int_code == 6) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (int_code == 7) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}
"#
        )
    };
}

// ============================================================================
// 1. FlexAttention Forward & Backward (F32/F16/BF16/FP8/soft-F64 + native FP64)
// ============================================================================
//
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

// ============================================================================
// 2. Strided Byte Scatter (`channels_last_permute` & `as_strided_scatter`)
// ============================================================================

/// Generic dtype-agnostic strided scatter kernel for any element width `1..=16` bytes
/// and arbitrary tensor rank (`meta = [dims[0..rank], src_strides[0..rank], dst_strides[0..rank]]`).
pub(crate) const STRIDED_SCATTER_BYTES_SRC: &str = r#"
__kernel void w14_strided_scatter_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off,
    const uint dst_off
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;

    ulong rem = gid;
    ulong s_idx = (ulong)src_off;
    ulong d_idx = (ulong)dst_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        ulong dim = (ulong)meta[d];
        ulong coord = rem % dim;
        rem /= dim;
        s_idx += coord * (ulong)meta[rank + (uint)d];
        d_idx += coord * (ulong)meta[2u * rank + (uint)d];
    }

    if (elem_bytes == 4u) {
        ((__global uint*)dst)[d_idx] = ((const __global uint*)src)[s_idx];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[d_idx] = ((const __global ushort*)src)[s_idx];
    } else if (elem_bytes == 1u) {
        dst[d_idx] = src[s_idx];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[d_idx] = ((const __global ulong*)src)[s_idx];
    } else if (elem_bytes == 16u) {
        const __global ulong* sp = (const __global ulong*)src;
        __global ulong* dp = (__global ulong*)dst;
        dp[d_idx * 2UL] = sp[s_idx * 2UL];
        dp[d_idx * 2UL + 1UL] = sp[s_idx * 2UL + 1UL];
    } else {
        ulong sb = s_idx * (ulong)elem_bytes;
        ulong db = d_idx * (ulong)elem_bytes;
        for (uint k = 0u; k < elem_bytes; ++k) {
            dst[db + (ulong)k] = src[sb + (ulong)k];
        }
    }
}
"#;

// ============================================================================
// 3. `conv_tbc` Forward & Zero-Atomic Backward (`dx`, `dw`, `db`)
// ============================================================================

/// Portable OpenCL 1.2/3.0 `conv_tbc` forward and backward kernels (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const CONV_TBC_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_conv_tbc_fwd(
    const __global uchar* inp,
    const __global uchar* weight,
    const __global uchar* bias,
    __global uchar* out,
    const uint in_off,
    const uint w_off,
    const uint b_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_out * (ulong)B * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint bi = (uint)(tmp % (ulong)B);
    uint to = (uint)(tmp / (ulong)B);

    float acc = w14_load_f32(bias, (ulong)b_off + (ulong)co, dtype_code);
    for (uint kw = 0u; kw < KW; ++kw) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_base = (ulong)in_off + (((ulong)ti * (ulong)B + (ulong)bi) * (ulong)C_in);
        ulong w_base = (ulong)w_off + (ulong)kw * (ulong)C_in * (ulong)C_out + (ulong)co;
        for (uint ci = 0u; ci < C_in; ++ci) {
            float xv = w14_load_f32(inp, x_base + (ulong)ci, dtype_code);
            float wv = w14_load_f32(weight, w_base + (ulong)ci * (ulong)C_out, dtype_code);
            acc = fma(xv, wv, acc);
        }
    }
    w14_store_f32(out, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dx(
    const __global uchar* grad_out,
    const __global uchar* weight,
    __global uchar* grad_in,
    const uint go_off,
    const uint w_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_in * (ulong)B * (ulong)C_in;
    if (gid >= total) return;

    uint ci = (uint)(gid % (ulong)C_in);
    ulong tmp = gid / (ulong)C_in;
    uint bi = (uint)(tmp % (ulong)B);
    uint ti = (uint)(tmp / (ulong)B);

    float acc = 0.0f;
    for (uint kw = 0u; kw < KW; ++kw) {
        long to = (long)ti + (long)pad - (long)kw;
        if (to < 0L || to >= (long)T_out) continue;
        ulong go_base = (ulong)go_off + (((ulong)to * (ulong)B + (ulong)bi) * (ulong)C_out);
        ulong w_base = (ulong)w_off + ((ulong)kw * (ulong)C_in + (ulong)ci) * (ulong)C_out;
        for (uint co = 0u; co < C_out; ++co) {
            float gv = w14_load_f32(grad_out, go_base + (ulong)co, dtype_code);
            float wv = w14_load_f32(weight, w_base + (ulong)co, dtype_code);
            acc = fma(gv, wv, acc);
        }
    }
    w14_store_f32(grad_in, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dw(
    const __global uchar* grad_out,
    const __global uchar* inp,
    __global uchar* grad_w,
    const uint go_off,
    const uint in_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)KW * (ulong)C_in * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint ci = (uint)(tmp % (ulong)C_in);
    uint kw = (uint)(tmp / (ulong)C_in);

    float acc = 0.0f;
    for (uint to = 0u; to < T_out; ++to) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_t = (ulong)in_off + (ulong)ti * (ulong)B * (ulong)C_in + (ulong)ci;
        ulong g_t = (ulong)go_off + (ulong)to * (ulong)B * (ulong)C_out + (ulong)co;
        for (uint bi = 0u; bi < B; ++bi) {
            float xv = w14_load_f32(inp, x_t + (ulong)bi * (ulong)C_in, dtype_code);
            float gv = w14_load_f32(grad_out, g_t + (ulong)bi * (ulong)C_out, dtype_code);
            acc = fma(xv, gv, acc);
        }
    }
    w14_store_f32(grad_w, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_db(
    const __global uchar* grad_out,
    __global uchar* grad_b,
    const uint go_off,
    const uint T_out,
    const uint B,
    const uint C_out,
    const int dtype_code
) {
    ulong co = (ulong)get_global_id(0);
    if (co >= (ulong)C_out) return;

    ulong tb = (ulong)T_out * (ulong)B;
    float acc = 0.0f;
    for (ulong idx = 0UL; idx < tb; ++idx) {
        acc += w14_load_f32(grad_out, (ulong)go_off + idx * (ulong)C_out + co, dtype_code);
    }
    w14_store_f32(grad_b, co, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` `conv_tbc` kernels (compiled ONLY when `supports_fp64()`).
pub(crate) const CONV_TBC_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_conv_tbc_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* weight,
    const __global uchar* bias,
    __global uchar* out,
    const uint in_off,
    const uint w_off,
    const uint b_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_out * (ulong)B * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint bi = (uint)(tmp % (ulong)B);
    uint to = (uint)(tmp / (ulong)B);

    double acc = w14_load_f64(bias, (ulong)b_off + (ulong)co, dtype_code);
    for (uint kw = 0u; kw < KW; ++kw) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_base = (ulong)in_off + (((ulong)ti * (ulong)B + (ulong)bi) * (ulong)C_in);
        ulong w_base = (ulong)w_off + (ulong)kw * (ulong)C_in * (ulong)C_out + (ulong)co;
        for (uint ci = 0u; ci < C_in; ++ci) {
            double xv = w14_load_f64(inp, x_base + (ulong)ci, dtype_code);
            double wv = w14_load_f64(weight, w_base + (ulong)ci * (ulong)C_out, dtype_code);
            acc = fma(xv, wv, acc);
        }
    }
    w14_store_f64(out, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dx_fp64(
    const __global uchar* grad_out,
    const __global uchar* weight,
    __global uchar* grad_in,
    const uint go_off,
    const uint w_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)T_in * (ulong)B * (ulong)C_in;
    if (gid >= total) return;

    uint ci = (uint)(gid % (ulong)C_in);
    ulong tmp = gid / (ulong)C_in;
    uint bi = (uint)(tmp % (ulong)B);
    uint ti = (uint)(tmp / (ulong)B);

    double acc = 0.0;
    for (uint kw = 0u; kw < KW; ++kw) {
        long to = (long)ti + (long)pad - (long)kw;
        if (to < 0L || to >= (long)T_out) continue;
        ulong go_base = (ulong)go_off + (((ulong)to * (ulong)B + (ulong)bi) * (ulong)C_out);
        ulong w_base = (ulong)w_off + ((ulong)kw * (ulong)C_in + (ulong)ci) * (ulong)C_out;
        for (uint co = 0u; co < C_out; ++co) {
            double gv = w14_load_f64(grad_out, go_base + (ulong)co, dtype_code);
            double wv = w14_load_f64(weight, w_base + (ulong)co, dtype_code);
            acc = fma(gv, wv, acc);
        }
    }
    w14_store_f64(grad_in, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_dw_fp64(
    const __global uchar* grad_out,
    const __global uchar* inp,
    __global uchar* grad_w,
    const uint go_off,
    const uint in_off,
    const uint T_in,
    const uint B,
    const uint C_in,
    const uint KW,
    const uint C_out,
    const uint T_out,
    const uint pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)KW * (ulong)C_in * (ulong)C_out;
    if (gid >= total) return;

    uint co = (uint)(gid % (ulong)C_out);
    ulong tmp = gid / (ulong)C_out;
    uint ci = (uint)(tmp % (ulong)C_in);
    uint kw = (uint)(tmp / (ulong)C_in);

    double acc = 0.0;
    for (uint to = 0u; to < T_out; ++to) {
        long ti = (long)to + (long)kw - (long)pad;
        if (ti < 0L || ti >= (long)T_in) continue;
        ulong x_t = (ulong)in_off + (ulong)ti * (ulong)B * (ulong)C_in + (ulong)ci;
        ulong g_t = (ulong)go_off + (ulong)to * (ulong)B * (ulong)C_out + (ulong)co;
        for (uint bi = 0u; bi < B; ++bi) {
            double xv = w14_load_f64(inp, x_t + (ulong)bi * (ulong)C_in, dtype_code);
            double gv = w14_load_f64(grad_out, g_t + (ulong)bi * (ulong)C_out, dtype_code);
            acc = fma(xv, gv, acc);
        }
    }
    w14_store_f64(grad_w, gid, dtype_code, acc);
}

__kernel void w14_conv_tbc_bwd_db_fp64(
    const __global uchar* grad_out,
    __global uchar* grad_b,
    const uint go_off,
    const uint T_out,
    const uint B,
    const uint C_out,
    const int dtype_code
) {
    ulong co = (ulong)get_global_id(0);
    if (co >= (ulong)C_out) return;

    ulong tb = (ulong)T_out * (ulong)B;
    double acc = 0.0;
    for (ulong idx = 0UL; idx < tb; ++idx) {
        acc += w14_load_f64(grad_out, (ulong)go_off + idx * (ulong)C_out + co, dtype_code);
    }
    w14_store_f64(grad_b, co, dtype_code, acc);
}
"#
);

// ============================================================================
// 4. FractionalMaxPool2d & FractionalMaxPool3d (Forward `I64` Indices + Backward)
// ============================================================================

/// Portable OpenCL 1.2/3.0 `fractional_max_pool2d` / `3d` forward + backward kernels.
/// Matches PyTorch `ATen/native/FractionalMaxPool{2,3}d.cpp` exact sample axis order
/// and PyTorch 2.14.1 last-NaN tie-breaking:
/// - 2D: `samples[p * 2 + 0]` -> `W`, `samples[p * 2 + 1]` -> `H`
/// - 3D: `samples[p * 3 + 0]` -> `D`, `samples[p * 3 + 1]` -> `H`, `samples[p * 3 + 2]` -> `W`
pub(crate) const FRAC_POOL_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
static inline uint w14_frac_start_f32(
    float u_val,
    uint in_sz,
    uint out_sz,
    uint pool_sz,
    uint oi
) {
    uint max_start = in_sz - pool_sz;
    if (out_sz <= 1u || oi + 1u >= out_sz) {
        return max_start;
    }
    float alpha = (float)max_start / (float)(out_sz - 1u);
    long offset = (long)(u_val * alpha);
    long v = (long)(((float)oi + u_val) * alpha) - offset;
    if (v < 0L) return 0u;
    if (v > (long)max_start) return max_start;
    return (uint)v;
}

__kernel void w14_frac_max_pool2d_fwd(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * out_hw;
    if (gid >= total) return;

    ulong p = gid / out_hw;
    ulong rem = gid % out_hw;
    uint oh = (uint)(rem / (ulong)W_out);
    uint ow = (uint)(rem % (ulong)W_out);

    float u_w = w14_load_f32(rand_samples, (ulong)rs_off + p * 2UL, rs_code);
    float u_h = w14_load_f32(rand_samples, (ulong)rs_off + p * 2UL + 1UL, rs_code);
    if (!isfinite(u_w) || u_w < 0.0f || u_w >= 1.0f || !isfinite(u_h) || u_h < 0.0f || u_h >= 1.0f) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint h0 = w14_frac_start_f32(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f32(u_w, W_in, W_out, KW, ow);

    ulong in_plane = (ulong)in_off + p * (ulong)H_in * (ulong)W_in;
    float best_val = -INFINITY;
    long best_idx = (long)((ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint ih = h0; ih < h0 + KH; ++ih) {
        ulong row_base = (ulong)ih * (ulong)W_in;
        for (uint iw = w0; iw < w0 + KW; ++iw) {
            ulong flat = row_base + (ulong)iw;
            float v = w14_load_f32(inp, in_plane + flat, dtype_code);
            if (is_first != 0 || v > best_val || isnan(v)) {
                best_val = v;
                best_idx = (long)flat;
                is_first = 0;
            }
        }
    }
    w14_store_f32(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool3d_fwd(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const uint KD,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong p = gid / out_dhw;
    ulong rem = gid % out_dhw;
    uint od = (uint)(rem / out_hw);
    ulong rem2 = rem % out_hw;
    uint oh = (uint)(rem2 / (ulong)W_out);
    uint ow = (uint)(rem2 % (ulong)W_out);

    float u_d = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL, rs_code);
    float u_h = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL + 1UL, rs_code);
    float u_w = w14_load_f32(rand_samples, (ulong)rs_off + p * 3UL + 2UL, rs_code);
    if (!isfinite(u_d) || u_d < 0.0f || u_d >= 1.0f
        || !isfinite(u_h) || u_h < 0.0f || u_h >= 1.0f
        || !isfinite(u_w) || u_w < 0.0f || u_w >= 1.0f) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint d0 = w14_frac_start_f32(u_d, D_in, D_out, KD, od);
    uint h0 = w14_frac_start_f32(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f32(u_w, W_in, W_out, KW, ow);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_plane = (ulong)in_off + p * (ulong)D_in * in_hw;
    float best_val = -INFINITY;
    long best_idx = (long)((ulong)d0 * in_hw + (ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint id = d0; id < d0 + KD; ++id) {
        ulong d_base = (ulong)id * in_hw;
        for (uint ih = h0; ih < h0 + KH; ++ih) {
            ulong h_base = d_base + (ulong)ih * (ulong)W_in;
            for (uint iw = w0; iw < w0 + KW; ++iw) {
                ulong flat = h_base + (ulong)iw;
                float v = w14_load_f32(inp, in_plane + flat, dtype_code);
                if (is_first != 0 || v > best_val || isnan(v)) {
                    best_val = v;
                    best_idx = (long)flat;
                    is_first = 0;
                }
            }
        }
    }
    w14_store_f32(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    volatile __global float* grad_in_f32,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint planes,
    const uint in_spatial,
    const uint out_spatial,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)out_spatial;
    if (gid >= total) return;

    ulong p = gid / (ulong)out_spatial;
    long idx = load_index(indices, (ulong)idx_off + gid, idx_is_i64);
    if (idx < 0L || idx >= (long)in_spatial) {
        atomic_or(err_flag, 1u);
        return;
    }
    float g = w14_load_f32(grad_out, (ulong)go_off + gid, dtype_code);
    atomic_add_f32(grad_in_f32 + p * (ulong)in_spatial + (ulong)idx, g);
}

__kernel void w14_cast_f32_to_w14(
    const __global float* src_f32,
    __global uchar* dst,
    const uint numel,
    const int dst_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    w14_store_f32(dst, gid, dst_code, src_f32[gid]);
}
"#
);

/// Optional native `cl_khr_fp64` `fractional_max_pool2d`/`3d` forward + zero-atomic backward kernels
/// (compiled ONLY when `supports_fp64()`).
pub(crate) const FRAC_POOL_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
static inline uint w14_frac_start_f64(
    double u_val,
    uint in_sz,
    uint out_sz,
    uint pool_sz,
    uint oi
) {
    uint max_start = in_sz - pool_sz;
    if (out_sz <= 1u || oi + 1u >= out_sz) {
        return max_start;
    }
    double alpha = (double)max_start / (double)(out_sz - 1u);
    long offset = (long)(u_val * alpha);
    long v = (long)(((double)oi + u_val) * alpha) - offset;
    if (v < 0L) return 0u;
    if (v > (long)max_start) return max_start;
    return (uint)v;
}

__kernel void w14_frac_max_pool2d_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * out_hw;
    if (gid >= total) return;

    ulong p = gid / out_hw;
    ulong rem = gid % out_hw;
    uint oh = (uint)(rem / (ulong)W_out);
    uint ow = (uint)(rem % (ulong)W_out);

    double u_w = w14_load_f64(rand_samples, (ulong)rs_off + p * 2UL, rs_code);
    double u_h = w14_load_f64(rand_samples, (ulong)rs_off + p * 2UL + 1UL, rs_code);
    if (!isfinite(u_w) || u_w < 0.0 || u_w >= 1.0 || !isfinite(u_h) || u_h < 0.0 || u_h >= 1.0) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint h0 = w14_frac_start_f64(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f64(u_w, W_in, W_out, KW, ow);

    ulong in_plane = (ulong)in_off + p * (ulong)H_in * (ulong)W_in;
    double best_val = -(double)INFINITY;
    long best_idx = (long)((ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint ih = h0; ih < h0 + KH; ++ih) {
        ulong row_base = (ulong)ih * (ulong)W_in;
        for (uint iw = w0; iw < w0 + KW; ++iw) {
            ulong flat = row_base + (ulong)iw;
            double v = w14_load_f64(inp, in_plane + flat, dtype_code);
            if (is_first != 0 || v > best_val || isnan(v)) {
                best_val = v;
                best_idx = (long)flat;
                is_first = 0;
            }
        }
    }
    w14_store_f64(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

__kernel void w14_frac_max_pool3d_fwd_fp64(
    const __global uchar* inp,
    const __global uchar* rand_samples,
    __global uchar* out,
    __global long* indices,
    volatile __global uint* err_flag,
    const uint in_off,
    const uint rs_off,
    const uint planes,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const uint KD,
    const uint KH,
    const uint KW,
    const int dtype_code,
    const int rs_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong p = gid / out_dhw;
    ulong rem = gid % out_dhw;
    uint od = (uint)(rem / out_hw);
    ulong rem2 = rem % out_hw;
    uint oh = (uint)(rem2 / (ulong)W_out);
    uint ow = (uint)(rem2 % (ulong)W_out);

    double u_d = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL, rs_code);
    double u_h = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL + 1UL, rs_code);
    double u_w = w14_load_f64(rand_samples, (ulong)rs_off + p * 3UL + 2UL, rs_code);
    if (!isfinite(u_d) || u_d < 0.0 || u_d >= 1.0
        || !isfinite(u_h) || u_h < 0.0 || u_h >= 1.0
        || !isfinite(u_w) || u_w < 0.0 || u_w >= 1.0) {
        atomic_or(err_flag, 1u);
        return;
    }

    uint d0 = w14_frac_start_f64(u_d, D_in, D_out, KD, od);
    uint h0 = w14_frac_start_f64(u_h, H_in, H_out, KH, oh);
    uint w0 = w14_frac_start_f64(u_w, W_in, W_out, KW, ow);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_plane = (ulong)in_off + p * (ulong)D_in * in_hw;
    double best_val = -(double)INFINITY;
    long best_idx = (long)((ulong)d0 * in_hw + (ulong)h0 * (ulong)W_in + (ulong)w0);
    int is_first = 1;

    for (uint id = d0; id < d0 + KD; ++id) {
        ulong d_base = (ulong)id * in_hw;
        for (uint ih = h0; ih < h0 + KH; ++ih) {
            ulong h_base = d_base + (ulong)ih * (ulong)W_in;
            for (uint iw = w0; iw < w0 + KW; ++iw) {
                ulong flat = h_base + (ulong)iw;
                double v = w14_load_f64(inp, in_plane + flat, dtype_code);
                if (is_first != 0 || v > best_val || isnan(v)) {
                    best_val = v;
                    best_idx = (long)flat;
                    is_first = 0;
                }
            }
        }
    }
    w14_store_f64(out, gid, dtype_code, best_val);
    indices[gid] = best_idx;
}

// Race-free, zero-atomic plane-parallel FP64 backward scatter-add.
__kernel void w14_frac_max_pool_bwd_fp64(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global double* grad_in,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint planes,
    const uint in_spatial,
    const uint out_spatial,
    const int idx_is_i64
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)planes) return;

    const __global double* go_f64 = (const __global double*)grad_out;
    ulong in_base = p * (ulong)in_spatial;
    ulong out_base = p * (ulong)out_spatial;

    for (uint o = 0u; o < out_spatial; ++o) {
        long idx = load_index(indices, (ulong)idx_off + out_base + (ulong)o, idx_is_i64);
        if (idx < 0L || idx >= (long)in_spatial) {
            atomic_or(err_flag, 1u);
            return;
        }
        grad_in[in_base + (ulong)idx] += go_f64[(ulong)go_off + out_base + (ulong)o];
    }
}
"#
);

// ============================================================================
// 5. `threshold` Forward & Backward (Including Pure-`ulong` Exact IEEE-754 F64)
// ============================================================================

/// Portable OpenCL 1.2/3.0 `threshold` forward & backward kernels (`F32`/`F16`/`BF16`/`FP8`
/// plus exact bit-level IEEE-754 `F64` requiring zero `cl_khr_fp64`).
/// Propagates `NaN` via `(v <= thresh) ? val : v` (fwd) and `(v <= thresh) ? 0 : g` (bwd)
/// matching PyTorch 2.14.1.
pub(crate) const THRESHOLD_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_threshold_fwd(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const float thresh,
    const float val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, dtype_code);
    float res = (v <= thresh) ? val : v;
    w14_store_f32(out, gid, dtype_code, res);
}

__kernel void w14_threshold_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const float thresh,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, dtype_code);
    float g = w14_load_f32(grad_out, (ulong)g_off + gid, dtype_code);
    float res = (v <= thresh) ? 0.0f : g;
    w14_store_f32(out, gid, dtype_code, res);
}

static inline int w14_f64_bits_le(ulong xb, ulong tb) {
    if ((xb & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0;
    if ((tb & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0;
    ulong xc = ((xb & 0x7FFFFFFFFFFFFFFFUL) == 0UL) ? 0UL : xb;
    ulong tc = ((tb & 0x7FFFFFFFFFFFFFFFUL) == 0UL) ? 0UL : tb;
    ulong xk = ((xc & 0x8000000000000000UL) != 0UL) ? (~xc) : (xc ^ 0x8000000000000000UL);
    ulong tk = ((tc & 0x8000000000000000UL) != 0UL) ? (~tc) : (tc ^ 0x8000000000000000UL);
    return (xk <= tk) ? 1 : 0;
}

__kernel void w14_threshold_f64_bits_fwd(
    const __global ulong* x,
    __global ulong* out,
    const uint x_off,
    const uint numel,
    const ulong thresh_bits,
    const ulong val_bits
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong xb = x[(ulong)x_off + gid];
    out[gid] = (w14_f64_bits_le(xb, thresh_bits) != 0) ? val_bits : xb;
}

__kernel void w14_threshold_f64_bits_bwd(
    const __global ulong* grad_out,
    const __global ulong* x,
    __global ulong* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const ulong thresh_bits
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong xb = x[(ulong)x_off + gid];
    ulong gb = grad_out[(ulong)g_off + gid];
    out[gid] = (w14_f64_bits_le(xb, thresh_bits) != 0) ? 0UL : gb;
}
"#
);

// ============================================================================
// 6. `rrelu` Forward & Backward
// ============================================================================

/// Portable OpenCL 1.2/3.0 `rrelu` forward & backward kernels (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const RRELU_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_rrelu_fwd(
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, x_code);
    float nv = w14_load_f32(noise, (ulong)n_off + gid, n_code);
    float res = (v <= 0.0f) ? (v * nv) : v;
    w14_store_f32(out, gid, x_code, res);
}

__kernel void w14_rrelu_bwd(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = w14_load_f32(x, (ulong)x_off + gid, x_code);
    float g = w14_load_f32(grad_out, (ulong)g_off + gid, x_code);
    float nv = w14_load_f32(noise, (ulong)n_off + gid, n_code);
    float res = (v > 0.0f) ? g : (g * nv);
    w14_store_f32(out, gid, x_code, res);
}
"#
);

/// Optional native `cl_khr_fp64` `rrelu` kernels (compiled ONLY when `supports_fp64()`).
pub(crate) const RRELU_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_rrelu_fwd_fp64(
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    double v = w14_load_f64(x, (ulong)x_off + gid, x_code);
    double nv = w14_load_f64(noise, (ulong)n_off + gid, n_code);
    double res = (v <= 0.0) ? (v * nv) : v;
    w14_store_f64(out, gid, x_code, res);
}

__kernel void w14_rrelu_bwd_fp64(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* noise,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    double v = w14_load_f64(x, (ulong)x_off + gid, x_code);
    double g = w14_load_f64(grad_out, (ulong)g_off + gid, x_code);
    double nv = w14_load_f64(noise, (ulong)n_off + gid, n_code);
    double res = (v > 0.0) ? g : (g * nv);
    w14_store_f64(out, gid, x_code, res);
}
"#
);

// ============================================================================
// 7 & 8. Sparse `bsr_spmm` & `sampled_addmm_csr` (Plus Shared CSR Validator)
// ============================================================================

/// On-device CSR/BSR `crow_indices` validator (`crow[0] == 0` when `require_ends != 0`,
/// `crow[num_rows] == nnz` when `require_ends != 0`, and `0 <= crow[r] <= crow[r+1] <= nnz`).
pub(crate) const VALIDATE_CROW_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void w14_validate_crow(
    const __global uchar* crow,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint num_rows,
    const uint nnz,
    const int crow_is_i64,
    const uint require_ends
) {
    ulong r = (ulong)get_global_id(0);
    if (num_rows == 0u) {
        if (r == 0UL) {
            long c0 = load_index(crow, (ulong)crow_off, crow_is_i64);
            if (c0 < 0L || c0 > (long)nnz) {
                atomic_or(err_flag, 1u);
            }
            if (require_ends != 0u && (c0 != 0L || nnz != 0u)) {
                atomic_or(err_flag, 1u);
            }
        }
        return;
    }
    if (r >= (ulong)num_rows) return;
    long start = load_index(crow, (ulong)crow_off + r, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + r + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz) {
        atomic_or(err_flag, 1u);
    }
    if (require_ends != 0u) {
        if (r == 0UL && start != 0L) {
            atomic_or(err_flag, 1u);
        }
        if (r + 1UL == (ulong)num_rows && end != (long)nnz) {
            atomic_or(err_flag, 1u);
        }
    }
}

__kernel void w14_validate_active_cols(
    const __global uchar* crow,
    const __global uchar* col,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint num_rows,
    const uint nnz,
    const uint k_limit,
    const int crow_is_i64,
    const int col_is_i64
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;
    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)num_rows, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) return;
    long cb = load_index(col, (ulong)col_off + p, col_is_i64);
    if (cb < 0L || cb >= (long)k_limit) {
        atomic_or(err_flag, 2u);
    }
}
"#
);

/// Portable OpenCL 1.2/3.0 BSR SpMM kernel (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
pub(crate) const BSR_SPMM_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_bsr_spmm(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* dense_b,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint b_off,
    const uint sb_r,
    const uint sb_c,
    const uint m_blocks,
    const uint k_blocks,
    const uint block_r,
    const uint block_c,
    const uint n_cols,
    const uint nnz_blocks,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong m_rows = (ulong)m_blocks * (ulong)block_r;
    ulong total = m_rows * (ulong)n_cols;
    if (gid >= total) return;

    ulong j = gid % (ulong)n_cols;
    ulong row = gid / (ulong)n_cols;
    ulong mb = row / (ulong)block_r;
    ulong br = row % (ulong)block_r;

    long start = load_index(crow, (ulong)crow_off + mb, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + mb + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz_blocks) {
        atomic_or(err_flag, 1u);
        return;
    }

    float acc = 0.0f;
    ulong block_elems = (ulong)block_r * (ulong)block_c;
    for (long p = start; p < end; ++p) {
        long cb = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (cb < 0L || cb >= (long)k_blocks) {
            atomic_or(err_flag, 2u);
            return;
        }
        ulong v_base = (ulong)val_off + (ulong)p * block_elems + br * (ulong)block_c;
        ulong k_base = (ulong)cb * (ulong)block_c;
        for (uint bc = 0u; bc < block_c; ++bc) {
            float av = w14_load_f32(vals, v_base + (ulong)bc, dtype_code);
            ulong b_pos = (ulong)b_off + (k_base + (ulong)bc) * (ulong)sb_r + j * (ulong)sb_c;
            float bv = w14_load_f32(dense_b, b_pos, dtype_code);
            acc = fma(av, bv, acc);
        }
    }
    w14_store_f32(out, gid, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` BSR SpMM kernel (compiled ONLY when `supports_fp64()`).
pub(crate) const BSR_SPMM_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_bsr_spmm_fp64(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* dense_b,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint b_off,
    const uint sb_r,
    const uint sb_c,
    const uint m_blocks,
    const uint k_blocks,
    const uint block_r,
    const uint block_c,
    const uint n_cols,
    const uint nnz_blocks,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong m_rows = (ulong)m_blocks * (ulong)block_r;
    ulong total = m_rows * (ulong)n_cols;
    if (gid >= total) return;

    ulong j = gid % (ulong)n_cols;
    ulong row = gid / (ulong)n_cols;
    ulong mb = row / (ulong)block_r;
    ulong br = row % (ulong)block_r;

    long start = load_index(crow, (ulong)crow_off + mb, crow_is_i64);
    long end = load_index(crow, (ulong)crow_off + mb + 1UL, crow_is_i64);
    if (start < 0L || end < start || end > (long)nnz_blocks) {
        atomic_or(err_flag, 1u);
        return;
    }

    double acc = 0.0;
    ulong block_elems = (ulong)block_r * (ulong)block_c;
    for (long p = start; p < end; ++p) {
        long cb = load_index(col, (ulong)col_off + (ulong)p, col_is_i64);
        if (cb < 0L || cb >= (long)k_blocks) {
            atomic_or(err_flag, 2u);
            return;
        }
        ulong v_base = (ulong)val_off + (ulong)p * block_elems + br * (ulong)block_c;
        ulong k_base = (ulong)cb * (ulong)block_c;
        for (uint bc = 0u; bc < block_c; ++bc) {
            double av = w14_load_f64(vals, v_base + (ulong)bc, dtype_code);
            ulong b_pos = (ulong)b_off + (k_base + (ulong)bc) * (ulong)sb_r + j * (ulong)sb_c;
            double bv = w14_load_f64(dense_b, b_pos, dtype_code);
            acc = fma(av, bv, acc);
        }
    }
    w14_store_f64(out, gid, dtype_code, acc);
}
"#
);

/// Portable OpenCL 1.2/3.0 CSR Sampled AddMM kernel (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`).
/// Computes `out_vals[p] = beta * vals[p] + alpha * dot(mat1[row(p), :], mat2[:, col[p]])`
/// with `O(log M)` upper-bound binary search on `crow` and zero atomics.
pub(crate) const SAMPLED_ADDMM_CSR_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
static inline uint w14_csr_find_row(
    const __global uchar* crow,
    uint crow_off,
    uint m,
    int crow_is_i64,
    ulong p
) {
    uint lo = 0u;
    uint hi = m;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        long end_val = load_index(crow, (ulong)crow_off + (ulong)(mid + 1u), crow_is_i64);
        if (end_val <= (long)p) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void w14_sampled_addmm_csr(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* mat1,
    const __global uchar* mat2,
    __global uchar* out_vals,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint m1_off,
    const uint m1_sr,
    const uint m1_sc,
    const uint m2_off,
    const uint m2_sr,
    const uint m2_sc,
    const uint m,
    const uint k,
    const uint n,
    const uint nnz,
    const float beta,
    const float alpha,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;

    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)m, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) {
        w14_store_f32(out_vals, p, dtype_code, 0.0f);
        return;
    }

    uint row = w14_csr_find_row(crow, crow_off, m, crow_is_i64, p);
    if (row >= m) {
        atomic_or(err_flag, 1u);
        return;
    }
    long c = load_index(col, (ulong)col_off + p, col_is_i64);
    if (c < 0L || c >= (long)n) {
        atomic_or(err_flag, 2u);
        return;
    }

    float acc = 0.0f;
    ulong r_base = (ulong)m1_off + (ulong)row * (ulong)m1_sr;
    ulong c_base = (ulong)m2_off + (ulong)c * (ulong)m2_sc;
    for (uint t = 0u; t < k; ++t) {
        float a_val = w14_load_f32(mat1, r_base + (ulong)t * (ulong)m1_sc, dtype_code);
        float b_val = w14_load_f32(mat2, c_base + (ulong)t * (ulong)m2_sr, dtype_code);
        acc = fma(a_val, b_val, acc);
    }

    float base_term = (beta == 0.0f) ? 0.0f : (beta * w14_load_f32(vals, (ulong)val_off + p, dtype_code));
    float prod_term = (alpha == 0.0f) ? 0.0f : (alpha * acc);
    w14_store_f32(out_vals, p, dtype_code, base_term + prod_term);
}
"#
);

/// Optional native `cl_khr_fp64` CSR Sampled AddMM kernel (compiled ONLY when `supports_fp64()`).
pub(crate) const SAMPLED_ADDMM_CSR_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
static inline uint w14_csr_find_row_fp64(
    const __global uchar* crow,
    uint crow_off,
    uint m,
    int crow_is_i64,
    ulong p
) {
    uint lo = 0u;
    uint hi = m;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        long end_val = load_index(crow, (ulong)crow_off + (ulong)(mid + 1u), crow_is_i64);
        if (end_val <= (long)p) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void w14_sampled_addmm_csr_fp64(
    const __global uchar* crow,
    const __global uchar* col,
    const __global uchar* vals,
    const __global uchar* mat1,
    const __global uchar* mat2,
    __global uchar* out_vals,
    volatile __global uint* err_flag,
    const uint crow_off,
    const uint col_off,
    const uint val_off,
    const uint m1_off,
    const uint m1_sr,
    const uint m1_sc,
    const uint m2_off,
    const uint m2_sr,
    const uint m2_sc,
    const uint m,
    const uint k,
    const uint n,
    const uint nnz,
    const float beta_f32,
    const float alpha_f32,
    const int crow_is_i64,
    const int col_is_i64,
    const int dtype_code
) {
    ulong p = (ulong)get_global_id(0);
    if (p >= (ulong)nnz) return;

    long c_first = load_index(crow, (ulong)crow_off, crow_is_i64);
    long c_last = load_index(crow, (ulong)crow_off + (ulong)m, crow_is_i64);
    if ((long)p < c_first || (long)p >= c_last) {
        w14_store_f64(out_vals, p, dtype_code, 0.0);
        return;
    }

    uint row = w14_csr_find_row_fp64(crow, crow_off, m, crow_is_i64, p);
    if (row >= m) {
        atomic_or(err_flag, 1u);
        return;
    }
    long c = load_index(col, (ulong)col_off + p, col_is_i64);
    if (c < 0L || c >= (long)n) {
        atomic_or(err_flag, 2u);
        return;
    }

    double beta = (double)beta_f32;
    double alpha = (double)alpha_f32;
    double acc = 0.0;
    ulong r_base = (ulong)m1_off + (ulong)row * (ulong)m1_sr;
    ulong c_base = (ulong)m2_off + (ulong)c * (ulong)m2_sc;
    for (uint t = 0u; t < k; ++t) {
        double a_val = w14_load_f64(mat1, r_base + (ulong)t * (ulong)m1_sc, dtype_code);
        double b_val = w14_load_f64(mat2, c_base + (ulong)t * (ulong)m2_sr, dtype_code);
        acc = fma(a_val, b_val, acc);
    }

    double base_term = (beta == 0.0) ? 0.0 : (beta * w14_load_f64(vals, (ulong)val_off + p, dtype_code));
    double prod_term = (alpha == 0.0) ? 0.0 : (alpha * acc);
    w14_store_f64(out_vals, p, dtype_code, base_term + prod_term);
}
"#
);

// ============================================================================
// 9. Semi-Structured 2:4 Sparse-Dense MatMul (`F32`/`F16`/`BF16`/`FP8`/`F64`)
// ============================================================================

/// Portable OpenCL 1.2/3.0 `2:4` semi-structured sparse-dense MatMul kernel
/// (`F32`/`F16`/`BF16`/`FP8`/soft-`F64`, zero `cl_khr_fp16` / zero `cl_khr_fp64`)
/// plus on-device `U8` metadata validator for zero-column outputs (`n == 0`).
pub(crate) const SEMI_STRUCTURED_2_4_MM_SRC: &str = concat!(
    w14_conv_header_str!(),
    r#"
__kernel void w14_validate_semi_structured_2_4_meta(
    const __global uchar* meta,
    volatile __global uint* err_flag,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint m,
    const uint groups
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)groups;
    if (gid >= total) return;
    ulong g = gid % (ulong)groups;
    ulong i = gid / (ulong)groups;
    uchar mb = meta[(ulong)m_off + i * (ulong)m_sr + g * (ulong)m_sc];
    uint upper = ((uint)mb) >> 4u;
    uint i0 = ((uint)mb) & 3u;
    uint i1 = (((uint)mb) >> 2u) & 3u;
    if (upper != 0u || i0 >= i1) {
        atomic_or(err_flag, 1u);
    }
}

__kernel void w14_semi_structured_2_4_mm(
    const __global uchar* comp,
    const __global uchar* meta,
    const __global uchar* rhs,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint c_off,
    const uint c_sr,
    const uint c_sc,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint r_off,
    const uint r_sr,
    const uint r_sc,
    const uint m,
    const uint groups,
    const uint n,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)n;
    if (gid >= total) return;

    ulong j = gid % (ulong)n;
    ulong i = gid / (ulong)n;

    ulong c_row = (ulong)c_off + i * (ulong)c_sr;
    ulong m_row = (ulong)m_off + i * (ulong)m_sr;
    ulong r_col = (ulong)r_off + j * (ulong)r_sc;

    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        uchar mb = meta[m_row + (ulong)g * (ulong)m_sc];
        uint upper = ((uint)mb) >> 4u;
        uint i0 = ((uint)mb) & 3u;
        uint i1 = (((uint)mb) >> 2u) & 3u;
        if (upper != 0u || i0 >= i1) {
            atomic_or(err_flag, 1u);
            return;
        }
        ulong g2 = (ulong)g * 2UL;
        float v0 = w14_load_f32(comp, c_row + g2 * (ulong)c_sc, dtype_code);
        float v1 = w14_load_f32(comp, c_row + (g2 + 1UL) * (ulong)c_sc, dtype_code);
        ulong g4 = (ulong)g * 4UL;
        float b0 = w14_load_f32(rhs, r_col + (g4 + (ulong)i0) * (ulong)r_sr, dtype_code);
        float b1 = w14_load_f32(rhs, r_col + (g4 + (ulong)i1) * (ulong)r_sr, dtype_code);
        acc = fma(v0, b0, acc);
        acc = fma(v1, b1, acc);
    }
    w14_store_f32(out, gid, dtype_code, acc);
}
"#
);

/// Optional native `cl_khr_fp64` `2:4` semi-structured sparse-dense MatMul kernel
/// (compiled ONLY when `supports_fp64()`).
pub(crate) const SEMI_STRUCTURED_2_4_MM_FP64_SRC: &str = concat!(
    w14_fp64_header_str!(),
    r#"
__kernel void w14_semi_structured_2_4_mm_fp64(
    const __global uchar* comp,
    const __global uchar* meta,
    const __global uchar* rhs,
    __global uchar* out,
    volatile __global uint* err_flag,
    const uint c_off,
    const uint c_sr,
    const uint c_sc,
    const uint m_off,
    const uint m_sr,
    const uint m_sc,
    const uint r_off,
    const uint r_sr,
    const uint r_sc,
    const uint m,
    const uint groups,
    const uint n,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)m * (ulong)n;
    if (gid >= total) return;

    ulong j = gid % (ulong)n;
    ulong i = gid / (ulong)n;

    ulong c_row = (ulong)c_off + i * (ulong)c_sr;
    ulong m_row = (ulong)m_off + i * (ulong)m_sr;
    ulong r_col = (ulong)r_off + j * (ulong)r_sc;

    double acc = 0.0;
    for (uint g = 0u; g < groups; ++g) {
        uchar mb = meta[m_row + (ulong)g * (ulong)m_sc];
        uint upper = ((uint)mb) >> 4u;
        uint i0 = ((uint)mb) & 3u;
        uint i1 = (((uint)mb) >> 2u) & 3u;
        if (upper != 0u || i0 >= i1) {
            atomic_or(err_flag, 1u);
            return;
        }
        ulong g2 = (ulong)g * 2UL;
        double v0 = w14_load_f64(comp, c_row + g2 * (ulong)c_sc, dtype_code);
        double v1 = w14_load_f64(comp, c_row + (g2 + 1UL) * (ulong)c_sc, dtype_code);
        ulong g4 = (ulong)g * 4UL;
        double b0 = w14_load_f64(rhs, r_col + (g4 + (ulong)i0) * (ulong)r_sr, dtype_code);
        double b1 = w14_load_f64(rhs, r_col + (g4 + (ulong)i1) * (ulong)r_sr, dtype_code);
        acc = fma(v0, b0, acc);
        acc = fma(v1, b1, acc);
    }
    w14_store_f64(out, gid, dtype_code, acc);
}
"#
);
