//! Standalone NVRTC-compilable 128-bit vectorized CUDA C++ AdamW kernels
//! (`fire_cuda_adamw_f32_step` and `fire_cuda_adamw_f32_multi_step`) across `F32`, `F16`, and
//! `BF16` with bit-exact IEEE-754 scalar arithmetic and zero `#include` directives.

use crate::cuda::kernels::cuda_dtype_header_str;

macro_rules! cuda_adamw_vec_helpers_str {
    () => {
        r#"
__device__ __forceinline__ float fire_adamw_lerp(float start, float end, float weight) {
    float delta = __fsub_rn(end, start);
    return fabsf(weight) < 0.5f
        ? fmaf(weight, delta, start)
        : fmaf(-__fsub_rn(1.0f, weight), delta, end);
}

__device__ __forceinline__ void fire_adamw_elem(
    float p, float raw_g, float m, float v,
    float decay, float w1, float w2, float bias2, float eps, float neg_step, float gscale,
    float &op, float &om, float &ov
) {
    // Lerp contracts inside the eager kernel. Tensor.add_(alpha=...) rounds the
    // scaled update before adding it to the parameter, matching eager semantics.
    float g = (gscale == 1.0f) ? raw_g : __fmul_rn(raw_g, gscale);
    float pd = __fmul_rn(p, decay);
    float nm = fire_adamw_lerp(m, g, w1);
    float nv = fire_adamw_lerp(v, __fmul_rn(g, g), w2);
    float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(nv, bias2)), eps);
    float update = __fmul_rn(neg_step, __fdiv_rn(nm, denom));
    op = __fadd_rn(pd, update);
    om = nm;
    ov = nv;
}

__device__ __forceinline__ void fire_unpack8_16(uint4 u, int dt, float out[8]) {
    unsigned int words[4] = {u.x, u.y, u.z, u.w};
    if (dt == 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[2 * k]     = fire_f16_to_f32((unsigned short)(words[k] & 0xFFFFu));
            out[2 * k + 1] = fire_f16_to_f32((unsigned short)(words[k] >> 16u));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[2 * k]     = fire_bf16_to_f32((unsigned short)(words[k] & 0xFFFFu));
            out[2 * k + 1] = fire_bf16_to_f32((unsigned short)(words[k] >> 16u));
        }
    }
}

__device__ __forceinline__ uint4 fire_pack8_16(const float in[8], int dt) {
    unsigned int words[4];
    if (dt == 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int lo = (unsigned int)fire_f32_to_f16(in[2 * k]);
            unsigned int hi = (unsigned int)fire_f32_to_f16(in[2 * k + 1]);
            words[k] = lo | (hi << 16u);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned int lo = (unsigned int)fire_f32_to_bf16(in[2 * k]);
            unsigned int hi = (unsigned int)fire_f32_to_bf16(in[2 * k + 1]);
            words[k] = lo | (hi << 16u);
        }
    }
    return uint4{words[0], words[1], words[2], words[3]};
}
"#
    };
}

/// One in-place AdamW step over dense `F32`/`F16`/`BF16` parameter, gradient, and moment buffers
/// with 128-bit `float4`/`uint4` aligned vector fast paths and scalar fallback.
pub const CUDA_NANOCHAT_ADAMW_F32_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_adamw_vec_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_adamw_f32_step(
    unsigned char* __restrict__ param,
    const unsigned char* __restrict__ grad,
    unsigned char* __restrict__ first,
    unsigned char* __restrict__ second,
    unsigned long long n,
    float decay,
    float first_weight,
    float second_weight,
    float bias2,
    float epsilon,
    float negative_step_size,
    int param_dt,
    int grad_dt,
    int first_dt,
    int second_dt
) {
    unsigned long long tid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    bool aligned16 = (((reinterpret_cast<unsigned long long>(param)
        | reinterpret_cast<unsigned long long>(grad)
        | reinterpret_cast<unsigned long long>(first)
        | reinterpret_cast<unsigned long long>(second)) & 15ULL) == 0ULL);

    if ((param_dt | grad_dt | first_dt | second_dt) == 0 && aligned16) {
        unsigned long long vec_n = n >> 2ULL;
        for (unsigned long long vi = tid; vi < vec_n; vi += stride) {
            float4 pv = ((const float4*)param)[vi];
            float4 gv = ((const float4*)grad)[vi];
            float4 mv = ((const float4*)first)[vi];
            float4 vv = ((const float4*)second)[vi];
            float4 op, om, ov;
            fire_adamw_elem(pv.x, gv.x, mv.x, vv.x, decay, first_weight, second_weight,
                            bias2, epsilon, negative_step_size, 1.0f, op.x, om.x, ov.x);
            fire_adamw_elem(pv.y, gv.y, mv.y, vv.y, decay, first_weight, second_weight,
                            bias2, epsilon, negative_step_size, 1.0f, op.y, om.y, ov.y);
            fire_adamw_elem(pv.z, gv.z, mv.z, vv.z, decay, first_weight, second_weight,
                            bias2, epsilon, negative_step_size, 1.0f, op.z, om.z, ov.z);
            fire_adamw_elem(pv.w, gv.w, mv.w, vv.w, decay, first_weight, second_weight,
                            bias2, epsilon, negative_step_size, 1.0f, op.w, om.w, ov.w);
            ((float4*)param)[vi] = op;
            ((float4*)first)[vi] = om;
            ((float4*)second)[vi] = ov;
        }
        float* pf = (float*)param;
        const float* gf = (const float*)grad;
        float* mf = (float*)first;
        float* vf = (float*)second;
        for (unsigned long long i = (vec_n << 2ULL) + tid; i < n; i += stride) {
            float op, om, ov;
            fire_adamw_elem(pf[i], gf[i], mf[i], vf[i], decay, first_weight, second_weight,
                            bias2, epsilon, negative_step_size, 1.0f, op, om, ov);
            pf[i] = op;
            mf[i] = om;
            vf[i] = ov;
        }
        return;
    }

    if (aligned16
        && (param_dt == 1 || param_dt == 2)
        && (first_dt == 1 || first_dt == 2)
        && (second_dt == 1 || second_dt == 2)
        && grad_dt >= 0 && grad_dt <= 2) {
        unsigned long long vec_n = n >> 3ULL;
        for (unsigned long long vi = tid; vi < vec_n; vi += stride) {
            float pv[8], gv[8], mv[8], vv[8];
            fire_unpack8_16(((const uint4*)param)[vi], param_dt, pv);
            if (grad_dt == 0) {
                float4 g0 = ((const float4*)grad)[vi * 2ULL];
                float4 g1 = ((const float4*)grad)[vi * 2ULL + 1ULL];
                gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
                gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
            } else {
                fire_unpack8_16(((const uint4*)grad)[vi], grad_dt, gv);
            }
            fire_unpack8_16(((const uint4*)first)[vi], first_dt, mv);
            fire_unpack8_16(((const uint4*)second)[vi], second_dt, vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                fire_adamw_elem(pv[j], gv[j], mv[j], vv[j], decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, 1.0f, pv[j], mv[j], vv[j]);
            }
            ((uint4*)param)[vi] = fire_pack8_16(pv, param_dt);
            ((uint4*)first)[vi] = fire_pack8_16(mv, first_dt);
            ((uint4*)second)[vi] = fire_pack8_16(vv, second_dt);
        }
        for (unsigned long long i = (vec_n << 3ULL) + tid; i < n; i += stride) {
            float op, om, ov;
            fire_adamw_elem(
                fire_load_elem(param, i, param_dt),
                fire_load_elem(grad, i, grad_dt),
                fire_load_elem(first, i, first_dt),
                fire_load_elem(second, i, second_dt),
                decay, first_weight, second_weight, bias2, epsilon, negative_step_size, 1.0f,
                op, om, ov
            );
            fire_store_elem(param, i, param_dt, op);
            fire_store_elem(first, i, first_dt, om);
            fire_store_elem(second, i, second_dt, ov);
        }
        return;
    }

    for (unsigned long long i = tid; i < n; i += stride) {
        float op, om, ov;
        fire_adamw_elem(
            fire_load_elem(param, i, param_dt),
            fire_load_elem(grad, i, grad_dt),
            fire_load_elem(first, i, first_dt),
            fire_load_elem(second, i, second_dt),
            decay, first_weight, second_weight, bias2, epsilon, negative_step_size, 1.0f,
            op, om, ov
        );
        fire_store_elem(param, i, param_dt, op);
        fire_store_elem(first, i, first_dt, om);
        fire_store_elem(second, i, second_dt, ov);
    }
}
"#
);

/// Batched in-place AdamW step (`F32`/`F16`/`BF16`) with per-tensor gradient scaling across up to
/// 16 parameter sets using 128-bit `float4`/`uint4` vector loads and stores (8 elements/thread).
pub const CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_adamw_vec_helpers_str!(),
    r#"
struct FireAdamwBatch {
    unsigned long long param[16];
    unsigned long long grad[16];
    unsigned long long first[16];
    unsigned long long second[16];
    unsigned long long n[16];
    float coeffs[16][7];
    unsigned int first_block[16];
    unsigned char dtypes[16][4];
};

extern "C" __global__ void fire_cuda_adamw_f32_multi_step(
    FireAdamwBatch batch,
    int count
) {
    if (count <= 0) {
        return;
    }
    int lo = 0;
    int hi = count;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (batch.first_block[mid] <= blockIdx.x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    unsigned long long n = batch.n[lo];
    unsigned long long start =
        (unsigned long long)(blockIdx.x - batch.first_block[lo])
        * (unsigned long long)blockDim.x * 8ULL;
    float decay = batch.coeffs[lo][0];
    float first_weight = batch.coeffs[lo][1];
    float second_weight = batch.coeffs[lo][2];
    float bias2 = batch.coeffs[lo][3];
    float epsilon = batch.coeffs[lo][4];
    float negative_step_size = batch.coeffs[lo][5];
    float grad_scale = batch.coeffs[lo][6];
    int p_dt = (int)batch.dtypes[lo][0];
    int g_dt = (int)batch.dtypes[lo][1];
    int m_dt = (int)batch.dtypes[lo][2];
    int v_dt = (int)batch.dtypes[lo][3];
    bool aligned16 =
        (((batch.param[lo] | batch.grad[lo] | batch.first[lo] | batch.second[lo]) & 15ULL) == 0ULL);

    if ((p_dt | g_dt | m_dt | v_dt) == 0 && aligned16) {
        float* __restrict__ param = (float*)batch.param[lo];
        const float* __restrict__ grad = (const float*)batch.grad[lo];
        float* __restrict__ first = (float*)batch.first[lo];
        float* __restrict__ second = (float*)batch.second[lo];

        #pragma unroll
        for (unsigned long long k = 0ULL; k < 2ULL; ++k) {
            unsigned long long base =
                start + (k * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x) * 4ULL;
            if (base + 4ULL <= n) {
                unsigned long long vi = base >> 2ULL;
                float4 pv = ((const float4*)param)[vi];
                float4 gv = ((const float4*)grad)[vi];
                float4 mv = ((const float4*)first)[vi];
                float4 vv = ((const float4*)second)[vi];
                float4 op, om, ov;
                fire_adamw_elem(pv.x, gv.x, mv.x, vv.x, decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, grad_scale, op.x, om.x, ov.x);
                fire_adamw_elem(pv.y, gv.y, mv.y, vv.y, decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, grad_scale, op.y, om.y, ov.y);
                fire_adamw_elem(pv.z, gv.z, mv.z, vv.z, decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, grad_scale, op.z, om.z, ov.z);
                fire_adamw_elem(pv.w, gv.w, mv.w, vv.w, decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, grad_scale, op.w, om.w, ov.w);
                ((float4*)param)[vi] = op;
                ((float4*)first)[vi] = om;
                ((float4*)second)[vi] = ov;
            } else {
                for (unsigned long long i = base; i < n && i < base + 4ULL; ++i) {
                    float op, om, ov;
                    fire_adamw_elem(param[i], grad[i], first[i], second[i], decay, first_weight,
                                    second_weight, bias2, epsilon, negative_step_size, grad_scale,
                                    op, om, ov);
                    param[i] = op;
                    first[i] = om;
                    second[i] = ov;
                }
            }
        }
        return;
    }

    unsigned char* __restrict__ param = (unsigned char*)batch.param[lo];
    const unsigned char* __restrict__ grad = (const unsigned char*)batch.grad[lo];
    unsigned char* __restrict__ first = (unsigned char*)batch.first[lo];
    unsigned char* __restrict__ second = (unsigned char*)batch.second[lo];

    if (aligned16
        && (p_dt == 1 || p_dt == 2)
        && (m_dt == 1 || m_dt == 2)
        && (v_dt == 1 || v_dt == 2)
        && g_dt <= 2) {
        unsigned long long base = start + (unsigned long long)threadIdx.x * 8ULL;
        if (base + 8ULL <= n) {
            unsigned long long vi = base >> 3ULL;
            float pv[8], gv[8], mv[8], vv[8];
            fire_unpack8_16(((const uint4*)param)[vi], p_dt, pv);
            if (g_dt == 0) {
                float4 g0 = ((const float4*)grad)[vi * 2ULL];
                float4 g1 = ((const float4*)grad)[vi * 2ULL + 1ULL];
                gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
                gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
            } else {
                fire_unpack8_16(((const uint4*)grad)[vi], g_dt, gv);
            }
            fire_unpack8_16(((const uint4*)first)[vi], m_dt, mv);
            fire_unpack8_16(((const uint4*)second)[vi], v_dt, vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                fire_adamw_elem(pv[j], gv[j], mv[j], vv[j], decay, first_weight, second_weight,
                                bias2, epsilon, negative_step_size, grad_scale, pv[j], mv[j], vv[j]);
            }
            ((uint4*)param)[vi] = fire_pack8_16(pv, p_dt);
            ((uint4*)first)[vi] = fire_pack8_16(mv, m_dt);
            ((uint4*)second)[vi] = fire_pack8_16(vv, v_dt);
        } else {
            unsigned long long end = (base + 8ULL < n) ? (base + 8ULL) : n;
            for (unsigned long long i = base; i < end; ++i) {
                float op, om, ov;
                fire_adamw_elem(
                    fire_load_elem(param, i, p_dt),
                    fire_load_elem(grad, i, g_dt),
                    fire_load_elem(first, i, m_dt),
                    fire_load_elem(second, i, v_dt),
                    decay, first_weight, second_weight, bias2, epsilon, negative_step_size,
                    grad_scale, op, om, ov
                );
                fire_store_elem(param, i, p_dt, op);
                fire_store_elem(first, i, m_dt, om);
                fire_store_elem(second, i, v_dt, ov);
            }
        }
        return;
    }

    #pragma unroll
    for (unsigned long long j = 0ULL; j < 8ULL; ++j) {
        unsigned long long i =
            start + (unsigned long long)threadIdx.x + j * (unsigned long long)blockDim.x;
        if (i < n) {
            float op, om, ov;
            fire_adamw_elem(
                fire_load_elem(param, i, p_dt),
                fire_load_elem(grad, i, g_dt),
                fire_load_elem(first, i, m_dt),
                fire_load_elem(second, i, v_dt),
                decay, first_weight, second_weight, bias2, epsilon, negative_step_size,
                grad_scale, op, om, ov
            );
            fire_store_elem(param, i, p_dt, op);
            fire_store_elem(first, i, m_dt, om);
            fire_store_elem(second, i, v_dt, ov);
        }
    }
}
"#
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adamw_vec_kernels_declare_vector_paths_without_includes() {
        for (entry, src) in [
            ("fire_cuda_adamw_f32_step", CUDA_NANOCHAT_ADAMW_F32_SRC),
            (
                "fire_cuda_adamw_f32_multi_step",
                CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC,
            ),
        ] {
            assert!(!entry.contains("fused"));
            assert!(!src.contains("#include"));
            assert!(src.contains(&format!(r#"extern "C" __global__ void {entry}("#)));
            assert!(src.contains("fire_adamw_elem("));
            assert!(src.contains("fire_unpack8_16("));
            assert!(src.contains("fire_pack8_16("));
            assert!(src.contains("float4"));
            assert!(src.contains("uint4"));
            assert!(src.contains("& 15ULL"));
        }
        assert!(CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC.contains("* 8ULL"));
    }
}
