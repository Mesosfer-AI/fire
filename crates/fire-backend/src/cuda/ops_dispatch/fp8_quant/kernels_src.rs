//! Raw NVRTC CUDA C++ source for on-device FP8 dynamic tensorwise quantization kernels.

use crate::cuda::kernels::cuda_dtype_header_str;

/// Standalone NVRTC CUDA C++ source for on-device FP8 dynamic tensorwise quantization
/// (`fire_cuda_fp8_amax`, `fire_cuda_fp8_amax_pair`, `fire_cuda_fp8_quant_cast`,
/// `fire_cuda_fp8_quant_dual`) with zero `#include` directives.
pub const CUDA_FP8_QUANT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ unsigned int fire_fp8_umax(unsigned int a, unsigned int b) {
    return (a > b) ? a : b;
}

__device__ __forceinline__ unsigned int fire_fp8_abs_bits(float v) {
    unsigned int u = __float_as_uint(v) & 0x7FFFFFFFu;
    if (u > 0x7F800000u) {
        u = 0x7FC00000u;
    }
    return u;
}

__device__ __forceinline__ unsigned int fire_fp8_abs_u16_pair(unsigned int pair, int in_dt) {
    unsigned short lo = (unsigned short)(pair & 0xFFFFu);
    unsigned short hi = (unsigned short)(pair >> 16u);
    float f0 = (in_dt == 1) ? fire_f16_to_f32(lo) : fire_bf16_to_f32(lo);
    float f1 = (in_dt == 1) ? fire_f16_to_f32(hi) : fire_bf16_to_f32(hi);
    return fire_fp8_umax(fire_fp8_abs_bits(f0), fire_fp8_abs_bits(f1));
}

__device__ __forceinline__ unsigned char fire_fp8_quant_elem(
    float v,
    float scale,
    float fp8_max,
    int out_dt
) {
    float vs = v * scale;
    float q = (isnan(v) || isnan(vs)) ? vs : fminf(fmaxf(vs, -fp8_max), fp8_max);
    return (out_dt == 3) ? fire_f32_to_f8e4m3fn(q) : fire_f32_to_f8e5m2(q);
}

__device__ __forceinline__ unsigned short fire_fp8_cvt_pair(float lo, float hi, int out_dt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short out;
    if (out_dt == 3) {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    } else {
        asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    }
    return out;
#else
    float fp8_max = (out_dt == 3) ? 448.0f : 57344.0f;
    unsigned short b0 = (unsigned short)fire_fp8_quant_elem(lo, 1.0f, fp8_max, out_dt);
    unsigned short b1 = (unsigned short)fire_fp8_quant_elem(hi, 1.0f, fp8_max, out_dt);
    return (unsigned short)(b0 | (b1 << 8u));
#endif
}

__device__ __forceinline__ unsigned int fire_fp8_quant_f32_quad(
    float4 v,
    float scale,
    float fp8_max,
    int out_dt
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void)fp8_max;
    unsigned int lo16 = (unsigned int)fire_fp8_cvt_pair(v.x * scale, v.y * scale, out_dt);
    unsigned int hi16 = (unsigned int)fire_fp8_cvt_pair(v.z * scale, v.w * scale, out_dt);
    return lo16 | (hi16 << 16u);
#else
    unsigned int b0 = (unsigned int)fire_fp8_quant_elem(v.x, scale, fp8_max, out_dt);
    unsigned int b1 = (unsigned int)fire_fp8_quant_elem(v.y, scale, fp8_max, out_dt);
    unsigned int b2 = (unsigned int)fire_fp8_quant_elem(v.z, scale, fp8_max, out_dt);
    unsigned int b3 = (unsigned int)fire_fp8_quant_elem(v.w, scale, fp8_max, out_dt);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
#endif
}

__device__ __forceinline__ unsigned int fire_fp8_quant_u16_quad(
    unsigned int p0,
    unsigned int p1,
    float scale,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    unsigned short h0 = (unsigned short)(p0 & 0xFFFFu);
    unsigned short h1 = (unsigned short)(p0 >> 16u);
    unsigned short h2 = (unsigned short)(p1 & 0xFFFFu);
    unsigned short h3 = (unsigned short)(p1 >> 16u);
    float f0 = (in_dt == 1) ? fire_f16_to_f32(h0) : fire_bf16_to_f32(h0);
    float f1 = (in_dt == 1) ? fire_f16_to_f32(h1) : fire_bf16_to_f32(h1);
    float f2 = (in_dt == 1) ? fire_f16_to_f32(h2) : fire_bf16_to_f32(h2);
    float f3 = (in_dt == 1) ? fire_f16_to_f32(h3) : fire_bf16_to_f32(h3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void)fp8_max;
    unsigned int lo16 = (unsigned int)fire_fp8_cvt_pair(f0 * scale, f1 * scale, out_dt);
    unsigned int hi16 = (unsigned int)fire_fp8_cvt_pair(f2 * scale, f3 * scale, out_dt);
    return lo16 | (hi16 << 16u);
#else
    unsigned int b0 = (unsigned int)fire_fp8_quant_elem(f0, scale, fp8_max, out_dt);
    unsigned int b1 = (unsigned int)fire_fp8_quant_elem(f1, scale, fp8_max, out_dt);
    unsigned int b2 = (unsigned int)fire_fp8_quant_elem(f2, scale, fp8_max, out_dt);
    unsigned int b3 = (unsigned int)fire_fp8_quant_elem(f3, scale, fp8_max, out_dt);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
#endif
}

__device__ __forceinline__ void fire_fp8_amax_reduce_block(
    const unsigned char* __restrict__ x,
    unsigned int* __restrict__ amax_out,
    unsigned long long x_off,
    unsigned long long n,
    int in_dt,
    unsigned int blk_idx,
    unsigned int grid_cnt,
    unsigned int* sm
) {
    if (n == 0ULL) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned long long gid =
        (unsigned long long)blk_idx * (unsigned long long)blockDim.x + (unsigned long long)tid;
    unsigned long long stride =
        (unsigned long long)grid_cnt * (unsigned long long)blockDim.x;
    unsigned int local_max = 0u;

    if (in_dt == 0) {
        const unsigned char* base = x + x_off * 4ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL) {
            unsigned long long n_vec = n >> 2ULL;
            const float4* xv = (const float4*)base;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                float4 v = xv[i];
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.x));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.y));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.z));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.w));
            }
            unsigned long long tail = n_vec << 2ULL;
            const float* xf = (const float*)base;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(xf[i]));
            }
        } else {
            const float* xf = (const float*)base;
            for (unsigned long long i = gid; i < n; i += stride) {
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(xf[i]));
            }
        }
    } else {
        const unsigned char* base = x + x_off * 2ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL) {
            unsigned long long n_vec = n >> 3ULL;
            const uint4* xv = (const uint4*)base;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                uint4 v = xv[i];
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.x, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.y, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.z, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.w, in_dt));
            }
            unsigned long long tail = n_vec << 3ULL;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(fv));
            }
        } else {
            for (unsigned long long i = gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(fv));
            }
        }
    }

    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned int other = __shfl_down_sync(0xffffffffu, local_max, off);
        local_max = fire_fp8_umax(local_max, other);
    }
    if (lane == 0u) {
        sm[wid] = local_max;
    }
    __syncthreads();

    if (wid == 0u) {
        unsigned int blk = (lane < 8u) ? sm[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            unsigned int other = __shfl_down_sync(0xffffffffu, blk, off);
            blk = fire_fp8_umax(blk, other);
        }
        if (tid == 0u) {
            atomicMax(amax_out, blk);
        }
    }
}

extern "C" __global__ void fire_cuda_fp8_amax(
    const unsigned char* __restrict__ x,
    unsigned int* __restrict__ amax_bits,
    unsigned long long x_off,
    unsigned long long n,
    int in_dt
) {
    __shared__ unsigned int sm[8];
    fire_fp8_amax_reduce_block(x, amax_bits, x_off, n, in_dt, blockIdx.x, gridDim.x, sm);
}

extern "C" __global__ void fire_cuda_fp8_amax_pair(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned int* __restrict__ amax_pair,
    unsigned long long a_off,
    unsigned long long n_a,
    int a_dt,
    unsigned long long b_off,
    unsigned long long n_b,
    int b_dt,
    unsigned int grid_a
) {
    __shared__ unsigned int sm[8];
    if (blockIdx.x < grid_a) {
        fire_fp8_amax_reduce_block(
            a, &amax_pair[0], a_off, n_a, a_dt, blockIdx.x, grid_a, sm
        );
    } else {
        unsigned int blk_b = blockIdx.x - grid_a;
        unsigned int grid_b = gridDim.x - grid_a;
        fire_fp8_amax_reduce_block(
            b, &amax_pair[1], b_off, n_b, b_dt, blk_b, grid_b, sm
        );
    }
}

extern "C" __global__ void fire_cuda_fp8_quant_cast(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ out,
    float* __restrict__ inv_scale_out,
    unsigned long long x_off,
    unsigned long long n,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    __shared__ float s_scale;
    if (threadIdx.x == 0u) {
        double amax = (double)__uint_as_float(*amax_bits);
        double clamped = isnan(amax) ? amax : (amax > 1e-12 ? amax : 1e-12);
        double scale_d = (double)fp8_max / clamped;
        s_scale = (float)scale_d;
        if (blockIdx.x == 0u) {
            inv_scale_out[0] = (float)(1.0 / scale_d);
        }
    }
    __syncthreads();
    float scale = s_scale;

    unsigned long long gid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    if (in_dt == 0) {
        const unsigned char* base = x + x_off * 4ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL &&
            (((unsigned long long)out) & 3ULL) == 0ULL) {
            unsigned long long n_vec = n >> 2ULL;
            const float4* xv = (const float4*)base;
            unsigned int* ov = (unsigned int*)out;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                ov[i] = fire_fp8_quant_f32_quad(xv[i], scale, fp8_max, out_dt);
            }
            unsigned long long tail = n_vec << 2ULL;
            const float* xf = (const float*)base;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                out[i] = fire_fp8_quant_elem(xf[i], scale, fp8_max, out_dt);
            }
        } else {
            const float* xf = (const float*)base;
            for (unsigned long long i = gid; i < n; i += stride) {
                out[i] = fire_fp8_quant_elem(xf[i], scale, fp8_max, out_dt);
            }
        }
    } else {
        const unsigned char* base = x + x_off * 2ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL &&
            (((unsigned long long)out) & 7ULL) == 0ULL) {
            unsigned long long n_vec = n >> 3ULL;
            const uint4* xv = (const uint4*)base;
            uint2* ov = (uint2*)out;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                uint4 v = xv[i];
                uint2 q8;
                q8.x = fire_fp8_quant_u16_quad(v.x, v.y, scale, fp8_max, in_dt, out_dt);
                q8.y = fire_fp8_quant_u16_quad(v.z, v.w, scale, fp8_max, in_dt, out_dt);
                ov[i] = q8;
            }
            unsigned long long tail = n_vec << 3ULL;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                out[i] = fire_fp8_quant_elem(fv, scale, fp8_max, out_dt);
            }
        } else {
            for (unsigned long long i = gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                out[i] = fire_fp8_quant_elem(fv, scale, fp8_max, out_dt);
            }
        }
    }
}

extern "C" __global__ void fire_cuda_fp8_quant_dual(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_qt,
    float* __restrict__ inv_scale_out,
    unsigned long long x_off,
    unsigned long long rows,
    unsigned long long cols,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    __shared__ union {
        unsigned int u32[16][64];
        unsigned char bytes[64 * 65];
    } smem;
    __shared__ float s_scale;

    if (threadIdx.x == 0u && threadIdx.y == 0u) {
        double amax = (double)__uint_as_float(*amax_bits);
        double clamped = isnan(amax) ? amax : (amax > 1e-12 ? amax : 1e-12);
        double scale_d = (double)fp8_max / clamped;
        s_scale = (float)scale_d;
        if (blockIdx.x == 0u && blockIdx.y == 0u) {
            inv_scale_out[0] = (float)(1.0 / scale_d);
        }
    }
    __syncthreads();
    float scale = s_scale;

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned long long col_base = (unsigned long long)blockIdx.x * 64ULL;
    unsigned long long y_step = (unsigned long long)gridDim.y * 64ULL;

    bool base_aligned =
        ((rows & 3ULL) == 0ULL) &&
        ((cols & 3ULL) == 0ULL) &&
        (out_q == 0 || ((((unsigned long long)out_q) & 3ULL) == 0ULL)) &&
        ((((unsigned long long)out_qt) & 3ULL) == 0ULL) &&
        ((in_dt == 0)
            ? ((((unsigned long long)(x + x_off * 4ULL)) & 15ULL) == 0ULL)
            : ((((unsigned long long)(x + x_off * 2ULL)) & 7ULL) == 0ULL));

    for (unsigned long long row_base = (unsigned long long)blockIdx.y * 64ULL;
         row_base < rows;
         row_base += y_step) {
        bool aligned_fast =
            base_aligned && (row_base + 64ULL <= rows) && (col_base + 64ULL <= cols);
        if (aligned_fast) {
            unsigned int q0, q1, q2, q3;
            unsigned long long r0 = row_base + (unsigned long long)(ty * 4u);
            unsigned long long c0 = col_base + (unsigned long long)(tx * 4u);
            if (in_dt == 0) {
                const unsigned char* base = x + x_off * 4ULL;
                float4 v0 = *(const float4*)(base + ((r0 + 0ULL) * cols + c0) * 4ULL);
                float4 v1 = *(const float4*)(base + ((r0 + 1ULL) * cols + c0) * 4ULL);
                float4 v2 = *(const float4*)(base + ((r0 + 2ULL) * cols + c0) * 4ULL);
                float4 v3 = *(const float4*)(base + ((r0 + 3ULL) * cols + c0) * 4ULL);
                q0 = fire_fp8_quant_f32_quad(v0, scale, fp8_max, out_dt);
                q1 = fire_fp8_quant_f32_quad(v1, scale, fp8_max, out_dt);
                q2 = fire_fp8_quant_f32_quad(v2, scale, fp8_max, out_dt);
                q3 = fire_fp8_quant_f32_quad(v3, scale, fp8_max, out_dt);
            } else {
                const unsigned char* base = x + x_off * 2ULL;
                uint2 v0 = *(const uint2*)(base + ((r0 + 0ULL) * cols + c0) * 2ULL);
                uint2 v1 = *(const uint2*)(base + ((r0 + 1ULL) * cols + c0) * 2ULL);
                uint2 v2 = *(const uint2*)(base + ((r0 + 2ULL) * cols + c0) * 2ULL);
                uint2 v3 = *(const uint2*)(base + ((r0 + 3ULL) * cols + c0) * 2ULL);
                q0 = fire_fp8_quant_u16_quad(v0.x, v0.y, scale, fp8_max, in_dt, out_dt);
                q1 = fire_fp8_quant_u16_quad(v1.x, v1.y, scale, fp8_max, in_dt, out_dt);
                q2 = fire_fp8_quant_u16_quad(v2.x, v2.y, scale, fp8_max, in_dt, out_dt);
                q3 = fire_fp8_quant_u16_quad(v3.x, v3.y, scale, fp8_max, in_dt, out_dt);
            }
            if (out_q != 0) {
                *(unsigned int*)(out_q + (r0 + 0ULL) * cols + c0) = q0;
                *(unsigned int*)(out_q + (r0 + 1ULL) * cols + c0) = q1;
                *(unsigned int*)(out_q + (r0 + 2ULL) * cols + c0) = q2;
                *(unsigned int*)(out_q + (r0 + 3ULL) * cols + c0) = q3;
            }
            unsigned int t0 = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8u) |
                ((q2 & 0xFFu) << 16u) | ((q3 & 0xFFu) << 24u);
            unsigned int t1 = ((q0 >> 8u) & 0xFFu) | (((q1 >> 8u) & 0xFFu) << 8u) |
                (((q2 >> 8u) & 0xFFu) << 16u) | (((q3 >> 8u) & 0xFFu) << 24u);
            unsigned int t2 = ((q0 >> 16u) & 0xFFu) | (((q1 >> 16u) & 0xFFu) << 8u) |
                (((q2 >> 16u) & 0xFFu) << 16u) | (((q3 >> 16u) & 0xFFu) << 24u);
            unsigned int t3 = ((q0 >> 24u) & 0xFFu) | (((q1 >> 24u) & 0xFFu) << 8u) |
                (((q2 >> 24u) & 0xFFu) << 16u) | (((q3 >> 24u) & 0xFFu) << 24u);
            unsigned int swz_s = ((ty & 1u) << 4u) ^ (ty & 15u);
            smem.u32[ty][(0u * 16u + tx) ^ swz_s] = t0;
            smem.u32[ty][(1u * 16u + tx) ^ swz_s] = t1;
            smem.u32[ty][(2u * 16u + tx) ^ swz_s] = t2;
            smem.u32[ty][(3u * 16u + tx) ^ swz_s] = t3;
            __syncthreads();

            unsigned int swz_l = ((tx & 1u) << 4u) ^ (tx & 15u);
            unsigned long long out_r0 = col_base + (unsigned long long)(ty * 4u);
            unsigned long long out_c0 = row_base + (unsigned long long)(tx * 4u);
            *(unsigned int*)(out_qt + (out_r0 + 0ULL) * rows + out_c0) =
                smem.u32[tx][(0u * 16u + ty) ^ swz_l];
            *(unsigned int*)(out_qt + (out_r0 + 1ULL) * rows + out_c0) =
                smem.u32[tx][(1u * 16u + ty) ^ swz_l];
            *(unsigned int*)(out_qt + (out_r0 + 2ULL) * rows + out_c0) =
                smem.u32[tx][(2u * 16u + ty) ^ swz_l];
            *(unsigned int*)(out_qt + (out_r0 + 3ULL) * rows + out_c0) =
                smem.u32[tx][(3u * 16u + ty) ^ swz_l];
        } else {
            unsigned char* btile = smem.bytes;
            #pragma unroll
            for (unsigned int kr = 0u; kr < 4u; ++kr) {
                unsigned int r_local = ty * 4u + kr;
                unsigned long long in_row = row_base + (unsigned long long)r_local;
                #pragma unroll
                for (unsigned int kc = 0u; kc < 4u; ++kc) {
                    unsigned int c_local = tx * 4u + kc;
                    unsigned long long in_col = col_base + (unsigned long long)c_local;
                    if (in_row < rows && in_col < cols) {
                        float v = fire_load_elem(x, x_off + in_row * cols + in_col, in_dt);
                        unsigned char qv = fire_fp8_quant_elem(v, scale, fp8_max, out_dt);
                        if (out_q != 0) {
                            out_q[in_row * cols + in_col] = qv;
                        }
                        btile[r_local * 65u + c_local] = qv;
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (unsigned int kr = 0u; kr < 4u; ++kr) {
                unsigned int out_r_local = ty * 4u + kr;
                unsigned long long out_row = col_base + (unsigned long long)out_r_local;
                #pragma unroll
                for (unsigned int kc = 0u; kc < 4u; ++kc) {
                    unsigned int out_c_local = tx * 4u + kc;
                    unsigned long long out_col = row_base + (unsigned long long)out_c_local;
                    if (out_row < cols && out_col < rows) {
                        out_qt[out_row * rows + out_col] = btile[out_c_local * 65u + out_r_local];
                    }
                }
            }
        }
        if (row_base + y_step < rows) {
            __syncthreads();
        }
    }
}
"#
);
