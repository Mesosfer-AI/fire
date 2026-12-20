//! On-device CUDA dynamic FP8 tensorwise quantization kernels (`fire_cuda_fp8_amax`,
//! `fire_cuda_fp8_amax_pair`, `fire_cuda_fp8_quant_cast`, `fire_cuda_fp8_quant_dual`)
//! with zero D2H host syncs.

use std::borrow::Cow;
use std::sync::Arc;

use fire_types::{DType, FireError, FireResult};

use super::{
    arg_ptr, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda, BLOCK_1D, MAX_GRID_X,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CudaContext, FP8_AMAX_RING_SLOTS};
use crate::TensorView;

const FP8_AMAX_MAX_BLOCKS: usize = 1024;
const _: () = assert!(BLOCK_1D == 256);
const FP8_AMAX_SLOT_BYTES: usize = 2 * std::mem::size_of::<u32>();
const FP8_AMAX_RING_BYTES: usize = FP8_AMAX_RING_SLOTS * FP8_AMAX_SLOT_BYTES;
const FP8_EPS: f64 = 1e-12;
const FP8_E4M3_MAX: f64 = 448.0;
const FP8_E5M2_MAX: f64 = 57344.0;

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

fn validate_fp8_in_dtype(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype must be F32, F16, or BF16, got {other}"
        ))),
    }
}

fn validate_fp8_out_dtype(fp8_dtype: DType, op: &str) -> FireResult<(i32, f64)> {
    match fp8_dtype {
        DType::F8E4M3Fn => Ok((3, FP8_E4M3_MAX)),
        DType::F8E5M2 => Ok((4, FP8_E5M2_MAX)),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: target fp8_dtype must be F8E4M3Fn or F8E5M2, got {other}"
        ))),
    }
}

#[inline]
fn fp8_vec_elems(dtype: DType) -> usize {
    if dtype == DType::F32 {
        4
    } else {
        8
    }
}

fn fp8_amax_grid_x(n: usize, dtype: DType, op: &str) -> FireResult<u32> {
    if n == 0 {
        return Ok(0);
    }
    let n_vec = n.div_ceil(fp8_vec_elems(dtype));
    checked_u32(
        n_vec
            .div_ceil(BLOCK_1D as usize)
            .clamp(1, FP8_AMAX_MAX_BLOCKS),
        op,
        "grid_amax_x",
    )
}

#[allow(clippy::too_many_arguments)]
fn mock_fp8_quantize_fill(
    x_buf: &CudaBuffer,
    x_off: usize,
    in_dtype: DType,
    fp8_dtype: DType,
    fp8_max: f32,
    n: usize,
    out_q: Option<&mut CudaBuffer>,
    out_qt: Option<(&mut CudaBuffer, usize, usize)>,
    inv_scale_buf: &mut CudaBuffer,
) -> FireResult<()> {
    let x_raw = x_buf.read_to_host_bytes()?;
    let mut amax_bits = 0u32;
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let v = crate::cpu::read_float_at(&x_raw, in_dtype, x_off + i)?;
        let mut u = v.to_bits() & 0x7FFF_FFFF;
        if u > 0x7F80_0000 {
            u = 0x7FC0_0000;
        }
        if u > amax_bits {
            amax_bits = u;
        }
        vals.push(v);
    }
    let amax = f64::from(f32::from_bits(amax_bits));
    let clamped = if amax.is_nan() {
        amax
    } else {
        amax.max(FP8_EPS)
    };
    let scale_d = f64::from(fp8_max) / clamped;
    let scale = scale_d as f32;
    let inv_scale = (1.0_f64 / scale_d) as f32;

    let quant = |v: f32| -> u8 {
        let vs = v * scale;
        let q = if v.is_nan() || vs.is_nan() {
            vs
        } else {
            vs.clamp(-fp8_max, fp8_max)
        };
        match fp8_dtype {
            DType::F8E4M3Fn => DType::f32_to_f8e4m3fn_bits(q),
            DType::F8E5M2 => DType::f32_to_f8e5m2_bits(q),
            _ => unreachable!("validated fp8_dtype"),
        }
    };

    let q_bytes: Vec<u8> = vals.into_iter().map(quant).collect();
    if let Some(q_buf) = out_q {
        q_buf.write_from_host_bytes(&q_bytes)?;
    }
    if let Some((qt_buf, rows, cols)) = out_qt {
        let mut t = vec![0u8; n];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = q_bytes[r * cols + c];
            }
        }
        qt_buf.write_from_host_bytes(&t)?;
    }
    inv_scale_buf.write_from_host_bytes(&inv_scale.to_le_bytes())
}

enum Fp8AmaxBacking {
    Owned(CudaBuffer),
    Ring(Arc<CudaBuffer>),
}

impl Fp8AmaxBacking {
    #[inline]
    fn base_ptr(&self) -> u64 {
        match self {
            Self::Owned(buf) => buf.device_ptr(),
            Self::Ring(buf) => buf.device_ptr(),
        }
    }
}

struct Fp8AmaxLease {
    ptr: u64,
    _backing: Fp8AmaxBacking,
}

impl CudaContext {
    fn fp8_quant_arch_opt(&self) -> Option<Cow<'static, str>> {
        let cc = self.compute_capability();
        if cc < (8, 9) {
            return None;
        }
        Some(match cc {
            (8, 9) => Cow::Borrowed("--gpu-architecture=compute_89"),
            (9, 0) => Cow::Borrowed("--gpu-architecture=compute_90"),
            (10, 0) => Cow::Borrowed("--gpu-architecture=compute_100"),
            (12, 0) => Cow::Borrowed("--gpu-architecture=compute_120"),
            _ => Cow::Owned(self.nvrtc_compute_arch_flag((8, 9))),
        })
    }

    fn acquire_fp8_amax_slot(&self, bytes: usize) -> FireResult<Fp8AmaxLease> {
        let cur = crate::cuda::async_rt::current_cuda_stream(self.ordinal);
        if !cur.is_default()
            || cur.is_capturing()
            || is_mock_cuda(self)
            || bytes > FP8_AMAX_SLOT_BYTES
        {
            let backing = Fp8AmaxBacking::Owned(self.pool.alloc_zeroed(bytes)?);
            let ptr = backing.base_ptr();
            return Ok(Fp8AmaxLease {
                ptr,
                _backing: backing,
            });
        }

        // Fast path: grab the next 8-byte slot from the active zeroed ring epoch.
        let recycle_candidate: Option<Arc<CudaBuffer>> = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref buf) = ring.buf {
                if ring.next_slot < FP8_AMAX_RING_SLOTS {
                    let slot = ring.next_slot;
                    let backing = Fp8AmaxBacking::Ring(Arc::clone(buf));
                    ring.next_slot += 1;
                    let ptr = backing
                        .base_ptr()
                        .checked_add((slot * FP8_AMAX_SLOT_BYTES) as u64)
                        .ok_or_else(|| {
                            FireError::OutOfBounds("FP8 amax ring pointer overflow".into())
                        })?;
                    return Ok(Fp8AmaxLease {
                        ptr,
                        _backing: backing,
                    });
                }
            }
            // Epoch exhausted (1 in 256 calls). Only recycle the existing buffer in-place when
            // `strong_count == 1` (no concurrent caller still holds a slot from this epoch).
            if ring.buf.as_ref().is_some_and(|b| Arc::strong_count(b) == 1) {
                ring.next_slot = 0;
                ring.buf.take()
            } else {
                None
            }
        };

        // Zero or allocate the next 2 KiB epoch outside `fp8_amax_ring` lock so `handle.stream`
        // is never acquired while holding `fp8_amax_ring`.
        let fresh = if let Some(buf) = recycle_candidate {
            self.pool
                .memset_zero(buf.device_ptr(), FP8_AMAX_RING_BYTES)?;
            buf
        } else {
            Arc::new(self.pool.alloc_zeroed_unplanned(FP8_AMAX_RING_BYTES)?)
        };

        let (lease, extra) = {
            let mut ring = self.fp8_amax_ring.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref buf) = ring.buf {
                if ring.next_slot < FP8_AMAX_RING_SLOTS {
                    let slot = ring.next_slot;
                    let backing = Fp8AmaxBacking::Ring(Arc::clone(buf));
                    ring.next_slot += 1;
                    let ptr = backing
                        .base_ptr()
                        .checked_add((slot * FP8_AMAX_SLOT_BYTES) as u64)
                        .ok_or_else(|| {
                            FireError::OutOfBounds("FP8 amax ring pointer overflow".into())
                        })?;
                    (
                        Fp8AmaxLease {
                            ptr,
                            _backing: backing,
                        },
                        Some(fresh),
                    )
                } else {
                    let old = ring.buf.replace(Arc::clone(&fresh));
                    ring.next_slot = 1;
                    let backing = Fp8AmaxBacking::Ring(fresh);
                    let ptr = backing.base_ptr();
                    (
                        Fp8AmaxLease {
                            ptr,
                            _backing: backing,
                        },
                        old,
                    )
                }
            } else {
                ring.buf = Some(Arc::clone(&fresh));
                ring.next_slot = 1;
                let backing = Fp8AmaxBacking::Ring(fresh);
                let ptr = backing.base_ptr();
                (
                    Fp8AmaxLease {
                        ptr,
                        _backing: backing,
                    },
                    None,
                )
            }
        };
        drop(extra);
        Ok(lease)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_amax(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        x_off_sz: usize,
        n: usize,
        in_dtype: DType,
        mut in_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let grid_amax_x = fp8_amax_grid_x(n, in_dtype, op)?;
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut n_u64 = checked_u64(n, op, "n")?;
        let mut amax_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut in_dt),
        ];
        // SAFETY: `x_ptr` and `amax_ptr` belong to `self.pool` with validated capacities;
        // `amax_ptr` points to a 4-byte zero-initialized buffer; `amax_args` matches
        // `fire_cuda_fp8_amax`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_amax",
                CUDA_FP8_QUANT_SRC,
                &[],
                [grid_amax_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut amax_args,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_quant_cast(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        mut out_ptr: u64,
        mut inv_scale_ptr: u64,
        x_off_sz: usize,
        n: usize,
        in_dtype: DType,
        mut fp8_max: f32,
        mut in_dt: i32,
        mut out_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let n_vec = n.div_ceil(fp8_vec_elems(in_dtype));
        let grid_cast = grid_1d_strided(n_vec, op)?;
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut n_u64 = checked_u64(n, op, "n")?;
        let mut cast_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut inv_scale_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut fp8_max),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        let arch_opt = self.fp8_quant_arch_opt();
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_ref()];
            &arch_slice
        } else {
            &[]
        };
        // SAFETY: All device pointers belong to `self.pool` with validated capacities;
        // `cast_args` matches `fire_cuda_fp8_quant_cast` on the same FIFO stream.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_quant_cast",
                CUDA_FP8_QUANT_SRC,
                opts,
                grid_cast,
                [BLOCK_1D, 1, 1],
                0,
                &mut cast_args,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fp8_quant_dual(
        &self,
        mut x_ptr: u64,
        mut amax_ptr: u64,
        mut out_q_ptr: u64,
        mut out_qt_ptr: u64,
        mut inv_scale_ptr: u64,
        x_off_sz: usize,
        rows: usize,
        cols: usize,
        mut fp8_max: f32,
        mut in_dt: i32,
        mut out_dt: i32,
        op: &str,
    ) -> FireResult<()> {
        let mut x_off = checked_u64(x_off_sz, op, "x_off")?;
        let mut rows_u64 = checked_u64(rows, op, "rows")?;
        let mut cols_u64 = checked_u64(cols, op, "cols")?;
        let grid_x = checked_u32(cols.div_ceil(64).max(1), op, "grid_x")?;
        let grid_y = checked_u32(rows.div_ceil(64).clamp(1, MAX_GRID_X), op, "grid_y")?;
        let mut dual_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut out_q_ptr),
            arg_ptr(&mut out_qt_ptr),
            arg_ptr(&mut inv_scale_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut cols_u64),
            arg_ptr(&mut fp8_max),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        let arch_opt = self.fp8_quant_arch_opt();
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_ref()];
            &arch_slice
        } else {
            &[]
        };
        // SAFETY: All non-null device pointers belong to `self.pool` with validated capacities;
        // `out_q_ptr` may be 0 for transpose-only mode; `dual_args` matches
        // `fire_cuda_fp8_quant_dual` on the same FIFO stream.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_quant_dual",
                CUDA_FP8_QUANT_SRC,
                opts,
                [grid_x, grid_y, 1],
                [16, 16, 1],
                0,
                &mut dual_args,
            )?;
        }
        Ok(())
    }

    fn alloc_fp8_quant_outputs(
        &self,
        n: usize,
        need_t: bool,
        empty_inv_bytes: &[u8; 4],
    ) -> FireResult<(CudaBuffer, Option<CudaBuffer>, CudaBuffer)> {
        if n == 0 {
            let qt = if need_t {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            Ok((
                self.pool.alloc_zeroed(0)?,
                qt,
                self.pool.alloc_from_bytes(empty_inv_bytes)?,
            ))
        } else {
            let qt = if need_t {
                Some(self.pool.alloc_uninit(n)?)
            } else {
                None
            };
            Ok((
                self.pool.alloc_uninit(n)?,
                qt,
                self.pool.alloc_uninit(std::mem::size_of::<f32>())?,
            ))
        }
    }

    /// Dynamically quantizes an `F32`/`F16`/`BF16` CUDA tensor into `F8E4M3Fn` or `F8E5M2`
    /// entirely on-device with zero D2H host syncs, returning `(fp8_out, inv_scale_f32_buf)`.
    ///
    /// When `transpose` is `true`, requires a 2D `[M, N]` input and writes contiguous `[N, M]`
    /// quantized FP8 bytes via the vectorized `64x64` shared-memory transpose kernel.
    pub fn run_fp8_quantize(
        &self,
        x: TensorView<'_>,
        fp8_dtype: DType,
        transpose: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fp8_quantize";
        let in_dt = validate_fp8_in_dtype(x.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if transpose && x.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose requires 2D input [M, N], got {}",
                x.shape
            )));
        }

        let n = x.shape.checked_numel()?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let fp8_max = fp8_max_f64 as f32;

        if n == 0 {
            let inv_scale = (FP8_EPS / fp8_max_f64) as f32;
            let out_buf = self.pool.alloc_zeroed(0)?;
            let inv_scale_buf = self.pool.alloc_from_bytes(&inv_scale.to_le_bytes())?;
            return Ok((out_buf, inv_scale_buf));
        }

        let amax_lease = self.acquire_fp8_amax_slot(std::mem::size_of::<u32>())?;
        let amax_ptr = amax_lease.ptr;
        let mut inv_scale_buf = self.pool.alloc_uninit(std::mem::size_of::<f32>())?;
        let mut out_buf = self.pool.alloc_uninit(n)?;

        self.launch_fp8_amax(
            x_ref.device_ptr(),
            amax_ptr,
            x_off_sz,
            n,
            x.dtype,
            in_dt,
            OP,
        )?;

        if transpose {
            let rows = x.shape.dims()[0];
            let cols = x.shape.dims()[1];
            self.launch_fp8_quant_dual(
                x_ref.device_ptr(),
                amax_ptr,
                0u64,
                out_buf.device_ptr(),
                inv_scale_buf.device_ptr(),
                x_off_sz,
                rows,
                cols,
                fp8_max,
                in_dt,
                out_dt,
                OP,
            )?;
        } else {
            self.launch_fp8_quant_cast(
                x_ref.device_ptr(),
                amax_ptr,
                out_buf.device_ptr(),
                inv_scale_buf.device_ptr(),
                x_off_sz,
                n,
                x.dtype,
                fp8_max,
                in_dt,
                out_dt,
                OP,
            )?;
        }
        drop(amax_lease);

        if is_mock_cuda(self)
            && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
        {
            if transpose {
                mock_fp8_quantize_fill(
                    x_ref.as_buf(),
                    x_off_sz,
                    x.dtype,
                    fp8_dtype,
                    fp8_max,
                    n,
                    None,
                    Some((&mut out_buf, x.shape.dims()[0], x.shape.dims()[1])),
                    &mut inv_scale_buf,
                )?;
            } else {
                mock_fp8_quantize_fill(
                    x_ref.as_buf(),
                    x_off_sz,
                    x.dtype,
                    fp8_dtype,
                    fp8_max,
                    n,
                    Some(&mut out_buf),
                    None,
                    &mut inv_scale_buf,
                )?;
            }
        }

        Ok((out_buf, inv_scale_buf))
    }

    /// Dynamically quantizes a 2D `[rows, cols]` CUDA tensor into both row-major `[rows, cols]`
    /// and transposed row-major `[cols, rows]` FP8 buffers using 1 amax pass and 1 dual pass.
    /// Returns `(q_row_major, q_transposed_row_major, inv_scale_f32)`.
    pub fn run_fp8_quantize_dual(
        &self,
        x: TensorView<'_>,
        fp8_dtype: DType,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fp8_quantize_dual";
        let in_dt = validate_fp8_in_dtype(x.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if x.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: dual quantize requires 2D input [M, N], got {}",
                x.shape
            )));
        }

        let n = x.shape.checked_numel()?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let fp8_max = fp8_max_f64 as f32;

        if n == 0 {
            let inv_scale = (FP8_EPS / fp8_max_f64) as f32;
            let out_q = self.pool.alloc_zeroed(0)?;
            let out_qt = self.pool.alloc_zeroed(0)?;
            let inv_scale_buf = self.pool.alloc_from_bytes(&inv_scale.to_le_bytes())?;
            return Ok((out_q, out_qt, inv_scale_buf));
        }

        let rows = x.shape.dims()[0];
        let cols = x.shape.dims()[1];
        let amax_lease = self.acquire_fp8_amax_slot(std::mem::size_of::<u32>())?;
        let amax_ptr = amax_lease.ptr;
        let mut inv_scale_buf = self.pool.alloc_uninit(std::mem::size_of::<f32>())?;
        let mut out_q = self.pool.alloc_uninit(n)?;
        let mut out_qt = self.pool.alloc_uninit(n)?;

        self.launch_fp8_amax(
            x_ref.device_ptr(),
            amax_ptr,
            x_off_sz,
            n,
            x.dtype,
            in_dt,
            OP,
        )?;
        self.launch_fp8_quant_dual(
            x_ref.device_ptr(),
            amax_ptr,
            out_q.device_ptr(),
            out_qt.device_ptr(),
            inv_scale_buf.device_ptr(),
            x_off_sz,
            rows,
            cols,
            fp8_max,
            in_dt,
            out_dt,
            OP,
        )?;
        drop(amax_lease);

        if is_mock_cuda(self)
            && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
        {
            mock_fp8_quantize_fill(
                x_ref.as_buf(),
                x_off_sz,
                x.dtype,
                fp8_dtype,
                fp8_max,
                n,
                Some(&mut out_q),
                Some((&mut out_qt, rows, cols)),
                &mut inv_scale_buf,
            )?;
        }

        Ok((out_q, out_qt, inv_scale_buf))
    }

    /// Dynamically quantizes `a` and `b` on this CUDA device into `fp8_dtype` using 1 shared
    /// 8-byte zeroed amax buffer and 1 `fire_cuda_fp8_amax_pair` launch.
    /// Returns `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
    #[allow(clippy::type_complexity)]
    pub fn run_fp8_quantize_pair(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        fp8_dtype: DType,
        need_a_t: bool,
        need_b_t: bool,
    ) -> FireResult<(
        CudaBuffer,
        Option<CudaBuffer>,
        CudaBuffer,
        CudaBuffer,
        Option<CudaBuffer>,
        CudaBuffer,
    )> {
        const OP: &str = "CudaContext::run_fp8_quantize_pair";
        let mut a_dt = validate_fp8_in_dtype(a.dtype, OP)?;
        let mut b_dt = validate_fp8_in_dtype(b.dtype, OP)?;
        let (out_dt, fp8_max_f64) = validate_fp8_out_dtype(fp8_dtype, OP)?;
        if need_a_t && a.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose of 'a' requires 2D input [M, N], got {}",
                a.shape
            )));
        }
        if need_b_t && b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose of 'b' requires 2D input [M, N], got {}",
                b.shape
            )));
        }

        let n_a = a.shape.checked_numel()?;
        let n_b = b.shape.checked_numel()?;
        let (a_ref, a_off_sz) = self.ensure_contiguous_cuda_nc(a, OP, "a")?;
        let (b_ref, b_off_sz) = self.ensure_contiguous_cuda_nc(b, OP, "b")?;
        let fp8_max = fp8_max_f64 as f32;
        let empty_inv_bytes = ((FP8_EPS / fp8_max_f64) as f32).to_le_bytes();

        let (mut a_q, mut a_qt, mut a_inv) =
            self.alloc_fp8_quant_outputs(n_a, need_a_t, &empty_inv_bytes)?;
        let (mut b_q, mut b_qt, mut b_inv) =
            self.alloc_fp8_quant_outputs(n_b, need_b_t, &empty_inv_bytes)?;

        if n_a > 0 || n_b > 0 {
            let amax_lease = self.acquire_fp8_amax_slot(2 * std::mem::size_of::<u32>())?;
            let mut grid_a = fp8_amax_grid_x(n_a, a.dtype, OP)?;
            let grid_b = fp8_amax_grid_x(n_b, b.dtype, OP)?;
            let total_grid = grid_a
                .checked_add(grid_b)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: amax grid overflow")))?;

            let mut a_ptr = a_ref.device_ptr();
            let mut b_ptr = b_ref.device_ptr();
            let mut amax_pair_ptr = amax_lease.ptr;
            let amax_b_ptr = amax_pair_ptr.checked_add(4).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: amax_pair pointer overflow"))
            })?;
            let mut a_off = checked_u64(a_off_sz, OP, "a_off")?;
            let mut n_a_u64 = checked_u64(n_a, OP, "n_a")?;
            let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
            let mut n_b_u64 = checked_u64(n_b, OP, "n_b")?;

            let mut amax_args = [
                arg_ptr(&mut a_ptr),
                arg_ptr(&mut b_ptr),
                arg_ptr(&mut amax_pair_ptr),
                arg_ptr(&mut a_off),
                arg_ptr(&mut n_a_u64),
                arg_ptr(&mut a_dt),
                arg_ptr(&mut b_off),
                arg_ptr(&mut n_b_u64),
                arg_ptr(&mut b_dt),
                arg_ptr(&mut grid_a),
            ];
            // SAFETY: `a_ptr`, `b_ptr`, and `amax_pair_ptr` belong to `self.pool`; `amax_pair` is
            // 8-byte zero-initialized; zero-length side receives 0 blocks and never dereferences
            // its pointer; `amax_args` matches `fire_cuda_fp8_amax_pair`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_fp8_amax_pair",
                    CUDA_FP8_QUANT_SRC,
                    &[],
                    [total_grid, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut amax_args,
                )?;
            }

            if n_a > 0 {
                if let Some(qt) = a_qt.as_ref() {
                    self.launch_fp8_quant_dual(
                        a_ptr,
                        amax_pair_ptr,
                        a_q.device_ptr(),
                        qt.device_ptr(),
                        a_inv.device_ptr(),
                        a_off_sz,
                        a.shape.dims()[0],
                        a.shape.dims()[1],
                        fp8_max,
                        a_dt,
                        out_dt,
                        OP,
                    )?;
                } else {
                    self.launch_fp8_quant_cast(
                        a_ptr,
                        amax_pair_ptr,
                        a_q.device_ptr(),
                        a_inv.device_ptr(),
                        a_off_sz,
                        n_a,
                        a.dtype,
                        fp8_max,
                        a_dt,
                        out_dt,
                        OP,
                    )?;
                }
            }

            if n_b > 0 {
                if let Some(qt) = b_qt.as_ref() {
                    self.launch_fp8_quant_dual(
                        b_ptr,
                        amax_b_ptr,
                        b_q.device_ptr(),
                        qt.device_ptr(),
                        b_inv.device_ptr(),
                        b_off_sz,
                        b.shape.dims()[0],
                        b.shape.dims()[1],
                        fp8_max,
                        b_dt,
                        out_dt,
                        OP,
                    )?;
                } else {
                    self.launch_fp8_quant_cast(
                        b_ptr,
                        amax_b_ptr,
                        b_q.device_ptr(),
                        b_inv.device_ptr(),
                        b_off_sz,
                        n_b,
                        b.dtype,
                        fp8_max,
                        b_dt,
                        out_dt,
                        OP,
                    )?;
                }
            }
            drop(amax_lease);

            if is_mock_cuda(self)
                && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
            {
                if n_a > 0 {
                    let a_qt_opt = a_qt
                        .as_mut()
                        .map(|buf| (buf, a.shape.dims()[0], a.shape.dims()[1]));
                    mock_fp8_quantize_fill(
                        a_ref.as_buf(),
                        a_off_sz,
                        a.dtype,
                        fp8_dtype,
                        fp8_max,
                        n_a,
                        Some(&mut a_q),
                        a_qt_opt,
                        &mut a_inv,
                    )?;
                }
                if n_b > 0 {
                    let b_qt_opt = b_qt
                        .as_mut()
                        .map(|buf| (buf, b.shape.dims()[0], b.shape.dims()[1]));
                    mock_fp8_quantize_fill(
                        b_ref.as_buf(),
                        b_off_sz,
                        b.dtype,
                        fp8_dtype,
                        fp8_max,
                        n_b,
                        Some(&mut b_q),
                        b_qt_opt,
                        &mut b_inv,
                    )?;
                }
            }
        }

        Ok((a_q, a_qt, a_inv, b_q, b_qt, b_inv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::new_mock_cuda_context;
    use crate::StorageBuffer;
    use fire_types::{Shape, Strides};

    fn encode_float_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
        match dtype {
            DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DType::F16 => vals
                .iter()
                .flat_map(|&v| DType::f32_to_f16_bits(v).to_le_bytes())
                .collect(),
            DType::BF16 => vals
                .iter()
                .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
                .collect(),
            other => panic!("unsupported test input dtype {other}"),
        }
    }

    fn make_pattern_vals(len: usize, offset: usize, seed: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(offset + len);
        for i in 0..offset {
            out.push((i as f32 + 1.0) * 100.0);
        }
        for i in 0..len {
            let x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.25 + seed;
            out.push(x);
        }
        out
    }

    fn read_f32_scalar(buf: &CudaBuffer) -> f32 {
        let raw = buf.read_to_host_bytes().expect("inv_scale d2h");
        assert_eq!(raw.len(), 4);
        f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
    }

    fn fp8_bits_is_nan(bits: u8, fp8_dtype: DType) -> bool {
        match fp8_dtype {
            DType::F8E4M3Fn => DType::f8e4m3fn_bits_to_f32(bits).is_nan(),
            DType::F8E5M2 => DType::f8e5m2_bits_to_f32(bits).is_nan(),
            other => panic!("unsupported fp8 dtype {other}"),
        }
    }

    #[test]
    fn fp8_quant_cuda_source_is_standalone_and_declares_entries() {
        assert!(!CUDA_FP8_QUANT_SRC.contains("#include"));
        assert!(!CUDA_FP8_QUANT_SRC.contains("fire_cuda_fp8_quant_cast_t"));
        assert!(CUDA_FP8_QUANT_SRC.contains("__shared__ float s_scale;"));
        assert!(CUDA_FP8_QUANT_SRC.contains("cvt.rn.satfinite.e4m3x2.f32"));
        assert!(CUDA_FP8_QUANT_SRC.contains("cvt.rn.satfinite.e5m2x2.f32"));
        for entry in [
            "fire_cuda_fp8_amax",
            "fire_cuda_fp8_amax_pair",
            "fire_cuda_fp8_quant_cast",
            "fire_cuda_fp8_quant_dual",
        ] {
            assert!(!entry.contains("fused"));
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                CUDA_FP8_QUANT_SRC.contains(&sig),
                "missing kernel signature {sig}"
            );
        }
    }

    #[test]
    fn fp8_dual_swizzle_is_bijective_transpose_with_zero_bank_conflicts() {
        let swz = |idx: usize| ((idx & 1) << 4) ^ (idx & 15);
        let mut smem = [[(usize::MAX, usize::MAX, usize::MAX); 64]; 16];

        // Verify store bijection and 0-way bank conflicts across all 8 warps.
        for (ty, row) in smem.iter_mut().enumerate() {
            let swz_s = swz(ty);
            for tx in 0..16 {
                for j in 0..4 {
                    let col = (j * 16 + tx) ^ swz_s;
                    assert!(col < 64);
                    assert_eq!(row[col], (usize::MAX, usize::MAX, usize::MAX));
                    row[col] = (tx, ty, j);
                }
            }
        }
        for warp in 0..8 {
            for j in 0..4 {
                let mut seen = [false; 32];
                for half in 0..2 {
                    let ty = warp * 2 + half;
                    let swz_s = swz(ty);
                    for tx in 0..16 {
                        let col = (j * 16 + tx) ^ swz_s;
                        let bank = (ty * 64 + col) % 32;
                        assert!(!seen[bank], "store bank conflict at warp={warp} j={j}");
                        seen[bank] = true;
                    }
                }
                assert!(seen.iter().all(|&b| b));
            }
        }

        // Verify transposed load identity and 0-way bank conflicts across all 8 warps.
        for ty in 0..16 {
            for (tx, row) in smem.iter().enumerate() {
                let swz_l = swz(tx);
                for k in 0..4 {
                    let col = (k * 16 + ty) ^ swz_l;
                    assert_eq!(row[col], (ty, tx, k));
                }
            }
        }
        for warp in 0..8 {
            for k in 0..4 {
                let mut seen = [false; 32];
                for half in 0..2 {
                    let ty = warp * 2 + half;
                    for tx in 0..16 {
                        let swz_l = swz(tx);
                        let col = (k * 16 + ty) ^ swz_l;
                        let bank = (tx * 64 + col) % 32;
                        assert!(!seen[bank], "load bank conflict at warp={warp} k={k}");
                        seen[bank] = true;
                    }
                }
                assert!(seen.iter().all(|&b| b));
            }
        }
    }

    #[test]
    fn fp8_amax_ring_batches_256_slots_and_protects_in_flight_leases() -> FireResult<()> {
        use std::ffi::{c_char, c_int};
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
        use crate::cuda::driver::{
            CuDevice, CuDevicePtr, CuResult, CuStream, LoadedCudaDriver, CUDA_SUCCESS,
        };
        use crate::cuda::pool::mock_vram::{
            mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
        };

        static ASYNC_MEMSETS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "system" fn count_1024(c: *mut c_int) -> CuResult {
            // SAFETY: Valid output slot.
            unsafe { *c = 1024 };
            CUDA_SUCCESS
        }
        unsafe extern "system" fn dev_1024(d: *mut CuDevice, o: c_int) -> CuResult {
            if !(0..1024).contains(&o) {
                return 101;
            }
            // SAFETY: Valid output slot.
            unsafe { *d = o };
            CUDA_SUCCESS
        }
        unsafe extern "system" fn ring_dev_name(
            name: *mut c_char,
            len: c_int,
            _dev: CuDevice,
        ) -> CuResult {
            if name.is_null() || len <= 0 {
                return 1;
            }
            let label = b"Test L4 Ring\0";
            let n = label.len().min(len as usize);
            // SAFETY: Caller provides writable `name` buffer of at least `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
            }
            CUDA_SUCCESS
        }
        unsafe extern "system" fn track_memset_async(
            ptr: CuDevicePtr,
            uc: u8,
            n: usize,
            st: CuStream,
        ) -> CuResult {
            ASYNC_MEMSETS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to mock async memset.
            unsafe { (mock_async_symbols().cu_memset_d8_async.unwrap())(ptr, uc, n, st) }
        }

        let _lock = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ASYNC_MEMSETS.store(0, Ordering::Relaxed);

        let ord = 874usize;
        let mut r_syms = mock_runtime_symbols();
        r_syms.cu_device_get_count = count_1024;
        r_syms.cu_device_get = dev_1024;
        r_syms.cu_device_get_name = ring_dev_name;
        let mut a_syms = mock_async_symbols();
        a_syms.cu_memset_d8_async = Some(track_memset_async);
        let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(r_syms, a_syms));
        let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, None, None)?;

        let prev = set_current_cuda_stream(CudaStream::default_for(ord));

        // 256 sequential acquisitions use 1 allocation + 1 async memset with 8-byte slot stride.
        let first = ctx.acquire_fp8_amax_slot(8)?;
        let base_ptr = first.ptr;
        drop(first);
        assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 1);
        for slot in 1..FP8_AMAX_RING_SLOTS {
            let lease = ctx.acquire_fp8_amax_slot(4)?;
            assert_eq!(lease.ptr, base_ptr + (slot * FP8_AMAX_SLOT_BYTES) as u64);
            drop(lease);
        }
        assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 1);

        // Call 257 wraps cleanly with 1 in-place async memset and reuses `base_ptr`.
        let wrap = ctx.acquire_fp8_amax_slot(8)?;
        assert_eq!(wrap.ptr, base_ptr);
        assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 2);

        // Hold `wrap` (in-flight slot 0) across exhaustion of the remaining 255 slots; wrap #2
        // must allocate a distinct epoch buffer rather than zeroing `wrap`'s live buffer.
        for _ in 1..FP8_AMAX_RING_SLOTS {
            let lease = ctx.acquire_fp8_amax_slot(4)?;
            drop(lease);
        }
        let next_epoch = ctx.acquire_fp8_amax_slot(8)?;
        assert_ne!(next_epoch.ptr, base_ptr);
        assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 3);
        drop(wrap);
        drop(next_epoch);

        // Capturing stream bypasses the ring and allocates a dedicated per-call buffer.
        let graph = CudaGraph::new_with_driver(ord, Arc::clone(&drv));
        graph.capture_begin(None)?;
        let cap_lease = ctx.acquire_fp8_amax_slot(8)?;
        assert!(matches!(cap_lease._backing, Fp8AmaxBacking::Owned(_)));
        drop(cap_lease);
        graph.capture_end()?;

        // Non-default stream bypasses the ring as well.
        let user_stream = CudaStream::new_with_driver(ord, 0, Arc::clone(&drv))?;
        let _ = set_current_cuda_stream(user_stream);
        let nondef_lease = ctx.acquire_fp8_amax_slot(8)?;
        assert!(matches!(nondef_lease._backing, Fp8AmaxBacking::Owned(_)));
        drop(nondef_lease);

        let _ = set_current_cuda_stream(prev);

        // `empty_cache()` releases the ring slab cleanly.
        ctx.empty_cache();
        assert_eq!(ctx.memory_stats().active_bytes, 0);

        // Verify `Fp8AmaxRing` bypasses `CudaTrainingPlan` capture, replay, and arena retention.
        crate::cuda::pool::plan::begin_capture_for_pool(Arc::clone(&ctx.pool));
        let cap_slot = ctx.acquire_fp8_amax_slot(8)?;
        let cap_tensor = ctx.alloc_uninit(4096)?;
        drop(cap_slot);
        drop(cap_tensor);
        let frozen = crate::cuda::pool::plan::training_plan(2)?;
        assert_eq!(frozen[0], 4096); // only the 4096 B tensor recorded, never the 2048 B ring
        assert_eq!(frozen[2], 1);

        // Step 1 replay hits on cursor 0 with 0 misses despite `ring.buf` already warm.
        crate::cuda::pool::plan::training_plan(3)?;
        let rep1_slot = ctx.acquire_fp8_amax_slot(8)?;
        let rep1_tensor = ctx.alloc_uninit(4096)?;
        drop(rep1_slot);
        drop(rep1_tensor);
        let st1 = crate::cuda::pool::plan::training_plan(4)?;
        assert_eq!(st1[3], 1); // hits
        assert_eq!(st1[4], 0); // misses

        // Even after `empty_cache()`, re-allocating the ring during replay stays unplanned and
        // never retains the frozen training arena past `training_plan(0)`.
        ctx.empty_cache();
        crate::cuda::pool::plan::training_plan(3)?;
        let rep2_slot = ctx.acquire_fp8_amax_slot(8)?;
        let rep2_tensor = ctx.alloc_uninit(4096)?;
        drop(rep2_slot);
        drop(rep2_tensor);
        let st2 = crate::cuda::pool::plan::training_plan(4)?;
        assert_eq!(st2[3], 2); // hits
        assert_eq!(st2[4], 0); // misses

        crate::cuda::pool::plan::training_plan(0)?;
        assert_eq!(ctx.memory_stats().active_bytes, FP8_AMAX_RING_BYTES);
        ctx.empty_cache();
        assert_eq!(ctx.memory_stats().active_bytes, 0);
        drop(ctx);
        Ok(())
    }

    #[test]
    fn run_fp8_quantize_mock_f32_f16_bf16_transpose_and_edge_cases() {
        let ctx = new_mock_cuda_context(71).expect("mock cuda");
        let shape = Shape::new(&[3, 5]);
        let strides = Strides::contiguous(&shape);
        let vals: Vec<f32> = (0..15).map(|i| (i as f32) * 1.5 - 7.0).collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes).expect("alloc"));
        let view = TensorView {
            buf: &buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };

        let (q_buf, s_buf) = ctx
            .run_fp8_quantize(view, DType::F8E4M3Fn, false)
            .expect("quant f32->e4m3");
        let q_bytes = q_buf.read_to_host_bytes().expect("q d2h");
        let inv_scale = read_f32_scalar(&s_buf);
        assert_eq!(q_bytes.len(), 15);
        let expected_inv = (14.0_f64 / 448.0_f64) as f32;
        assert!((inv_scale - expected_inv).abs() < 1e-6);

        let (qt_buf, st_buf) = ctx
            .run_fp8_quantize(view, DType::F8E5M2, true)
            .expect("quant transpose f32->e5m2");
        let qt_bytes = qt_buf.read_to_host_bytes().expect("qt d2h");
        let inv_t = read_f32_scalar(&st_buf);
        let (q_e5, _) = ctx
            .run_fp8_quantize(view, DType::F8E5M2, false)
            .expect("quant e5m2");
        let q_e5_bytes = q_e5.read_to_host_bytes().expect("q e5 d2h");
        for r in 0..3 {
            for c in 0..5 {
                assert_eq!(qt_bytes[c * 3 + r], q_e5_bytes[r * 5 + c]);
            }
        }
        assert!((inv_t - (14.0_f64 / 57344.0_f64) as f32).abs() < 1e-8);

        let empty_shape = Shape::new(&[0, 4]);
        let empty_strides = Strides::contiguous(&empty_shape);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        let empty_view = TensorView {
            buf: &empty_buf,
            shape: &empty_shape,
            strides: &empty_strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let (eq, es) = ctx
            .run_fp8_quantize(empty_view, DType::F8E4M3Fn, true)
            .expect("empty quant");
        assert_eq!(eq.len(), 0);
        let empty_inv = read_f32_scalar(&es);
        assert_eq!(
            empty_inv.to_bits(),
            ((1e-12_f64 / 448.0_f64) as f32).to_bits()
        );

        let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, -2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let nan_shape = Shape::new(&[3]);
        let nan_strides = Strides::contiguous(&nan_shape);
        let nan_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&nan_bytes).expect("nan"));
        let nan_view = TensorView {
            buf: &nan_buf,
            shape: &nan_shape,
            strides: &nan_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let (nq, ns) = ctx
            .run_fp8_quantize(nan_view, DType::F8E4M3Fn, false)
            .expect("nan quant");
        assert!(read_f32_scalar(&ns).is_nan());
        for b in nq.read_to_host_bytes().expect("nq d2h") {
            assert!(DType::f8e4m3fn_bits_to_f32(b).is_nan());
        }

        assert!(ctx
            .run_fp8_quantize(nan_view, DType::F8E4M3Fn, true)
            .is_err());
        assert!(ctx.run_fp8_quantize(view, DType::F32, false).is_err());
    }

    #[test]
    fn run_fp8_quantize_dual_matches_single_across_shapes_dtypes_and_edge_cases() {
        let ctx = new_mock_cuda_context(72).expect("mock cuda");
        let cases: &[([usize; 2], usize)] = &[
            ([64, 64], 0),
            ([128, 192], 0),
            ([67, 71], 0),
            ([3, 5], 0),
            ([64, 64], 3),
            ([67, 71], 5),
            ([3, 5], 7),
        ];

        for in_dtype in [DType::F32, DType::F16, DType::BF16] {
            for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
                for &(dims, offset) in cases {
                    let shape = Shape::new(&dims);
                    let strides = Strides::contiguous(&shape);
                    let vals = make_pattern_vals(dims[0] * dims[1], offset, 0.35);
                    let bytes = encode_float_bytes(&vals, in_dtype);
                    let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes).expect("alloc"));
                    let view = TensorView {
                        buf: &buf,
                        shape: &shape,
                        strides: &strides,
                        offset,
                        dtype: in_dtype,
                    };

                    let (dq, dqt, dinv) = ctx
                        .run_fp8_quantize_dual(view, fp8_dtype)
                        .expect("dual quant");
                    let (sq, sinv) = ctx
                        .run_fp8_quantize(view, fp8_dtype, false)
                        .expect("single q");
                    let (sqt, stinv) = ctx
                        .run_fp8_quantize(view, fp8_dtype, true)
                        .expect("single qt");

                    assert_eq!(
                        dq.read_to_host_bytes().expect("dq"),
                        sq.read_to_host_bytes().expect("sq"),
                        "q mismatch for {dims:?} off={offset} {in_dtype}->{fp8_dtype}"
                    );
                    assert_eq!(
                        dqt.read_to_host_bytes().expect("dqt"),
                        sqt.read_to_host_bytes().expect("sqt"),
                        "qt mismatch for {dims:?} off={offset} {in_dtype}->{fp8_dtype}"
                    );
                    assert_eq!(
                        read_f32_scalar(&dinv).to_bits(),
                        read_f32_scalar(&sinv).to_bits()
                    );
                    assert_eq!(
                        read_f32_scalar(&dinv).to_bits(),
                        read_f32_scalar(&stinv).to_bits()
                    );
                }
            }
        }

        let empty_shape = Shape::new(&[0, 4]);
        let empty_strides = Strides::contiguous(&empty_shape);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        for in_dtype in [DType::F32, DType::F16, DType::BF16] {
            for (fp8_dtype, fp8_max) in [
                (DType::F8E4M3Fn, FP8_E4M3_MAX),
                (DType::F8E5M2, FP8_E5M2_MAX),
            ] {
                let empty_view = TensorView {
                    buf: &empty_buf,
                    shape: &empty_shape,
                    strides: &empty_strides,
                    offset: 0,
                    dtype: in_dtype,
                };
                let (eq, eqt, einv) = ctx
                    .run_fp8_quantize_dual(empty_view, fp8_dtype)
                    .expect("empty dual");
                assert_eq!(eq.len(), 0);
                assert_eq!(eqt.len(), 0);
                assert_eq!(
                    read_f32_scalar(&einv).to_bits(),
                    ((FP8_EPS / fp8_max) as f32).to_bits()
                );
            }
        }

        let nan_shape = Shape::new(&[2, 3]);
        let nan_strides = Strides::contiguous(&nan_shape);
        let nan_vals = [1.0f32, -2.5, f32::NAN, 0.5, 3.0, -1.0];
        for in_dtype in [DType::F32, DType::F16, DType::BF16] {
            let nan_buf = StorageBuffer::Cuda(
                ctx.alloc_from_bytes(&encode_float_bytes(&nan_vals, in_dtype))
                    .expect("nan buf"),
            );
            let nan_view = TensorView {
                buf: &nan_buf,
                shape: &nan_shape,
                strides: &nan_strides,
                offset: 0,
                dtype: in_dtype,
            };
            for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
                let (nq, nqt, ninv) = ctx
                    .run_fp8_quantize_dual(nan_view, fp8_dtype)
                    .expect("nan dual");
                assert!(read_f32_scalar(&ninv).is_nan());
                for b in nq.read_to_host_bytes().expect("nq") {
                    assert!(fp8_bits_is_nan(b, fp8_dtype));
                }
                for b in nqt.read_to_host_bytes().expect("nqt") {
                    assert!(fp8_bits_is_nan(b, fp8_dtype));
                }
            }
        }

        let s1d = Shape::new(&[6]);
        let st1d = Strides::contiguous(&s1d);
        let b1d = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&encode_float_bytes(&nan_vals, DType::F32))
                .expect("1d"),
        );
        let v1d = TensorView {
            buf: &b1d,
            shape: &s1d,
            strides: &st1d,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(ctx.run_fp8_quantize_dual(v1d, DType::F8E4M3Fn).is_err());

        let v2d = TensorView {
            buf: &b1d,
            shape: &nan_shape,
            strides: &nan_strides,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(ctx.run_fp8_quantize_dual(v2d, DType::F16).is_err());
    }

    #[test]
    fn run_fp8_quantize_pair_all_modes_shapes_dtypes_offsets_empty_and_nan() {
        let ctx = new_mock_cuda_context(73).expect("mock cuda");
        let modes = [(false, false), (true, false), (false, true), (true, true)];
        let shape_pairs: &[([usize; 2], usize, [usize; 2], usize)] = &[
            ([64, 64], 0, [128, 192], 0),
            ([67, 71], 0, [3, 5], 0),
            ([64, 64], 3, [67, 71], 5),
            ([3, 5], 4, [64, 64], 0),
        ];
        let dtype_pairs = [
            (DType::F32, DType::F32),
            (DType::F16, DType::F16),
            (DType::BF16, DType::BF16),
            (DType::F16, DType::BF16),
        ];

        for (a_dtype, b_dtype) in dtype_pairs {
            for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
                for &(a_dims, a_off, b_dims, b_off) in shape_pairs {
                    let a_shape = Shape::new(&a_dims);
                    let a_strides = Strides::contiguous(&a_shape);
                    let a_vals = make_pattern_vals(a_dims[0] * a_dims[1], a_off, 0.2);
                    let a_buf = StorageBuffer::Cuda(
                        ctx.alloc_from_bytes(&encode_float_bytes(&a_vals, a_dtype))
                            .expect("a buf"),
                    );
                    let a_view = TensorView {
                        buf: &a_buf,
                        shape: &a_shape,
                        strides: &a_strides,
                        offset: a_off,
                        dtype: a_dtype,
                    };

                    let b_shape = Shape::new(&b_dims);
                    let b_strides = Strides::contiguous(&b_shape);
                    let b_vals = make_pattern_vals(b_dims[0] * b_dims[1], b_off, -0.45);
                    let b_buf = StorageBuffer::Cuda(
                        ctx.alloc_from_bytes(&encode_float_bytes(&b_vals, b_dtype))
                            .expect("b buf"),
                    );
                    let b_view = TensorView {
                        buf: &b_buf,
                        shape: &b_shape,
                        strides: &b_strides,
                        offset: b_off,
                        dtype: b_dtype,
                    };

                    let (ref_aq, ref_ainv) = ctx
                        .run_fp8_quantize(a_view, fp8_dtype, false)
                        .expect("ref aq");
                    let (ref_aqt, _) = ctx
                        .run_fp8_quantize(a_view, fp8_dtype, true)
                        .expect("ref aqt");
                    let (ref_bq, ref_binv) = ctx
                        .run_fp8_quantize(b_view, fp8_dtype, false)
                        .expect("ref bq");
                    let (ref_bqt, _) = ctx
                        .run_fp8_quantize(b_view, fp8_dtype, true)
                        .expect("ref bqt");

                    let ref_aq_b = ref_aq.read_to_host_bytes().expect("ref aq d2h");
                    let ref_aqt_b = ref_aqt.read_to_host_bytes().expect("ref aqt d2h");
                    let ref_ainv_bits = read_f32_scalar(&ref_ainv).to_bits();
                    let ref_bq_b = ref_bq.read_to_host_bytes().expect("ref bq d2h");
                    let ref_bqt_b = ref_bqt.read_to_host_bytes().expect("ref bqt d2h");
                    let ref_binv_bits = read_f32_scalar(&ref_binv).to_bits();

                    for (need_a_t, need_b_t) in modes {
                        let (aq, aqt, ainv, bq, bqt, binv) = ctx
                            .run_fp8_quantize_pair(a_view, b_view, fp8_dtype, need_a_t, need_b_t)
                            .expect("pair quant");

                        assert_eq!(aq.read_to_host_bytes().expect("aq"), ref_aq_b);
                        assert_eq!(read_f32_scalar(&ainv).to_bits(), ref_ainv_bits);
                        match (need_a_t, aqt) {
                            (true, Some(t)) => {
                                assert_eq!(t.read_to_host_bytes().expect("aqt"), ref_aqt_b);
                            }
                            (false, None) => {}
                            other => panic!("unexpected a_qt state: {other:?}"),
                        }

                        assert_eq!(bq.read_to_host_bytes().expect("bq"), ref_bq_b);
                        assert_eq!(read_f32_scalar(&binv).to_bits(), ref_binv_bits);
                        match (need_b_t, bqt) {
                            (true, Some(t)) => {
                                assert_eq!(t.read_to_host_bytes().expect("bqt"), ref_bqt_b);
                            }
                            (false, None) => {}
                            other => panic!("unexpected b_qt state: {other:?}"),
                        }
                    }
                }
            }
        }

        let empty_shape = Shape::new(&[0, 4]);
        let empty_strides = Strides::contiguous(&empty_shape);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        let empty_view = TensorView {
            buf: &empty_buf,
            shape: &empty_shape,
            strides: &empty_strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let small_shape = Shape::new(&[3, 5]);
        let small_strides = Strides::contiguous(&small_shape);
        let small_vals = make_pattern_vals(15, 0, 0.1);
        let small_buf = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&encode_float_bytes(&small_vals, DType::F32))
                .expect("small"),
        );
        let small_view = TensorView {
            buf: &small_buf,
            shape: &small_shape,
            strides: &small_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let (ref_sq, ref_sinv) = ctx
            .run_fp8_quantize(small_view, DType::F8E4M3Fn, false)
            .expect("ref small q");
        let (ref_sqt, _) = ctx
            .run_fp8_quantize(small_view, DType::F8E4M3Fn, true)
            .expect("ref small qt");
        let empty_inv_bits = ((FP8_EPS / FP8_E4M3_MAX) as f32).to_bits();

        for (need_a_t, need_b_t) in modes {
            let (aq, aqt, ainv, bq, bqt, binv) = ctx
                .run_fp8_quantize_pair(empty_view, small_view, DType::F8E4M3Fn, need_a_t, need_b_t)
                .expect("empty+nonempty");
            assert_eq!(aq.len(), 0);
            assert_eq!(aqt.as_ref().map(CudaBuffer::len), need_a_t.then_some(0));
            assert_eq!(read_f32_scalar(&ainv).to_bits(), empty_inv_bits);
            assert_eq!(
                bq.read_to_host_bytes().expect("bq"),
                ref_sq.read_to_host_bytes().expect("ref sq")
            );
            assert_eq!(
                read_f32_scalar(&binv).to_bits(),
                read_f32_scalar(&ref_sinv).to_bits()
            );
            if need_b_t {
                assert_eq!(
                    bqt.expect("bqt").read_to_host_bytes().expect("bqt d2h"),
                    ref_sqt.read_to_host_bytes().expect("ref sqt")
                );
            }

            let (aq2, aqt2, ainv2, bq2, bqt2, binv2) = ctx
                .run_fp8_quantize_pair(small_view, empty_view, DType::F8E4M3Fn, need_a_t, need_b_t)
                .expect("nonempty+empty");
            assert_eq!(
                aq2.read_to_host_bytes().expect("aq2"),
                ref_sq.read_to_host_bytes().expect("ref sq")
            );
            assert_eq!(
                read_f32_scalar(&ainv2).to_bits(),
                read_f32_scalar(&ref_sinv).to_bits()
            );
            if need_a_t {
                assert_eq!(
                    aqt2.expect("aqt2").read_to_host_bytes().expect("aqt2 d2h"),
                    ref_sqt.read_to_host_bytes().expect("ref sqt")
                );
            }
            assert_eq!(bq2.len(), 0);
            assert_eq!(bqt2.as_ref().map(CudaBuffer::len), need_b_t.then_some(0));
            assert_eq!(read_f32_scalar(&binv2).to_bits(), empty_inv_bits);

            let (eq1, eqt1, einv1, eq2, eqt2, einv2) = ctx
                .run_fp8_quantize_pair(empty_view, empty_view, DType::F8E4M3Fn, need_a_t, need_b_t)
                .expect("empty+empty");
            assert_eq!(eq1.len(), 0);
            assert_eq!(eq2.len(), 0);
            assert_eq!(eqt1.as_ref().map(CudaBuffer::len), need_a_t.then_some(0));
            assert_eq!(eqt2.as_ref().map(CudaBuffer::len), need_b_t.then_some(0));
            assert_eq!(read_f32_scalar(&einv1).to_bits(), empty_inv_bits);
            assert_eq!(read_f32_scalar(&einv2).to_bits(), empty_inv_bits);
        }

        let nan_shape = Shape::new(&[2, 3]);
        let nan_strides = Strides::contiguous(&nan_shape);
        let nan_buf = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&encode_float_bytes(
                &[1.0f32, f32::NAN, -3.0, 2.0, 0.5, -1.5],
                DType::F32,
            ))
            .expect("nan"),
        );
        let nan_view = TensorView {
            buf: &nan_buf,
            shape: &nan_shape,
            strides: &nan_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let (aq, aqt, ainv, bq, bqt, binv) = ctx
            .run_fp8_quantize_pair(nan_view, small_view, DType::F8E5M2, true, true)
            .expect("nan+clean pair");
        assert!(read_f32_scalar(&ainv).is_nan());
        for b in aq.read_to_host_bytes().expect("aq") {
            assert!(fp8_bits_is_nan(b, DType::F8E5M2));
        }
        for b in aqt.expect("aqt").read_to_host_bytes().expect("aqt") {
            assert!(fp8_bits_is_nan(b, DType::F8E5M2));
        }
        assert!(read_f32_scalar(&binv).is_finite());
        let (ref_b_e5, ref_binv_e5) = ctx
            .run_fp8_quantize(small_view, DType::F8E5M2, false)
            .expect("ref b e5");
        let (ref_bt_e5, _) = ctx
            .run_fp8_quantize(small_view, DType::F8E5M2, true)
            .expect("ref bt e5");
        assert_eq!(
            bq.read_to_host_bytes().expect("bq"),
            ref_b_e5.read_to_host_bytes().expect("ref b e5")
        );
        assert_eq!(
            bqt.expect("bqt").read_to_host_bytes().expect("bqt"),
            ref_bt_e5.read_to_host_bytes().expect("ref bt e5")
        );
        assert_eq!(
            read_f32_scalar(&binv).to_bits(),
            read_f32_scalar(&ref_binv_e5).to_bits()
        );

        let (aq_c, _, ainv_c, bq_n, bqt_n, binv_n) = ctx
            .run_fp8_quantize_pair(small_view, nan_view, DType::F8E4M3Fn, false, true)
            .expect("clean+nan pair");
        assert!(read_f32_scalar(&ainv_c).is_finite());
        assert_eq!(
            aq_c.read_to_host_bytes().expect("aq_c"),
            ref_sq.read_to_host_bytes().expect("ref sq")
        );
        assert!(read_f32_scalar(&binv_n).is_nan());
        for b in bq_n.read_to_host_bytes().expect("bq_n") {
            assert!(fp8_bits_is_nan(b, DType::F8E4M3Fn));
        }
        for b in bqt_n.expect("bqt_n").read_to_host_bytes().expect("bqt_n") {
            assert!(fp8_bits_is_nan(b, DType::F8E4M3Fn));
        }

        let s1d = Shape::new(&[15]);
        let st1d = Strides::contiguous(&s1d);
        let v1d = TensorView {
            buf: &small_buf,
            shape: &s1d,
            strides: &st1d,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(ctx
            .run_fp8_quantize_pair(v1d, small_view, DType::F8E4M3Fn, false, true)
            .is_ok());
        assert!(ctx
            .run_fp8_quantize_pair(v1d, small_view, DType::F8E4M3Fn, true, false)
            .is_err());
        assert!(ctx
            .run_fp8_quantize_pair(small_view, v1d, DType::F8E4M3Fn, false, true)
            .is_err());
        assert!(ctx
            .run_fp8_quantize_pair(small_view, small_view, DType::BF16, false, false)
            .is_err());
    }
}
