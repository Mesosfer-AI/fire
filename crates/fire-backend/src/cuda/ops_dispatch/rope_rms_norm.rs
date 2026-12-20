//! Fused half-split RoPE + unweighted RMSNorm + scale forward/backward (single and dual QK)
//! and 1-launch QKV last-dim split/pack CUDA kernels.

use fire_types::{DType, FireError, FireResult};

use super::mock_math::{load_float_elem, read_f32_le, store_float_elem, write_f32_le};
use super::training_pointwise::grid_rows_strided;
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, is_mock_cuda,
    validate_strided_cuda_bounds, BLOCK_1D, MAX_GRID_X,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

const CUDA_ROPE_RMS_NORM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_rope_rms_norm_fwd128(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ out,
    float* __restrict__ rstd_out,
    unsigned long long x_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long x_s2,
    unsigned long long x_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float eps,
    float scale,
    float sin_sign,
    int dtype_code
) {
    (void)dim; (void)x_s3; (void)c_s3; (void)s_s3;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long rows = d0 * d1 * d2;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;

    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (unsigned long long)(threadIdx.x >> 5u);
         row < rows;
         row += step) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long x_base = x_off + i0 * x_s0 + i1 * x_s1 + i2 * x_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;
        unsigned long long k0 = (unsigned long long)(lane << 1u);
        unsigned long long k1 = k0 + 1ULL;

        float x1_0 = fire_load_elem(x, x_base + k0, dtype_code);
        float x1_1 = fire_load_elem(x, x_base + k1, dtype_code);
        float x2_0 = fire_load_elem(x, x_base + 64ULL + k0, dtype_code);
        float x2_1 = fire_load_elem(x, x_base + 64ULL + k1, dtype_code);

        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        float r1_0 = x1_0 * c0 + x2_0 * s0;
        float r2_0 = -x1_0 * s0 + x2_0 * c0;
        float r1_1 = x1_1 * c1 + x2_1 * s1;
        float r2_1 = -x1_1 * s1 + x2_1 * c1;

        float sq = r1_0 * r1_0 + r1_1 * r1_1 + r2_0 * r2_0 + r2_1 * r2_1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
        if (lane == 0u) {
            rstd_out[row] = rstd;
        }
        float eff = rstd * scale;
        unsigned long long out_base = row * 128ULL;
        fire_store_elem(out, out_base + k0, dtype_code, r1_0 * eff);
        fire_store_elem(out, out_base + k1, dtype_code, r1_1 * eff);
        fire_store_elem(out, out_base + 64ULL + k0, dtype_code, r2_0 * eff);
        fire_store_elem(out, out_base + 64ULL + k1, dtype_code, r2_1 * eff);
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ out,
    float* __restrict__ rstd_out,
    unsigned long long x_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long x_s2,
    unsigned long long x_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float eps,
    float scale,
    float sin_sign,
    int dtype_code
) {
    __shared__ float s_sq[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long half = dim >> 1ULL;
    unsigned long long rows = d0 * d1 * d2;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long x_base = x_off + i0 * x_s0 + i1 * x_s1 + i2 * x_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;

        float local_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float x1 = fire_load_elem(x, x_base + k * x_s3, dtype_code);
            float x2 = fire_load_elem(x, x_base + (k + half) * x_s3, dtype_code);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            float r1 = x1 * c + x2 * s;
            float r2 = -x1 * s + x2 * c;
            local_sq += r1 * r1 + r2 * r2;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        }
        if (lane == 0u) {
            s_sq[warp_id] = local_sq;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float w_sq = (lane < 8u) ? s_sq[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                w_sq += __shfl_down_sync(0xffffffffu, w_sq, off);
            }
            if (lane == 0u) {
                float rstd = rsqrtf(w_sq / (float)dim + eps);
                s_sq[0] = rstd;
                rstd_out[row] = rstd;
            }
        }
        __syncthreads();

        float eff = s_sq[0] * scale;
        unsigned long long out_base = row * dim;
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float x1 = fire_load_elem(x, x_base + k * x_s3, dtype_code);
            float x2 = fire_load_elem(x, x_base + (k + half) * x_s3, dtype_code);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            float r1 = x1 * c + x2 * s;
            float r2 = -x1 * s + x2 * c;
            fire_store_elem(out, out_base + k, dtype_code, r1 * eff);
            fire_store_elem(out, out_base + k + half, dtype_code, r2 * eff);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_bwd128(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ y,
    const float* __restrict__ rstd_in,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long y_off,
    unsigned long long rstd_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long go_s0,
    unsigned long long go_s1,
    unsigned long long go_s2,
    unsigned long long go_s3,
    unsigned long long y_s0,
    unsigned long long y_s1,
    unsigned long long y_s2,
    unsigned long long y_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float scale,
    float sin_sign,
    int dtype_code
) {
    (void)dim; (void)go_s3; (void)y_s3; (void)c_s3; (void)s_s3;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long rows = d0 * d1 * d2;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    float inv_scale = (scale != 0.0f && isfinite(1.0f / scale)) ? (1.0f / scale) : 0.0f;

    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (unsigned long long)(threadIdx.x >> 5u);
         row < rows;
         row += step) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long go_base = go_off + i0 * go_s0 + i1 * go_s1 + i2 * go_s2;
        unsigned long long y_base = y_off + i0 * y_s0 + i1 * y_s1 + i2 * y_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;
        unsigned long long k0 = (unsigned long long)(lane << 1u);
        unsigned long long k1 = k0 + 1ULL;

        float u1_0 = fire_load_elem(y, y_base + k0, dtype_code) * inv_scale;
        float u1_1 = fire_load_elem(y, y_base + k1, dtype_code) * inv_scale;
        float u2_0 = fire_load_elem(y, y_base + 64ULL + k0, dtype_code) * inv_scale;
        float u2_1 = fire_load_elem(y, y_base + 64ULL + k1, dtype_code) * inv_scale;

        float gy1_0 = fire_load_elem(grad_out, go_base + k0, dtype_code);
        float gy1_1 = fire_load_elem(grad_out, go_base + k1, dtype_code);
        float gy2_0 = fire_load_elem(grad_out, go_base + 64ULL + k0, dtype_code);
        float gy2_1 = fire_load_elem(grad_out, go_base + 64ULL + k1, dtype_code);

        float dot = gy1_0 * u1_0 + gy1_1 * u1_1 + gy2_0 * u2_0 + gy2_1 * u2_1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float delta = dot * (1.0f / 128.0f);
        float sr = scale * rstd_in[rstd_off + row];

        float gr1_0 = sr * (gy1_0 - u1_0 * delta);
        float gr1_1 = sr * (gy1_1 - u1_1 * delta);
        float gr2_0 = sr * (gy2_0 - u2_0 * delta);
        float gr2_1 = sr * (gy2_1 - u2_1 * delta);

        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        unsigned long long gx_base = row * 128ULL;
        fire_store_elem(grad_x, gx_base + k0, dtype_code, gr1_0 * c0 - gr2_0 * s0);
        fire_store_elem(grad_x, gx_base + k1, dtype_code, gr1_1 * c1 - gr2_1 * s1);
        fire_store_elem(grad_x, gx_base + 64ULL + k0, dtype_code, gr1_0 * s0 + gr2_0 * c0);
        fire_store_elem(grad_x, gx_base + 64ULL + k1, dtype_code, gr1_1 * s1 + gr2_1 * c1);
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ y,
    const float* __restrict__ rstd_in,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long y_off,
    unsigned long long rstd_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long go_s0,
    unsigned long long go_s1,
    unsigned long long go_s2,
    unsigned long long go_s3,
    unsigned long long y_s0,
    unsigned long long y_s1,
    unsigned long long y_s2,
    unsigned long long y_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float scale,
    float sin_sign,
    int dtype_code
) {
    __shared__ float s_dot[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long half = dim >> 1ULL;
    unsigned long long rows = d0 * d1 * d2;
    float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    int zero_grad = (scale == 0.0f || !isfinite(inv_scale)) ? 1 : 0;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long gx_base = row * dim;
        if (zero_grad != 0) {
            for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
                fire_store_elem(grad_x, gx_base + j, dtype_code, 0.0f);
            }
            continue;
        }
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long go_base = go_off + i0 * go_s0 + i1 * go_s1 + i2 * go_s2;
        unsigned long long y_base = y_off + i0 * y_s0 + i1 * y_s1 + i2 * y_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;

        float local_dot = 0.0f;
        for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
            float uj = fire_load_elem(y, y_base + j * y_s3, dtype_code) * inv_scale;
            float gyj = fire_load_elem(grad_out, go_base + j * go_s3, dtype_code);
            local_dot += gyj * uj;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0u) {
            s_dot[warp_id] = local_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float w_dot = (lane < 8u) ? s_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                w_dot += __shfl_down_sync(0xffffffffu, w_dot, off);
            }
            if (lane == 0u) {
                s_dot[0] = w_dot / (float)dim;
            }
        }
        __syncthreads();

        float delta = s_dot[0];
        float sr = scale * rstd_in[rstd_off + row];
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float u1 = fire_load_elem(y, y_base + k * y_s3, dtype_code) * inv_scale;
            float u2 = fire_load_elem(y, y_base + (k + half) * y_s3, dtype_code) * inv_scale;
            float gy1 = fire_load_elem(grad_out, go_base + k * go_s3, dtype_code);
            float gy2 = fire_load_elem(grad_out, go_base + (k + half) * go_s3, dtype_code);
            float gr1 = sr * (gy1 - u1 * delta);
            float gr2 = sr * (gy2 - u2 * delta);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            fire_store_elem(grad_x, gx_base + k, dtype_code, gr1 * c - gr2 * s);
            fire_store_elem(grad_x, gx_base + k + half, dtype_code, gr1 * s + gr2 * c);
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC source defining dual QK `fire_cuda_qk_rope_rms_norm_fwd128` (31 args)
/// and `fire_cuda_qk_rope_rms_norm_bwd128` (42 args), loading `(cos, sin)` once per `(b, t)` warp.
pub(crate) const CUDA_QK_ROPE_RMS_NORM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ void fire_qk_rope_rms128_fwd_head(
    const unsigned char* __restrict__ x, unsigned char* __restrict__ out, float* __restrict__ rstd_out,
    unsigned long long x_base, unsigned long long row_idx, unsigned long long k0, unsigned long long k1,
    unsigned int lane, float c0, float c1, float s0, float s1, float eps, float scale, int dt
) {
    float x1_0 = fire_load_elem(x, x_base + k0, dt);
    float x1_1 = fire_load_elem(x, x_base + k1, dt);
    float x2_0 = fire_load_elem(x, x_base + 64ULL + k0, dt);
    float x2_1 = fire_load_elem(x, x_base + 64ULL + k1, dt);
    float r1_0 = x1_0 * c0 + x2_0 * s0, r2_0 = -x1_0 * s0 + x2_0 * c0;
    float r1_1 = x1_1 * c1 + x2_1 * s1, r2_1 = -x1_1 * s1 + x2_1 * c1;
    float sq = r1_0 * r1_0 + r1_1 * r1_1 + r2_0 * r2_0 + r2_1 * r2_1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
    if (lane == 0u) rstd_out[row_idx] = rstd;
    float eff = rstd * scale;
    unsigned long long out_base = row_idx * 128ULL;
    fire_store_elem(out, out_base + k0, dt, r1_0 * eff);
    fire_store_elem(out, out_base + k1, dt, r1_1 * eff);
    fire_store_elem(out, out_base + 64ULL + k0, dt, r2_0 * eff);
    fire_store_elem(out, out_base + 64ULL + k1, dt, r2_1 * eff);
}

extern "C" __global__ void fire_cuda_qk_rope_rms_norm_fwd128(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ cos_t, const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ yq, unsigned char* __restrict__ yk,
    float* __restrict__ rstd_q, float* __restrict__ rstd_k,
    unsigned long long q_off, unsigned long long k_off,
    unsigned long long cos_off, unsigned long long sin_off,
    unsigned long long b_dim, unsigned long long t_dim,
    unsigned long long h_q, unsigned long long h_k,
    unsigned long long q_s0, unsigned long long q_s1, unsigned long long q_s2,
    unsigned long long k_s0, unsigned long long k_s1, unsigned long long k_s2,
    unsigned long long c_s0, unsigned long long c_s1,
    unsigned long long s_s0, unsigned long long s_s1,
    float eps, float scale_q, float scale_k, float sin_sign, int dtype_code
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long total_bt = b_dim * t_dim;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    unsigned long long k0 = (unsigned long long)(lane << 1u), k1 = k0 + 1ULL;

    for (unsigned long long bt = (unsigned long long)blockIdx.x * (unsigned long long)warps
             + (unsigned long long)(threadIdx.x >> 5u);
         bt < total_bt; bt += step) {
        unsigned long long b = bt / t_dim, t = bt - b * t_dim;
        unsigned long long c_base = cos_off + b * c_s0 + t * c_s1;
        unsigned long long s_base = sin_off + b * s_s0 + t * s_s1;
        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        unsigned long long q_bt = q_off + b * q_s0 + t * q_s1, q_row = bt * h_q;
        for (unsigned long long h = 0ULL; h < h_q; ++h) {
            fire_qk_rope_rms128_fwd_head(
                q, yq, rstd_q, q_bt + h * q_s2, q_row + h,
                k0, k1, lane, c0, c1, s0, s1, eps, scale_q, dtype_code);
        }
        unsigned long long k_bt = k_off + b * k_s0 + t * k_s1, k_row = bt * h_k;
        for (unsigned long long h = 0ULL; h < h_k; ++h) {
            fire_qk_rope_rms128_fwd_head(
                k, yk, rstd_k, k_bt + h * k_s2, k_row + h,
                k0, k1, lane, c0, c1, s0, s1, eps, scale_k, dtype_code);
        }
    }
}

__device__ __forceinline__ void fire_qk_rope_rms128_bwd_head(
    const unsigned char* __restrict__ grad_out, const unsigned char* __restrict__ y,
    const float* __restrict__ rstd_in, unsigned char* __restrict__ grad_x,
    unsigned long long go_base, unsigned long long y_base,
    unsigned long long rstd_off, unsigned long long row_idx,
    unsigned long long k0, unsigned long long k1,
    float c0, float c1, float s0, float s1, float scale, float inv_scale, int dt
) {
    float u1_0 = fire_load_elem(y, y_base + k0, dt) * inv_scale;
    float u1_1 = fire_load_elem(y, y_base + k1, dt) * inv_scale;
    float u2_0 = fire_load_elem(y, y_base + 64ULL + k0, dt) * inv_scale;
    float u2_1 = fire_load_elem(y, y_base + 64ULL + k1, dt) * inv_scale;
    float gy1_0 = fire_load_elem(grad_out, go_base + k0, dt);
    float gy1_1 = fire_load_elem(grad_out, go_base + k1, dt);
    float gy2_0 = fire_load_elem(grad_out, go_base + 64ULL + k0, dt);
    float gy2_1 = fire_load_elem(grad_out, go_base + 64ULL + k1, dt);
    float dot = gy1_0 * u1_0 + gy1_1 * u1_1 + gy2_0 * u2_0 + gy2_1 * u2_1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    float delta = dot * (1.0f / 128.0f);
    float sr = scale * rstd_in[rstd_off + row_idx];
    float gr1_0 = sr * (gy1_0 - u1_0 * delta), gr1_1 = sr * (gy1_1 - u1_1 * delta);
    float gr2_0 = sr * (gy2_0 - u2_0 * delta), gr2_1 = sr * (gy2_1 - u2_1 * delta);
    unsigned long long gx_base = row_idx * 128ULL;
    fire_store_elem(grad_x, gx_base + k0, dt, gr1_0 * c0 - gr2_0 * s0);
    fire_store_elem(grad_x, gx_base + k1, dt, gr1_1 * c1 - gr2_1 * s1);
    fire_store_elem(grad_x, gx_base + 64ULL + k0, dt, gr1_0 * s0 + gr2_0 * c0);
    fire_store_elem(grad_x, gx_base + 64ULL + k1, dt, gr1_1 * s1 + gr2_1 * c1);
}

extern "C" __global__ void fire_cuda_qk_rope_rms_norm_bwd128(
    const unsigned char* __restrict__ gq, const unsigned char* __restrict__ gk,
    const unsigned char* __restrict__ yq, const unsigned char* __restrict__ yk,
    const float* __restrict__ rstd_q, const float* __restrict__ rstd_k,
    const unsigned char* __restrict__ cos_t, const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ dq, unsigned char* __restrict__ dk,
    unsigned long long gq_off, unsigned long long gk_off,
    unsigned long long yq_off, unsigned long long yk_off,
    unsigned long long rstd_q_off, unsigned long long rstd_k_off,
    unsigned long long cos_off, unsigned long long sin_off,
    unsigned long long b_dim, unsigned long long t_dim,
    unsigned long long h_q, unsigned long long h_k,
    unsigned long long gq_s0, unsigned long long gq_s1, unsigned long long gq_s2,
    unsigned long long gk_s0, unsigned long long gk_s1, unsigned long long gk_s2,
    unsigned long long yq_s0, unsigned long long yq_s1, unsigned long long yq_s2,
    unsigned long long yk_s0, unsigned long long yk_s1, unsigned long long yk_s2,
    unsigned long long c_s0, unsigned long long c_s1,
    unsigned long long s_s0, unsigned long long s_s1,
    float scale_q, float scale_k, float sin_sign, int dtype_code
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long total_bt = b_dim * t_dim;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    unsigned long long k0 = (unsigned long long)(lane << 1u), k1 = k0 + 1ULL;
    float inv_sq = (scale_q != 0.0f && isfinite(1.0f / scale_q)) ? (1.0f / scale_q) : 0.0f;
    float inv_sk = (scale_k != 0.0f && isfinite(1.0f / scale_k)) ? (1.0f / scale_k) : 0.0f;

    for (unsigned long long bt = (unsigned long long)blockIdx.x * (unsigned long long)warps
             + (unsigned long long)(threadIdx.x >> 5u);
         bt < total_bt; bt += step) {
        unsigned long long b = bt / t_dim, t = bt - b * t_dim;
        unsigned long long c_base = cos_off + b * c_s0 + t * c_s1;
        unsigned long long s_base = sin_off + b * s_s0 + t * s_s1;
        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        unsigned long long gq_bt = gq_off + b * gq_s0 + t * gq_s1;
        unsigned long long yq_bt = yq_off + b * yq_s0 + t * yq_s1, q_row = bt * h_q;
        for (unsigned long long h = 0ULL; h < h_q; ++h) {
            fire_qk_rope_rms128_bwd_head(
                gq, yq, rstd_q, dq, gq_bt + h * gq_s2, yq_bt + h * yq_s2,
                rstd_q_off, q_row + h, k0, k1, c0, c1, s0, s1, scale_q, inv_sq, dtype_code);
        }
        unsigned long long gk_bt = gk_off + b * gk_s0 + t * gk_s1;
        unsigned long long yk_bt = yk_off + b * yk_s0 + t * yk_s1, k_row = bt * h_k;
        for (unsigned long long h = 0ULL; h < h_k; ++h) {
            fire_qk_rope_rms128_bwd_head(
                gk, yk, rstd_k, dk, gk_bt + h * gk_s2, yk_bt + h * yk_s2,
                rstd_k_off, k_row + h, k0, k1, c0, c1, s0, s1, scale_k, inv_sk, dtype_code);
        }
    }
}
"#
);

/// Standalone NVRTC source defining 1-launch QKV last-dim split (`fire_cuda_qkv_split_last_dim`,
/// 11 args) and optional-slice pack (`fire_cuda_qkv_pack_last_dim`, 13 args).
pub(crate) const CUDA_QKV_SPLIT_PACK_SRC: &str = r#"
template <typename T>
__device__ __forceinline__ void fire_qkv_split_typed(
    const T* __restrict__ src, T* __restrict__ qd, T* __restrict__ kd, T* __restrict__ vd,
    unsigned long long rows, unsigned long long dqn, unsigned long long dkn, unsigned long long dvn
) {
    unsigned long long qk = dqn + dkn, tot = qk + dvn;
    unsigned long long c0 = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    unsigned long long cs = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long r = (unsigned long long)blockIdx.y; r < rows; r += (unsigned long long)gridDim.y) {
        unsigned long long sb = r * tot;
        for (unsigned long long c = c0; c < tot; c += cs) {
            T val = src[sb + c];
            if (c < dqn) qd[r * dqn + c] = val;
            else if (c < qk) kd[r * dkn + (c - dqn)] = val;
            else vd[r * dvn + (c - qk)] = val;
        }
    }
}

template <typename T>
__device__ __forceinline__ void fire_qkv_pack_typed(
    const T* __restrict__ qs, const T* __restrict__ ks, const T* __restrict__ vs,
    T* __restrict__ dst, unsigned long long rows,
    unsigned long long dqn, unsigned long long dkn, unsigned long long dvn, T zero_val
) {
    unsigned long long qk = dqn + dkn, tot = qk + dvn;
    unsigned long long c0 = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    unsigned long long cs = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long r = (unsigned long long)blockIdx.y; r < rows; r += (unsigned long long)gridDim.y) {
        unsigned long long db = r * tot;
        for (unsigned long long c = c0; c < tot; c += cs) {
            T val;
            if (c < dqn) val = qs ? qs[r * dqn + c] : zero_val;
            else if (c < qk) val = ks ? ks[r * dkn + (c - dqn)] : zero_val;
            else val = vs ? vs[r * dvn + (c - qk)] : zero_val;
            dst[db + c] = val;
        }
    }
}

extern "C" __global__ void fire_cuda_qkv_split_last_dim(
    const unsigned char* __restrict__ qkv, unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ k_out, unsigned char* __restrict__ v_out,
    unsigned long long qkv_byte_off, unsigned long long rows,
    unsigned long long dq_bytes, unsigned long long dk_bytes, unsigned long long dv_bytes,
    unsigned int elem_bytes, int use_vec16
) {
    if (use_vec16 != 0) {
        fire_qkv_split_typed<uint4>(
            (const uint4*)(qkv + qkv_byte_off), (uint4*)q_out, (uint4*)k_out, (uint4*)v_out,
            rows, dq_bytes >> 4ULL, dk_bytes >> 4ULL, dv_bytes >> 4ULL);
    } else if (elem_bytes == 4u) {
        fire_qkv_split_typed<unsigned int>(
            (const unsigned int*)(qkv + qkv_byte_off), (unsigned int*)q_out,
            (unsigned int*)k_out, (unsigned int*)v_out,
            rows, dq_bytes >> 2ULL, dk_bytes >> 2ULL, dv_bytes >> 2ULL);
    } else {
        fire_qkv_split_typed<unsigned short>(
            (const unsigned short*)(qkv + qkv_byte_off), (unsigned short*)q_out,
            (unsigned short*)k_out, (unsigned short*)v_out,
            rows, dq_bytes >> 1ULL, dk_bytes >> 1ULL, dv_bytes >> 1ULL);
    }
}

extern "C" __global__ void fire_cuda_qkv_pack_last_dim(
    const unsigned char* __restrict__ gq, const unsigned char* __restrict__ gk,
    const unsigned char* __restrict__ gv, unsigned char* __restrict__ dqkv_out,
    unsigned long long gq_byte_off, unsigned long long gk_byte_off, unsigned long long gv_byte_off,
    unsigned long long rows, unsigned long long dq_bytes, unsigned long long dk_bytes,
    unsigned long long dv_bytes, unsigned int elem_bytes, int use_vec16
) {
    if (use_vec16 != 0) {
        uint4 zero4 = {0u, 0u, 0u, 0u};
        fire_qkv_pack_typed<uint4>(
            gq ? (const uint4*)(gq + gq_byte_off) : (const uint4*)0,
            gk ? (const uint4*)(gk + gk_byte_off) : (const uint4*)0,
            gv ? (const uint4*)(gv + gv_byte_off) : (const uint4*)0,
            (uint4*)dqkv_out, rows, dq_bytes >> 4ULL, dk_bytes >> 4ULL, dv_bytes >> 4ULL, zero4);
    } else if (elem_bytes == 4u) {
        fire_qkv_pack_typed<unsigned int>(
            gq ? (const unsigned int*)(gq + gq_byte_off) : (const unsigned int*)0,
            gk ? (const unsigned int*)(gk + gk_byte_off) : (const unsigned int*)0,
            gv ? (const unsigned int*)(gv + gv_byte_off) : (const unsigned int*)0,
            (unsigned int*)dqkv_out, rows, dq_bytes >> 2ULL, dk_bytes >> 2ULL, dv_bytes >> 2ULL, 0u);
    } else {
        fire_qkv_pack_typed<unsigned short>(
            gq ? (const unsigned short*)(gq + gq_byte_off) : (const unsigned short*)0,
            gk ? (const unsigned short*)(gk + gk_byte_off) : (const unsigned short*)0,
            gv ? (const unsigned short*)(gv + gv_byte_off) : (const unsigned short*)0,
            (unsigned short*)dqkv_out, rows, dq_bytes >> 1ULL, dk_bytes >> 1ULL, dv_bytes >> 1ULL,
            (unsigned short)0u);
    }
}
"#;

pub(crate) fn resolve_rope_cos_sin_4d_strides(
    x_dims: &[usize; 4],
    cs: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<[usize; 4]> {
    let half = x_dims[3] / 2;
    let rank = cs.shape.rank();
    if rank == 0 || rank > 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must have rank 1..=4, got {}",
            cs.shape
        )));
    }
    let cs_dims = cs.shape.dims();
    let cs_strides = cs.strides.as_slice();
    if cs_dims[rank - 1] != half {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' last dim ({}) must equal head_dim/2 ({half})",
            cs_dims[rank - 1]
        )));
    }
    let mut out = [0usize; 4];
    out[3] = if half <= 1 { 0 } else { cs_strides[rank - 1] };
    let pad = 4 - rank;
    for ax in 0..3 {
        if ax < pad {
            out[ax] = 0;
        } else {
            let cs_ax = ax - pad;
            let cd = cs_dims[cs_ax];
            if cd == 1 {
                out[ax] = 0;
            } else if cd == x_dims[ax] {
                out[ax] = cs_strides[cs_ax];
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' shape {} cannot broadcast to [{}, {}, {}, {half}]",
                    cs.shape, x_dims[0], x_dims[1], x_dims[2]
                )));
            }
        }
    }
    Ok(out)
}

fn validate_4d_even_dims(view: &TensorView<'_>, op: &str, label: &str) -> FireResult<[usize; 4]> {
    if view.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must be 4D, got {}",
            view.shape
        )));
    }
    let d = view.shape.dims();
    if d[3] < 2 || !d[3].is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' last dim must be positive and even, got {}",
            view.shape
        )));
    }
    Ok([d[0], d[1], d[2], d[3]])
}

#[allow(clippy::too_many_arguments)]
fn mock_rope_rms_norm_fwd_one(
    x_buf: &CudaBuffer,
    x: &TensorView<'_>,
    cos_bytes: &[u8],
    cos_off: usize,
    c_st: [usize; 4],
    sin_bytes: &[u8],
    sin_off: usize,
    s_st: [usize; 4],
    dims: [usize; 4],
    eps: f32,
    scale: f32,
    sin_sign: f32,
    dtype_code: i32,
    out: &mut CudaBuffer,
    rstd: &mut CudaBuffer,
) -> FireResult<()> {
    let rows = dims[0] * dims[1] * dims[2];
    let dim = dims[3];
    let half = dim / 2;
    let x_bytes = x_buf.read_to_host_bytes()?;
    let x_st = x.strides.as_slice();
    let eb = x.dtype.byte_size();
    let mut out_host = vec![0u8; rows * dim * eb];
    let mut rstd_host = vec![0u8; rows * 4];
    let mut rot = vec![0.0f32; dim];

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let x_base = x.offset + i0 * x_st[0] + i1 * x_st[1] + i2 * x_st[2];
                let c_base = cos_off + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin_off + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let mut sq = 0.0f32;
                for k in 0..half {
                    let x1 = load_float_elem(&x_bytes, x_base + k * x_st[3], dtype_code);
                    let x2 = load_float_elem(&x_bytes, x_base + (k + half) * x_st[3], dtype_code);
                    let c = load_float_elem(cos_bytes, c_base + k * c_st[3], dtype_code);
                    let s = load_float_elem(sin_bytes, s_base + k * s_st[3], dtype_code) * sin_sign;
                    let r1 = x1 * c + x2 * s;
                    let r2 = -x1 * s + x2 * c;
                    rot[k] = r1;
                    rot[k + half] = r2;
                    sq += r1 * r1 + r2 * r2;
                }
                let r = 1.0f32 / (sq / (dim as f32) + eps).sqrt();
                write_f32_le(&mut rstd_host, row, r);
                let eff = r * scale;
                let out_base = row * dim;
                for (j, &rj) in rot.iter().enumerate() {
                    store_float_elem(&mut out_host, out_base + j, dtype_code, rj * eff);
                }
            }
        }
    }
    out.write_from_host_bytes(&out_host)?;
    rstd.write_from_host_bytes(&rstd_host)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mock_rope_rms_norm_bwd_one(
    go_buf: &CudaBuffer,
    grad_out: &TensorView<'_>,
    y_buf: &CudaBuffer,
    y: &TensorView<'_>,
    rstd_buf: &CudaBuffer,
    rstd_off: usize,
    cos_bytes: &[u8],
    cos_off: usize,
    c_st: [usize; 4],
    sin_bytes: &[u8],
    sin_off: usize,
    s_st: [usize; 4],
    dims: [usize; 4],
    scale: f32,
    sin_sign: f32,
    dtype_code: i32,
    grad_x: &mut CudaBuffer,
) -> FireResult<()> {
    let rows = dims[0] * dims[1] * dims[2];
    let dim = dims[3];
    let half = dim / 2;
    let eb = y.dtype.byte_size();
    let mut gx_host = vec![0u8; rows * dim * eb];
    let inv_scale = 1.0f32 / scale;
    if scale == 0.0 || !inv_scale.is_finite() || rows == 0 {
        grad_x.write_from_host_bytes(&gx_host)?;
        return Ok(());
    }
    let go_bytes = go_buf.read_to_host_bytes()?;
    let y_bytes = y_buf.read_to_host_bytes()?;
    let rstd_bytes = rstd_buf.read_to_host_bytes()?;
    let go_st = grad_out.strides.as_slice();
    let y_st = y.strides.as_slice();

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let go_base = grad_out.offset + i0 * go_st[0] + i1 * go_st[1] + i2 * go_st[2];
                let y_base = y.offset + i0 * y_st[0] + i1 * y_st[1] + i2 * y_st[2];
                let c_base = cos_off + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin_off + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let mut dot = 0.0f32;
                for j in 0..dim {
                    let uj =
                        load_float_elem(&y_bytes, y_base + j * y_st[3], dtype_code) * inv_scale;
                    let gyj = load_float_elem(&go_bytes, go_base + j * go_st[3], dtype_code);
                    dot += gyj * uj;
                }
                let delta = dot / (dim as f32);
                let sr = scale * read_f32_le(&rstd_bytes, rstd_off + row);
                let gx_base = row * dim;
                for k in 0..half {
                    let u1 =
                        load_float_elem(&y_bytes, y_base + k * y_st[3], dtype_code) * inv_scale;
                    let u2 = load_float_elem(&y_bytes, y_base + (k + half) * y_st[3], dtype_code)
                        * inv_scale;
                    let gy1 = load_float_elem(&go_bytes, go_base + k * go_st[3], dtype_code);
                    let gy2 =
                        load_float_elem(&go_bytes, go_base + (k + half) * go_st[3], dtype_code);
                    let gr1 = sr * (gy1 - u1 * delta);
                    let gr2 = sr * (gy2 - u2 * delta);
                    let c = load_float_elem(cos_bytes, c_base + k * c_st[3], dtype_code);
                    let s = load_float_elem(sin_bytes, s_base + k * s_st[3], dtype_code) * sin_sign;
                    store_float_elem(&mut gx_host, gx_base + k, dtype_code, gr1 * c - gr2 * s);
                    store_float_elem(
                        &mut gx_host,
                        gx_base + k + half,
                        dtype_code,
                        gr1 * s + gr2 * c,
                    );
                }
            }
        }
    }
    grad_x.write_from_host_bytes(&gx_host)?;
    Ok(())
}

fn qkv_grid_block(rows: usize, total_u: usize, op: &str) -> FireResult<([u32; 3], [u32; 3])> {
    let block_x = total_u.clamp(1, BLOCK_1D as usize).div_ceil(32) * 32;
    let grid_x = total_u.div_ceil(block_x).clamp(1, MAX_GRID_X);
    let grid_y = rows.clamp(1, MAX_GRID_X);
    Ok((
        [
            checked_u32(grid_x, op, "grid_x")?,
            checked_u32(grid_y, op, "grid_y")?,
            1,
        ],
        [checked_u32(block_x, op, "block_x")?, 1, 1],
    ))
}

fn checked_qk_counts(
    q_dims: [usize; 4],
    k_dims: [usize; 4],
    op: &str,
) -> FireResult<(usize, usize, usize, usize, usize)> {
    let bt = q_dims[0]
        .checked_mul(q_dims[1])
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: B*T overflow")))?;
    let rq = bt
        .checked_mul(q_dims[2])
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: rows_q overflow")))?;
    let rk = bt
        .checked_mul(k_dims[2])
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: rows_k overflow")))?;
    let nq = rq
        .checked_mul(128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: numel_q overflow")))?;
    let nk = rk
        .checked_mul(128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: numel_k overflow")))?;
    Ok((bt, rq, rk, nq, nk))
}

fn fill_u64_args(dst: &mut [*mut std::ffi::c_void], vals: &mut [u64]) {
    for (slot, val) in dst.iter_mut().zip(vals.iter_mut()) {
        *slot = arg_ptr(val);
    }
}

fn has_rows_dim_split(dims: &[usize], rows: usize, dim: usize) -> bool {
    !dims.is_empty()
        && (0..=dims.len()).any(|k| {
            let lhs = dims[..k].iter().try_fold(1usize, |a, &d| a.checked_mul(d));
            let rhs = dims[k..].iter().try_fold(1usize, |a, &d| a.checked_mul(d));
            lhs == Some(rows) && rhs == Some(dim)
        })
}

fn qkv_slice_bytes(
    dq: usize,
    dk: usize,
    dv: usize,
    eb: usize,
    op: &str,
) -> FireResult<(usize, usize, usize, usize)> {
    let d_total = dq
        .checked_add(dk)
        .and_then(|v| v.checked_add(dv))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: dq+dk+dv overflow")))?;
    let dq_b = checked_elem_bytes(dq, eb, op, "dq_bytes")?;
    let dk_b = checked_elem_bytes(dk, eb, op, "dk_bytes")?;
    let dv_b = checked_elem_bytes(dv, eb, op, "dv_bytes")?;
    Ok((d_total, dq_b, dk_b, dv_b))
}

type QkFastLayout = (
    [usize; 4],
    [usize; 4],
    [usize; 4],
    [usize; 4],
    [usize; 4],
    [usize; 4],
);

fn try_qk_rope_fast_layout(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    cos: &TensorView<'_>,
    sin: &TensorView<'_>,
    op: &str,
) -> Option<QkFastLayout> {
    let (qd, kd) = (q.shape.dims(), k.shape.dims());
    let (qs, ks) = (q.strides.as_slice(), k.strides.as_slice());
    if qd.len() != 4
        || kd.len() != 4
        || qs.len() != 4
        || ks.len() != 4
        || qd[3] != 128
        || kd[3] != 128
        || qd[0] != kd[0]
        || qd[1] != kd[1]
        || qs[3] != 1
        || ks[3] != 1
        || q.dtype != k.dtype
        || cos.dtype != q.dtype
        || sin.dtype != q.dtype
        || cos.shape != sin.shape
        || cuda_nanochat_float_dtype_code(q.dtype).is_err()
    {
        return None;
    }
    let q_dims = [qd[0], qd[1], qd[2], qd[3]];
    let k_dims = [kd[0], kd[1], kd[2], kd[3]];
    let c_st_q = resolve_rope_cos_sin_4d_strides(&q_dims, cos, op, "cos").ok()?;
    let s_st_q = resolve_rope_cos_sin_4d_strides(&q_dims, sin, op, "sin").ok()?;
    let c_st_k = resolve_rope_cos_sin_4d_strides(&k_dims, cos, op, "cos").ok()?;
    let s_st_k = resolve_rope_cos_sin_4d_strides(&k_dims, sin, op, "sin").ok()?;
    if c_st_q[3] != 1
        || s_st_q[3] != 1
        || c_st_q[2] != 0
        || s_st_q[2] != 0
        || c_st_k[2] != 0
        || s_st_k[2] != 0
    {
        return None;
    }
    Some((q_dims, k_dims, c_st_q, s_st_q, c_st_k, s_st_k))
}

impl CudaContext {
    /// Runs fused half-split RoPE + unweighted RMSNorm + scale forward on CUDA (`F32`/`F16`/`BF16`),
    /// returning `(y [D0, D1, D2, D] in x.dtype, rstd [D0, D1, D2] in F32)`.
    pub fn run_rope_rms_norm(
        &self,
        x: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        eps: f32,
        scale: f32,
        conj: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_rope_rms_norm";
        let dims = validate_4d_even_dims(&x, OP, "x")?;
        if cos.dtype != x.dtype || sin.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch x={}, cos={}, sin={}",
                x.dtype, cos.dtype, sin.dtype
            )));
        }
        if cos.shape != sin.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos shape {} != sin shape {}",
                cos.shape, sin.shape
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps must be finite and >= 0, got {eps}"
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite, got {scale}"
            )));
        }
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        let c_st = resolve_rope_cos_sin_4d_strides(&dims, &cos, OP, "cos")?;
        let s_st = resolve_rope_cos_sin_4d_strides(&dims, &sin, OP, "sin")?;
        let x_buf = self.require_cuda_buf_nc(&x, OP, "x")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(x_buf, &x, OP, "x")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;

        let rows = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: row count overflow")))?;
        let numel = rows
            .checked_mul(dims[3])
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))?;
        let mut out =
            self.pool
                .alloc_uninit(checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?)?;
        let mut rstd = self
            .pool
            .alloc_uninit(checked_elem_bytes(rows, 4, OP, "rstd")?)?;
        if numel == 0 {
            return Ok((out, rstd));
        }

        let x_st = x.strides.as_slice();
        let mut x_ptr = x_buf.device_ptr();
        let mut cos_ptr = cos_buf.device_ptr();
        let mut sin_ptr = sin_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rstd_ptr = rstd.device_ptr();
        let mut x_off = checked_u64(x.offset, OP, "x_off")?;
        let mut cos_off = checked_u64(cos.offset, OP, "cos_off")?;
        let mut sin_off = checked_u64(sin.offset, OP, "sin_off")?;
        let mut d0 = checked_u64(dims[0], OP, "d0")?;
        let mut d1 = checked_u64(dims[1], OP, "d1")?;
        let mut d2 = checked_u64(dims[2], OP, "d2")?;
        let mut dim = checked_u64(dims[3], OP, "dim")?;
        let mut x_s0 = checked_u64(x_st[0], OP, "x_s0")?;
        let mut x_s1 = checked_u64(x_st[1], OP, "x_s1")?;
        let mut x_s2 = checked_u64(x_st[2], OP, "x_s2")?;
        let mut x_s3 = checked_u64(x_st[3], OP, "x_s3")?;
        let mut c_s0 = checked_u64(c_st[0], OP, "c_s0")?;
        let mut c_s1 = checked_u64(c_st[1], OP, "c_s1")?;
        let mut c_s2 = checked_u64(c_st[2], OP, "c_s2")?;
        let mut c_s3 = checked_u64(c_st[3], OP, "c_s3")?;
        let mut s_s0 = checked_u64(s_st[0], OP, "s_s0")?;
        let mut s_s1 = checked_u64(s_st[1], OP, "s_s1")?;
        let mut s_s2 = checked_u64(s_st[2], OP, "s_s2")?;
        let mut s_s3 = checked_u64(s_st[3], OP, "s_s3")?;
        let mut eps_f = eps;
        let mut scale_f = scale;
        let mut sin_sign: f32 = if conj { 1.0 } else { -1.0 };

        let warp128 = dims[3] == 128 && x_st[3] == 1 && c_st[3] == 1 && s_st[3] == 1;
        let (kernel, blocks) = if warp128 {
            (
                "fire_cuda_rope_rms_norm_fwd128",
                rows.div_ceil((BLOCK_1D / 32) as usize),
            )
        } else {
            ("fire_cuda_rope_rms_norm_fwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut cos_ptr),
            arg_ptr(&mut sin_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut rstd_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut cos_off),
            arg_ptr(&mut sin_off),
            arg_ptr(&mut d0),
            arg_ptr(&mut d1),
            arg_ptr(&mut d2),
            arg_ptr(&mut dim),
            arg_ptr(&mut x_s0),
            arg_ptr(&mut x_s1),
            arg_ptr(&mut x_s2),
            arg_ptr(&mut x_s3),
            arg_ptr(&mut c_s0),
            arg_ptr(&mut c_s1),
            arg_ptr(&mut c_s2),
            arg_ptr(&mut c_s3),
            arg_ptr(&mut s_s0),
            arg_ptr(&mut s_s1),
            arg_ptr(&mut s_s2),
            arg_ptr(&mut s_s3),
            arg_ptr(&mut eps_f),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut sin_sign),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_rope_rms_norm_fwd128` and `fire_cuda_rope_rms_norm_fwd`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let cos_bytes = cos_buf.read_to_host_bytes()?;
            let sin_bytes = sin_buf.read_to_host_bytes()?;
            mock_rope_rms_norm_fwd_one(
                x_buf, &x, &cos_bytes, cos.offset, c_st, &sin_bytes, sin.offset, s_st, dims, eps,
                scale, sin_sign, dtype_code, &mut out, &mut rstd,
            )?;
        }
        Ok((out, rstd))
    }

    /// Runs fused half-split RoPE + unweighted RMSNorm + scale backward on CUDA from saved output `y`
    /// and saved `rstd`, supporting strided `grad_out` (such as transposed SDPA gradients) with zero copy.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rope_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        y: TensorView<'_>,
        rstd: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        scale: f32,
        conj: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_rope_rms_norm_backward";
        let dims = validate_4d_even_dims(&y, OP, "y")?;
        if grad_out.shape != y.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} != y shape {}",
                grad_out.shape, y.shape
            )));
        }
        if grad_out.dtype != y.dtype || cos.dtype != y.dtype || sin.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, y={}, cos={}, sin={}",
                grad_out.dtype, y.dtype, cos.dtype, sin.dtype
            )));
        }
        if rstd.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: rstd must be F32 on CUDA, got {}",
                rstd.dtype
            )));
        }
        let rows = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: row count overflow")))?;
        if rstd.shape.checked_numel()? != rows {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rstd numel {} != rows {rows}",
                rstd.shape
            )));
        }
        if cos.shape != sin.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos shape {} != sin shape {}",
                cos.shape, sin.shape
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite, got {scale}"
            )));
        }
        let mut dtype_code = cuda_nanochat_float_dtype_code(y.dtype)?;
        let c_st = resolve_rope_cos_sin_4d_strides(&dims, &cos, OP, "cos")?;
        let s_st = resolve_rope_cos_sin_4d_strides(&dims, &sin, OP, "sin")?;
        let go_buf = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let y_buf = self.require_cuda_buf_nc(&y, OP, "y")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(go_buf, &grad_out, OP, "grad_out")?;
        validate_strided_cuda_bounds(y_buf, &y, OP, "y")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;
        let (rstd_ref, rstd_off_sz) = self.ensure_contiguous_cuda_nc(rstd, OP, "rstd")?;

        let numel = rows
            .checked_mul(dims[3])
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))?;
        let mut grad_x = self.pool.alloc_uninit(checked_elem_bytes(
            numel,
            y.dtype.byte_size(),
            OP,
            "grad_x",
        )?)?;
        if numel == 0 {
            return Ok(grad_x);
        }

        let go_st = grad_out.strides.as_slice();
        let y_st = y.strides.as_slice();
        let mut go_ptr = go_buf.device_ptr();
        let mut y_ptr = y_buf.device_ptr();
        let mut rstd_ptr = rstd_ref.device_ptr();
        let mut cos_ptr = cos_buf.device_ptr();
        let mut sin_ptr = sin_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut go_off = checked_u64(grad_out.offset, OP, "go_off")?;
        let mut y_off = checked_u64(y.offset, OP, "y_off")?;
        let mut rstd_off = checked_u64(rstd_off_sz, OP, "rstd_off")?;
        let mut cos_off = checked_u64(cos.offset, OP, "cos_off")?;
        let mut sin_off = checked_u64(sin.offset, OP, "sin_off")?;
        let mut d0 = checked_u64(dims[0], OP, "d0")?;
        let mut d1 = checked_u64(dims[1], OP, "d1")?;
        let mut d2 = checked_u64(dims[2], OP, "d2")?;
        let mut dim = checked_u64(dims[3], OP, "dim")?;
        let mut go_s0 = checked_u64(go_st[0], OP, "go_s0")?;
        let mut go_s1 = checked_u64(go_st[1], OP, "go_s1")?;
        let mut go_s2 = checked_u64(go_st[2], OP, "go_s2")?;
        let mut go_s3 = checked_u64(go_st[3], OP, "go_s3")?;
        let mut y_s0 = checked_u64(y_st[0], OP, "y_s0")?;
        let mut y_s1 = checked_u64(y_st[1], OP, "y_s1")?;
        let mut y_s2 = checked_u64(y_st[2], OP, "y_s2")?;
        let mut y_s3 = checked_u64(y_st[3], OP, "y_s3")?;
        let mut c_s0 = checked_u64(c_st[0], OP, "c_s0")?;
        let mut c_s1 = checked_u64(c_st[1], OP, "c_s1")?;
        let mut c_s2 = checked_u64(c_st[2], OP, "c_s2")?;
        let mut c_s3 = checked_u64(c_st[3], OP, "c_s3")?;
        let mut s_s0 = checked_u64(s_st[0], OP, "s_s0")?;
        let mut s_s1 = checked_u64(s_st[1], OP, "s_s1")?;
        let mut s_s2 = checked_u64(s_st[2], OP, "s_s2")?;
        let mut s_s3 = checked_u64(s_st[3], OP, "s_s3")?;
        let mut scale_f = scale;
        let mut sin_sign: f32 = if conj { 1.0 } else { -1.0 };

        let warp128 = dims[3] == 128
            && scale != 0.0
            && (1.0f32 / scale).is_finite()
            && go_st[3] == 1
            && y_st[3] == 1
            && c_st[3] == 1
            && s_st[3] == 1;
        let (kernel, blocks) = if warp128 {
            (
                "fire_cuda_rope_rms_norm_bwd128",
                rows.div_ceil((BLOCK_1D / 32) as usize),
            )
        } else {
            ("fire_cuda_rope_rms_norm_bwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut y_ptr),
            arg_ptr(&mut rstd_ptr),
            arg_ptr(&mut cos_ptr),
            arg_ptr(&mut sin_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut y_off),
            arg_ptr(&mut rstd_off),
            arg_ptr(&mut cos_off),
            arg_ptr(&mut sin_off),
            arg_ptr(&mut d0),
            arg_ptr(&mut d1),
            arg_ptr(&mut d2),
            arg_ptr(&mut dim),
            arg_ptr(&mut go_s0),
            arg_ptr(&mut go_s1),
            arg_ptr(&mut go_s2),
            arg_ptr(&mut go_s3),
            arg_ptr(&mut y_s0),
            arg_ptr(&mut y_s1),
            arg_ptr(&mut y_s2),
            arg_ptr(&mut y_s3),
            arg_ptr(&mut c_s0),
            arg_ptr(&mut c_s1),
            arg_ptr(&mut c_s2),
            arg_ptr(&mut c_s3),
            arg_ptr(&mut s_s0),
            arg_ptr(&mut s_s1),
            arg_ptr(&mut s_s2),
            arg_ptr(&mut s_s3),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut sin_sign),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_rope_rms_norm_bwd128` and `fire_cuda_rope_rms_norm_bwd`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let cos_bytes = cos_buf.read_to_host_bytes()?;
            let sin_bytes = sin_buf.read_to_host_bytes()?;
            mock_rope_rms_norm_bwd_one(
                go_buf,
                &grad_out,
                y_buf,
                &y,
                rstd_ref.as_buf(),
                rstd_off_sz,
                &cos_bytes,
                cos.offset,
                c_st,
                &sin_bytes,
                sin.offset,
                s_st,
                dims,
                scale,
                sin_sign,
                dtype_code,
                &mut grad_x,
            )?;
        }
        Ok(grad_x)
    }

    /// Runs dual Q+K half-split RoPE + unweighted RMSNorm + scale forward in 1 launch when
    /// `D == 128`, `s3 == 1`, and head-broadcast `cos`/`sin` (`c_s2 == s_s2 == 0`), returning
    /// `(yq, yk, rstd_q, rstd_k)`. Falls back to two `run_rope_rms_norm` launches otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qk_rope_rms_norm(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        eps: f32,
        scale_q: f32,
        scale_k: f32,
        conj: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_qk_rope_rms_norm";
        let layout = (eps.is_finite() && eps >= 0.0 && scale_q.is_finite() && scale_k.is_finite())
            .then(|| try_qk_rope_fast_layout(&q, &k, &cos, &sin, OP))
            .flatten();
        let Some((q_dims, k_dims, c_st_q, s_st_q, c_st_k, s_st_k)) = layout else {
            let (yq, rstd_q) = self.run_rope_rms_norm(q, cos, sin, eps, scale_q, conj)?;
            let (yk, rstd_k) = self.run_rope_rms_norm(k, cos, sin, eps, scale_k, conj)?;
            return Ok((yq, yk, rstd_q, rstd_k));
        };

        let mut dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        let q_buf = self.require_cuda_buf_nc(&q, OP, "q")?;
        let k_buf = self.require_cuda_buf_nc(&k, OP, "k")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(q_buf, &q, OP, "q")?;
        validate_strided_cuda_bounds(k_buf, &k, OP, "k")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;

        let (bt_total, rows_q, rows_k, numel_q, numel_k) = checked_qk_counts(q_dims, k_dims, OP)?;
        let eb = q.dtype.byte_size();
        let mut yq = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_q, eb, OP, "yq")?)?;
        let mut yk = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_k, eb, OP, "yk")?)?;
        let mut rstd_q = self
            .pool
            .alloc_uninit(checked_elem_bytes(rows_q, 4, OP, "rstd_q")?)?;
        let mut rstd_k = self
            .pool
            .alloc_uninit(checked_elem_bytes(rows_k, 4, OP, "rstd_k")?)?;
        if numel_q == 0 && numel_k == 0 {
            return Ok((yq, yk, rstd_q, rstd_k));
        }

        let (qs, ks) = (q.strides.as_slice(), k.strides.as_slice());
        let sin_sign: f32 = if conj { 1.0 } else { -1.0 };
        let mut u: [u64; 26] = [
            q_buf.device_ptr(),
            k_buf.device_ptr(),
            cos_buf.device_ptr(),
            sin_buf.device_ptr(),
            yq.device_ptr(),
            yk.device_ptr(),
            rstd_q.device_ptr(),
            rstd_k.device_ptr(),
            checked_u64(q.offset, OP, "q_off")?,
            checked_u64(k.offset, OP, "k_off")?,
            checked_u64(cos.offset, OP, "cos_off")?,
            checked_u64(sin.offset, OP, "sin_off")?,
            checked_u64(q_dims[0], OP, "b_dim")?,
            checked_u64(q_dims[1], OP, "t_dim")?,
            checked_u64(q_dims[2], OP, "h_q")?,
            checked_u64(k_dims[2], OP, "h_k")?,
            checked_u64(qs[0], OP, "q_s0")?,
            checked_u64(qs[1], OP, "q_s1")?,
            checked_u64(qs[2], OP, "q_s2")?,
            checked_u64(ks[0], OP, "k_s0")?,
            checked_u64(ks[1], OP, "k_s1")?,
            checked_u64(ks[2], OP, "k_s2")?,
            checked_u64(c_st_q[0], OP, "c_s0")?,
            checked_u64(c_st_q[1], OP, "c_s1")?,
            checked_u64(s_st_q[0], OP, "s_s0")?,
            checked_u64(s_st_q[1], OP, "s_s1")?,
        ];
        let mut f = [eps, scale_q, scale_k, sin_sign];
        let mut args = [std::ptr::null_mut(); 31];
        fill_u64_args(&mut args[..26], &mut u);
        for (slot, val) in args[26..30].iter_mut().zip(f.iter_mut()) {
            *slot = arg_ptr(val);
        }
        args[30] = arg_ptr(&mut dtype_code);

        let grid = grid_rows_strided(bt_total.div_ceil((BLOCK_1D / 32) as usize), OP)?;
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_qk_rope_rms_norm_fwd128` (31 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_qk_rope_rms_norm_fwd128",
                CUDA_QK_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let (cb, sb) = (cos_buf.read_to_host_bytes()?, sin_buf.read_to_host_bytes()?);
            if numel_q > 0 {
                mock_rope_rms_norm_fwd_one(
                    q_buf,
                    &q,
                    &cb,
                    cos.offset,
                    c_st_q,
                    &sb,
                    sin.offset,
                    s_st_q,
                    q_dims,
                    eps,
                    scale_q,
                    sin_sign,
                    dtype_code,
                    &mut yq,
                    &mut rstd_q,
                )?;
            }
            if numel_k > 0 {
                mock_rope_rms_norm_fwd_one(
                    k_buf,
                    &k,
                    &cb,
                    cos.offset,
                    c_st_k,
                    &sb,
                    sin.offset,
                    s_st_k,
                    k_dims,
                    eps,
                    scale_k,
                    sin_sign,
                    dtype_code,
                    &mut yk,
                    &mut rstd_k,
                )?;
            }
        }
        Ok((yq, yk, rstd_q, rstd_k))
    }

    /// Runs dual Q+K half-split RoPE + unweighted RMSNorm + scale backward in 1 launch when
    /// `D == 128`, `s3 == 1`, non-zero scales, and head-broadcast `cos`/`sin` (`c_s2 == s_s2 == 0`),
    /// returning `(dq, dk)`. Falls back to two `run_rope_rms_norm_backward` launches otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qk_rope_rms_norm_backward(
        &self,
        gq: TensorView<'_>,
        gk: TensorView<'_>,
        yq: TensorView<'_>,
        yk: TensorView<'_>,
        rstd_q: TensorView<'_>,
        rstd_k: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        scale_q: f32,
        scale_k: f32,
        conj: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_qk_rope_rms_norm_backward";
        let (gq_st, gk_st) = (gq.strides.as_slice(), gk.strides.as_slice());
        let bwd_ok = gq.shape == yq.shape
            && gk.shape == yk.shape
            && gq_st.len() == 4
            && gk_st.len() == 4
            && gq_st[3] == 1
            && gk_st[3] == 1
            && gq.dtype == yq.dtype
            && gk.dtype == yk.dtype
            && rstd_q.dtype == DType::F32
            && rstd_k.dtype == DType::F32
            && scale_q.is_finite()
            && scale_k.is_finite()
            && scale_q != 0.0
            && scale_k != 0.0
            && (1.0f32 / scale_q).is_finite()
            && (1.0f32 / scale_k).is_finite();
        let layout = bwd_ok
            .then(|| try_qk_rope_fast_layout(&yq, &yk, &cos, &sin, OP))
            .flatten();
        let Some((yq_dims, yk_dims, c_st_q, s_st_q, c_st_k, s_st_k)) = layout else {
            let dq = self.run_rope_rms_norm_backward(gq, yq, rstd_q, cos, sin, scale_q, conj)?;
            let dk = self.run_rope_rms_norm_backward(gk, yk, rstd_k, cos, sin, scale_k, conj)?;
            return Ok((dq, dk));
        };

        let (bt_total, rows_q, rows_k, numel_q, numel_k) = checked_qk_counts(yq_dims, yk_dims, OP)?;
        if rstd_q.shape.checked_numel()? != rows_q {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rstd_q numel {} != rows_q {rows_q}",
                rstd_q.shape
            )));
        }
        if rstd_k.shape.checked_numel()? != rows_k {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rstd_k numel {} != rows_k {rows_k}",
                rstd_k.shape
            )));
        }

        let mut dtype_code = cuda_nanochat_float_dtype_code(yq.dtype)?;
        let gq_buf = self.require_cuda_buf_nc(&gq, OP, "gq")?;
        let gk_buf = self.require_cuda_buf_nc(&gk, OP, "gk")?;
        let yq_buf = self.require_cuda_buf_nc(&yq, OP, "yq")?;
        let yk_buf = self.require_cuda_buf_nc(&yk, OP, "yk")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(gq_buf, &gq, OP, "gq")?;
        validate_strided_cuda_bounds(gk_buf, &gk, OP, "gk")?;
        validate_strided_cuda_bounds(yq_buf, &yq, OP, "yq")?;
        validate_strided_cuda_bounds(yk_buf, &yk, OP, "yk")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;
        let (rq_ref, rq_off_sz) = self.ensure_contiguous_cuda_nc(rstd_q, OP, "rstd_q")?;
        let (rk_ref, rk_off_sz) = self.ensure_contiguous_cuda_nc(rstd_k, OP, "rstd_k")?;

        let eb = yq.dtype.byte_size();
        let mut dq = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_q, eb, OP, "dq")?)?;
        let mut dk = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_k, eb, OP, "dk")?)?;
        if numel_q == 0 && numel_k == 0 {
            return Ok((dq, dk));
        }

        let (yq_st, yk_st) = (yq.strides.as_slice(), yk.strides.as_slice());
        let sin_sign: f32 = if conj { 1.0 } else { -1.0 };
        let mut u: [u64; 38] = [
            gq_buf.device_ptr(),
            gk_buf.device_ptr(),
            yq_buf.device_ptr(),
            yk_buf.device_ptr(),
            rq_ref.device_ptr(),
            rk_ref.device_ptr(),
            cos_buf.device_ptr(),
            sin_buf.device_ptr(),
            dq.device_ptr(),
            dk.device_ptr(),
            checked_u64(gq.offset, OP, "gq_off")?,
            checked_u64(gk.offset, OP, "gk_off")?,
            checked_u64(yq.offset, OP, "yq_off")?,
            checked_u64(yk.offset, OP, "yk_off")?,
            checked_u64(rq_off_sz, OP, "rstd_q_off")?,
            checked_u64(rk_off_sz, OP, "rstd_k_off")?,
            checked_u64(cos.offset, OP, "cos_off")?,
            checked_u64(sin.offset, OP, "sin_off")?,
            checked_u64(yq_dims[0], OP, "b_dim")?,
            checked_u64(yq_dims[1], OP, "t_dim")?,
            checked_u64(yq_dims[2], OP, "h_q")?,
            checked_u64(yk_dims[2], OP, "h_k")?,
            checked_u64(gq_st[0], OP, "gq_s0")?,
            checked_u64(gq_st[1], OP, "gq_s1")?,
            checked_u64(gq_st[2], OP, "gq_s2")?,
            checked_u64(gk_st[0], OP, "gk_s0")?,
            checked_u64(gk_st[1], OP, "gk_s1")?,
            checked_u64(gk_st[2], OP, "gk_s2")?,
            checked_u64(yq_st[0], OP, "yq_s0")?,
            checked_u64(yq_st[1], OP, "yq_s1")?,
            checked_u64(yq_st[2], OP, "yq_s2")?,
            checked_u64(yk_st[0], OP, "yk_s0")?,
            checked_u64(yk_st[1], OP, "yk_s1")?,
            checked_u64(yk_st[2], OP, "yk_s2")?,
            checked_u64(c_st_q[0], OP, "c_s0")?,
            checked_u64(c_st_q[1], OP, "c_s1")?,
            checked_u64(s_st_q[0], OP, "s_s0")?,
            checked_u64(s_st_q[1], OP, "s_s1")?,
        ];
        let mut f = [scale_q, scale_k, sin_sign];
        let mut args = [std::ptr::null_mut(); 42];
        fill_u64_args(&mut args[..38], &mut u);
        for (slot, val) in args[38..41].iter_mut().zip(f.iter_mut()) {
            *slot = arg_ptr(val);
        }
        args[41] = arg_ptr(&mut dtype_code);

        let grid = grid_rows_strided(bt_total.div_ceil((BLOCK_1D / 32) as usize), OP)?;
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_qk_rope_rms_norm_bwd128` (42 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_qk_rope_rms_norm_bwd128",
                CUDA_QK_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let (cb, sb) = (cos_buf.read_to_host_bytes()?, sin_buf.read_to_host_bytes()?);
            if numel_q > 0 {
                mock_rope_rms_norm_bwd_one(
                    gq_buf,
                    &gq,
                    yq_buf,
                    &yq,
                    rq_ref.as_buf(),
                    rq_off_sz,
                    &cb,
                    cos.offset,
                    c_st_q,
                    &sb,
                    sin.offset,
                    s_st_q,
                    yq_dims,
                    scale_q,
                    sin_sign,
                    dtype_code,
                    &mut dq,
                )?;
            }
            if numel_k > 0 {
                mock_rope_rms_norm_bwd_one(
                    gk_buf,
                    &gk,
                    yk_buf,
                    &yk,
                    rk_ref.as_buf(),
                    rk_off_sz,
                    &cb,
                    cos.offset,
                    c_st_k,
                    &sb,
                    sin.offset,
                    s_st_k,
                    yk_dims,
                    scale_k,
                    sin_sign,
                    dtype_code,
                    &mut dk,
                )?;
            }
        }
        Ok((dq, dk))
    }

    /// Splits `[..., dq + dk + dv]` into contiguous `(q [..., dq], k [..., dk], v [..., dv])`
    /// in a single CUDA launch (`F16`/`BF16`/`F32`), using `uint4` when 16B-aligned.
    pub fn run_qkv_split_last_dim(
        &self,
        qkv: TensorView<'_>,
        dq: usize,
        dk: usize,
        dv: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_qkv_split_last_dim";
        let _ = cuda_nanochat_float_dtype_code(qkv.dtype)?;
        let dims = qkv.shape.dims();
        if dims.is_empty() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expects rank >= 1, got {}",
                qkv.shape
            )));
        }
        let elem_bytes = qkv.dtype.byte_size();
        let (d_total, dq_b, dk_b, dv_b) = qkv_slice_bytes(dq, dk, dv, elem_bytes, OP)?;
        let last_dim = dims[dims.len() - 1];
        if last_dim != d_total {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: last dim {last_dim} != dq+dk+dv ({dq}+{dk}+{dv}={d_total})"
            )));
        }
        let rows = dims[..dims.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: row count overflow")))?;
        let _ = self.require_cuda_buf_nc(&qkv, OP, "qkv")?;
        let (qkv_ref, qkv_off_sz) = self.ensure_contiguous_cuda_nc(qkv, OP, "qkv")?;

        let q_bytes = checked_elem_bytes(rows, dq_b, OP, "q")?;
        let k_bytes = checked_elem_bytes(rows, dk_b, OP, "k")?;
        let v_bytes = checked_elem_bytes(rows, dv_b, OP, "v")?;
        let mut q_out = self.pool.alloc_uninit(q_bytes)?;
        let mut k_out = self.pool.alloc_uninit(k_bytes)?;
        let mut v_out = self.pool.alloc_uninit(v_bytes)?;
        if rows == 0 || d_total == 0 {
            return Ok((q_out, k_out, v_out));
        }

        let qkv_bo_sz = checked_elem_bytes(qkv_off_sz, elem_bytes, OP, "qkv_byte_off")?;
        let qkv_bo = checked_u64(qkv_bo_sz, OP, "qkv_byte_off")?;
        let (qkv_ptr, q_ptr, k_ptr, v_ptr) = (
            qkv_ref.device_ptr(),
            q_out.device_ptr(),
            k_out.device_ptr(),
            v_out.device_ptr(),
        );
        let vec16_ok = dq_b.is_multiple_of(16)
            && dk_b.is_multiple_of(16)
            && dv_b.is_multiple_of(16)
            && qkv_ptr.wrapping_add(qkv_bo).is_multiple_of(16)
            && (dq_b == 0 || q_ptr.is_multiple_of(16))
            && (dk_b == 0 || k_ptr.is_multiple_of(16))
            && (dv_b == 0 || v_ptr.is_multiple_of(16));
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut use_vec16 = i32::from(vec16_ok);
        let total_u = if vec16_ok {
            (dq_b + dk_b + dv_b) / 16
        } else {
            d_total
        };
        let (grid, block) = qkv_grid_block(rows, total_u, OP)?;

        let mut u: [u64; 9] = [
            qkv_ptr,
            q_ptr,
            k_ptr,
            v_ptr,
            qkv_bo,
            checked_u64(rows, OP, "rows")?,
            checked_u64(dq_b, OP, "dq_bytes")?,
            checked_u64(dk_b, OP, "dk_bytes")?,
            checked_u64(dv_b, OP, "dv_bytes")?,
        ];
        let mut args = [std::ptr::null_mut(); 11];
        fill_u64_args(&mut args[..9], &mut u);
        args[9] = arg_ptr(&mut eb_u32);
        args[10] = arg_ptr(&mut use_vec16);
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_qkv_split_last_dim` (11 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_qkv_split_last_dim",
                CUDA_QKV_SPLIT_PACK_SRC,
                &[],
                grid,
                block,
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src = qkv_ref.as_buf().read_to_host_bytes()?;
            let tot_b = dq_b + dk_b + dv_b;
            let (mut qh, mut kh, mut vh) =
                (vec![0u8; q_bytes], vec![0u8; k_bytes], vec![0u8; v_bytes]);
            for r in 0..rows {
                let s = qkv_bo_sz + r * tot_b;
                if dq_b > 0 {
                    qh[r * dq_b..(r + 1) * dq_b].copy_from_slice(&src[s..s + dq_b]);
                }
                if dk_b > 0 {
                    kh[r * dk_b..(r + 1) * dk_b].copy_from_slice(&src[s + dq_b..s + dq_b + dk_b]);
                }
                if dv_b > 0 {
                    vh[r * dv_b..(r + 1) * dv_b].copy_from_slice(&src[s + dq_b + dk_b..s + tot_b]);
                }
            }
            if q_bytes > 0 {
                q_out.write_from_host_bytes(&qh)?;
            }
            if k_bytes > 0 {
                k_out.write_from_host_bytes(&kh)?;
            }
            if v_bytes > 0 {
                v_out.write_from_host_bytes(&vh)?;
            }
        }
        Ok((q_out, k_out, v_out))
    }

    /// Packs optional `(gq, gk, gv)` gradients into a single `[rows, dq + dk + dv]` buffer in one
    /// CUDA launch (`F16`/`BF16`/`F32`), zero-filling any `None` slice.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qkv_pack_last_dim(
        &self,
        gq: Option<TensorView<'_>>,
        gk: Option<TensorView<'_>>,
        gv: Option<TensorView<'_>>,
        rows: usize,
        dq: usize,
        dk: usize,
        dv: usize,
        dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_qkv_pack_last_dim";
        let _ = cuda_nanochat_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        let (d_total, dq_b, dk_b, dv_b) = qkv_slice_bytes(dq, dk, dv, elem_bytes, OP)?;
        let out_bytes = checked_elem_bytes(
            rows.checked_mul(d_total).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: rows*d_total overflow"))
            })?,
            elem_bytes,
            OP,
            "dqkv",
        )?;

        for (opt, dim, label) in [(gq, dq, "gq"), (gk, dk, "gk"), (gv, dv, "gv")] {
            let expected = rows.checked_mul(dim).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: rows*{label}_dim overflow"))
            })?;
            if let Some(view) = opt {
                if view.dtype != dtype {
                    return Err(FireError::DTypeMismatch(format!(
                        "{OP}: '{label}' dtype {} != expected {dtype}",
                        view.dtype
                    )));
                }
                let _ = self.require_cuda_buf_nc(&view, OP, label)?;
                let got = view.shape.checked_numel()?;
                if got != expected || !has_rows_dim_split(view.shape.dims(), rows, dim) {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: '{label}' shape {} incompatible with [{rows}, {dim}]",
                        view.shape
                    )));
                }
            }
        }
        if rows == 0 || d_total == 0 || (gq.is_none() && gk.is_none() && gv.is_none()) {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let gq_c = gq
            .filter(|_| dq > 0)
            .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "gq"))
            .transpose()?;
        let gk_c = gk
            .filter(|_| dk > 0)
            .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "gk"))
            .transpose()?;
        let gv_c = gv
            .filter(|_| dv > 0)
            .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "gv"))
            .transpose()?;
        if gq_c.is_none() && gk_c.is_none() && gv_c.is_none() {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let (gq_ptr, gq_off_sz) = gq_c
            .as_ref()
            .map_or((0u64, 0usize), |(b, o)| (b.device_ptr(), *o));
        let (gk_ptr, gk_off_sz) = gk_c
            .as_ref()
            .map_or((0u64, 0usize), |(b, o)| (b.device_ptr(), *o));
        let (gv_ptr, gv_off_sz) = gv_c
            .as_ref()
            .map_or((0u64, 0usize), |(b, o)| (b.device_ptr(), *o));
        let out_ptr = out.device_ptr();
        let gq_bo_sz = checked_elem_bytes(gq_off_sz, elem_bytes, OP, "gq_byte_off")?;
        let gk_bo_sz = checked_elem_bytes(gk_off_sz, elem_bytes, OP, "gk_byte_off")?;
        let gv_bo_sz = checked_elem_bytes(gv_off_sz, elem_bytes, OP, "gv_byte_off")?;
        let (gq_bo, gk_bo, gv_bo) = (
            checked_u64(gq_bo_sz, OP, "gq_byte_off")?,
            checked_u64(gk_bo_sz, OP, "gk_byte_off")?,
            checked_u64(gv_bo_sz, OP, "gv_byte_off")?,
        );

        let vec16_ok = dq_b.is_multiple_of(16)
            && dk_b.is_multiple_of(16)
            && dv_b.is_multiple_of(16)
            && out_ptr.is_multiple_of(16)
            && (gq_ptr == 0 || gq_ptr.wrapping_add(gq_bo).is_multiple_of(16))
            && (gk_ptr == 0 || gk_ptr.wrapping_add(gk_bo).is_multiple_of(16))
            && (gv_ptr == 0 || gv_ptr.wrapping_add(gv_bo).is_multiple_of(16));
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut use_vec16 = i32::from(vec16_ok);
        let total_u = if vec16_ok {
            (dq_b + dk_b + dv_b) / 16
        } else {
            d_total
        };
        let (grid, block) = qkv_grid_block(rows, total_u, OP)?;

        let mut u: [u64; 11] = [
            gq_ptr,
            gk_ptr,
            gv_ptr,
            out_ptr,
            gq_bo,
            gk_bo,
            gv_bo,
            checked_u64(rows, OP, "rows")?,
            checked_u64(dq_b, OP, "dq_bytes")?,
            checked_u64(dk_b, OP, "dk_bytes")?,
            checked_u64(dv_b, OP, "dv_bytes")?,
        ];
        let mut args = [std::ptr::null_mut(); 13];
        fill_u64_args(&mut args[..11], &mut u);
        args[11] = arg_ptr(&mut eb_u32);
        args[12] = arg_ptr(&mut use_vec16);
        // SAFETY: All non-null buffers belong to `self.pool` with validated capacities; null input
        // pointers trigger zero-fill; `args` matches `fire_cuda_qkv_pack_last_dim` (13 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_qkv_pack_last_dim",
                CUDA_QKV_SPLIT_PACK_SRC,
                &[],
                grid,
                block,
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let gqb = gq_c
                .as_ref()
                .map(|(b, _)| b.as_buf().read_to_host_bytes())
                .transpose()?;
            let gkb = gk_c
                .as_ref()
                .map(|(b, _)| b.as_buf().read_to_host_bytes())
                .transpose()?;
            let gvb = gv_c
                .as_ref()
                .map(|(b, _)| b.as_buf().read_to_host_bytes())
                .transpose()?;
            let tot_b = dq_b + dk_b + dv_b;
            let mut out_host = vec![0u8; out_bytes];
            for r in 0..rows {
                let d = r * tot_b;
                if let Some(ref qb) = gqb {
                    let s = gq_bo_sz + r * dq_b;
                    out_host[d..d + dq_b].copy_from_slice(&qb[s..s + dq_b]);
                }
                if let Some(ref kb) = gkb {
                    let s = gk_bo_sz + r * dk_b;
                    out_host[d + dq_b..d + dq_b + dk_b].copy_from_slice(&kb[s..s + dk_b]);
                }
                if let Some(ref vb) = gvb {
                    let s = gv_bo_sz + r * dv_b;
                    out_host[d + dq_b + dk_b..d + tot_b].copy_from_slice(&vb[s..s + dv_b]);
                }
            }
            out.write_from_host_bytes(&out_host)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod qk_qkv_tests {
    use fire_types::{DType, FireResult, Shape, Strides};

    use super::{CUDA_QKV_SPLIT_PACK_SRC, CUDA_QK_ROPE_RMS_NORM_SRC};
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::{StorageBuffer, TensorView};

    #[test]
    fn qk_rope_and_qkv_cuda_source_contract() {
        for (src, name, expected_params) in [
            (
                CUDA_QK_ROPE_RMS_NORM_SRC,
                "fire_cuda_qk_rope_rms_norm_fwd128",
                31usize,
            ),
            (
                CUDA_QK_ROPE_RMS_NORM_SRC,
                "fire_cuda_qk_rope_rms_norm_bwd128",
                42usize,
            ),
            (
                CUDA_QKV_SPLIT_PACK_SRC,
                "fire_cuda_qkv_split_last_dim",
                11usize,
            ),
            (
                CUDA_QKV_SPLIT_PACK_SRC,
                "fire_cuda_qkv_pack_last_dim",
                13usize,
            ),
        ] {
            assert!(!src.contains("#include"));
            assert!(!name.contains("fused"));
            let sig = format!(r#"extern "C" __global__ void {name}("#);
            let pos = src
                .find(&sig)
                .unwrap_or_else(|| panic!("missing signature '{sig}'"));
            let after = &src[pos + sig.len()..];
            let close = after
                .find(')')
                .unwrap_or_else(|| panic!("missing ')' for '{name}'"));
            assert_eq!(after[..close].split(',').count(), expected_params);
        }
    }

    fn tv<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn qk_rope_rms_norm_gqa_and_strided_bwd_match_single_launch_count() -> FireResult<()> {
        let ctx = new_mock_cuda_context(952)?;
        let (b, t, hq, hk, d) = (2usize, 3usize, 4usize, 2usize, 128usize);
        let (q_sh, k_sh, cs_sh) = (
            Shape::new(&[b, t, hq, d]),
            Shape::new(&[b, t, hk, d]),
            Shape::new(&[1, t, 1, d / 2]),
        );
        let (q_st, k_st, cs_st) = (
            Strides::contiguous(&q_sh),
            Strides::contiguous(&k_sh),
            Strides::contiguous(&cs_sh),
        );
        let mk = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .map(|i| (((i * 7 + seed) % 19) as f32 - 9.0) * 0.125)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        let q_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hq * d, 1))?);
        let k_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hk * d, 5))?);
        let cos_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(t * (d / 2), 9))?);
        let sin_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(t * (d / 2), 13))?);
        let (qv, kv, cv, sv) = (
            tv(&q_sb, &q_sh, &q_st, DType::F32),
            tv(&k_sb, &k_sh, &k_st, DType::F32),
            tv(&cos_sb, &cs_sh, &cs_st, DType::F32),
            tv(&sin_sb, &cs_sh, &cs_st, DType::F32),
        );

        assert!(super::try_qk_rope_fast_layout(&qv, &kv, &cv, &sv, "test").is_some());
        let before_fwd = mock_cuda_launch_count();
        let (yq, yk, rq, rk) = ctx.run_qk_rope_rms_norm(qv, kv, cv, sv, 1e-6, 1.1, 0.9, true)?;
        assert!(mock_cuda_launch_count() > before_fwd);

        let (yq_ref, rq_ref) = ctx.run_rope_rms_norm(qv, cv, sv, 1e-6, 1.1, true)?;
        let (yk_ref, rk_ref) = ctx.run_rope_rms_norm(kv, cv, sv, 1e-6, 0.9, true)?;
        assert_eq!(yq.read_to_host_bytes()?, yq_ref.read_to_host_bytes()?);
        assert_eq!(yk.read_to_host_bytes()?, yk_ref.read_to_host_bytes()?);
        assert_eq!(rq.read_to_host_bytes()?, rq_ref.read_to_host_bytes()?);
        assert_eq!(rk.read_to_host_bytes()?, rk_ref.read_to_host_bytes()?);

        // Strided gq/gk matching transposed [B, H, T, D] -> [B, T, H, D] with s3 == 1.
        let gq_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hq * d, 17))?);
        let gk_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hk * d, 23))?);
        let gq_st = Strides::new(&[hq * t * d, d, t * d, 1]);
        let gk_st = Strides::new(&[hk * t * d, d, t * d, 1]);
        let (yq_sb, yk_sb) = (StorageBuffer::Cuda(yq), StorageBuffer::Cuda(yk));
        let (rq_sb, rk_sb) = (StorageBuffer::Cuda(rq), StorageBuffer::Cuda(rk));
        let (rq_sh, rk_sh) = (Shape::new(&[b, t, hq]), Shape::new(&[b, t, hk]));
        let (rq_st, rk_st) = (Strides::contiguous(&rq_sh), Strides::contiguous(&rk_sh));
        let gqv = tv(&gq_sb, &q_sh, &gq_st, DType::F32);
        let gkv = tv(&gk_sb, &k_sh, &gk_st, DType::F32);
        let yqv = tv(&yq_sb, &q_sh, &q_st, DType::F32);
        let ykv = tv(&yk_sb, &k_sh, &k_st, DType::F32);
        let rqv = tv(&rq_sb, &rq_sh, &rq_st, DType::F32);
        let rkv = tv(&rk_sb, &rk_sh, &rk_st, DType::F32);

        let before_bwd = mock_cuda_launch_count();
        let (dq, dk) = ctx
            .run_qk_rope_rms_norm_backward(gqv, gkv, yqv, ykv, rqv, rkv, cv, sv, 1.1, 0.9, true)?;
        assert!(mock_cuda_launch_count() > before_bwd);

        let dq_ref = ctx.run_rope_rms_norm_backward(gqv, yqv, rqv, cv, sv, 1.1, true)?;
        let dk_ref = ctx.run_rope_rms_norm_backward(gkv, ykv, rkv, cv, sv, 0.9, true)?;
        assert_eq!(dq.read_to_host_bytes()?, dq_ref.read_to_host_bytes()?);
        assert_eq!(dk.read_to_host_bytes()?, dk_ref.read_to_host_bytes()?);
        Ok(())
    }

    #[test]
    fn qkv_split_and_pack_roundtrip_and_zero_fill() -> FireResult<()> {
        let ctx = new_mock_cuda_context(953)?;
        let (rows, dq, dk, dv) = (3usize, 16usize, 8usize, 8usize);
        let d_total = dq + dk + dv;
        let raw_f16: Vec<u8> = (0..rows * d_total)
            .map(|i| DType::f32_to_f16_bits(i as f32 * 0.25))
            .flat_map(|b| b.to_le_bytes())
            .collect();
        let qkv_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw_f16)?);
        let qkv_sh = Shape::new(&[rows, d_total]);
        let qkv_st = Strides::contiguous(&qkv_sh);

        let (q, k, v) =
            ctx.run_qkv_split_last_dim(tv(&qkv_sb, &qkv_sh, &qkv_st, DType::F16), dq, dk, dv)?;
        let (q_sb, k_sb, v_sb) = (
            StorageBuffer::Cuda(q),
            StorageBuffer::Cuda(k),
            StorageBuffer::Cuda(v),
        );
        let (q_sh, k_sh, v_sh) = (
            Shape::new(&[rows, dq]),
            Shape::new(&[rows, dk]),
            Shape::new(&[rows, dv]),
        );
        let (q_st, k_st, v_st) = (
            Strides::contiguous(&q_sh),
            Strides::contiguous(&k_sh),
            Strides::contiguous(&v_sh),
        );
        let (qv, kv, vv) = (
            tv(&q_sb, &q_sh, &q_st, DType::F16),
            tv(&k_sb, &k_sh, &k_st, DType::F16),
            tv(&v_sb, &v_sh, &v_st, DType::F16),
        );

        let packed_all =
            ctx.run_qkv_pack_last_dim(Some(qv), Some(kv), Some(vv), rows, dq, dk, dv, DType::F16)?;
        assert_eq!(packed_all.read_to_host_bytes()?, raw_f16);

        let packed_partial =
            ctx.run_qkv_pack_last_dim(Some(qv), None, Some(vv), rows, dq, dk, dv, DType::F16)?;
        let got_partial = packed_partial.read_to_host_bytes()?;
        for r in 0..rows {
            let row_b = r * d_total * 2;
            assert_eq!(
                &got_partial[row_b..row_b + dq * 2],
                &raw_f16[row_b..row_b + dq * 2]
            );
            assert!(got_partial[row_b + dq * 2..row_b + (dq + dk) * 2]
                .iter()
                .all(|&b| b == 0));
            assert_eq!(
                &got_partial[row_b + (dq + dk) * 2..row_b + d_total * 2],
                &raw_f16[row_b + (dq + dk) * 2..row_b + d_total * 2]
            );
        }
        Ok(())
    }

    #[test]
    fn qkv_pack_rejects_misordered_layouts_and_subnormal_scale_avoids_nan() -> FireResult<()> {
        assert!(super::has_rows_dim_split(&[2, 3, 4, 16], 6, 64));
        assert!(super::has_rows_dim_split(&[16], 1, 16));
        assert!(super::has_rows_dim_split(&[0, 16], 0, 16));
        assert!(!super::has_rows_dim_split(&[], 1, 1));
        assert!(!super::has_rows_dim_split(&[2, 4, 3, 16], 6, 64));
        assert!(!super::has_rows_dim_split(&[16, 6], 6, 16));
        assert!(!super::has_rows_dim_split(&[16, 0], 0, 16));

        let ctx = new_mock_cuda_context(954)?;
        let bad_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(6 * 16 * 2)?);
        let bad_sh = Shape::new(&[16, 6]);
        let bad_st = Strides::contiguous(&bad_sh);
        let bad_v = tv(&bad_sb, &bad_sh, &bad_st, DType::F16);
        assert!(ctx
            .run_qkv_pack_last_dim(Some(bad_v), None, None, 6, 16, 8, 8, DType::F16)
            .is_err());

        let z_q = StorageBuffer::Cuda(ctx.alloc_zeroed(128 * 4)?);
        let z_r = StorageBuffer::Cuda(ctx.alloc_zeroed(4)?);
        let z_c = StorageBuffer::Cuda(ctx.alloc_zeroed(64 * 4)?);
        let (q_sh, r_sh, c_sh) = (
            Shape::new(&[1, 1, 1, 128]),
            Shape::new(&[1, 1, 1]),
            Shape::new(&[1, 1, 1, 64]),
        );
        let (q_st, r_st, c_st) = (
            Strides::contiguous(&q_sh),
            Strides::contiguous(&r_sh),
            Strides::contiguous(&c_sh),
        );
        let qv = tv(&z_q, &q_sh, &q_st, DType::F32);
        let rv = tv(&z_r, &r_sh, &r_st, DType::F32);
        let cv = tv(&z_c, &c_sh, &c_st, DType::F32);
        let (dq, dk) =
            ctx.run_qk_rope_rms_norm_backward(qv, qv, qv, qv, rv, rv, cv, cv, 1e-40, 1e-40, false)?;
        assert!(dq.read_to_host_bytes()?.iter().all(|&b| b == 0));
        assert!(dk.read_to_host_bytes()?.iter().all(|&b| b == 0));
        Ok(())
    }
}
