//! Standalone NVRTC CUDA C++ kernels for RMSNorm backward, residual fusions, analytical
//! unary backward, embeddings, RoPE, and strided in-place mutators.

use super::{cuda_broadcast2_meta_str, cuda_strided1_meta_str};
use crate::cuda::kernels::cuda_dtype_header_str;

// 5. Fused RMSNorm Backward (`fire_cuda_rms_norm_bwd`)

/// Standalone NVRTC shared-memory block-reduced `RMSNorm` backward kernel
/// (`fire_cuda_rms_norm_bwd`) computing `grad_x` and optional atomic `F32` `grad_weight` across
/// `F32`/`F16`/`BF16`.
pub const CUDA_NANOCHAT_RMS_NORM_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float4 fire_rms128_load(const unsigned char* p,
                                                    unsigned long long i, int dt) {
    if (dt == 0) return ((const float4*)p)[i];
    ushort4 h = ((const ushort4*)p)[i];
    return float4{fire_f16_to_f32(h.x), fire_f16_to_f32(h.y),
                  fire_f16_to_f32(h.z), fire_f16_to_f32(h.w)};
}

// Keep the scalar kernel's FP32 tree: first add columns 16, 8, 4
// apart across lanes, then 2, 1 within a lane, then 64, 32 across
// the four groups of eight lanes. Only lane 0's final sum is used.
__device__ __forceinline__ float fire_rms128_sum(float4 v) {
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
        v.x += __shfl_down_sync(0xffffffffu, v.x, d);
        v.y += __shfl_down_sync(0xffffffffu, v.y, d);
        v.z += __shfl_down_sync(0xffffffffu, v.z, d);
        v.w += __shfl_down_sync(0xffffffffu, v.w, d);
    }
    float s = (v.x + v.z) + (v.y + v.w);
    s += __shfl_down_sync(0xffffffffu, s, 16);
    s += __shfl_down_sync(0xffffffffu, s, 8);
    return __shfl_sync(0xffffffffu, s, 0);
}

extern "C" __global__ void fire_cuda_rms_norm_bwd128(
    const unsigned char* __restrict__ grad_out, const unsigned char* __restrict__ x,
    const unsigned char* weight, unsigned char* __restrict__ grad_x, float* grad_w_f32,
    unsigned long long go_off, unsigned long long x_off, unsigned long long w_off,
    unsigned long long rows, unsigned long long dim, float eps, int has_weight, int dt
) {
    unsigned lane = threadIdx.x & 31u;
    unsigned warps = blockDim.x >> 5;
    for (unsigned long long row = blockIdx.x * warps + (threadIdx.x >> 5);
         row < rows; row += gridDim.x * warps) {
        unsigned long long i = row * 32 + lane;
        float4 a = fire_rms128_load(x, (x_off >> 2) + i, dt);
        float4 g = fire_rms128_load(grad_out, (go_off >> 2) + i, dt);
        float sq = fire_rms128_sum(float4{a.x*a.x, a.y*a.y, a.z*a.z, a.w*a.w});
        float dot = fire_rms128_sum(float4{g.x*a.x, g.y*a.y, g.z*a.z, g.w*a.w});
        float r = rsqrtf(sq / 128.0f + eps);
        float c = dot * r * r / 128.0f;
        float4 dx = {r * (g.x - a.x*c), r * (g.y - a.y*c),
                     r * (g.z - a.z*c), r * (g.w - a.w*c)};
        if (dt == 0) {
            ((float4*)grad_x)[i] = dx;
        } else {
            ((ushort4*)grad_x)[i] = ushort4{fire_f32_to_f16(dx.x), fire_f32_to_f16(dx.y),
                                           fire_f32_to_f16(dx.z), fire_f32_to_f16(dx.w)};
        }
    }
}

extern "C" __global__ void fire_cuda_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_w_f32,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    __shared__ float s_sq[8];
    __shared__ float s_dot[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        unsigned long long row_base = r * dim;
        float local_sq = 0.0f;
        float local_dot = 0.0f;

        for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
            float xv = fire_load_elem(x, x_off + row_base + j, dtype_code);
            float dy = fire_load_elem(grad_out, go_off + row_base + j, dtype_code);
            float wv = (has_weight != 0) ? fire_load_elem(weight, w_off + j, dtype_code) : 1.0f;
            local_sq += xv * xv;
            local_dot += dy * wv * xv;
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0u) {
            s_sq[warp_id] = local_sq;
            s_dot[warp_id] = local_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float w_sq = (lane < 8u) ? s_sq[lane] : 0.0f;
            float w_dot = (lane < 8u) ? s_dot[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                w_sq += __shfl_down_sync(0xffffffffu, w_sq, off);
                w_dot += __shfl_down_sync(0xffffffffu, w_dot, off);
            }
            if (lane == 0u) {
                float rstd_val = rsqrtf(w_sq / (float)dim + eps);
                s_sq[0] = rstd_val;
                s_dot[0] = w_dot * rstd_val * rstd_val / (float)dim;
            }
        }
        __syncthreads();

        float rstd = s_sq[0];
        float c = s_dot[0];

        for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
            float xv = fire_load_elem(x, x_off + row_base + j, dtype_code);
            float dy = fire_load_elem(grad_out, go_off + row_base + j, dtype_code);
            float wv = (has_weight != 0) ? fire_load_elem(weight, w_off + j, dtype_code) : 1.0f;
            float dx = rstd * (dy * wv - xv * c);
            fire_store_elem(grad_x, row_base + j, dtype_code, dx);
            if (has_weight != 0) {
                atomicAdd(&grad_w_f32[j], dy * xv * rstd);
            }
        }
        __syncthreads();
    }
}
"#
);

// 6. Analytical Unary Backward (`fire_cuda_unary_bwd`)

/// D12: three columns per thread, matching the reduction order of fire_cuda_rms_norm.
pub const CUDA_RESIDUAL_RMS768_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_residual_rms768(
    const unsigned char* x, const unsigned char* branch, unsigned char* residual, unsigned char* normalized,
    unsigned long long xo, unsigned long long bo, unsigned long long rows,
    int x_dtype, int branch_dtype, int norm_dtype, float eps,
    const unsigned char* sx, unsigned long long sx_off, int sx_dtype,
    const unsigned char* sb, unsigned long long sb_off, int sb_dtype) {
    __shared__ float sums[8];
    unsigned int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float s_a = sx ? fire_load_elem(sx, sx_off, sx_dtype) : 1.f;
    float s_b = sb ? fire_load_elem(sb, sb_off, sb_dtype) : 1.f;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        float v[3], ss = 0.f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            unsigned long long i = row * 768 + t + j * 256;
            float a = fire_load_elem(x, xo + i, x_dtype);
            float b = fire_load_elem(branch, bo + i, branch_dtype);
            // Match the two eager FP32 products. Do not contract into FMA.
            v[j] = sx ? __fadd_rn(__fmul_rn(a, s_a), __fmul_rn(b, s_b)) : a + b;
            fire_store_elem(residual, i, x_dtype, v[j]);
            ss += v[j] * v[j];
        }
        for (int d = 16; d; d >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, d);
        if (!lane) sums[warp] = ss;
        __syncthreads();
        if (!warp) {
            float s = lane < 8 ? sums[lane] : 0.f;
            for (int d = 4; d; d >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, d);
            if (!lane) sums[0] = rsqrtf(s / 768.f + eps);
        }
        __syncthreads();
        float inv = sums[0];
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            fire_store_elem(normalized, row * 768 + t + j * 256, norm_dtype, v[j] * inv);
        __syncthreads();
    }
}

extern "C" __global__ void fire_residual_rms_norm(
    const unsigned char* x, const unsigned char* branch, unsigned char* residual, unsigned char* normalized,
    unsigned long long xo, unsigned long long bo, unsigned long long rows, unsigned long long dim,
    int x_dtype, int branch_dtype, int norm_dtype, float eps,
    const unsigned char* sx, unsigned long long sx_off, int sx_dtype,
    const unsigned char* sb, unsigned long long sb_off, int sb_dtype) {
    __shared__ float sums[8];
    unsigned int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float s_a = sx ? fire_load_elem(sx, sx_off, sx_dtype) : 1.f;
    float s_b = sb ? fire_load_elem(sb, sb_off, sb_dtype) : 1.f;
    for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long base = row * dim;
        float ss = 0.f;
        for (unsigned long long col = t; col < dim; col += 256ULL) {
            unsigned long long i = base + col;
            float a = fire_load_elem(x, xo + i, x_dtype);
            float b = fire_load_elem(branch, bo + i, branch_dtype);
            float val = sx ? __fadd_rn(__fmul_rn(a, s_a), __fmul_rn(b, s_b)) : a + b;
            fire_store_elem(residual, i, x_dtype, val);
            ss += val * val;
        }
        for (int d = 16; d; d >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, d);
        if (!lane) sums[warp] = ss;
        __syncthreads();
        if (!warp) {
            float s = lane < 8 ? sums[lane] : 0.f;
            for (int d = 4; d; d >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, d);
            if (!lane) sums[0] = rsqrtf(s / (float)dim + eps);
        }
        __syncthreads();
        float inv = sums[0];
        for (unsigned long long col = t; col < dim; col += 256ULL) {
            unsigned long long i = base + col;
            float val = fire_load_elem(residual, i, x_dtype);
            fire_store_elem(normalized, i, norm_dtype, val * inv);
        }
        __syncthreads();
    }
}
"#
);

/// Restore the scaled MLP projection in FP32 math. Null projection selects dProjection.
pub const CUDA_MLP_RESIDUAL_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_mlp_residual4(
    const unsigned char* stream, const unsigned char* projection, unsigned char* out,
    unsigned long long so, unsigned long long po, unsigned long long n,
    int stream_dtype, int projection_dtype, int out_dtype) {
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float x = fire_load_elem(stream, so + i, stream_dtype);
        if (projection) {
            float v = fire_load_elem(projection, po + i, projection_dtype);
            fire_store_elem(out, i, out_dtype, __fadd_rn(x, __fmul_rn(v, 4.f)));
        } else {
            fire_store_elem(out, i, out_dtype, __fmul_rn(x, 4.f));
        }
    }
}
"#
);

/// F16/BF16/F32 storage, FP32 intermediates. A null gradient selects the forward pass.
pub const CUDA_SCALED_RELU2_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_scaled_relu2(
    const unsigned char* x, const unsigned char* grad, unsigned char* out,
    unsigned long long xo, unsigned long long go, unsigned long long n,
    int dtype_code, float scale) {
    const unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float v = fire_load_elem(x, xo + i, dtype_code);
        // Preserve NaNs. d/dx (scale * relu(x))^2 = (2 * scale) * (scale * relu(x)).
        float h = v <= 0.f ? 0.f : v * scale;
        float y = grad ? (2.f * scale) * h * fire_load_elem(grad, go + i, dtype_code) : h * h;
        fire_store_elem(out, i, dtype_code, y);
    }
}
"#
);

/// Standalone NVRTC analytical unary backward kernel (`fire_cuda_unary_bwd`) covering all 32
/// [`crate::UnaryOp`] variants keyed by [`crate::cuda::kernels::cuda_unary_op_code`] across
/// `F32`/`F16`/`BF16`, matching `cpu::elementwise::run_unary_backward` NaN/±Inf edge cases.
pub const CUDA_NANOCHAT_UNARY_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_unary_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < n;
         idx += step) {
        float gv = fire_load_elem(grad_out, go_off + idx, dtype_code);
        float xv = fire_load_elem(x, x_off + idx, dtype_code);
        float res = 0.0f;
        switch (op_code) {
            case 0u: // Neg
                res = -gv;
                break;
            case 1u: // Abs
                if (isnan(xv)) res = __int_as_float(0x7FC00000);
                else if (xv > 0.0f) res = gv;
                else if (xv < 0.0f) res = -gv;
                else res = 0.0f;
                break;
            case 2u: // Exp
                res = gv * expf(xv);
                break;
            case 3u: // Log
                res = gv / xv;
                break;
            case 4u: // Sqrt
                res = gv / (2.0f * sqrtf(xv));
                break;
            case 5u: // Rsqrt
                res = -0.5f * gv / (xv * sqrtf(xv));
                break;
            case 6u: { // Silu: g * sig(x) * (1 + x * (1 - sig(x)))
                if (isinf(xv)) {
                    res = (xv > 0.0f) ? gv : (gv * 0.0f);
                } else {
                    float sig = 1.0f / (1.0f + expf(-xv));
                    res = gv * sig * (1.0f + xv * (1.0f - sig));
                }
                break;
            }
            case 7u: { // Gelu
                float cdf = 0.5f * (1.0f + erff(xv * 0.7071067811865475244f));
                float x_pdf = isinf(xv)
                    ? 0.0f
                    : (xv * expf(-0.5f * xv * xv) * 0.39894228040143267794f);
                res = gv * (cdf + x_pdf);
                break;
            }
            case 8u: // Relu (NaN <= 0.0f is false -> passes gv, matching CPU)
                res = (xv <= 0.0f) ? 0.0f : gv;
                break;
            case 9u: { // Tanh
                float t = tanhf(xv);
                res = gv * (1.0f - t * t);
                break;
            }
            case 10u: { // Sigmoid
                float s = 1.0f / (1.0f + expf(-xv));
                res = gv * s * (1.0f - s);
                break;
            }
            case 11u: // Sin
                res = gv * cosf(xv);
                break;
            case 12u: // Cos
                res = -gv * sinf(xv);
                break;
            case 13u: // Square
                res = 2.0f * xv * gv;
                break;
            case 14u: // Reciprocal
                res = -gv / (xv * xv);
                break;
            case 15u: // Asin
                res = gv / sqrtf(1.0f - xv * xv);
                break;
            case 16u: // Acos
                res = -gv / sqrtf(1.0f - xv * xv);
                break;
            case 17u: // Atan
                res = gv / (1.0f + xv * xv);
                break;
            case 18u: // Sinh
                res = gv * coshf(xv);
                break;
            case 19u: // Cosh
                res = gv * sinhf(xv);
                break;
            case 20u: // Erf
                res = gv * 1.1283791670955125739f * expf(-(xv * xv));
                break;
            case 21u: // Erfc
                res = -gv * 1.1283791670955125739f * expf(-(xv * xv));
                break;
            case 22u: // Expm1
                res = gv * expf(xv);
                break;
            case 23u: // Log1p
                res = gv / (1.0f + xv);
                break;
            case 24u: // Floor
            case 25u: // Ceil
            case 26u: // Round
            case 27u: // Trunc
            case 28u: // Sign
                res = 0.0f;
                break;
            case 29u: // Acosh
                res = gv / sqrtf((xv - 1.0f) * (xv + 1.0f) + 0.0f);
                break;
            case 30u: // Asinh
                res = gv / sqrtf(xv * xv + 1.0f);
                break;
            case 31u: // Atanh
                res = gv / (1.0f - xv * xv);
                break;
            default:
                res = 0.0f;
                break;
        }
        fire_store_elem(out, idx, dtype_code, res);
    }
}
"#
);

/// FP32 tanh backward reuses the saved output directly. Explicit round-to-nearest operations
/// preserve the rounding of the individual eager kernels and prevent FMA contraction.
pub const CUDA_NANOCHAT_TANH_BWD_SRC: &str = r#"
extern "C" __global__ void fire_cuda_tanh_bwd_from_output_f32(
    const float* grad_out, const float* output, float* __restrict__ grad_in,
    unsigned long long grad_offset, unsigned long long output_offset, unsigned long long n
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += step) {
        float y = output[output_offset + i];
        float derivative = __fsub_rn(1.0f, __fmul_rn(y, y));
        grad_in[i] = __fmul_rn(grad_out[grad_offset + i], derivative);
    }
}
"#;

// 7. Native Embedding Forward & Backward (`fire_cuda_embedding_fwd`, `fire_cuda_embedding_bwd`)

/// Standalone NVRTC bounds-checked embedding forward kernel (`fire_cuda_embedding_fwd`)
/// supporting `I32`/`I64` indices, arbitrary `elem_bytes` (`F32`/`F16`/`BF16` bit-exact copy),
/// and atomic `err_flag` bounds checking (including `embed_dim == 0`).
pub const CUDA_NANOCHAT_EMBEDDING_FWD_SRC: &str = r#"
extern "C" __global__ void fire_cuda_embedding_fwd(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long w_off,
    unsigned long long idx_off,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int idx_is_i64,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    if (embed_dim == 0ULL) {
        for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             row < num_indices;
             row += step) {
            long long raw_idx = (idx_is_i64 != 0)
                ? ((const long long*)indices)[idx_off + row]
                : (long long)(((const int*)indices)[idx_off + row]);
            if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                if (err_flag != 0) {
                    atomicOr(err_flag, 1u);
                }
            }
        }
        return;
    }

    unsigned long long total = num_indices * embed_dim;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long row = gid / embed_dim;
        unsigned long long col = gid - row * embed_dim;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)indices)[idx_off + row]
            : (long long)(((const int*)indices)[idx_off + row]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
            if (err_flag != 0) {
                atomicOr(err_flag, 1u);
            }
            if (elem_bytes == 4u) {
                ((unsigned int*)out)[gid] = 0u;
            } else if (elem_bytes == 2u) {
                ((unsigned short*)out)[gid] = 0u;
            } else if (elem_bytes == 8u) {
                ((unsigned long long*)out)[gid] = 0ULL;
            } else {
                unsigned long long db = gid * (unsigned long long)elem_bytes;
                for (unsigned int k = 0u; k < elem_bytes; ++k) {
                    out[db + k] = 0u;
                }
            }
            continue;
        }
        unsigned long long src_elem = w_off + (unsigned long long)raw_idx * embed_dim + col;
        if (elem_bytes == 4u) {
            ((unsigned int*)out)[gid] = ((const unsigned int*)weight)[src_elem];
        } else if (elem_bytes == 2u) {
            ((unsigned short*)out)[gid] = ((const unsigned short*)weight)[src_elem];
        } else if (elem_bytes == 8u) {
            ((unsigned long long*)out)[gid] = ((const unsigned long long*)weight)[src_elem];
        } else if (elem_bytes == 1u) {
            out[gid] = weight[src_elem];
        } else {
            unsigned long long sb = src_elem * (unsigned long long)elem_bytes;
            unsigned long long db = gid * (unsigned long long)elem_bytes;
            for (unsigned int k = 0u; k < elem_bytes; ++k) {
                out[db + k] = weight[sb + k];
            }
        }
    }
}
"#;

/// Standalone NVRTC bounds-checked atomic embedding backward kernel (`fire_cuda_embedding_bwd`)
/// scattering `grad_out` (`F32`/`F16`/`BF16`) into `F32` `grad_weight_f32` via `atomicAdd`,
/// supporting `I32`/`I64` indices and atomic `err_flag` bounds validation.
pub const CUDA_NANOCHAT_EMBEDDING_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_embedding_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ indices,
    float* __restrict__ grad_weight_f32,
    unsigned int* __restrict__ err_flag,
    unsigned long long go_off,
    unsigned long long idx_off,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int idx_is_i64,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    if (embed_dim == 0ULL) {
        for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
             row < num_indices;
             row += step) {
            long long raw_idx = (idx_is_i64 != 0)
                ? ((const long long*)indices)[idx_off + row]
                : (long long)(((const int*)indices)[idx_off + row]);
            if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                if (err_flag != 0) {
                    atomicOr(err_flag, 1u);
                }
            }
        }
        return;
    }

    unsigned long long total = num_indices * embed_dim;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long row = gid / embed_dim;
        unsigned long long col = gid - row * embed_dim;
        long long raw_idx = (idx_is_i64 != 0)
            ? ((const long long*)indices)[idx_off + row]
            : (long long)(((const int*)indices)[idx_off + row]);
        if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
            if (err_flag != 0) {
                atomicOr(err_flag, 1u);
            }
            continue;
        }
        float gv = fire_load_elem(grad_out, go_off + gid, dtype_code);
        atomicAdd(&grad_weight_f32[(unsigned long long)raw_idx * embed_dim + col], gv);
    }
}
"#
);

/// Single-block shared-memory bitonic sort (`fire_cuda_embedding_bwd_sort`) ordering up to 4096
/// `(token_id, row_index)` pairs ascending for deterministic zero-atomic embedding backward.
pub const CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC: &str = r#"
extern "C" __global__ void fire_cuda_embedding_bwd_sort(
    const unsigned char* __restrict__ indices,
    unsigned long long idx_off,
    unsigned long long num_indices,
    unsigned int p2,
    unsigned long long vocab_size,
    int idx_is_i64,
    unsigned long long* __restrict__ sorted_kv
) {
    __shared__ unsigned long long kv[4096];
    unsigned int tid = threadIdx.x;
    for (unsigned int i = tid; i < p2; i += blockDim.x) {
        unsigned long long entry = 0xFFFFFFFFFFFFFFFFULL;
        if ((unsigned long long)i < num_indices) {
            long long raw_idx = (idx_is_i64 != 0)
                ? ((const long long*)indices)[idx_off + (unsigned long long)i]
                : (long long)(((const int*)indices)[idx_off + (unsigned long long)i]);
            if (raw_idx >= 0LL && (unsigned long long)raw_idx < vocab_size) {
                entry = (((unsigned long long)(unsigned int)raw_idx) << 32)
                      | (unsigned long long)(unsigned int)i;
            }
        }
        kv[i] = entry;
    }
    __syncthreads();

    for (unsigned int k = 2u; k <= p2; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            for (unsigned int i = tid; i < p2; i += blockDim.x) {
                unsigned int ixj = i ^ j;
                if (ixj > i) {
                    unsigned long long a = kv[i];
                    unsigned long long b = kv[ixj];
                    int asc = ((i & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        kv[i] = b;
                        kv[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (unsigned int i = tid; (unsigned long long)i < num_indices; i += blockDim.x) {
        sorted_kv[i] = kv[i];
    }
}
"#;

/// Deterministic zero-atomic embedding backward kernel (`fire_cuda_embedding_bwd_det`) reducing
/// each unique token's sorted occurrences sequentially into `F32` `grad_weight_f32`.
pub const CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_embedding_bwd_det(
    const unsigned char* __restrict__ grad_out,
    const unsigned long long* __restrict__ sorted_kv,
    float* __restrict__ grad_weight_f32,
    unsigned long long go_off,
    unsigned long long num_indices,
    unsigned long long embed_dim,
    int dtype_code
) {
    unsigned long long total = num_indices * embed_dim;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total;
         gid += step) {
        unsigned long long s = gid / embed_dim;
        unsigned long long col = gid - s * embed_dim;
        unsigned long long tok = sorted_kv[s] >> 32;
        if (tok == 0xFFFFFFFFULL) {
            continue;
        }
        if (s > 0ULL && (sorted_kv[s - 1ULL] >> 32) == tok) {
            continue;
        }
        float acc = 0.0f;
        for (unsigned long long k = s; k < num_indices; ++k) {
            unsigned long long entry = sorted_kv[k];
            if ((entry >> 32) != tok) {
                break;
            }
            unsigned long long row = entry & 0xFFFFFFFFULL;
            acc += fire_load_elem(grad_out, go_off + row * embed_dim + col, dtype_code);
        }
        grad_weight_f32[tok * embed_dim + col] = acc;
    }
}
"#
);

// 8. Half-Split RoPE Forward & Backward (`fire_cuda_apply_rope_fwd`, `fire_cuda_apply_rope_bwd`)

/// Standalone NVRTC half-split Rotary Positional Embedding forward kernel
/// (`fire_cuda_apply_rope_fwd`) on `[B, H, T, D]` across `F32`/`F16`/`BF16`.
///
/// Matches `fire_nn::rope_kv::apply_rotary_emb`:
/// `inv_freq[k] = 1 / theta^(2k / D)`, `y1 = x1 * cos - x2 * sin`, `y2 = x2 * cos + x1 * sin`.
pub const CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_apply_rope_fwd(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long bh_total,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long pos_offset,
    float theta,
    int dtype_code
) {
    unsigned long long half = head_dim >> 1ULL;
    unsigned long long total_pairs = bh_total * seq_len * half;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total_pairs;
         gid += step) {
        unsigned long long k = gid % half;
        unsigned long long tmp = gid / half;
        unsigned long long t = tmp % seq_len;
        unsigned long long bh = tmp / seq_len;

        unsigned long long base = (bh * seq_len + t) * head_dim;
        unsigned long long idx1 = base + k;
        unsigned long long idx2 = idx1 + half;

        float inv_freq = 1.0f / powf(theta, (float)(2ULL * k) / (float)head_dim);
        float angle = (float)(pos_offset + t) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);

        float x1 = fire_load_elem(x, x_off + idx1, dtype_code);
        float x2 = fire_load_elem(x, x_off + idx2, dtype_code);
        fire_store_elem(out, idx1, dtype_code, x1 * c - x2 * s);
        fire_store_elem(out, idx2, dtype_code, x2 * c + x1 * s);
    }
}
"#
);

/// Standalone NVRTC half-split Rotary Positional Embedding backward kernel
/// (`fire_cuda_apply_rope_bwd`) on `[B, H, T, D]` across `F32`/`F16`/`BF16`.
///
/// Exact inverse rotation: `dx1 = dy1 * cos + dy2 * sin`, `dx2 = dy2 * cos - dy1 * sin`.
pub const CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_apply_rope_bwd(
    const unsigned char* __restrict__ grad_out,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long bh_total,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long pos_offset,
    float theta,
    int dtype_code
) {
    unsigned long long half = head_dim >> 1ULL;
    unsigned long long total_pairs = bh_total * seq_len * half;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    for (unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         gid < total_pairs;
         gid += step) {
        unsigned long long k = gid % half;
        unsigned long long tmp = gid / half;
        unsigned long long t = tmp % seq_len;
        unsigned long long bh = tmp / seq_len;

        unsigned long long base = (bh * seq_len + t) * head_dim;
        unsigned long long idx1 = base + k;
        unsigned long long idx2 = idx1 + half;

        float inv_freq = 1.0f / powf(theta, (float)(2ULL * k) / (float)head_dim);
        float angle = (float)(pos_offset + t) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);

        float dy1 = fire_load_elem(grad_out, go_off + idx1, dtype_code);
        float dy2 = fire_load_elem(grad_out, go_off + idx2, dtype_code);
        fire_store_elem(grad_x, idx1, dtype_code, dy1 * c + dy2 * s);
        fire_store_elem(grad_x, idx2, dtype_code, dy2 * c - dy1 * s);
    }
}
"#
);

// 9. Strided In-Place Mutators (`fill`, `copy_into`, `axpy`)

/// Standalone NVRTC strided in-place raw-pattern fill kernel (`fire_cuda_fill_strided`)
/// writing `elem_bytes` (`1, 2, 4, 8, 16`) from `(pat_lo, pat_hi)` into up-to-8D strided `dst`.
pub const CUDA_NANOCHAT_FILL_STRIDED_SRC: &str = concat!(
    cuda_strided1_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_fill_strided(
    unsigned char* __restrict__ dst,
    unsigned long long dst_off,
    unsigned long long n,
    Strided1Meta meta,
    unsigned int elem_bytes,
    unsigned long long pat_lo,
    unsigned long long pat_hi
) {
    unsigned char pat[16];
    for (unsigned int k = 0u; k < 8u; ++k) {
        pat[k] = (unsigned char)((pat_lo >> (k * 8u)) & 0xFFULL);
        pat[8u + k] = (unsigned char)((pat_hi >> (k * 8u)) & 0xFFULL);
    }
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long di = (long long)dst_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            di += (long long)coord * meta.strides[d];
        }
        unsigned long long d_base = (unsigned long long)di * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[d_base + k] = pat[k];
        }
    }
}
"#
);

/// Standalone NVRTC dense-to-strided copy kernel (`fire_cuda_copy_into_strided`) copying
/// `elem_bytes` (`1, 2, 4, 8, 16`) per element from dense `src` into up-to-8D strided `dst`.
pub const CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC: &str = concat!(
    cuda_strided1_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_copy_into_strided(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long src_off,
    unsigned long long dst_off,
    unsigned long long n,
    Strided1Meta meta,
    unsigned int elem_bytes
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long di = (long long)dst_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            di += (long long)coord * meta.strides[d];
        }
        unsigned long long s_base = (src_off + flat) * (unsigned long long)elem_bytes;
        unsigned long long d_base = (unsigned long long)di * (unsigned long long)elem_bytes;
        for (unsigned int k = 0u; k < elem_bytes; ++k) {
            dst[d_base + k] = src[s_base + k];
        }
    }
}
"#
);

/// Standalone NVRTC strided in-place AXPY kernel (`fire_cuda_axpy_strided`) computing
/// `dst[i] += alpha * rhs[i]` in `f32` accumulation for `F32`/`F16`/`BF16` up to rank 8.
pub const CUDA_NANOCHAT_AXPY_STRIDED_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast2_meta_str!(),
    r#"
extern "C" __global__ void fire_cuda_axpy_strided(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ rhs,
    unsigned long long dst_off,
    unsigned long long rhs_off,
    unsigned long long n,
    Broadcast2Meta meta,
    float alpha,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long di = (long long)dst_off;
        long long ri = (long long)rhs_off;
        if (meta.rank == 1u) {
            di += (long long)flat * meta.sa[0];
            ri += (long long)flat * meta.sb[0];
        } else for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            di += (long long)coord * meta.sa[d];
            ri += (long long)coord * meta.sb[d];
        }
        unsigned long long d_idx = (unsigned long long)di;
        unsigned long long r_idx = (unsigned long long)ri;
        float dv = fire_load_elem(dst, d_idx, dtype_code);
        float rv = fire_load_elem(rhs, r_idx, dtype_code);
        fire_store_elem(dst, d_idx, dtype_code, dv + alpha * rv);
    }
}
"#
);
