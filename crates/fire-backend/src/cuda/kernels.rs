//! Standalone NVRTC-compilable CUDA C++ kernel sources for core tensor operations
//! (`unary`, `binary`, `matmul`, `softmax`, `rms_norm`, `scaled_mm`) with zero external
//! CUDA SDK header dependencies.

use fire_types::{DType, FireError, FireResult};

use crate::{BinaryOp, UnaryOp};

/// Maps Fire floating-point [`DType`] to the integer dtype code used inside CUDA C++ kernels.
#[inline]
pub fn cuda_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(3),
        DType::F8E5M2 => Ok(4),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA float kernel does not support dtype {other}"
        ))),
    }
}

/// Maps [`UnaryOp`] to the opcode switched inside [`CUDA_UNARY_SRC`].
#[inline]
pub const fn cuda_unary_op_code(op: UnaryOp) -> u32 {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Exp => 2,
        UnaryOp::Log => 3,
        UnaryOp::Sqrt => 4,
        UnaryOp::Rsqrt => 5,
        UnaryOp::Silu => 6,
        UnaryOp::Gelu => 7,
        UnaryOp::Relu => 8,
        UnaryOp::Tanh => 9,
        UnaryOp::Sigmoid => 10,
        UnaryOp::Sin => 11,
        UnaryOp::Cos => 12,
        UnaryOp::Square => 13,
        UnaryOp::Reciprocal => 14,
        UnaryOp::Asin => 15,
        UnaryOp::Acos => 16,
        UnaryOp::Atan => 17,
        UnaryOp::Sinh => 18,
        UnaryOp::Cosh => 19,
        UnaryOp::Erf => 20,
        UnaryOp::Erfc => 21,
        UnaryOp::Expm1 => 22,
        UnaryOp::Log1p => 23,
        UnaryOp::Floor => 24,
        UnaryOp::Ceil => 25,
        UnaryOp::Round => 26,
        UnaryOp::Trunc => 27,
        UnaryOp::Sign => 28,
        UnaryOp::Acosh => 29,
        UnaryOp::Asinh => 30,
        UnaryOp::Atanh => 31,
    }
}

/// Maps [`BinaryOp`] to the opcode switched inside [`CUDA_BINARY_SRC`].
#[inline]
pub const fn cuda_binary_op_code(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Maximum => 4,
        BinaryOp::Minimum => 5,
    }
}

macro_rules! cuda_dtype_header_str {
    () => {
        r#"
__device__ __forceinline__ float fire_f16_to_f32(unsigned short bits) {
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
    // PTX canonicalizes NaNs. Preserve the sign and quieted payload used by Fire.
    if ((bits & 0x7fffu) > 0x7c00u) {
        return __uint_as_float((((unsigned int)bits & 0x8000u) << 16u) |
                               0x7fc00000u | (((unsigned int)bits & 0x03ffu) << 13u));
    }
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
#else
    unsigned int sign = ((unsigned int)(bits & 0x8000u)) << 16u;
    unsigned int exp = (unsigned int)((bits >> 10u) & 0x1Fu);
    unsigned int frac = (unsigned int)(bits & 0x03FFu);
    unsigned int out_bits;
    if (exp == 0u) {
        if (frac == 0u) {
            out_bits = sign;
        } else {
            unsigned int m = frac;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            m &= 0x03FFu;
            out_bits = sign | (((unsigned int)(e + 127)) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        if (frac == 0u) {
            out_bits = sign | 0x7F800000u;
        } else {
            out_bits = sign | 0x7FC00000u | (frac << 13u);
        }
    } else {
        out_bits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    return __uint_as_float(out_bits);
#endif
}

__device__ __forceinline__ unsigned short fire_f32_to_f16(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned short sign = (unsigned short)((bits >> 16u) & 0x8000u);
    int exp = (int)((bits >> 23u) & 0xFFu);
    unsigned int frac = bits & 0x007FFFFFu;
    if (exp == 0xFF) {
        if (frac == 0u) return (unsigned short)(sign | 0x7C00u);
        return (unsigned short)(sign | 0x7E00u | (unsigned short)(frac >> 13u));
    }
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    int new_exp = exp - 127 + 15;
    if (new_exp >= 31) return (unsigned short)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        unsigned int shift = (unsigned int)(1 - new_exp);
        unsigned int full = frac | 0x00800000u;
        unsigned int sticky = ((full & ((1u << shift) - 1u)) != 0u) ? 1u : 0u;
        unsigned int mant = (full >> shift) | sticky;
        unsigned int round = 0x0FFFu + ((mant >> 13u) & 1u);
        return (unsigned short)(sign | (unsigned short)((mant + round) >> 13u));
    }
    unsigned int round = 0x0FFFu + ((frac >> 13u) & 1u);
    unsigned int rounded = frac + round;
    if ((rounded & 0x00800000u) != 0u) {
        int bumped = new_exp + 1;
        if (bumped >= 31) return (unsigned short)(sign | 0x7C00u);
        return (unsigned short)(sign | (unsigned short)(((unsigned int)bumped) << 10u));
    }
    return (unsigned short)(sign | (unsigned short)(((unsigned int)new_exp) << 10u) | (unsigned short)(rounded >> 13u));
#endif
}

__device__ __forceinline__ float fire_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16u);
}

__device__ __forceinline__ unsigned short fire_f32_to_bf16(float v) {
    unsigned int bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)(((bits >> 16u) & 0xFFFFu) | 0x0040u);
    }
    unsigned int rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return (unsigned short)((bits + rounding) >> 16u);
}

__device__ __forceinline__ float fire_f8e4m3fn_to_f32(unsigned char bits) {
    unsigned int sign = ((unsigned int)(bits & 0x80u)) << 24u;
    unsigned int exp = (unsigned int)((bits >> 3u) & 0x0Fu);
    unsigned int mant = (unsigned int)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) return __uint_as_float(sign | 0x7FF00000u);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        unsigned int m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) { m <<= 1u; e -= 1; }
        m &= 0x07u;
        return __uint_as_float(sign | (((unsigned int)(e + 127)) << 23u) | (m << 20u));
    }
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ unsigned char fire_f32_to_f8e4m3fn(float v) {
    const unsigned int FP8_MAX = 1087u << 20u;
    const unsigned int DENORM_MASK = 141u << 23u;
    unsigned int fbits = __float_as_uint(v);
    unsigned int sign = (fbits & 0x80000000u) >> 24u;
    unsigned int abs_bits = fbits & 0x7FFFFFFFu;
    unsigned char result;
    if (abs_bits >= FP8_MAX) {
        result = (abs_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
    } else if (abs_bits < (121u << 23u)) {
        float shifted = __uint_as_float(abs_bits) + __uint_as_float(DENORM_MASK);
        unsigned int sb = __float_as_uint(shifted);
        result = (sb >= DENORM_MASK) ? (unsigned char)(sb - DENORM_MASK) : 0u;
    } else {
        unsigned int mant_odd = (abs_bits >> 20u) & 1u;
        unsigned int rounded = abs_bits + (((7u - 127u) << 23u) + 0x7FFFFu) + mant_odd;
        unsigned char r = (unsigned char)(rounded >> 20u);
        result = (r < 0x7Eu) ? r : 0x7Eu;
    }
    return (unsigned char)(sign | result);
}

__device__ __forceinline__ float fire_f8e5m2_to_f32(unsigned char bits) {
    return fire_f16_to_f32((unsigned short)(((unsigned int)bits) << 8u));
}

__device__ __forceinline__ unsigned char fire_f32_to_f8e5m2(float v) {
    const unsigned int FP8_MAX = 143u << 23u;
    const unsigned int DENORM_MASK = 134u << 23u;
    unsigned int fbits = __float_as_uint(v);
    unsigned int sign = (fbits & 0x80000000u) >> 24u;
    unsigned int abs_bits = fbits & 0x7FFFFFFFu;
    unsigned char result;
    if (abs_bits >= FP8_MAX) {
        result = (abs_bits > 0x7F800000u) ? 0x7Fu : 0x7Cu;
    } else if (abs_bits < (113u << 23u)) {
        float shifted = __uint_as_float(abs_bits) + __uint_as_float(DENORM_MASK);
        unsigned int sb = __float_as_uint(shifted);
        result = (sb >= DENORM_MASK) ? (unsigned char)(sb - DENORM_MASK) : 0u;
    } else {
        unsigned int mant_odd = (abs_bits >> 21u) & 1u;
        unsigned int rounded = abs_bits + (((15u - 127u) << 23u) + 0xFFFFFu) + mant_odd;
        result = (unsigned char)(rounded >> 21u);
    }
    return (unsigned char)(sign | result);
}

__device__ __forceinline__ float fire_load_elem(const unsigned char* buf, unsigned long long idx, int dtype_code) {
    if (dtype_code == 0) return ((const float*)buf)[idx];
    if (dtype_code == 1) return fire_f16_to_f32(((const unsigned short*)buf)[idx]);
    if (dtype_code == 2) return fire_bf16_to_f32(((const unsigned short*)buf)[idx]);
    if (dtype_code == 3) return fire_f8e4m3fn_to_f32(buf[idx]);
    return fire_f8e5m2_to_f32(buf[idx]);
}

__device__ __forceinline__ void fire_store_elem(unsigned char* buf, unsigned long long idx, int dtype_code, float val) {
    if (dtype_code == 0) ((float*)buf)[idx] = val;
    else if (dtype_code == 1) ((unsigned short*)buf)[idx] = fire_f32_to_f16(val);
    else if (dtype_code == 2) ((unsigned short*)buf)[idx] = fire_f32_to_bf16(val);
    else if (dtype_code == 3) buf[idx] = fire_f32_to_f8e4m3fn(val);
    else buf[idx] = fire_f32_to_f8e5m2(val);
}
"#
    };
}

pub(crate) use cuda_dtype_header_str;

/// Self-contained IEEE-754 F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble for NVRTC.
pub const CUDA_DTYPE_HEADER: &str = cuda_dtype_header_str!();

/// CUDA C++ elementwise unary kernel (`fire_cuda_unary`) covering all 32 [`UnaryOp`] variants.
pub const CUDA_UNARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_offset,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, x_offset + idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = -v; break;
        case 1u:  r = fabsf(v); break;
        case 2u:  r = expf(v); break;
        case 3u:  r = logf(v); break;
        case 4u:  r = sqrtf(v); break;
        case 5u:  r = rsqrtf(v); break;
        case 6u:  r = v / (1.0f + expf(-v)); break;
        case 7u:  r = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)); break;
        case 8u:  r = (isnan(v) || v > 0.0f) ? v : 0.0f; break;
        case 9u:  r = tanhf(v); break;
        case 10u: r = 1.0f / (1.0f + expf(-v)); break;
        case 11u: r = sinf(v); break;
        case 12u: r = cosf(v); break;
        case 13u: r = v * v; break;
        case 14u: r = 1.0f / v; break;
        case 15u: r = asinf(v); break;
        case 16u: r = acosf(v); break;
        case 17u: r = atanf(v); break;
        case 18u: r = sinhf(v); break;
        case 19u: r = coshf(v); break;
        case 20u: r = erff(v); break;
        case 21u: r = erfcf(v); break;
        case 22u: r = expm1f(v); break;
        case 23u: r = log1pf(v); break;
        case 24u: r = floorf(v); break;
        case 25u: r = ceilf(v); break;
        case 26u: r = rintf(v); break;
        case 27u: r = truncf(v); break;
        case 28u: r = isnan(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f)); break;
        case 29u: r = acoshf(v); break;
        case 30u: r = asinhf(v); break;
        case 31u: r = atanhf(v); break;
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// CUDA C++ dense and N-D strided broadcast binary kernels (`fire_cuda_binary_dense`,
/// `fire_cuda_binary_broadcast`) covering all [`BinaryOp`] variants with NaN propagation.
pub const CUDA_BINARY_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_apply_binary(unsigned int op_code, float a, float b) {
    switch (op_code) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return a / b;
        case 4u: return (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
        case 5u: return (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fminf(a, b);
        default: return a + b;
    }
}

extern "C" __global__ void fire_cuda_binary_dense(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float av = fire_load_elem(a, a_off + idx, dtype_code);
    float bv = fire_load_elem(b, b_off + idx, dtype_code);
    fire_store_elem(out, idx, dtype_code, fire_apply_binary(op_code, av, bv));
}

extern "C" __global__ void fire_cuda_binary_broadcast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ out_dims,
    const unsigned long long* __restrict__ a_strides,
    const unsigned long long* __restrict__ b_strides,
    unsigned int rank,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= n) return;
    unsigned long long rem = flat;
    unsigned long long ai = a_off;
    unsigned long long bi = b_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = out_dims[d];
        unsigned long long coord = rem % dim;
        rem /= dim;
        ai += coord * a_strides[d];
        bi += coord * b_strides[d];
    }
    float av = fire_load_elem(a, ai, dtype_code);
    float bv = fire_load_elem(b, bi, dtype_code);
    fire_store_elem(out, flat, dtype_code, fire_apply_binary(op_code, av, bv));
}
"#
);

/// CUDA C++ 16x16 shared-memory tiled batched GEMM (`fire_cuda_matmul_tiled`).
pub const CUDA_MATMUL_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_matmul_tiled(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ c,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned int batch,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    int dtype_code
) {
    const unsigned int TILE = 16u;
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    unsigned int b_idx = blockIdx.z;
    if (b_idx >= batch) return;
    unsigned int row = blockIdx.y * TILE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE + threadIdx.x;

    unsigned long long a_base = a_off + (unsigned long long)b_idx * m * k;
    unsigned long long b_base = b_off + (unsigned long long)b_idx * k * n;
    unsigned long long c_base = (unsigned long long)b_idx * m * n;

    float acc = 0.0f;
    unsigned int num_tiles = (k + TILE - 1u) / TILE;
    for (unsigned int t = 0u; t < num_tiles; ++t) {
        unsigned int a_col = t * TILE + threadIdx.x;
        unsigned int b_row = t * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k)
            ? fire_load_elem(a, a_base + (unsigned long long)row * k + a_col, dtype_code)
            : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n)
            ? fire_load_elem(b, b_base + (unsigned long long)b_row * n + col, dtype_code)
            : 0.0f;
        __syncthreads();
        for (unsigned int i = 0u; i < TILE; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        fire_store_elem(c, c_base + (unsigned long long)row * n + col, dtype_code, acc);
    }
}
"#
);

/// CUDA C++ numerically stable softmax / log_softmax along an arbitrary dimension (`fire_cuda_softmax`).
pub const CUDA_SOFTMAX_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_softmax(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int log_mode,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_slices = outer * inner;
    if (slice >= total_slices || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float max_val = fire_load_elem(x, x_off + base, dtype_code);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (v > max_val || isnan(v)) max_val = v;
    }

    float sum_exp = 0.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        sum_exp += expf(v - max_val);
    }

    if (log_mode != 0) {
        float log_sum = logf(sum_exp);
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            fire_store_elem(out, base + a * inner, dtype_code, (v - max_val) - log_sum);
        }
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            fire_store_elem(out, base + a * inner, dtype_code, expf(v - max_val) * inv_sum);
        }
    }
}
"#
);

/// CUDA C++ fused warp-shuffle block-reduced RMSNorm along the last dimension (`fire_cuda_rms_norm`).
pub const CUDA_RMS_NORM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_rms_norm(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long w_off,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    if (dim == 0ULL) return;
    __shared__ float s_warp[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long base = row * dim;
        float sum_sq = 0.0f;
        for (unsigned long long d = (unsigned long long)tid; d < dim; d += 256ULL) {
            float v = fire_load_elem(x, x_off + base + d, dtype_code);
            sum_sq += v * v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
        }
        if (lane == 0u) {
            s_warp[warp_id] = sum_sq;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float wv = (lane < 8u) ? s_warp[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                wv += __shfl_down_sync(0xffffffffu, wv, off);
            }
            if (lane == 0u) {
                s_warp[0] = rsqrtf(wv / (float)dim + eps);
            }
        }
        __syncthreads();
        float inv_rms = s_warp[0];
        for (unsigned long long d = (unsigned long long)tid; d < dim; d += 256ULL) {
            float v = fire_load_elem(x, x_off + base + d, dtype_code);
            float w = (has_weight != 0) ? fire_load_elem(weight, w_off + d, dtype_code) : 1.0f;
            fire_store_elem(out, base + d, dtype_code, v * inv_rms * w);
        }
        __syncthreads();
    }
}
"#
);

/// CUDA C++ 16x16 shared-memory tiled FP8 scaled GEMM (`fire_cuda_scaled_mm`) supporting
/// `F8E4M3Fn` / `F8E5M2` inputs, general strides on `a`/`b`, tensorwise scales, optional bias,
/// and `F32`/`F16`/`BF16` outputs.
pub const CUDA_SCALED_MM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_scaled_mm(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long a_s0,
    unsigned long long a_s1,
    unsigned long long b_off,
    unsigned long long b_s0,
    unsigned long long b_s1,
    unsigned long long bias_off,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    float scale_a,
    float scale_b,
    int a_dtype_code,
    int b_dtype_code,
    int bias_dtype_code,
    int out_dtype_code,
    int has_bias
) {
    const unsigned int TILE = 16u;
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    unsigned int row = blockIdx.y * TILE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    unsigned int num_tiles = (k + TILE - 1u) / TILE;
    for (unsigned int t = 0u; t < num_tiles; ++t) {
        unsigned int a_col = t * TILE + threadIdx.x;
        unsigned int b_row = t * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k)
            ? fire_load_elem(a, a_off + (unsigned long long)row * a_s0 + (unsigned long long)a_col * a_s1, a_dtype_code)
            : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n)
            ? fire_load_elem(b, b_off + (unsigned long long)b_row * b_s0 + (unsigned long long)col * b_s1, b_dtype_code)
            : 0.0f;
        __syncthreads();
        for (unsigned int i = 0u; i < TILE; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        float val = acc * (scale_a * scale_b);
        if (has_bias != 0) {
            val += fire_load_elem(bias, bias_off + (unsigned long long)col, bias_dtype_code);
        }
        fire_store_elem(out, (unsigned long long)row * n + col, out_dtype_code, val);
    }
}
"#
);

/// Catalog of `(entry_symbol_name, cuda_cpp_source)` pairs for all core CUDA kernels.
pub fn core_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    &[
        ("fire_cuda_unary", CUDA_UNARY_SRC),
        ("fire_cuda_binary_dense", CUDA_BINARY_SRC),
        ("fire_cuda_binary_broadcast", CUDA_BINARY_SRC),
        ("fire_cuda_matmul_tiled", CUDA_MATMUL_SRC),
        ("fire_cuda_softmax", CUDA_SOFTMAX_SRC),
        ("fire_cuda_rms_norm", CUDA_RMS_NORM_SRC),
        ("fire_cuda_scaled_mm", CUDA_SCALED_MM_SRC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn core_kernel_sources_declare_extern_c_global_entry_points() {
        let catalog = core_kernel_catalog();
        assert_eq!(catalog.len(), 7);
        for &(entry, src) in catalog {
            assert!(!src.is_empty());
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "kernel source for '{entry}' missing expected signature '{sig}'"
            );
            // Verify zero external `#include` directives so NVRTC compiles standalone.
            assert!(
                !src.contains("#include"),
                "kernel '{entry}' must not require external CUDA SDK headers"
            );
        }
    }

    #[test]
    fn unary_and_binary_op_codes_are_unique_and_dtype_codes_valid() {
        let all_unary = [
            UnaryOp::Neg,
            UnaryOp::Abs,
            UnaryOp::Exp,
            UnaryOp::Log,
            UnaryOp::Sqrt,
            UnaryOp::Rsqrt,
            UnaryOp::Silu,
            UnaryOp::Gelu,
            UnaryOp::Relu,
            UnaryOp::Tanh,
            UnaryOp::Sigmoid,
            UnaryOp::Sin,
            UnaryOp::Cos,
            UnaryOp::Square,
            UnaryOp::Reciprocal,
            UnaryOp::Asin,
            UnaryOp::Acos,
            UnaryOp::Atan,
            UnaryOp::Sinh,
            UnaryOp::Cosh,
            UnaryOp::Erf,
            UnaryOp::Erfc,
            UnaryOp::Expm1,
            UnaryOp::Log1p,
            UnaryOp::Floor,
            UnaryOp::Ceil,
            UnaryOp::Round,
            UnaryOp::Trunc,
            UnaryOp::Sign,
            UnaryOp::Acosh,
            UnaryOp::Asinh,
            UnaryOp::Atanh,
        ];
        let unary_codes: HashSet<u32> =
            all_unary.iter().map(|&op| cuda_unary_op_code(op)).collect();
        assert_eq!(unary_codes.len(), all_unary.len());

        let all_binary = [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Maximum,
            BinaryOp::Minimum,
        ];
        let binary_codes: HashSet<u32> = all_binary
            .iter()
            .map(|&op| cuda_binary_op_code(op))
            .collect();
        assert_eq!(binary_codes.len(), all_binary.len());

        assert_eq!(cuda_float_dtype_code(DType::F32).unwrap(), 0);
        assert_eq!(cuda_float_dtype_code(DType::F16).unwrap(), 1);
        assert_eq!(cuda_float_dtype_code(DType::BF16).unwrap(), 2);
        assert_eq!(cuda_float_dtype_code(DType::F8E4M3Fn).unwrap(), 3);
        assert_eq!(cuda_float_dtype_code(DType::F8E5M2).unwrap(), 4);
        assert!(cuda_float_dtype_code(DType::I32).is_err());
    }

    #[test]
    fn f8e4m3fn_nan_payload_matches_canonical_7ff00000() {
        let start = CUDA_DTYPE_HEADER
            .find("fire_f8e4m3fn_to_f32")
            .expect("fire_f8e4m3fn_to_f32 must exist in CUDA_DTYPE_HEADER");
        let end = CUDA_DTYPE_HEADER[start..]
            .find("fire_f32_to_f8e4m3fn")
            .expect("fire_f32_to_f8e4m3fn must follow fire_f8e4m3fn_to_f32");
        let fn_body = &CUDA_DTYPE_HEADER[start..start + end];
        assert!(
            fn_body.contains("0x7FF00000u"),
            "fire_f8e4m3fn_to_f32 must emit canonical 0x7FF00000u NaN payload"
        );
        assert!(
            !fn_body.contains("0x7FC00000u"),
            "fire_f8e4m3fn_to_f32 must not use 0x7FC00000u"
        );
    }
}
