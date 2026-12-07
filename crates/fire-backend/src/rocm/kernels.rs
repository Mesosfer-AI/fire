//! Standalone `#include`-free HIPRTC-compilable HIP C++ kernel catalog covering Waves 1–10
//! (elementwise, GEMM/FP8 scaled GEMM, reductions, norms + backwards, cross-entropy, embeddings,
//! Flash-style tiled SDPA, RoPE, Conv2d/Pool2d, spatial affine/grid_sample, Int8/Int4/NF4/fake-quant,
//! scans/search/scatter/cdist, special math, bitwise ops, and masked reductions).

use fire_types::{DType, FireError, FireResult};

use crate::{BinaryOp, ReduceOp, UnaryOp};

/// Maps Fire floating-point [`DType`] to the integer dtype code used inside HIP C++ kernels.
#[inline]
pub fn rocm_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(3),
        DType::F8E5M2 => Ok(4),
        other => Err(FireError::DTypeMismatch(format!(
            "ROCm HIP float kernel does not support dtype {other}"
        ))),
    }
}

/// Maps [`UnaryOp`] to the opcode switched inside [`HIP_UNARY_SRC`].
#[inline]
pub const fn rocm_unary_op_code(op: UnaryOp) -> u32 {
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

/// Maps [`BinaryOp`] to the opcode switched inside [`HIP_BINARY_SRC`].
#[inline]
pub const fn rocm_binary_op_code(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Maximum => 4,
        BinaryOp::Minimum => 5,
    }
}

/// Maps [`ReduceOp`] to the opcode switched inside [`HIP_REDUCE_SRC`].
#[inline]
pub const fn rocm_reduce_op_code(op: ReduceOp) -> u32 {
    match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Var => 2,
        ReduceOp::Max => 3,
    }
}

macro_rules! hip_dtype_header_str {
    () => {
        r#"
__device__ __forceinline__ float fire_u32_to_f32(unsigned int u) {
    union { unsigned int i; float f; } x;
    x.i = u;
    return x.f;
}

__device__ __forceinline__ unsigned int fire_f32_to_u32(float f) {
    union { unsigned int i; float f; } x;
    x.f = f;
    return x.i;
}

__device__ __forceinline__ int fire_isnan_f32(float v) {
    return (fire_f32_to_u32(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ int fire_isinf_f32(float v) {
    return (fire_f32_to_u32(v) & 0x7FFFFFFFu) == 0x7F800000u;
}

__device__ __forceinline__ float fire_qnan_f32() {
    return fire_u32_to_f32(0x7FC00000u);
}

__device__ __forceinline__ float fire_f16_to_f32(unsigned short bits) {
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
    return fire_u32_to_f32(out_bits);
}

__device__ __forceinline__ unsigned short fire_f32_to_f16(float v) {
    unsigned int bits = fire_f32_to_u32(v);
    unsigned short sign = (unsigned short)((bits >> 16u) & 0x8000u);
    int exp = (int)((bits >> 23u) & 0xFFu);
    unsigned int frac = bits & 0x007FFFFFu;
    if (exp == 0xFF) {
        if (frac == 0u) return (unsigned short)(sign | 0x7C00u);
        return (unsigned short)(sign | 0x7E00u | (unsigned short)(frac >> 13u));
    }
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
}

__device__ __forceinline__ float fire_bf16_to_f32(unsigned short bits) {
    return fire_u32_to_f32(((unsigned int)bits) << 16u);
}

__device__ __forceinline__ unsigned short fire_f32_to_bf16(float v) {
    unsigned int bits = fire_f32_to_u32(v);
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
    if (exp == 0x0Fu && mant == 0x07u) return fire_u32_to_f32(sign | 0x7FF00000u);
    if (exp == 0u) {
        if (mant == 0u) return fire_u32_to_f32(sign);
        unsigned int m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) { m <<= 1u; e -= 1; }
        m &= 0x07u;
        return fire_u32_to_f32(sign | (((unsigned int)(e + 127)) << 23u) | (m << 20u));
    }
    return fire_u32_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ unsigned char fire_f32_to_f8e4m3fn(float v) {
    const unsigned int FP8_MAX = 1087u << 20u;
    const unsigned int DENORM_MASK = 141u << 23u;
    unsigned int fbits = fire_f32_to_u32(v);
    unsigned int sign = (fbits & 0x80000000u) >> 24u;
    unsigned int abs_bits = fbits & 0x7FFFFFFFu;
    unsigned char result;
    if (abs_bits >= FP8_MAX) {
        result = (abs_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
    } else if (abs_bits < (121u << 23u)) {
        float shifted = fire_u32_to_f32(abs_bits) + fire_u32_to_f32(DENORM_MASK);
        unsigned int sb = fire_f32_to_u32(shifted);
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
    unsigned int fbits = fire_f32_to_u32(v);
    unsigned int sign = (fbits & 0x80000000u) >> 24u;
    unsigned int abs_bits = fbits & 0x7FFFFFFFu;
    unsigned char result;
    if (abs_bits >= FP8_MAX) {
        result = (abs_bits > 0x7F800000u) ? 0x7Fu : 0x7Cu;
    } else if (abs_bits < (113u << 23u)) {
        float shifted = fire_u32_to_f32(abs_bits) + fire_u32_to_f32(DENORM_MASK);
        unsigned int sb = fire_f32_to_u32(shifted);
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

pub(crate) use hip_dtype_header_str;

/// Self-contained IEEE-754 F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble for HIPRTC.
pub const HIP_DTYPE_HEADER: &str = hip_dtype_header_str!();

/// HIP C++ elementwise unary kernel (`fire_hip_unary`) covering all 32 [`UnaryOp`] variants.
pub const HIP_UNARY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_unary(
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
        case 8u:  r = (fire_isnan_f32(v) || v > 0.0f) ? v : 0.0f; break;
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
        case 28u: r = fire_isnan_f32(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f)); break;
        case 29u: r = acoshf(v); break;
        case 30u: r = asinhf(v); break;
        case 31u: r = atanhf(v); break;
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}
"#
);

/// HIP C++ dense and N-D strided broadcast binary kernels (`fire_hip_binary_dense`,
/// `fire_hip_binary_broadcast`) covering all [`BinaryOp`] variants with NaN propagation.
pub const HIP_BINARY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_apply_binary(unsigned int op_code, float a, float b) {
    switch (op_code) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return a / b;
        case 4u: return (fire_isnan_f32(a) || fire_isnan_f32(b)) ? fire_qnan_f32() : fmaxf(a, b);
        case 5u: return (fire_isnan_f32(a) || fire_isnan_f32(b)) ? fire_qnan_f32() : fminf(a, b);
        default: return a + b;
    }
}

extern "C" __global__ void fire_hip_binary_dense(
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

extern "C" __global__ void fire_hip_binary_broadcast(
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

/// HIP C++ 16x16 LDS (`__shared__`) tiled batched GEMM (`fire_hip_matmul_tiled`).
pub const HIP_MATMUL_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_matmul_tiled(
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

/// HIP C++ numerically stable softmax / log_softmax (`fire_hip_softmax`).
pub const HIP_SOFTMAX_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_softmax(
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
        if (v > max_val || fire_isnan_f32(v)) max_val = v;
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

/// HIP C++ fused RMSNorm forward (`fire_hip_rms_norm`).
pub const HIP_RMS_NORM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_rms_norm(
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
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float sum_sq = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, x_off + base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, w_off + d, dtype_code) : 1.0f;
        fire_store_elem(out, base + d, dtype_code, v * inv_rms * w);
    }
}
"#
);

/// HIP C++ 16x16 tiled FP8 scaled GEMM (`fire_hip_scaled_mm`).
pub const HIP_SCALED_MM_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_scaled_mm(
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

/// HIP C++ axis reduction (`fire_hip_reduce_axis`: Sum/Mean/Welford Var/Max) and `fire_hip_argmax`.
pub const HIP_REDUCE_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_reduce_axis(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float res = 0.0f;
    if (op_code == 0u || op_code == 1u) {
        float acc = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            acc += fire_load_elem(x, x_off + base + a * inner, dtype_code);
        }
        res = (op_code == 1u) ? (acc / (float)axis) : acc;
    } else if (op_code == 2u) {
        float mean = 0.0f;
        float m2 = 0.0f;
        for (unsigned long long a = 0ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            float delta = v - mean;
            mean += delta / (float)(a + 1ULL);
            m2 += delta * (v - mean);
        }
        res = m2 / (float)axis;
    } else {
        float best = fire_load_elem(x, x_off + base, dtype_code);
        for (unsigned long long a = 1ULL; a < axis; ++a) {
            float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
            if (v > best || fire_isnan_f32(v)) best = v;
        }
        res = best;
    }
    fire_store_elem(out, slice, dtype_code, res);
}

extern "C" __global__ void fire_hip_argmax(
    const unsigned char* __restrict__ x,
    int* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * inner;
    if (slice >= total || axis == 0ULL) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best_val = fire_load_elem(x, x_off + base, dtype_code);
    int best_idx = 0;
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, x_off + base + a * inner, dtype_code);
        if (v > best_val || (fire_isnan_f32(v) && !fire_isnan_f32(best_val))) {
            best_val = v;
            best_idx = (int)a;
        }
    }
    out[slice] = best_idx;
}
"#
);

/// HIP C++ LayerNorm forward/backward and RMSNorm backward kernels
/// (`fire_hip_layer_norm_fwd`, `fire_hip_layer_norm_bwd`, `fire_hip_rms_norm_bwd`).
pub const HIP_NORM_EXT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_layer_norm_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int has_bias,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float mean = 0.0f;
    float m2 = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        float delta = v - mean;
        mean += delta / (float)(d + 1ULL);
        m2 += delta * (v - mean);
    }
    float rstd = rsqrtf(m2 / (float)dim + eps);
    if (mean_out != 0) mean_out[row] = mean;
    if (rstd_out != 0) rstd_out[row] = rstd;

    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        float y = (v - mean) * rstd;
        if (has_weight != 0) y *= fire_load_elem(weight, d, dtype_code);
        if (has_bias != 0) y += fire_load_elem(bias, d, dtype_code);
        fire_store_elem(out, base + d, dtype_code, y);
    }
}

extern "C" __global__ void fire_hip_layer_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float mean = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        mean += fire_load_elem(x, base + d, dtype_code);
    }
    mean /= (float)dim;

    float var = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float diff = fire_load_elem(x, base + d, dtype_code) - mean;
        var += diff * diff;
    }
    float rstd = rsqrtf(var / (float)dim + eps);

    float sum_dy = 0.0f;
    float sum_dy_xhat = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float xhat = (fire_load_elem(x, base + d, dtype_code) - mean) * rstd;
        float dy = go * w;
        sum_dy += dy;
        sum_dy_xhat += dy * xhat;
        if (grad_weight != 0) atomicAdd(&grad_weight[d], go * xhat);
        if (grad_bias != 0) atomicAdd(&grad_bias[d], go);
    }

    float inv_dim = 1.0f / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float xhat = (fire_load_elem(x, base + d, dtype_code) - mean) * rstd;
        float dy = go * w;
        float dx = (dy - (sum_dy + xhat * sum_dy_xhat) * inv_dim) * rstd;
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}

extern "C" __global__ void fire_hip_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ grad_x,
    float* __restrict__ grad_weight,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int has_weight,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || dim == 0ULL) return;

    unsigned long long base = row * dim;
    float sum_sq = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float v = fire_load_elem(x, base + d, dtype_code);
        sum_sq += v * v;
    }
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    float inv_rms_3 = inv_rms * inv_rms * inv_rms;

    float dot_dy_x = 0.0f;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float v = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        dot_dy_x += (go * w) * v;
        if (grad_weight != 0) atomicAdd(&grad_weight[d], go * v * inv_rms);
    }

    float coeff = dot_dy_x * inv_rms_3 / (float)dim;
    for (unsigned long long d = 0ULL; d < dim; ++d) {
        float go = fire_load_elem(grad_out, base + d, dtype_code);
        float v = fire_load_elem(x, base + d, dtype_code);
        float w = (has_weight != 0) ? fire_load_elem(weight, d, dtype_code) : 1.0f;
        float dx = (go * w) * inv_rms - v * coeff;
        fire_store_elem(grad_x, base + d, dtype_code, dx);
    }
}
"#
);

/// HIP C++ cross-entropy loss forward & backward kernels
/// (`fire_hip_cross_entropy_fwd`, `fire_hip_cross_entropy_bwd`).
pub const HIP_CROSS_ENTROPY_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_cross_entropy_fwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    unsigned long long n_rows,
    unsigned long long vocab,
    int ignore_index,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || vocab == 0ULL) return;
    int tgt = targets[row];
    if (tgt == ignore_index || tgt < 0 || (unsigned long long)tgt >= vocab) {
        losses[row] = 0.0f;
        return;
    }
    unsigned long long base = row * vocab;
    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long v = 1ULL; v < vocab; ++v) {
        float x = fire_load_elem(logits, base + v, dtype_code);
        if (x > max_val || fire_isnan_f32(x)) max_val = x;
    }
    float sum_exp = 0.0f;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        sum_exp += expf(fire_load_elem(logits, base + v, dtype_code) - max_val);
    }
    float tgt_logit = fire_load_elem(logits, base + (unsigned long long)tgt, dtype_code);
    losses[row] = (max_val - tgt_logit) + logf(sum_exp);
}

extern "C" __global__ void fire_hip_cross_entropy_bwd(
    const unsigned char* __restrict__ logits,
    const int* __restrict__ targets,
    unsigned char* __restrict__ grad_logits,
    unsigned long long n_rows,
    unsigned long long vocab,
    int ignore_index,
    float grad_scale,
    int dtype_code
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || vocab == 0ULL) return;
    unsigned long long base = row * vocab;
    int tgt = targets[row];
    if (tgt == ignore_index || tgt < 0 || (unsigned long long)tgt >= vocab) {
        for (unsigned long long v = 0ULL; v < vocab; ++v) {
            fire_store_elem(grad_logits, base + v, dtype_code, 0.0f);
        }
        return;
    }
    float max_val = fire_load_elem(logits, base, dtype_code);
    for (unsigned long long v = 1ULL; v < vocab; ++v) {
        float x = fire_load_elem(logits, base + v, dtype_code);
        if (x > max_val || fire_isnan_f32(x)) max_val = x;
    }
    float sum_exp = 0.0f;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        sum_exp += expf(fire_load_elem(logits, base + v, dtype_code) - max_val);
    }
    float inv_sum = 1.0f / sum_exp;
    for (unsigned long long v = 0ULL; v < vocab; ++v) {
        float p = expf(fire_load_elem(logits, base + v, dtype_code) - max_val) * inv_sum;
        float g = (p - (((int)v == tgt) ? 1.0f : 0.0f)) * grad_scale;
        fire_store_elem(grad_logits, base + v, dtype_code, g);
    }
}
"#
);

/// HIP C++ embedding gather forward & atomic scatter-add backward kernels
/// (`fire_hip_embedding_fwd`, `fire_hip_embedding_bwd_atomic`).
pub const HIP_EMBEDDING_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_embedding_fwd(
    const unsigned char* __restrict__ weight,
    const int* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (flat >= total || embed_dim == 0ULL) return;
    unsigned long long row = flat / embed_dim;
    unsigned long long col = flat % embed_dim;
    int idx = indices[row];
    float val = 0.0f;
    if (idx >= 0 && (unsigned long long)idx < vocab_size) {
        val = fire_load_elem(weight, (unsigned long long)idx * embed_dim + col, dtype_code);
    }
    fire_store_elem(out, flat, dtype_code, val);
}

extern "C" __global__ void fire_hip_embedding_bwd_atomic(
    const unsigned char* __restrict__ grad_out,
    const int* __restrict__ indices,
    float* __restrict__ grad_weight,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int padding_idx,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_indices * embed_dim;
    if (flat >= total || embed_dim == 0ULL) return;
    unsigned long long row = flat / embed_dim;
    unsigned long long col = flat % embed_dim;
    int idx = indices[row];
    if (idx == padding_idx || idx < 0 || (unsigned long long)idx >= vocab_size) return;
    float g = fire_load_elem(grad_out, flat, dtype_code);
    atomicAdd(&grad_weight[(unsigned long long)idx * embed_dim + col], g);
}
"#
);

/// HIP C++ Flash-style online-softmax tiled SDPA & Rotary Position Embedding (RoPE) kernels
/// (`fire_hip_sdpa_tiled_fwd`, `fire_hip_rope_fwd`).
pub const HIP_ATTENTION_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_sdpa_tiled_fwd(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v,
    unsigned char* __restrict__ out,
    unsigned int batch_heads,
    unsigned int t_q,
    unsigned int t_k,
    unsigned int head_dim,
    float scale,
    int is_causal,
    int dtype_code
) {
    const unsigned int TILE_K = 32u;
    __shared__ float s_red[256];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ float s_alpha;
    __shared__ float s_m_shared;
    __shared__ float s_l_shared;

    unsigned int qi = blockIdx.x;
    unsigned int bh = blockIdx.y;
    if (bh >= batch_heads || qi >= t_q || head_dim == 0u) return;

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    if (bdim == 0u || bdim > 256u) return;

    unsigned long long q_base = ((unsigned long long)bh * t_q + qi) * head_dim;
    unsigned long long kv_head_base = (unsigned long long)bh * t_k * head_dim;
    unsigned int k_limit = (is_causal != 0 && (qi + 1u) < t_k) ? (qi + 1u) : t_k;
    float neg_inf = fire_u32_to_f32(0xFF800000u);

    for (unsigned int d_base = 0u; d_base < head_dim; d_base += bdim) {
        unsigned int d = d_base + tid;
        float acc = 0.0f;
        if (tid == 0u) {
            s_m_shared = neg_inf;
            s_l_shared = 0.0f;
        }
        __syncthreads();

        for (unsigned int k_start = 0u; k_start < k_limit; k_start += TILE_K) {
            unsigned int tile_len = k_limit - k_start;
            if (tile_len > TILE_K) tile_len = TILE_K;

            for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                unsigned int kj = k_start + tk;
                unsigned long long k_base = kv_head_base + (unsigned long long)kj * head_dim;
                float partial = 0.0f;
                for (unsigned int kd = tid; kd < head_dim; kd += bdim) {
                    partial += fire_load_elem(q, q_base + kd, dtype_code) * fire_load_elem(k, k_base + kd, dtype_code);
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
                    s_scores[tk] = s_red[0] * scale;
                }
                __syncthreads();
            }

            if (tid == 0u) {
                float m_old = s_m_shared;
                float m_new = m_old;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    if (fire_isnan_f32(s_scores[tk]) || (!fire_isnan_f32(m_new) && s_scores[tk] > m_new)) {
                        m_new = s_scores[tk];
                    }
                }
                float alpha = (m_old == neg_inf || m_new == neg_inf) ? 0.0f : expf(m_old - m_new);
                float l_new = s_l_shared * alpha;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    float p = (s_scores[tk] == neg_inf && m_new == neg_inf) ? 0.0f : expf(s_scores[tk] - m_new);
                    s_probs[tk] = p;
                    l_new += p;
                }
                s_alpha = alpha;
                s_m_shared = m_new;
                s_l_shared = l_new;
            }
            __syncthreads();

            if (d < head_dim) {
                float pv = 0.0f;
                for (unsigned int tk = 0u; tk < tile_len; ++tk) {
                    unsigned long long v_base = kv_head_base + (unsigned long long)(k_start + tk) * head_dim;
                    pv += s_probs[tk] * fire_load_elem(v, v_base + d, dtype_code);
                }
                acc = acc * s_alpha + pv;
            }
            __syncthreads();
        }

        if (d < head_dim) {
            float inv_l = (s_l_shared > 0.0f) ? (1.0f / s_l_shared) : 0.0f;
            fire_store_elem(out, q_base + d, dtype_code, acc * inv_l);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_hip_rope_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_tab,
    const unsigned char* __restrict__ sin_tab,
    unsigned char* __restrict__ out,
    unsigned long long batch_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    int interleaved,
    int dtype_code
) {
    unsigned long long half_dim = head_dim / 2ULL;
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch_heads * seq_len * half_dim;
    if (flat >= total || half_dim == 0ULL) return;

    unsigned long long pair_idx = flat % half_dim;
    unsigned long long tmp = flat / half_dim;
    unsigned long long pos = tmp % seq_len;
    unsigned long long bh = tmp / seq_len;

    unsigned long long base = (bh * seq_len + pos) * head_dim;
    unsigned long long idx0 = (interleaved != 0) ? (base + 2ULL * pair_idx) : (base + pair_idx);
    unsigned long long idx1 = (interleaved != 0) ? (base + 2ULL * pair_idx + 1ULL) : (base + pair_idx + half_dim);
    unsigned long long trig_idx = pos * half_dim + pair_idx;

    float x0 = fire_load_elem(x, idx0, dtype_code);
    float x1 = fire_load_elem(x, idx1, dtype_code);
    float c = fire_load_elem(cos_tab, trig_idx, dtype_code);
    float s = fire_load_elem(sin_tab, trig_idx, dtype_code);

    fire_store_elem(out, idx0, dtype_code, x0 * c - x1 * s);
    fire_store_elem(out, idx1, dtype_code, x0 * s + x1 * c);
}
"#
);

/// HIP C++ Vision & Spatial kernels (`fire_hip_conv2d_fwd`, `fire_hip_pool2d_fwd`,
/// `fire_hip_affine_grid_2d`, `fire_hip_grid_sample_2d_fwd`).
pub const HIP_VISION_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_conv2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int c_in,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int c_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    unsigned int dil_h,
    unsigned int dil_w,
    unsigned int groups,
    int has_bias,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * c_out * h_out * w_out;
    if (idx >= total || groups == 0u || c_in < groups || c_out < groups) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int oc = (unsigned int)(t % c_out);
    unsigned int n = (unsigned int)(t / c_out);

    unsigned int c_in_per_g = c_in / groups;
    unsigned int c_out_per_g = c_out / groups;
    unsigned int g = oc / c_out_per_g;

    float acc = (has_bias != 0) ? fire_load_elem(bias, oc, dtype_code) : 0.0f;
    for (unsigned int ic = 0u; ic < c_in_per_g; ++ic) {
        unsigned int in_c = g * c_in_per_g + ic;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh * dil_h) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw * dil_w) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                unsigned long long in_idx = (((unsigned long long)n * c_in + in_c) * h_in + (unsigned int)ih) * w_in + (unsigned int)iw;
                unsigned long long w_idx = (((unsigned long long)oc * c_in_per_g + ic) * k_h + kh) * k_w + kw;
                acc += fire_load_elem(input, in_idx, dtype_code) * fire_load_elem(weight, w_idx, dtype_code);
            }
        }
    }
    fire_store_elem(out, idx, dtype_code, acc);
}

extern "C" __global__ void fire_hip_pool2d_fwd(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ out,
    int* __restrict__ indices,
    unsigned int batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    unsigned int k_h,
    unsigned int k_w,
    unsigned int stride_h,
    unsigned int stride_w,
    unsigned int pad_h,
    unsigned int pad_w,
    int mode,
    int count_include_pad,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * channels * h_out * w_out;
    if (idx >= total) return;

    unsigned int ow = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oh = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int c = (unsigned int)(t % channels);
    unsigned int n = (unsigned int)(t / channels);

    unsigned long long plane = ((unsigned long long)n * channels + c) * h_in * w_in;
    if (mode == 0) {
        float best = -3.402823466e38f;
        int best_pos = 0;
        int found = 0;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                int pos = ih * (int)w_in + iw;
                float v = fire_load_elem(input, plane + (unsigned long long)pos, dtype_code);
                if ((!found) || (fire_isnan_f32(v) && !fire_isnan_f32(best)) || (!fire_isnan_f32(best) && v > best)) {
                    best = v;
                    best_pos = pos;
                    found = 1;
                }
            }
        }
        fire_store_elem(out, idx, dtype_code, found ? best : 0.0f);
        if (indices != 0) indices[idx] = best_pos;
    } else {
        float sum = 0.0f;
        unsigned int count = 0u;
        for (unsigned int kh = 0u; kh < k_h; ++kh) {
            int ih = (int)(oh * stride_h + kh) - (int)pad_h;
            if (ih < 0 || ih >= (int)h_in) continue;
            for (unsigned int kw = 0u; kw < k_w; ++kw) {
                int iw = (int)(ow * stride_w + kw) - (int)pad_w;
                if (iw < 0 || iw >= (int)w_in) continue;
                sum += fire_load_elem(input, plane + (unsigned long long)ih * w_in + (unsigned int)iw, dtype_code);
                count += 1u;
            }
        }
        float denom = (count_include_pad != 0) ? (float)(k_h * k_w) : (float)(count > 0u ? count : 1u);
        fire_store_elem(out, idx, dtype_code, sum / denom);
    }
}

extern "C" __global__ void fire_hip_affine_grid_2d(
    const unsigned char* __restrict__ theta,
    unsigned char* __restrict__ grid,
    unsigned int batch,
    unsigned int height,
    unsigned int width,
    int align_corners,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * height * width;
    if (idx >= total) return;

    unsigned int x = (unsigned int)(idx % width);
    unsigned long long t = idx / width;
    unsigned int y = (unsigned int)(t % height);
    unsigned int n = (unsigned int)(t / height);

    float nx = (align_corners != 0)
        ? ((width > 1u) ? (-1.0f + 2.0f * (float)x / (float)(width - 1u)) : 0.0f)
        : (-1.0f + (2.0f * (float)x + 1.0f) / (float)width);
    float ny = (align_corners != 0)
        ? ((height > 1u) ? (-1.0f + 2.0f * (float)y / (float)(height - 1u)) : 0.0f)
        : (-1.0f + (2.0f * (float)y + 1.0f) / (float)height);

    unsigned long long tb = (unsigned long long)n * 6ULL;
    float t00 = fire_load_elem(theta, tb + 0ULL, dtype_code);
    float t01 = fire_load_elem(theta, tb + 1ULL, dtype_code);
    float t02 = fire_load_elem(theta, tb + 2ULL, dtype_code);
    float t10 = fire_load_elem(theta, tb + 3ULL, dtype_code);
    float t11 = fire_load_elem(theta, tb + 4ULL, dtype_code);
    float t12 = fire_load_elem(theta, tb + 5ULL, dtype_code);

    fire_store_elem(grid, idx * 2ULL + 0ULL, dtype_code, t00 * nx + t01 * ny + t02);
    fire_store_elem(grid, idx * 2ULL + 1ULL, dtype_code, t10 * nx + t11 * ny + t12);
}

__device__ __forceinline__ float fire_grid_reflect(float coord, float low, float high) {
    float span = high - low;
    if (span <= 0.0f) return low;
    float rel = fabsf(coord - low);
    float period = 2.0f * span;
    float rem = rel - floorf(rel / period) * period;
    return (rem <= span) ? (low + rem) : (high - (rem - span));
}

__device__ __forceinline__ float fire_sample_pixel(
    const unsigned char* input,
    unsigned long long plane,
    int y,
    int x,
    int h_in,
    int w_in,
    int padding_mode,
    int dtype_code
) {
    if (padding_mode == 1) {
        if (y < 0) y = 0; else if (y >= h_in) y = h_in - 1;
        if (x < 0) x = 0; else if (x >= w_in) x = w_in - 1;
    }
    if (y < 0 || y >= h_in || x < 0 || x >= w_in) return 0.0f;
    return fire_load_elem(input, plane + (unsigned long long)y * (unsigned int)w_in + (unsigned int)x, dtype_code);
}

extern "C" __global__ void fire_hip_grid_sample_2d_fwd(
    const unsigned char* __restrict__ input,
    const unsigned char* __restrict__ grid,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int channels,
    unsigned int h_in,
    unsigned int w_in,
    unsigned int h_out,
    unsigned int w_out,
    int interp_mode,
    int padding_mode,
    int align_corners,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * channels * h_out * w_out;
    if (idx >= total) return;

    unsigned int ox = (unsigned int)(idx % w_out);
    unsigned long long t = idx / w_out;
    unsigned int oy = (unsigned int)(t % h_out);
    t /= h_out;
    unsigned int c = (unsigned int)(t % channels);
    unsigned int n = (unsigned int)(t / channels);

    unsigned long long g_idx = (((unsigned long long)n * h_out + oy) * w_out + ox) * 2ULL;
    float gx = fire_load_elem(grid, g_idx + 0ULL, dtype_code);
    float gy = fire_load_elem(grid, g_idx + 1ULL, dtype_code);

    float ix = (align_corners != 0)
        ? ((gx + 1.0f) * 0.5f * (float)(w_in > 0u ? w_in - 1u : 0u))
        : (((gx + 1.0f) * (float)w_in - 1.0f) * 0.5f);
    float iy = (align_corners != 0)
        ? ((gy + 1.0f) * 0.5f * (float)(h_in > 0u ? h_in - 1u : 0u))
        : (((gy + 1.0f) * (float)h_in - 1.0f) * 0.5f);

    if (padding_mode == 2) {
        float x_low = (align_corners != 0) ? 0.0f : -0.5f;
        float x_high = (align_corners != 0) ? (float)(w_in > 0u ? w_in - 1u : 0u) : ((float)w_in - 0.5f);
        float y_low = (align_corners != 0) ? 0.0f : -0.5f;
        float y_high = (align_corners != 0) ? (float)(h_in > 0u ? h_in - 1u : 0u) : ((float)h_in - 0.5f);
        ix = fire_grid_reflect(ix, x_low, x_high);
        iy = fire_grid_reflect(iy, y_low, y_high);
    }

    unsigned long long plane = ((unsigned long long)n * channels + c) * h_in * w_in;
    float val = 0.0f;
    if (interp_mode == 1) {
        int rx = (int)rintf(ix);
        int ry = (int)rintf(iy);
        val = fire_sample_pixel(input, plane, ry, rx, (int)h_in, (int)w_in, padding_mode, dtype_code);
    } else {
        int x0 = (int)floorf(ix);
        int y0 = (int)floorf(iy);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        float wx1 = ix - (float)x0;
        float wy1 = iy - (float)y0;
        float wx0 = 1.0f - wx1;
        float wy0 = 1.0f - wy1;
        float v00 = fire_sample_pixel(input, plane, y0, x0, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v01 = fire_sample_pixel(input, plane, y0, x1, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v10 = fire_sample_pixel(input, plane, y1, x0, (int)h_in, (int)w_in, padding_mode, dtype_code);
        float v11 = fire_sample_pixel(input, plane, y1, x1, (int)h_in, (int)w_in, padding_mode, dtype_code);
        val = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    }
    fire_store_elem(out, idx, dtype_code, val);
}
"#
);

/// HIP C++ Quantization kernels (`fire_hip_int8_linear`, `fire_hip_int4_linear`,
/// `fire_hip_nf4_linear`, `fire_hip_fake_quantize_per_tensor`, `fire_hip_fake_quantize_per_channel`).
pub const HIP_QUANT_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_int8_linear(
    const unsigned char* __restrict__ x,
    const signed char* __restrict__ w_q,
    const float* __restrict__ scales,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;

    float acc = 0.0f;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * k;
    for (unsigned int i = 0u; i < k; ++i) {
        acc += fire_load_elem(x, x_base + i, dtype_code) * (float)w_q[w_base + i];
    }
    float val = acc * scales[col];
    if (has_bias != 0) val += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, val);
}

extern "C" __global__ void fire_hip_int4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int group_size,
    int has_zeros,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n || group_size == 0u) return;

    unsigned int groups_per_row = (k + group_size - 1u) / group_size;
    unsigned int packed_k = (k + 1u) / 2u;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * packed_k;

    float acc = 0.0f;
    for (unsigned int i = 0u; i < k; ++i) {
        unsigned char byte = w_packed[w_base + (i >> 1u)];
        unsigned int nibble = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        unsigned int g = i / group_size;
        unsigned long long g_idx = (unsigned long long)col * groups_per_row + g;
        float sc = scales[g_idx];
        float zp = (has_zeros != 0) ? zeros[g_idx] : 8.0f;
        float w = ((float)nibble - zp) * sc;
        acc += fire_load_elem(x, x_base + i, dtype_code) * w;
    }
    if (has_bias != 0) acc += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, acc);
}

__device__ __forceinline__ float fire_nf4_dequant_lut(unsigned int idx) {
    switch (idx & 0x0Fu) {
        case 0u:  return -1.0f;
        case 1u:  return -0.6961928009986877f;
        case 2u:  return -0.5250730514526367f;
        case 3u:  return -0.39491748809814453f;
        case 4u:  return -0.28444138169288635f;
        case 5u:  return -0.18477343022823334f;
        case 6u:  return -0.09105003625154495f;
        case 7u:  return  0.0f;
        case 8u:  return  0.07958029955625534f;
        case 9u:  return  0.16093020141124725f;
        case 10u: return  0.24611230194568634f;
        case 11u: return  0.33791524171829224f;
        case 12u: return  0.44070982933044434f;
        case 13u: return  0.5626170039176941f;
        case 14u: return  0.7229568362236023f;
        default:  return  1.0f;
    }
}

extern "C" __global__ void fire_hip_nf4_linear(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ absmax,
    const unsigned char* __restrict__ bias,
    unsigned char* __restrict__ out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    unsigned int group_size,
    int has_bias,
    int dtype_code
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n || group_size == 0u) return;

    unsigned int groups_per_row = (k + group_size - 1u) / group_size;
    unsigned int packed_k = (k + 1u) / 2u;
    unsigned long long x_base = (unsigned long long)row * k;
    unsigned long long w_base = (unsigned long long)col * packed_k;

    float acc = 0.0f;
    for (unsigned int i = 0u; i < k; ++i) {
        unsigned char byte = w_packed[w_base + (i >> 1u)];
        unsigned int nibble = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        unsigned int g = i / group_size;
        float sc = absmax[(unsigned long long)col * groups_per_row + g];
        float w = fire_nf4_dequant_lut(nibble) * sc;
        acc += fire_load_elem(x, x_base + i, dtype_code) * w;
    }
    if (has_bias != 0) acc += fire_load_elem(bias, col, dtype_code);
    fire_store_elem(out, (unsigned long long)row * n + col, dtype_code, acc);
}

extern "C" __global__ void fire_hip_fake_quantize_per_tensor(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long n,
    float scale,
    int zero_point,
    int quant_min,
    int quant_max,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, idx, dtype_code);
    float q = rintf(v / scale) + (float)zero_point;
    q = fminf(fmaxf(q, (float)quant_min), (float)quant_max);
    fire_store_elem(out, idx, dtype_code, (q - (float)zero_point) * scale);
}

extern "C" __global__ void fire_hip_fake_quantize_per_channel(
    const unsigned char* __restrict__ x,
    const float* __restrict__ scales,
    const int* __restrict__ zero_points,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long channels,
    unsigned long long inner,
    int quant_min,
    int quant_max,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * channels * inner;
    if (idx >= total || channels == 0ULL || inner == 0ULL) return;
    unsigned long long c = (idx / inner) % channels;
    float sc = scales[c];
    int zp = zero_points[c];
    float v = fire_load_elem(x, idx, dtype_code);
    float q = rintf(v / sc) + (float)zp;
    q = fminf(fmaxf(q, (float)quant_min), (float)quant_max);
    fire_store_elem(out, idx, dtype_code, (q - (float)zp) * sc);
}
"#
);

/// HIP C++ Scan, Search, Membership, Scatter, and Pairwise Distance kernels
/// (`fire_hip_cumsum_scan`, `fire_hip_cummax_cummin`, `fire_hip_logcumsumexp`,
/// `fire_hip_searchsorted`, `fire_hip_isin`, `fire_hip_scatter_add`, `fire_hip_cdist_fwd`).
pub const HIP_TENSOR_OPS_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_hip_cumsum_scan(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = 0.0f;
    for (unsigned long long a = 0ULL; a < axis; ++a) {
        acc += fire_load_elem(x, base + a * inner, dtype_code);
        fire_store_elem(out, base + a * inner, dtype_code, acc);
    }
}

extern "C" __global__ void fire_hip_cummax_cummin(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ values_out,
    int* __restrict__ indices_out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int is_min,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float best = fire_load_elem(x, base, dtype_code);
    int best_idx = 0;
    fire_store_elem(values_out, base, dtype_code, best);
    if (indices_out != 0) indices_out[base] = 0;

    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        int better = (is_min != 0)
            ? (v <= best || (fire_isnan_f32(v) && !fire_isnan_f32(best)))
            : (v >= best || (fire_isnan_f32(v) && !fire_isnan_f32(best)));
        if (better) {
            best = v;
            best_idx = (int)a;
        }
        fire_store_elem(values_out, base + a * inner, dtype_code, best);
        if (indices_out != 0) indices_out[base + a * inner] = best_idx;
    }
}

extern "C" __global__ void fire_hip_logcumsumexp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner || axis == 0ULL) return;
    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    float acc = fire_load_elem(x, base, dtype_code);
    fire_store_elem(out, base, dtype_code, acc);
    for (unsigned long long a = 1ULL; a < axis; ++a) {
        float v = fire_load_elem(x, base + a * inner, dtype_code);
        if (fire_isnan_f32(acc) || fire_isnan_f32(v)) {
            acc = fire_qnan_f32();
        } else {
            float hi = fmaxf(acc, v);
            float lo = fminf(acc, v);
            acc = fire_isinf_f32(hi) ? hi : (hi + log1pf(expf(lo - hi)));
        }
        fire_store_elem(out, base + a * inner, dtype_code, acc);
    }
}

extern "C" __global__ void fire_hip_searchsorted(
    const unsigned char* __restrict__ sorted_seq,
    const unsigned char* __restrict__ values,
    int* __restrict__ out,
    unsigned long long batch,
    unsigned long long seq_len,
    unsigned long long num_values,
    int seq_is_1d,
    int right_mode,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * num_values;
    if (flat >= total) return;

    unsigned long long b = flat / num_values;
    unsigned long long seq_base = (seq_is_1d != 0) ? 0ULL : (b * seq_len);
    float target = fire_load_elem(values, flat, dtype_code);
    if (fire_isnan_f32(target)) {
        out[flat] = (int)seq_len;
        return;
    }

    unsigned long long lo = 0ULL;
    unsigned long long hi = seq_len;
    while (lo < hi) {
        unsigned long long mid = lo + ((hi - lo) >> 1ULL);
        float mv = fire_load_elem(sorted_seq, seq_base + mid, dtype_code);
        int go_right = (right_mode != 0) ? (mv <= target) : (mv < target);
        if (go_right) lo = mid + 1ULL;
        else hi = mid;
    }
    out[flat] = (int)lo;
}

extern "C" __global__ void fire_hip_isin(
    const unsigned char* __restrict__ elements,
    const unsigned char* __restrict__ test_elements,
    unsigned char* __restrict__ out_mask,
    unsigned long long n_elems,
    unsigned long long n_test,
    int invert,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float e = fire_load_elem(elements, idx, dtype_code);
    unsigned char found = 0u;
    for (unsigned long long j = 0ULL; j < n_test; ++j) {
        float t = fire_load_elem(test_elements, j, dtype_code);
        if (e == t) {
            found = 1u;
            break;
        }
    }
    out_mask[idx] = (invert != 0) ? (unsigned char)(1u - found) : found;
}

extern "C" __global__ void fire_hip_scatter_add(
    const unsigned char* __restrict__ src,
    const int* __restrict__ indices,
    float* __restrict__ dst,
    unsigned long long outer,
    unsigned long long src_axis,
    unsigned long long dst_axis,
    unsigned long long inner,
    int dtype_code
) {
    unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * src_axis * inner;
    if (flat >= total || inner == 0ULL) return;

    unsigned long long i = flat % inner;
    unsigned long long t = flat / inner;
    unsigned long long o = t / src_axis;

    int dst_pos = indices[flat];
    if (dst_pos < 0 || (unsigned long long)dst_pos >= dst_axis) return;
    float v = fire_load_elem(src, flat, dtype_code);
    atomicAdd(&dst[(o * dst_axis + (unsigned long long)dst_pos) * inner + i], v);
}

extern "C" __global__ void fire_hip_cdist_fwd(
    const unsigned char* __restrict__ x1,
    const unsigned char* __restrict__ x2,
    unsigned char* __restrict__ out,
    unsigned int batch,
    unsigned int p_len,
    unsigned int r_len,
    unsigned int feat_dim,
    float p_norm,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * p_len * r_len;
    if (idx >= total) return;

    unsigned int ri = (unsigned int)(idx % r_len);
    unsigned long long t = idx / r_len;
    unsigned int pi = (unsigned int)(t % p_len);
    unsigned int b = (unsigned int)(t / p_len);

    unsigned long long x1_base = ((unsigned long long)b * p_len + pi) * feat_dim;
    unsigned long long x2_base = ((unsigned long long)b * r_len + ri) * feat_dim;

    float dist = 0.0f;
    if (p_norm == 2.0f) {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff)) {
                has_nan = 1;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan != 0) {
            dist = fire_qnan_f32();
        } else if (max_abs == 0.0f || fire_isinf_f32(max_abs)) {
            dist = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int d = 0u; d < feat_dim; ++d) {
                float scaled = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code)) / max_abs;
                acc += scaled * scaled;
            }
            dist = max_abs * sqrtf(acc);
        }
    } else if (p_norm == 1.0f) {
        float acc = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            acc += fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
        }
        dist = acc;
    } else if (p_norm == 0.0f) {
        float cnt = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code);
            if (fire_isnan_f32(diff)) {
                cnt = diff;
                break;
            }
            if (diff != 0.0f) cnt += 1.0f;
        }
        dist = cnt;
    } else if (fire_isinf_f32(p_norm) && p_norm > 0.0f) {
        float mx = 0.0f;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff) || (!fire_isnan_f32(mx) && diff > mx)) mx = diff;
        }
        dist = mx;
    } else {
        float max_abs = 0.0f;
        int has_nan = 0;
        for (unsigned int d = 0u; d < feat_dim; ++d) {
            float diff = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code));
            if (fire_isnan_f32(diff)) {
                has_nan = 1;
                break;
            }
            if (diff > max_abs) max_abs = diff;
        }
        if (has_nan != 0) {
            dist = fire_qnan_f32();
        } else if (max_abs == 0.0f || fire_isinf_f32(max_abs)) {
            dist = max_abs;
        } else {
            float acc = 0.0f;
            for (unsigned int d = 0u; d < feat_dim; ++d) {
                float scaled = fabsf(fire_load_elem(x1, x1_base + d, dtype_code) - fire_load_elem(x2, x2_base + d, dtype_code)) / max_abs;
                acc += powf(scaled, p_norm);
            }
            dist = max_abs * powf(acc, 1.0f / p_norm);
        }
    }
    fire_store_elem(out, idx, dtype_code, dist);
}
"#
);

/// HIP C++ Special math, integer bitwise, and masked reduction kernels
/// (`fire_hip_special_unary`, `fire_hip_special_binary`, `fire_hip_bitwise_int`, `fire_hip_masked_reduce`).
pub const HIP_SPECIAL_BITWISE_MASKED_SRC: &str = concat!(
    hip_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_digamma_f32(float x) {
    if (fire_isnan_f32(x)) return x;
    if (x == 0.0f) return copysignf(fire_u32_to_f32(0x7F800000u), -x);
    float res = 0.0f;
    if (x < 0.0f) {
        const float PI = 3.14159265358979323846f;
        if (floorf(x) == x) return fire_qnan_f32();
        float frac = x - floorf(x);
        if (frac == 0.0f) return fire_qnan_f32();
        res -= PI / tanf(PI * ((frac == 1.0f) ? x : frac));
        x = 1.0f - x;
    }
    while (x < 6.0f) {
        res -= 1.0f / x;
        x += 1.0f;
    }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    res += logf(x) - 0.5f * inv - inv2 * (1.0f / 12.0f - inv2 * (1.0f / 120.0f - inv2 / 252.0f));
    return res;
}

__device__ __forceinline__ float fire_i0_f32(float x) {
    float ax = fabsf(x);
    if (fire_isinf_f32(ax)) return fire_u32_to_f32(0x7F800000u);
    if (ax < 3.75f) {
        float y = (x / 3.75f);
        y *= y;
        return 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f
            + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
    }
    float y = 3.75f / ax;
    float poly = 0.39894228f + y * (0.01328592f + y * (0.00225319f
        + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
        + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f)))))));
    float h = expf(0.5f * ax);
    return (h / sqrtf(ax)) * poly * h;
}

extern "C" __global__ void fire_hip_special_unary(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = fire_load_elem(x, idx, dtype_code);
    float r = v;
    switch (op_code) {
        case 0u:  r = lgammaf(v); break;
        case 1u:  r = fire_digamma_f32(v); break;
        case 2u:  r = erff(v); break;
        case 3u:  r = erfcf(v); break;
        case 4u:  r = 0.5f * erfcf(-v * 0.7071067811865475244f); break;
        case 5u:  r = fire_i0_f32(v); break;
        case 6u:  {
            float px = 3.14159265358979323846f * v;
            r = (fabsf(px) < 1.0e-6f) ? 1.0f : (sinf(px) / px);
            break;
        }
        case 7u: {
            if (fire_isnan_f32(v)) r = v;
            else if (v > 0.0f) r = -v * logf(v);
            else if (v == 0.0f) r = 0.0f;
            else r = fire_u32_to_f32(0xFF800000u);
            break;
        }
        case 8u:  r = logf(v / (1.0f - v)); break;
        case 9u:  r = exp2f(v); break;
        case 10u: r = log2f(v); break;
        case 11u: r = log10f(v); break;
        case 12u: r = tanf(v); break;
        case 13u: r = asinhf(v); break;
        case 14u: r = acoshf(v); break;
        case 15u: r = atanhf(v); break;
        case 16u: r = cbrtf(v); break;
        default:  r = v; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}

extern "C" __global__ void fire_hip_special_binary(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long n,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float av = fire_load_elem(a, idx, dtype_code);
    float bv = fire_load_elem(b, idx, dtype_code);
    float r = 0.0f;
    switch (op_code) {
        case 0u: r = atan2f(av, bv); break;
        case 1u: r = hypotf(av, bv); break;
        case 2u: r = powf(av, bv); break;
        case 3u: r = copysignf(av, bv); break;
        case 4u: r = fmodf(av, bv); break;
        case 5u: r = remainderf(av, bv); break;
        case 6u: r = (av == 0.0f && !fire_isnan_f32(bv)) ? 0.0f : (av * logf(bv)); break;
        case 7u: r = (av == 0.0f && !fire_isnan_f32(bv)) ? 0.0f : (av * log1pf(bv)); break;
        case 8u: {
            if (fire_isnan_f32(av) || fire_isnan_f32(bv)) {
                r = fire_qnan_f32();
            } else {
                float hi = fmaxf(av, bv);
                float lo = fminf(av, bv);
                r = fire_isinf_f32(hi) ? hi : (hi + log1pf(expf(lo - hi)));
            }
            break;
        }
        case 9u: {
            if (fire_isnan_f32(av) || fire_isnan_f32(bv)) {
                r = fire_qnan_f32();
            } else {
                float hi = fmaxf(av, bv);
                float lo = fminf(av, bv);
                r = fire_isinf_f32(hi) ? hi : (hi + log2f(1.0f + exp2f(lo - hi)));
            }
            break;
        }
        default: r = av + bv; break;
    }
    fire_store_elem(out, idx, dtype_code, r);
}

extern "C" __global__ void fire_hip_bitwise_int(
    const long long* __restrict__ a,
    const long long* __restrict__ b,
    long long* __restrict__ out,
    unsigned long long n,
    unsigned int op_code
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    long long av = a[idx];
    long long bv = (b != 0) ? b[idx] : 0LL;
    long long r = 0LL;
    switch (op_code) {
        case 0u: r = av & bv; break;
        case 1u: r = av | bv; break;
        case 2u: r = av ^ bv; break;
        case 3u: r = ~av; break;
        case 4u:
            r = (bv >= 0LL && bv < 64LL)
                ? (long long)(((unsigned long long)av) << (unsigned long long)bv)
                : 0LL;
            break;
        case 5u:
            r = (bv >= 0LL && bv < 64LL)
                ? (av >> (unsigned long long)bv)
                : ((av < 0LL) ? -1LL : 0LL);
            break;
        case 6u:
            r = (bv >= 0LL && bv < 64LL)
                ? (long long)(((unsigned long long)av) >> (unsigned long long)bv)
                : 0LL;
            break;
        default: r = av; break;
    }
    out[idx] = r;
}

extern "C" __global__ void fire_hip_masked_reduce(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ mask,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int op_code,
    int dtype_code
) {
    unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= outer * inner) return;

    unsigned long long o = slice / inner;
    unsigned long long i = slice % inner;
    unsigned long long base = o * axis * inner + i;

    unsigned long long count = 0ULL;
    float sum = 0.0f;
    float best_max = fire_u32_to_f32(0xFF800000u);
    float best_min = fire_u32_to_f32(0x7F800000u);

    for (unsigned long long a = 0ULL; a < axis; ++a) {
        unsigned long long pos = base + a * inner;
        if (mask[pos] == 0u) continue;
        float v = fire_load_elem(x, pos, dtype_code);
        if (count == 0ULL) {
            best_max = v;
            best_min = v;
        } else {
            if (fire_isnan_f32(v) || (!fire_isnan_f32(best_max) && v > best_max)) best_max = v;
            if (fire_isnan_f32(v) || (!fire_isnan_f32(best_min) && v < best_min)) best_min = v;
        }
        sum += v;
        count += 1ULL;
    }

    float res = 0.0f;
    if (op_code == 0u) {
        res = sum;
    } else if (op_code == 1u) {
        res = (count > 0ULL) ? (sum / (float)count) : fire_qnan_f32();
    } else if (op_code == 2u) {
        res = (count > 0ULL) ? best_max : fire_u32_to_f32(0xFF800000u);
    } else {
        res = (count > 0ULL) ? best_min : fire_u32_to_f32(0x7F800000u);
    }
    fire_store_elem(out, slice, dtype_code, res);
}
"#
);

/// Complete catalog of `(entry_symbol_name, hip_cpp_source)` pairs covering all 56 standalone
/// ROCm HIP C++ kernels (Waves 1–10 core/extended + 18 Wave 12 kernels).
pub fn full_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    use crate::rocm::kernels_wave12::{
        HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC, HIP_WAVE12_BINARY_FUSED_SRC,
        HIP_WAVE12_CONV3D_FWD_SRC, HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, HIP_WAVE12_FFT_SPMM_SRC,
        HIP_WAVE12_GRID_SAMPLE_SRC, HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC,
        HIP_WAVE12_NAN_REDUCE_SRC, HIP_WAVE12_ORDER_STATS_SRC, HIP_WAVE12_PROD_BWD_SRC,
        HIP_WAVE12_PROD_FWD_SRC, HIP_WAVE12_SCATTER_REDUCE_BWD_SRC,
        HIP_WAVE12_SCATTER_REDUCE_FWD_SRC, HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC,
        HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC, HIP_WAVE12_UNARY_PRED_SRC,
    };
    &[
        ("fire_hip_unary", HIP_UNARY_SRC),
        ("fire_hip_binary_dense", HIP_BINARY_SRC),
        ("fire_hip_binary_broadcast", HIP_BINARY_SRC),
        ("fire_hip_matmul_tiled", HIP_MATMUL_SRC),
        ("fire_hip_softmax", HIP_SOFTMAX_SRC),
        ("fire_hip_rms_norm", HIP_RMS_NORM_SRC),
        ("fire_hip_scaled_mm", HIP_SCALED_MM_SRC),
        ("fire_hip_reduce_axis", HIP_REDUCE_SRC),
        ("fire_hip_argmax", HIP_REDUCE_SRC),
        ("fire_hip_layer_norm_fwd", HIP_NORM_EXT_SRC),
        ("fire_hip_layer_norm_bwd", HIP_NORM_EXT_SRC),
        ("fire_hip_rms_norm_bwd", HIP_NORM_EXT_SRC),
        ("fire_hip_cross_entropy_fwd", HIP_CROSS_ENTROPY_SRC),
        ("fire_hip_cross_entropy_bwd", HIP_CROSS_ENTROPY_SRC),
        ("fire_hip_embedding_fwd", HIP_EMBEDDING_SRC),
        ("fire_hip_embedding_bwd_atomic", HIP_EMBEDDING_SRC),
        ("fire_hip_sdpa_tiled_fwd", HIP_ATTENTION_SRC),
        ("fire_hip_rope_fwd", HIP_ATTENTION_SRC),
        ("fire_hip_conv2d_fwd", HIP_VISION_SRC),
        ("fire_hip_pool2d_fwd", HIP_VISION_SRC),
        ("fire_hip_affine_grid_2d", HIP_VISION_SRC),
        ("fire_hip_grid_sample_2d_fwd", HIP_VISION_SRC),
        ("fire_hip_int8_linear", HIP_QUANT_SRC),
        ("fire_hip_int4_linear", HIP_QUANT_SRC),
        ("fire_hip_nf4_linear", HIP_QUANT_SRC),
        ("fire_hip_fake_quantize_per_tensor", HIP_QUANT_SRC),
        ("fire_hip_fake_quantize_per_channel", HIP_QUANT_SRC),
        ("fire_hip_cumsum_scan", HIP_TENSOR_OPS_SRC),
        ("fire_hip_cummax_cummin", HIP_TENSOR_OPS_SRC),
        ("fire_hip_logcumsumexp", HIP_TENSOR_OPS_SRC),
        ("fire_hip_searchsorted", HIP_TENSOR_OPS_SRC),
        ("fire_hip_isin", HIP_TENSOR_OPS_SRC),
        ("fire_hip_scatter_add", HIP_TENSOR_OPS_SRC),
        ("fire_hip_cdist_fwd", HIP_TENSOR_OPS_SRC),
        ("fire_hip_special_unary", HIP_SPECIAL_BITWISE_MASKED_SRC),
        ("fire_hip_special_binary", HIP_SPECIAL_BITWISE_MASKED_SRC),
        ("fire_hip_bitwise_int", HIP_SPECIAL_BITWISE_MASKED_SRC),
        ("fire_hip_masked_reduce", HIP_SPECIAL_BITWISE_MASKED_SRC),
        ("fire_hip_wave12_unary_pred", HIP_WAVE12_UNARY_PRED_SRC),
        ("fire_hip_wave12_binary_fused", HIP_WAVE12_BINARY_FUSED_SRC),
        (
            "fire_hip_wave12_logsumexp_fwd",
            HIP_WAVE12_LOGSUMEXP_FWD_SRC,
        ),
        (
            "fire_hip_wave12_logsumexp_bwd",
            HIP_WAVE12_LOGSUMEXP_BWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_fwd",
            HIP_WAVE12_AMAX_AMIN_FWD_SRC,
        ),
        (
            "fire_hip_wave12_amax_amin_bwd",
            HIP_WAVE12_AMAX_AMIN_BWD_SRC,
        ),
        ("fire_hip_wave12_nan_reduce", HIP_WAVE12_NAN_REDUCE_SRC),
        ("fire_hip_wave12_prod_fwd", HIP_WAVE12_PROD_FWD_SRC),
        ("fire_hip_wave12_prod_bwd", HIP_WAVE12_PROD_BWD_SRC),
        (
            "fire_hip_wave12_scatter_reduce_fwd",
            HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_scatter_reduce_bwd",
            HIP_WAVE12_SCATTER_REDUCE_BWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_fwd",
            HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
        ),
        (
            "fire_hip_wave12_segment_reduce_bwd",
            HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC,
        ),
        ("fire_hip_wave12_order_stats", HIP_WAVE12_ORDER_STATS_SRC),
        ("fire_hip_wave12_conv3d_fwd", HIP_WAVE12_CONV3D_FWD_SRC),
        (
            "fire_hip_wave12_conv_transpose2d_fwd",
            HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
        ),
        (
            "fire_hip_wave12_grid_sample_fwd",
            HIP_WAVE12_GRID_SAMPLE_SRC,
        ),
        ("fire_hip_wave12_fft1d", HIP_WAVE12_FFT_SPMM_SRC),
    ]
}

/// Returns the ordered list of all ROCm HIP kernel entry symbol names in [`full_kernel_catalog`].
pub fn rocm_kernel_names() -> Vec<&'static str> {
    full_kernel_catalog()
        .iter()
        .map(|&(name, _)| name)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn full_hip_kernel_catalog_declares_56_standalone_entry_points() {
        let catalog = full_kernel_catalog();
        assert_eq!(catalog.len(), 56);
        assert!(catalog.len() >= 31);

        let names = rocm_kernel_names();
        assert_eq!(names.len(), catalog.len());
        let unique: HashSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), catalog.len(), "kernel names must be unique");

        for &(entry, src) in catalog {
            assert!(!src.is_empty());
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                src.contains(&sig),
                "HIP kernel source for '{entry}' missing expected signature '{sig}'"
            );
            assert!(
                !src.contains("#include"),
                "HIP kernel '{entry}' must be #include-free for standalone HIPRTC compilation"
            );
        }
    }

    #[test]
    fn rocm_op_codes_and_dtype_codes_are_unique_and_valid() {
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
            all_unary.iter().map(|&op| rocm_unary_op_code(op)).collect();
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
            .map(|&op| rocm_binary_op_code(op))
            .collect();
        assert_eq!(binary_codes.len(), all_binary.len());

        let all_reduce = [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Var, ReduceOp::Max];
        let reduce_codes: HashSet<u32> = all_reduce
            .iter()
            .map(|&op| rocm_reduce_op_code(op))
            .collect();
        assert_eq!(reduce_codes.len(), all_reduce.len());

        assert_eq!(rocm_float_dtype_code(DType::F32).expect("f32"), 0);
        assert_eq!(rocm_float_dtype_code(DType::F16).expect("f16"), 1);
        assert_eq!(rocm_float_dtype_code(DType::BF16).expect("bf16"), 2);
        assert_eq!(rocm_float_dtype_code(DType::F8E4M3Fn).expect("f8e4m3"), 3);
        assert_eq!(rocm_float_dtype_code(DType::F8E5M2).expect("f8e5m2"), 4);
        assert!(rocm_float_dtype_code(DType::I32).is_err());
    }

    #[test]
    fn f8e4m3fn_nan_payload_matches_canonical_7ff00000() {
        let start = HIP_DTYPE_HEADER
            .find("fire_f8e4m3fn_to_f32")
            .expect("fire_f8e4m3fn_to_f32 must exist in HIP_DTYPE_HEADER");
        let end = HIP_DTYPE_HEADER[start..]
            .find("fire_f32_to_f8e4m3fn")
            .expect("fire_f32_to_f8e4m3fn must follow fire_f8e4m3fn_to_f32");
        let fn_body = &HIP_DTYPE_HEADER[start..start + end];
        assert!(
            fn_body.contains("0x7FF00000u"),
            "fire_f8e4m3fn_to_f32 must emit canonical 0x7FF00000u NaN payload"
        );
        assert!(
            !fn_body.contains("0x7FC00000u"),
            "fire_f8e4m3fn_to_f32 must not use 0x7FC00000u"
        );
    }

    #[test]
    fn hip_kernels_enforce_fp32_sdpa_and_wave10_parity_invariants() {
        // C3: fire_hip_sdpa_tiled_fwd accumulates in FP32 and writes `out` only once after the K loop.
        let sdpa_start = HIP_ATTENTION_SRC
            .find("fire_hip_sdpa_tiled_fwd")
            .expect("fire_hip_sdpa_tiled_fwd must exist");
        let sdpa_end = HIP_ATTENTION_SRC[sdpa_start..]
            .find("fire_hip_rope_fwd")
            .expect("fire_hip_rope_fwd must follow");
        let sdpa_body = &HIP_ATTENTION_SRC[sdpa_start..sdpa_start + sdpa_end];
        assert!(sdpa_body.contains("float acc = 0.0f;"));
        assert_eq!(
            sdpa_body.matches("fire_store_elem(out,").count(),
            1,
            "fire_hip_sdpa_tiled_fwd must quantize/store to `out` exactly once after K loop"
        );
        assert!(
            !sdpa_body.contains("fire_load_elem(out,"),
            "fire_hip_sdpa_tiled_fwd must never read intermediate sums back from `out`"
        );

        // Minor #6: conv2d guards against c_in < groups || c_out < groups.
        assert!(HIP_VISION_SRC.contains("groups == 0u || c_in < groups || c_out < groups"));
        // Minor #7: pool2d latches the first NaN.
        assert!(HIP_VISION_SRC.contains(
            "(!found) || (fire_isnan_f32(v) && !fire_isnan_f32(best)) || (!fire_isnan_f32(best) && v > best)"
        ));

        // M6 + M11: cdist p==0 propagates NaN, uses fire_isinf_f32(p_norm), and scales L2/Lp by max_abs.
        assert!(!HIP_TENSOR_OPS_SRC.contains("p_norm > 1.0e30f"));
        assert!(HIP_TENSOR_OPS_SRC.contains("fire_isinf_f32(p_norm)"));
        assert!(HIP_TENSOR_OPS_SRC.contains("/ max_abs"));
        // M10: logcumsumexp inf guard & searchsorted NaN -> seq_len.
        assert!(HIP_TENSOR_OPS_SRC.contains("fire_isinf_f32(hi) ? hi"));
        assert!(HIP_TENSOR_OPS_SRC.contains("if (fire_isnan_f32(target))"));

        // M8: bitwise_int uses unsigned left shift and [0, 64) range check (no & 63LL wrap).
        assert!(!HIP_SPECIAL_BITWISE_MASKED_SRC.contains("bv & 63LL"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
            .contains("((unsigned long long)av) << (unsigned long long)bv"));

        // M10: digamma signed zero, i0 inf, entr NaN-first, logaddexp/logaddexp2 inf guard.
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
            .contains("if (x == 0.0f) return copysignf(fire_u32_to_f32(0x7F800000u), -x);"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC
            .contains("if (fire_isinf_f32(ax)) return fire_u32_to_f32(0x7F800000u);"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("float h = expf(0.5f * ax);"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("return (h / sqrtf(ax)) * poly * h;"));
        assert!(!HIP_SPECIAL_BITWISE_MASKED_SRC.contains("(expf(ax) / sqrtf(ax))"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("if (fire_isnan_f32(v)) r = v;"));
        assert!(HIP_SPECIAL_BITWISE_MASKED_SRC.contains("fire_isinf_f32(hi) ? hi"));

        // Minor #5: masked_reduce empty Max/Min return -inf/+inf.
        let mr_start = HIP_SPECIAL_BITWISE_MASKED_SRC
            .find("fire_hip_masked_reduce")
            .expect("fire_hip_masked_reduce must exist");
        let mr_body = &HIP_SPECIAL_BITWISE_MASKED_SRC[mr_start..];
        assert!(mr_body.contains("(count > 0ULL) ? best_max : fire_u32_to_f32(0xFF800000u)"));
        assert!(mr_body.contains("(count > 0ULL) ? best_min : fire_u32_to_f32(0x7F800000u)"));
    }
}
