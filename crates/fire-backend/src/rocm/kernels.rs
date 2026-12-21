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

pub mod core_attn_spatial_src;
pub mod quant_scan_special_src;

pub use core_attn_spatial_src::*;
pub use quant_scan_special_src::*;

/// Self-contained IEEE-754 F32/F16/BF16/F8E4M3Fn/F8E5M2 conversion preamble for HIPRTC.
pub const HIP_DTYPE_HEADER: &str = hip_dtype_header_str!();

/// Complete catalog of `(entry_symbol_name, hip_cpp_source)` pairs covering all 56 standalone
/// ROCm HIP C++ kernels (Waves 1–10 core/extended + 18 Wave 12 kernels).
pub fn full_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    use crate::rocm::kernels_reduce_scatter::{
        HIP_WAVE12_AMAX_AMIN_BWD_SRC, HIP_WAVE12_AMAX_AMIN_FWD_SRC, HIP_WAVE12_BINARY_FUSED_SRC,
        HIP_WAVE12_LOGSUMEXP_BWD_SRC, HIP_WAVE12_LOGSUMEXP_FWD_SRC, HIP_WAVE12_NAN_REDUCE_SRC,
        HIP_WAVE12_ORDER_STATS_SRC, HIP_WAVE12_PROD_BWD_SRC, HIP_WAVE12_PROD_FWD_SRC,
        HIP_WAVE12_SCATTER_REDUCE_BWD_SRC, HIP_WAVE12_SCATTER_REDUCE_FWD_SRC,
        HIP_WAVE12_SEGMENT_REDUCE_BWD_SRC, HIP_WAVE12_SEGMENT_REDUCE_FWD_SRC,
        HIP_WAVE12_UNARY_PRED_SRC,
    };
    use crate::rocm::kernels_spatial_fft::{
        HIP_WAVE12_CONV3D_FWD_SRC, HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, HIP_WAVE12_FFT_SPMM_SRC,
        HIP_WAVE12_GRID_SAMPLE_SRC,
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
