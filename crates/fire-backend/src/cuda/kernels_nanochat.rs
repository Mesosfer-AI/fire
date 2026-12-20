//! Standalone NVRTC-compilable CUDA C++ kernel sources for NanoChat zero-fallback hot paths:
//! 1. Broadcast binary (`fire_cuda_binary_broadcast`) across `F32`/`F16`/`BF16` and all 8 integer
//!    dtypes (`I8..U64`) up to rank 8.
//! 2. Broadcast linear interpolation (`fire_cuda_lerp_scalar`, `fire_cuda_lerp_tensor`) up to rank 8.
//! 3. Elementwise clamp forward & backward (`fire_cuda_clamp`, `fire_cuda_clamp_bwd`).
//! 4. Fused extended cross-entropy forward, reduction finalize, backward, and valid-target counter
//!    (`fire_cuda_ce_ext_fwd`, `fire_cuda_ce_reduce_finalize`, `fire_cuda_ce_ext_bwd`,
//!    `fire_cuda_count_valid_targets`).
//! 5. Fused shared-memory `RMSNorm` backward (`fire_cuda_rms_norm_bwd`).
//! 6. Analytical unary backward (`fire_cuda_unary_bwd`) covering all 32 [`crate::UnaryOp`] variants.
//! 7. Native bounds-checked embedding forward & atomic backward (`fire_cuda_embedding_fwd`,
//!    `fire_cuda_embedding_bwd`).
//! 8. Half-split RoPE forward & backward (`fire_cuda_apply_rope_fwd`, `fire_cuda_apply_rope_bwd`).
//! 9. Strided in-place mutators (`fire_cuda_fill_strided`, `fire_cuda_copy_into_strided`,
//!    `fire_cuda_axpy_strided`) supporting all 17 dtypes / `F32`/`F16`/`BF16`.
//!
//! Every kernel compiles standalone via NVRTC with zero `#include` directives and zero external
//! CUDA SDK headers, reusing [`crate::cuda::kernels::cuda_dtype_header_str`].

use fire_types::{DType, FireError, FireResult};

use crate::cuda::kernels::cuda_dtype_header_str;

/// By-value 2-operand broadcast descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `200` bytes, `8`-byte aligned. The last word selects a scale layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Broadcast2Meta {
    pub dims: [u64; 8],
    pub sa: [i64; 8],
    pub sb: [i64; 8],
    pub rank: u32,
    pub scale_layout: u32,
}

/// By-value 3-operand broadcast descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `264` bytes, `8`-byte aligned (`dims[8]`, `sa[8]`, `sb[8]`, `sc[8]`, `rank`, `_pad`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Broadcast3Meta {
    pub dims: [u64; 8],
    pub sa: [i64; 8],
    pub sb: [i64; 8],
    pub sc: [i64; 8],
    pub rank: u32,
    pub _pad: u32,
}

/// By-value 1-operand strided view descriptor passed to NVRTC kernels (`rank <= 8`).
///
/// Exact C ABI layout: `136` bytes, `8`-byte aligned (`dims[8]`, `strides[8]`, `rank`, `_pad`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Strided1Meta {
    pub dims: [u64; 8],
    pub strides: [i64; 8],
    pub rank: u32,
    pub _pad: u32,
}

/// Maximum number of parameter quadruples dispatched in one `fire_cuda_adamw_f32_multi_step` launch.
pub const ADAMW_MULTI_MAX_BATCH: usize = 16;

/// By-value multi-tensor AdamW batch descriptor passed to `fire_cuda_adamw_f32_multi_step`.
///
/// Exact C ABI layout: `1216` bytes, `8`-byte aligned with zero padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FireAdamwBatch {
    pub param: [u64; ADAMW_MULTI_MAX_BATCH],
    pub grad: [u64; ADAMW_MULTI_MAX_BATCH],
    pub first: [u64; ADAMW_MULTI_MAX_BATCH],
    pub second: [u64; ADAMW_MULTI_MAX_BATCH],
    pub n: [u64; ADAMW_MULTI_MAX_BATCH],
    pub coeffs: [[f32; 7]; ADAMW_MULTI_MAX_BATCH],
    pub first_block: [u32; ADAMW_MULTI_MAX_BATCH],
    pub dtypes: [[u8; 4]; ADAMW_MULTI_MAX_BATCH],
}

/// Maps NanoChat native floating-point [`DType`] (`F32`, `F16`, `BF16`) to the core kernel
/// dtype code (`0=F32, 1=F16, 2=BF16`).
#[inline]
pub fn cuda_nanochat_float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA NanoChat float kernel supports F32/F16/BF16, got {other}"
        ))),
    }
}

/// Maps supported broadcast binary [`DType`] (`F32`, `F16`, `BF16`, and all 8 integer dtypes
/// `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) to its canonical `DType::to_u8()` code.
#[inline]
pub fn cuda_nanochat_binary_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32
        | DType::F16
        | DType::BF16
        | DType::I8
        | DType::U8
        | DType::I16
        | DType::U16
        | DType::I32
        | DType::U32
        | DType::I64
        | DType::U64 => Ok(i32::from(dtype.to_u8())),
        other => Err(FireError::DTypeMismatch(format!(
            "CUDA binary broadcast kernel does not support dtype {other}"
        ))),
    }
}

/// Encodes a scalar `f64` value into its little-endian raw byte pattern (up to 16 bytes) for
/// any of the 17 Fire [`DType`] variants, matching `encode_scalar_raw_bits` / CPU cast semantics.
#[inline]
pub fn encode_fill_pattern_16(dtype: DType, val: f64) -> [u8; 16] {
    let mut pat = [0u8; 16];
    match dtype {
        DType::F32 => pat[..4].copy_from_slice(&(val as f32).to_le_bytes()),
        DType::F16 => pat[..2].copy_from_slice(&DType::f32_to_f16_bits(val as f32).to_le_bytes()),
        DType::BF16 => pat[..2].copy_from_slice(&DType::f32_to_bf16_bits(val as f32).to_le_bytes()),
        DType::F8E4M3Fn => pat[0] = DType::f32_to_f8e4m3fn_bits(val as f32),
        DType::F8E5M2 => pat[0] = DType::f32_to_f8e5m2_bits(val as f32),
        DType::F64 => pat[..8].copy_from_slice(&val.to_le_bytes()),
        DType::I8 => pat[0] = (val as i8) as u8,
        DType::U8 => pat[0] = val as u8,
        DType::Bool => pat[0] = u8::from(val != 0.0),
        DType::I16 => pat[..2].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => pat[..2].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I32 => pat[..4].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => pat[..4].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I64 => pat[..8].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => pat[..8].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::Complex64 => {
            pat[..4].copy_from_slice(&(val as f32).to_le_bytes());
            pat[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        }
        DType::Complex128 => {
            pat[..8].copy_from_slice(&val.to_le_bytes());
            pat[8..16].copy_from_slice(&0.0f64.to_le_bytes());
        }
    }
    pat
}

macro_rules! cuda_broadcast2_meta_str {
    () => {
        r#"
struct Broadcast2Meta {
    unsigned long long dims[8];
    long long sa[8];
    long long sb[8];
    unsigned int rank;
    unsigned int scale_layout;
};
"#
    };
}

macro_rules! cuda_broadcast3_meta_str {
    () => {
        r#"
struct Broadcast3Meta {
    unsigned long long dims[8];
    long long sa[8];
    long long sb[8];
    long long sc[8];
    unsigned int rank;
    unsigned int _pad;
};
"#
    };
}

macro_rules! cuda_strided1_meta_str {
    () => {
        r#"
struct Strided1Meta {
    unsigned long long dims[8];
    long long strides[8];
    unsigned int rank;
    unsigned int _pad;
};
"#
    };
}

pub(crate) use cuda_broadcast2_meta_str;
pub(crate) use cuda_broadcast3_meta_str;
pub(crate) use cuda_strided1_meta_str;

macro_rules! cuda_nanochat_int8_helpers_str {
    () => {
        r#"
__device__ __forceinline__ int fire_nc_is_unsigned_int(int dt17) {
    return (dt17 == 5 || dt17 == 14 || dt17 == 15 || dt17 == 16) ? 1 : 0;
}

__device__ __forceinline__ long long fire_nc_load_i64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 3) return (long long)(((const int*)buf)[idx]);
    if (dt17 == 4) return (long long)(((const signed char*)buf)[idx]);
    if (dt17 == 7) return ((const long long*)buf)[idx];
    if (dt17 == 13) return (long long)(((const short*)buf)[idx]);
    return 0LL;
}

__device__ __forceinline__ unsigned long long fire_nc_load_u64(
    const unsigned char* buf,
    unsigned long long idx,
    int dt17
) {
    if (dt17 == 5) return (unsigned long long)buf[idx];
    if (dt17 == 14) return (unsigned long long)(((const unsigned short*)buf)[idx]);
    if (dt17 == 15) return (unsigned long long)(((const unsigned int*)buf)[idx]);
    if (dt17 == 16) return ((const unsigned long long*)buf)[idx];
    return 0ULL;
}

__device__ __forceinline__ void fire_nc_store_i64(
    unsigned char* buf,
    unsigned long long idx,
    int dt17,
    long long v
) {
    if (dt17 == 3) ((int*)buf)[idx] = (int)v;
    else if (dt17 == 4) ((signed char*)buf)[idx] = (signed char)v;
    else if (dt17 == 7) ((long long*)buf)[idx] = v;
    else if (dt17 == 13) ((short*)buf)[idx] = (short)v;
}

__device__ __forceinline__ void fire_nc_store_u64(
    unsigned char* buf,
    unsigned long long idx,
    int dt17,
    unsigned long long v
) {
    if (dt17 == 5) buf[idx] = (unsigned char)v;
    else if (dt17 == 14) ((unsigned short*)buf)[idx] = (unsigned short)v;
    else if (dt17 == 15) ((unsigned int*)buf)[idx] = (unsigned int)v;
    else if (dt17 == 16) ((unsigned long long*)buf)[idx] = v;
}
"#
    };
}

// ============================================================================
// 1. Broadcast Binary (`fire_cuda_binary_broadcast`)
// ============================================================================

/// Standalone NVRTC broadcast binary kernel (`fire_cuda_binary_broadcast`) supporting rank <= 8
/// with signed strides across `F32`/`F16`/`BF16` and all 8 integer dtypes (`I8..U64`) for
/// `BinaryOp::{Add, Sub, Mul, Div, Maximum, Minimum}`.
pub const CUDA_NANOCHAT_BINARY_BROADCAST_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast2_meta_str!(),
    cuda_nanochat_int8_helpers_str!(),
    r#"
__device__ __forceinline__ float fire_nc_apply_binary_f32(unsigned int op_code, float a, float b) {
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

extern "C" __global__ void fire_cuda_binary_broadcast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    unsigned long long a_off,
    unsigned long long b_off,
    unsigned long long n,
    Broadcast2Meta meta,
    unsigned int op_code,
    int dt17
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_flt = (dt17 == 0 || dt17 == 1 || dt17 == 2) ? 1 : 0;
    int is_u = fire_nc_is_unsigned_int(dt17);

    // FP32 [batch, rows, cols] with dense per-matrix, row or column scales.
    // Only the relative index is 32-bit. Both views may have large offsets.
    if (meta.scale_layout != 0u) {
        const unsigned int cols = (unsigned int)meta.dims[2];
        const unsigned int plane = (unsigned int)meta.dims[1] * cols;
        const float* x = (const float*)a + a_off;
        const float* scales = (const float*)b + b_off;
        for (unsigned long long flat = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
             flat < n; flat += step) {
            unsigned int i = (unsigned int)flat;
            unsigned int j;
            if (meta.scale_layout == 1u) j = i / plane;
            else if (meta.scale_layout == 2u) j = i / cols;
            else j = (i / plane) * cols + i % cols;
            ((float*)out)[i] = fire_nc_apply_binary_f32(op_code, x[i], scales[j]);
        }
        return;
    }

    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        long long ai = (long long)a_off;
        long long bi = (long long)b_off;
        if (meta.rank == 1u) {
            ai += (long long)flat * meta.sa[0];
            bi += (long long)flat * meta.sb[0];
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
        } else if (dt17 == 1 && n <= 0xffffffffULL && meta.rank > 1u) {
            // Each dimension is bounded by the nonempty output. Keep signed
            // strides and storage offsets wide, and skip division on axis 0.
            unsigned int rem = (unsigned int)flat;
            for (int d = (int)meta.rank - 1; d > 0; --d) {
                unsigned int dim = (unsigned int)meta.dims[d];
                unsigned int coord = rem % dim;
                rem /= dim;
                ai += (long long)coord * meta.sa[d];
                bi += (long long)coord * meta.sb[d];
            }
            ai += (long long)rem * meta.sa[0];
            bi += (long long)rem * meta.sb[0];
#endif
        } else {
            unsigned long long rem = flat;
            for (int d = (int)meta.rank - 1; d >= 0; --d) {
                unsigned long long dim = meta.dims[d];
                unsigned long long coord = rem % dim;
                rem /= dim;
                ai += (long long)coord * meta.sa[d];
                bi += (long long)coord * meta.sb[d];
            }
        }
        unsigned long long a_idx = (unsigned long long)ai;
        unsigned long long b_idx = (unsigned long long)bi;

        if (is_flt != 0) {
            float av = fire_load_elem(a, a_idx, dt17);
            float bv = fire_load_elem(b, b_idx, dt17);
            fire_store_elem(out, flat, dt17, fire_nc_apply_binary_f32(op_code, av, bv));
        } else if (is_u != 0) {
            unsigned long long av = fire_nc_load_u64(a, a_idx, dt17);
            unsigned long long bv = fire_nc_load_u64(b, b_idx, dt17);
            unsigned long long r = 0ULL;
            if (op_code == 0u) r = av + bv;
            else if (op_code == 1u) r = av - bv;
            else if (op_code == 2u) r = av * bv;
            else if (op_code == 3u) r = (bv != 0ULL) ? (av / bv) : 0ULL;
            else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_nc_store_u64(out, flat, dt17, r);
        } else {
            long long av = fire_nc_load_i64(a, a_idx, dt17);
            long long bv = fire_nc_load_i64(b, b_idx, dt17);
            long long r = 0LL;
            if (op_code == 0u) r = (long long)((unsigned long long)av + (unsigned long long)bv);
            else if (op_code == 1u) r = (long long)((unsigned long long)av - (unsigned long long)bv);
            else if (op_code == 2u) r = (long long)((unsigned long long)av * (unsigned long long)bv);
            else if (op_code == 3u) {
                if (bv == 0LL) r = 0LL;
                else if (av == (-9223372036854775807LL - 1LL) && bv == -1LL) r = av;
                else r = av / bv;
            } else if (op_code == 4u) r = (av > bv) ? av : bv;
            else r = (av < bv) ? av : bv;
            fire_nc_store_i64(out, flat, dt17, r);
        }
    }
}
"#
);

// ============================================================================
// 2. Broadcast Lerp (`fire_cuda_lerp_scalar`, `fire_cuda_lerp_tensor`)
// ============================================================================

/// Standalone NVRTC broadcast `lerp(start, end, weight_scalar)` kernel (`fire_cuda_lerp_scalar`)
/// supporting rank <= 8 across `F32`/`F16`/`BF16` with endpoint-exact branch selection.
pub const CUDA_NANOCHAT_LERP_SCALAR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast2_meta_str!(),
    r#"
__device__ __forceinline__ float fire_nc_lerp_f32(float start, float end, float weight) {
    if (fabsf(weight) < 0.5f) {
        return start + weight * (end - start);
    }
    return end - (end - start) * (1.0f - weight);
}

extern "C" __global__ void fire_cuda_lerp_scalar(
    const unsigned char* __restrict__ start,
    const unsigned char* __restrict__ end,
    unsigned char* __restrict__ out,
    unsigned long long start_off,
    unsigned long long end_off,
    unsigned long long n,
    Broadcast2Meta meta,
    float weight,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long si = (long long)start_off;
        long long ei = (long long)end_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            si += (long long)coord * meta.sa[d];
            ei += (long long)coord * meta.sb[d];
        }
        float sv = fire_load_elem(start, (unsigned long long)si, dtype_code);
        float ev = fire_load_elem(end, (unsigned long long)ei, dtype_code);
        fire_store_elem(out, flat, dtype_code, fire_nc_lerp_f32(sv, ev, weight));
    }
}

extern "C" __global__ void fire_cuda_lerp_scalar_inplace(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ end,
    unsigned long long dst_off,
    unsigned long long end_off,
    unsigned long long n,
    float weight,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += step) {
        float start_value = fire_load_elem(dst, dst_off + i, dtype_code);
        float end_value = fire_load_elem(end, end_off + i, dtype_code);
        fire_store_elem(dst, dst_off + i, dtype_code, fire_nc_lerp_f32(start_value, end_value, weight));
    }
}
"#
);

/// Standalone NVRTC 3-way broadcast `lerp(start, end, weight_tensor)` kernel (`fire_cuda_lerp_tensor`)
/// supporting rank <= 8 across `F32`/`F16`/`BF16` with endpoint-exact branch selection.
pub const CUDA_NANOCHAT_LERP_TENSOR_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    cuda_broadcast3_meta_str!(),
    r#"
__device__ __forceinline__ float fire_nc_lerp_f32(float start, float end, float weight) {
    if (fabsf(weight) < 0.5f) {
        return start + weight * (end - start);
    }
    return end - (end - start) * (1.0f - weight);
}

extern "C" __global__ void fire_cuda_lerp_tensor(
    const unsigned char* __restrict__ start,
    const unsigned char* __restrict__ end,
    const unsigned char* __restrict__ weight,
    unsigned char* __restrict__ out,
    unsigned long long start_off,
    unsigned long long end_off,
    unsigned long long weight_off,
    unsigned long long n,
    Broadcast3Meta meta,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long flat = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         flat < n;
         flat += step) {
        unsigned long long rem = flat;
        long long si = (long long)start_off;
        long long ei = (long long)end_off;
        long long wi = (long long)weight_off;
        for (int d = (int)meta.rank - 1; d >= 0; --d) {
            unsigned long long dim = meta.dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            si += (long long)coord * meta.sa[d];
            ei += (long long)coord * meta.sb[d];
            wi += (long long)coord * meta.sc[d];
        }
        float sv = fire_load_elem(start, (unsigned long long)si, dtype_code);
        float ev = fire_load_elem(end, (unsigned long long)ei, dtype_code);
        float wv = fire_load_elem(weight, (unsigned long long)wi, dtype_code);
        fire_store_elem(out, flat, dtype_code, fire_nc_lerp_f32(sv, ev, wv));
    }
}
"#
);

// ============================================================================
// 3. Clamp Forward & Backward (`fire_cuda_clamp`, `fire_cuda_clamp_bwd`)
// ============================================================================

/// Standalone NVRTC elementwise `clamp(x, min, max)` kernel (`fire_cuda_clamp`) across
/// `F32`/`F16`/`BF16`, matching PyTorch NaN propagation and `min > max -> max` semantics.
pub const CUDA_NANOCHAT_CLAMP_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_clamp(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int has_min,
    float min_val,
    unsigned int has_max,
    float max_val,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < n;
         idx += step) {
        float v = fire_load_elem(x, x_off + idx, dtype_code);
        float r = v;
        if (!isnan(v)) {
            if (has_min != 0u) {
                if (isnan(min_val)) {
                    r = __int_as_float(0x7FC00000);
                } else if (r < min_val) {
                    r = min_val;
                }
            }
            if (!isnan(r) && has_max != 0u) {
                if (isnan(max_val)) {
                    r = __int_as_float(0x7FC00000);
                } else if (r > max_val) {
                    r = max_val;
                }
            }
        }
        fire_store_elem(out, idx, dtype_code, r);
    }
}
"#
);

/// Standalone NVRTC elementwise `clamp` backward kernel (`fire_cuda_clamp_bwd`) across
/// `F32`/`F16`/`BF16`, outputting `grad_out` strictly where `(x > min_q) && (x < max_q)`.
pub const CUDA_NANOCHAT_CLAMP_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_clamp_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long go_off,
    unsigned long long x_off,
    unsigned long long n,
    unsigned int has_min,
    float min_val,
    unsigned int has_max,
    float max_val,
    int dtype_code
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < n;
         idx += step) {
        float xv = fire_load_elem(x, x_off + idx, dtype_code);
        float gv = fire_load_elem(grad_out, go_off + idx, dtype_code);
        int ok_min = (has_min == 0u) || (xv > min_val);
        int ok_max = (has_max == 0u) || (xv < max_val);
        float res = (ok_min && ok_max) ? gv : 0.0f;
        fire_store_elem(out, idx, dtype_code, res);
    }
}
"#
);

// ============================================================================
// 4. Fused Cross-Entropy Extended Forward, Finalize, Backward, & Valid Count
// ============================================================================

/// Standalone NVRTC block-reduced cross-entropy forward kernel (`fire_cuda_ce_ext_fwd`).
///
/// Runs 1 block of 256 threads per row `r in 0..rows`, computing per-row `F32` loss and `u32`
/// valid indicator with `ignore_index`, `label_smoothing`, `I32`/`I64` targets, and atomic
/// `err_flag` bounds validation.
pub const CUDA_NANOCHAT_CE_EXT_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_ext_fwd(
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    float* __restrict__ row_loss,
    unsigned int* __restrict__ row_valid,
    unsigned int* __restrict__ err_flag,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[256];
    unsigned int tid = threadIdx.x;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        if (target == ignore_index) {
            if (tid == 0u) {
                row_loss[r] = 0.0f;
                row_valid[r] = 0u;
            }
            __syncthreads();
            continue;
        }
        if (target < 0LL || (unsigned long long)target >= vocab) {
            if (tid == 0u) {
                atomicOr(err_flag, 1u);
                row_loss[r] = 0.0f;
                row_valid[r] = 0u;
            }
            __syncthreads();
            continue;
        }

        unsigned long long base = l_off + r * vocab;

        // Pass 1: row max with NaN propagation.
        float local_max = __int_as_float(0xFF800000);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, base + c, dtype_code);
            if (isnan(v) || (!isnan(local_max) && v > local_max)) {
                local_max = v;
            }
        }
        s_buf[tid] = local_max;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float a = s_buf[tid];
                float b = s_buf[tid + s];
                s_buf[tid] = (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
            }
            __syncthreads();
        }
        float row_max = s_buf[0];
        __syncthreads();

        // Pass 2: sum_exp and shifted sum(row_max - z) for label smoothing.
        float local_sum_exp = 0.0f;
        float local_sum_diff = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, base + c, dtype_code);
            local_sum_exp += expf(v - row_max);
            if (label_smoothing > 0.0f) {
                local_sum_diff += (row_max - v);
            }
        }
        s_buf[tid] = local_sum_exp;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                s_buf[tid] += s_buf[tid + s];
            }
            __syncthreads();
        }
        float sum_exp = s_buf[0];
        __syncthreads();

        float sum_diff = 0.0f;
        if (label_smoothing > 0.0f) {
            s_buf[tid] = local_sum_diff;
            __syncthreads();
            for (unsigned int s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) {
                    s_buf[tid] += s_buf[tid + s];
                }
                __syncthreads();
            }
            sum_diff = s_buf[0];
            __syncthreads();
        }

        if (tid == 0u) {
            float log_sum = logf(sum_exp);
            float lse = row_max + log_sum;
            float nll_part = 0.0f;
            if (label_smoothing < 1.0f) {
                float tz = fire_load_elem(logits, base + (unsigned long long)target, dtype_code);
                nll_part = (1.0f - label_smoothing) * (lse - tz);
            }
            float smooth_part = 0.0f;
            if (label_smoothing > 0.0f) {
                smooth_part = label_smoothing * (log_sum + sum_diff / (float)vocab);
            }
            row_loss[r] = nll_part + smooth_part;
            row_valid[r] = 1u;
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC single-block cross-entropy scalar reduction finalize kernel
/// (`fire_cuda_ce_reduce_finalize`), computing `Mean` (returns `NaN` when `valid_count == 0`) or
/// `Sum` (`0.0` when `valid_count == 0`) entirely on-device.
pub const CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_reduce_finalize(
    const float* __restrict__ row_loss,
    const unsigned int* __restrict__ row_valid,
    unsigned char* __restrict__ out,
    unsigned long long rows,
    unsigned int is_mean,
    int dtype_code
) {
    __shared__ double s_sum[256];
    __shared__ unsigned long long s_cnt[256];
    unsigned int tid = threadIdx.x;

    double local_sum = 0.0;
    unsigned long long local_cnt = 0ULL;
    for (unsigned long long i = (unsigned long long)tid; i < rows; i += 256ULL) {
        if (row_valid[i] != 0u) {
            local_sum += (double)row_loss[i];
            local_cnt += 1ULL;
        }
    }
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float val;
        if (is_mean != 0u) {
            val = (s_cnt[0] == 0ULL)
                ? __int_as_float(0x7FC00000)
                : (float)(s_sum[0] / (double)s_cnt[0]);
        } else {
            val = (float)s_sum[0];
        }
        fire_store_elem(out, 0ULL, dtype_code, val);
    }
}
"#
);

/// Standalone NVRTC block-reduced extended cross-entropy backward kernel (`fire_cuda_ce_ext_bwd`)
/// supporting `ReductionMode::{None, Mean, Sum}`, `ignore_index`, `label_smoothing`, `ext_scale`,
/// `I32`/`I64` targets, and atomic `err_flag` bounds validation across `F32`/`F16`/`BF16`.
pub const CUDA_NANOCHAT_CE_EXT_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_ce_ext_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ logits,
    const unsigned char* __restrict__ targets,
    unsigned char* __restrict__ grad_logits,
    unsigned int* __restrict__ err_flag,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    unsigned long long valid_count,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int dtype_code
) {
    __shared__ float s_buf[256];
    unsigned int tid = threadIdx.x;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned long long out_base = r * vocab;
        if (target == ignore_index) {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }
        if (target < 0LL || (unsigned long long)target >= vocab) {
            if (tid == 0u) {
                atomicOr(err_flag, 1u);
            }
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_logits, out_base + c, dtype_code, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned long long in_base = l_off + r * vocab;

        // Pass 1: row max with NaN propagation.
        float local_max = __int_as_float(0xFF800000);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            if (isnan(v) || (!isnan(local_max) && v > local_max)) {
                local_max = v;
            }
        }
        s_buf[tid] = local_max;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float a = s_buf[tid];
                float b = s_buf[tid + s];
                s_buf[tid] = (isnan(a) || isnan(b)) ? __int_as_float(0x7FC00000) : fmaxf(a, b);
            }
            __syncthreads();
        }
        float row_max = s_buf[0];
        __syncthreads();

        // Pass 2: sum_exp.
        float local_sum_exp = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float v = fire_load_elem(logits, in_base + c, dtype_code);
            local_sum_exp += expf(v - row_max);
        }
        s_buf[tid] = local_sum_exp;
        __syncthreads();
        for (unsigned int s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                s_buf[tid] += s_buf[tid + s];
            }
            __syncthreads();
        }
        float sum_exp = s_buf[0];
        __syncthreads();

        float row_scale = 0.0f;
        if (red_mode == 0u) {
            row_scale = fire_load_elem(grad_out, go_off + r, dtype_code) * ext_scale;
        } else if (red_mode == 1u) {
            if (valid_count > 0ULL) {
                float go_s = fire_load_elem(grad_out, go_off, dtype_code);
                row_scale = (go_s / (float)valid_count) * ext_scale;
            }
        } else {
            row_scale = fire_load_elem(grad_out, go_off, dtype_code) * ext_scale;
        }

        float inv_sum = 1.0f / sum_exp;
        float smooth_w = label_smoothing / (float)vocab;
        float target_w = 1.0f - label_smoothing;
        unsigned long long target_u = (unsigned long long)target;

        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float z = fire_load_elem(logits, in_base + c, dtype_code);
            float p = expf(z - row_max) * inv_sum;
            float q = (c == target_u) ? (smooth_w + target_w) : smooth_w;
            fire_store_elem(grad_logits, out_base + c, dtype_code, row_scale * (p - q));
        }
        __syncthreads();
    }
}
"#
);

/// Standalone NVRTC valid-target counter kernel (`fire_cuda_count_valid_targets`) counting
/// `targets[i] != ignore_index` (and `0 <= targets[i] < vocab` when `vocab > 0`) into a single
/// `u64` device counter.
pub const CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC: &str = r#"
extern "C" __global__ void fire_cuda_count_valid_targets(
    const unsigned char* __restrict__ targets,
    unsigned long long* __restrict__ out_count,
    unsigned long long t_off,
    unsigned long long n,
    unsigned long long vocab,
    long long ignore_index,
    int idx_is_i64
) {
    __shared__ unsigned long long s_cnt[256];
    unsigned int tid = threadIdx.x;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long local_cnt = 0ULL;

    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)tid;
         idx < n;
         idx += step) {
        long long t = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + idx]
            : (long long)(((const int*)targets)[t_off + idx]);
        if (t != ignore_index && (vocab == 0ULL || (t >= 0LL && (unsigned long long)t < vocab))) {
            local_cnt += 1ULL;
        }
    }
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (unsigned int s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] > 0ULL) {
        atomicAdd(out_count, s_cnt[0]);
    }
}
"#;

// ============================================================================
// 5. Fused RMSNorm Backward (`fire_cuda_rms_norm_bwd`)
// ============================================================================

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

// ============================================================================
// 6. Analytical Unary Backward (`fire_cuda_unary_bwd`)
// ============================================================================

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

// ============================================================================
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

// ============================================================================
// 7. Native Embedding Forward & Backward (`fire_cuda_embedding_fwd`, `fire_cuda_embedding_bwd`)
// ============================================================================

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

// ============================================================================
// 8. Half-Split RoPE Forward & Backward (`fire_cuda_apply_rope_fwd`, `fire_cuda_apply_rope_bwd`)
// ============================================================================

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

// ============================================================================
// 9. Strided In-Place Mutators (`fill`, `copy_into`, `axpy`)
// ============================================================================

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

/// One in-place AdamW step over dense `F32`/`F16`/`BF16` parameter, gradient, and moment buffers.
pub const CUDA_NANOCHAT_ADAMW_F32_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_adamw_lerp(float start, float end, float weight) {
    float delta = __fsub_rn(end, start);
    return fabsf(weight) < 0.5f
        ? fmaf(weight, delta, start)
        : fmaf(-__fsub_rn(1.0f, weight), delta, end);
}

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
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if ((param_dt | grad_dt | first_dt | second_dt) == 0) {
        float* __restrict__ pf = (float*)param;
        const float* __restrict__ gf = (const float*)grad;
        float* __restrict__ mf = (float*)first;
        float* __restrict__ vf = (float*)second;
        for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
             i < n;
             i += stride) {
            // Lerp contracts inside the eager kernel. Tensor.add_(alpha=...) rounds the
            // scaled update before adding it to the parameter, using two eager kernels.
            float g = gf[i];
            float p = __fmul_rn(pf[i], decay);
            float m = fire_adamw_lerp(mf[i], g, first_weight);
            float v = fire_adamw_lerp(vf[i], __fmul_rn(g, g), second_weight);
            float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(v, bias2)), epsilon);
            float update = __fmul_rn(negative_step_size, __fdiv_rn(m, denom));
            pf[i] = __fadd_rn(p, update);
            mf[i] = m;
            vf[i] = v;
        }
        return;
    }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        float g = fire_load_elem(grad, i, grad_dt);
        float p = __fmul_rn(fire_load_elem(param, i, param_dt), decay);
        float m = fire_adamw_lerp(fire_load_elem(first, i, first_dt), g, first_weight);
        float v = fire_adamw_lerp(fire_load_elem(second, i, second_dt), __fmul_rn(g, g), second_weight);
        float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(v, bias2)), epsilon);
        float update = __fmul_rn(negative_step_size, __fdiv_rn(m, denom));
        fire_store_elem(param, i, param_dt, __fadd_rn(p, update));
        fire_store_elem(first, i, first_dt, m);
        fire_store_elem(second, i, second_dt, v);
    }
}
"#
);

/// Batched in-place AdamW step (`F32`/`F16`/`BF16`) with fused gradient scaling across up to 16 parameter sets.
pub const CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC: &str = concat!(
    cuda_dtype_header_str!(),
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

__device__ __forceinline__ float fire_adamw_lerp(float start, float end, float weight) {
    float delta = __fsub_rn(end, start);
    return fabsf(weight) < 0.5f
        ? fmaf(weight, delta, start)
        : fmaf(-__fsub_rn(1.0f, weight), delta, end);
}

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
        * (unsigned long long)blockDim.x * 4ULL;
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

    if ((p_dt | g_dt | m_dt | v_dt) == 0) {
        float* __restrict__ param = (float*)batch.param[lo];
        const float* __restrict__ grad = (const float*)batch.grad[lo];
        float* __restrict__ first = (float*)batch.first[lo];
        float* __restrict__ second = (float*)batch.second[lo];

        #pragma unroll
        for (unsigned long long j = 0ULL; j < 4ULL; ++j) {
            unsigned long long i = start + (unsigned long long)threadIdx.x + j * (unsigned long long)blockDim.x;
            if (i < n) {
                float g = (grad_scale == 1.0f) ? grad[i] : __fmul_rn(grad[i], grad_scale);
                float p = __fmul_rn(param[i], decay);
                float m = fire_adamw_lerp(first[i], g, first_weight);
                float v = fire_adamw_lerp(second[i], __fmul_rn(g, g), second_weight);
                float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(v, bias2)), epsilon);
                float update = __fmul_rn(negative_step_size, __fdiv_rn(m, denom));
                param[i] = __fadd_rn(p, update);
                first[i] = m;
                second[i] = v;
            }
        }
        return;
    }

    unsigned char* __restrict__ param = (unsigned char*)batch.param[lo];
    const unsigned char* __restrict__ grad = (const unsigned char*)batch.grad[lo];
    unsigned char* __restrict__ first = (unsigned char*)batch.first[lo];
    unsigned char* __restrict__ second = (unsigned char*)batch.second[lo];

    #pragma unroll
    for (unsigned long long j = 0ULL; j < 4ULL; ++j) {
        unsigned long long i = start + (unsigned long long)threadIdx.x + j * (unsigned long long)blockDim.x;
        if (i < n) {
            float raw_g = fire_load_elem(grad, i, g_dt);
            float g = (grad_scale == 1.0f) ? raw_g : __fmul_rn(raw_g, grad_scale);
            float p = __fmul_rn(fire_load_elem(param, i, p_dt), decay);
            float m = fire_adamw_lerp(fire_load_elem(first, i, m_dt), g, first_weight);
            float v = fire_adamw_lerp(fire_load_elem(second, i, v_dt), __fmul_rn(g, g), second_weight);
            float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(v, bias2)), epsilon);
            float update = __fmul_rn(negative_step_size, __fdiv_rn(m, denom));
            fire_store_elem(param, i, p_dt, __fadd_rn(p, update));
            fire_store_elem(first, i, m_dt, m);
            fire_store_elem(second, i, v_dt, v);
        }
    }
}
"#
);

/// Catalog of standalone NanoChat NVRTC `(entry_symbol_name, cuda_cpp_source)` pairs.
pub fn nanochat_cuda_kernel_catalog() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "fire_cuda_binary_broadcast",
            CUDA_NANOCHAT_BINARY_BROADCAST_SRC,
        ),
        ("fire_cuda_lerp_scalar", CUDA_NANOCHAT_LERP_SCALAR_SRC),
        (
            "fire_cuda_lerp_scalar_inplace",
            CUDA_NANOCHAT_LERP_SCALAR_SRC,
        ),
        ("fire_cuda_lerp_tensor", CUDA_NANOCHAT_LERP_TENSOR_SRC),
        ("fire_cuda_clamp", CUDA_NANOCHAT_CLAMP_SRC),
        ("fire_cuda_clamp_bwd", CUDA_NANOCHAT_CLAMP_BWD_SRC),
        ("fire_cuda_ce_ext_fwd", CUDA_NANOCHAT_CE_EXT_FWD_SRC),
        (
            "fire_cuda_ce_reduce_finalize",
            CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC,
        ),
        ("fire_cuda_ce_ext_bwd", CUDA_NANOCHAT_CE_EXT_BWD_SRC),
        (
            "fire_cuda_count_valid_targets",
            CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
        ),
        ("fire_cuda_rms_norm_bwd", CUDA_NANOCHAT_RMS_NORM_BWD_SRC),
        ("fire_cuda_rms_norm_bwd128", CUDA_NANOCHAT_RMS_NORM_BWD_SRC),
        ("fire_cuda_unary_bwd", CUDA_NANOCHAT_UNARY_BWD_SRC),
        (
            "fire_cuda_tanh_bwd_from_output_f32",
            CUDA_NANOCHAT_TANH_BWD_SRC,
        ),
        ("fire_cuda_embedding_fwd", CUDA_NANOCHAT_EMBEDDING_FWD_SRC),
        ("fire_cuda_embedding_bwd", CUDA_NANOCHAT_EMBEDDING_BWD_SRC),
        (
            "fire_cuda_embedding_bwd_sort",
            CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC,
        ),
        (
            "fire_cuda_embedding_bwd_det",
            CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC,
        ),
        ("fire_cuda_apply_rope_fwd", CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC),
        ("fire_cuda_apply_rope_bwd", CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC),
        ("fire_cuda_fill_strided", CUDA_NANOCHAT_FILL_STRIDED_SRC),
        (
            "fire_cuda_copy_into_strided",
            CUDA_NANOCHAT_COPY_INTO_STRIDED_SRC,
        ),
        ("fire_cuda_axpy_strided", CUDA_NANOCHAT_AXPY_STRIDED_SRC),
        ("fire_cuda_adamw_f32_step", CUDA_NANOCHAT_ADAMW_F32_SRC),
        (
            "fire_cuda_adamw_f32_multi_step",
            CUDA_NANOCHAT_ADAMW_F32_MULTI_SRC,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::mem::{align_of, size_of};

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
                    assert_eq!(
                        stack.pop(),
                        Some(expected),
                        "unbalanced delimiter '{ch}' in NanoChat CUDA kernel '{entry}'"
                    );
                }
                _ => {}
            }
        }
        assert!(!in_string, "unterminated string in '{entry}'");
        assert!(
            stack.is_empty(),
            "unclosed delimiters {stack:?} in '{entry}'"
        );
    }

    #[test]
    fn nanochat_cuda_catalog_has_standalone_balanced_kernels() {
        let catalog = nanochat_cuda_kernel_catalog();
        assert_eq!(catalog.len(), 25);
        let mut seen = HashSet::new();
        for &(entry, src) in catalog {
            assert!(seen.insert(entry), "duplicate kernel '{entry}'");
            assert!(!src.is_empty(), "empty kernel source for '{entry}'");
            assert!(
                !src.contains("#include"),
                "kernel '{entry}' must compile standalone via NVRTC with zero #include directives"
            );
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            let pos = src
                .find(&sig)
                .unwrap_or_else(|| panic!("kernel '{entry}' missing signature '{sig}'"));
            let after = &src[pos + sig.len()..];
            let close = after
                .find(')')
                .unwrap_or_else(|| panic!("kernel '{entry}' missing ')' in signature"));
            assert!(
                after[close + 1..].trim_start().starts_with('{'),
                "kernel '{entry}' signature must be followed by function body"
            );
            assert_balanced_delimiters(entry, src);
        }
    }

    #[test]
    fn nanochat_meta_structs_match_cuda_c_abi_layout() {
        assert_eq!(size_of::<Broadcast2Meta>(), 200);
        assert_eq!(align_of::<Broadcast2Meta>(), 8);
        assert_eq!(size_of::<Broadcast3Meta>(), 264);
        assert_eq!(align_of::<Broadcast3Meta>(), 8);
        assert_eq!(size_of::<Strided1Meta>(), 136);
        assert_eq!(align_of::<Strided1Meta>(), 8);
        assert_eq!(size_of::<FireAdamwBatch>(), 1216);
        assert_eq!(align_of::<FireAdamwBatch>(), 8);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, param), 0);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, grad), 128);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, first), 256);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, second), 384);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, n), 512);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, coeffs), 640);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, first_block), 1088);
        assert_eq!(std::mem::offset_of!(FireAdamwBatch, dtypes), 1152);
    }

    #[test]
    fn nanochat_dtype_codes_and_fill_pattern_cover_all_dtypes() {
        assert_eq!(cuda_nanochat_float_dtype_code(DType::F32).ok(), Some(0));
        assert_eq!(cuda_nanochat_float_dtype_code(DType::F16).ok(), Some(1));
        assert_eq!(cuda_nanochat_float_dtype_code(DType::BF16).ok(), Some(2));
        assert!(cuda_nanochat_float_dtype_code(DType::F64).is_err());
        assert!(cuda_nanochat_float_dtype_code(DType::I32).is_err());

        for &dt in &[
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I8,
            DType::U8,
            DType::I16,
            DType::U16,
            DType::I32,
            DType::U32,
            DType::I64,
            DType::U64,
        ] {
            assert_eq!(
                cuda_nanochat_binary_dtype_code(dt).ok(),
                Some(i32::from(dt.to_u8()))
            );
        }
        assert!(cuda_nanochat_binary_dtype_code(DType::Bool).is_err());
        assert!(cuda_nanochat_binary_dtype_code(DType::F64).is_err());

        // Verify all 17 dtypes encode cleanly into 16-byte fill patterns.
        for &dt in &DType::ALL {
            let pat = encode_fill_pattern_16(dt, 3.0);
            assert!(dt.byte_size() <= 16);
            if dt == DType::Bool {
                assert_eq!(pat[0], 1);
            }
            if dt == DType::Complex128 {
                assert_eq!(&pat[..8], &3.0f64.to_le_bytes());
                assert_eq!(&pat[8..16], &0.0f64.to_le_bytes());
            }
        }
    }
}
