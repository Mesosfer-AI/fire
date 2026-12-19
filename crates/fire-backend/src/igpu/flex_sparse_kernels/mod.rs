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

mod attention_src;
mod conv_pool_sparse_src;

pub(crate) use attention_src::{
    FLEX_ATTN_BWD_FP64_SRC, FLEX_ATTN_BWD_SRC, FLEX_ATTN_FWD_FP64_SRC, FLEX_ATTN_FWD_SRC,
};
pub(crate) use conv_pool_sparse_src::{
    BSR_SPMM_FP64_SRC, BSR_SPMM_SRC, CONV_TBC_FP64_SRC, CONV_TBC_SRC, FRAC_POOL_FP64_SRC,
    FRAC_POOL_SRC, RRELU_FP64_SRC, RRELU_SRC, SAMPLED_ADDMM_CSR_FP64_SRC, SAMPLED_ADDMM_CSR_SRC,
    SEMI_STRUCTURED_2_4_MM_FP64_SRC, SEMI_STRUCTURED_2_4_MM_SRC, STRIDED_SCATTER_BYTES_SRC,
    THRESHOLD_SRC, VALIDATE_CROW_SRC,
};
