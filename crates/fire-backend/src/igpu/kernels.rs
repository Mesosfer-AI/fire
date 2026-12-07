//! Native OpenCL C kernel sources, portable F32/F16/BF16/FP8 conversion preamble, and dynamic fused shader codegen.

use std::fmt::Write as _;

use fire_types::{DType, FireError, FireResult};

use crate::{BinaryOp, FusedStep, UnaryOp};

macro_rules! dtype_conv_header_str {
    () => {
        r#"
static inline float fire_f16_to_f32(ushort bits) {
    uint sign = ((uint)(bits & (ushort)0x8000u)) << 16u;
    uint exp = (uint)((bits >> 10u) & (ushort)0x1Fu);
    uint frac = (uint)(bits & (ushort)0x03FFu);
    uint out_bits;
    if (exp == 0u) {
        if (frac == 0u) {
            out_bits = sign;
        } else {
            uint m = frac;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            m &= 0x03FFu;
            out_bits = sign | (((uint)(e + 127)) << 23u) | (m << 13u);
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
    return as_float(out_bits);
}

static inline ushort fire_f32_to_f16(float v) {
    uint bits = as_uint(v);
    ushort sign = (ushort)((bits >> 16u) & 0x8000u);
    int exp = (int)((bits >> 23u) & 0xFFu);
    uint frac = bits & 0x007FFFFFu;
    if (exp == 0xFF) {
        if (frac == 0u) {
            return (ushort)(sign | (ushort)0x7C00u);
        }
        return (ushort)(sign | (ushort)0x7E00u | (ushort)(frac >> 13u));
    }
    int new_exp = exp - 127 + 15;
    if (new_exp >= 31) {
        return (ushort)(sign | (ushort)0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        uint shift = (uint)(1 - new_exp);
        uint full = frac | 0x00800000u;
        uint sticky = ((full & ((1u << shift) - 1u)) != 0u) ? 1u : 0u;
        uint mant = (full >> shift) | sticky;
        uint round = 0x0FFFu + ((mant >> 13u) & 1u);
        return (ushort)(sign | (ushort)((mant + round) >> 13u));
    }
    uint round = 0x0FFFu + ((frac >> 13u) & 1u);
    uint rounded = frac + round;
    if ((rounded & 0x00800000u) != 0u) {
        int bumped = new_exp + 1;
        if (bumped >= 31) {
            return (ushort)(sign | (ushort)0x7C00u);
        }
        return (ushort)(sign | (ushort)(((uint)bumped) << 10u));
    }
    return (ushort)(sign | (ushort)(((uint)new_exp) << 10u) | (ushort)(rounded >> 13u));
}

static inline float fire_bf16_to_f32(ushort bits) {
    return as_float(((uint)bits) << 16u);
}

static inline ushort fire_f32_to_bf16(float v) {
    uint bits = as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (ushort)(((bits >> 16u) & 0xFFFFu) | 0x0040u);
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return (ushort)((bits + rounding) >> 16u);
}

static inline float f8e4m3fn_to_f32(uchar bits) {
    uint sign = ((uint)(bits & (uchar)0x80u)) << 24u;
    uint exp = (uint)((bits >> 3u) & (uchar)0x0Fu);
    uint mant = (uint)(bits & (uchar)0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return as_float(sign | 0x7FF00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return as_float(sign);
        }
        uint m = mant;
        int e = -6;
        while ((m & 0x08u) == 0u) {
            m <<= 1u;
            e -= 1;
        }
        m &= 0x07u;
        return as_float(sign | (((uint)(e + 127)) << 23u) | (m << 20u));
    }
    return as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

static inline uchar f32_to_f8e4m3fn(float v) {
    const uint fp8_max = 1087u << 20u;
    const uint denorm_mask = 141u << 23u;
    uint fbits = as_uint(v);
    uint sign = (fbits & 0x80000000u) >> 24u;
    uint abs_bits = fbits & 0x7FFFFFFFu;
    uchar result = (uchar)0u;
    if (abs_bits >= fp8_max) {
        result = (abs_bits > 0x7F800000u) ? (uchar)0x7Fu : (uchar)0x7Eu;
    } else if (abs_bits < (121u << 23u)) {
        uint shifted = as_uint(as_float(abs_bits) + as_float(denorm_mask));
        result = (shifted >= denorm_mask) ? (uchar)(shifted - denorm_mask) : (uchar)0u;
    } else {
        uint mant_odd = (abs_bits >> 20u) & 1u;
        // 0xC4000000u == ((uint)(7 - 127)) << 23u
        uint rounded = abs_bits + (0xC4000000u + 0x7FFFFu) + mant_odd;
        uchar r = (uchar)(rounded >> 20u);
        result = (r > (uchar)0x7Eu) ? (uchar)0x7Eu : r;
    }
    return (uchar)sign | result;
}

static inline float f8e5m2_to_f32(uchar bits) {
    return fire_f16_to_f32((ushort)(((ushort)bits) << 8u));
}

static inline uchar f32_to_f8e5m2(float v) {
    const uint fp8_max = 143u << 23u;
    const uint denorm_mask = 134u << 23u;
    uint fbits = as_uint(v);
    uint sign = (fbits & 0x80000000u) >> 24u;
    uint abs_bits = fbits & 0x7FFFFFFFu;
    uchar result = (uchar)0u;
    if (abs_bits >= fp8_max) {
        result = (abs_bits > 0x7F800000u) ? (uchar)0x7Fu : (uchar)0x7Cu;
    } else if (abs_bits < (113u << 23u)) {
        uint shifted = as_uint(as_float(abs_bits) + as_float(denorm_mask));
        result = (shifted >= denorm_mask) ? (uchar)(shifted - denorm_mask) : (uchar)0u;
    } else {
        uint mant_odd = (abs_bits >> 21u) & 1u;
        // 0xC8000000u == ((uint)(15 - 127)) << 23u
        uint rounded = abs_bits + (0xC8000000u + 0xFFFFFu) + mant_odd;
        result = (uchar)(rounded >> 21u);
    }
    return (uchar)sign | result;
}

static inline float load_elem(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 0) {
        return ((const __global float*)buf)[idx];
    } else if (dtype_code == 1) {
        return fire_f16_to_f32(((const __global ushort*)buf)[idx]);
    } else if (dtype_code == 8) {
        return f8e4m3fn_to_f32(buf[idx]);
    } else if (dtype_code == 9) {
        return f8e5m2_to_f32(buf[idx]);
    } else {
        return fire_bf16_to_f32(((const __global ushort*)buf)[idx]);
    }
}

static inline void store_elem(__global uchar* buf, ulong idx, int dtype_code, float val) {
    if (dtype_code == 0) {
        ((__global float*)buf)[idx] = val;
    } else if (dtype_code == 1) {
        ((__global ushort*)buf)[idx] = fire_f32_to_f16(val);
    } else if (dtype_code == 8) {
        buf[idx] = f32_to_f8e4m3fn(val);
    } else if (dtype_code == 9) {
        buf[idx] = f32_to_f8e5m2(val);
    } else {
        ((__global ushort*)buf)[idx] = fire_f32_to_bf16(val);
    }
}

static inline void atomic_add_f32(volatile __global float* addr, float val) {
    if (val == 0.0f) return;
    volatile __global uint* uaddr = (volatile __global uint*)addr;
    uint expected = *uaddr;
    for (;;) {
        float sum = as_float(expected) + val;
        uint desired = as_uint(sum);
        uint prev = atomic_cmpxchg(uaddr, expected, desired);
        if (prev == expected) {
            break;
        }
        expected = prev;
    }
}

static inline long load_index(const __global uchar* buf, ulong idx, int is_i64) {
    if (is_i64 != 0) {
        return ((const __global long*)buf)[idx];
    }
    return (long)(((const __global int*)buf)[idx]);
}
"#
    };
}

pub(crate) use dtype_conv_header_str;

/// Portable OpenCL C 1.2/3.0 preamble providing IEEE-754 F32/F16/BF16 load/store,
/// `atomic_add_f32`, and I32/I64 index loading without requiring `cl_khr_fp16`.
pub const DTYPE_CONV_HEADER: &str = dtype_conv_header_str!();

/// Maps float or FP8 dtypes to the OpenCL `dtype_code` understood by `load_elem` / `store_elem`
/// (`0=F32, 1=F16, 2=BF16, 8=F8E4M3Fn, 9=F8E5M2`).
#[inline]
pub(crate) fn float_or_fp8_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::F8E4M3Fn => Ok(8),
        DType::F8E5M2 => Ok(9),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU float/FP8 kernel requires F32, F16, BF16, F8E4M3Fn, or F8E5M2, got {other}"
        ))),
    }
}

/// Maps [`UnaryOp`] to the opcode switched in [`UNARY_SRC`].
#[inline]
pub(crate) const fn unary_op_code(op: UnaryOp) -> u32 {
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

/// Maps [`BinaryOp`] to the opcode switched in [`BINARY_DENSE_SRC`] and [`BINARY_BROADCAST_SRC`].
#[inline]
pub(crate) const fn binary_op_code(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Maximum => 4,
        BinaryOp::Minimum => 5,
    }
}

/// Generic OpenCL C kernel that materializes any rank <= 8 strided/broadcast view of any dtype
/// (`elem_bytes` in `{1, 2, 4, 8}`) into contiguous device storage.
pub(crate) const STRIDED_COPY_BYTES_SRC: &str = r#"
__kernel void strided_copy_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint strides[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    uint rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        pos += (ulong)coord * (ulong)strides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 16u) {
        ulong d2 = (ulong)gid * 2UL;
        ulong s2 = pos * 2UL;
        ((__global ulong*)dst)[d2] = ((const __global ulong*)src)[s2];
        ((__global ulong*)dst)[d2 + 1UL] = ((const __global ulong*)src)[s2 + 1UL];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong dst_b = (ulong)gid * (ulong)elem_bytes;
        ulong src_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[dst_b + b] = src[src_b + b];
        }
    }
}
"#;

/// Arbitrary-rank (> 8) strided copy kernel reading packed `[dims[rank], strides[rank]]` from device metadata.
pub(crate) const STRIDED_COPY_BYTES_ND_SRC: &str = r#"
__kernel void strided_copy_bytes_nd(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = meta[i];
        uint coord = rem % dim;
        rem /= dim;
        pos += (ulong)coord * (ulong)meta[(int)rank + i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 16u) {
        ulong d2 = (ulong)gid * 2UL;
        ulong s2 = pos * 2UL;
        ((__global ulong*)dst)[d2] = ((const __global ulong*)src)[s2];
        ((__global ulong*)dst)[d2 + 1UL] = ((const __global ulong*)src)[s2 + 1UL];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong dst_b = (ulong)gid * (ulong)elem_bytes;
        ulong src_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[dst_b + b] = src[src_b + b];
        }
    }
}
"#;

/// Fills a contiguous device float buffer (`F32`/`F16`/`BF16`) with a constant scalar value.
pub(crate) const FILL_FLOAT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void fill_float(
    __global uchar* out,
    const uint numel,
    const float value,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    store_elem(out, (ulong)gid, dtype_code, value);
}
"#
);

/// Converts a contiguous `F32` scratch accumulation buffer into `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`.
pub(crate) const CAST_F32_TO_DTYPE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cast_f32_to_dtype(
    const __global float* src,
    __global uchar* dst,
    const uint numel,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    store_elem(dst, (ulong)gid, dtype_code, src[gid]);
}
"#
);

/// OpenCL C kernel implementing all 32 unary ops natively for `F32`, `F16`, `BF16`,
/// `F8E4M3Fn`, and `F8E5M2`.
pub(crate) const UNARY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unary_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float v = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float res = v;
    switch (op_code) {
        case 0u: res = -v; break;
        case 1u: res = fabs(v); break;
        case 2u: res = exp(v); break;
        case 3u: res = log(v); break;
        case 4u: res = sqrt(v); break;
        case 5u: res = 1.0f / sqrt(v); break;
        case 6u: res = v / (1.0f + exp(-v)); break;
        case 7u: res = 0.5f * v * (1.0f + erf(v * 0.7071067811865475244f)); break;
        case 8u: res = isnan(v) ? v : (v > 0.0f ? v : 0.0f); break;
        case 9u: res = tanh(v); break;
        case 10u: res = 1.0f / (1.0f + exp(-v)); break;
        case 11u: res = sin(v); break;
        case 12u: res = cos(v); break;
        case 13u: res = v * v; break;
        case 14u: res = 1.0f / v; break;
        case 15u: res = asin(v); break;
        case 16u: res = acos(v); break;
        case 17u: res = atan(v); break;
        case 18u: res = sinh(v); break;
        case 19u: res = cosh(v); break;
        case 20u: res = erf(v); break;
        case 21u: res = erfc(v); break;
        case 22u: res = expm1(v); break;
        case 23u: res = log1p(v); break;
        case 24u: res = floor(v); break;
        case 25u: res = ceil(v); break;
        case 26u: res = rint(v); break;
        case 27u: res = trunc(v); break;
        case 28u: res = isnan(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f)); break;
        case 29u: res = acosh(v); break;
        case 30u: res = asinh(v); break;
        case 31u: res = atanh(v); break;
        default: break;
    }
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

/// Fast dense contiguous OpenCL C binary kernel (`F32`/`F16`/`BF16`, zero stride division).
pub(crate) const BINARY_DENSE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void binary_dense_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float av = load_elem(a, (ulong)a_off + (ulong)gid, dtype_code);
    float bv = load_elem(b, (ulong)b_off + (ulong)gid, dtype_code);
    float res = av;
    switch (op_code) {
        case 0u: res = av + bv; break;
        case 1u: res = av - bv; break;
        case 2u: res = av * bv; break;
        case 3u: res = av / bv; break;
        case 4u: res = (isnan(av) || isnan(bv)) ? NAN : fmax(av, bv); break;
        case 5u: res = (isnan(av) || isnan(bv)) ? NAN : fmin(av, bv); break;
        default: break;
    }
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

/// General strided & broadcast OpenCL C binary kernel supporting arbitrary layouts up to rank 6 (`F32`/`F16`/`BF16`).
pub(crate) const BINARY_BROADCAST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void binary_broadcast_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint a_s[6] = {as0, as1, as2, as3, as4, as5};
    uint b_s[6] = {bs0, bs1, bs2, bs3, bs4, bs5};
    uint rem = gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        uint dim = dims[i];
        uint coord = rem % dim;
        rem /= dim;
        ia += (ulong)coord * (ulong)a_s[i];
        ib += (ulong)coord * (ulong)b_s[i];
    }
    float av = load_elem(a, ia, dtype_code);
    float bv = load_elem(b, ib, dtype_code);
    float res = av;
    switch (op_code) {
        case 0u: res = av + bv; break;
        case 1u: res = av - bv; break;
        case 2u: res = av * bv; break;
        case 3u: res = av / bv; break;
        case 4u: res = (isnan(av) || isnan(bv)) ? NAN : fmax(av, bv); break;
        case 5u: res = (isnan(av) || isnan(bv)) ? NAN : fmin(av, bv); break;
        default: break;
    }
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

/// Numerically stable OpenCL C `softmax` / `log_softmax` kernel along any axis (`F32`/`F16`/`BF16`).
pub(crate) const SOFTMAX_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void softmax_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint is_log,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_slices = (ulong)outer * (ulong)inner;
    if (gid >= total_slices) return;
    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base = o * (ulong)reduce_len * (ulong)inner + i;
    ulong x_base = (ulong)x_off + base;
    float max_v = load_elem(x, x_base, dtype_code);
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, x_base + (ulong)k * (ulong)inner, dtype_code);
        if (v > max_v) max_v = v;
    }
    float sum_exp = 0.0f;
    for (uint k = 0u; k < reduce_len; ++k) {
        float v = load_elem(x, x_base + (ulong)k * (ulong)inner, dtype_code);
        sum_exp += exp(v - max_v);
    }
    if (is_log != 0u) {
        float lse = log(sum_exp);
        for (uint k = 0u; k < reduce_len; ++k) {
            float v = load_elem(x, x_base + (ulong)k * (ulong)inner, dtype_code);
            store_elem(out, base + (ulong)k * (ulong)inner, dtype_code, (v - max_v) - lse);
        }
    } else {
        float inv_sum = 1.0f / sum_exp;
        for (uint k = 0u; k < reduce_len; ++k) {
            float v = load_elem(x, x_base + (ulong)k * (ulong)inner, dtype_code);
            store_elem(out, base + (ulong)k * (ulong)inner, dtype_code, exp(v - max_v) * inv_sum);
        }
    }
}
"#
);

/// Builds local-memory tiled 2D & 3D batched OpenCL C matmul source (`F32`/`F16`/`BF16`, `f32` accumulation).
pub(crate) fn matmul_tiled_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
__kernel void matmul_tiled_float(
    const __global uchar* A,
    const __global uchar* B,
    __global uchar* C,
    const uint batch,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_b, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_b, const uint sb_r, const uint sb_c,
    const int dtype_code
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;
    uint b_idx = get_group_id(2);
    if (b_idx >= batch) return;

    ulong a_batch_base = (ulong)a_off + (ulong)b_idx * (ulong)sa_b;
    ulong b_batch_base = (ulong)b_off + (ulong)b_idx * (ulong)sb_b;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_elem(A, a_batch_base + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, dtype_code)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_elem(B, b_batch_base + (ulong)b_row * (ulong)sb_r + (ulong)col * (ulong)sb_c, dtype_code)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        store_elem(C, (ulong)b_idx * (ulong)M * (ulong)N + (ulong)row * (ulong)N + (ulong)col, dtype_code, acc);
    }}
}}
"#
    )
}

/// Axis reduction kernel (`0=Sum`, `1=Mean`, `2=Welford Var (unbiased=false)`, `3=Max`) for `F32`/`F16`/`BF16`.
pub(crate) const REDUCE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void reduce_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint op_code,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    if (op_code == 0u) {
        float acc = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc += load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        }
        store_elem(out, idx, dtype_code, acc);
    } else if (op_code == 1u) {
        float acc = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc += load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        }
        store_elem(out, idx, dtype_code, acc / (float)reduce_len);
    } else if (op_code == 2u) {
        float mean = 0.0f;
        float m2 = 0.0f;
        for (uint k = 0u; k < reduce_len; ++k) {
            float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
            float delta = v - mean;
            mean += delta / (float)(k + 1u);
            float delta2 = v - mean;
            m2 += delta * delta2;
        }
        store_elem(out, idx, dtype_code, m2 / (float)reduce_len);
    } else {
        float best = load_elem(x, base, dtype_code);
        for (uint k = 1u; k < reduce_len; ++k) {
            float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
            if (isnan(v) || (!isnan(best) && v > best)) {
                best = v;
            }
        }
        store_elem(out, idx, dtype_code, best);
    }
}
"#
);

/// Axis argmax kernel outputting compact `int32` indices for `F32`/`F16`/`BF16`.
pub(crate) const ARGMAX_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void argmax_float(
    const __global uchar* x,
    __global int* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    float best = load_elem(x, base, dtype_code);
    int best_idx = 0;
    for (uint k = 1u; k < reduce_len; ++k) {
        float v = load_elem(x, base + (ulong)k * (ulong)inner, dtype_code);
        if ((!isnan(best) && isnan(v)) || (v > best)) {
            best = v;
            best_idx = (int)k;
        }
    }
    out[idx] = best_idx;
}
"#
);

/// Fused OpenCL C `rms_norm` kernel along the last dimension (`F32`/`F16`/`BF16`, optional weight).
pub(crate) const RMS_NORM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void rms_norm_float(
    const __global uchar* x,
    const __global uchar* weight,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint has_weight,
    const uint rows,
    const uint d,
    const float eps,
    const int dtype_code
) {
    uint r = get_global_id(0);
    if (r >= rows) return;
    ulong base = (ulong)r * (ulong)d;
    ulong x_base = (ulong)x_off + base;
    float sum_sq = 0.0f;
    for (uint j = 0u; j < d; ++j) {
        float v = load_elem(x, x_base + (ulong)j, dtype_code);
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrt(sum_sq / (float)d + eps);
    for (uint j = 0u; j < d; ++j) {
        float xv = load_elem(x, x_base + (ulong)j, dtype_code);
        float wv = (has_weight != 0u) ? load_elem(weight, (ulong)w_off + (ulong)j, dtype_code) : 1.0f;
        store_elem(out, base + (ulong)j, dtype_code, xv * inv_rms * wv);
    }
}
"#
);

/// Weight-only symmetric per-channel Int8 linear OpenCL C kernel (`F32`/`F16`/`BF16` activations, `I8` weights).
pub(crate) const INT8_LINEAR_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void int8_linear_float(
    const __global uchar* x,
    const __global char* w_q,
    const __global float* scales,
    const __global float* bias,
    const uint has_bias,
    __global uchar* out,
    const uint x_off,
    const uint w_off,
    const uint s_off,
    const uint b_off,
    const uint M,
    const uint N,
    const uint K,
    const int dtype_code
) {
    uint col = get_global_id(0);
    uint row = get_global_id(1);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    ulong x_base = (ulong)x_off + (ulong)row * (ulong)K;
    ulong w_base = (ulong)w_off + (ulong)col * (ulong)K;
    for (uint k = 0u; k < K; ++k) {
        float xv = load_elem(x, x_base + (ulong)k, dtype_code);
        acc += xv * (float)w_q[w_base + (ulong)k];
    }
    float val = acc * scales[(ulong)s_off + (ulong)col];
    if (has_bias != 0u) {
        val += bias[(ulong)b_off + (ulong)col];
    }
    store_elem(out, (ulong)row * (ulong)N + (ulong)col, dtype_code, val);
}
"#
);

/// Generates a single fused OpenCL C kernel for an arbitrary `&[FusedStep]` pointwise chain
/// supporting `F32`, `F16`, and `BF16` natively via `dtype_code`.
pub(crate) fn build_fused_opencl_source(steps: &[FusedStep], num_inputs: usize) -> String {
    let mut src = String::with_capacity(DTYPE_CONV_HEADER.len() + 512 + steps.len() * 64);
    src.push_str(DTYPE_CONV_HEADER);
    src.push_str("\n__kernel void fused_pointwise(\n");
    for i in 0..num_inputs {
        let _ = writeln!(src, "    const __global uchar* in{i},");
    }
    src.push_str(
        "    __global uchar* out,\n    const uint numel,\n    const int dtype_code\n) {\n",
    );
    src.push_str("    uint gid = get_global_id(0);\n");
    src.push_str("    if (gid >= numel) return;\n");
    src.push_str("    ulong idx = (ulong)gid;\n");
    src.push_str("    float acc = 0.0f;\n");

    for &step in steps {
        match step {
            FusedStep::LoadInput(idx) => {
                let _ = writeln!(src, "    acc = load_elem(in{idx}, idx, dtype_code);");
            }
            FusedStep::AddConst(c) => {
                let lit = format_cl_f32(c);
                let _ = writeln!(src, "    acc = acc + {lit};");
            }
            FusedStep::MulConst(c) => {
                let lit = format_cl_f32(c);
                let _ = writeln!(src, "    acc = acc * {lit};");
            }
            FusedStep::Unary(op) => {
                src.push_str(match op {
                    UnaryOp::Neg => "    acc = -acc;\n",
                    UnaryOp::Abs => "    acc = fabs(acc);\n",
                    UnaryOp::Exp => "    acc = exp(acc);\n",
                    UnaryOp::Log => "    acc = log(acc);\n",
                    UnaryOp::Sqrt => "    acc = sqrt(acc);\n",
                    UnaryOp::Rsqrt => "    acc = 1.0f / sqrt(acc);\n",
                    UnaryOp::Silu => "    acc = acc / (1.0f + exp(-acc));\n",
                    UnaryOp::Gelu => {
                        "    acc = 0.5f * acc * (1.0f + erf(acc * 0.7071067811865475244f));\n"
                    }
                    UnaryOp::Relu => "    acc = isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f);\n",
                    UnaryOp::Tanh => "    acc = tanh(acc);\n",
                    UnaryOp::Sigmoid => "    acc = 1.0f / (1.0f + exp(-acc));\n",
                    UnaryOp::Sin => "    acc = sin(acc);\n",
                    UnaryOp::Cos => "    acc = cos(acc);\n",
                    UnaryOp::Square => "    acc = acc * acc;\n",
                    UnaryOp::Reciprocal => "    acc = 1.0f / acc;\n",
                    UnaryOp::Asin => "    acc = asin(acc);\n",
                    UnaryOp::Acos => "    acc = acos(acc);\n",
                    UnaryOp::Atan => "    acc = atan(acc);\n",
                    UnaryOp::Sinh => "    acc = sinh(acc);\n",
                    UnaryOp::Cosh => "    acc = cosh(acc);\n",
                    UnaryOp::Erf => "    acc = erf(acc);\n",
                    UnaryOp::Erfc => "    acc = erfc(acc);\n",
                    UnaryOp::Expm1 => "    acc = expm1(acc);\n",
                    UnaryOp::Log1p => "    acc = log1p(acc);\n",
                    UnaryOp::Floor => "    acc = floor(acc);\n",
                    UnaryOp::Ceil => "    acc = ceil(acc);\n",
                    UnaryOp::Round => "    acc = rint(acc);\n",
                    UnaryOp::Trunc => "    acc = trunc(acc);\n",
                    UnaryOp::Sign => {
                        "    acc = isnan(acc) ? acc : ((acc > 0.0f) ? 1.0f : ((acc < 0.0f) ? -1.0f : 0.0f));\n"
                    }
                    UnaryOp::Acosh => "    acc = acosh(acc);\n",
                    UnaryOp::Asinh => "    acc = asinh(acc);\n",
                    UnaryOp::Atanh => "    acc = atanh(acc);\n",
                });
            }
            FusedStep::BinaryWithInput(op, idx) => {
                let _ = writeln!(
                    src,
                    "    {{ float rhs = load_elem(in{idx}, idx, dtype_code);"
                );
                src.push_str(match op {
                    BinaryOp::Add => "      acc = acc + rhs; }\n",
                    BinaryOp::Sub => "      acc = acc - rhs; }\n",
                    BinaryOp::Mul => "      acc = acc * rhs; }\n",
                    BinaryOp::Div => "      acc = acc / rhs; }\n",
                    BinaryOp::Maximum => {
                        "      acc = (isnan(acc) || isnan(rhs)) ? NAN : fmax(acc, rhs); }\n"
                    }
                    BinaryOp::Minimum => {
                        "      acc = (isnan(acc) || isnan(rhs)) ? NAN : fmin(acc, rhs); }\n"
                    }
                });
            }
        }
    }

    src.push_str("    store_elem(out, idx, dtype_code, acc);\n}\n");
    src
}

fn format_cl_f32(v: f32) -> String {
    if v.is_finite() {
        format!("({v:.9e}f)")
    } else {
        format!("as_float(0x{:08x}u)", v.to_bits())
    }
}

/// Maps integer dtypes to compact integer OpenCL kernel codes:
/// `0=I8, 1=U8, 2=I16, 3=U16, 4=I32, 5=U32, 6=I64, 7=U64`.
#[inline]
pub(crate) fn int_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I8 => Ok(0),
        DType::U8 => Ok(1),
        DType::I16 => Ok(2),
        DType::U16 => Ok(3),
        DType::I32 => Ok(4),
        DType::U32 => Ok(5),
        DType::I64 => Ok(6),
        DType::U64 => Ok(7),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU integer kernel requires integer dtype, got {other}"
        ))),
    }
}

macro_rules! int_load_store_header_str {
    () => {
        r#"
static inline int int_code_is_unsigned(int code) {
    return (code == 1 || code == 3 || code == 5 || code == 7) ? 1 : 0;
}

static inline ulong load_int_bits(const __global uchar* buf, ulong idx, int code) {
    if (code == 0) return (ulong)(long)(((const __global char*)buf)[idx]);
    if (code == 1) return (ulong)(buf[idx]);
    if (code == 2) return (ulong)(long)(((const __global short*)buf)[idx]);
    if (code == 3) return (ulong)(((const __global ushort*)buf)[idx]);
    if (code == 4) return (ulong)(long)(((const __global int*)buf)[idx]);
    if (code == 5) return (ulong)(((const __global uint*)buf)[idx]);
    if (code == 6) return (ulong)(((const __global long*)buf)[idx]);
    return ((const __global ulong*)buf)[idx];
}

static inline void store_int_bits(__global uchar* buf, ulong idx, int code, ulong val) {
    if (code == 0) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (code == 1) {
        buf[idx] = (uchar)val;
    } else if (code == 2) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (code == 3) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (code == 4) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (code == 5) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (code == 6) {
        ((__global long*)buf)[idx] = (long)val;
    } else {
        ((__global ulong*)buf)[idx] = val;
    }
}
"#
    };
}

/// Native OpenCL C integer unary kernel (`0=Neg, 1=Abs, 28=Sign`) across all 8 integer dtypes
/// (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) with wrapping two's-complement semantics.
pub(crate) const UNARY_INT_SRC: &str = concat!(
    int_load_store_header_str!(),
    r#"
__kernel void unary_int(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int int_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong raw = load_int_bits(x, (ulong)x_off + gid, int_code);
    int is_u = int_code_is_unsigned(int_code);
    ulong res = raw;
    if (op_code == 0u) {
        // Neg (wrapping two's complement)
        res = 0UL - raw;
    } else if (op_code == 1u) {
        // Abs
        if (is_u != 0) {
            res = raw;
        } else {
            long sv = (long)raw;
            res = (sv < 0L) ? (0UL - raw) : raw;
        }
    } else if (op_code == 28u) {
        // Sign
        if (is_u != 0) {
            res = (raw != 0UL) ? 1UL : 0UL;
        } else {
            long sv = (long)raw;
            res = (sv > 0L) ? 1UL : ((sv < 0L) ? (ulong)(-1L) : 0UL);
        }
    }
    store_int_bits(out, gid, int_code, res);
}
"#
);

/// Fast dense contiguous OpenCL C integer binary kernel (`0=Add, 1=Sub, 2=Mul, 3=Div, 4=Max, 5=Min`)
/// across all 8 integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`).
pub(crate) const BINARY_INT_DENSE_SRC: &str = concat!(
    int_load_store_header_str!(),
    r#"
static inline ulong eval_binary_int(
    ulong a,
    ulong b,
    uint op_code,
    int int_code,
    volatile __global uint* div0_flag
) {
    int is_u = int_code_is_unsigned(int_code);
    if (op_code == 0u) {
        return a + b;
    } else if (op_code == 1u) {
        return a - b;
    } else if (op_code == 2u) {
        return a * b;
    } else if (op_code == 3u) {
        if (b == 0UL) {
            atomic_xchg(div0_flag, 1u);
            return 0UL;
        }
        if (is_u != 0) {
            return a / b;
        }
        long sa = (long)a;
        long sb = (long)b;
        if (sa == (-9223372036854775807L - 1L) && sb == -1L) {
            return a;
        }
        return (ulong)(sa / sb);
    } else if (op_code == 4u) {
        if (is_u != 0) {
            return (a > b) ? a : b;
        }
        return ((long)a > (long)b) ? a : b;
    } else {
        if (is_u != 0) {
            return (a < b) ? a : b;
        }
        return ((long)a < (long)b) ? a : b;
    }
}

__kernel void binary_dense_int(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code,
    const int int_code,
    volatile __global uint* div0_flag
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong av = load_int_bits(a, (ulong)a_off + gid, int_code);
    ulong bv = load_int_bits(b, (ulong)b_off + gid, int_code);
    store_int_bits(out, gid, int_code, eval_binary_int(av, bv, op_code, int_code, div0_flag));
}

__kernel void binary_broadcast_int(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int int_code,
    const uint d0, const uint d1, const uint d2, const uint d3, const uint d4, const uint d5,
    const uint as0, const uint as1, const uint as2, const uint as3, const uint as4, const uint as5,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3, const uint bs4, const uint bs5,
    volatile __global uint* div0_flag
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[6] = {d0, d1, d2, d3, d4, d5};
    uint a_s[6] = {as0, as1, as2, as3, as4, as5};
    uint b_s[6] = {bs0, bs1, bs2, bs3, bs4, bs5};
    ulong rem = gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        ia += coord * (ulong)a_s[i];
        ib += coord * (ulong)b_s[i];
    }
    ulong av = load_int_bits(a, ia, int_code);
    ulong bv = load_int_bits(b, ib, int_code);
    store_int_bits(out, gid, int_code, eval_binary_int(av, bv, op_code, int_code, div0_flag));
}
"#
);

/// Axis integer reduction kernel (`0=Sum, 1=Prod, 2=Max, 3=Min`) across all 8 integer dtypes
/// with configurable `out_int_code` (allowing e.g. `I16` -> `I64` sum/prod or same-dtype max/min).
pub(crate) const REDUCE_INT_SRC: &str = concat!(
    int_load_store_header_str!(),
    r#"
__kernel void reduce_int(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint op_code,
    const int in_int_code,
    const int out_int_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    int is_u = int_code_is_unsigned(in_int_code);

    if (op_code == 0u) {
        ulong acc = 0UL;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc += load_int_bits(x, base + (ulong)k * (ulong)inner, in_int_code);
        }
        store_int_bits(out, idx, out_int_code, acc);
    } else if (op_code == 1u) {
        ulong acc = 1UL;
        for (uint k = 0u; k < reduce_len; ++k) {
            acc *= load_int_bits(x, base + (ulong)k * (ulong)inner, in_int_code);
        }
        store_int_bits(out, idx, out_int_code, acc);
    } else if (op_code == 2u) {
        ulong best = load_int_bits(x, base, in_int_code);
        for (uint k = 1u; k < reduce_len; ++k) {
            ulong v = load_int_bits(x, base + (ulong)k * (ulong)inner, in_int_code);
            if ((is_u != 0) ? (v > best) : ((long)v > (long)best)) {
                best = v;
            }
        }
        store_int_bits(out, idx, out_int_code, best);
    } else {
        ulong best = load_int_bits(x, base, in_int_code);
        for (uint k = 1u; k < reduce_len; ++k) {
            ulong v = load_int_bits(x, base + (ulong)k * (ulong)inner, in_int_code);
            if ((is_u != 0) ? (v < best) : ((long)v < (long)best)) {
                best = v;
            }
        }
        store_int_bits(out, idx, out_int_code, best);
    }
}

__kernel void argextremum_int(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint is_min,
    const uint write_vals,
    const int int_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    int is_u = int_code_is_unsigned(int_code);
    ulong best = load_int_bits(x, base, int_code);
    int best_idx = 0;
    for (uint k = 1u; k < reduce_len; ++k) {
        ulong v = load_int_bits(x, base + (ulong)k * (ulong)inner, int_code);
        int better;
        if (is_min != 0u) {
            better = (is_u != 0) ? (v < best) : ((long)v < (long)best);
        } else {
            better = (is_u != 0) ? (v > best) : ((long)v > (long)best);
        }
        if (better != 0) {
            best = v;
            best_idx = (int)k;
        }
    }
    if (write_vals != 0u) {
        store_int_bits(vals_out, idx, int_code, best);
    }
    idxs_out[idx] = best_idx;
}
"#
);
