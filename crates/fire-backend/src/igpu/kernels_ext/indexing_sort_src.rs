use crate::igpu::kernels::dtype_conv_header_str;

/// Universal native on-device dtype cast kernel covering all non-FP64 pairs among
/// `{F32(0), F16(1), BF16(2), I32(3), I64(4), I8(5), U8(6), Bool(7), F8E4M3Fn(8), F8E5M2(9),
///   I16(10), U16(11), U32(12), U64(13), Complex64(15)}`.
pub(super) const CAST_ANY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void store_f32_non_f64(__global uchar* dst, ulong d_idx, int dst_code, float fv) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, fv);
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = fv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 3) {
        int iv;
        if (isnan(fv)) iv = 0;
        else if (fv >= 2147483648.0f) iv = 2147483647;
        else if (fv <= -2147483648.0f) iv = (-2147483647 - 1);
        else iv = (int)fv;
        ((__global int*)dst)[d_idx] = iv;
    } else if (dst_code == 4) {
        long lv;
        if (isnan(fv)) lv = 0L;
        else if (fv >= 9223372036854775808.0f) lv = 9223372036854775807L;
        else if (fv <= -9223372036854775808.0f) lv = (-9223372036854775807L - 1L);
        else lv = (long)fv;
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        char cv;
        if (isnan(fv)) cv = (char)0;
        else if (fv >= 127.0f) cv = (char)127;
        else if (fv <= -128.0f) cv = (char)-128;
        else cv = (char)(int)fv;
        ((__global char*)dst)[d_idx] = cv;
    } else if (dst_code == 6) {
        uchar uv;
        if (isnan(fv) || fv <= 0.0f) uv = (uchar)0;
        else if (fv >= 255.0f) uv = (uchar)255;
        else uv = (uchar)(uint)fv;
        dst[d_idx] = uv;
    } else if (dst_code == 7) {
        dst[d_idx] = (fv != 0.0f) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 10) {
        short sv;
        if (isnan(fv)) sv = (short)0;
        else if (fv >= 32767.0f) sv = (short)32767;
        else if (fv <= -32768.0f) sv = (short)-32768;
        else sv = (short)(int)fv;
        ((__global short*)dst)[d_idx] = sv;
    } else if (dst_code == 11) {
        ushort usv;
        if (isnan(fv) || fv <= 0.0f) usv = (ushort)0;
        else if (fv >= 65535.0f) usv = (ushort)65535;
        else usv = (ushort)(uint)fv;
        ((__global ushort*)dst)[d_idx] = usv;
    } else if (dst_code == 12) {
        uint uiv;
        if (isnan(fv) || fv <= 0.0f) uiv = 0u;
        else if (fv >= 4294967296.0f) uiv = 0xFFFFFFFFu;
        else uiv = (uint)fv;
        ((__global uint*)dst)[d_idx] = uiv;
    } else if (dst_code == 13) {
        ulong ulv;
        if (isnan(fv) || fv <= 0.0f) ulv = 0UL;
        else if (fv >= 18446744073709551616.0f) ulv = 0xFFFFFFFFFFFFFFFFUL;
        else ulv = (ulong)fv;
        ((__global ulong*)dst)[d_idx] = ulv;
    }
}

static inline void store_u64_bits_non_f64(__global uchar* dst, ulong d_idx, int dst_code, ulong bits) {
    if (dst_code == 3) ((__global int*)dst)[d_idx] = (int)bits;
    else if (dst_code == 4) ((__global long*)dst)[d_idx] = (long)bits;
    else if (dst_code == 5) ((__global char*)dst)[d_idx] = (char)bits;
    else if (dst_code == 6) dst[d_idx] = (uchar)bits;
    else if (dst_code == 7) dst[d_idx] = (bits != 0UL) ? (uchar)1 : (uchar)0;
    else if (dst_code == 10) ((__global short*)dst)[d_idx] = (short)bits;
    else if (dst_code == 11) ((__global ushort*)dst)[d_idx] = (ushort)bits;
    else if (dst_code == 12) ((__global uint*)dst)[d_idx] = (uint)bits;
    else if (dst_code == 13) ((__global ulong*)dst)[d_idx] = bits;
}

__kernel void cast_any(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = re;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f32_non_f64(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        float fv = load_elem(src, s_idx, src_code);
        store_f32_non_f64(dst, d_idx, dst_code, fv);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
            store_elem(dst, d_idx, dst_code, (float)uv);
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = (float)uv;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
        } else {
            store_u64_bits_non_f64(dst, d_idx, dst_code, uv);
        }
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);

    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, (float)lv);
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = (float)lv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else {
        store_u64_bits_non_f64(dst, d_idx, dst_code, (ulong)lv);
    }
}
"#
);

/// Full 17x17 dtype cast kernel with native `cl_khr_fp64` (`double`) support for `F64` / `Complex128`.
pub(super) const CAST_ALL17_FP64_SRC: &str = concat!(
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n",
    dtype_conv_header_str!(),
    r#"
static inline void store_f64_all17(__global uchar* dst, ulong d_idx, int dst_code, double dv) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, (float)dv);
    } else if (dst_code == 14) {
        ((__global double*)dst)[d_idx] = dv;
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = (float)dv;
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 16) {
        ((__global double*)dst)[d_idx * 2UL] = dv;
        ((__global double*)dst)[d_idx * 2UL + 1UL] = 0.0;
    } else if (dst_code == 3) {
        int iv;
        if (isnan(dv)) iv = 0;
        else if (dv >= 2147483647.0) iv = 2147483647;
        else if (dv <= -2147483648.0) iv = (-2147483647 - 1);
        else iv = (int)dv;
        ((__global int*)dst)[d_idx] = iv;
    } else if (dst_code == 4) {
        long lv;
        if (isnan(dv)) lv = 0L;
        else if (dv >= 9223372036854775808.0) lv = 9223372036854775807L;
        else if (dv <= -9223372036854775808.0) lv = (-9223372036854775807L - 1L);
        else lv = (long)dv;
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        char cv;
        if (isnan(dv)) cv = (char)0;
        else if (dv >= 127.0) cv = (char)127;
        else if (dv <= -128.0) cv = (char)-128;
        else cv = (char)(int)dv;
        ((__global char*)dst)[d_idx] = cv;
    } else if (dst_code == 6) {
        uchar uv;
        if (isnan(dv) || dv <= 0.0) uv = (uchar)0;
        else if (dv >= 255.0) uv = (uchar)255;
        else uv = (uchar)(uint)dv;
        dst[d_idx] = uv;
    } else if (dst_code == 7) {
        dst[d_idx] = (dv != 0.0) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 10) {
        short sv;
        if (isnan(dv)) sv = (short)0;
        else if (dv >= 32767.0) sv = (short)32767;
        else if (dv <= -32768.0) sv = (short)-32768;
        else sv = (short)(int)dv;
        ((__global short*)dst)[d_idx] = sv;
    } else if (dst_code == 11) {
        ushort usv;
        if (isnan(dv) || dv <= 0.0) usv = (ushort)0;
        else if (dv >= 65535.0) usv = (ushort)65535;
        else usv = (ushort)(uint)dv;
        ((__global ushort*)dst)[d_idx] = usv;
    } else if (dst_code == 12) {
        uint uiv;
        if (isnan(dv) || dv <= 0.0) uiv = 0u;
        else if (dv >= 4294967295.0) uiv = 0xFFFFFFFFu;
        else uiv = (uint)dv;
        ((__global uint*)dst)[d_idx] = uiv;
    } else if (dst_code == 13) {
        ulong ulv;
        if (isnan(dv) || dv <= 0.0) ulv = 0UL;
        else if (dv >= 18446744073709551616.0) ulv = 0xFFFFFFFFFFFFFFFFUL;
        else ulv = (ulong)dv;
        ((__global ulong*)dst)[d_idx] = ulv;
    }
}

__kernel void cast_all17_fp64(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 16) {
        double re = ((const __global double*)src)[s_idx * 2UL];
        double im = ((const __global double*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global double*)dst)[d_idx * 2UL] = re;
            ((__global double*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = (float)re;
            ((__global float*)dst)[d_idx * 2UL + 1UL] = (float)im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0 || im != 0.0) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_all17(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global double*)dst)[d_idx * 2UL] = (double)re;
            ((__global double*)dst)[d_idx * 2UL + 1UL] = (double)im;
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_all17(dst, d_idx, dst_code, (double)re);
        }
        return;
    }

    if (src_code == 14) {
        double dv = ((const __global double*)src)[s_idx];
        store_f64_all17(dst, d_idx, dst_code, dv);
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        double dv = (double)load_elem(src, s_idx, src_code);
        store_f64_all17(dst, d_idx, dst_code, dv);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        store_f64_all17(dst, d_idx, dst_code, (double)uv);
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);
    store_f64_all17(dst, d_idx, dst_code, (double)lv);
}
"#
);

/// Pure-`ulong` IEEE-754 software `F64` / `Complex128` cast kernel for OpenCL devices without `cl_khr_fp64`.
pub(super) const CAST_ALL17_SOFT_F64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline ulong fire_f32_to_f64_bits(float v) {
    uint u = as_uint(v);
    ulong sign = ((ulong)(u & 0x80000000u)) << 32UL;
    uint exp = (u >> 23u) & 0xFFu;
    uint frac = u & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0u) return sign | 0x7FF0000000000000UL;
        return sign | 0x7FF8000000000000UL | (((ulong)frac) << 29UL);
    }
    if (exp == 0u) {
        if (frac == 0u) return sign;
        uint m = frac;
        int e = -126;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1u;
            e -= 1;
        }
        m &= 0x007FFFFFu;
        return sign | (((ulong)(uint)(e + 1023)) << 52UL) | (((ulong)m) << 29UL);
    }
    return sign | (((ulong)(exp + 896u)) << 52UL) | (((ulong)frac) << 29UL);
}

static inline float fire_f64_bits_to_f32(ulong b) {
    uint sign = (uint)((b >> 32UL) & 0x80000000UL);
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if (exp == 0x7FF) {
        if (frac == 0UL) return as_float(sign | 0x7F800000u);
        return as_float(sign | 0x7FC00000u | (uint)(frac >> 29UL));
    }
    if (exp == 0) return as_float(sign);
    int new_exp = exp - 1023 + 127;
    if (new_exp >= 255) return as_float(sign | 0x7F800000u);
    if (new_exp <= 0) {
        if (new_exp < -23) return as_float(sign);
        uint drop = 29u + (uint)(1 - new_exp);
        ulong full = frac | 0x0010000000000000UL;
        ulong kept = full >> (ulong)drop;
        ulong half_bit = 1UL << (ulong)(drop - 1u);
        ulong rem = full & ((1UL << (ulong)drop) - 1UL);
        if (rem > half_bit || (rem == half_bit && (kept & 1UL) != 0UL)) kept += 1UL;
        return as_float(sign | (uint)kept);
    }
    uint mant = (uint)(frac >> 29UL);
    ulong rem = frac & 0x1FFFFFFFUL;
    ulong half_bit = 0x10000000UL;
    if (rem > half_bit || (rem == half_bit && (mant & 1u) != 0u)) {
        mant += 1u;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0u;
            new_exp += 1;
            if (new_exp >= 255) return as_float(sign | 0x7F800000u);
        }
    }
    return as_float(sign | (((uint)new_exp) << 23u) | mant);
}

static inline ulong fire_u64_to_f64_bits(ulong v) {
    if (v == 0UL) return 0UL;
    int bit = 63 - (int)clz(v);
    ulong exp = (ulong)(1023 + bit);
    ulong kept;
    if (bit <= 52) {
        kept = v << (ulong)(52 - bit);
    } else {
        uint drop = (uint)(bit - 52);
        kept = v >> (ulong)drop;
        ulong half_bit = 1UL << (ulong)(drop - 1u);
        ulong rem = v & ((1UL << (ulong)drop) - 1UL);
        if (rem > half_bit || (rem == half_bit && (kept & 1UL) != 0UL)) {
            kept += 1UL;
            if ((kept & 0x0020000000000000UL) != 0UL) {
                kept >>= 1UL;
                exp += 1UL;
            }
        }
    }
    return (exp << 52UL) | (kept & 0x000FFFFFFFFFFFFFUL);
}

static inline ulong fire_i64_to_f64_bits(long v) {
    if (v < 0L) {
        return 0x8000000000000000UL | fire_u64_to_f64_bits(0UL - (ulong)v);
    }
    return fire_u64_to_f64_bits((ulong)v);
}

static inline long fire_f64_bits_to_i64(ulong b) {
    int neg = ((b >> 63UL) != 0UL) ? 1 : 0;
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if (exp == 0x7FF && frac != 0UL) return 0L;
    int e = exp - 1023;
    if (e < 0) return 0L;
    if (e >= 63) return (neg != 0) ? (-9223372036854775807L - 1L) : 9223372036854775807L;
    ulong sig = 0x0010000000000000UL | frac;
    ulong mag = (e >= 52) ? (sig << (ulong)(e - 52)) : (sig >> (ulong)(52 - e));
    return (neg != 0) ? (long)(0UL - mag) : (long)mag;
}

static inline ulong fire_f64_bits_to_u64(ulong b) {
    int neg = ((b >> 63UL) != 0UL) ? 1 : 0;
    int exp = (int)((b >> 52UL) & 0x7FFUL);
    ulong frac = b & 0x000FFFFFFFFFFFFFUL;
    if ((exp == 0x7FF && frac != 0UL) || neg != 0) return 0UL;
    int e = exp - 1023;
    if (e < 0) return 0UL;
    if (e >= 64) return 0xFFFFFFFFFFFFFFFFUL;
    ulong sig = 0x0010000000000000UL | frac;
    return (e >= 52) ? (sig << (ulong)(e - 52)) : (sig >> (ulong)(52 - e));
}

static inline void store_f64_bits_all17(__global uchar* dst, ulong d_idx, int dst_code, ulong fb) {
    if (dst_code <= 2 || dst_code == 8 || dst_code == 9) {
        store_elem(dst, d_idx, dst_code, fire_f64_bits_to_f32(fb));
    } else if (dst_code == 14) {
        ((__global ulong*)dst)[d_idx] = fb;
    } else if (dst_code == 15) {
        ((__global float*)dst)[d_idx * 2UL] = fire_f64_bits_to_f32(fb);
        ((__global float*)dst)[d_idx * 2UL + 1UL] = 0.0f;
    } else if (dst_code == 16) {
        ((__global ulong*)dst)[d_idx * 2UL] = fb;
        ((__global ulong*)dst)[d_idx * 2UL + 1UL] = 0UL;
    } else if (dst_code == 7) {
        dst[d_idx] = ((fb & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? (uchar)1 : (uchar)0;
    } else if (dst_code == 13) {
        ((__global ulong*)dst)[d_idx] = fire_f64_bits_to_u64(fb);
    } else if (dst_code == 12) {
        ulong uv = fire_f64_bits_to_u64(fb);
        ((__global uint*)dst)[d_idx] = (uv > 0xFFFFFFFFUL) ? 0xFFFFFFFFu : (uint)uv;
    } else if (dst_code == 11) {
        ulong uv = fire_f64_bits_to_u64(fb);
        ((__global ushort*)dst)[d_idx] = (uv > 65535UL) ? (ushort)65535 : (ushort)uv;
    } else if (dst_code == 6) {
        ulong uv = fire_f64_bits_to_u64(fb);
        dst[d_idx] = (uv > 255UL) ? (uchar)255 : (uchar)uv;
    } else {
        long lv = fire_f64_bits_to_i64(fb);
        if (dst_code == 4) ((__global long*)dst)[d_idx] = lv;
        else if (dst_code == 3) {
            if (lv > 2147483647L) lv = 2147483647L;
            else if (lv < -2147483648L) lv = -2147483648L;
            ((__global int*)dst)[d_idx] = (int)lv;
        } else if (dst_code == 10) {
            if (lv > 32767L) lv = 32767L;
            else if (lv < -32768L) lv = -32768L;
            ((__global short*)dst)[d_idx] = (short)lv;
        } else if (dst_code == 5) {
            if (lv > 127L) lv = 127L;
            else if (lv < -128L) lv = -128L;
            ((__global char*)dst)[d_idx] = (char)lv;
        }
    }
}

__kernel void cast_all17_soft_f64(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    ulong s_idx = (ulong)src_off + (ulong)gid;
    ulong d_idx = (ulong)gid;

    if (src_code == 16) {
        ulong re = ((const __global ulong*)src)[s_idx * 2UL];
        ulong im = ((const __global ulong*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global ulong*)dst)[d_idx * 2UL] = re;
            ((__global ulong*)dst)[d_idx * 2UL + 1UL] = im;
        } else if (dst_code == 15) {
            ((__global float*)dst)[d_idx * 2UL] = fire_f64_bits_to_f32(re);
            ((__global float*)dst)[d_idx * 2UL + 1UL] = fire_f64_bits_to_f32(im);
        } else if (dst_code == 7) {
            int nz = ((re & 0x7FFFFFFFFFFFFFFFUL) != 0UL) || ((im & 0x7FFFFFFFFFFFFFFFUL) != 0UL);
            dst[d_idx] = nz ? (uchar)1 : (uchar)0;
        } else {
            store_f64_bits_all17(dst, d_idx, dst_code, re);
        }
        return;
    }

    if (src_code == 15) {
        float re = ((const __global float*)src)[s_idx * 2UL];
        float im = ((const __global float*)src)[s_idx * 2UL + 1UL];
        if (dst_code == 16) {
            ((__global ulong*)dst)[d_idx * 2UL] = fire_f32_to_f64_bits(re);
            ((__global ulong*)dst)[d_idx * 2UL + 1UL] = fire_f32_to_f64_bits(im);
        } else if (dst_code == 7) {
            dst[d_idx] = (re != 0.0f || im != 0.0f) ? (uchar)1 : (uchar)0;
        } else {
            store_f64_bits_all17(dst, d_idx, dst_code, fire_f32_to_f64_bits(re));
        }
        return;
    }

    if (src_code == 14) {
        ulong fb = ((const __global ulong*)src)[s_idx];
        store_f64_bits_all17(dst, d_idx, dst_code, fb);
        return;
    }

    if (src_code <= 2 || src_code == 8 || src_code == 9) {
        ulong fb = fire_f32_to_f64_bits(load_elem(src, s_idx, src_code));
        store_f64_bits_all17(dst, d_idx, dst_code, fb);
        return;
    }

    if (src_code == 13) {
        ulong uv = ((const __global ulong*)src)[s_idx];
        store_f64_bits_all17(dst, d_idx, dst_code, fire_u64_to_f64_bits(uv));
        return;
    }

    long lv = 0L;
    if (src_code == 3) lv = (long)(((const __global int*)src)[s_idx]);
    else if (src_code == 4) lv = ((const __global long*)src)[s_idx];
    else if (src_code == 5) lv = (long)(((const __global char*)src)[s_idx]);
    else if (src_code == 6) lv = (long)(src[s_idx]);
    else if (src_code == 7) lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    else if (src_code == 10) lv = (long)(((const __global short*)src)[s_idx]);
    else if (src_code == 11) lv = (long)(((const __global ushort*)src)[s_idx]);
    else if (src_code == 12) lv = (long)(ulong)(((const __global uint*)src)[s_idx]);
    store_f64_bits_all17(dst, d_idx, dst_code, fire_i64_to_f64_bits(lv));
}
"#
);

pub(super) const COUNT_VALID_TARGETS_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define CNT_WG 64
__kernel void count_valid_targets(
    const __global uchar* targets,
    volatile __global uint* count_out,
    const uint t_off,
    const uint numel,
    const long ignore_index,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    uint lid = get_local_id(0);
    uint lsize = get_local_size(0);
    ulong stride = (ulong)get_global_size(0);
    __local uint l_cnt[CNT_WG];

    uint acc = 0u;
    for (ulong i = gid; i < (ulong)numel; i += stride) {
        long t = load_index(targets, (ulong)t_off + i, is_i64);
        if (t != ignore_index) {
            acc += 1u;
        }
    }
    l_cnt[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsize >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_cnt[lid] += l_cnt[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u && l_cnt[0] != 0u) {
        atomic_add(count_out, l_cnt[0]);
    }
}
"#
);

pub(super) const CLAMP_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void clamp_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const uint has_min,
    const float min_val,
    const uint has_max,
    const float max_val,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float xv = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float gv = load_elem(grad_out, (ulong)go_off + (ulong)gid, dtype_code);
    int keep = 1;
    if (has_min != 0u) {
        keep = keep && (xv > min_val);
    }
    if (has_max != 0u) {
        keep = keep && (xv < max_val);
    }
    store_elem(out, (ulong)gid, dtype_code, (keep != 0) ? gv : 0.0f);
}
"#
);

pub(super) const UNARY_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unary_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    uint gid = get_global_id(0);
    if (gid >= numel) return;
    float xv = load_elem(x, (ulong)x_off + (ulong)gid, dtype_code);
    float gv = load_elem(grad_out, (ulong)go_off + (ulong)gid, dtype_code);
    float res;
    if (op_code == 0u) {
        res = (xv <= 0.0f) ? 0.0f : gv;
    } else if (op_code == 1u) {
        if (isnan(xv)) {
            res = NAN;
        } else if (xv > 0.0f) {
            res = gv;
        } else if (xv < 0.0f) {
            res = -gv;
        } else {
            res = 0.0f;
        }
    } else {
        float cdf = 0.5f * (1.0f + erf(xv * 0.7071067811865475f));
        float x_pdf = isinf(xv) ? 0.0f : (xv * 0.3989422804014327f * exp(-0.5f * xv * xv));
        res = gv * (cdf + x_pdf);
    }
    store_elem(out, (ulong)gid, dtype_code, res);
}
"#
);

pub(super) const STRIDED_FILL_BYTES_SRC: &str = r#"
__kernel void strided_fill_bytes(
    __global uchar* dst,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const long raw_bits,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)st[d];
    }
    ulong bits = as_ulong(raw_bits);
    if (elem_bytes == 1u) {
        dst[elem_off] = (uchar)(bits & 0xFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[elem_off] = (ushort)(bits & 0xFFFFUL);
    } else if (elem_bytes == 4u) {
        ((__global uint*)dst)[elem_off] = (uint)(bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[elem_off] = bits;
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[elem_off * 2UL] = bits;
        ((__global ulong*)dst)[elem_off * 2UL + 1UL] = 0UL;
    }
}
"#;

pub(super) const STRIDED_FILL_BYTES_ND_SRC: &str = r#"
__kernel void strided_fill_bytes_nd(
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const long raw_bits
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)meta[rank + (uint)d];
    }
    ulong bits = as_ulong(raw_bits);
    if (elem_bytes == 1u) {
        dst[elem_off] = (uchar)(bits & 0xFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[elem_off] = (ushort)(bits & 0xFFFFUL);
    } else if (elem_bytes == 4u) {
        ((__global uint*)dst)[elem_off] = (uint)(bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[elem_off] = bits;
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[elem_off * 2UL] = bits;
        ((__global ulong*)dst)[elem_off * 2UL + 1UL] = 0UL;
    }
}
"#;

pub(super) const AXPY_STRIDED_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void axpy_strided_float(
    __global uchar* dst,
    const __global uchar* rhs,
    const uint numel,
    const uint rank,
    const uint dst_off,
    const uint rhs_off,
    const float alpha,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint ds0, const uint ds1, const uint ds2, const uint ds3,
    const uint ds4, const uint ds5, const uint ds6, const uint ds7,
    const uint rs0, const uint rs1, const uint rs2, const uint rs3,
    const uint rs4, const uint rs5, const uint rs6, const uint rs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong d_pos = (ulong)dst_off;
    ulong r_pos = (ulong)rhs_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint dst_st[8] = { ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7 };
    uint rhs_st[8] = { rs0, rs1, rs2, rs3, rs4, rs5, rs6, rs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        d_pos += (ulong)coord * (ulong)dst_st[d];
        r_pos += (ulong)coord * (ulong)rhs_st[d];
    }
    float dv = load_elem(dst, d_pos, dtype_code);
    float rv = load_elem(rhs, r_pos, dtype_code);
    store_elem(dst, d_pos, dtype_code, dv + alpha * rv);
}
"#
);

pub(super) const AXPY_STRIDED_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void axpy_strided_nd_float(
    __global uchar* dst,
    const __global uchar* rhs,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint dst_off,
    const uint rhs_off,
    const float alpha,
    const int dtype_code
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong d_pos = (ulong)dst_off;
    ulong r_pos = (ulong)rhs_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        d_pos += (ulong)coord * (ulong)meta[rank + (uint)d];
        r_pos += (ulong)coord * (ulong)meta[2u * rank + (uint)d];
    }
    float dv = load_elem(dst, d_pos, dtype_code);
    float rv = load_elem(rhs, r_pos, dtype_code);
    store_elem(dst, d_pos, dtype_code, dv + alpha * rv);
}
"#
);

pub(super) const UNSCALE_CHECK_INF_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unscale_check_inf_float(
    __global uchar* grad,
    volatile __global uint* found_inf,
    const uint numel,
    const uint rank,
    const uint grad_off,
    const float inv_scale,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong pos = (ulong)grad_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        pos += (ulong)coord * (ulong)st[d];
    }
    float v = load_elem(grad, pos, dtype_code) * inv_scale;
    int bad = !isfinite(v);
    if (dtype_code == 0) {
        ((__global float*)grad)[pos] = v;
    } else if (dtype_code == 1) {
        ushort bits = fire_f32_to_f16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_f16_to_f32(bits))) bad = 1;
    } else {
        ushort bits = fire_f32_to_bf16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_bf16_to_f32(bits))) bad = 1;
    }
    if (bad != 0) {
        atomic_xchg(found_inf, 1u);
    }
}
"#
);

pub(super) const UNSCALE_CHECK_INF_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unscale_check_inf_nd_float(
    __global uchar* grad,
    volatile __global uint* found_inf,
    const __global uint* meta,
    const uint numel,
    const uint rank,
    const uint grad_off,
    const float inv_scale,
    const int dtype_code
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong pos = (ulong)grad_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = meta[d];
        uint coord = rem % sz;
        rem /= sz;
        pos += (ulong)coord * (ulong)meta[rank + (uint)d];
    }
    float v = load_elem(grad, pos, dtype_code) * inv_scale;
    int bad = !isfinite(v);
    if (dtype_code == 0) {
        ((__global float*)grad)[pos] = v;
    } else if (dtype_code == 1) {
        ushort bits = fire_f32_to_f16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_f16_to_f32(bits))) bad = 1;
    } else {
        ushort bits = fire_f32_to_bf16(v);
        ((__global ushort*)grad)[pos] = bits;
        if (!isfinite(fire_bf16_to_f32(bits))) bad = 1;
    }
    if (bad != 0) {
        atomic_xchg(found_inf, 1u);
    }
}
"#
);

pub(super) const COMPARE_IGPU_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline long load_int_any(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 3) return (long)(((const __global int*)buf)[idx]);
    if (dtype_code == 4) return ((const __global long*)buf)[idx];
    if (dtype_code == 5) return (long)(((const __global char*)buf)[idx]);
    if (dtype_code == 6) return (long)(buf[idx]);
    if (dtype_code == 10) return (long)(((const __global short*)buf)[idx]);
    if (dtype_code == 11) return (long)(((const __global ushort*)buf)[idx]);
    if (dtype_code == 12) return (long)(ulong)(((const __global uint*)buf)[idx]);
    return (buf[idx] != (uchar)0) ? 1L : 0L;
}

static inline int f64_bits_is_nan(ulong b) {
    return ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) ? 1 : 0;
}

static inline long f64_bits_to_ordered(ulong b) {
    ulong mag = b & 0x7FFFFFFFFFFFFFFFUL;
    if (mag == 0UL) return 0L;
    return ((b >> 63UL) != 0UL) ? -(long)mag : (long)mag;
}

static inline int f64_bits_eq(ulong a, ulong b) {
    if (f64_bits_is_nan(a) || f64_bits_is_nan(b)) return 0;
    return (f64_bits_to_ordered(a) == f64_bits_to_ordered(b)) ? 1 : 0;
}

__kernel void compare_any(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint has_b,
    const float scalar_f32,
    const long scalar_i64_floor,
    const uint scalar_mode,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong a_pos = (ulong)a_off;
    ulong b_pos = (ulong)b_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint a_st[8] = { as0, as1, as2, as3, as4, as5, as6, as7 };
    uint b_st[8] = { bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        a_pos += (ulong)coord * (ulong)a_st[d];
        b_pos += (ulong)coord * (ulong)b_st[d];
    }

    int res = 0;
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        float av = load_elem(a, a_pos, dtype_code);
        float bv = (has_b != 0u) ? load_elem(b, b_pos, dtype_code) : scalar_f32;
        if (op_code == 0u) res = (av == bv);
        else if (op_code == 1u) res = (av != bv);
        else if (op_code == 2u) res = (av < bv);
        else if (op_code == 3u) res = (av <= bv);
        else if (op_code == 4u) res = (av > bv);
        else res = (av >= bv);
    } else if (dtype_code == 14) {
        ulong ab = ((const __global ulong*)a)[a_pos];
        ulong bb = (has_b != 0u) ? ((const __global ulong*)b)[b_pos] : as_ulong(scalar_i64_floor);
        if (f64_bits_is_nan(ab) || f64_bits_is_nan(bb)) {
            res = (op_code == 1u);
        } else {
            long ao = f64_bits_to_ordered(ab);
            long bo = f64_bits_to_ordered(bb);
            if (op_code == 0u) res = (ao == bo);
            else if (op_code == 1u) res = (ao != bo);
            else if (op_code == 2u) res = (ao < bo);
            else if (op_code == 3u) res = (ao <= bo);
            else if (op_code == 4u) res = (ao > bo);
            else res = (ao >= bo);
        }
    } else if (dtype_code == 15) {
        float ar = ((const __global float*)a)[a_pos * 2UL];
        float ai = ((const __global float*)a)[a_pos * 2UL + 1UL];
        float br = (has_b != 0u) ? ((const __global float*)b)[b_pos * 2UL] : scalar_f32;
        float bi = (has_b != 0u) ? ((const __global float*)b)[b_pos * 2UL + 1UL] : 0.0f;
        int eq = (ar == br && ai == bi) ? 1 : 0;
        res = (op_code == 0u) ? eq : (1 - eq);
    } else if (dtype_code == 16) {
        ulong ar = ((const __global ulong*)a)[a_pos * 2UL];
        ulong ai = ((const __global ulong*)a)[a_pos * 2UL + 1UL];
        ulong br = (has_b != 0u) ? ((const __global ulong*)b)[b_pos * 2UL] : as_ulong(scalar_i64_floor);
        ulong bi = (has_b != 0u) ? ((const __global ulong*)b)[b_pos * 2UL + 1UL] : 0UL;
        int eq = (f64_bits_eq(ar, br) && f64_bits_eq(ai, bi)) ? 1 : 0;
        res = (op_code == 0u) ? eq : (1 - eq);
    } else if (dtype_code == 13) {
        ulong av = ((const __global ulong*)a)[a_pos];
        if (has_b != 0u) {
            ulong bv = ((const __global ulong*)b)[b_pos];
            if (op_code == 0u) res = (av == bv);
            else if (op_code == 1u) res = (av != bv);
            else if (op_code == 2u) res = (av < bv);
            else if (op_code == 3u) res = (av <= bv);
            else if (op_code == 4u) res = (av > bv);
            else res = (av >= bv);
        } else if (scalar_mode == 3u) {
            res = (op_code == 1u);
        } else if (scalar_mode == 4u) {
            res = (op_code == 1u || op_code == 4u || op_code == 5u);
        } else if (scalar_mode == 5u) {
            res = (op_code == 1u || op_code == 2u || op_code == 3u);
        } else {
            ulong sv = as_ulong(scalar_i64_floor);
            int frac = (scalar_mode == 1u);
            if (op_code == 0u) res = (!frac && av == sv);
            else if (op_code == 1u) res = (frac || av != sv);
            else if (op_code == 2u) res = (av < sv || (frac && av == sv));
            else if (op_code == 3u) res = (av <= sv);
            else if (op_code == 4u) res = (av > sv);
            else res = (av > sv || (!frac && av == sv));
        }
    } else {
        long av = load_int_any(a, a_pos, dtype_code);
        if (has_b != 0u) {
            long bv = load_int_any(b, b_pos, dtype_code);
            if (op_code == 0u) res = (av == bv);
            else if (op_code == 1u) res = (av != bv);
            else if (op_code == 2u) res = (av < bv);
            else if (op_code == 3u) res = (av <= bv);
            else if (op_code == 4u) res = (av > bv);
            else res = (av >= bv);
        } else if (scalar_mode == 3u) {
            // NaN scalar
            res = (op_code == 1u);
        } else if (scalar_mode == 4u) {
            // scalar < i64::MIN => av > scalar
            res = (op_code == 1u || op_code == 4u || op_code == 5u);
        } else if (scalar_mode == 5u) {
            // scalar >= 2^63 => av < scalar
            res = (op_code == 1u || op_code == 2u || op_code == 3u);
        } else {
            // scalar_mode: 0 = exact integer (scalar == floor), 1 = fractional (floor < scalar < floor + 1)
            int frac = (scalar_mode == 1u);
            if (op_code == 0u) res = (!frac && av == scalar_i64_floor);
            else if (op_code == 1u) res = (frac || av != scalar_i64_floor);
            else if (op_code == 2u) res = (av < scalar_i64_floor || (frac && av == scalar_i64_floor));
            else if (op_code == 3u) res = (av <= scalar_i64_floor);
            else if (op_code == 4u) res = (av > scalar_i64_floor);
            else res = (av > scalar_i64_floor || (!frac && av == scalar_i64_floor));
        }
    }
    out[flat] = (res != 0) ? (uchar)1 : (uchar)0;
}
"#
);

pub(super) const WHERE_IGPU_SRC: &str = r#"
__kernel void where_bytes(
    const __global uchar* cond,
    const __global uchar* x,
    const __global uchar* y,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint c_off,
    const uint x_off,
    const uint y_off,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint cs0, const uint cs1, const uint cs2, const uint cs3,
    const uint cs4, const uint cs5, const uint cs6, const uint cs7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint ys0, const uint ys1, const uint ys2, const uint ys3,
    const uint ys4, const uint ys5, const uint ys6, const uint ys7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong c_pos = (ulong)c_off;
    ulong x_pos = (ulong)x_off;
    ulong y_pos = (ulong)y_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint c_st[8] = { cs0, cs1, cs2, cs3, cs4, cs5, cs6, cs7 };
    uint x_st[8] = { xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7 };
    uint y_st[8] = { ys0, ys1, ys2, ys3, ys4, ys5, ys6, ys7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        c_pos += (ulong)coord * (ulong)c_st[d];
        x_pos += (ulong)coord * (ulong)x_st[d];
        y_pos += (ulong)coord * (ulong)y_st[d];
    }
    int take_x = (cond[c_pos] != (uchar)0);
    ulong src_pos = take_x ? x_pos : y_pos;
    const __global uchar* src = take_x ? x : y;
    ulong d_base = (ulong)flat * (ulong)elem_bytes;
    ulong s_base = src_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        out[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}
"#;

pub(super) const LOGICAL_IGPU_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int load_truthy_any(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        return (load_elem(buf, idx, dtype_code) != 0.0f) ? 1 : 0;
    } else if (dtype_code == 3 || dtype_code == 12) {
        return (((const __global uint*)buf)[idx] != 0u) ? 1 : 0;
    } else if (dtype_code == 4 || dtype_code == 13) {
        return (((const __global ulong*)buf)[idx] != 0UL) ? 1 : 0;
    } else if (dtype_code == 10 || dtype_code == 11) {
        return (((const __global ushort*)buf)[idx] != (ushort)0) ? 1 : 0;
    } else if (dtype_code == 14) {
        return ((((const __global ulong*)buf)[idx] & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1 : 0;
    } else if (dtype_code == 15) {
        uint re = ((const __global uint*)buf)[idx * 2UL] & 0x7FFFFFFFu;
        uint im = ((const __global uint*)buf)[idx * 2UL + 1UL] & 0x7FFFFFFFu;
        return (re != 0u || im != 0u) ? 1 : 0;
    } else if (dtype_code == 16) {
        ulong re = ((const __global ulong*)buf)[idx * 2UL] & 0x7FFFFFFFFFFFFFFFUL;
        ulong im = ((const __global ulong*)buf)[idx * 2UL + 1UL] & 0x7FFFFFFFFFFFFFFFUL;
        return (re != 0UL || im != 0UL) ? 1 : 0;
    } else {
        return (buf[idx] != (uchar)0) ? 1 : 0;
    }
}

__kernel void logical_any(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int a_code,
    const int b_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong a_pos = (ulong)a_off;
    ulong b_pos = (ulong)b_off;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint a_st[8] = { as0, as1, as2, as3, as4, as5, as6, as7 };
    uint b_st[8] = { bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        a_pos += (ulong)coord * (ulong)a_st[d];
        b_pos += (ulong)coord * (ulong)b_st[d];
    }
    int ta = load_truthy_any(a, a_pos, a_code);
    int res;
    if (op_code == 2u) {
        res = (ta == 0) ? 1 : 0;
    } else {
        int tb = load_truthy_any(b, b_pos, b_code);
        res = (op_code == 0u) ? ((ta != 0 && tb != 0) ? 1 : 0) : ((ta != 0 || tb != 0) ? 1 : 0);
    }
    out[flat] = (uchar)res;
}

__kernel void any_all_dim_any(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint reduce_len,
    const uint inner,
    const uint is_all,
    const int dtype_code
) {
    ulong idx = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (idx >= total) return;
    ulong o = idx / (ulong)inner;
    ulong i = idx % (ulong)inner;
    ulong base = (ulong)x_off + o * (ulong)reduce_len * (ulong)inner + i;
    if (is_all != 0u) {
        uchar acc = (uchar)1;
        for (uint k = 0u; k < reduce_len; ++k) {
            if (load_truthy_any(x, base + (ulong)k * (ulong)inner, dtype_code) == 0) {
                acc = (uchar)0;
                break;
            }
        }
        out[idx] = acc;
    } else {
        uchar acc = (uchar)0;
        for (uint k = 0u; k < reduce_len; ++k) {
            if (load_truthy_any(x, base + (ulong)k * (ulong)inner, dtype_code) != 0) {
                acc = (uchar)1;
                break;
            }
        }
        out[idx] = acc;
    }
}
"#
);

pub(super) const GATHER_SELECT_TRI_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void gather_bytes_nd(
    const __global uchar* src,
    const __global uchar* idx_buf,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint src_off,
    const uint idx_off,
    const uint numel,
    const uint rank,
    const uint dim,
    const uint axis_len,
    const uint elem_bytes,
    const int idx_is_i64
) {
    ulong flat = (ulong)get_global_id(0);
    if (flat >= (ulong)numel) return;
    long raw_idx = load_index(idx_buf, (ulong)idx_off + flat, idx_is_i64);
    if (raw_idx < 0L || (ulong)raw_idx >= (ulong)axis_len) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = flat;
    ulong s_pos = (ulong)src_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        ulong sz = (ulong)meta[d];
        ulong coord = rem % sz;
        rem /= sz;
        ulong use_coord = ((uint)d == dim) ? (ulong)raw_idx : coord;
        s_pos += use_coord * (ulong)meta[rank + (uint)d];
    }
    ulong d_base = flat * (ulong)elem_bytes;
    ulong s_base = s_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}

__kernel void index_select_bytes(
    const __global uchar* src,
    const __global uchar* idx_buf,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint src_off,
    const uint idx_off,
    const uint outer,
    const uint src_dim,
    const uint out_dim,
    const uint inner,
    const uint elem_bytes,
    const int idx_is_i64
) {
    ulong flat = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)out_dim * (ulong)inner;
    if (flat >= total) return;
    ulong j = flat % (ulong)inner;
    ulong tmp = flat / (ulong)inner;
    ulong k = tmp % (ulong)out_dim;
    ulong o = tmp / (ulong)out_dim;
    long raw_idx = load_index(idx_buf, (ulong)idx_off + k, idx_is_i64);
    if (raw_idx < 0L || (ulong)raw_idx >= (ulong)src_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong s_pos = (ulong)src_off + (o * (ulong)src_dim + (ulong)raw_idx) * (ulong)inner + j;
    ulong d_base = flat * (ulong)elem_bytes;
    ulong s_base = s_pos * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}

__kernel void tril_triu_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint batch,
    const uint rows,
    const uint cols,
    const long diagonal,
    const uint is_upper,
    const uint elem_bytes
) {
    ulong flat = (ulong)get_global_id(0);
    ulong total = (ulong)batch * (ulong)rows * (ulong)cols;
    if (flat >= total) return;
    ulong c = flat % (ulong)cols;
    ulong tmp = flat / (ulong)cols;
    ulong r = tmp % (ulong)rows;
    long diff = (long)c - (long)r;
    int keep = (is_upper != 0u) ? (diff >= diagonal) : (diff <= diagonal);
    ulong d_base = flat * (ulong)elem_bytes;
    if (keep != 0) {
        ulong s_base = ((ulong)src_off + flat) * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_base + (ulong)b] = src[s_base + (ulong)b];
        }
    } else {
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_base + (ulong)b] = (uchar)0;
        }
    }
}
"#
);

pub(super) const SORT_TOPK_UNIQUE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int sort_elem_is_nan(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        return isnan(load_elem(buf, idx, dtype_code)) ? 1 : 0;
    }
    if (dtype_code == 14) {
        ulong b = ((const __global ulong*)buf)[idx];
        return ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) ? 1 : 0;
    }
    return 0;
}

static inline ulong load_sort_key(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2 || dtype_code == 8 || dtype_code == 9) {
        float fv = load_elem(buf, idx, dtype_code);
        if (isnan(fv)) return 0xFFFFFFFFFFFFFFFFUL;
        if (fv == 0.0f) return 0x8000000000000000UL;
        uint u = as_uint(fv);
        uint ord = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
        return ((ulong)ord) << 32UL;
    }
    if (dtype_code == 14) {
        ulong b = ((const __global ulong*)buf)[idx];
        if ((b & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL) return 0xFFFFFFFFFFFFFFFFUL;
        if ((b & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return 0x8000000000000000UL;
        return ((b & 0x8000000000000000UL) != 0UL) ? ~b : (b | 0x8000000000000000UL);
    }
    if (dtype_code == 6 || dtype_code == 7) return (ulong)(buf[idx]);
    if (dtype_code == 11) return (ulong)(((const __global ushort*)buf)[idx]);
    if (dtype_code == 12) return (ulong)(((const __global uint*)buf)[idx]);
    if (dtype_code == 13) return ((const __global ulong*)buf)[idx];
    long sv = 0L;
    if (dtype_code == 5) sv = (long)(((const __global char*)buf)[idx]);
    else if (dtype_code == 10) sv = (long)(((const __global short*)buf)[idx]);
    else if (dtype_code == 3) sv = (long)(((const __global int*)buf)[idx]);
    else if (dtype_code == 4) sv = ((const __global long*)buf)[idx];
    return ((ulong)sv) ^ 0x8000000000000000UL;
}

static inline int sort_comes_before(ulong ka, uint pa, ulong kb, uint pb, uint descending) {
    if (ka != kb) {
        return (descending != 0u) ? (ka > kb) : (ka < kb);
    }
    return (pa < pb);
}

static inline void copy_elem_bytes(
    const __global uchar* src,
    ulong s_idx,
    __global uchar* dst,
    ulong d_idx,
    uint elem_bytes
) {
    ulong sb = s_idx * (ulong)elem_bytes;
    ulong db = d_idx * (ulong)elem_bytes;
    for (uint b = 0u; b < elem_bytes; ++b) {
        dst[db + (ulong)b] = src[sb + (ulong)b];
    }
}

__kernel void sort_heapsort_any(
    const __global uchar* x,
    __global uchar* vals_out,
    __global long* idxs_out,
    __global int* scratch_idxs,
    const uint x_off,
    const uint outer,
    const uint axis,
    const uint inner,
    const uint k_out,
    const uint descending,
    const uint elem_bytes,
    const int dtype_code
) {
    ulong slice = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)inner;
    if (slice >= total) return;
    ulong o = slice / (ulong)inner;
    ulong j = slice % (ulong)inner;
    ulong x_base = (ulong)x_off + o * (ulong)axis * (ulong)inner + j;
    ulong out_base = o * (ulong)k_out * (ulong)inner + j;
    ulong sc_base = slice * (ulong)axis;

    for (uint p = 0u; p < axis; ++p) {
        scratch_idxs[sc_base + (ulong)p] = (int)p;
    }

    // Build max-heap (largest under sort_comes_before at root) for O(N log N) stable sort.
    if (axis > 1u) {
        for (int start = (int)(axis / 2u) - 1; start >= 0; --start) {
            uint root = (uint)start;
            for (;;) {
                uint child = root * 2u + 1u;
                if (child >= axis) break;
                uint p_root = (uint)scratch_idxs[sc_base + (ulong)root];
                ulong k_root = load_sort_key(x, x_base + (ulong)p_root * (ulong)inner, dtype_code);
                uint swap_idx = root;
                uint p_swap = p_root;
                ulong k_swap = k_root;

                uint p_left = (uint)scratch_idxs[sc_base + (ulong)child];
                ulong k_left = load_sort_key(x, x_base + (ulong)p_left * (ulong)inner, dtype_code);
                if (sort_comes_before(k_swap, p_swap, k_left, p_left, descending)) {
                    swap_idx = child;
                    p_swap = p_left;
                    k_swap = k_left;
                }
                if (child + 1u < axis) {
                    uint p_right = (uint)scratch_idxs[sc_base + (ulong)(child + 1u)];
                    ulong k_right = load_sort_key(x, x_base + (ulong)p_right * (ulong)inner, dtype_code);
                    if (sort_comes_before(k_swap, p_swap, k_right, p_right, descending)) {
                        swap_idx = child + 1u;
                    }
                }
                if (swap_idx == root) break;
                int tmp = scratch_idxs[sc_base + (ulong)root];
                scratch_idxs[sc_base + (ulong)root] = scratch_idxs[sc_base + (ulong)swap_idx];
                scratch_idxs[sc_base + (ulong)swap_idx] = tmp;
                root = swap_idx;
            }
        }
        for (uint end = axis - 1u; end > 0u; --end) {
            int tmp = scratch_idxs[sc_base + (ulong)end];
            scratch_idxs[sc_base + (ulong)end] = scratch_idxs[sc_base];
            scratch_idxs[sc_base] = tmp;
            uint root = 0u;
            for (;;) {
                uint child = root * 2u + 1u;
                if (child >= end) break;
                uint p_root = (uint)scratch_idxs[sc_base + (ulong)root];
                ulong k_root = load_sort_key(x, x_base + (ulong)p_root * (ulong)inner, dtype_code);
                uint swap_idx = root;
                uint p_swap = p_root;
                ulong k_swap = k_root;

                uint p_left = (uint)scratch_idxs[sc_base + (ulong)child];
                ulong k_left = load_sort_key(x, x_base + (ulong)p_left * (ulong)inner, dtype_code);
                if (sort_comes_before(k_swap, p_swap, k_left, p_left, descending)) {
                    swap_idx = child;
                    p_swap = p_left;
                    k_swap = k_left;
                }
                if (child + 1u < end) {
                    uint p_right = (uint)scratch_idxs[sc_base + (ulong)(child + 1u)];
                    ulong k_right = load_sort_key(x, x_base + (ulong)p_right * (ulong)inner, dtype_code);
                    if (sort_comes_before(k_swap, p_swap, k_right, p_right, descending)) {
                        swap_idx = child + 1u;
                    }
                }
                if (swap_idx == root) break;
                int t2 = scratch_idxs[sc_base + (ulong)root];
                scratch_idxs[sc_base + (ulong)root] = scratch_idxs[sc_base + (ulong)swap_idx];
                scratch_idxs[sc_base + (ulong)swap_idx] = t2;
                root = swap_idx;
            }
        }
    }

    for (uint r = 0u; r < k_out; ++r) {
        int pos = scratch_idxs[sc_base + (ulong)r];
        ulong dst_pos = out_base + (ulong)r * (ulong)inner;
        idxs_out[dst_pos] = (long)pos;
        copy_elem_bytes(x, x_base + (ulong)(uint)pos * (ulong)inner, vals_out, dst_pos, elem_bytes);
    }
}

__kernel void unique_compact_sorted(
    const __global uchar* sorted_vals,
    const __global long* sorted_idxs,
    __global uchar* uniq_vals,
    __global long* inv_out,
    __global long* counts_out,
    __global int* first_pos_out,
    __global uint* uniq_len_out,
    const uint numel,
    const uint elem_bytes,
    const int dtype_code,
    const uint write_inv,
    const uint write_counts
) {
    if (get_global_id(0) != 0u) return;
    uint u = 0u;
    ulong prev_key = 0UL;
    int prev_nan = 1;
    for (uint i = 0u; i < numel; ++i) {
        int is_nan = sort_elem_is_nan(sorted_vals, (ulong)i, dtype_code);
        ulong k = load_sort_key(sorted_vals, (ulong)i, dtype_code);
        int orig_idx = (int)sorted_idxs[i];
        int is_new = (i == 0u || is_nan != 0 || prev_nan != 0 || k != prev_key) ? 1 : 0;
        if (is_new != 0) {
            copy_elem_bytes(sorted_vals, (ulong)i, uniq_vals, (ulong)u, elem_bytes);
            first_pos_out[u] = orig_idx;
            if (write_counts != 0u) counts_out[u] = 1L;
            if (write_inv != 0u) inv_out[orig_idx] = (long)u;
            u += 1u;
            prev_key = k;
            prev_nan = is_nan;
        } else {
            uint cur = u - 1u;
            if (write_counts != 0u) counts_out[cur] += 1L;
            if (write_inv != 0u) inv_out[orig_idx] = (long)cur;
        }
    }
    uniq_len_out[0] = u;
}

__kernel void unique_reorder_unsorted(
    const __global uchar* src_vals,
    const __global long* src_counts,
    const __global long* order,
    __global uchar* dst_vals,
    __global long* dst_counts,
    __global int* old_to_new,
    const uint uniq_len,
    const uint elem_bytes,
    const uint has_counts
) {
    uint i = get_global_id(0);
    if (i >= uniq_len) return;
    int old_id = (int)order[i];
    copy_elem_bytes(src_vals, (ulong)(uint)old_id, dst_vals, (ulong)i, elem_bytes);
    if (has_counts != 0u) {
        dst_counts[i] = src_counts[old_id];
    }
    old_to_new[old_id] = (int)i;
}

__kernel void unique_remap_inverse(
    __global long* inv,
    const __global int* old_to_new,
    const uint numel
) {
    uint i = get_global_id(0);
    if (i >= numel) return;
    int old_id = (int)inv[i];
    inv[i] = (long)old_to_new[old_id];
}
"#
);
