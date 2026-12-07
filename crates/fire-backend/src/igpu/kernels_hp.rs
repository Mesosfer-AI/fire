//! Wave 7 High-Priority native OpenCL 1.2/3.0 iGPU kernels and `IgpuContext` methods
//! with zero CPU fallbacks (`cpu_fallback_ops == 0`) across `F32`, `F16`, `BF16`,
//! FP8 (`F8E4M3Fn`/`F8E5M2`), and integer/arbitrary-dtype transforms and indexing ops.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::igpu::kernels::{
    dtype_conv_header_str, float_or_fp8_dtype_code, CAST_F32_TO_DTYPE_SRC, DTYPE_CONV_HEADER,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::{ReduceOp, StorageBuffer, TensorView, UnaryOp};

// ============================================================================
// OpenCL C 1.2 / 3.0 Kernel Sources (64-bit ulong indexing, no cl_khr_fp16)
// ============================================================================

/// Analytical backward kernel for all 14 Wave 7 unary ops plus `Relu`, `Abs`, `Gelu`,
/// `Acosh`, `Asinh`, and `Atanh` on `F32`, `F16`, `BF16`, and `FP8`. `saved` is always
/// the forward input `x`.
const UNARY_BWD_HP_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void unary_bwd_hp_float(
    const __global uchar* grad_out,
    const __global uchar* saved,
    __global uchar* out,
    const uint go_off,
    const uint s_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float gv = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    float xv = load_elem(saved, (ulong)s_off + gid, dtype_code);
    float res = 0.0f;
    switch (op_code) {
        case 0u: // Asin: g / sqrt(1 - x^2)
            res = gv / sqrt(1.0f - xv * xv);
            break;
        case 1u: // Acos: -g / sqrt(1 - x^2)
            res = -gv / sqrt(1.0f - xv * xv);
            break;
        case 2u: // Atan: g / (1 + x^2)
            res = gv / (1.0f + xv * xv);
            break;
        case 3u: // Sinh: g * cosh(x)
            res = gv * cosh(xv);
            break;
        case 4u: // Cosh: g * sinh(x)
            res = gv * sinh(xv);
            break;
        case 5u: // Erf: g * (2 / sqrt(pi)) * exp(-x^2)
            res = gv * 1.1283791670955126f * exp(-(xv * xv));
            break;
        case 6u: // Erfc: -g * (2 / sqrt(pi)) * exp(-x^2)
            res = -gv * 1.1283791670955126f * exp(-(xv * xv));
            break;
        case 7u: // Expm1: g * exp(x)
            res = gv * exp(xv);
            break;
        case 8u: // Log1p: g / (1 + x)
            res = gv / (1.0f + xv);
            break;
        case 9u: // Floor, Ceil, Round, Trunc, Sign: zero derivative
            res = 0.0f;
            break;
        case 10u: // Relu
            res = (xv <= 0.0f) ? 0.0f : gv;
            break;
        case 11u: // Abs
            if (isnan(xv)) {
                res = NAN;
            } else if (xv > 0.0f) {
                res = gv;
            } else if (xv < 0.0f) {
                res = -gv;
            } else {
                res = 0.0f;
            }
            break;
        case 12u: { // Gelu
            float cdf = 0.5f * (1.0f + erf(xv * 0.7071067811865475f));
            float x_pdf = isinf(xv) ? 0.0f : (xv * 0.3989422804014327f * exp(-0.5f * xv * xv));
            res = gv * (cdf + x_pdf);
            break;
        }
        case 13u: // Acosh
            res = gv / sqrt((xv - 1.0f) * (xv + 1.0f) + 0.0f);
            break;
        case 14u: // Asinh
            res = gv / sqrt(xv * xv + 1.0f);
            break;
        case 15u: // Atanh
            res = gv / (1.0f - xv * xv);
            break;
        default:
            res = 0.0f;
            break;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// Shared binary math helper for Wave 7 float ops:
/// `0=atan2(a, b)`, `1=fmod(a, b)`, `2=remainder(a, b)` (PyTorch floored mod), `3=lerp(a, b, w)`.
const BINARY_HP_DENSE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float fire_binary_hp_eval(float a, float b, float scalar_w, uint op_code) {
    if (op_code == 0u) {
        return atan2(a, b);
    } else if (op_code == 1u) {
        return fmod(a, b);
    } else if (op_code == 2u) {
        float mod = fmod(a, b);
        if (mod != 0.0f && ((b < 0.0f) != (mod < 0.0f))) {
            mod += b;
        }
        return mod;
    } else {
        if (fabs(scalar_w) < 0.5f) {
            return a + scalar_w * (b - a);
        }
        return b - (b - a) * (1.0f - scalar_w);
    }
}

__kernel void binary_hp_dense_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const float scalar_w,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float av = load_elem(a, (ulong)a_off + gid, dtype_code);
    float bv = load_elem(b, (ulong)b_off + gid, dtype_code);
    float res = fire_binary_hp_eval(av, bv, scalar_w, op_code);
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// Strided/broadcast Wave 7 float binary kernel supporting arbitrary layouts up to rank 8.
const BINARY_HP_BCAST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline float fire_binary_hp_eval_b(float a, float b, float scalar_w, uint op_code) {
    if (op_code == 0u) {
        return atan2(a, b);
    } else if (op_code == 1u) {
        return fmod(a, b);
    } else if (op_code == 2u) {
        float mod = fmod(a, b);
        if (mod != 0.0f && ((b < 0.0f) != (mod < 0.0f))) {
            mod += b;
        }
        return mod;
    } else {
        if (fabs(scalar_w) < 0.5f) {
            return a + scalar_w * (b - a);
        }
        return b - (b - a) * (1.0f - scalar_w);
    }
}

__kernel void binary_hp_bcast_float(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const float scalar_w,
    const uint op_code,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint a_s[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint b_s[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};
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
    float av = load_elem(a, ia, dtype_code);
    float bv = load_elem(b, ib, dtype_code);
    float res = fire_binary_hp_eval_b(av, bv, scalar_w, op_code);
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// Broadcast integer `fmod` (`op_code=0`) and `remainder` (`op_code=1`) across all 8 integer dtypes
/// (`I32=0, I64=1, I8=2, U8=3, I16=4, U16=5, U32=6, U64=7`) with atomic zero-divisor detection.
const BINARY_HP_INT_BCAST_SRC: &str = r#"
static inline long load_int_val(const __global uchar* buf, ulong idx, int int_code) {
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
    } else {
        return (long)(((const __global ulong*)buf)[idx]);
    }
}

static inline void store_int_val(__global uchar* buf, ulong idx, int int_code, long val) {
    if (int_code == 0) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (int_code == 1) {
        ((__global long*)buf)[idx] = val;
    } else if (int_code == 2) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (int_code == 3) {
        buf[idx] = (uchar)val;
    } else if (int_code == 4) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (int_code == 5) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (int_code == 6) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else {
        ((__global ulong*)buf)[idx] = (ulong)val;
    }
}

__kernel void binary_hp_int_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    volatile __global uint* div0_flag,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const int int_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint a_s[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint b_s[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};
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
    long av = load_int_val(a, ia, int_code);
    long bv = load_int_val(b, ib, int_code);
    if (bv == 0L) {
        atomic_xchg(div0_flag, 1u);
        return;
    }
    if (int_code == 7) {
        ulong ur = ((ulong)av) % ((ulong)bv);
        store_int_val(out, gid, int_code, (long)ur);
        return;
    }
    long r = (av == (-9223372036854775807L - 1L) && bv == -1L) ? 0L : (av % bv);
    if (op_code == 1u && r != 0L && ((r < 0L) != (bv < 0L))) {
        r += bv;
    }
    store_int_val(out, gid, int_code, r);
}
"#;

/// Broadcast `atan2(y, x)` backward computing full-broadcast `(grad_y, grad_x)` in one pass.
const ATAN2_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void atan2_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* y,
    const __global uchar* x,
    __global uchar* grad_y,
    __global uchar* grad_x,
    const uint numel,
    const uint rank,
    const uint go_off,
    const uint y_off,
    const uint x_off,
    const int in_dtype_code,
    const int gy_dtype_code,
    const int gx_dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint ys0, const uint ys1, const uint ys2, const uint ys3,
    const uint ys4, const uint ys5, const uint ys6, const uint ys7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint y_s[8] = {ys0, ys1, ys2, ys3, ys4, ys5, ys6, ys7};
    uint x_s[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    ulong rem = gid;
    ulong iy = (ulong)y_off;
    ulong ix = (ulong)x_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        iy += coord * (ulong)y_s[i];
        ix += coord * (ulong)x_s[i];
    }
    float gv = load_elem(grad_out, (ulong)go_off + gid, in_dtype_code);
    float yv = load_elem(y, iy, in_dtype_code);
    float xv = load_elem(x, ix, in_dtype_code);
    float denom = xv * xv + yv * yv;
    float dy = gv * (xv / denom);
    float dx = gv * (-yv / denom);
    store_elem(grad_y, gid, gy_dtype_code, dy);
    store_elem(grad_x, gid, gx_dtype_code, dx);
}
"#
);

/// Fast dense 3-operand `lerp(start, end, weight)` kernel (`F32`/`F16`/`BF16`).
const LERP_TENSOR_DENSE_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void lerp_tensor_dense_float(
    const __global uchar* start,
    const __global uchar* end,
    const __global uchar* weight,
    __global uchar* out,
    const uint s_off,
    const uint e_off,
    const uint w_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float sv = load_elem(start, (ulong)s_off + gid, dtype_code);
    float ev = load_elem(end, (ulong)e_off + gid, dtype_code);
    float wv = load_elem(weight, (ulong)w_off + gid, dtype_code);
    float res = (fabs(wv) < 0.5f) ? (sv + wv * (ev - sv)) : (ev - (ev - sv) * (1.0f - wv));
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// 3-way broadcast `lerp(start, end, weight)` kernel supporting rank <= 8 (`F32`/`F16`/`BF16`).
const LERP_TENSOR_BCAST_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void lerp_tensor_bcast_float(
    const __global uchar* start,
    const __global uchar* end,
    const __global uchar* weight,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint s_off,
    const uint e_off,
    const uint w_off,
    const int dtype_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint es0, const uint es1, const uint es2, const uint es3,
    const uint es4, const uint es5, const uint es6, const uint es7,
    const uint ws0, const uint ws1, const uint ws2, const uint ws3,
    const uint ws4, const uint ws5, const uint ws6, const uint ws7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint s_s[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint e_s[8] = {es0, es1, es2, es3, es4, es5, es6, es7};
    uint w_s[8] = {ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7};
    ulong rem = gid;
    ulong is = (ulong)s_off;
    ulong ie = (ulong)e_off;
    ulong iw = (ulong)w_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        is += coord * (ulong)s_s[i];
        ie += coord * (ulong)e_s[i];
        iw += coord * (ulong)w_s[i];
    }
    float sv = load_elem(start, is, dtype_code);
    float ev = load_elem(end, ie, dtype_code);
    float wv = load_elem(weight, iw, dtype_code);
    float res = (fabs(wv) < 0.5f) ? (sv + wv * (ev - sv)) : (ev - (ev - sv) * (1.0f - wv));
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// Replaces `NaN`, `+Inf`, and `-Inf` natively on iGPU (`F32`/`F16`/`BF16`).
const NAN_TO_NUM_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void nan_to_num_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const float nan_val,
    const float posinf_val,
    const float neginf_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res = isnan(v)
        ? nan_val
        : (isinf(v) ? ((v > 0.0f) ? posinf_val : neginf_val) : v);
    store_elem(out, gid, dtype_code, res);
}
"#
);

/// Prefix scan kernel along any axis for `F32`/`F16`/`BF16`:
/// `mode=0`: forward `cumsum`, `mode=1`: reverse `cumsum_backward`, `mode=2`: forward `cumprod`.
const SCAN_FLOAT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scan_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint mode,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_slices = (ulong)outer * (ulong)inner;
    if (gid >= total_slices) return;
    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base = o * (ulong)axis_len * (ulong)inner + i;
    ulong x_base = (ulong)x_off + base;
    if (mode == 0u) {
        float acc = 0.0f;
        for (uint k = 0u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            acc += load_elem(x, x_base + step, dtype_code);
            store_elem(out, base + step, dtype_code, acc);
        }
    } else if (mode == 1u) {
        float acc = 0.0f;
        for (uint s = 0u; s < axis_len; ++s) {
            uint k = axis_len - 1u - s;
            ulong step = (ulong)k * (ulong)inner;
            acc += load_elem(x, x_base + step, dtype_code);
            store_elem(out, base + step, dtype_code, acc);
        }
    } else {
        float acc = 1.0f;
        for (uint k = 0u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            acc *= load_elem(x, x_base + step, dtype_code);
            store_elem(out, base + step, dtype_code, acc);
        }
    }
}
"#
);

/// Prefix scan kernel along any axis for integer/Bool dtypes
/// (`I32=0, I64=1, I8=2, U8=3, Bool=4, I16=5, U16=6, U32=7, U64=8`).
const SCAN_INT_SRC: &str = r#"
static inline long load_scan_int(const __global uchar* buf, ulong idx, int int_code) {
    if (int_code == 0) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (int_code == 1) {
        return ((const __global long*)buf)[idx];
    } else if (int_code == 2) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (int_code == 3) {
        return (long)(buf[idx]);
    } else if (int_code == 5) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (int_code == 6) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (int_code == 7) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (int_code == 8) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else {
        return (buf[idx] != (uchar)0) ? 1L : 0L;
    }
}

static inline void store_scan_int(__global uchar* buf, ulong idx, int int_code, long val) {
    if (int_code == 0) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (int_code == 1) {
        ((__global long*)buf)[idx] = val;
    } else if (int_code == 2) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (int_code == 3) {
        buf[idx] = (uchar)val;
    } else if (int_code == 5) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (int_code == 6) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (int_code == 7) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (int_code == 8) {
        ((__global ulong*)buf)[idx] = (ulong)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1 : (uchar)0;
    }
}

__kernel void scan_int(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint mode,
    const int int_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_slices = (ulong)outer * (ulong)inner;
    if (gid >= total_slices) return;
    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base = o * (ulong)axis_len * (ulong)inner + i;
    ulong x_base = (ulong)x_off + base;
    if (mode == 0u) {
        ulong acc = 0UL;
        for (uint k = 0u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            acc += as_ulong(load_scan_int(x, x_base + step, int_code));
            store_scan_int(out, base + step, int_code, as_long(acc));
        }
    } else if (mode == 1u) {
        ulong acc = 0UL;
        for (uint s = 0u; s < axis_len; ++s) {
            uint k = axis_len - 1u - s;
            ulong step = (ulong)k * (ulong)inner;
            acc += as_ulong(load_scan_int(x, x_base + step, int_code));
            store_scan_int(out, base + step, int_code, as_long(acc));
        }
    } else {
        ulong acc = 1UL;
        for (uint k = 0u; k < axis_len; ++k) {
            ulong step = (ulong)k * (ulong)inner;
            acc *= as_ulong(load_scan_int(x, x_base + step, int_code));
            store_scan_int(out, base + step, int_code, as_long(acc));
        }
    }
}
"#;

/// Zero-safe `O(L)` multi-zero `cumprod` backward kernel with zero divisions.
///
/// Uses the exact reverse recurrence `S[i] = g[i] + x[i+1] * S[i+1]` (resetting the
/// carried product to 0 whenever `x[i+1] == 0.0f`) multiplied by the exclusive prefix
/// product `P[i] = (i == 0 ? 1.0f : y[i-1])`, yielding exact gradients for 0, 1, or
/// arbitrary numbers of zeros along `dim` without NaN/Inf.
const CUMPROD_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cumprod_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* y,
    __global uchar* out,
    const uint go_off,
    const uint x_off,
    const uint y_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total_slices = (ulong)outer * (ulong)inner;
    if (gid >= total_slices) return;
    ulong o = gid / (ulong)inner;
    ulong i = gid % (ulong)inner;
    ulong base = o * (ulong)axis_len * (ulong)inner + i;

    float suffix = 0.0f;
    for (uint step = 0u; step < axis_len; ++step) {
        uint k = axis_len - 1u - step;
        ulong pos = base + (ulong)k * (ulong)inner;
        float gk = load_elem(grad_out, (ulong)go_off + pos, dtype_code);
        if (step == 0u) {
            suffix = gk;
        } else {
            ulong next_pos = base + (ulong)(k + 1u) * (ulong)inner;
            float x_next = load_elem(x, (ulong)x_off + next_pos, dtype_code);
            suffix = (x_next == 0.0f) ? gk : (gk + x_next * suffix);
        }
        float prefix = 1.0f;
        if (k > 0u) {
            ulong prev_pos = base + (ulong)(k - 1u) * (ulong)inner;
            prefix = load_elem(y, (ulong)y_off + prev_pos, dtype_code);
        }
        float dx = (prefix == 0.0f) ? 0.0f : (prefix * suffix);
        store_elem(out, pos, dtype_code, dx);
    }
}
"#
);

/// Flattened 1D circular `roll` kernel for any dtype (`elem_bytes`).
const ROLL_FLAT_BYTES_SRC: &str = r#"
__kernel void roll_flat_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const uint elem_bytes,
    const uint pos_shift
) {
    ulong gid = (ulong)get_global_id(0);
    ulong n = (ulong)numel;
    if (gid >= n) return;
    ulong src_flat = (gid + n - (ulong)pos_shift) % n;
    ulong pos = (ulong)src_off + src_flat;
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Multi-axis circular `roll` kernel for rank <= 8 and any dtype (`elem_bytes`), reading strided inputs directly.
const ROLL_AXES_BYTES_SRC: &str = r#"
__kernel void roll_axes_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7,
    const uint sh0, const uint sh1, const uint sh2, const uint sh3,
    const uint sh4, const uint sh5, const uint sh6, const uint sh7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint strides[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    uint shifts[8] = {sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7};
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        ulong src_c = (coord + dim - (ulong)shifts[i]) % dim;
        pos += src_c * (ulong)strides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Arbitrary-rank (> 8) multi-axis `roll` reading `[dims[rank], strides[rank], shifts[rank]]` from `meta`.
const ROLL_AXES_BYTES_ND_SRC: &str = r#"
__kernel void roll_axes_bytes_nd(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)meta[i];
        ulong coord = rem % dim;
        rem /= dim;
        ulong sh = (ulong)meta[2u * rank + (uint)i];
        ulong src_c = (coord + dim - sh) % dim;
        pos += src_c * (ulong)meta[rank + (uint)i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Multi-axis `flip` kernel for rank <= 8 and any dtype (`elem_bytes`), reading strided inputs directly.
const FLIP_BYTES_SRC: &str = r#"
__kernel void flip_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off,
    const uint flip_mask,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint strides[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        ulong src_c = ((flip_mask & (1u << (uint)i)) != 0u) ? (dim - 1UL - coord) : coord;
        pos += src_c * (ulong)strides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Arbitrary-rank (> 8) `flip` reading `[dims[rank], strides[rank], flip_flag[rank]]` from `meta`.
const FLIP_BYTES_ND_SRC: &str = r#"
__kernel void flip_bytes_nd(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint rank,
    const uint src_off
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)meta[i];
        ulong coord = rem % dim;
        rem /= dim;
        uint do_flip = meta[2u * rank + (uint)i];
        ulong src_c = (do_flip != 0u) ? (dim - 1UL - coord) : coord;
        pos += src_c * (ulong)meta[rank + (uint)i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Tensor `repeat` kernel for output rank <= 8 and any dtype (`elem_bytes`).
const REPEAT_BYTES_SRC: &str = r#"
__kernel void repeat_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint elem_bytes,
    const uint out_rank,
    const uint src_off,
    const uint od0, const uint od1, const uint od2, const uint od3,
    const uint od4, const uint od5, const uint od6, const uint od7,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint is0, const uint is1, const uint is2, const uint is3,
    const uint is4, const uint is5, const uint is6, const uint is7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint odims[8] = {od0, od1, od2, od3, od4, od5, od6, od7};
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint istrides[8] = {is0, is1, is2, is3, is4, is5, is6, is7};
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)out_rank - 1; i >= 0; --i) {
        ulong od = (ulong)odims[i];
        ulong coord = rem % od;
        rem /= od;
        ulong src_c = coord % (ulong)idims[i];
        pos += src_c * (ulong)istrides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Arbitrary-rank (> 8) `repeat` reading `[out_dims, in_dims, in_strides]` from `meta`.
const REPEAT_BYTES_ND_SRC: &str = r#"
__kernel void repeat_bytes_nd(
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    const uint numel,
    const uint elem_bytes,
    const uint out_rank,
    const uint src_off
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong rem = gid;
    ulong pos = (ulong)src_off;
    for (int i = (int)out_rank - 1; i >= 0; --i) {
        ulong od = (ulong)meta[i];
        ulong coord = rem % od;
        rem /= od;
        ulong src_c = coord % (ulong)meta[out_rank + (uint)i];
        pos += src_c * (ulong)meta[2u * out_rank + (uint)i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[gid] = ((const __global uint*)src)[pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[gid] = ((const __global ushort*)src)[pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[gid] = ((const __global ulong*)src)[pos];
    } else if (elem_bytes == 1u) {
        dst[gid] = src[pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#;

/// Encodes `I32`/`I64` indices into a zero-initialized `I64` one-hot buffer with atomic OOB detection.
const ONE_HOT_I64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void one_hot_i64(
    const __global uchar* indices,
    __global long* out,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint numel,
    const uint num_classes,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long cls = load_index(indices, (ulong)idx_off + gid, is_i64);
    if (cls < 0L || cls >= (long)num_classes) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    out[gid * (ulong)num_classes + (ulong)cls] = 1L;
}
"#
);

/// Pure device-side index bounds validator used when an indexed tensor has empty non-indexed slices.
const CHECK_INDICES_OOB_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void check_indices_oob(
    const __global uchar* indices,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint numel,
    const uint dim_size,
    const uint allow_negative,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long raw = load_index(indices, (ulong)idx_off + gid, is_i64);
    long lim = (long)dim_size;
    long norm = (allow_negative != 0u && raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
    }
}
"#
);

/// Converts a contiguous float/FP8 device buffer into an `F32` scratch accumulation buffer.
const CAST_DTYPE_TO_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cast_dtype_to_f32(
    const __global uchar* src,
    __global float* dst,
    const uint src_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dst[gid] = load_elem(src, (ulong)src_off + gid, dtype_code);
}
"#
);

/// General byte-width `scatter(dim, index, src)` kernel for rank <= 8 with atomic OOB detection.
const SCATTER_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_bytes(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `scatter(dim, index, src)` reading `[idx_dims, src_strides, out_strides]` from `meta`.
const SCATTER_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_bytes_nd(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// General byte-width `scatter(dim, index, value)` kernel for rank <= 8 with atomic OOB detection.
const SCATTER_SCALAR_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_scalar_bytes(
    const __global uchar* index,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const long raw_bits_i,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `scatter(dim, index, value)` reading `[idx_dims, out_strides]` from `meta`.
const SCATTER_SCALAR_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_scalar_bytes_nd(
    const __global uchar* index,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const long raw_bits_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[rank + (uint)i];
    }
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Widens `I8` (`1`), `U8` (`2`), `Bool` (`3`), `I16` (`4`), or `U16` (`5`) contiguous input into a `u32` scratch accumulator.
const WIDEN_SMALL_INT_TO_U32_SRC: &str = r#"
__kernel void widen_small_int_to_u32(
    const __global uchar* src,
    __global uint* dst,
    const uint src_off,
    const uint numel,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong s = (ulong)src_off + gid;
    if (small_code == 1) {
        dst[gid] = (uint)(int)(((const __global char*)src)[s]);
    } else if (small_code == 2) {
        dst[gid] = (uint)(src[s]);
    } else if (small_code == 4) {
        dst[gid] = (uint)(int)(((const __global short*)src)[s]);
    } else if (small_code == 5) {
        dst[gid] = (uint)(((const __global ushort*)src)[s]);
    } else {
        dst[gid] = (src[s] != (uchar)0) ? 1u : 0u;
    }
}
"#;

/// Narrows a `u32` scratch accumulator back to `I8`/`U8` (`small_code = 1|2`), `Bool` (`3`), or `I16`/`U16` (`4|5`).
const NARROW_U32_TO_SMALL_INT_SRC: &str = r#"
__kernel void narrow_u32_to_small_int(
    const __global uint* src,
    __global uchar* dst,
    const uint numel,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint v = src[gid];
    if (small_code == 3) {
        dst[gid] = (v != 0u) ? (uchar)1 : (uchar)0;
    } else if (small_code == 4 || small_code == 5) {
        ((__global ushort*)dst)[gid] = (ushort)(v & 0xFFFFu);
    } else {
        dst[gid] = (uchar)(v & 0xFFu);
    }
}
"#;

/// Atomic `u32` `scatter_add` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)` (rank <= 8).
const SCATTER_ADD_U32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_u32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int small_code,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else {
        if (src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) atomic `u32` `scatter_add` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)`.
const SCATTER_ADD_U32_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_u32_nd(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else {
        if (src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Wait-free 64-bit wrapping `scatter_add` for `I64` using core OpenCL 1.2 dual-32-bit `atomic_add`
/// with carry propagation (rank <= 8, no `cl_khr_int64_base_atomics` extension required).
const SCATTER_ADD_I64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void scatter_add_i64(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    atomic_add_u64(dst + dst_pos, src[src_pos]);
}
"#
);

/// Arbitrary-rank (> 8) wait-free 64-bit wrapping `scatter_add` for `I64`.
const SCATTER_ADD_I64_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64_nd(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void scatter_add_i64_nd(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    atomic_add_u64_nd(dst + dst_pos, src[src_pos]);
}
"#
);

/// Atomic float-CAS `scatter_add(dim, index, src)` accumulating into an `F32` buffer (rank <= 8).
const SCATTER_ADD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_f32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int src_dtype_code,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    float sv = load_elem(src, src_pos, src_dtype_code);
    atomic_add_f32(acc_f32 + dst_pos, sv);
}
"#
);

/// Arbitrary-rank (> 8) atomic float-CAS `scatter_add` reading `[idx_dims, src_strides, out_strides]` from `meta`.
const SCATTER_ADD_F32_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_f32_nd(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int src_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    float sv = load_elem(src, src_pos, src_dtype_code);
    atomic_add_f32(acc_f32 + dst_pos, sv);
}
"#
);

/// Broadcast `take_along_dim(x, indices, dim)` with negative index normalization and atomic OOB flag (rank <= 8).
const TAKE_ALONG_DIM_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void take_along_dim_bytes(
    const __global uchar* x,
    const __global uchar* indices,
    __global uchar* out,
    volatile __global uint* oob_flag,
    const uint out_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint x_off,
    const uint idx_off,
    const int is_i64,
    const uint od0, const uint od1, const uint od2, const uint od3,
    const uint od4, const uint od5, const uint od6, const uint od7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint is0, const uint is1, const uint is2, const uint is3,
    const uint is4, const uint is5, const uint is6, const uint is7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;
    uint odims[8] = {od0, od1, od2, od3, od4, od5, od6, od7};
    uint xstrides[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint istrides[8] = {is0, is1, is2, is3, is4, is5, is6, is7};
    ulong rem = gid;
    ulong idx_pos = (ulong)idx_off;
    ulong x_base = (ulong)x_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)odims[i];
        ulong c = rem % d;
        rem /= d;
        idx_pos += c * (ulong)istrides[i];
        if ((uint)i != dim) {
            x_base += c * (ulong)xstrides[i];
        }
    }
    long raw = load_index(indices, idx_pos, is_i64);
    long lim = (long)x_dim_size;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong x_pos = x_base + (ulong)norm * (ulong)xstrides[dim];
    if (elem_bytes == 4u) {
        ((__global uint*)out)[gid] = ((const __global uint*)x)[x_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)out)[gid] = ((const __global ushort*)x)[x_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)out)[gid] = ((const __global ulong*)x)[x_pos];
    } else if (elem_bytes == 1u) {
        out[gid] = x[x_pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = x_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            out[d_b + (ulong)b] = x[s_b + (ulong)b];
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `take_along_dim` reading `[out_dims, x_strides, idx_strides]` from `meta`.
const TAKE_ALONG_DIM_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void take_along_dim_bytes_nd(
    const __global uchar* x,
    const __global uchar* indices,
    __global uchar* out,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint out_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint x_off,
    const uint idx_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;
    ulong rem = gid;
    ulong idx_pos = (ulong)idx_off;
    ulong x_base = (ulong)x_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        idx_pos += c * (ulong)meta[2u * rank + (uint)i];
        if ((uint)i != dim) {
            x_base += c * (ulong)meta[rank + (uint)i];
        }
    }
    long raw = load_index(indices, idx_pos, is_i64);
    long lim = (long)x_dim_size;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong x_pos = x_base + (ulong)norm * (ulong)meta[rank + dim];
    if (elem_bytes == 4u) {
        ((__global uint*)out)[gid] = ((const __global uint*)x)[x_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)out)[gid] = ((const __global ushort*)x)[x_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)out)[gid] = ((const __global ulong*)x)[x_pos];
    } else if (elem_bytes == 1u) {
        out[gid] = x[x_pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = x_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            out[d_b + (ulong)b] = x[s_b + (ulong)b];
        }
    }
}
"#
);

/// Atomic `u32` `index_add(dim, index, source, alpha)` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)`.
const INDEX_ADD_U32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_add_u32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const int alpha_i32,
    const uint alpha_nz,
    const int is_i64,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong src_pos = (ulong)src_off + gid;
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else {
        if (alpha_nz != 0u && src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Wait-free 64-bit wrapping `index_add(dim, index, source, alpha)` for `I64`.
const INDEX_ADD_I64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64_ia(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void index_add_i64(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const long alpha_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong sv = src[(ulong)src_off + gid];
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    atomic_add_u64_ia(dst + dst_pos, sv * as_ulong(alpha_i));
}
"#
);

/// Atomic float-CAS `index_add(dim, index, source, alpha)` accumulating into an `F32` buffer.
const INDEX_ADD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_add_f32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const float alpha,
    const int is_i64,
    const int src_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    float sv = load_elem(src, (ulong)src_off + gid, src_dtype_code);
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    atomic_add_f32(acc_f32 + dst_pos, alpha * sv);
}
"#
);

/// Byte-generic `index_copy(dim, index, source)` kernel with atomic OOB detection.
const INDEX_COPY_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_copy_bytes(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const uint elem_bytes,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong src_pos = (ulong)src_off + gid;
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// Byte-generic `index_fill(dim, index, value)` kernel supporting negative index normalization and OOB detection.
const INDEX_FILL_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_fill_bytes(
    const __global uchar* index,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const uint elem_bytes,
    const long raw_bits_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long raw = load_index(index, (ulong)idx_off + j, is_i64);
    long lim = (long)x_dim;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong dst_pos = (o * (ulong)x_dim + (ulong)norm) * (ulong)inner + i_in;
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Universal native on-device cast kernel extending `{F32(0), F16(1), BF16(2), I32(3), I64(4),
/// I8(5), U8(6), Bool(7)}` with bit-exact FP8 `{F8E4M3Fn(8), F8E5M2(9)}`.
const CAST_ANY_FP8_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cast_any_fp8(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong s_idx = (ulong)src_off + gid;
    ulong d_idx = gid;

    int src_is_float = (src_code <= 2 || src_code == 8 || src_code == 9);
    int dst_is_float = (dst_code <= 2 || dst_code == 8 || dst_code == 9);

    if (src_is_float) {
        float fv = load_elem(src, s_idx, src_code);
        if (dst_is_float) {
            store_elem(dst, d_idx, dst_code, fv);
        } else if (dst_code == 3) {
            int iv;
            if (isnan(fv)) {
                iv = 0;
            } else if (fv >= 2147483648.0f) {
                iv = 2147483647;
            } else if (fv <= -2147483648.0f) {
                iv = (-2147483647 - 1);
            } else {
                iv = (int)fv;
            }
            ((__global int*)dst)[d_idx] = iv;
        } else if (dst_code == 4) {
            long lv;
            if (isnan(fv)) {
                lv = 0L;
            } else if (fv >= 9223372036854775808.0f) {
                lv = 9223372036854775807L;
            } else if (fv <= -9223372036854775808.0f) {
                lv = (-9223372036854775807L - 1L);
            } else {
                lv = (long)fv;
            }
            ((__global long*)dst)[d_idx] = lv;
        } else if (dst_code == 5) {
            char cv;
            if (isnan(fv)) {
                cv = (char)0;
            } else if (fv >= 127.0f) {
                cv = (char)127;
            } else if (fv <= -128.0f) {
                cv = (char)-128;
            } else {
                cv = (char)(int)fv;
            }
            ((__global char*)dst)[d_idx] = cv;
        } else if (dst_code == 6) {
            uchar uv;
            if (isnan(fv) || fv <= 0.0f) {
                uv = (uchar)0;
            } else if (fv >= 255.0f) {
                uv = (uchar)255;
            } else {
                uv = (uchar)(uint)fv;
            }
            dst[d_idx] = uv;
        } else {
            dst[d_idx] = (fv != 0.0f) ? (uchar)1 : (uchar)0;
        }
        return;
    }

    long lv = 0L;
    if (src_code == 3) {
        lv = (long)(((const __global int*)src)[s_idx]);
    } else if (src_code == 4) {
        lv = ((const __global long*)src)[s_idx];
    } else if (src_code == 5) {
        lv = (long)(((const __global char*)src)[s_idx]);
    } else if (src_code == 6) {
        lv = (long)(src[s_idx]);
    } else {
        lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    }

    if (dst_is_float) {
        store_elem(dst, d_idx, dst_code, (float)lv);
    } else if (dst_code == 3) {
        ((__global int*)dst)[d_idx] = (int)lv;
    } else if (dst_code == 4) {
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        ((__global char*)dst)[d_idx] = (char)lv;
    } else if (dst_code == 6) {
        dst[d_idx] = (uchar)lv;
    } else {
        dst[d_idx] = (lv != 0L) ? (uchar)1 : (uchar)0;
    }
}
"#
);

/// Builds a local-memory tiled 2D FP8 `scaled_mm` OpenCL C kernel decoding `F8E4M3Fn`/`F8E5M2`
/// inline with arbitrary 2D strides on `A` and `B`, `f32` accumulation, scalar scales, and optional bias.
fn scaled_mm_fp8_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
static inline float load_fp8_inline(const __global uchar* buf, ulong idx, int fp8_kind) {{
    uchar bits = buf[idx];
    return (fp8_kind == 0) ? f8e4m3fn_to_f32(bits) : f8e5m2_to_f32(bits);
}}

__kernel void scaled_mm_fp8(
    const __global uchar* A,
    const __global uchar* B,
    const __global uchar* bias,
    __global uchar* C,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_r, const uint sb_c,
    const uint bias_off,
    const uint has_bias,
    const float scale_a,
    const float scale_b,
    const int a_fp8_kind,
    const int b_fp8_kind,
    const int bias_dtype_code,
    const int out_dtype_code
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_fp8_inline(A, (ulong)a_off + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, a_fp8_kind)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_fp8_inline(B, (ulong)b_off + (ulong)b_row * (ulong)sb_r + (ulong)col * (ulong)sb_c, b_fp8_kind)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        float val = acc * (scale_a * scale_b);
        if (has_bias != 0u) {{
            val += load_elem(bias, (ulong)bias_off + (ulong)col, bias_dtype_code);
        }}
        store_elem(C, (ulong)row * (ulong)N + (ulong)col, out_dtype_code, val);
    }}
}}
"#
    )
}

// ============================================================================
// Host-Side Helpers & Validation
// ============================================================================

#[inline]
fn int_hp_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::I16 => Ok(4),
        DType::U16 => Ok(5),
        DType::U32 => Ok(6),
        DType::U64 => Ok(7),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} integer OpenCL kernel requires an integer dtype, got {other}"
        ))),
    }
}

#[inline]
fn scan_int_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::Bool => Ok(4),
        DType::I16 => Ok(5),
        DType::U16 => Ok(6),
        DType::U32 => Ok(7),
        DType::U64 => Ok(8),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} integer OpenCL kernel does not support {other}"
        ))),
    }
}

#[inline]
fn fp8_kind_code(dtype: DType, label: &str) -> FireResult<i32> {
    match dtype {
        DType::F8E4M3Fn => Ok(0),
        DType::F8E5M2 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "scaled_mm {label} must be F8E4M3Fn or F8E5M2, got {other}"
        ))),
    }
}

#[inline]
fn any_igpu_fp8_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I64 => Ok(4),
        DType::I8 => Ok(5),
        DType::U8 => Ok(6),
        DType::Bool => Ok(7),
        DType::F8E4M3Fn => Ok(8),
        DType::F8E5M2 => Ok(9),
        DType::I16
        | DType::U16
        | DType::U32
        | DType::U64
        | DType::F64
        | DType::Complex64
        | DType::Complex128 => Err(FireError::DTypeMismatch(format!(
            "{op} does not support {dtype} natively in legacy FP8 iGPU kernel"
        ))),
    }
}

#[inline]
fn small_int_add_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 | DType::U32 => Ok(0),
        DType::I8 => Ok(1),
        DType::U8 => Ok(2),
        DType::Bool => Ok(3),
        DType::I16 => Ok(4),
        DType::U16 => Ok(5),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} small integer OpenCL kernel does not support {other}"
        ))),
    }
}

#[inline]
fn encode_scalar_bits_hp(dtype: DType, val: f64) -> u64 {
    match dtype {
        DType::F32 | DType::Complex64 => u64::from((val as f32).to_bits()),
        DType::F16 => u64::from(DType::f32_to_f16_bits(val as f32)),
        DType::BF16 => u64::from(DType::f32_to_bf16_bits(val as f32)),
        DType::F8E4M3Fn => u64::from(DType::f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => u64::from(DType::f32_to_f8e5m2_bits(val as f32)),
        DType::F64 | DType::Complex128 => val.to_bits(),
        DType::I32 => u64::from((val as i32) as u32),
        DType::I64 => (val as i64) as u64,
        DType::I16 => u64::from((val as i16) as u16),
        DType::U16 => u64::from(val as u16),
        DType::U32 => u64::from(val as u32),
        DType::U64 => val as u64,
        DType::I8 => u64::from((val as i8) as u8),
        DType::U8 => u64::from(val as u8),
        DType::Bool => u64::from(val != 0.0),
    }
}

fn checked_out_bytes(numel: usize, elem_size: usize, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

fn checked_dim_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: dimension product overflow")))
    })
}

#[inline]
fn merge_telemetry(acc_us: u64, acc_hit: bool, cu: u64, hit: bool) -> (u64, bool) {
    (acc_us.saturating_add(cu), acc_hit && hit)
}

fn pack_u32_meta(groups: &[&[usize]], label: &str) -> FireResult<Vec<u8>> {
    let total = groups.iter().try_fold(0usize, |acc, g| {
        acc.checked_add(g.len())
            .ok_or_else(|| FireError::InvalidArgument(format!("{label}: metadata length overflow")))
    })?;
    let byte_cap = total
        .checked_mul(4)
        .ok_or_else(|| FireError::InvalidArgument(format!("{label}: metadata byte overflow")))?;
    let mut bytes = Vec::with_capacity(byte_cap);
    for g in groups {
        for &v in *g {
            bytes.extend_from_slice(&to_u32(v, label)?.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn validate_scatter_hp(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<()> {
    let _ = index_is_i64(index.dtype, op)?;
    if let Some(sv) = src {
        if x.dtype != sv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dtype mismatch between self ({}) and src ({})",
                x.dtype, sv.dtype
            )));
        }
    }

    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index rank {} must match self rank 0",
                index.shape.rank()
            )));
        }
        if let Some(sv) = src {
            if sv.shape.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: src rank {} must match self rank 0",
                    sv.shape.rank()
                )));
            }
        }
        return Ok(());
    }

    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if index.shape.numel() == 0 {
        return Ok(());
    }
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match self rank {rank}",
            index.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let idx_dims = index.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > x_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {d}",
                index.shape, x.shape
            )));
        }
    }
    if let Some(sv) = src {
        if sv.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} must match self rank {rank}",
                sv.shape.rank()
            )));
        }
        let s_dims = sv.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > s_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {d}",
                    index.shape, sv.shape
                )));
            }
        }
    }
    Ok(())
}

fn validate_index_source_hp(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    source: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    let _ = index_is_i64(index.dtype, op)?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    if x.dtype != source.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between self ({}) and source ({})",
            x.dtype, source.dtype
        )));
    }
    let idx_len = index.shape.numel();
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if source.shape.rank() > 1 || source.shape.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index length {idx_len}",
                source.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if source.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} must match self rank {rank}",
            source.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let s_dims = source.shape.dims();
    for d in 0..rank {
        let expected = if d == dim { idx_len } else { x_dims[d] };
        if s_dims[d] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} must match expected size {expected} at dim {d} (self {})",
                source.shape, x.shape
            )));
        }
    }
    Ok(())
}

// ============================================================================
// IgpuContext Wave 7 Native OpenCL Methods
// ============================================================================

impl IgpuContext {
    /// Converts a contiguous device float/FP8 buffer (`F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`)
    /// into a newly allocated `F32` buffer.
    fn cast_view_to_f32_buf(&self, view: TensorView<'_>) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(view.dtype)?;
        let numel = view.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if view.dtype == DType::F32 {
            return self.materialize_contiguous_required(view);
        }
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(view)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, 4, "cast_to_f32")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_to_f32 numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "cast_dtype_to_f32",
            CAST_DTYPE_TO_F32_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }

    /// Converts a contiguous `F32` scratch buffer into `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`.
    fn cast_f32_to_float_or_fp8(
        &self,
        src_f32: &IgpuBuffer,
        numel: usize,
        dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype.byte_size(), "cast_f32_to_dtype")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let src_mem = require_raw_mem(src_f32)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_f32_to_dtype numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "cast_f32_to_dtype",
            CAST_F32_TO_DTYPE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Widens `I32`/`I8`/`U8`/`Bool` view into a contiguous `u32` scratch buffer for atomic updates.
    fn widen_small_int_to_u32_buf(
        &self,
        view: TensorView<'_>,
        small_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = view.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if small_code == 0 {
            return self.materialize_contiguous_required(view);
        }
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(view)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, 4, "widen_small_int")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "widen_small_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "widen_small_int_to_u32",
            WIDEN_SMALL_INT_TO_U32_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, small_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }

    /// Narrows a `u32` scratch accumulator back to `I8`/`U8`/`Bool` (1B) or `I16`/`U16` (2B).
    fn narrow_u32_to_small_int_buf(
        &self,
        acc_u32: &IgpuBuffer,
        numel: usize,
        small_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let elem_bytes = if small_code == 4 || small_code == 5 {
            2
        } else {
            1
        };
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_bytes, "narrow_small_int")?)?;
        let src_mem = require_raw_mem(acc_u32)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "narrow_small_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "narrow_u32_to_small_int",
            NARROW_U32_TO_SMALL_INT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_i32(k, 3, small_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Materializes `view` to a fresh contiguous device buffer on iGPU.
    fn materialize_contiguous_required(
        &self,
        view: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.materialize_contiguous(view)?.ok_or_else(|| {
            FireError::BackendError("iGPU materialize_contiguous returned None".into())
        })
    }

    /// Validates index buffer bounds on iGPU when indexed non-dim slices are empty (`outer * inner == 0`).
    fn check_indices_oob_igpu(
        &self,
        index: TensorView<'_>,
        dim_size: usize,
        allow_negative: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let is_i64 = index_is_i64(index.dtype, op)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((0, true));
        }
        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let numel_u32 = to_u32(idx_numel, "check_indices numel")?;
        let dim_u32 = to_u32(dim_size, "check_indices dim_size")?;
        let allow_neg = u32::from(allow_negative);
        let (cu, hit) = self.launch_cached_kernel(
            "check_indices_oob",
            CHECK_INDICES_OOB_SRC,
            &[idx_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, oob_mem)?;
                ctx.set_arg_u32(k, 2, idx_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, dim_u32)?;
                ctx.set_arg_u32(k, 5, allow_neg)?;
                ctx.set_arg_i32(k, 6, is_i64)
            },
        )?;
        drop(idx_tmp);
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for dimension size {dim_size}"
            )));
        }
        Ok((cu, hit))
    }

    /// Reduces a contiguous `full_buf` of shape `full_shape` (in `DType::F32`) down to `target_shape`
    /// and casts to `out_dtype` natively on iGPU using `run_reduce_dims(ReduceOp::Sum)`.
    fn unbroadcast_f32_to_target(
        &self,
        full_buf: IgpuBuffer,
        full_shape: &Shape,
        target_shape: &Shape,
        out_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let full_dims = full_shape.dims();
        let tgt_dims = target_shape.dims();
        let pad = full_dims.len().saturating_sub(tgt_dims.len());
        let mut reduce_axes = Vec::new();
        for (i, &fd) in full_dims.iter().enumerate() {
            if i < pad {
                if fd != 1 {
                    reduce_axes.push(i);
                }
            } else if tgt_dims[i - pad] == 1 && fd != 1 {
                reduce_axes.push(i);
            }
        }

        let (reduced_f32, mut cu_acc, mut hit_acc) = if reduce_axes.is_empty() {
            (full_buf, 0u64, true)
        } else {
            let full_strides = Strides::contiguous(full_shape);
            let sb = StorageBuffer::Igpu(full_buf);
            let view = TensorView {
                buf: &sb,
                shape: full_shape,
                strides: &full_strides,
                offset: 0,
                dtype: DType::F32,
            };
            let (_sh, reduced, cu, hit) =
                self.run_reduce_dims(ReduceOp::Sum, view, &reduce_axes, false)?;
            drop(sb);
            (reduced, cu, hit)
        };

        if out_dtype == DType::F32 {
            Ok((reduced_f32, cu_acc, hit_acc))
        } else {
            let (out, cu2, hit2) =
                self.cast_f32_to_float_or_fp8(&reduced_f32, target_shape.numel(), out_dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu2, hit2);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Shared launcher for float binary Wave 7 ops (`0=atan2`, `1=fmod`, `2=remainder`, `3=lerp_scalar`).
    fn run_binary_hp_float_impl(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scalar_w: f32,
        op_code: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name} dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, op_name)?;

        let dense_same_shape = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();

        if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary_hp a_off")?;
            let b_off = to_u32(b.offset, "binary_hp b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "binary_hp_dense_float",
                BINARY_HP_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_f32(k, 6, scalar_w)?;
                    ctx.set_arg_u32(k, 7, op_code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary_hp a_off")?;
            let b_off = to_u32(b.offset, "binary_hp b_off")?;
            let rank = to_u32(out_shape.rank(), "binary_hp rank")?;
            let d8 = pack_u32_8(out_shape.dims(), "binary_hp dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "binary_hp a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "binary_hp b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "binary_hp_bcast_float",
                BINARY_HP_BCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_f32(k, 7, scalar_w)?;
                    ctx.set_arg_u32(k, 8, op_code)?;
                    ctx.set_arg_i32(k, 9, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 8: materialize both expanded views on device, then run dense kernel.
        let (a_mat, cu_a, hit_a) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, cu_b, hit_b) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let (cu_acc, hit_acc) = merge_telemetry(cu_a, hit_a, cu_b, hit_b);
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu_k, hit_k) = self.launch_cached_kernel(
            "binary_hp_dense_float",
            BINARY_HP_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_f32(k, 6, scalar_w)?;
                ctx.set_arg_u32(k, 7, op_code)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        drop((a_mat, b_mat));
        let (cu, hit) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Shared launcher for integer `fmod` (`op_code=0`) and `remainder` (`op_code=1`) on iGPU.
    fn run_binary_hp_int_impl(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        op_code: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let int_code = int_hp_code(a.dtype, op_name)?;
        let elem_size = a.dtype.byte_size();
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let div0_buf = self.pool.alloc_zeroed(4)?;
        let div0_mem = require_raw_mem(&div0_buf)?;
        let n_u32 = to_u32(numel, op_name)?;

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_pre, hit_pre) =
            if out_shape.rank() <= 8 {
                (
                    None,
                    None,
                    require_raw_mem(a_buf)?,
                    require_raw_mem(b_buf)?,
                    to_u32(a.offset, "binary_hp_int a_off")?,
                    to_u32(b.offset, "binary_hp_int b_off")?,
                    to_u32(out_shape.rank(), "binary_hp_int rank")?,
                    pack_u32_8(out_shape.dims(), "binary_hp_int dims")?,
                    pack_u32_8(a_strides.as_slice(), "binary_hp_int a_strides")?,
                    pack_u32_8(b_strides.as_slice(), "binary_hp_int b_strides")?,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
                let (bt, cu_b, hit_b) =
                    self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
                let (cu_p, hit_p) = merge_telemetry(cu_a, hit_a, cu_b, hit_b);
                let am = require_raw_mem(&at)?;
                let bm = require_raw_mem(&bt)?;
                let mut d8 = [1u32; 8];
                let mut s8 = [1u32; 8];
                d8[0] = n_u32;
                s8[0] = 1;
                (
                    Some(at),
                    Some(bt),
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_p,
                    hit_p,
                )
            };

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "binary_hp_int_bcast",
            BINARY_HP_INT_BCAST_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, div0_mem)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, a_off)?;
                ctx.set_arg_u32(k, 7, b_off)?;
                ctx.set_arg_u32(k, 8, op_code)?;
                ctx.set_arg_i32(k, 9, int_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        if self.pool.read_u32_scalar(&div0_buf)? != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: integer division or modulo by zero"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_pre, hit_pre, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs analytical unary backward for all 14 Wave 7 `UnaryOp` variants plus `Relu`/`Abs`/`Gelu`
    /// and `Acosh`/`Asinh`/`Atanh` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`). `saved` is the
    /// forward input tensor `x`.
    pub fn run_unary_backward_hp(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        saved: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op_code: u32 = match op {
            UnaryOp::Asin => 0,
            UnaryOp::Acos => 1,
            UnaryOp::Atan => 2,
            UnaryOp::Sinh => 3,
            UnaryOp::Cosh => 4,
            UnaryOp::Erf => 5,
            UnaryOp::Erfc => 6,
            UnaryOp::Expm1 => 7,
            UnaryOp::Log1p => 8,
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => 9,
            UnaryOp::Relu => 10,
            UnaryOp::Abs => 11,
            UnaryOp::Gelu => 12,
            UnaryOp::Acosh => 13,
            UnaryOp::Asinh => 14,
            UnaryOp::Atanh => 15,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "unary_backward_hp does not support {op:?}"
                )));
            }
        };
        let dtype_code = float_or_fp8_dtype_code(saved.dtype)?;
        if grad_out.dtype != saved.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward_hp dtype mismatch: grad_out={} vs saved={}",
                grad_out.dtype, saved.dtype
            )));
        }
        if grad_out.shape != saved.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward_hp shape mismatch: grad_out={} vs saved={}",
                grad_out.shape, saved.shape
            )));
        }

        let elem_size = saved.dtype.byte_size();
        let numel = saved.shape.numel();
        let go_buf = require_igpu_buf(&grad_out)?;
        let s_buf = require_igpu_buf(&saved)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(
            saved.offset,
            saved.shape,
            saved.strides,
            elem_size,
            s_buf.len(),
        )?;

        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if op_code == 9 {
            return Ok((
                self.pool.alloc_zeroed(checked_out_bytes(
                    numel,
                    elem_size,
                    "unary_backward_hp",
                )?)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (s_mem, s_off, s_tmp) = self.ensure_contiguous_igpu(saved)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "unary_backward_hp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "unary_bwd_hp numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unary_bwd_hp_float",
            UNARY_BWD_HP_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, s_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, s_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop((go_tmp, s_tmp));
        Ok((out, cu, hit))
    }

    /// Runs broadcasted `atan2(y, x)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_atan2(
        &self,
        y: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_binary_hp_float_impl(y, x, 0.0, 0, "atan2")
    }

    /// Runs `atan2(y, x)` backward natively on iGPU (`F32`/`F16`/`BF16`/`FP8`), reducing broadcasted
    /// gradients back to `y.shape` and `x.shape` via native OpenCL sum-reduction.
    pub fn run_atan2_backward(
        &self,
        grad_out: TensorView<'_>,
        y: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        if y.dtype != x.dtype || grad_out.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "atan2_backward dtype mismatch: grad_out={}, y={}, x={}",
                grad_out.dtype, y.dtype, x.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(y.dtype)?;
        let elem_size = y.dtype.byte_size();
        let out_shape = Shape::broadcast(y.shape, x.shape)?;
        if grad_out.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "atan2_backward grad_out shape {} does not match broadcast shape {out_shape}",
                grad_out.shape
            )));
        }

        let go_buf = require_igpu_buf(&grad_out)?;
        let y_buf = require_igpu_buf(&y)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_strides = y.strides.expand(y.shape, &out_shape)?;
        let x_strides = x.strides.expand(x.shape, &out_shape)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(y.offset, &out_shape, &y_strides, elem_size, y_buf.len())?;
        validate_view_bounds(x.offset, &out_shape, &x_strides, elem_size, x_buf.len())?;

        let out_numel = out_shape.numel();
        if out_numel == 0 {
            let gy = self.pool.alloc_zeroed(checked_out_bytes(
                y.shape.numel(),
                elem_size,
                "atan2_bwd gy",
            )?)?;
            let gx = self.pool.alloc_zeroed(checked_out_bytes(
                x.shape.numel(),
                elem_size,
                "atan2_bwd gx",
            )?)?;
            return Ok((gy, gx, 0, true));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let need_red_y = y.shape != &out_shape;
        let need_red_x = x.shape != &out_shape;
        // Accumulate broadcast intermediates in F32 before sum-reduction to avoid F16/BF16 double-rounding.
        let gy_code = if need_red_y { 0 } else { dtype_code };
        let gx_code = if need_red_x { 0 } else { dtype_code };
        let gy_elem = if need_red_y { 4 } else { elem_size };
        let gx_elem = if need_red_x { 4 } else { elem_size };

        let gy_full =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, gy_elem, "atan2_bwd gy_full")?)?;
        let gx_full =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, gx_elem, "atan2_bwd gx_full")?)?;
        let gy_mem = require_raw_mem(&gy_full)?;
        let gx_mem = require_raw_mem(&gx_full)?;
        let n_u32 = to_u32(out_numel, "atan2_bwd numel")?;

        let (
            y_tmp,
            x_tmp,
            y_mem,
            x_mem,
            y_off,
            x_off,
            rank_u32,
            d8,
            ys8,
            xs8,
            mut cu_acc,
            mut hit_acc,
        ) = if out_shape.rank() <= 8 {
            (
                None,
                None,
                require_raw_mem(y_buf)?,
                require_raw_mem(x_buf)?,
                to_u32(y.offset, "atan2_bwd y_off")?,
                to_u32(x.offset, "atan2_bwd x_off")?,
                to_u32(out_shape.rank(), "atan2_bwd rank")?,
                pack_u32_8(out_shape.dims(), "atan2_bwd dims")?,
                pack_u32_8(y_strides.as_slice(), "atan2_bwd y_strides")?,
                pack_u32_8(x_strides.as_slice(), "atan2_bwd x_strides")?,
                0u64,
                true,
            )
        } else {
            let (yt, cu_y, hit_y) =
                self.strided_copy_any(y_buf, elem_size, y.offset, &out_shape, &y_strides)?;
            let (xt, cu_x, hit_x) =
                self.strided_copy_any(x_buf, elem_size, x.offset, &out_shape, &x_strides)?;
            let (cu_p, hit_p) = merge_telemetry(cu_y, hit_y, cu_x, hit_x);
            let ym = require_raw_mem(&yt)?;
            let xm = require_raw_mem(&xt)?;
            let mut d8 = [1u32; 8];
            let mut s8 = [1u32; 8];
            d8[0] = n_u32;
            s8[0] = 1;
            (
                Some(yt),
                Some(xt),
                ym,
                xm,
                0u32,
                0u32,
                1u32,
                d8,
                s8,
                s8,
                cu_p,
                hit_p,
            )
        };

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "atan2_bwd_float",
            ATAN2_BWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, y_mem)?;
                ctx.set_arg_mem(k, 2, x_mem)?;
                ctx.set_arg_mem(k, 3, gy_mem)?;
                ctx.set_arg_mem(k, 4, gx_mem)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, rank_u32)?;
                ctx.set_arg_u32(k, 7, go_off)?;
                ctx.set_arg_u32(k, 8, y_off)?;
                ctx.set_arg_u32(k, 9, x_off)?;
                ctx.set_arg_i32(k, 10, dtype_code)?;
                ctx.set_arg_i32(k, 11, gy_code)?;
                ctx.set_arg_i32(k, 12, gx_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (13 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, ys8[i])?;
                    ctx.set_arg_u32(k, (29 + i) as u32, xs8[i])?;
                }
                Ok(())
            },
        )?;
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop((go_tmp, y_tmp, x_tmp));

        let gy_out = if need_red_y {
            let (out, cu_r, hit_r) =
                self.unbroadcast_f32_to_target(gy_full, &out_shape, y.shape, y.dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_r, hit_r);
            out
        } else {
            gy_full
        };
        let gx_out = if need_red_x {
            let (out, cu_r, hit_r) =
                self.unbroadcast_f32_to_target(gx_full, &out_shape, x.shape, x.dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_r, hit_r);
            out
        } else {
            gx_full
        };
        Ok((gy_out, gx_out, cu_acc, hit_acc))
    }

    /// Runs broadcasted truncated remainder `fmod(a, b)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints).
    pub fn run_fmod(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "fmod dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        if a.dtype.is_integer() {
            return self.run_binary_hp_int_impl(a, b, 0, "fmod");
        }
        self.run_binary_hp_float_impl(a, b, 0.0, 1, "fmod")
    }

    /// Runs broadcasted PyTorch floored remainder `remainder(a, b)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints).
    pub fn run_remainder(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "remainder dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        if a.dtype.is_integer() {
            return self.run_binary_hp_int_impl(a, b, 1, "remainder");
        }
        self.run_binary_hp_float_impl(a, b, 0.0, 2, "remainder")
    }

    /// Runs broadcasted linear interpolation `lerp(start, end, weight)` with scalar `weight` natively on iGPU.
    pub fn run_lerp_scalar(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_binary_hp_float_impl(start, end, weight, 3, "lerp_scalar")
    }

    /// Runs 3-way broadcasted `lerp(start, end, weight)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_lerp_tensor(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if start.dtype != end.dtype || start.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "lerp_tensor dtype mismatch: start={}, end={}, weight={}",
                start.dtype, end.dtype, weight.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(start.dtype)?;
        let elem_size = start.dtype.byte_size();
        let se_shape = Shape::broadcast(start.shape, end.shape)?;
        let out_shape = Shape::broadcast(&se_shape, weight.shape)?;
        let s_strides = start.strides.expand(start.shape, &out_shape)?;
        let e_strides = end.strides.expand(end.shape, &out_shape)?;
        let w_strides = weight.strides.expand(weight.shape, &out_shape)?;

        let s_buf = require_igpu_buf(&start)?;
        let e_buf = require_igpu_buf(&end)?;
        let w_buf = require_igpu_buf(&weight)?;
        validate_view_bounds(start.offset, &out_shape, &s_strides, elem_size, s_buf.len())?;
        validate_view_bounds(end.offset, &out_shape, &e_strides, elem_size, e_buf.len())?;
        validate_view_bounds(
            weight.offset,
            &out_shape,
            &w_strides,
            elem_size,
            w_buf.len(),
        )?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "lerp_tensor")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "lerp_tensor numel")?;

        let all_dense = start.shape == &out_shape
            && end.shape == &out_shape
            && weight.shape == &out_shape
            && start.is_contiguous()
            && end.is_contiguous()
            && weight.is_contiguous();

        if all_dense {
            let s_mem = require_raw_mem(s_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let w_mem = require_raw_mem(w_buf)?;
            let s_off = to_u32(start.offset, "lerp_tensor s_off")?;
            let e_off = to_u32(end.offset, "lerp_tensor e_off")?;
            let w_off = to_u32(weight.offset, "lerp_tensor w_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "lerp_tensor_dense_float",
                LERP_TENSOR_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, s_off)?;
                    ctx.set_arg_u32(k, 5, e_off)?;
                    ctx.set_arg_u32(k, 6, w_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let s_mem = require_raw_mem(s_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let w_mem = require_raw_mem(w_buf)?;
            let s_off = to_u32(start.offset, "lerp_tensor s_off")?;
            let e_off = to_u32(end.offset, "lerp_tensor e_off")?;
            let w_off = to_u32(weight.offset, "lerp_tensor w_off")?;
            let rank = to_u32(out_shape.rank(), "lerp_tensor rank")?;
            let d8 = pack_u32_8(out_shape.dims(), "lerp_tensor dims")?;
            let ss8 = pack_u32_8(s_strides.as_slice(), "lerp_tensor s_strides")?;
            let es8 = pack_u32_8(e_strides.as_slice(), "lerp_tensor e_strides")?;
            let ws8 = pack_u32_8(w_strides.as_slice(), "lerp_tensor w_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "lerp_tensor_bcast_float",
                LERP_TENSOR_BCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, rank)?;
                    ctx.set_arg_u32(k, 6, s_off)?;
                    ctx.set_arg_u32(k, 7, e_off)?;
                    ctx.set_arg_u32(k, 8, w_off)?;
                    ctx.set_arg_i32(k, 9, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (18 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (26 + i) as u32, es8[i])?;
                        ctx.set_arg_u32(k, (34 + i) as u32, ws8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 8: materialize all 3 expanded views on device, then run dense kernel.
        let (s_mat, cu_s, hit_s) =
            self.strided_copy_any(s_buf, elem_size, start.offset, &out_shape, &s_strides)?;
        let (e_mat, cu_e, hit_e) =
            self.strided_copy_any(e_buf, elem_size, end.offset, &out_shape, &e_strides)?;
        let (w_mat, cu_w, hit_w) =
            self.strided_copy_any(w_buf, elem_size, weight.offset, &out_shape, &w_strides)?;
        let (cu_acc, hit_acc) = merge_telemetry(cu_s, hit_s, cu_e, hit_e);
        let (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_w, hit_w);
        let s_mem = require_raw_mem(&s_mat)?;
        let e_mem = require_raw_mem(&e_mat)?;
        let w_mem = require_raw_mem(&w_mat)?;
        let (cu_k, hit_k) = self.launch_cached_kernel(
            "lerp_tensor_dense_float",
            LERP_TENSOR_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, s_mem)?;
                ctx.set_arg_mem(k, 1, e_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, 0)?;
                ctx.set_arg_u32(k, 6, 0)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        drop((s_mat, e_mat, w_mat));
        let (cu, hit) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs `nan_to_num(x, nan, posinf, neginf)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_nan_to_num(
        &self,
        x: TensorView<'_>,
        nan: f32,
        posinf: f32,
        neginf: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "nan_to_num")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "nan_to_num numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nan_to_num_float",
            NAN_TO_NUM_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_f32(k, 4, nan)?;
                ctx.set_arg_f32(k, 5, posinf)?;
                ctx.set_arg_f32(k, 6, neginf)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop(x_tmp);
        Ok((out, cu, hit))
    }

    /// Shared scan launcher for `cumsum` (`mode=0`), `cumsum_backward` (`mode=1`), `cumprod` (`mode=2`).
    fn run_scan_impl(
        &self,
        x: TensorView<'_>,
        dim: usize,
        mode: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: dimension {dim} out of range for 0-D scalar"
                )));
            }
            return self.materialize_contiguous_required(x);
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let dims = x.shape.dims();
        let outer = checked_dim_product(&dims[..dim], op_name)?;
        let axis_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], op_name)?;
        let total_slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name}: slice count overflows usize"))
        })?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "scan outer")?;
        let len_u32 = to_u32(axis_len, "scan axis_len")?;
        let inner_u32 = to_u32(inner, "scan inner")?;
        let _ = to_u32(total_slices, "scan total_slices")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            self.launch_cached_kernel(
                "scan_float",
                SCAN_FLOAT_SRC,
                &[total_slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, len_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_u32(k, 6, mode)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        } else {
            let int_code = scan_int_code(x.dtype, op_name)?;
            self.launch_cached_kernel("scan_int", SCAN_INT_SRC, &[total_slices], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, mode)?;
                ctx.set_arg_i32(k, 7, int_code)
            })?
        };
        drop(x_tmp);
        Ok((out, cu, hit))
    }

    /// Runs cumulative sum along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints/Bool).
    pub fn run_cumsum(&self, x: TensorView<'_>, dim: usize) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(x, dim, 0, "cumsum")
    }

    /// Runs `cumsum` backward (reverse cumulative sum along `dim`) natively on iGPU.
    pub fn run_cumsum_backward(
        &self,
        grad_out: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(grad_out, dim, 1, "cumsum_backward")
    }

    /// Runs cumulative product along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints/Bool).
    pub fn run_cumprod(
        &self,
        x: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(x, dim, 2, "cumprod")
    }

    /// Runs zero-safe multi-zero `cumprod` backward along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_cumprod_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype || y.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "cumprod_backward dtype mismatch: grad_out={}, x={}, y={}",
                grad_out.dtype, x.dtype, y.dtype
            )));
        }
        if grad_out.shape != x.shape || y.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "cumprod_backward shape mismatch: grad_out={}, x={}, y={}",
                grad_out.shape, x.shape, y.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "cumprod_backward: dimension {dim} out of range for 0-D scalar"
                )));
            }
            return self.materialize_contiguous_required(grad_out);
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "cumprod_backward: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let go_buf = require_igpu_buf(&grad_out)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_buf = require_igpu_buf(&y)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        validate_view_bounds(y.offset, y.shape, y.strides, elem_size, y_buf.len())?;

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (y_mem, y_off, y_tmp) = self.ensure_contiguous_igpu(y)?;

        let dims = x.shape.dims();
        let outer = checked_dim_product(&dims[..dim], "cumprod_backward")?;
        let axis_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], "cumprod_backward")?;
        let total_slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument("cumprod_backward: slice count overflows usize".into())
        })?;

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "cumprod_backward")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "cumprod_bwd outer")?;
        let len_u32 = to_u32(axis_len, "cumprod_bwd axis_len")?;
        let inner_u32 = to_u32(inner, "cumprod_bwd inner")?;
        let _ = to_u32(total_slices, "cumprod_bwd total_slices")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cumprod_bwd_float",
            CUMPROD_BWD_SRC,
            &[total_slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, y_off)?;
                ctx.set_arg_u32(k, 7, outer_u32)?;
                ctx.set_arg_u32(k, 8, len_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        drop((go_tmp, x_tmp, y_tmp));
        Ok((out, cu, hit))
    }

    /// Runs circular `roll(x, shifts, dims)` natively on iGPU for any dtype and rank.
    pub fn run_roll(
        &self,
        x: TensorView<'_>,
        shifts: &[isize],
        dims: Option<&[usize]>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if shifts.is_empty() {
            return Err(FireError::InvalidArgument(
                "roll: shifts cannot be empty".into(),
            ));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        let numel = x.shape.numel();

        let Some(dim_list) = dims else {
            if shifts.len() != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "roll: dims must be specified when {} shifts are given",
                    shifts.len()
                )));
            }
            if numel == 0 {
                return Ok((self.pool.alloc_zeroed(0)?, 0, true));
            }
            let pos_shift = (shifts[0] as i128).rem_euclid(numel as i128) as usize;
            if pos_shift == 0 {
                return self.materialize_contiguous_required(x);
            }
            let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
            let out = self
                .pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "roll")?)?;
            let out_mem = require_raw_mem(&out)?;
            let n_u32 = to_u32(numel, "roll numel")?;
            let eb_u32 = to_u32(elem_size, "roll elem_bytes")?;
            let sh_u32 = to_u32(pos_shift, "roll shift")?;
            let (cu, hit) = self.launch_cached_kernel(
                "roll_flat_bytes",
                ROLL_FLAT_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, eb_u32)?;
                    ctx.set_arg_u32(k, 5, sh_u32)
                },
            )?;
            drop(x_tmp);
            return Ok((out, cu, hit));
        };

        if shifts.len() != dim_list.len() {
            return Err(FireError::InvalidArgument(format!(
                "roll: shifts length ({}) must match dims length ({})",
                shifts.len(),
                dim_list.len()
            )));
        }

        let rank = x.shape.rank();
        if rank == 0 {
            for &d in dim_list {
                if d != 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "roll: dimension {d} out of range for 0-D scalar"
                    )));
                }
            }
            return self.materialize_contiguous_required(x);
        }

        let shape_dims = x.shape.dims();
        let mut net_shifts = vec![0i128; rank];
        for (&sh, &d) in shifts.iter().zip(dim_list) {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "roll: dimension {d} out of range for shape {}",
                    x.shape
                )));
            }
            net_shifts[d] += sh as i128;
        }
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let pos_shifts: Vec<usize> = shape_dims
            .iter()
            .zip(&net_shifts)
            .map(|(&sz, &sh)| {
                if sz == 0 {
                    0
                } else {
                    sh.rem_euclid(sz as i128) as usize
                }
            })
            .collect();
        if pos_shifts.iter().all(|&s| s == 0) {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "roll")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "roll numel")?;
        let eb_u32 = to_u32(elem_size, "roll elem_bytes")?;
        let rank_u32 = to_u32(rank, "roll rank")?;
        let off_u32 = to_u32(x.offset, "roll src_off")?;

        if rank <= 8 {
            let d8 = pack_u32_8(shape_dims, "roll dims")?;
            let s8 = pack_u32_8(x.strides.as_slice(), "roll strides")?;
            let sh8 = pack_u32_8(&pos_shifts, "roll shifts")?;
            let (cu, hit) = self.launch_cached_kernel(
                "roll_axes_bytes",
                ROLL_AXES_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, s8[i])?;
                        ctx.set_arg_u32(k, (22 + i) as u32, sh8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes =
            pack_u32_meta(&[shape_dims, x.strides.as_slice(), &pos_shifts], "roll_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "roll_axes_bytes_nd",
            ROLL_AXES_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Runs multi-axis `flip(x, dims)` natively on iGPU for any dtype and rank (rejects duplicate dims).
    pub fn run_flip(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let rank = x.shape.rank();
        let mut flipped = vec![0usize; rank];
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "flip: dimension {d} out of range for shape {}",
                    x.shape
                )));
            }
            if flipped[d] != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "flip: duplicate dimension {d}"
                )));
            }
            flipped[d] = 1;
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let numel = x.shape.numel();
        if dims.is_empty() || numel == 0 {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "flip")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "flip numel")?;
        let eb_u32 = to_u32(elem_size, "flip elem_bytes")?;
        let rank_u32 = to_u32(rank, "flip rank")?;
        let off_u32 = to_u32(x.offset, "flip src_off")?;

        if rank <= 8 {
            let mut flip_mask = 0u32;
            for (i, &f) in flipped.iter().enumerate() {
                if f != 0 {
                    flip_mask |= 1u32 << (i as u32);
                }
            }
            let d8 = pack_u32_8(x.shape.dims(), "flip dims")?;
            let s8 = pack_u32_8(x.strides.as_slice(), "flip strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "flip_bytes",
                FLIP_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    ctx.set_arg_u32(k, 6, flip_mask)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes =
            pack_u32_meta(&[x.shape.dims(), x.strides.as_slice(), &flipped], "flip_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "flip_bytes_nd",
            FLIP_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Runs `repeat(x, repeats)` natively on iGPU for any dtype and rank.
    pub fn run_repeat(
        &self,
        x: TensorView<'_>,
        repeats: &[usize],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let in_rank = x.shape.rank();
        let out_rank = repeats.len();
        if out_rank < in_rank {
            return Err(FireError::ShapeMismatch(format!(
                "repeat: number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
            )));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let pad = out_rank - in_rank;
        let in_dims_raw = x.shape.dims();
        let in_strides_raw = x.strides.as_slice();
        let mut out_dims = Vec::with_capacity(out_rank);
        let mut in_dims_pad = Vec::with_capacity(out_rank);
        let mut in_strides_pad = Vec::with_capacity(out_rank);
        let mut out_numel = 1usize;

        for d in 0..out_rank {
            if d < pad {
                let sz = repeats[d];
                out_dims.push(sz);
                in_dims_pad.push(1);
                in_strides_pad.push(0);
                out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                    FireError::InvalidArgument("repeat: output numel overflows usize".into())
                })?;
            } else {
                let id = in_dims_raw[d - pad];
                let sz = repeats[d].checked_mul(id).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "repeat: output dimension {d} overflows usize"
                    ))
                })?;
                out_dims.push(sz);
                in_dims_pad.push(id);
                in_strides_pad.push(in_strides_raw[d - pad]);
                out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                    FireError::InvalidArgument("repeat: output numel overflows usize".into())
                })?;
            }
        }

        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if out_rank == 0 {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, elem_size, "repeat")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(out_numel, "repeat numel")?;
        let eb_u32 = to_u32(elem_size, "repeat elem_bytes")?;
        let rank_u32 = to_u32(out_rank, "repeat out_rank")?;
        let off_u32 = to_u32(x.offset, "repeat src_off")?;

        if out_rank <= 8 {
            let od8 = pack_u32_8(&out_dims, "repeat out_dims")?;
            let id8 = pack_u32_8(&in_dims_pad, "repeat in_dims")?;
            let is8 = pack_u32_8(&in_strides_pad, "repeat in_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "repeat_bytes",
                REPEAT_BYTES_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (22 + i) as u32, is8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes = pack_u32_meta(&[&out_dims, &in_dims_pad, &in_strides_pad], "repeat_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "repeat_bytes_nd",
            REPEAT_BYTES_ND_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Encodes `I32`/`I64` `indices` into an `I64` one-hot buffer on iGPU with atomic OOB checking.
    pub fn run_one_hot(
        &self,
        indices: TensorView<'_>,
        num_classes: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(indices.dtype, "one_hot")?;
        let idx_buf = require_igpu_buf(&indices)?;
        validate_view_bounds(
            indices.offset,
            indices.shape,
            indices.strides,
            indices.dtype.byte_size(),
            idx_buf.len(),
        )?;

        let in_numel = indices.shape.numel();
        let out_numel = in_numel.checked_mul(num_classes).ok_or_else(|| {
            FireError::InvalidArgument("one_hot: output numel overflows usize".into())
        })?;
        let out_bytes = checked_out_bytes(out_numel, DType::I64.byte_size(), "one_hot")?;

        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        if num_classes == 0 {
            return Err(FireError::OutOfBounds(
                "one_hot: index out of bounds for num_classes=0".into(),
            ));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(indices)?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let n_u32 = to_u32(in_numel, "one_hot numel")?;
        let nc_u32 = to_u32(num_classes, "one_hot num_classes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "one_hot_i64",
            ONE_HOT_I64_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, oob_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_u32(k, 5, nc_u32)?;
                ctx.set_arg_i32(k, 6, is_i64)
            },
        )?;
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "one_hot: index out of bounds for num_classes={num_classes}"
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs out-of-place `scatter(x, dim, index, src)` natively on iGPU for any dtype with atomic OOB checking.
    pub fn run_scatter(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, Some(&src), "scatter")?;
        let is_i64 = index_is_i64(index.dtype, "scatter")?;
        let elem_size = x.dtype.byte_size();
        let src_buf = require_igpu_buf(&src)?;
        validate_view_bounds(src.offset, src.shape, src.strides, elem_size, src_buf.len())?;

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((out, cu_mat, hit_mat));
        }

        // Map 0-D scalar scatter to a 1-element 1-D layout `[1]`.
        let (rank, x_dim_size, idx_dims, src_strides, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                src.strides.as_slice().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let src_mem = require_raw_mem(src_buf)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter idx_numel")?;
        let eb_u32 = to_u32(elem_size, "scatter elem_bytes")?;
        let rank_u32 = to_u32(rank, "scatter rank")?;
        let dim_u32 = to_u32(dim, "scatter dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter x_dim_size")?;
        let src_off_u32 = to_u32(src.offset, "scatter src_off")?;

        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter idx_dims")?;
            let ss8 = pack_u32_8(&src_strides, "scatter src_strides")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter out_strides")?;
            self.launch_cached_kernel(
                "scatter_bytes",
                SCATTER_BYTES_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_u32(k, 10, src_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes =
                pack_u32_meta(&[&idx_dims, &src_strides, &out_strides_vec], "scatter_nd")?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_bytes_nd",
                SCATTER_BYTES_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, eb_u32)?;
                    ctx.set_arg_u32(k, 7, rank_u32)?;
                    ctx.set_arg_u32(k, 8, dim_u32)?;
                    ctx.set_arg_u32(k, 9, xdim_u32)?;
                    ctx.set_arg_u32(k, 10, idx_off)?;
                    ctx.set_arg_u32(k, 11, src_off_u32)?;
                    ctx.set_arg_i32(k, 12, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs out-of-place `scatter(x, dim, index, value)` natively on iGPU for all 11 dtypes
    /// (including `F64`, `I64`, `I32`, FP8) preserving full `f64` scalar precision.
    pub fn run_scatter_scalar(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, None, "scatter_scalar")?;
        let is_i64 = index_is_i64(index.dtype, "scatter_scalar")?;
        let elem_size = x.dtype.byte_size();

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((out, cu_mat, hit_mat));
        }

        let (rank, x_dim_size, idx_dims, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_scalar: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter_scalar idx_numel")?;
        let eb_u32 = to_u32(elem_size, "scatter_scalar elem_bytes")?;
        let rank_u32 = to_u32(rank, "scatter_scalar rank")?;
        let dim_u32 = to_u32(dim, "scatter_scalar dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter_scalar x_dim_size")?;
        let raw_bits = encode_scalar_bits_hp(x.dtype, value) as i64;

        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter_scalar idx_dims")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter_scalar out_strides")?;
            self.launch_cached_kernel(
                "scatter_scalar_bytes",
                SCATTER_SCALAR_BYTES_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, oob_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, eb_u32)?;
                    ctx.set_arg_u32(k, 5, rank_u32)?;
                    ctx.set_arg_u32(k, 6, dim_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_i64(k, 9, raw_bits)?;
                    ctx.set_arg_i32(k, 10, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (11 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (19 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(&[&idx_dims, &out_strides_vec], "scatter_scalar_nd")?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_scalar_bytes_nd",
                SCATTER_SCALAR_BYTES_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_i64(k, 10, raw_bits)?;
                    ctx.set_arg_i32(k, 11, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_scalar: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs race-free atomic `scatter_add(x, dim, index, src)` natively on iGPU across
    /// `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2` (atomic float-CAS) and `I32`/`I64`/`I8`/`U8`/`Bool`
    /// (atomic integer / wait-free dual-32-bit `I64` add) with atomic OOB checking.
    pub fn run_scatter_add_hp(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, Some(&src), "scatter_add")?;
        let is_i64 = index_is_i64(index.dtype, "scatter_add")?;
        let elem_size = x.dtype.byte_size();
        let src_buf = require_igpu_buf(&src)?;
        validate_view_bounds(src.offset, src.shape, src.strides, elem_size, src_buf.len())?;

        if x.dtype == DType::F64 {
            return Err(FireError::DTypeMismatch(
                "scatter_add does not support F64 natively on iGPU".into(),
            ));
        }

        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return self.materialize_contiguous_required(x);
        }

        let (rank, x_dim_size, idx_dims, src_strides, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                src.strides.as_slice().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_add: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let src_mem = require_raw_mem(src_buf)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter_add idx_numel")?;
        let rank_u32 = to_u32(rank, "scatter_add rank")?;
        let dim_u32 = to_u32(dim, "scatter_add dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter_add x_dim_size")?;
        let src_off_u32 = to_u32(src.offset, "scatter_add src_off")?;

        if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            let (acc_f32, mut cu_acc, mut hit_acc) = self.cast_view_to_f32_buf(x)?;
            let acc_mem = require_raw_mem(&acc_f32)?;

            let (cu_k, hit_k) = if rank <= 8 {
                let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
                let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
                let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
                self.launch_cached_kernel(
                    "scatter_add_f32",
                    SCATTER_ADD_F32_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, acc_mem)?;
                        ctx.set_arg_mem(k, 3, oob_mem)?;
                        ctx.set_arg_u32(k, 4, n_u32)?;
                        ctx.set_arg_u32(k, 5, rank_u32)?;
                        ctx.set_arg_u32(k, 6, dim_u32)?;
                        ctx.set_arg_u32(k, 7, xdim_u32)?;
                        ctx.set_arg_u32(k, 8, idx_off)?;
                        ctx.set_arg_u32(k, 9, src_off_u32)?;
                        ctx.set_arg_i32(k, 10, is_i64)?;
                        ctx.set_arg_i32(k, 11, dtype_code)?;
                        for i in 0..8 {
                            ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                            ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                            ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                        }
                        Ok(())
                    },
                )?
            } else {
                let meta_bytes = pack_u32_meta(
                    &[&idx_dims, &src_strides, &out_strides_vec],
                    "scatter_add_nd",
                )?;
                let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let res = self.launch_cached_kernel(
                    "scatter_add_f32_nd",
                    SCATTER_ADD_F32_ND_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, acc_mem)?;
                        ctx.set_arg_mem(k, 3, meta_mem)?;
                        ctx.set_arg_mem(k, 4, oob_mem)?;
                        ctx.set_arg_u32(k, 5, n_u32)?;
                        ctx.set_arg_u32(k, 6, rank_u32)?;
                        ctx.set_arg_u32(k, 7, dim_u32)?;
                        ctx.set_arg_u32(k, 8, xdim_u32)?;
                        ctx.set_arg_u32(k, 9, idx_off)?;
                        ctx.set_arg_u32(k, 10, src_off_u32)?;
                        ctx.set_arg_i32(k, 11, is_i64)?;
                        ctx.set_arg_i32(k, 12, dtype_code)
                    },
                )?;
                drop(meta_buf);
                res
            };
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
            drop(idx_tmp);

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
                )));
            }
            return if x.dtype == DType::F32 {
                Ok((acc_f32, cu_acc, hit_acc))
            } else {
                let (out, cu_c, hit_c) =
                    self.cast_f32_to_float_or_fp8(&acc_f32, x.shape.numel(), x.dtype)?;
                (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_c, hit_c);
                Ok((out, cu_acc, hit_acc))
            };
        }

        if matches!(x.dtype, DType::I64 | DType::U64) {
            let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
            let out_mem = require_raw_mem(&out)?;
            let (cu_k, hit_k) = if rank <= 8 {
                let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
                let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
                let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
                self.launch_cached_kernel(
                    "scatter_add_i64",
                    SCATTER_ADD_I64_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_mem(k, 3, oob_mem)?;
                        ctx.set_arg_u32(k, 4, n_u32)?;
                        ctx.set_arg_u32(k, 5, rank_u32)?;
                        ctx.set_arg_u32(k, 6, dim_u32)?;
                        ctx.set_arg_u32(k, 7, xdim_u32)?;
                        ctx.set_arg_u32(k, 8, idx_off)?;
                        ctx.set_arg_u32(k, 9, src_off_u32)?;
                        ctx.set_arg_i32(k, 10, is_i64)?;
                        for i in 0..8 {
                            ctx.set_arg_u32(k, (11 + i) as u32, id8[i])?;
                            ctx.set_arg_u32(k, (19 + i) as u32, ss8[i])?;
                            ctx.set_arg_u32(k, (27 + i) as u32, os8[i])?;
                        }
                        Ok(())
                    },
                )?
            } else {
                let meta_bytes = pack_u32_meta(
                    &[&idx_dims, &src_strides, &out_strides_vec],
                    "scatter_add_nd",
                )?;
                let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let res = self.launch_cached_kernel(
                    "scatter_add_i64_nd",
                    SCATTER_ADD_I64_ND_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_mem(k, 3, meta_mem)?;
                        ctx.set_arg_mem(k, 4, oob_mem)?;
                        ctx.set_arg_u32(k, 5, n_u32)?;
                        ctx.set_arg_u32(k, 6, rank_u32)?;
                        ctx.set_arg_u32(k, 7, dim_u32)?;
                        ctx.set_arg_u32(k, 8, xdim_u32)?;
                        ctx.set_arg_u32(k, 9, idx_off)?;
                        ctx.set_arg_u32(k, 10, src_off_u32)?;
                        ctx.set_arg_i32(k, 11, is_i64)
                    },
                )?;
                drop(meta_buf);
                res
            };
            drop(idx_tmp);
            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
                )));
            }
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
            return Ok((out, cu, hit));
        }

        let small_code = small_int_add_code(x.dtype, "scatter_add")?;
        let (acc_u32, mut cu_acc, mut hit_acc) = self.widen_small_int_to_u32_buf(x, small_code)?;
        let acc_mem = require_raw_mem(&acc_u32)?;
        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
            let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
            self.launch_cached_kernel(
                "scatter_add_u32",
                SCATTER_ADD_U32_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, rank_u32)?;
                    ctx.set_arg_u32(k, 6, dim_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, src_off_u32)?;
                    ctx.set_arg_i32(k, 10, is_i64)?;
                    ctx.set_arg_i32(k, 11, small_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(
                &[&idx_dims, &src_strides, &out_strides_vec],
                "scatter_add_nd",
            )?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_add_u32_nd",
                SCATTER_ADD_U32_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_u32(k, 10, src_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    ctx.set_arg_i32(k, 12, small_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        if small_code == 0 {
            Ok((acc_u32, cu_acc, hit_acc))
        } else {
            let (out, cu_n, hit_n) =
                self.narrow_u32_to_small_int_buf(&acc_u32, x.shape.numel(), small_code)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_n, hit_n);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Runs `take_along_dim(x, indices, dim)` natively on iGPU with non-`dim` broadcasting,
    /// negative index normalization, and atomic OOB detection for any dtype.
    pub fn run_take_along_dim(
        &self,
        x: TensorView<'_>,
        indices: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(indices.dtype, "take_along_dim")?;
        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        let idx_buf = require_igpu_buf(&indices)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        validate_view_bounds(
            indices.offset,
            indices.shape,
            indices.strides,
            indices.dtype.byte_size(),
            idx_buf.len(),
        )?;

        let rank = x.shape.rank();
        if indices.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "take_along_dim: input rank {rank} must match indices rank {}",
                indices.shape.rank()
            )));
        }

        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "take_along_dim: dimension {dim} out of range for 0-D scalar"
                )));
            }
            let (cu_c, hit_c) = self.check_indices_oob_igpu(indices, 1, true, "take_along_dim")?;
            let (out, cu_m, hit_m) = self.materialize_contiguous_required(x)?;
            let (cu, hit) = merge_telemetry(cu_c, hit_c, cu_m, hit_m);
            return Ok((out, cu, hit));
        }

        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "take_along_dim: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let x_dims = x.shape.dims();
        let idx_dims = indices.shape.dims();
        let x_s = x.strides.as_slice();
        let idx_s = indices.strides.as_slice();

        let mut out_dims = Vec::with_capacity(rank);
        let mut x_bcast_strides = Vec::with_capacity(rank);
        let mut idx_bcast_strides = Vec::with_capacity(rank);
        let mut out_numel = 1usize;

        for d in 0..rank {
            if d == dim {
                out_dims.push(idx_dims[d]);
                x_bcast_strides.push(x_s[d]);
                idx_bcast_strides.push(idx_s[d]);
                out_numel = out_numel.checked_mul(idx_dims[d]).ok_or_else(|| {
                    FireError::InvalidArgument("take_along_dim: output numel overflow".into())
                })?;
            } else {
                let xd = x_dims[d];
                let id = idx_dims[d];
                let od = if xd == id {
                    xd
                } else if xd == 1 {
                    id
                } else if id == 1 {
                    xd
                } else {
                    return Err(FireError::ShapeMismatch(format!(
                        "take_along_dim: cannot broadcast non-dim axis {d} ({xd} vs {id}) for shapes {} and {}",
                        x.shape, indices.shape
                    )));
                };
                out_dims.push(od);
                x_bcast_strides.push(if xd == 1 && od != 1 { 0 } else { x_s[d] });
                idx_bcast_strides.push(if id == 1 && od != 1 { 0 } else { idx_s[d] });
                out_numel = out_numel.checked_mul(od).ok_or_else(|| {
                    FireError::InvalidArgument("take_along_dim: output numel overflow".into())
                })?;
            }
        }

        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let x_dim_size = x_dims[dim];
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "take_along_dim: index out of bounds for empty dimension {dim}"
            )));
        }

        let x_mem = require_raw_mem(x_buf)?;
        let idx_mem = require_raw_mem(idx_buf)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, elem_size, "take_along_dim")?)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(out_numel, "take_along_dim numel")?;
        let eb_u32 = to_u32(elem_size, "take_along_dim elem_bytes")?;
        let rank_u32 = to_u32(rank, "take_along_dim rank")?;
        let dim_u32 = to_u32(dim, "take_along_dim dim")?;
        let xdim_u32 = to_u32(x_dim_size, "take_along_dim x_dim_size")?;
        let x_off_u32 = to_u32(x.offset, "take_along_dim x_off")?;
        let idx_off_u32 = to_u32(indices.offset, "take_along_dim idx_off")?;

        let (cu, hit) = if rank <= 8 {
            let od8 = pack_u32_8(&out_dims, "take_along_dim out_dims")?;
            let xs8 = pack_u32_8(&x_bcast_strides, "take_along_dim x_strides")?;
            let is8 = pack_u32_8(&idx_bcast_strides, "take_along_dim idx_strides")?;
            self.launch_cached_kernel(
                "take_along_dim_bytes",
                TAKE_ALONG_DIM_BYTES_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, x_off_u32)?;
                    ctx.set_arg_u32(k, 10, idx_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, xs8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, is8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(
                &[&out_dims, &x_bcast_strides, &idx_bcast_strides],
                "take_along_dim_nd",
            )?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "take_along_dim_bytes_nd",
                TAKE_ALONG_DIM_BYTES_ND_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, eb_u32)?;
                    ctx.set_arg_u32(k, 7, rank_u32)?;
                    ctx.set_arg_u32(k, 8, dim_u32)?;
                    ctx.set_arg_u32(k, 9, xdim_u32)?;
                    ctx.set_arg_u32(k, 10, x_off_u32)?;
                    ctx.set_arg_u32(k, 11, idx_off_u32)?;
                    ctx.set_arg_i32(k, 12, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "take_along_dim: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs race-free atomic `index_add(x, dim, index, source, alpha)` natively on iGPU across
    /// `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2` (atomic float-CAS) and `I32`/`I64`/`I8`/`U8`/`Bool`
    /// (atomic integer / wait-free dual-32-bit `I64` add), preserving full `f64` `alpha` precision.
    pub fn run_index_add(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        source: TensorView<'_>,
        alpha: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_index_source_hp(&x, dim, &index, &source, "index_add")?;
        let is_i64 = index_is_i64(index.dtype, "index_add")?;
        if x.dtype == DType::F64 {
            return Err(FireError::DTypeMismatch(
                "index_add does not support F64 natively on iGPU".into(),
            ));
        }

        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if x.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_add")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_add")?,
            )
        };

        if idx_len == 0 {
            return self.materialize_contiguous_required(x);
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_add: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_add: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, false, "index_add")?;
            let (out, cu_m, hit_m) = self.materialize_contiguous_required(x)?;
            let (cu, hit) = merge_telemetry(cu_c, hit_c, cu_m, hit_m);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(source)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_add outer")?;
        let xdim_u32 = to_u32(x_dim, "index_add x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_add idx_len")?;
        let inner_u32 = to_u32(inner, "index_add inner")?;
        let _ = to_u32(total_work, "index_add total_work")?;

        if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            let (acc_f32, mut cu_acc, mut hit_acc) = self.cast_view_to_f32_buf(x)?;
            let acc_mem = require_raw_mem(&acc_f32)?;

            let (cu_k, hit_k) = self.launch_cached_kernel(
                "index_add_f32",
                INDEX_ADD_F32_SRC,
                &[total_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, idx_off)?;
                    ctx.set_arg_u32(k, 5, src_off)?;
                    ctx.set_arg_u32(k, 6, outer_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idxlen_u32)?;
                    ctx.set_arg_u32(k, 9, inner_u32)?;
                    ctx.set_arg_f32(k, 10, alpha as f32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    ctx.set_arg_i32(k, 12, dtype_code)
                },
            )?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
            drop((idx_tmp, src_tmp));

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "index_add: index out of bounds for dimension {dim} with size {x_dim}"
                )));
            }
            return if x.dtype == DType::F32 {
                Ok((acc_f32, cu_acc, hit_acc))
            } else {
                let (out, cu_c, hit_c) =
                    self.cast_f32_to_float_or_fp8(&acc_f32, x.shape.numel(), x.dtype)?;
                (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_c, hit_c);
                Ok((out, cu_acc, hit_acc))
            };
        }

        if matches!(x.dtype, DType::I64 | DType::U64) {
            let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
            let out_mem = require_raw_mem(&out)?;
            let alpha_i = if x.dtype == DType::U64 {
                (alpha as u64) as i64
            } else {
                alpha as i64
            };
            let (cu_k, hit_k) = self.launch_cached_kernel(
                "index_add_i64",
                INDEX_ADD_I64_SRC,
                &[total_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, idx_off)?;
                    ctx.set_arg_u32(k, 5, src_off)?;
                    ctx.set_arg_u32(k, 6, outer_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idxlen_u32)?;
                    ctx.set_arg_u32(k, 9, inner_u32)?;
                    ctx.set_arg_i64(k, 10, alpha_i)?;
                    ctx.set_arg_i32(k, 11, is_i64)
                },
            )?;
            drop((idx_tmp, src_tmp));

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "index_add: index out of bounds for dimension {dim} with size {x_dim}"
                )));
            }
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
            return Ok((out, cu, hit));
        }

        let small_code = small_int_add_code(x.dtype, "index_add")?;
        let (acc_u32, mut cu_acc, mut hit_acc) = self.widen_small_int_to_u32_buf(x, small_code)?;
        let acc_mem = require_raw_mem(&acc_u32)?;
        let alpha_i32 = (alpha as i64) as i32;
        let alpha_nz = u32::from(alpha != 0.0);

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_add_u32",
            INDEX_ADD_U32_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, src_mem)?;
                ctx.set_arg_mem(k, 2, acc_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, idx_off)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, xdim_u32)?;
                ctx.set_arg_u32(k, 8, idxlen_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_i32(k, 10, alpha_i32)?;
                ctx.set_arg_u32(k, 11, alpha_nz)?;
                ctx.set_arg_i32(k, 12, is_i64)?;
                ctx.set_arg_i32(k, 13, small_code)
            },
        )?;
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop((idx_tmp, src_tmp));

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_add: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        if small_code == 0 {
            Ok((acc_u32, cu_acc, hit_acc))
        } else {
            let (out, cu_n, hit_n) =
                self.narrow_u32_to_small_int_buf(&acc_u32, x.shape.numel(), small_code)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_n, hit_n);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Runs `index_copy(x, dim, index, source)` natively on iGPU for any dtype with atomic OOB checking.
    pub fn run_index_copy(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        source: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_index_source_hp(&x, dim, &index, &source, "index_copy")?;
        let is_i64 = index_is_i64(index.dtype, "index_copy")?;
        let elem_size = x.dtype.byte_size();

        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if x.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_copy")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_copy")?,
            )
        };

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        if idx_len == 0 {
            return Ok((out, cu_mat, hit_mat));
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_copy: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_copy: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, false, "index_copy")?;
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_c, hit_c);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(source)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_copy outer")?;
        let xdim_u32 = to_u32(x_dim, "index_copy x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_copy idx_len")?;
        let inner_u32 = to_u32(inner, "index_copy inner")?;
        let eb_u32 = to_u32(elem_size, "index_copy elem_bytes")?;
        let _ = to_u32(total_work, "index_copy total_work")?;

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_copy_bytes",
            INDEX_COPY_BYTES_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, src_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, idx_off)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, xdim_u32)?;
                ctx.set_arg_u32(k, 8, idxlen_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, eb_u32)?;
                ctx.set_arg_i32(k, 11, is_i64)
            },
        )?;
        drop((idx_tmp, src_tmp));

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_copy: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs `index_fill(x, dim, index, value)` natively on iGPU for all 11 dtypes (including `F64`,
    /// `I64`, `I32`, FP8) preserving full `f64` scalar precision with negative index normalization
    /// and atomic OOB checking.
    pub fn run_index_fill(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(index.dtype, "index_fill")?;
        if index.shape.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_fill: index must be 0-D or 1-D, got {}",
                index.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "index_fill: dimension {dim} out of range for 0-D scalar"
                )));
            }
        } else if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_fill: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if rank == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_fill")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_fill")?,
            )
        };

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        if idx_len == 0 {
            return Ok((out, cu_mat, hit_mat));
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_fill: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_fill: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, true, "index_fill")?;
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_c, hit_c);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_fill outer")?;
        let xdim_u32 = to_u32(x_dim, "index_fill x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_fill idx_len")?;
        let inner_u32 = to_u32(inner, "index_fill inner")?;
        let eb_u32 = to_u32(elem_size, "index_fill elem_bytes")?;
        let raw_bits = encode_scalar_bits_hp(x.dtype, value) as i64;
        let _ = to_u32(total_work, "index_fill total_work")?;

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_fill_bytes",
            INDEX_FILL_BYTES_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, oob_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, xdim_u32)?;
                ctx.set_arg_u32(k, 6, idxlen_u32)?;
                ctx.set_arg_u32(k, 7, inner_u32)?;
                ctx.set_arg_u32(k, 8, eb_u32)?;
                ctx.set_arg_i64(k, 9, raw_bits)?;
                ctx.set_arg_i32(k, 10, is_i64)
            },
        )?;
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_fill: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs native tiled OpenCL FP8 `scaled_mm` (`F8E4M3Fn`/`F8E5M2` with inline decoding,
    /// arbitrary strided `a`/`b` support including column-major `b`, `f32` accumulation,
    /// scalar scales, optional 1D bias, and `F32`/`BF16`/`F16` output).
    #[allow(clippy::too_many_arguments)]
    pub fn run_scaled_mm(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scale_a: f32,
        scale_b: f32,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        // OpenCL iGPU always accumulates dot products in full FP32 precision.
        let _ = use_fast_accum;

        if a.shape.rank() != 2 || b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm requires 2D inputs, got {} and {}",
                a.shape, b.shape
            )));
        }
        let m = a.shape.dims()[0];
        let k_a = a.shape.dims()[1];
        let k_b = b.shape.dims()[0];
        let n = b.shape.dims()[1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm inner dimension mismatch: {} vs {}",
                a.shape, b.shape
            )));
        }
        let k = k_a;

        let a_fp8_kind = fp8_kind_code(a.dtype, "a")?;
        let b_fp8_kind = fp8_kind_code(b.dtype, "b")?;
        let out_dtype_code = float_dtype_code(out_dtype)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, 1, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, 1, b_buf.len())?;

        if let Some(bv) = bias {
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "scaled_mm bias must have shape [{n}], got {}",
                    bv.shape
                )));
            }
            let _ = float_or_fp8_dtype_code(bv.dtype)?;
            let b_bias_buf = require_igpu_buf(&bv)?;
            validate_view_bounds(
                bv.offset,
                bv.shape,
                bv.strides,
                bv.dtype.byte_size(),
                b_bias_buf.len(),
            )?;
        }

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm output numel overflow".into()))?;
        let out_bytes = checked_out_bytes(out_numel, out_dtype.byte_size(), "scaled_mm")?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        // Note: even when `k == 0` and `bias.is_none()`, execute the kernel so
        // `0.0f32 * (scale_a * scale_b)` matches CPU IEEE-754 behavior for NaN/Inf/negative scales.
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        // When K == 0, the tile loop executes 0 times so A/B are never dereferenced.
        let a_mem = if k > 0 {
            require_raw_mem(a_buf)?
        } else {
            out_mem
        };
        let b_mem = if k > 0 {
            require_raw_mem(b_buf)?
        } else {
            out_mem
        };
        let (bias_mem, bias_off, has_bias, bias_dtype_code, bias_tmp) = match bias {
            Some(bv) => {
                let code = float_or_fp8_dtype_code(bv.dtype)?;
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, code, bt)
            }
            None => (out_mem, 0u32, 0u32, 0i32, None),
        };

        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        let tile = self.tile_size_2d();
        let src = scaled_mm_fp8_source(tile);
        let global_n = n
            .div_ceil(tile)
            .checked_mul(tile)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm global_n overflow".into()))?;
        let global_m = m
            .div_ceil(tile)
            .checked_mul(tile)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm global_m overflow".into()))?;
        let global = [global_n, global_m];
        let local = [tile, tile];

        let m_u32 = to_u32(m, "scaled_mm M")?;
        let n_u32 = to_u32(n, "scaled_mm N")?;
        let k_u32 = to_u32(k, "scaled_mm K")?;
        let a_off_u32 = to_u32(a.offset, "scaled_mm a_off")?;
        let sa_r_u32 = to_u32(a_s[0], "scaled_mm sa_r")?;
        let sa_c_u32 = to_u32(a_s[1], "scaled_mm sa_c")?;
        let b_off_u32 = to_u32(b.offset, "scaled_mm b_off")?;
        let sb_r_u32 = to_u32(b_s[0], "scaled_mm sb_r")?;
        let sb_c_u32 = to_u32(b_s[1], "scaled_mm sb_c")?;

        let (cu, hit) =
            self.launch_cached_kernel("scaled_mm_fp8", &src, &global, Some(&local), |ctx, kh| {
                ctx.set_arg_mem(kh, 0, a_mem)?;
                ctx.set_arg_mem(kh, 1, b_mem)?;
                ctx.set_arg_mem(kh, 2, bias_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, m_u32)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, a_off_u32)?;
                ctx.set_arg_u32(kh, 8, sa_r_u32)?;
                ctx.set_arg_u32(kh, 9, sa_c_u32)?;
                ctx.set_arg_u32(kh, 10, b_off_u32)?;
                ctx.set_arg_u32(kh, 11, sb_r_u32)?;
                ctx.set_arg_u32(kh, 12, sb_c_u32)?;
                ctx.set_arg_u32(kh, 13, bias_off)?;
                ctx.set_arg_u32(kh, 14, has_bias)?;
                ctx.set_arg_f32(kh, 15, scale_a)?;
                ctx.set_arg_f32(kh, 16, scale_b)?;
                ctx.set_arg_i32(kh, 17, a_fp8_kind)?;
                ctx.set_arg_i32(kh, 18, b_fp8_kind)?;
                ctx.set_arg_i32(kh, 19, bias_dtype_code)?;
                ctx.set_arg_i32(kh, 20, out_dtype_code)
            })?;
        drop(bias_tmp);
        Ok((out, cu, hit))
    }

    /// Casts any non-`F64` iGPU tensor view across `{F32, F16, BF16, I32, I64, I8, U8, Bool,
    /// F8E4M3Fn, F8E5M2}` natively on device with bit-exact FP8 conversions.
    pub fn run_cast_fp8(
        &self,
        x: TensorView<'_>,
        dst_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if matches!(
            x.dtype,
            DType::I16
                | DType::U16
                | DType::U32
                | DType::U64
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) || matches!(
            dst_dtype,
            DType::I16
                | DType::U16
                | DType::U32
                | DType::U64
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) {
            return self.run_cast(x, dst_dtype);
        }
        let src_code = any_igpu_fp8_dtype_code(x.dtype, "cast_fp8")?;
        let dst_code = any_igpu_fp8_dtype_code(dst_dtype, "cast_fp8")?;
        let numel = x.shape.numel();
        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(
            x.offset,
            x.shape,
            x.strides,
            x.dtype.byte_size(),
            src_buf.len(),
        )?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if x.dtype == dst_dtype {
            return self.materialize_contiguous_required(x);
        }

        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = checked_out_bytes(numel, dst_dtype.byte_size(), "cast_fp8")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_fp8 numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cast_any_fp8",
            CAST_ANY_FP8_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, src_code)?;
                ctx.set_arg_i32(k, 5, dst_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }
}
