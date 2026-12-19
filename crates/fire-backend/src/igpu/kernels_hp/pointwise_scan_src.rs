use crate::igpu::kernels::dtype_conv_header_str;

/// Analytical backward kernel for all 14 Wave 7 unary ops plus `Relu`, `Abs`, `Gelu`,
/// `Acosh`, `Asinh`, and `Atanh` on `F32`, `F16`, `BF16`, and `FP8`. `saved` is always
/// the forward input `x`.
pub(super) const UNARY_BWD_HP_SRC: &str = concat!(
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
pub(super) const BINARY_HP_DENSE_SRC: &str = concat!(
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
pub(super) const BINARY_HP_BCAST_SRC: &str = concat!(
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
pub(super) const BINARY_HP_INT_BCAST_SRC: &str = r#"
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
pub(super) const ATAN2_BWD_SRC: &str = concat!(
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
pub(super) const LERP_TENSOR_DENSE_SRC: &str = concat!(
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
pub(super) const LERP_TENSOR_BCAST_SRC: &str = concat!(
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
pub(super) const NAN_TO_NUM_SRC: &str = concat!(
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
pub(super) const SCAN_FLOAT_SRC: &str = concat!(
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
pub(super) const SCAN_INT_SRC: &str = r#"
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
pub(super) const CUMPROD_BWD_SRC: &str = concat!(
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
pub(super) const ROLL_FLAT_BYTES_SRC: &str = r#"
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
pub(super) const ROLL_AXES_BYTES_SRC: &str = r#"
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
pub(super) const ROLL_AXES_BYTES_ND_SRC: &str = r#"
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
pub(super) const FLIP_BYTES_SRC: &str = r#"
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
pub(super) const FLIP_BYTES_ND_SRC: &str = r#"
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
pub(super) const REPEAT_BYTES_SRC: &str = r#"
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
pub(super) const REPEAT_BYTES_ND_SRC: &str = r#"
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
pub(super) const ONE_HOT_I64_SRC: &str = concat!(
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
pub(super) const CHECK_INDICES_OOB_SRC: &str = concat!(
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
