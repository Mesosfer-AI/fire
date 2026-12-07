#![forbid(unsafe_code)]
//! Wave 12 OpenCL 1.2/3.0 native zero-fallback iGPU C kernels for surface math, reductions,
//! fused ternary arithmetic, cross product, and diagonal fill.
//!
//! Strictly 32-bit `float` and 32/64-bit integer arithmetic only (zero 64-bit floating-point
//! types or extensions), 64-bit `ulong` element indexing, zero recursion, zero VLAs.

use fire_types::{DType, FireError, FireResult};

use crate::igpu::kernels::{dtype_conv_header_str, float_or_fp8_dtype_code};

// ============================================================================
// Native iGPU Dtype Predicates & Unified Scalar Codes
// ============================================================================

/// Returns `true` iff `dtype` is a real floating-point format natively handled on OpenCL iGPU
/// (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`).
#[inline]
pub(crate) fn is_igpu_surface_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

/// Returns `true` iff `dtype` is a signed/unsigned integer format natively handled on OpenCL iGPU
/// (`I64`, `U64`, `I32`, `U32`, `I16`, `U16`, `I8`, `U8`).
#[inline]
pub(crate) fn is_igpu_surface_int(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::I64
            | DType::U64
            | DType::I32
            | DType::U32
            | DType::I16
            | DType::U16
            | DType::I8
            | DType::U8
    )
}

/// Returns `true` iff `dtype` is a real scalar (`F32`/`F16`/`BF16`/`F8*`/all 8 int dtypes/`Bool`)
/// natively handled on OpenCL iGPU.
#[inline]
pub(crate) fn is_igpu_surface_real_scalar(dtype: DType) -> bool {
    is_igpu_surface_float(dtype) || is_igpu_surface_int(dtype) || dtype == DType::Bool
}

/// Returns `true` iff `dtype` is any native OpenCL iGPU dtype including `Complex64`.
#[inline]
pub(crate) fn is_igpu_surface_any(dtype: DType) -> bool {
    is_igpu_surface_real_scalar(dtype) || dtype == DType::Complex64
}

/// Maps any native OpenCL iGPU dtype to its unified kernel code:
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 8=F8E4M3Fn, 9=F8E5M2, 10=Complex64,
/// 11=I16, 12=U16, 13=U32, 14=U64`.
#[inline]
pub(crate) fn surface_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    if is_igpu_surface_float(dtype) {
        return float_or_fp8_dtype_code(dtype);
    }
    match dtype {
        DType::I32 => Ok(3),
        DType::I8 => Ok(4),
        DType::U8 => Ok(5),
        DType::Bool => Ok(6),
        DType::I64 => Ok(7),
        DType::Complex64 => Ok(10),
        DType::I16 => Ok(11),
        DType::U16 => Ok(12),
        DType::U32 => Ok(13),
        DType::U64 => Ok(14),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU surface kernel does not natively support dtype {other}"
        ))),
    }
}

// ============================================================================
// Shared Portable OpenCL C Scalar Load/Store Preamble
// ============================================================================

macro_rules! surface_scalar_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline int surface_is_float_code(int code) {
    return (code == 0 || code == 1 || code == 2 || code == 8 || code == 9) ? 1 : 0;
}

static inline long surface_load_i64(const __global uchar* buf, ulong idx, int code) {
    if (code == 7) {
        return ((const __global long*)buf)[idx];
    } else if (code == 14) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else if (code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (code == 13) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (code == 11) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (code == 12) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (code == 4) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (code == 5) {
        return (long)buf[idx];
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}

static inline void surface_store_i64(__global uchar* buf, ulong idx, int code, long val) {
    if (code == 7) {
        ((__global long*)buf)[idx] = val;
    } else if (code == 14) {
        ((__global ulong*)buf)[idx] = (ulong)val;
    } else if (code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (code == 13) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (code == 11) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (code == 12) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (code == 5) {
        buf[idx] = (uchar)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1u : (uchar)0u;
    }
}
"#
        )
    };
}

// ============================================================================
// 1. Complex Inverse Hyperbolic Ops (`acosh`, `asinh`, `atanh` on Complex64)
// ============================================================================

/// Principal-branch `acosh` (`0u`), `asinh` (`1u`), and `atanh` (`2u`) on interleaved
/// `(re, im)` `float` pairs (`Complex64`) using Kahan's cancellation-free branch-cut formulas.
pub(crate) const SURFACE_COMPLEX_INV_HYPERBOLIC_SRC: &str = r#"
static inline float2 fire_c_sqrt_f32(float a, float b) {
    if (isinf(b)) {
        return (float2)(INFINITY, b);
    }
    if (isinf(a)) {
        if (a < 0.0f) {
            return (float2)(isnan(b) ? NAN : 0.0f, copysign(INFINITY, b));
        } else {
            return (float2)(INFINITY, isnan(b) ? NAN : copysign(0.0f, b));
        }
    }
    if (isnan(a) || isnan(b)) {
        return (float2)(NAN, NAN);
    }
    if (a == 0.0f && b == 0.0f) {
        return (float2)(0.0f, copysign(0.0f, b));
    }
    float ax = fabs(a);
    float ay = fabs(b);
    float r = hypot(ax, ay);
    float scale_out = 1.0f;
    if (r > 0.0f && r < 1.0e-30f) {
        a *= 16777216.0f;
        b *= 16777216.0f;
        ax = fabs(a);
        ay = fabs(b);
        r = hypot(ax, ay);
        scale_out = 0.000244140625f;
    }
    float t = sqrt(0.5f * r + 0.5f * ax);
    if (a >= 0.0f) {
        float im = (t == 0.0f) ? copysign(0.0f, b) : (b / (2.0f * t));
        return (float2)(t * scale_out, im * scale_out);
    } else {
        float re = (t == 0.0f) ? 0.0f : (ay / (2.0f * t));
        return (float2)(re * scale_out, copysign(t * scale_out, b));
    }
}

static inline float2 fire_cacosh_f32(float x, float y) {
    const float LN2 = 0.6931471805599453f;
    if (isinf(x) || isinf(y)) {
        float im = (isnan(x) || isnan(y)) ? NAN : atan2(y, x);
        return (float2)(INFINITY, im);
    }
    if (isnan(x) || isnan(y)) {
        return (float2)(NAN, NAN);
    }
    float ax = fabs(x);
    float ay = fabs(y);
    float mx = fmax(ax, ay);
    if (mx >= 1.0e6f) {
        float mn = fmin(ax, ay);
        float ratio = mn / mx;
        float re = log(mx) + 0.5f * log1p(ratio * ratio) + LN2;
        float im = atan2(y, x);
        return (float2)(re, im);
    }
    float2 s1 = fire_c_sqrt_f32(x - 1.0f, y);
    float2 s2 = fire_c_sqrt_f32(x + 1.0f, y);
    float u = asinh(s1.x * s2.x + s1.y * s2.y);
    float v = 2.0f * atan2(s1.y, s2.x);
    return (float2)(u, v);
}

static inline float2 fire_casinh_f32(float x, float y) {
    const float LN2 = 0.6931471805599453f;
    if (isinf(x) || isinf(y)) {
        float re = isinf(x) ? x : (isnan(x) ? INFINITY : copysign(INFINITY, x));
        float im = (isnan(x) || isnan(y)) ? NAN : copysign(atan2(fabs(y), fabs(x)), y);
        return (float2)(re, im);
    }
    if (isnan(x) || isnan(y)) {
        if (isnan(x) && y == 0.0f) {
            return (float2)(NAN, y);
        }
        return (float2)(NAN, NAN);
    }
    float a = fabs(x);
    float b = fabs(y);
    float mx = fmax(a, b);
    if (mx >= 1.0e6f) {
        float mn = fmin(a, b);
        float ratio = mn / mx;
        float u = log(mx) + 0.5f * log1p(ratio * ratio) + LN2;
        float v = atan2(b, a);
        return (float2)(copysign(u, x), copysign(v, y));
    }
    float2 p1 = fire_c_sqrt_f32(1.0f - b, a);
    float2 p2 = fire_c_sqrt_f32(1.0f + b, a);
    float u = asinh(p1.y * p2.x + p1.x * p2.y);
    float v = atan2(b, p1.x * p2.x + p1.y * p2.y);
    return (float2)(copysign(u, x), copysign(v, y));
}

static inline float2 fire_catanh_f32(float x, float y) {
    const float HALF_PI = 1.5707963267948966f;
    if (isnan(x)) {
        if (isinf(y)) {
            return (float2)(copysign(0.0f, x), copysign(HALF_PI, y));
        }
        return (float2)(NAN, NAN);
    }
    if (isnan(y)) {
        if (isinf(x)) {
            return (float2)(copysign(0.0f, x), NAN);
        }
        if (x == 0.0f) {
            return (float2)(x, NAN);
        }
        return (float2)(NAN, NAN);
    }
    float a = fabs(x);
    float b = fabs(y);
    if (isinf(a) || isinf(b)) {
        return (float2)(copysign(0.0f, x), copysign(HALF_PI, y));
    }
    float mx = fmax(a, b);
    if (mx >= 1.0e6f) {
        float ar = a / mx;
        float br = b / mx;
        float denom_r = ar * ar + br * br;
        float u = (ar / denom_r) / mx;
        float inv_mx = 1.0f / mx;
        float v = 0.5f * atan2(2.0f * br * inv_mx, inv_mx * inv_mx - denom_r);
        return (float2)(copysign(u, x), copysign(v, y));
    }
    if (a == 1.0f) {
        if (b == 0.0f) {
            return (float2)(copysign(INFINITY, x), copysign(0.0f, y));
        }
        float u = 0.5f * (log(hypot(2.0f, b)) - log(b));
        float v = 0.5f * atan2(2.0f * b, -(b * b));
        return (float2)(copysign(u, x), copysign(v, y));
    }
    float om = 1.0f - a;
    float denom = om * om + b * b;
    float u = (denom == 0.0f) ? INFINITY : (0.25f * log1p((4.0f * a) / denom));
    float v = 0.5f * atan2(2.0f * b, om * (1.0f + a) - b * b);
    return (float2)(copysign(u, x), copysign(v, y));
}

__kernel void surface_complex_inv_hyperbolic_c64(
    const __global float* x,
    __global float* out,
    const uint x_off,
    const uint numel,
    const uint op_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong src = 2ul * ((ulong)x_off + gid);
    float re = x[src];
    float im = x[src + 1ul];
    float2 res;
    if (op_code == 0u) {
        res = fire_cacosh_f32(re, im);
    } else if (op_code == 1u) {
        res = fire_casinh_f32(re, im);
    } else {
        res = fire_catanh_f32(re, im);
    }
    ulong dst = 2ul * gid;
    out[dst] = res.x;
    out[dst + 1ul] = res.y;
}
"#;

// ============================================================================
// 2. LogSumExp & Scalar Fill Helpers
// ============================================================================

/// Numerically stable `-inf`-safe, NaN-propagating `logsumexp` plus empty-axis fill kernels.
pub(crate) const SURFACE_LOGSUMEXP_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_logsumexp_f32(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float max_val = -INFINITY;
    int has_nan = 0;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(v)) {
            has_nan = 1;
            break;
        }
        if (v > max_val) {
            max_val = v;
        }
    }

    float res;
    if (has_nan != 0) {
        res = NAN;
    } else if (isinf(max_val)) {
        res = max_val;
    } else {
        float sum_exp = 0.0f;
        for (uint k = 0u; k < axis_len; ++k) {
            ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
            float v = load_elem(x, pos, dtype_code);
            sum_exp += exp(v - max_val);
        }
        res = max_val + log(sum_exp);
    }
    store_elem(out, sid, dtype_code, res);
}

__kernel void surface_fill_f32(
    __global uchar* out,
    const uint numel,
    const float val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    store_elem(out, gid, dtype_code, val);
}

__kernel void surface_fill_i64(
    __global uchar* out,
    const uint numel,
    const long val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    surface_store_i64(out, gid, dtype_code, val);
}
"#
);

// ============================================================================
// 3. Amax / Amin Forward & Tie-Splitting Backward
// ============================================================================

/// NaN-propagating float/FP8 and exact int/bool `amax`/`amin` plus tie-splitting backward.
pub(crate) const SURFACE_AMAX_AMIN_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_amax_amin_f32(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_max,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong pos0 = (ulong)x_off + (o * (ulong)axis_len) * (ulong)inner + i;
    float acc = load_elem(x, pos0, dtype_code);
    for (uint k = 1u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(acc) || isnan(v)) {
            acc = NAN;
        } else if (is_max != 0u) {
            if (v > acc || (v == 0.0f && acc == 0.0f && signbit(acc) != 0 && signbit(v) == 0)) {
                acc = v;
            }
        } else {
            if (v < acc || (v == 0.0f && acc == 0.0f && signbit(acc) == 0 && signbit(v) != 0)) {
                acc = v;
            }
        }
    }
    store_elem(out, sid, dtype_code, acc);
}

__kernel void surface_amax_amin_i64(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_max,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong pos0 = (ulong)x_off + (o * (ulong)axis_len) * (ulong)inner + i;
    long acc = surface_load_i64(x, pos0, dtype_code);
    int is_u64 = (dtype_code == 14) ? 1 : 0;
    for (uint k = 1u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        long v = surface_load_i64(x, pos, dtype_code);
        if (is_u64 != 0) {
            if (is_max != 0u) {
                if ((ulong)v > (ulong)acc) acc = v;
            } else {
                if ((ulong)v < (ulong)acc) acc = v;
            }
        } else if (is_max != 0u) {
            if (v > acc) acc = v;
        } else {
            if (v < acc) acc = v;
        }
    }
    surface_store_i64(out, sid, dtype_code, acc);
}

__kernel void surface_amax_amin_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* x,
    const __global uchar* y,
    __global uchar* out,
    const uint g_off,
    const uint x_off,
    const uint y_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float gv = load_elem(grad_out, (ulong)g_off + sid, dtype_code);
    float yv = load_elem(y, (ulong)y_off + sid, dtype_code);
    const float nan_f32 = as_float(0x7FC00000u);

    uint tie_count = 0u;
    if (!isnan(yv)) {
        for (uint k = 0u; k < axis_len; ++k) {
            ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
            float xv = load_elem(x, pos, dtype_code);
            if (xv == yv) {
                tie_count += 1u;
            }
        }
    }

    if (isnan(yv) || tie_count == 0u) {
        for (uint k = 0u; k < axis_len; ++k) {
            ulong dst = (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
            store_elem(out, dst, dtype_code, nan_f32);
        }
        return;
    }

    float share = gv / (float)tie_count;
    float non_tie = 0.0f * share;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        ulong dst = (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float xv = load_elem(x, pos, dtype_code);
        store_elem(out, dst, dtype_code, (xv == yv) ? share : non_tie);
    }
}
"#
);

// ============================================================================
// 4. Prod Forward & Zero-Safe Backward
// ============================================================================

/// Float/FP8 and int/bool `prod` reduction plus O(K) zero-safe `prod_backward`.
pub(crate) const SURFACE_PROD_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_prod_f32(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float acc = 1.0f;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        acc *= load_elem(x, pos, dtype_code);
    }
    store_elem(out, sid, dtype_code, acc);
}

__kernel void surface_prod_i64(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    long acc = 1L;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        acc = (long)((ulong)acc * (ulong)surface_load_i64(x, pos, dtype_code));
    }
    surface_store_i64(out, sid, dtype_code, acc);
}

__kernel void surface_prod_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* x,
    __global uchar* out,
    __global float* prefix_buf,
    const uint g_off,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float gv = load_elem(grad_out, (ulong)g_off + sid, dtype_code);

    float pref = 1.0f;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong dst = (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        prefix_buf[dst] = pref;
        float xv = load_elem(x, (ulong)x_off + dst, dtype_code);
        pref *= xv;
    }

    float suffix = 1.0f;
    for (uint step = 0u; step < axis_len; ++step) {
        uint k = (axis_len - 1u) - step;
        ulong dst = (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        store_elem(out, dst, dtype_code, gv * (prefix_buf[dst] * suffix));
        float xv = load_elem(x, (ulong)x_off + dst, dtype_code);
        suffix *= xv;
    }
}
"#
);

// ============================================================================
// 5. Count Nonzero (Axis & Global Reductions Outputting I64)
// ============================================================================

/// Counts nonzero elements across all native iGPU dtypes (including `Complex64`), writing `I64`.
pub(crate) const SURFACE_COUNT_NONZERO_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
static inline ulong surface_is_nonzero(const __global uchar* x, ulong idx, int dtype_code) {
    if (dtype_code == 10) {
        const __global float* xf = (const __global float*)x;
        ulong p = 2ul * idx;
        return (xf[p] != 0.0f || xf[p + 1ul] != 0.0f) ? 1ul : 0ul;
    } else if (surface_is_float_code(dtype_code) != 0) {
        return (load_elem(x, idx, dtype_code) != 0.0f) ? 1ul : 0ul;
    } else {
        return (surface_load_i64(x, idx, dtype_code) != 0L) ? 1ul : 0ul;
    }
}

__kernel void surface_count_nonzero_axis(
    const __global uchar* x,
    __global long* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong cnt = 0ul;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        cnt += surface_is_nonzero(x, pos, dtype_code);
    }
    out[sid] = (long)cnt;
}

__kernel void surface_count_nonzero_all(
    const __global uchar* x,
    __global long* out,
    const uint x_off,
    const uint numel,
    const int dtype_code
) {
    __local ulong sdata[64];
    uint lid = (uint)get_local_id(0);
    uint lsize = (uint)get_local_size(0);
    ulong cnt = 0ul;
    for (ulong idx = (ulong)lid; idx < (ulong)numel; idx += (ulong)lsize) {
        cnt += surface_is_nonzero(x, (ulong)x_off + idx, dtype_code);
    }
    sdata[lid] = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = lsize >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sdata[lid] += sdata[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        out[0] = (long)sdata[0];
    }
}
"#
);

// ============================================================================
// 6. Addcmul / Addcdiv (Float/FP8, Int, Complex64)
// ============================================================================

/// Fused ternary `input + value * (t1 * t2)` (`addcmul`) and `input + value * (t1 / t2)` (`addcdiv`).
pub(crate) const SURFACE_ADDCMUL_ADDCDIV_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_addcmul_addcdiv_f32(
    const __global uchar* input,
    const __global uchar* t1,
    const __global uchar* t2,
    __global uchar* out,
    const uint in_off,
    const uint t1_off,
    const uint t2_off,
    const uint numel,
    const float value,
    const uint is_div,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float iv = load_elem(input, (ulong)in_off + gid, dtype_code);
    float a = load_elem(t1, (ulong)t1_off + gid, dtype_code);
    float b = load_elem(t2, (ulong)t2_off + gid, dtype_code);
    float term = (is_div != 0u) ? (a / b) : (a * b);
    store_elem(out, gid, dtype_code, iv + value * term);
}

__kernel void surface_addcmul_i64(
    const __global uchar* input,
    const __global uchar* t1,
    const __global uchar* t2,
    __global uchar* out,
    const uint in_off,
    const uint t1_off,
    const uint t2_off,
    const uint numel,
    const long value,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long iv = surface_load_i64(input, (ulong)in_off + gid, dtype_code);
    long a = surface_load_i64(t1, (ulong)t1_off + gid, dtype_code);
    long b = surface_load_i64(t2, (ulong)t2_off + gid, dtype_code);
    ulong prod = (ulong)a * (ulong)b;
    ulong scaled = (ulong)value * prod;
    long res = (long)((ulong)iv + scaled);
    surface_store_i64(out, gid, dtype_code, res);
}

__kernel void surface_addcmul_addcdiv_c64(
    const __global float* input,
    const __global float* t1,
    const __global float* t2,
    __global float* out,
    const uint in_off,
    const uint t1_off,
    const uint t2_off,
    const uint numel,
    const float value,
    const uint is_div
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong pi = 2ul * ((ulong)in_off + gid);
    ulong p1 = 2ul * ((ulong)t1_off + gid);
    ulong p2 = 2ul * ((ulong)t2_off + gid);
    float ir = input[pi];
    float ii = input[pi + 1ul];
    float a1 = t1[p1];
    float b1 = t1[p1 + 1ul];
    float a2 = t2[p2];
    float b2 = t2[p2 + 1ul];

    float tr, ti;
    if (is_div == 0u) {
        tr = a1 * a2 - b1 * b2;
        ti = a1 * b2 + b1 * a2;
    } else {
        if ((isinf(a2) || isinf(b2)) && isfinite(a1) && isfinite(b1)) {
            float c = isinf(a2) ? copysign(1.0f, a2) : 0.0f;
            float d = isinf(b2) ? copysign(1.0f, b2) : 0.0f;
            tr = 0.0f * (a1 * c + b1 * d);
            ti = 0.0f * (b1 * c - a1 * d);
        } else if (fabs(a2) >= fabs(b2)) {
            if (a2 == 0.0f) {
                tr = a1 / 0.0f;
                ti = b1 / 0.0f;
            } else {
                float r = b2 / a2;
                float d = a2 + b2 * r;
                tr = (a1 + b1 * r) / d;
                ti = (b1 - a1 * r) / d;
            }
        } else {
            float r = a2 / b2;
            float d = b2 + a2 * r;
            tr = (a1 * r + b1) / d;
            ti = (b1 * r - a1) / d;
        }
    }
    ulong dst = 2ul * gid;
    out[dst] = ir + value * tr;
    out[dst + 1ul] = ii + value * ti;
}
"#
);

// ============================================================================
// 7. 3D Cross Product (Float/FP8, Int, Complex64)
// ============================================================================

/// Cross product along an arbitrary size-3 dimension for float/FP8, integer, and `Complex64`.
pub(crate) const SURFACE_CROSS_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_cross_f32(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint outer,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong base = (o * 3ul) * (ulong)inner + i;
    ulong p0 = base;
    ulong p1 = base + (ulong)inner;
    ulong p2 = base + 2ul * (ulong)inner;

    float a0 = load_elem(a, (ulong)a_off + p0, dtype_code);
    float a1 = load_elem(a, (ulong)a_off + p1, dtype_code);
    float a2 = load_elem(a, (ulong)a_off + p2, dtype_code);
    float b0 = load_elem(b, (ulong)b_off + p0, dtype_code);
    float b1 = load_elem(b, (ulong)b_off + p1, dtype_code);
    float b2 = load_elem(b, (ulong)b_off + p2, dtype_code);

    store_elem(out, p0, dtype_code, a1 * b2 - a2 * b1);
    store_elem(out, p1, dtype_code, a2 * b0 - a0 * b2);
    store_elem(out, p2, dtype_code, a0 * b1 - a1 * b0);
}

__kernel void surface_cross_i64(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint outer,
    const uint inner,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong base = (o * 3ul) * (ulong)inner + i;
    ulong p0 = base;
    ulong p1 = base + (ulong)inner;
    ulong p2 = base + 2ul * (ulong)inner;

    ulong a0 = (ulong)surface_load_i64(a, (ulong)a_off + p0, dtype_code);
    ulong a1 = (ulong)surface_load_i64(a, (ulong)a_off + p1, dtype_code);
    ulong a2 = (ulong)surface_load_i64(a, (ulong)a_off + p2, dtype_code);
    ulong b0 = (ulong)surface_load_i64(b, (ulong)b_off + p0, dtype_code);
    ulong b1 = (ulong)surface_load_i64(b, (ulong)b_off + p1, dtype_code);
    ulong b2 = (ulong)surface_load_i64(b, (ulong)b_off + p2, dtype_code);

    surface_store_i64(out, p0, dtype_code, (long)(a1 * b2 - a2 * b1));
    surface_store_i64(out, p1, dtype_code, (long)(a2 * b0 - a0 * b2));
    surface_store_i64(out, p2, dtype_code, (long)(a0 * b1 - a1 * b0));
}

__kernel void surface_cross_c64(
    const __global float* a,
    const __global float* b,
    __global float* out,
    const uint a_off,
    const uint b_off,
    const uint outer,
    const uint inner
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    ulong base = (o * 3ul) * (ulong)inner + i;
    ulong p0 = base;
    ulong p1 = base + (ulong)inner;
    ulong p2 = base + 2ul * (ulong)inner;

    ulong fa0 = 2ul * ((ulong)a_off + p0);
    ulong fa1 = 2ul * ((ulong)a_off + p1);
    ulong fa2 = 2ul * ((ulong)a_off + p2);
    ulong fb0 = 2ul * ((ulong)b_off + p0);
    ulong fb1 = 2ul * ((ulong)b_off + p1);
    ulong fb2 = 2ul * ((ulong)b_off + p2);

    float a0r = a[fa0], a0i = a[fa0 + 1ul];
    float a1r = a[fa1], a1i = a[fa1 + 1ul];
    float a2r = a[fa2], a2i = a[fa2 + 1ul];
    float b0r = b[fb0], b0i = b[fb0 + 1ul];
    float b1r = b[fb1], b1i = b[fb1 + 1ul];
    float b2r = b[fb2], b2i = b[fb2 + 1ul];

    float c0r = (a1r * b2r - a1i * b2i) - (a2r * b1r - a2i * b1i);
    float c0i = (a1r * b2i + a1i * b2r) - (a2r * b1i + a2i * b1r);
    float c1r = (a2r * b0r - a2i * b0i) - (a0r * b2r - a0i * b2i);
    float c1i = (a2r * b0i + a2i * b0r) - (a0r * b2i + a0i * b2r);
    float c2r = (a0r * b1r - a0i * b1i) - (a1r * b0r - a1i * b0i);
    float c2i = (a0r * b1i + a0i * b1r) - (a1r * b0i + a1i * b0r);

    ulong d0 = 2ul * p0;
    ulong d1 = 2ul * p1;
    ulong d2 = 2ul * p2;
    out[d0] = c0r;
    out[d0 + 1ul] = c0i;
    out[d1] = c1r;
    out[d1 + 1ul] = c1i;
    out[d2] = c2r;
    out[d2 + 1ul] = c2i;
}
"#
);

// ============================================================================
// 8. Fill Diagonal (All Native iGPU Dtypes Including Complex64)
// ============================================================================

/// Overwrites diagonal entries `idx = k * diag_stride` in-place on a contiguous iGPU buffer.
pub(crate) const SURFACE_FILL_DIAGONAL_SRC: &str = concat!(
    surface_scalar_header_str!(),
    r#"
__kernel void surface_fill_diagonal_any(
    __global uchar* out,
    const uint n_diag,
    const long diag_stride,
    const float val_f32,
    const long val_i64,
    const int dtype_code
) {
    ulong k = (ulong)get_global_id(0);
    if (k >= (ulong)n_diag) return;
    ulong idx = k * (ulong)diag_stride;
    if (dtype_code == 10) {
        __global float* of = (__global float*)out;
        ulong p = 2ul * idx;
        of[p] = val_f32;
        of[p + 1ul] = 0.0f;
    } else if (surface_is_float_code(dtype_code) != 0) {
        store_elem(out, idx, dtype_code, val_f32);
    } else {
        surface_store_i64(out, idx, dtype_code, val_i64);
    }
}
"#
);
