//! Wave 11 OpenCL 1.2/3.0 native zero-fallback iGPU kernel sources and opcode helpers for
//! predicates, logical XOR, `isclose`, order statistics (`median`/`nanmedian`/`kthvalue`/`mode`/
//! `quantile`/`nanquantile`), NaN reductions (`nansum`/`nanmean`), `scatter_reduce` (fwd+bwd),
//! `segment_reduce` (fwd+bwd), and special math tails (Bessel I0/I1/K0/K1/K0e/K1e, spherical j0,
//! Airy Ai, Chebyshev V/W and shifted T/U/V/W).
//!
//! All kernels target strict portable OpenCL C 1.2/3.0 (strictly `float` compute with zero
//! `double`/`cl_khr_fp64` and zero `cl_khr_fp16`), use 64-bit `ulong` element indexing, and
//! avoid recursion or variable-length arrays.

use fire_types::{DType, FireError, FireResult};

use crate::dispatch_dropin::{
    DropinChebKind, DropinPredOp, DropinSpecialUnaryOp, QuantileInterp, ScatterReduceMode,
    SegmentReduceMode,
};
use crate::igpu::kernels::dtype_conv_header_str;

// ============================================================================
// Unified Scalar Dtype & Opcode Encodings
// ============================================================================

/// Returns `true` iff `dtype` is a float format natively handled by Wave 11 OpenCL kernels
/// (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`).
#[inline]
pub(crate) fn is_igpu_dropin_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

/// Returns `true` iff `dtype` is any float/integer/bool scalar format natively handled by Wave 11
/// OpenCL kernels (`F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`/`I8`/`U8`/`I32`/`I64`/`Bool`).
#[inline]
pub(crate) fn is_igpu_dropin_scalar(dtype: DType) -> bool {
    is_igpu_dropin_float(dtype)
        || matches!(
            dtype,
            DType::I8 | DType::U8 | DType::I32 | DType::I64 | DType::Bool
        )
}

/// Maps a native iGPU scalar dtype to its unified OpenCL code:
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 8=F8E4M3Fn, 9=F8E5M2`.
#[inline]
pub(crate) fn dropin_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I8 => Ok(4),
        DType::U8 => Ok(5),
        DType::Bool => Ok(6),
        DType::I64 => Ok(7),
        DType::F8E4M3Fn => Ok(8),
        DType::F8E5M2 => Ok(9),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU drop-in kernel does not natively support dtype {other}"
        ))),
    }
}

/// Maps a native iGPU `isclose` scalar dtype to its OpenCL code, extending
/// `dropin_scalar_dtype_code` with `10=U64` for exact 64-bit unsigned integer comparison.
#[inline]
pub(crate) fn isclose_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    if dtype == DType::U64 {
        Ok(10)
    } else {
        dropin_scalar_dtype_code(dtype)
    }
}

#[inline]
pub(crate) const fn dropin_pred_code(op: DropinPredOp) -> u32 {
    match op {
        DropinPredOp::IsFinite => 0,
        DropinPredOp::IsPosInf => 1,
        DropinPredOp::IsNegInf => 2,
        DropinPredOp::SignBit => 3,
    }
}

#[inline]
pub(crate) const fn quantile_interp_code(interp: QuantileInterp) -> u32 {
    match interp {
        QuantileInterp::Linear => 0,
        QuantileInterp::Lower => 1,
        QuantileInterp::Higher => 2,
        QuantileInterp::Midpoint => 3,
        QuantileInterp::Nearest => 4,
    }
}

#[inline]
pub(crate) const fn scatter_reduce_mode_code(mode: ScatterReduceMode) -> u32 {
    match mode {
        ScatterReduceMode::Sum => 0,
        ScatterReduceMode::Prod => 1,
        ScatterReduceMode::Mean => 2,
        ScatterReduceMode::Amax => 3,
        ScatterReduceMode::Amin => 4,
    }
}

#[inline]
pub(crate) const fn segment_reduce_mode_code(mode: SegmentReduceMode) -> u32 {
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Prod => 1,
        SegmentReduceMode::Mean => 2,
        SegmentReduceMode::Max => 3,
        SegmentReduceMode::Min => 4,
    }
}

#[inline]
pub(crate) const fn dropin_special_unary_code(op: DropinSpecialUnaryOp) -> u32 {
    match op {
        DropinSpecialUnaryOp::ModifiedBesselI0 => 0,
        DropinSpecialUnaryOp::ModifiedBesselI1 => 1,
        DropinSpecialUnaryOp::ModifiedBesselK0 => 2,
        DropinSpecialUnaryOp::ModifiedBesselK1 => 3,
        DropinSpecialUnaryOp::ScaledModifiedBesselK0 => 4,
        DropinSpecialUnaryOp::ScaledModifiedBesselK1 => 5,
        DropinSpecialUnaryOp::SphericalBesselJ0 => 6,
        DropinSpecialUnaryOp::AiryAi => 7,
        DropinSpecialUnaryOp::AiryAiPrime => 8,
    }
}

#[inline]
pub(crate) const fn dropin_cheb_kind_code(kind: DropinChebKind) -> u32 {
    match kind {
        DropinChebKind::V => 0,
        DropinChebKind::W => 1,
        DropinChebKind::ShiftedT => 2,
        DropinChebKind::ShiftedU => 3,
        DropinChebKind::ShiftedV => 4,
        DropinChebKind::ShiftedW => 5,
    }
}

// ============================================================================
// Shared Portable OpenCL C Scalar Preamble
// ============================================================================

macro_rules! dropin_scalar_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline int dropin_is_float_code(int code) {
    return (code <= 2 || code == 8 || code == 9) ? 1 : 0;
}

static inline long dropin_load_i64(const __global uchar* buf, ulong idx, int code) {
    if (code == 7) {
        return ((const __global long*)buf)[idx];
    } else if (code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (code == 4) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (code == 5) {
        return (long)buf[idx];
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}

static inline void dropin_store_i64(__global uchar* buf, ulong idx, int code, long val) {
    if (code == 7) {
        ((__global long*)buf)[idx] = val;
    } else if (code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (code == 5) {
        buf[idx] = (uchar)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1u : (uchar)0u;
    }
}

static inline float dropin_load_any_f32(const __global uchar* buf, ulong idx, int code) {
    if (dropin_is_float_code(code) != 0) {
        return load_elem(buf, idx, code);
    }
    if (code == 10) {
        return (float)(((const __global ulong*)buf)[idx]);
    }
    return (float)dropin_load_i64(buf, idx, code);
}

static inline void dropin_store_any_f32(__global uchar* buf, ulong idx, int code, float val) {
    if (dropin_is_float_code(code) != 0) {
        store_elem(buf, idx, code, val);
    } else {
        dropin_store_i64(buf, idx, code, (long)val);
    }
}

static inline float dropin_quantize_float(float v, int code) {
    if (code == 1) {
        return fire_f16_to_f32(fire_f32_to_f16(v));
    } else if (code == 2) {
        return fire_bf16_to_f32(fire_f32_to_bf16(v));
    } else if (code == 8) {
        return f8e4m3fn_to_f32(f32_to_f8e4m3fn(v));
    } else if (code == 9) {
        return f8e5m2_to_f32(f32_to_f8e5m2(v));
    }
    return v;
}
"#
        )
    };
}

// ============================================================================
// 1. Predicates: `isfinite`, `isposinf`, `isneginf`, `signbit`
// ============================================================================

pub(crate) const DROPIN_PRED_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void dropin_pred_any(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong idx = (ulong)x_off + gid;
    uchar res = (uchar)0u;
    if (dropin_is_float_code(dtype_code) != 0) {
        float v = load_elem(x, idx, dtype_code);
        if (op_code == 0u) {
            res = isfinite(v) ? (uchar)1u : (uchar)0u;
        } else if (op_code == 1u) {
            res = (isinf(v) && v > 0.0f) ? (uchar)1u : (uchar)0u;
        } else if (op_code == 2u) {
            res = (isinf(v) && v < 0.0f) ? (uchar)1u : (uchar)0u;
        } else {
            res = ((as_uint(v) & 0x80000000u) != 0u) ? (uchar)1u : (uchar)0u;
        }
    } else {
        if (op_code == 0u) {
            res = (uchar)1u;
        } else if (op_code == 3u) {
            if (dtype_code == 5 || dtype_code == 6) {
                res = (uchar)0u;
            } else {
                long iv = dropin_load_i64(x, idx, dtype_code);
                res = (iv < 0L) ? (uchar)1u : (uchar)0u;
            }
        } else {
            res = (uchar)0u;
        }
    }
    out[gid] = res;
}
"#
);

// ============================================================================
// 2. Broadcasted Logical XOR
// ============================================================================

pub(crate) const LOGICAL_XOR_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline uint dropin_truthy(const __global uchar* buf, ulong idx, int code) {
    if (dropin_is_float_code(code) != 0) {
        return (load_elem(buf, idx, code) != 0.0f) ? 1u : 0u;
    }
    return (dropin_load_i64(buf, idx, code) != 0L) ? 1u : 0u;
}

__kernel void logical_xor_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const int a_code,
    const int b_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint ta = dropin_truthy(a, (ulong)a_off + gid, a_code);
    uint tb = dropin_truthy(b, (ulong)b_off + gid, b_code);
    out[gid] = (uchar)(ta ^ tb);
}

__kernel void logical_xor_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const int a_code,
    const int b_code,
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
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ia += c * (ulong)a_s[d];
        ib += c * (ulong)b_s[d];
    }
    uint ta = dropin_truthy(a, ia, a_code);
    uint tb = dropin_truthy(b, ib, b_code);
    out[gid] = (uchar)(ta ^ tb);
}
"#
);

// ============================================================================
// 3. Broadcasted `isclose`
// ============================================================================

pub(crate) const ISCLOSE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline float2 dropin_two_sum(float a, float b) {
    float s = a + b;
    if (isinf(s) || isnan(s)) return (float2)(s, 0.0f);
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return (float2)(s, e);
}

static inline float2 dropin_dd_add(float2 acc, float x) {
    float2 se = dropin_two_sum(acc.x, x);
    if (isinf(se.x) || isnan(se.x)) return (float2)(se.x, 0.0f);
    return dropin_two_sum(se.x, acc.y + se.y);
}

static inline uchar dropin_eval_isclose(
    const __global uchar* a,
    ulong ia,
    int a_code,
    const __global uchar* b,
    ulong ib,
    int b_code,
    float rtol,
    float atol,
    uint equal_nan
) {
    if (dropin_is_float_code(a_code) == 0 && dropin_is_float_code(b_code) == 0) {
        uint diff_hi = 0u;
        ulong diff_lo = 0UL;
        ulong abs_b = 0UL;
        if (a_code == 10 && b_code == 10) {
            ulong au = ((const __global ulong*)a)[ia];
            ulong bu = ((const __global ulong*)b)[ib];
            if (au == bu) return (uchar)1u;
            diff_lo = (au >= bu) ? (au - bu) : (bu - au);
            abs_b = bu;
        } else if (a_code == 10) {
            ulong au = ((const __global ulong*)a)[ia];
            long bi = dropin_load_i64(b, ib, b_code);
            if (bi >= 0L) {
                ulong bu = (ulong)bi;
                if (au == bu) return (uchar)1u;
                diff_lo = (au >= bu) ? (au - bu) : (bu - au);
                abs_b = bu;
            } else {
                ulong bu_abs = 0UL - (ulong)bi;
                diff_lo = au + bu_abs;
                diff_hi = (diff_lo < au) ? 1u : 0u;
                abs_b = bu_abs;
            }
        } else if (b_code == 10) {
            long ai = dropin_load_i64(a, ia, a_code);
            ulong bu = ((const __global ulong*)b)[ib];
            abs_b = bu;
            if (ai >= 0L) {
                ulong au = (ulong)ai;
                if (au == bu) return (uchar)1u;
                diff_lo = (au >= bu) ? (au - bu) : (bu - au);
            } else {
                ulong au_abs = 0UL - (ulong)ai;
                diff_lo = bu + au_abs;
                diff_hi = (diff_lo < bu) ? 1u : 0u;
            }
        } else {
            long ai = dropin_load_i64(a, ia, a_code);
            long bi = dropin_load_i64(b, ib, b_code);
            if (ai == bi) return (uchar)1u;
            diff_lo = (ai >= bi) ? ((ulong)ai - (ulong)bi) : ((ulong)bi - (ulong)ai);
            abs_b = (bi >= 0L) ? (ulong)bi : (0UL - (ulong)bi);
        }
        if (isinf(rtol)) {
            return (abs_b > 0UL) ? (uchar)1u : (uchar)0u;
        }
        if (rtol == 0.0f || abs_b == 0UL) {
            if (isinf(atol) || atol >= 36893488147419103232.0f) return (uchar)1u;
            if (diff_hi == 0u) {
                if (atol >= 18446744073709551616.0f) return (uchar)1u;
                return (diff_lo <= (ulong)floor(atol)) ? (uchar)1u : (uchar)0u;
            }
            if (atol < 18446744073709551616.0f) return (uchar)0u;
            ulong rem_atol = (ulong)(atol - 18446744073709551616.0f);
            return (diff_lo <= rem_atol) ? (uchar)1u : (uchar)0u;
        }
        ulong b_lo = abs_b & 0x3FFFFFUL;
        ulong b_mid = (abs_b >> 22) & 0x3FFFFFUL;
        ulong b_hi = abs_b >> 44;
        float p_hi = rtol * ((float)b_hi * 17592186044416.0f);
        float p_mid = rtol * ((float)b_mid * 4194304.0f);
        float p_lo = rtol * (float)b_lo;
        float2 acc = dropin_two_sum(p_hi, p_mid);
        acc = dropin_dd_add(acc, p_lo);
        acc = dropin_dd_add(acc, atol);
        if (isnan(acc.x)) return (uchar)0u;
        if (isinf(acc.x) || acc.x >= 36893488147419103232.0f) return (uchar)1u;
        uint bound_hi = 0u;
        ulong bound_lo = 0UL;
        float frac_x = 0.0f;
        if (acc.x >= 18446744073709551616.0f) {
            bound_hi = 1u;
            bound_lo = (ulong)(acc.x - 18446744073709551616.0f);
        } else {
            float f_hi = floor(acc.x);
            bound_lo = (ulong)f_hi;
            frac_x = acc.x - f_hi;
        }
        float rem = frac_x + acc.y;
        float f_rem = floor(rem);
        if (f_rem >= 0.0f) {
            if (isinf(f_rem) || f_rem >= 18446744073709551616.0f) return (uchar)1u;
            ulong add_u = (ulong)f_rem;
            ulong new_lo = bound_lo + add_u;
            if (new_lo < bound_lo) {
                bound_hi += 1u;
            }
            bound_lo = new_lo;
        } else {
            float sub_f = -f_rem;
            if (isinf(sub_f) || sub_f >= 18446744073709551616.0f) return (uchar)0u;
            ulong sub_u = (ulong)sub_f;
            if (sub_u <= bound_lo) {
                bound_lo -= sub_u;
            } else if (bound_hi > 0u) {
                bound_hi -= 1u;
                bound_lo = bound_lo - sub_u;
            } else {
                return (uchar)0u;
            }
        }
        return (diff_hi < bound_hi || (diff_hi == bound_hi && diff_lo <= bound_lo))
            ? (uchar)1u
            : (uchar)0u;
    }
    float av = dropin_load_any_f32(a, ia, a_code);
    float bv = dropin_load_any_f32(b, ib, b_code);
    if (equal_nan != 0u && isnan(av) && isnan(bv)) return (uchar)1u;
    if (av == bv) return (uchar)1u;
    if (isfinite(av) && isfinite(bv)) {
        return (fabs(av - bv) <= (atol + rtol * fabs(bv))) ? (uchar)1u : (uchar)0u;
    }
    return (uchar)0u;
}

__kernel void isclose_dense(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const float rtol,
    const float atol,
    const uint equal_nan,
    const int a_code,
    const int b_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    out[gid] = dropin_eval_isclose(
        a, (ulong)a_off + gid, a_code,
        b, (ulong)b_off + gid, b_code,
        rtol, atol, equal_nan
    );
}

__kernel void isclose_bcast(
    const __global uchar* a,
    const __global uchar* b,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const float rtol,
    const float atol,
    const uint equal_nan,
    const int a_code,
    const int b_code,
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
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ia += c * (ulong)a_s[d];
        ib += c * (ulong)b_s[d];
    }
    out[gid] = dropin_eval_isclose(a, ia, a_code, b, ib, b_code, rtol, atol, equal_nan);
}
"#
);

// ============================================================================
// 4. Order Statistics: `median`, `nanmedian`, `kthvalue`, `mode`, `quantile`
//    (Iterative In-Place Heapsort — O(n log n), Zero Recursion, Arbitrary Length)
// ============================================================================

pub(crate) const ORDER_STATS_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline int pair_lt_f32(float va, uint ia, float vb, uint ib) {
    int na = isnan(va);
    int nb = isnan(vb);
    if (na != nb) return nb;
    if (na != 0) return (ia < ib) ? 1 : 0;
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

static inline void sift_down_pairs_f32(
    __global float* vals,
    __global uint* idxs,
    ulong base,
    uint start,
    uint end_excl
) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        float sv = vals[base + (ulong)swap_idx];
        uint si = idxs[base + (ulong)swap_idx];

        float cv = vals[base + (ulong)child];
        uint ci = idxs[base + (ulong)child];
        if (pair_lt_f32(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            float rv = vals[base + (ulong)right];
            uint ri = idxs[base + (ulong)right];
            if (pair_lt_f32(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + (ulong)root];
        uint ti = idxs[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        idxs[base + (ulong)root] = idxs[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        idxs[base + (ulong)swap_idx] = ti;
        root = swap_idx;
    }
}

static inline void heapsort_pairs_f32(
    __global float* vals,
    __global uint* idxs,
    ulong base,
    uint n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_pairs_f32(vals, idxs, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        float tv = vals[base];
        uint ti = idxs[base];
        vals[base] = vals[base + (ulong)end];
        idxs[base] = idxs[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        idxs[base + (ulong)end] = ti;
        sift_down_pairs_f32(vals, idxs, base, 0u, end);
    }
}

static inline int pair_lt_i64(long va, uint ia, long vb, uint ib) {
    if (va != vb) return (va < vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

static inline void sift_down_pairs_i64(
    __global long* vals,
    __global uint* idxs,
    ulong base,
    uint start,
    uint end_excl
) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        long sv = vals[base + (ulong)swap_idx];
        uint si = idxs[base + (ulong)swap_idx];

        long cv = vals[base + (ulong)child];
        uint ci = idxs[base + (ulong)child];
        if (pair_lt_i64(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            long rv = vals[base + (ulong)right];
            uint ri = idxs[base + (ulong)right];
            if (pair_lt_i64(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        long tv = vals[base + (ulong)root];
        uint ti = idxs[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        idxs[base + (ulong)root] = idxs[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        idxs[base + (ulong)swap_idx] = ti;
        root = swap_idx;
    }
}

static inline void heapsort_pairs_i64(
    __global long* vals,
    __global uint* idxs,
    ulong base,
    uint n
) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_pairs_i64(vals, idxs, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        long tv = vals[base];
        uint ti = idxs[base];
        vals[base] = vals[base + (ulong)end];
        idxs[base] = idxs[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        idxs[base + (ulong)end] = ti;
        sift_down_pairs_i64(vals, idxs, base, 0u, end);
    }
}

static inline void sift_down_vals_f32(__global float* vals, ulong base, uint start, uint end_excl) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        float sv = vals[base + (ulong)swap_idx];
        float cv = vals[base + (ulong)child];
        if (sv < cv) {
            swap_idx = child;
            sv = cv;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            float rv = vals[base + (ulong)right];
            if (sv < rv) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        float tv = vals[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        root = swap_idx;
    }
}

static inline void heapsort_vals_f32(__global float* vals, ulong base, uint n) {
    if (n <= 1u) return;
    for (int i = (int)(n >> 1u) - 1; i >= 0; --i) {
        sift_down_vals_f32(vals, base, (uint)i, n);
    }
    for (uint end = n - 1u; end > 0u; --end) {
        float tv = vals[base];
        vals[base] = vals[base + (ulong)end];
        vals[base + (ulong)end] = tv;
        sift_down_vals_f32(vals, base, 0u, end);
    }
}

__kernel void median_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint ignore_nan,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    uint valid = 0u;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(v)) {
            if (ignore_nan == 0u) {
                store_elem(out_v, sid, dtype_code, NAN);
                out_i[sid] = (long)k;
                return;
            }
        } else {
            scratch_v[s_base + (ulong)valid] = v;
            scratch_i[s_base + (ulong)valid] = k;
            valid += 1u;
        }
    }
    if (valid == 0u) {
        store_elem(out_v, sid, dtype_code, NAN);
        out_i[sid] = 0L;
        return;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, valid);
    uint mid = (valid - 1u) >> 1u;
    store_elem(out_v, sid, dtype_code, scratch_v[s_base + (ulong)mid]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)mid];
}

__kernel void median_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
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
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);
    uint mid = (axis_len - 1u) >> 1u;
    dropin_store_i64(out_v, sid, dtype_code, scratch_v[s_base + (ulong)mid]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)mid];
}

__kernel void kthvalue_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint target_idx,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = load_elem(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, axis_len);
    store_elem(out_v, sid, dtype_code, scratch_v[s_base + (ulong)target_idx]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)target_idx];
}

__kernel void kthvalue_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint target_idx,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);
    dropin_store_i64(out_v, sid, dtype_code, scratch_v[s_base + (ulong)target_idx]);
    out_i[sid] = (long)scratch_i[s_base + (ulong)target_idx];
}

__kernel void mode_dim_f32(
    const __global uchar* x,
    __global float* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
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
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = load_elem(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_f32(scratch_v, scratch_i, s_base, axis_len);

    uint best_count = 0u;
    float best_val = scratch_v[s_base];
    uint best_idx = scratch_i[s_base];
    uint p = 0u;
    while (p < axis_len) {
        float cur_v = scratch_v[s_base + (ulong)p];
        uint last_idx = scratch_i[s_base + (ulong)p];
        uint cnt = 1u;
        if (!isnan(cur_v)) {
            while (p + cnt < axis_len && scratch_v[s_base + (ulong)(p + cnt)] == cur_v) {
                last_idx = scratch_i[s_base + (ulong)(p + cnt)];
                cnt += 1u;
            }
        }
        if (cnt > best_count) {
            best_count = cnt;
            best_val = cur_v;
            best_idx = last_idx;
        }
        p += cnt;
    }
    store_elem(out_v, sid, dtype_code, best_val);
    out_i[sid] = (long)best_idx;
}

__kernel void mode_dim_i64(
    const __global uchar* x,
    __global long* scratch_v,
    __global uint* scratch_i,
    __global uchar* out_v,
    __global long* out_i,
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
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = dropin_load_i64(x, pos, dtype_code);
        scratch_i[s_base + (ulong)k] = k;
    }
    heapsort_pairs_i64(scratch_v, scratch_i, s_base, axis_len);

    uint best_count = 0u;
    long best_val = scratch_v[s_base];
    uint best_idx = scratch_i[s_base];
    uint p = 0u;
    while (p < axis_len) {
        long cur_v = scratch_v[s_base + (ulong)p];
        uint last_idx = scratch_i[s_base + (ulong)p];
        uint cnt = 1u;
        while (p + cnt < axis_len && scratch_v[s_base + (ulong)(p + cnt)] == cur_v) {
            last_idx = scratch_i[s_base + (ulong)(p + cnt)];
            cnt += 1u;
        }
        if (cnt > best_count) {
            best_count = cnt;
            best_val = cur_v;
            best_idx = last_idx;
        }
        p += cnt;
    }
    dropin_store_i64(out_v, sid, dtype_code, best_val);
    out_i[sid] = (long)best_idx;
}

__kernel void quantile_dim_f32(
    const __global uchar* x,
    const __global float* qs,
    __global float* scratch_v,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint num_qs,
    const uint interp_code,
    const uint ignore_nan,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    uint valid = 0u;
    int saw_nan = 0;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (isnan(v)) {
            saw_nan = 1;
            if (ignore_nan == 0u) break;
        } else {
            scratch_v[s_base + (ulong)valid] = v;
            valid += 1u;
        }
    }
    if ((ignore_nan == 0u && saw_nan != 0) || valid == 0u) {
        for (uint qi = 0u; qi < num_qs; ++qi) {
            store_elem(out, (ulong)qi * slices + sid, dtype_code, NAN);
        }
        return;
    }
    heapsort_vals_f32(scratch_v, s_base, valid);

    for (uint qi = 0u; qi < num_qs; ++qi) {
        float q = qs[qi];
        float pos_f = q * (float)(valid - 1u);
        uint lo = (uint)floor(pos_f);
        if (lo >= valid) lo = valid - 1u;
        uint hi = (uint)ceil(pos_f);
        if (hi >= valid) hi = valid - 1u;
        float frac = pos_f - (float)lo;
        float vlo = scratch_v[s_base + (ulong)lo];
        float vhi = scratch_v[s_base + (ulong)hi];
        float res;
        if (interp_code == 0u) {
            if (lo == hi || frac == 0.0f || vlo == vhi) {
                res = vlo;
            } else if (frac == 1.0f) {
                res = vhi;
            } else {
                float diff = vhi - vlo;
                res = isinf(diff) ? ((1.0f - frac) * vlo + frac * vhi) : (vlo + frac * diff);
            }
        } else if (interp_code == 1u) {
            res = vlo;
        } else if (interp_code == 2u) {
            res = vhi;
        } else if (interp_code == 3u) {
            res = (lo == hi) ? vlo : (0.5f * vlo + 0.5f * vhi);
        } else {
            uint ni = (uint)rint(pos_f);
            if (ni >= valid) ni = valid - 1u;
            res = scratch_v[s_base + (ulong)ni];
        }
        store_elem(out, (ulong)qi * slices + sid, dtype_code, res);
    }
}
"#
);

// ============================================================================
// 5. NaN Reductions & Generic Fill Helpers
// ============================================================================

pub(crate) const NAN_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void nan_reduce_dim_f32(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint is_mean,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;

    float sum = 0.0f;
    uint count = 0u;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        float v = load_elem(x, pos, dtype_code);
        if (!isnan(v)) {
            sum += v;
            count += 1u;
        }
    }
    float res = (is_mean != 0u) ? ((count == 0u) ? NAN : (sum / (float)count)) : sum;
    store_elem(out, sid, dtype_code, res);
}

__kernel void nan_reduce_dim_i64(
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

    long sum = 0L;
    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        sum += dropin_load_i64(x, pos, dtype_code);
    }
    dropin_store_i64(out, sid, dtype_code, sum);
}

__kernel void dropin_fill_f32(
    __global uchar* out,
    const uint numel,
    const float val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    store_elem(out, gid, dtype_code, val);
}

__kernel void dropin_fill_i64(
    __global uchar* out,
    const uint numel,
    const long val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dropin_store_i64(out, gid, dtype_code, val);
}
"#
);

// ============================================================================
// 6. `scatter_reduce` Forward & Exact Analytical Backward (Disjoint Slices)
// ============================================================================

pub(crate) const SCATTER_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void dropin_copy_to_f32(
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

__kernel void dropin_init_extrema_grad_in_f32(
    const __global uchar* grad_out,
    const __global uchar* output,
    __global float* dst,
    const uint g_off,
    const uint out_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float ov = load_elem(output, (ulong)out_off + gid, dtype_code);
    float g = load_elem(grad_out, (ulong)g_off + gid, dtype_code);
    dst[gid] = isnan(ov) ? NAN : g;
}

__kernel void dropin_copy_to_i64(
    const __global uchar* src,
    __global long* dst,
    const uint src_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dst[gid] = dropin_load_i64(src, (ulong)src_off + gid, dtype_code);
}

__kernel void dropin_cast_f32_to_float(
    const __global float* src,
    __global uchar* dst,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    store_elem(dst, gid, dtype_code, src[gid]);
}

__kernel void dropin_scatter_fwd_f32(
    const __global uchar* index,
    const __global uchar* src,
    __global float* acc,
    __global uint* counts,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
        uint c = counts[dst_pos];
        if (c == 0u && include_self == 0u) {
            acc[dst_pos] = sv;
        } else {
            float cur = acc[dst_pos];
            if (mode == 0u || mode == 2u) {
                acc[dst_pos] = cur + sv;
            } else if (mode == 1u) {
                acc[dst_pos] = cur * sv;
            } else if (mode == 3u) {
                if (isnan(cur) || isnan(sv)) acc[dst_pos] = NAN;
                else if (sv > cur) acc[dst_pos] = sv;
            } else {
                if (isnan(cur) || isnan(sv)) acc[dst_pos] = NAN;
                else if (sv < cur) acc[dst_pos] = sv;
            }
        }
        counts[dst_pos] = c + 1u;
    }
}

__kernel void dropin_scatter_finalize_f32(
    const __global float* acc,
    const __global uint* counts,
    __global uchar* out,
    const uint numel,
    const uint mode,
    const uint include_self,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = acc[gid];
    if (mode == 2u) {
        uint c = counts[gid];
        if (c > 0u) {
            v /= (float)(c + include_self);
        }
    }
    store_elem(out, gid, dtype_code, v);
}

__kernel void dropin_scatter_fwd_i64(
    const __global uchar* index,
    const __global uchar* src,
    __global long* acc,
    __global uint* counts,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        long sv = dropin_load_i64(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
        uint c = counts[dst_pos];
        if (c == 0u && include_self == 0u) {
            acc[dst_pos] = sv;
        } else {
            long cur = acc[dst_pos];
            if (mode == 0u || mode == 2u) {
                acc[dst_pos] = cur + sv;
            } else if (mode == 1u) {
                acc[dst_pos] = cur * sv;
            } else if (mode == 3u) {
                if (sv > cur) acc[dst_pos] = sv;
            } else {
                if (sv < cur) acc[dst_pos] = sv;
            }
        }
        counts[dst_pos] = c + 1u;
    }
}

__kernel void dropin_scatter_finalize_i64(
    const __global long* acc,
    const __global uint* counts,
    __global uchar* out,
    const uint numel,
    const uint mode,
    const uint include_self,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    long v = acc[gid];
    if (mode == 2u) {
        uint c = counts[gid];
        if (c > 0u) {
            v /= (long)(c + include_self);
        }
    }
    dropin_store_i64(out, gid, dtype_code, v);
}

__kernel void dropin_scatter_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* input,
    const __global uchar* output,
    const __global uchar* index,
    const __global uchar* src,
    __global float* grad_in,
    __global float* grad_src,
    __global uint* counts,
    __global uint* aux_cnt,
    __global float* nz_prod,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint g_off,
    const uint in_off,
    const uint out_off,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64,
    const int dtype_code
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong in_base = 0UL;
    ulong idx_base = 0UL;
    ulong src_base = 0UL;
    uint idx_dim_len = 1u;
    ulong in_dim_stride = 1UL;
    ulong idx_dim_stride = 1UL;
    ulong src_dim_stride = 1UL;
    if (rank > 0u) {
        idx_dim_len = meta[dim];
        in_dim_stride = (ulong)meta[rank + dim];
        idx_dim_stride = (ulong)meta[2u * rank + dim];
        src_dim_stride = (ulong)meta[3u * rank + dim];
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            if (du == dim) continue;
            uint sz = meta[du];
            ulong c = rem % (ulong)sz;
            rem /= (ulong)sz;
            in_base += c * (ulong)meta[rank + du];
            idx_base += c * (ulong)meta[2u * rank + du];
            src_base += c * (ulong)meta[3u * rank + du];
        }
    }

    // Pass A: validate indices and collect per-dst counts / ties / product stats.
    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        if (raw < 0L || (ulong)raw >= (ulong)in_dim_size) {
            atomic_or(oob_flag, 1u);
            return;
        }
        ulong dst_pos = in_base + (ulong)raw * in_dim_stride;
        uint c = counts[dst_pos];
        if (c == 0u) {
            if (mode == 1u || mode == 3u || mode == 4u) {
                aux_cnt[dst_pos] = 0u;
            }
            if (mode == 1u) {
                nz_prod[dst_pos] = 1.0f;
            }
        }
        counts[dst_pos] = c + 1u;

        if (mode == 3u || mode == 4u) {
            float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
            float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
            if (sv == ov) {
                aux_cnt[dst_pos] += 1u;
            }
        } else if (mode == 1u) {
            float sv = load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
            if (sv == 0.0f) {
                aux_cnt[dst_pos] += 1u;
            } else {
                nz_prod[dst_pos] *= sv;
            }
        }
    }

    // Pass B: finalize grad_in for every touched destination slot in this slice.
    for (uint dst_d = 0u; dst_d < in_dim_size; ++dst_d) {
        ulong dst_pos = in_base + (ulong)dst_d * in_dim_stride;
        uint c = counts[dst_pos];
        if (c == 0u) continue;
        float g = load_elem(grad_out, (ulong)g_off + dst_pos, dtype_code);
        if (mode == 0u) {
            if (include_self == 0u) {
                grad_in[dst_pos] = 0.0f;
            }
        } else if (mode == 2u) {
            grad_in[dst_pos] = (include_self != 0u) ? (g / (float)(c + 1u)) : 0.0f;
        } else if (mode == 3u || mode == 4u) {
            if (include_self != 0u) {
                float iv = load_elem(input, (ulong)in_off + dst_pos, dtype_code);
                float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
                if (isnan(ov)) {
                    grad_in[dst_pos] = NAN;
                } else {
                    if (iv == ov) {
                        aux_cnt[dst_pos] += 1u;
                    }
                    uint tc = aux_cnt[dst_pos];
                    grad_in[dst_pos] = (iv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
                }
            } else {
                grad_in[dst_pos] = 0.0f;
            }
        } else {
            if (include_self != 0u) {
                float iv = load_elem(input, (ulong)in_off + dst_pos, dtype_code);
                if (iv == 0.0f) {
                    aux_cnt[dst_pos] += 1u;
                } else {
                    nz_prod[dst_pos] *= iv;
                }
                float nzp = nz_prod[dst_pos];
                uint zc = aux_cnt[dst_pos];
                float prod_other;
                if (isfinite(nzp) && isfinite(iv)) {
                    if (iv == 0.0f) {
                        prod_other = (zc == 1u) ? nzp : 0.0f;
                    } else {
                        prod_other = (zc > 0u) ? 0.0f : (nzp / iv);
                    }
                } else {
                    prod_other = 1.0f;
                    for (uint k = 0u; k < idx_dim_len; ++k) {
                        long r = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
                        if ((uint)r == dst_d) {
                            prod_other *= load_elem(src, (ulong)src_off + src_base + (ulong)k * src_dim_stride, dtype_code);
                        }
                    }
                }
                grad_in[dst_pos] = g * prod_other;
            } else {
                grad_in[dst_pos] = 0.0f;
            }
        }
    }

    // Pass C: compute grad_src for every scattered element in this slice.
    for (uint k = 0u; k < idx_dim_len; ++k) {
        long raw = load_index(index, (ulong)idx_off + idx_base + (ulong)k * idx_dim_stride, idx_is_i64);
        uint dst_d = (uint)raw;
        ulong dst_pos = in_base + (ulong)dst_d * in_dim_stride;
        ulong src_pos = src_base + (ulong)k * src_dim_stride;
        float g = load_elem(grad_out, (ulong)g_off + dst_pos, dtype_code);
        float gs = 0.0f;
        if (mode == 0u) {
            gs = g;
        } else if (mode == 2u) {
            gs = g / (float)(counts[dst_pos] + include_self);
        } else if (mode == 3u || mode == 4u) {
            float sv = load_elem(src, (ulong)src_off + src_pos, dtype_code);
            float ov = load_elem(output, (ulong)out_off + dst_pos, dtype_code);
            if (isnan(ov)) {
                gs = NAN;
            } else {
                uint tc = aux_cnt[dst_pos];
                gs = (sv == ov && tc > 0u) ? (g / (float)tc) : 0.0f;
            }
        } else {
            float sv = load_elem(src, (ulong)src_off + src_pos, dtype_code);
            float nzp = nz_prod[dst_pos];
            uint zc = aux_cnt[dst_pos];
            float prod_other;
            if (isfinite(nzp) && isfinite(sv)) {
                if (sv == 0.0f) {
                    prod_other = (zc == 1u) ? nzp : 0.0f;
                } else {
                    prod_other = (zc > 0u) ? 0.0f : (nzp / sv);
                }
            } else {
                prod_other = (include_self != 0u)
                    ? load_elem(input, (ulong)in_off + dst_pos, dtype_code)
                    : 1.0f;
                for (uint j = 0u; j < idx_dim_len; ++j) {
                    if (j == k) continue;
                    long rj = load_index(index, (ulong)idx_off + idx_base + (ulong)j * idx_dim_stride, idx_is_i64);
                    if ((uint)rj == dst_d) {
                        prod_other *= load_elem(src, (ulong)src_off + src_base + (ulong)j * src_dim_stride, dtype_code);
                    }
                }
            }
            gs = g * prod_other;
        }
        grad_src[src_pos] = gs;
    }
}
"#
);

// ============================================================================
// 7. `segment_reduce` Forward & Exact Analytical Backward
// ============================================================================

pub(crate) const SEGMENT_REDUCE_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
__kernel void segment_reduce_fwd_f32(
    const __global uchar* data,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* out,
    const uint d_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const float init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    uint off = offsets[s];
    float init_q = dropin_quantize_float(init_val, dtype_code);

    float res;
    if (len == 0u) {
        if (has_init != 0u) {
            res = init_q;
        } else if (mode == 0u) {
            res = 0.0f;
        } else if (mode == 1u) {
            res = 1.0f;
        } else if (mode == 2u) {
            res = NAN;
        } else if (mode == 3u) {
            res = -INFINITY;
        } else {
            res = INFINITY;
        }
    } else if (mode == 0u) {
        float acc = (has_init != 0u) ? init_q : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += load_elem(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 1u) {
        float acc = (has_init != 0u) ? init_q : 1.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc *= load_elem(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 2u) {
        float acc = (has_init != 0u) ? init_q : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += load_elem(data, pos, dtype_code);
        }
        res = acc / (float)len;
    } else if (mode == 3u) {
        float acc = (has_init != 0u) ? init_q : -INFINITY;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, pos, dtype_code);
            if (isnan(acc) || isnan(v)) acc = NAN;
            else if (v > acc) acc = v;
        }
        res = acc;
    } else {
        float acc = (has_init != 0u) ? init_q : INFINITY;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, pos, dtype_code);
            if (isnan(acc) || isnan(v)) acc = NAN;
            else if (v < acc) acc = v;
        }
        res = acc;
    }
    store_elem(out, gid, dtype_code, res);
}

static inline long dropin_int_min_for_code(int code) {
    if (code == 7) return (-9223372036854775807L - 1L);
    if (code == 3) return -2147483648L;
    if (code == 4) return -128L;
    return 0L;
}

static inline long dropin_int_max_for_code(int code) {
    if (code == 7) return 9223372036854775807L;
    if (code == 3) return 2147483647L;
    if (code == 4) return 127L;
    if (code == 5) return 255L;
    return 1L;
}

__kernel void segment_reduce_fwd_i64(
    const __global uchar* data,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* out,
    const uint d_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const long init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    uint off = offsets[s];
    long dtype_min = dropin_int_min_for_code(dtype_code);
    long dtype_max = dropin_int_max_for_code(dtype_code);

    long res;
    if (len == 0u) {
        if (has_init != 0u) {
            res = init_val;
        } else if (mode == 0u) {
            res = 0L;
        } else if (mode == 1u) {
            res = 1L;
        } else if (mode == 3u) {
            res = dtype_min;
        } else if (mode == 4u) {
            res = dtype_max;
        } else {
            res = 0L;
        }
    } else if (mode == 0u) {
        long acc = (has_init != 0u) ? init_val : 0L;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc += dropin_load_i64(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 1u) {
        long acc = (has_init != 0u) ? init_val : 1L;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            acc *= dropin_load_i64(data, pos, dtype_code);
        }
        res = acc;
    } else if (mode == 3u) {
        long acc = (has_init != 0u) ? init_val : dtype_min;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            long v = dropin_load_i64(data, pos, dtype_code);
            if (v > acc) acc = v;
        }
        res = acc;
    } else {
        long acc = (has_init != 0u) ? init_val : dtype_max;
        for (uint k = 0u; k < len; ++k) {
            ulong pos = (ulong)d_off + (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            long v = dropin_load_i64(data, pos, dtype_code);
            if (v < acc) acc = v;
        }
        res = acc;
    }
    dropin_store_i64(out, gid, dtype_code, res);
}

__kernel void segment_reduce_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* data,
    const __global uchar* output,
    const __global uint* offsets,
    const __global uint* lens,
    __global uchar* grad_data,
    const uint g_off,
    const uint d_off,
    const uint o_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const float init_val,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong i = gid % (ulong)inner;
    ulong s_all = gid / (ulong)inner;
    ulong s = s_all % (ulong)num_segs;
    ulong o = s_all / (ulong)num_segs;

    uint len = lens[s];
    if (len == 0u) return;
    uint off = offsets[s];

    float g = load_elem(grad_out, (ulong)g_off + gid, dtype_code);
    float ov = load_elem(output, (ulong)o_off + gid, dtype_code);
    float init_q = dropin_quantize_float(init_val, dtype_code);

    if (mode == 0u) {
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            store_elem(grad_data, d_pos, dtype_code, g);
        }
    } else if (mode == 2u) {
        float g_scaled = g / (float)len;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            store_elem(grad_data, d_pos, dtype_code, g_scaled);
        }
    } else if (mode == 3u || mode == 4u) {
        int ov_nan = isnan(ov);
        uint ties = (has_init != 0u && ((isnan(init_q) && ov_nan) || (init_q == ov))) ? 1u : 0u;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            if ((isnan(v) && ov_nan) || (v == ov)) ties += 1u;
        }
        float share = (ties > 0u) ? (g / (float)ties) : 0.0f;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            float gv = (((isnan(v) && ov_nan) || (v == ov)) && ties > 0u) ? share : 0.0f;
            store_elem(grad_data, d_pos, dtype_code, gv);
        }
    } else {
        float iv = (has_init != 0u) ? init_q : 1.0f;
        uint zc = (iv == 0.0f) ? 1u : 0u;
        float nzp = (iv == 0.0f) ? 1.0f : iv;
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            if (v == 0.0f) zc += 1u;
            else nzp *= v;
        }
        for (uint k = 0u; k < len; ++k) {
            ulong d_pos = (o * (ulong)axis_len + (ulong)(off + k)) * (ulong)inner + i;
            float v = load_elem(data, (ulong)d_off + d_pos, dtype_code);
            float prod_other;
            if (isfinite(nzp) && isfinite(v)) {
                if (v == 0.0f) {
                    prod_other = (zc == 1u) ? nzp : 0.0f;
                } else {
                    prod_other = (zc > 0u) ? 0.0f : (nzp / v);
                }
            } else {
                prod_other = iv;
                for (uint j = 0u; j < len; ++j) {
                    if (j == k) continue;
                    ulong j_pos = (o * (ulong)axis_len + (ulong)(off + j)) * (ulong)inner + i;
                    prod_other *= load_elem(data, (ulong)d_off + j_pos, dtype_code);
                }
            }
            store_elem(grad_data, d_pos, dtype_code, g * prod_other);
        }
    }
}
"#
);

// ============================================================================
// 8. Special Math Unary Kernel (Bessel I0/I1/K0/K1/K0e/K1e, Spherical j0, Airy Ai)
// ============================================================================

pub(crate) const DROPIN_SPECIAL_UNARY_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
#define DROPIN_PI 3.1415926535897932f
#define DROPIN_FRAC_PI_4 0.7853981633974483f
#define DROPIN_EULER_GAMMA 0.5772156649015329f
#define DROPIN_SQRT_2 1.4142135623730951f
#define DROPIN_SQRT_PI 1.7724538509055160f
#define DROPIN_AIRY_C1 0.35502805388781724f
#define DROPIN_AIRY_C2 0.2588194037928068f

static inline float dropin_i0_series_f(float ax) {
    float t = 0.25f * ax * ax;
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 40; ++k) {
        float kf = (float)k;
        term *= t / (kf * kf);
        float next = sum + term;
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

static inline float dropin_i1_series_f(float ax) {
    float t = 0.25f * ax * ax;
    float term = 0.5f * ax;
    float sum = term;
    for (int k = 1; k <= 40; ++k) {
        float kf = (float)k;
        term *= t / (kf * (kf + 1.0f));
        float next = sum + term;
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

static inline float dropin_i0e_asymp_f(float ax) {
    float inv_8x = 1.0f / (8.0f * ax);
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 24; ++k) {
        float f = (float)(2 * k - 1);
        float nt = term * (f * f) * inv_8x / (float)k;
        if (nt > term) break;
        sum += nt;
        term = nt;
        if (term <= sum * 1.0e-7f) break;
    }
    return sum / sqrt(2.0f * DROPIN_PI * ax);
}

static inline float dropin_i1e_asymp_f(float ax) {
    float inv_8x = 1.0f / (8.0f * ax);
    float term = 1.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 24; ++k) {
        float f = (float)(2 * k - 1);
        float nt = term * (f * f - 4.0f) * inv_8x / (float)k;
        if (k > 1 && fabs(nt) > fabs(term)) break;
        sum += nt;
        term = nt;
        if (fabs(term) <= fabs(sum) * 1.0e-7f) break;
    }
    return sum / sqrt(2.0f * DROPIN_PI * ax);
}

static inline float dropin_i0_f(float v) {
    if (isnan(v)) return NAN;
    float ax = fabs(v);
    if (isinf(ax)) return INFINITY;
    if (ax <= 12.0f) return dropin_i0_series_f(ax);
    float sc = dropin_i0e_asymp_f(ax);
    float he = exp(0.5f * ax);
    return he * (sc * he);
}

static inline float dropin_i1_f(float v) {
    if (isnan(v)) return NAN;
    if (v == 0.0f) return v;
    float sg = ((as_uint(v) & 0x80000000u) != 0u) ? -1.0f : 1.0f;
    float ax = fabs(v);
    if (isinf(ax)) return sg * INFINITY;
    if (ax <= 12.0f) return sg * dropin_i1_series_f(ax);
    float sc = dropin_i1e_asymp_f(ax);
    float he = exp(0.5f * ax);
    return sg * he * (sc * he);
}

static inline float dropin_k0_small_f(float x) {
    float t = 0.25f * x * x;
    float term = 1.0f;
    float h_k = 0.0f;
    float sum = 0.0f;
    for (int k = 1; k <= 16; ++k) {
        float kf = (float)k;
        term *= t / (kf * kf);
        h_k += 1.0f / kf;
        float next = sum + h_k * term;
        if (next == sum) break;
        sum = next;
    }
    return -(log(0.5f * x) + DROPIN_EULER_GAMMA) * dropin_i0_series_f(x) + sum;
}

static inline float dropin_k1_small_f(float x) {
    float t = 0.25f * x * x;
    float term = 1.0f;
    float h_k = 0.0f;
    float sum = 1.0f;
    for (int k = 1; k <= 16; ++k) {
        float kf = (float)k;
        h_k += 1.0f / kf;
        float h_kp1 = h_k + 1.0f / (kf + 1.0f);
        term *= t / (kf * (kf + 1.0f));
        float next = sum + (h_k + h_kp1) * term;
        if (next == sum) break;
        sum = next;
    }
    return (1.0f / x) + (log(0.5f * x) + DROPIN_EULER_GAMMA) * dropin_i1_series_f(x) - 0.25f * x * sum;
}

static inline float dropin_k0e_large_f(float x) {
    const float H = 0.35f;
    float sum = 0.5f;
    for (int k = 1; k <= 14; ++k) {
        float u = (float)k * H;
        float u2 = u * u;
        sum += exp(-u2) / sqrt(1.0f + (0.5f * u2) / x);
    }
    return (DROPIN_SQRT_2 / sqrt(x)) * H * sum;
}

static inline float dropin_k1e_large_f(float x) {
    const float H = 0.35f;
    float sum = 0.5f;
    for (int k = 1; k <= 14; ++k) {
        float u = (float)k * H;
        float u2 = u * u;
        sum += exp(-u2) * (1.0f + u2 / x) / sqrt(1.0f + (0.5f * u2) / x);
    }
    return (DROPIN_SQRT_2 / sqrt(x)) * H * sum;
}

static inline float dropin_airy_ai_f(float x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x >= 2.0f) {
        float sqrt_x = sqrt(x);
        float zeta = (2.0f / 3.0f) * x * sqrt_x;
        if (zeta > 103.0f) return 0.0f;
        const float H = 0.35f;
        float inv_sqrt_2z = 1.0f / sqrt(2.0f * zeta);
        float sum = 0.5f;
        for (int k = 1; k <= 14; ++k) {
            float u = (float)k * H;
            float u2 = u * u;
            float s = u * inv_sqrt_2z;
            float root = sqrt(1.0f + s * s);
            float r = cbrt(s + root);
            float r2 = r * r;
            float cosh_23 = 0.5f * (r2 + 1.0f / r2);
            sum += exp(-u2) * cosh_23 / root;
        }
        return (exp(-zeta) / (DROPIN_PI * sqrt(sqrt_x))) * H * sum;
    }
    if (x >= -4.5f) {
        float x3 = x * x * x;
        float f_term = 1.0f;
        float g_term = x;
        float sum_hi = DROPIN_AIRY_C1 * f_term - DROPIN_AIRY_C2 * g_term;
        float sum_lo = 0.0f;
        for (int k = 1; k <= 40; ++k) {
            float k3 = (float)(3 * k);
            f_term *= x3 / ((k3 - 1.0f) * k3);
            g_term *= x3 / (k3 * (k3 + 1.0f));
            float delta = DROPIN_AIRY_C1 * f_term - DROPIN_AIRY_C2 * g_term;
            float s_new = sum_hi + delta;
            float v_tmp = s_new - sum_hi;
            float err = (sum_hi - (s_new - v_tmp)) + (delta - v_tmp);
            sum_hi = s_new;
            sum_lo += err;
            if (fabs(f_term) < 1.0e-10f && fabs(g_term) < 1.0e-10f) break;
        }
        return sum_hi + sum_lo;
    }
    float z = -x;
    float sqrt_z = sqrt(z);
    float zeta = (2.0f / 3.0f) * z * sqrt_z;
    float inv_zeta = 1.0f / zeta;
    float p_sum = 1.0f;
    float q_sum = 0.0f;
    float term = 1.0f;
    float prev_abs = INFINITY;
    for (int k = 1; k <= 24; ++k) {
        float kf = (float)k;
        float nt = term * ((6.0f * kf - 5.0f) * (6.0f * kf - 1.0f)) / (72.0f * kf) * inv_zeta;
        float abs_nt = fabs(nt);
        if (abs_nt > prev_abs) break;
        prev_abs = abs_nt;
        term = nt;
        int m = k >> 1;
        float sg = ((m & 1) == 0) ? 1.0f : -1.0f;
        if ((k & 1) == 0) {
            p_sum += sg * term;
        } else {
            q_sum += sg * term;
        }
        if (abs_nt <= 1.0e-8f) break;
    }
    float phase = zeta + DROPIN_FRAC_PI_4;
    return (sin(phase) * p_sum - cos(phase) * q_sum) / (DROPIN_SQRT_PI * sqrt(sqrt_z));
}

static inline float dropin_airy_ai_prime_f(float x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x >= 2.0f) {
        float sqrt_x = sqrt(x);
        float zeta = (2.0f / 3.0f) * x * sqrt_x;
        if (zeta > 103.0f) return 0.0f;
        const float H = 0.35f;
        float inv_sqrt_2z = 1.0f / sqrt(2.0f * zeta);
        float sum = 0.5f;
        for (int k = 1; k <= 14; ++k) {
            float u = (float)k * H;
            float u2 = u * u;
            float s = u * inv_sqrt_2z;
            float root = sqrt(1.0f + s * s);
            float r = cbrt(s + root);
            float r2 = r * r;
            float r4 = r2 * r2;
            float cosh_43 = 0.5f * (r4 + 1.0f / r4);
            sum += exp(-u2) * cosh_43 / root;
        }
        return -(sqrt(sqrt_x) * exp(-zeta) / DROPIN_PI) * H * sum;
    }
    if (x >= -4.0f) {
        float x3 = x * x * x;
        float fp_term = 0.5f * x * x;
        float gp_term = 1.0f;
        float sum_hi = DROPIN_AIRY_C1 * fp_term - DROPIN_AIRY_C2 * gp_term;
        float sum_lo = 0.0f;
        for (int k = 1; k <= 40; ++k) {
            float k3 = (float)(3 * k);
            fp_term *= x3 / (k3 * (k3 + 2.0f));
            gp_term *= x3 / ((k3 - 2.0f) * k3);
            float delta = DROPIN_AIRY_C1 * fp_term - DROPIN_AIRY_C2 * gp_term;
            float s_new = sum_hi + delta;
            float v_tmp = s_new - sum_hi;
            float err = (sum_hi - (s_new - v_tmp)) + (delta - v_tmp);
            sum_hi = s_new;
            sum_lo += err;
            if (fabs(fp_term) < 1.0e-10f && fabs(gp_term) < 1.0e-10f) break;
        }
        return sum_hi + sum_lo;
    }
    float z = -x;
    float sqrt_z = sqrt(z);
    float zeta = (2.0f / 3.0f) * z * sqrt_z;
    float inv_zeta = 1.0f / zeta;
    float p_sum = 1.0f;
    float q_sum = 0.0f;
    float u_term = 1.0f;
    float prev_abs = INFINITY;
    for (int k = 1; k <= 24; ++k) {
        float kf = (float)k;
        float u_next = u_term * ((6.0f * kf - 5.0f) * (6.0f * kf - 1.0f)) / (72.0f * kf) * inv_zeta;
        float v_term = -((6.0f * kf + 1.0f) / (6.0f * kf - 1.0f)) * u_next;
        float abs_vt = fabs(v_term);
        if (abs_vt > prev_abs) break;
        prev_abs = abs_vt;
        u_term = u_next;
        int m = k >> 1;
        float sg = ((m & 1) == 0) ? 1.0f : -1.0f;
        if ((k & 1) == 0) {
            p_sum += sg * v_term;
        } else {
            q_sum += sg * v_term;
        }
        if (abs_vt <= 1.0e-8f) break;
    }
    float phase = zeta + DROPIN_FRAC_PI_4;
    return -(sqrt(sqrt_z) / DROPIN_SQRT_PI) * (cos(phase) * p_sum + sin(phase) * q_sum);
}

__kernel void dropin_special_unary_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint numel,
    const uint op_code,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    float res = v;
    if (op_code == 0u) {
        res = dropin_i0_f(v);
    } else if (op_code == 1u) {
        res = dropin_i1_f(v);
    } else if (op_code == 2u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = dropin_k0_small_f(v);
        else res = (v > 103.0f) ? 0.0f : (exp(-v) * dropin_k0e_large_f(v));
    } else if (op_code == 3u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = dropin_k1_small_f(v);
        else res = (v > 103.0f) ? 0.0f : (exp(-v) * dropin_k1e_large_f(v));
    } else if (op_code == 4u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = exp(v) * dropin_k0_small_f(v);
        else res = dropin_k0e_large_f(v);
    } else if (op_code == 5u) {
        if (isnan(v) || v < 0.0f) res = NAN;
        else if (v == 0.0f) res = INFINITY;
        else if (isinf(v)) res = 0.0f;
        else if (v <= 2.0f) res = exp(v) * dropin_k1_small_f(v);
        else res = dropin_k1e_large_f(v);
    } else if (op_code == 6u) {
        if (isnan(v)) res = NAN;
        else if (isinf(v)) res = 0.0f;
        else if (v == 0.0f) res = 1.0f;
        else if (fabs(v) < 1.0e-3f) {
            float v2 = v * v;
            res = 1.0f - v2 * (1.0f / 6.0f) + (v2 * v2) * (1.0f / 120.0f);
        } else {
            res = sin(v) / v;
        }
    } else if (op_code == 7u) {
        res = dropin_airy_ai_f(v);
    } else {
        res = dropin_airy_ai_prime_f(v);
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

// ============================================================================
// 9. Chebyshev V / W & Shifted T / U / V / W Polynomials (Dense + Broadcast)
// ============================================================================

pub(crate) const DROPIN_CHEBYSHEV_SRC: &str = concat!(
    dropin_scalar_header_str!(),
    r#"
static inline float dropin_eval_cheb(uint kind_code, float x, long n) {
    if (n < 0L) return 0.0f;
    if (isnan(x)) return NAN;
    if (n == 0L) return 1.0f;

    float u = (kind_code >= 2u) ? (2.0f * x - 1.0f) : x;
    if (isinf(u)) {
        return (u > 0.0f || ((n & 1L) == 0L)) ? INFINITY : -INFINITY;
    }
    float nf = (float)n;
    float odd_neg = ((n & 1L) == 0L) ? 1.0f : -1.0f;

    if (n > 256L) {
        float au = fabs(u);
        if (kind_code == 2u) { // ShiftedT
            if (au <= 1.0f) return cos(nf * acos(u));
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float arg = nf * log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float mag = (arg > 88.0f) ? INFINITY : cosh(arg);
            return (u > 0.0f) ? mag : (odd_neg * mag);
        } else if (kind_code == 3u) { // ShiftedU
            if (au < 1.0f) {
                float th = acos(u);
                float s = sin(th);
                if (fabs(s) > 1.0e-5f) return sin((nf + 1.0f) * th) / s;
                return (u >= 0.0f) ? (nf + 1.0f) : (odd_neg * (nf + 1.0f));
            }
            if (au == 1.0f) return (u > 0.0f) ? (nf + 1.0f) : (odd_neg * (nf + 1.0f));
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 1.0f) * t;
            float mag = (arg > 88.0f) ? INFINITY : (sinh(arg) / sinh(t));
            return (u > 0.0f) ? mag : (odd_neg * mag);
        } else if (kind_code == 0u || kind_code == 4u) { // V / ShiftedV
            if (u == 1.0f) return 1.0f;
            if (u == -1.0f) return odd_neg * (2.0f * nf + 1.0f);
            if (au < 1.0f) {
                float th = acos(u);
                float c = cos(0.5f * th);
                if (fabs(c) > 1.0e-5f) return cos((nf + 0.5f) * th) / c;
                return odd_neg * (2.0f * nf + 1.0f);
            }
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 0.5f) * t;
            if (arg > 88.0f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            return (u > 0.0f) ? (cosh(arg) / cosh(0.5f * t)) : (odd_neg * sinh(arg) / sinh(0.5f * t));
        } else { // W / ShiftedW
            if (u == 1.0f) return 2.0f * nf + 1.0f;
            if (u == -1.0f) return odd_neg;
            if (au < 1.0f) {
                float th = acos(u);
                float s = sin(0.5f * th);
                if (fabs(s) > 1.0e-5f) return sin((nf + 0.5f) * th) / s;
                return 2.0f * nf + 1.0f;
            }
            if (au > 1.0e6f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            float t = log(au + sqrt((au - 1.0f) * (au + 1.0f)));
            float arg = (nf + 0.5f) * t;
            if (arg > 88.0f) return (u > 0.0f) ? INFINITY : (odd_neg * INFINITY);
            return (u > 0.0f) ? (sinh(arg) / sinh(0.5f * t)) : (odd_neg * cosh(arg) / cosh(0.5f * t));
        }
    }

    float prev2 = 1.0f;
    float prev1;
    if (kind_code == 2u) {
        prev1 = u;
    } else if (kind_code == 3u) {
        prev1 = 2.0f * u;
    } else if (kind_code == 0u || kind_code == 4u) {
        prev1 = 2.0f * u - 1.0f;
    } else {
        prev1 = 2.0f * u + 1.0f;
    }
    if (n == 1L) return prev1;
    float two_u = 2.0f * u;
    int nu = (int)n;
    for (int k = 2; k <= nu; ++k) {
        float curr = two_u * prev1 - prev2;
        prev2 = prev1;
        prev1 = curr;
    }
    return prev1;
}

static inline float dropin_eval_cheb_elem(
    const __global uchar* x_buf,
    ulong ix,
    int x_code,
    const __global uchar* n_buf,
    ulong in_idx,
    int n_code,
    uint kind_code
) {
    if (dropin_is_float_code(n_code) != 0) {
        float nf = load_elem(n_buf, in_idx, n_code);
        if (isnan(nf) || isinf(nf)) return NAN;
        if (nf < 0.0f) return 0.0f;
        float xv = load_elem(x_buf, ix, x_code);
        long n;
        if (nf >= 9223372036854775808.0f) n = 9223372036854775807L;
        else if (nf <= -9223372036854775808.0f) n = (-9223372036854775807L - 1L);
        else n = (long)nf;
        return dropin_eval_cheb(kind_code, xv, n);
    }
    long nv = dropin_load_i64(n_buf, in_idx, n_code);
    if (nv < 0L) return 0.0f;
    float xv = load_elem(x_buf, ix, x_code);
    return dropin_eval_cheb(kind_code, xv, nv);
}

__kernel void dropin_chebyshev_dense(
    const __global uchar* x_buf,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint x_off,
    const uint n_off,
    const uint numel,
    const uint kind_code,
    const int x_code,
    const int n_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float res = dropin_eval_cheb_elem(
        x_buf, (ulong)x_off + gid, x_code,
        n_buf, (ulong)n_off + gid, n_code,
        kind_code
    );
    store_elem(out, gid, x_code, res);
}

__kernel void dropin_chebyshev_bcast(
    const __global uchar* x_buf,
    const __global uchar* n_buf,
    __global uchar* out,
    const uint numel,
    const uint rank,
    const uint x_off,
    const uint n_off,
    const uint kind_code,
    const int x_code,
    const int n_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint ns0, const uint ns1, const uint ns2, const uint ns3,
    const uint ns4, const uint ns5, const uint ns6, const uint ns7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint x_s[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint n_s[8] = {ns0, ns1, ns2, ns3, ns4, ns5, ns6, ns7};

    ulong rem = gid;
    ulong ix = (ulong)x_off;
    ulong in_idx = (ulong)n_off;
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint dim = dims[d];
        ulong c = rem % (ulong)dim;
        rem /= (ulong)dim;
        ix += c * (ulong)x_s[d];
        in_idx += c * (ulong)n_s[d];
    }
    float res = dropin_eval_cheb_elem(x_buf, ix, x_code, n_buf, in_idx, n_code, kind_code);
    store_elem(out, gid, x_code, res);
}
"#
);
