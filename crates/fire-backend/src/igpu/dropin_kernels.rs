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

mod pred_stats_scatter_src;
mod special_bessel_cheb_src;

pub(crate) use pred_stats_scatter_src::{
    DROPIN_PRED_SRC, ISCLOSE_SRC, LOGICAL_XOR_SRC, NAN_REDUCE_SRC, ORDER_STATS_SRC,
    SCATTER_REDUCE_SRC,
};
pub(crate) use special_bessel_cheb_src::{
    DROPIN_CHEBYSHEV_SRC, DROPIN_SPECIAL_UNARY_SRC, SEGMENT_REDUCE_SRC,
};
