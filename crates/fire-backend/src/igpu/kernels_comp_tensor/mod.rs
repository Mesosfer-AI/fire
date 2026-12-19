//! Native OpenCL 1.2/3.0 iGPU kernels (`cpu_fallback_ops == 0`) for
//! `cdist` (fwd+bwd), `searchsorted`, `histc`, `histogram`, `isin`, `cummax`/`cummin` (fwd+bwd),
//! `logcumsumexp` (fwd+bwd), `CompFloatBinaryOp`, `frexp`, `ldexp`, `CompIntBinaryOp`, and
//! `bitwise_not` across `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.

mod ops;
mod sources;

use fire_types::{DType, FireError, FireResult};

use crate::cpu::comp_tensor_ops::f64_to_exact_i64;

/// Unified OpenCL scalar dtype code matching `load_elem`/`store_elem` (`0..=2`) and
/// integer/bool helpers (`3..=7`, `10..=13`):
/// `0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 10=I16, 11=U16, 12=U32, 13=U64`.
#[inline]
pub(crate) fn igpu_scalar_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I8 => Ok(4),
        DType::U8 => Ok(5),
        DType::Bool => Ok(6),
        DType::I64 => Ok(7),
        DType::I16 => Ok(10),
        DType::U16 => Ok(11),
        DType::U32 => Ok(12),
        DType::U64 => Ok(13),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU kernel requires F32/F16/BF16/I8/U8/I16/U16/I32/U32/I64/U64/Bool, got {other}"
        ))),
    }
}

#[inline]
pub(crate) fn is_igpu_native_scalar(dtype: DType) -> bool {
    matches!(
        dtype,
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
            | DType::U64
            | DType::Bool
    )
}

/// Returns `true` iff `[lo, hi]` and its span `hi - lo` fit losslessly in finite positive `f32`.
#[inline]
pub(crate) fn f32_range_fits(lo: f64, hi: f64) -> bool {
    if lo.abs() > f64::from(f32::MAX) || hi.abs() > f64::from(f32::MAX) {
        return false;
    }
    let lo32 = lo as f32;
    let hi32 = hi as f32;
    lo32.is_finite() && hi32.is_finite() && (hi32 - lo32).is_finite() && (hi32 - lo32) > 0.0
}

/// Returns `true` iff `histc(dtype, min, max)` can execute natively on OpenCL iGPU without
/// `I32`/`I64` -> `f32` truncation or `f64` -> `f32` range bound overflow.
#[inline]
pub(crate) fn is_igpu_native_histc(dtype: DType, min: f64, max: f64) -> bool {
    if crate::dispatch_ext::is_igpu_native_float(dtype) {
        return min == max || f32_range_fits(min, max);
    }
    if dtype.is_integer() {
        if min == max {
            return true;
        }
        if dtype == DType::U64 {
            return min >= 0.0
                && max >= 0.0
                && min.fract() == 0.0
                && max.fract() == 0.0
                && max < 18_446_744_073_709_551_616.0;
        }
        if f64_to_exact_i64(min).is_some() && f64_to_exact_i64(max).is_some() {
            return true;
        }
        return matches!(dtype, DType::I8 | DType::U8 | DType::I16 | DType::U16)
            && f32_range_fits(min, max);
    }
    false
}

/// Returns `true` iff `histogram`'s optional explicit `range` fits in finite `f32` bounds.
#[inline]
pub(crate) fn is_igpu_native_histogram_range(range: Option<(f64, f64)>) -> bool {
    match range {
        None => true,
        Some((rmin, rmax)) => {
            let (lo, hi) = if rmin == rmax {
                (rmin - 0.5, rmax + 0.5)
            } else {
                (rmin, rmax)
            };
            f32_range_fits(lo, hi)
        }
    }
}

/// Checks if two dtypes can be compared natively in `searchsorted`/`isin` on OpenCL iGPU
/// without losing `I64`/`I32` precision (both int/bool -> exact `long`; both float -> exact `float`;
/// mixed int/float -> exact `cmp_i64_f32` without casting integers to `float`).
#[inline]
pub(crate) fn is_igpu_native_compare_pair(a: DType, b: DType) -> bool {
    is_igpu_native_scalar(a) && is_igpu_native_scalar(b)
}
