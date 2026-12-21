//! Elementary special scalar helpers, validators, and CPU tensor runners for special ops.

use std::f64::consts::PI;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, is_aligned_4, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_comp_special::{OrthoPolyKind, SpecialBinaryOp, SpecialUnaryOp};
use crate::TensorView;

use super::bessel_ortho_poly::{
    bessel_j0_f64, bessel_j1_f64, bessel_y0_f64, bessel_y1_f64, i0_f64, i0e_f64, i1_f64, i1e_f64,
    ortho_poly_i64_f64,
};
use super::gamma_erf_zeta::{
    erfcx_f64, gammainc_f64, gammaincc_f64, lgamma_f64, log_ndtr_f64, ndtr_f64, polygamma_f64,
    zeta_f64, LN_PI,
};

/// Computes elementwise entropy `entr(x)` (`x > 0 => -x*ln(x)`, `x == 0 => 0`, `x < 0 => -inf`).
#[inline]
pub fn entr_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        if x.is_infinite() {
            f64::NEG_INFINITY
        } else {
            -x * x.ln()
        }
    } else if x == 0.0 {
        0.0
    } else {
        f64::NEG_INFINITY
    }
}

/// Computes overflow-safe logistic sigmoid `expit(x) = 1 / (1 + exp(-x))`.
#[inline]
pub fn expit_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Computes normalized `sinc(x) = sin(pi * x) / (pi * x)` with Taylor expansion for `|x| < 1e-4`.
#[inline]
pub fn sinc_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < 1.0e-4 {
        let px = PI * x;
        let px2 = px * px;
        1.0 - px2 / 6.0 + (px2 * px2) / 120.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Computes scalar `logit(x, eps)` after `eps` has been validated in `[0.0, 0.5]`.
#[inline]
pub fn logit_f64(x: f64, eps: Option<f64>) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let p = match eps {
        Some(e) => x.clamp(e, 1.0 - e),
        None => x,
    };
    if !(0.0..=1.0).contains(&p) {
        f64::NAN
    } else if p == 0.0 {
        f64::NEG_INFINITY
    } else if p == 1.0 {
        f64::INFINITY
    } else if p < 0.5 {
        p.ln() - (-p).ln_1p()
    } else {
        (p / (1.0 - p)).ln()
    }
}

/// Computes multivariate log-gamma `multigammaln(x, p)` for `p >= 1`.
#[inline]
pub fn multigammaln_f64(x: f64, p: usize) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let pf = p as f64;
    let mut sum = 0.25 * pf * (pf - 1.0) * LN_PI;
    for j in 0..p {
        sum += lgamma_f64(x - 0.5 * (j as f64));
    }
    sum
}

/// Computes `xlogy(a, b)`: `0.0` if `a == 0 && !b.is_nan()`, else `a * ln(b)`.
#[inline]
pub fn xlogy_f64(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::NAN
    } else if a == 0.0 {
        0.0
    } else {
        a * b.ln()
    }
}

/// Computes `xlog1py(a, b)`: `0.0` if `a == 0 && !b.is_nan()`, else `a * ln1p(b)`.
#[inline]
pub fn xlog1py_f64(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::NAN
    } else if a == 0.0 {
        0.0
    } else {
        a * b.ln_1p()
    }
}

/// Applies a [`SpecialUnaryOp`] to a double-precision scalar.
#[inline]
pub fn apply_special_unary_f64(op: SpecialUnaryOp, x: f64) -> f64 {
    match op {
        SpecialUnaryOp::Entr => entr_f64(x),
        SpecialUnaryOp::Expit => expit_f64(x),
        SpecialUnaryOp::Exp2 => x.exp2(),
        SpecialUnaryOp::Erfcx => erfcx_f64(x),
        SpecialUnaryOp::Ndtr => ndtr_f64(x),
        SpecialUnaryOp::LogNdtr => log_ndtr_f64(x),
        SpecialUnaryOp::Sinc => sinc_f64(x),
        SpecialUnaryOp::I0 => i0_f64(x),
        SpecialUnaryOp::I0e => i0e_f64(x),
        SpecialUnaryOp::I1 => i1_f64(x),
        SpecialUnaryOp::I1e => i1e_f64(x),
        SpecialUnaryOp::BesselJ0 => bessel_j0_f64(x),
        SpecialUnaryOp::BesselJ1 => bessel_j1_f64(x),
        SpecialUnaryOp::BesselY0 => bessel_y0_f64(x),
        SpecialUnaryOp::BesselY1 => bessel_y1_f64(x),
    }
}

/// Applies a [`SpecialBinaryOp`] to a pair of double-precision scalars.
#[inline]
pub fn apply_special_binary_f64(op: SpecialBinaryOp, a: f64, b: f64) -> f64 {
    match op {
        SpecialBinaryOp::Xlogy => xlogy_f64(a, b),
        SpecialBinaryOp::Xlog1py => xlog1py_f64(a, b),
        SpecialBinaryOp::Gammainc => gammainc_f64(a, b),
        SpecialBinaryOp::Gammaincc => gammaincc_f64(a, b),
        SpecialBinaryOp::Zeta => zeta_f64(a, b),
    }
}

/// Validates optional `eps` parameter for `logit` (must lie in `[0.0, 0.5]`).
#[inline]
pub(crate) fn validate_logit_eps(eps: Option<f64>) -> FireResult<()> {
    if let Some(e) = eps {
        if e.is_nan() || !(0.0..=0.5).contains(&e) {
            return Err(FireError::InvalidArgument(format!(
                "special_logit: eps must be in [0.0, 0.5], got {e}"
            )));
        }
    }
    Ok(())
}

/// Validates dimension parameter `p >= 1` for `multigammaln`.
#[inline]
pub(crate) fn validate_multigammaln_p(p: usize) -> FireResult<()> {
    if p < 1 {
        return Err(FireError::InvalidArgument(
            "special_multigammaln: dimension p must be >= 1".into(),
        ));
    }
    Ok(())
}

/// Validates integer degree dtype (`I32`, `I64`, `I8`, `U8`) for orthogonal polynomial kernels.
#[inline]
pub(crate) fn ensure_ortho_degree_dtype(dtype: DType) -> FireResult<()> {
    match dtype {
        DType::I32 | DType::I64 | DType::I8 | DType::U8 => Ok(()),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: degree tensor n must have integer dtype (I32/I64/I8/U8), got {other}"
        ))),
    }
}

/// Reads an integer element (`I32`, `I64`, `I8`, `U8`) at `elem_idx` as `i64` with bounds checks.
#[inline]
fn read_int_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<i64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} overflows byte offset in special_ortho_poly"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} overflows byte end in special_ortho_poly"
        ))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Integer element index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::I32 => Ok(i64::from(i32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ])),
        DType::I8 => Ok(i64::from(bytes[start] as i8)),
        DType::U8 => Ok(i64::from(bytes[start])),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: unsupported integer dtype {other}"
        ))),
    }
}

/// Shared unary elementwise runner evaluating `f` in `f64` precision across all floating dtypes.
fn map_unary_f64<F>(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    op_name: &str,
    f: F,
) -> FireResult<PooledCpuBuffer>
where
    F: Fn(f64) -> f64,
{
    ensure_float_dtype(x.dtype, op_name)?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op_name}: output byte size overflows usize"))
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if x.dtype == DType::F32 && is_aligned_4(src_buf) {
        let src = src_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        if x.is_contiguous() {
            let end = x
                .offset
                .checked_add(numel)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "{op_name}: contiguous slice {}..{} exceeds storage length {}",
                    x.offset,
                    end,
                    src.len()
                )));
            }
            for (o, &v) in dst.iter_mut().zip(&src[x.offset..end]) {
                *o = f(f64::from(v)) as f32;
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let idx = x.strides.offset_for_flat(x.shape, x.offset, flat);
                let v = *src.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "{op_name}: strided index {idx} out of bounds for length {}",
                        src.len()
                    ))
                })?;
                *o = f(f64::from(v)) as f32;
            }
        }
        return Ok(out);
    }

    let src_bytes = src_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let contiguous = x.is_contiguous();
    for flat in 0..numel {
        let idx = if contiguous {
            x.offset
                .checked_add(flat)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let v = read_f64_at(src_bytes, x.dtype, idx)?;
        write_f64_at(dst_bytes, x.dtype, flat, f(v))?;
    }
    Ok(out)
}

/// Runs a [`SpecialUnaryOp`] on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_unary(
    pool: &Arc<CpuSlabPool>,
    op: SpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    map_unary_f64(pool, x, "special_unary", |v| apply_special_unary_f64(op, v))
}

/// Runs `logit(x, eps)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_logit(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    eps: Option<f64>,
) -> FireResult<PooledCpuBuffer> {
    validate_logit_eps(eps)?;
    map_unary_f64(pool, x, "special_logit", |v| logit_f64(v, eps))
}

/// Runs `polygamma(n, x)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_polygamma(
    pool: &Arc<CpuSlabPool>,
    n: usize,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    map_unary_f64(pool, x, "special_polygamma", |v| polygamma_f64(n, v))
}

/// Runs `multigammaln(x, p)` on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_multigammaln(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    p: usize,
) -> FireResult<PooledCpuBuffer> {
    validate_multigammaln_p(p)?;
    map_unary_f64(pool, x, "special_multigammaln", |v| multigammaln_f64(v, p))
}

/// Runs a broadcasted [`SpecialBinaryOp`] on CPU across any floating-point dtype and strided layout.
pub(crate) fn run_special_binary(
    pool: &Arc<CpuSlabPool>,
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "special_binary: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "special_binary")?;
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel.checked_mul(a.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("special_binary: output byte size overflows usize".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    if a.dtype == DType::F32 && is_aligned_4(a_buf) && is_aligned_4(b_buf) {
        let a_s = a_buf.as_f32_slice();
        let b_s = b_buf.as_f32_slice();
        let dst = out.as_f32_mut_slice();
        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();
        if dense_same_shape {
            let a_end = a.offset.checked_add(numel).ok_or_else(|| {
                FireError::OutOfBounds("special_binary: LHS offset overflow".into())
            })?;
            let b_end = b.offset.checked_add(numel).ok_or_else(|| {
                FireError::OutOfBounds("special_binary: RHS offset overflow".into())
            })?;
            if a_end > a_s.len() || b_end > b_s.len() {
                return Err(FireError::OutOfBounds(
                    "special_binary: contiguous view exceeds storage length".into(),
                ));
            }
            for ((o, &av), &bv) in dst
                .iter_mut()
                .zip(&a_s[a.offset..a_end])
                .zip(&b_s[b.offset..b_end])
            {
                *o = apply_special_binary_f64(op, f64::from(av), f64::from(bv)) as f32;
            }
        } else {
            for (flat, o) in dst.iter_mut().enumerate() {
                let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
                let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
                let av = *a_s.get(ia).ok_or_else(|| {
                    FireError::OutOfBounds(format!("special_binary: LHS index {ia} out of bounds"))
                })?;
                let bv = *b_s.get(ib).ok_or_else(|| {
                    FireError::OutOfBounds(format!("special_binary: RHS index {ib} out of bounds"))
                })?;
                *o = apply_special_binary_f64(op, f64::from(av), f64::from(bv)) as f32;
            }
        }
        return Ok(out);
    }

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    for flat in 0..numel {
        let ia = a_strides.offset_for_flat(out_shape, a.offset, flat);
        let ib = b_strides.offset_for_flat(out_shape, b.offset, flat);
        let av = read_f64_at(a_bytes, a.dtype, ia)?;
        let bv = read_f64_at(b_bytes, b.dtype, ib)?;
        write_f64_at(
            dst_bytes,
            a.dtype,
            flat,
            apply_special_binary_f64(op, av, bv),
        )?;
    }
    Ok(out)
}

/// Runs a broadcasted orthogonal polynomial evaluation (`deriv = false`) or exact division-free
/// derivative (`deriv = true`) on CPU, returning `0.0` elementwise for `n < 0` per PyTorch.
pub(crate) fn run_special_ortho_poly(
    pool: &Arc<CpuSlabPool>,
    kind: OrthoPolyKind,
    x: TensorView<'_>,
    n_view: TensorView<'_>,
    out_shape: &Shape,
    deriv: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "special_ortho_poly")?;
    ensure_ortho_degree_dtype(n_view.dtype)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&n_view)?;
    let x_strides = x.strides.expand(x.shape, out_shape)?;
    let n_strides = n_view.strides.expand(n_view.shape, out_shape)?;

    let numel = out_shape.numel();
    let out_bytes = numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("special_ortho_poly: output byte size overflows usize".into())
    })?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let x_bytes = x_buf.as_slice();
    let n_bytes = n_buf.as_slice();
    let dst_bytes = out.as_mut_slice();
    let hermite_limit: i64 = if x.dtype == DType::F64 { 512 } else { 128 };
    for flat in 0..numel {
        let ix = x_strides.offset_for_flat(out_shape, x.offset, flat);
        let in_idx = n_strides.offset_for_flat(out_shape, n_view.offset, flat);
        let nv = read_int_at(n_bytes, n_view.dtype, in_idx)?;
        let res = if nv < 0 {
            0.0
        } else {
            let xv = read_f64_at(x_bytes, x.dtype, ix)?;
            ortho_poly_i64_f64(kind, xv, nv, deriv, hermite_limit)
        };
        write_f64_at(dst_bytes, x.dtype, flat, res)?;
    }
    Ok(out)
}
