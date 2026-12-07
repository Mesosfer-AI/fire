#![forbid(unsafe_code)]
//! Wave 12 CPU kernels for complex inverse hyperbolic math, numerically stable reductions
//! (`logsumexp`, `amax`/`amin` + tie-splitting backward, `prod` + prefix-suffix backward,
//! `count_nonzero`), fused multiply/divide-add (`addcmul`, `addcdiv`), vector `cross`, and
//! `fill_diagonal`.
//!
//! All scalar computations run in IEEE-754 double precision (`f64`), 64-bit wrapping integers
//! (`i64`), or double-precision complex arithmetic (`C128`), with zero `unsafe` code and zero
//! panics in production paths.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::{
    ensure_float_dtype, materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_surface::axis_layout;
use crate::TensorView;

// ============================================================================
// Internal Double-Precision Complex Arithmetic (`C128`)
// ============================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct C128 {
    re: f64,
    im: f64,
}

impl C128 {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Overflow-safe complex division (Smith's algorithm with IEEE-754 infinity handling).
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if (rhs.re.is_infinite() || rhs.im.is_infinite())
            && self.re.is_finite()
            && self.im.is_finite()
        {
            let c = if rhs.re.is_infinite() {
                1.0f64.copysign(rhs.re)
            } else {
                0.0
            };
            let d = if rhs.im.is_infinite() {
                1.0f64.copysign(rhs.im)
            } else {
                0.0
            };
            return Self::new(
                0.0 * (self.re * c + self.im * d),
                0.0 * (self.im * c - self.re * d),
            );
        }
        if rhs.re.abs() >= rhs.im.abs() {
            if rhs.re == 0.0 {
                return Self::new(self.re / 0.0, self.im / 0.0);
            }
            let r = rhs.im / rhs.re;
            let d = rhs.re + rhs.im * r;
            Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = rhs.re / rhs.im;
            let d = rhs.im + rhs.re * r;
            Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }

    /// Principal complex square root (`Re(sqrt(w)) >= 0`, branch cut along negative real axis)
    /// preserving signed zero in the imaginary component and avoiding overflow/cancellation.
    #[inline]
    fn sqrt(self) -> Self {
        if self.im.is_infinite() {
            return Self::new(f64::INFINITY, self.im);
        }
        if self.re.is_infinite() {
            if self.re < 0.0 {
                return Self::new(0.0, f64::INFINITY.copysign(self.im));
            }
            return Self::new(f64::INFINITY, 0.0f64.copysign(self.im));
        }
        if self.re.is_nan() || self.im.is_nan() {
            return Self::new(f64::NAN, f64::NAN);
        }
        if self.re == 0.0 && self.im == 0.0 {
            return Self::new(0.0, self.im);
        }
        let r = self.re.hypot(self.im);
        if r.is_infinite() {
            let scaled = Self::new(0.25 * self.re, 0.25 * self.im).sqrt();
            return Self::new(2.0 * scaled.re, 2.0 * scaled.im);
        }
        if r > 0.0 && r < f64::MIN_POSITIVE {
            let up = 2.0_f64.powi(108);
            let down = 2.0_f64.powi(-54);
            let scaled = Self::new(self.re * up, self.im * up).sqrt();
            return Self::new(scaled.re * down, scaled.im * down);
        }
        if self.re >= 0.0 {
            let t = (0.5 * r + 0.5 * self.re).sqrt();
            Self::new(t, self.im / (2.0 * t))
        } else {
            let t = (0.5 * r - 0.5 * self.re).sqrt();
            Self::new(self.im.abs() / (2.0 * t), t.copysign(self.im))
        }
    }
}

/// Principal complex `acosh(z)` matching C99 `cacosh` / PyTorch `torch.acosh`.
///
/// Uses Kahan's branch-cut-exact, cancellation-free formulation:
/// `s1 = sqrt(z + 1)`, `s2 = sqrt(z - 1)`,
/// `Re(acosh(z)) = asinh(s1.re * s2.re + s1.im * s2.im)`,
/// `Im(acosh(z)) = 2 * atan2(s2.im, s1.re)`.
#[inline]
fn complex_acosh(z: C128) -> C128 {
    if z.re.is_nan() || z.im.is_nan() {
        if z.re.is_infinite() || z.im.is_infinite() {
            return C128::new(f64::INFINITY, f64::NAN);
        }
        return C128::new(f64::NAN, f64::NAN);
    }
    if z.re.is_infinite() {
        let im = if z.im.is_infinite() {
            if z.re < 0.0 {
                (3.0 * FRAC_PI_4).copysign(z.im)
            } else {
                FRAC_PI_4.copysign(z.im)
            }
        } else if z.re < 0.0 {
            PI.copysign(z.im)
        } else {
            0.0f64.copysign(z.im)
        };
        return C128::new(f64::INFINITY, im);
    }
    if z.im.is_infinite() {
        return C128::new(f64::INFINITY, FRAC_PI_2.copysign(z.im));
    }
    if z.re.abs() > 1.0e150 || z.im.abs() > 1.0e150 {
        let re = (0.5 * z.re).hypot(0.5 * z.im).ln() + 2.0 * LN_2;
        let im = z.im.atan2(z.re);
        return C128::new(re, im);
    }
    let s1 = C128::new(z.re + 1.0, z.im).sqrt();
    let s2 = C128::new(z.re - 1.0, z.im).sqrt();
    let re = (s1.re * s2.re + s1.im * s2.im).asinh();
    let im = 2.0 * s2.im.atan2(s1.re);
    C128::new(re, im)
}

/// Principal complex `asinh(z)` matching C99 `casinh` / PyTorch `torch.asinh`.
///
/// Exploits odd and conjugate symmetries to evaluate in Quadrant I (`ax = |Re(z)|`, `ay = |Im(z)|`)
/// via Kahan's cancellation-free `s1 = sqrt((1 - ay) + i*ax)`, `s2 = sqrt((1 + ay) - i*ax)`,
/// then restores signs with `copysign`.
#[inline]
fn complex_asinh(z: C128) -> C128 {
    if z.re.is_nan() || z.im.is_nan() {
        if z.re.is_infinite() {
            return C128::new(z.re, f64::NAN);
        }
        if z.im.is_infinite() {
            return C128::new(f64::INFINITY, f64::NAN);
        }
        if z.re.is_nan() && z.im == 0.0 {
            return C128::new(f64::NAN, z.im);
        }
        return C128::new(f64::NAN, f64::NAN);
    }
    if z.re.is_infinite() {
        let im = if z.im.is_infinite() {
            FRAC_PI_4.copysign(z.im)
        } else {
            0.0f64.copysign(z.im)
        };
        return C128::new(z.re, im);
    }
    if z.im.is_infinite() {
        return C128::new(f64::INFINITY.copysign(z.re), FRAC_PI_2.copysign(z.im));
    }
    let ax = z.re.abs();
    let ay = z.im.abs();
    let (u, v) = if ax > 1.0e150 || ay > 1.0e150 {
        let u = (0.5 * ax).hypot(0.5 * ay).ln() + 2.0 * LN_2;
        let v = ay.atan2(ax);
        (u, v)
    } else {
        let s1 = C128::new(1.0 - ay, ax).sqrt();
        let s2 = C128::new(1.0 + ay, -ax).sqrt();
        let u = (s1.im * s2.re - s1.re * s2.im).asinh();
        let v = ay.atan2(s1.re * s2.re - s1.im * s2.im);
        (u, v)
    };
    C128::new(u.copysign(z.re), v.copysign(z.im))
}

/// Principal complex `atanh(z) = 0.5 * (ln(1 + z) - ln(1 - z))` matching C99 `catanh` /
/// PyTorch `torch.atanh`.
#[inline]
fn complex_atanh(z: C128) -> C128 {
    if z.im.is_infinite() {
        return C128::new(0.0f64.copysign(z.re), FRAC_PI_2.copysign(z.im));
    }
    if z.re.is_infinite() {
        let im = if z.im.is_nan() {
            f64::NAN
        } else {
            FRAC_PI_2.copysign(z.im)
        };
        return C128::new(0.0f64.copysign(z.re), im);
    }
    if z.re.is_nan() || z.im.is_nan() {
        if z.re == 0.0 {
            return C128::new(z.re, f64::NAN);
        }
        return C128::new(f64::NAN, f64::NAN);
    }
    let ax = z.re.abs();
    let ay = z.im.abs();
    let (u, v) = if ax > 1.0e100 || ay > 1.0e100 {
        let s = ax.max(ay);
        let sx = ax / s;
        let sy = ay / s;
        let u = (sx / (sx * sx + sy * sy)) / s;
        (u, FRAC_PI_2)
    } else if ax == 1.0 {
        if ay == 0.0 {
            (f64::INFINITY, 0.0)
        } else {
            let u = 0.5 * (2.0f64.hypot(ay).ln() - ay.ln());
            let v = 0.5 * (2.0 * ay).atan2(-(ay * ay));
            (u, v)
        }
    } else {
        let one_minus_x = 1.0 - ax;
        let ay2 = ay * ay;
        let denom = one_minus_x * one_minus_x + ay2;
        let u = 0.25 * (4.0 * ax / denom).ln_1p();
        let v = 0.5 * (2.0 * ay).atan2(one_minus_x * (1.0 + ax) - ay2);
        (u, v)
    };
    C128::new(u.copysign(z.re), v.copysign(z.im))
}

// ============================================================================
// Shared Validation & Bounds-Checked Scalar Codec Helpers
// ============================================================================

#[inline]
fn checked_out_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
fn checked_elem_range(
    elem_idx: usize,
    elem_size: usize,
    buf_len: usize,
    op: &str,
) -> FireResult<(usize, usize)> {
    let start = elem_idx.checked_mul(elem_size).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: element index {elem_idx} overflow"))
    })?;
    let end = start
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element end {elem_idx} overflow")))?;
    if end > buf_len {
        return Err(FireError::OutOfBounds(format!(
            "{op}: element index {elem_idx} (bytes {start}..{end}) out of bounds for {buf_len} bytes"
        )));
    }
    Ok((start, end))
}

#[inline]
fn checked_axis_offset(base: usize, k: usize, axis_stride: usize, op: &str) -> FireResult<usize> {
    let delta = k.checked_mul(axis_stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "{op}: axis step {k} * stride {axis_stride} overflow"
        ))
    })?;
    base.checked_add(delta)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: axis offset overflow")))
}

#[inline]
fn view_elem_offset(view: &TensorView<'_>, flat: usize, op: &str) -> FireResult<usize> {
    if view.is_contiguous() {
        return view
            .offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element offset overflow")));
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if strides.len() != dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: strides rank {} does not match shape {} rank {}",
            strides.len(),
            view.shape,
            dims.len()
        )));
    }
    let mut rem = flat;
    let mut pos = view.offset;
    for d in (0..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = rem % sz;
            rem /= sz;
            let delta = coord
                .checked_mul(strides[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: stride offset overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: element offset overflow")))?;
        }
    }
    Ok(pos)
}

#[inline]
fn slice_base_offset(
    shape: &Shape,
    strides: &Strides,
    storage_offset: usize,
    dim: usize,
    mut o: usize,
    mut i: usize,
    op: &str,
) -> FireResult<usize> {
    let dims = shape.dims();
    let s = strides.as_slice();
    if s.len() != dims.len() || dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid dimension {dim} or strides rank {} for shape {shape}",
            s.len()
        )));
    }
    let mut pos = storage_offset;
    for d in (0..dim).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = o % sz;
            o /= sz;
            let delta = coord
                .checked_mul(s[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: outer stride overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: outer offset overflow")))?;
        }
    }
    for d in (dim + 1..dims.len()).rev() {
        let sz = dims[d];
        if sz > 0 {
            let coord = i % sz;
            i /= sz;
            let delta = coord
                .checked_mul(s[d])
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: inner stride overflow")))?;
            pos = pos
                .checked_add(delta)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: inner offset overflow")))?;
        }
    }
    Ok(pos)
}

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: strides rank {} does not match shape {} rank {}",
            view.strides.as_slice().len(),
            view.shape,
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn ensure_real_scalar_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if dtype.is_floating_point() || dtype.is_integer() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires a real numeric or Bool dtype, got {dtype}"
        )))
    }
}

#[inline]
fn read_i128_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<i128> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => Ok(i128::from(i64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::U64 => Ok(i128::from(u64::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
            bytes[s + 4],
            bytes[s + 5],
            bytes[s + 6],
            bytes[s + 7],
        ]))),
        DType::I32 => Ok(i128::from(i32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::U32 => Ok(i128::from(u32::from_le_bytes([
            bytes[s],
            bytes[s + 1],
            bytes[s + 2],
            bytes[s + 3],
        ]))),
        DType::I16 => Ok(i128::from(i16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::U16 => Ok(i128::from(u16::from_le_bytes([bytes[s], bytes[s + 1]]))),
        DType::I8 => Ok(i128::from(bytes[s] as i8)),
        DType::U8 => Ok(i128::from(bytes[s])),
        DType::Bool => Ok(i128::from(bytes[s] != 0)),
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_i128_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: i128,
    op: &str,
) -> FireResult<()> {
    let (s, e) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::I64 => bytes[s..e].copy_from_slice(&(val as i64).to_le_bytes()),
        DType::U64 => bytes[s..e].copy_from_slice(&(val as u64).to_le_bytes()),
        DType::I32 => bytes[s..e].copy_from_slice(&(val as i32).to_le_bytes()),
        DType::U32 => bytes[s..e].copy_from_slice(&(val as u32).to_le_bytes()),
        DType::I16 => bytes[s..e].copy_from_slice(&(val as i16).to_le_bytes()),
        DType::U16 => bytes[s..e].copy_from_slice(&(val as u16).to_le_bytes()),
        DType::I8 => bytes[s] = (val as i8) as u8,
        DType::U8 => bytes[s] = val as u8,
        DType::Bool => bytes[s] = u8::from(val != 0),
        _ => {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected integer or Bool dtype, got {dtype}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn read_complex_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<C128> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([bytes[s], bytes[s + 1], bytes[s + 2], bytes[s + 3]]);
            let im = f32::from_le_bytes([bytes[s + 4], bytes[s + 5], bytes[s + 6], bytes[s + 7]]);
            Ok(C128::new(f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[s + 8],
                bytes[s + 9],
                bytes[s + 10],
                bytes[s + 11],
                bytes[s + 12],
                bytes[s + 13],
                bytes[s + 14],
                bytes[s + 15],
            ]);
            Ok(C128::new(re, im))
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected Complex64 or Complex128 dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_complex_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: C128,
    op: &str,
) -> FireResult<()> {
    let (s, _) = checked_elem_range(elem_idx, dtype.byte_size(), bytes.len(), op)?;
    match dtype {
        DType::Complex64 => {
            bytes[s..s + 4].copy_from_slice(&(val.re as f32).to_le_bytes());
            bytes[s + 4..s + 8].copy_from_slice(&(val.im as f32).to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            bytes[s..s + 8].copy_from_slice(&val.re.to_le_bytes());
            bytes[s + 8..s + 16].copy_from_slice(&val.im.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "{op}: expected Complex64 or Complex128 dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn is_nonzero_at(bytes: &[u8], dtype: DType, elem_idx: usize, op: &str) -> FireResult<bool> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            Ok(read_f64_at(bytes, dtype, elem_idx)? != 0.0)
        }
        DType::I64
        | DType::I32
        | DType::I16
        | DType::I8
        | DType::U64
        | DType::U32
        | DType::U16
        | DType::U8
        | DType::Bool => Ok(read_i128_at(bytes, dtype, elem_idx, op)? != 0),
        DType::Complex64 | DType::Complex128 => {
            let z = read_complex_at(bytes, dtype, elem_idx, op)?;
            Ok(z.re != 0.0 || z.im != 0.0)
        }
    }
}

#[inline]
fn write_scalar_f64_as_dtype(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    val: f64,
    op: &str,
) -> FireResult<()> {
    match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            write_f64_at(bytes, dtype, elem_idx, val)
        }
        DType::U64 => write_i128_at(bytes, DType::U64, elem_idx, i128::from(val as u64), op),
        DType::I64 | DType::I32 | DType::I16 | DType::I8 | DType::U32 | DType::U16 | DType::U8 => {
            write_i128_at(bytes, dtype, elem_idx, i128::from(val as i64), op)
        }
        DType::Bool => write_i128_at(bytes, DType::Bool, elem_idx, i128::from(val != 0.0), op),
        DType::Complex64 | DType::Complex128 => {
            write_complex_at(bytes, dtype, elem_idx, C128::new(val, 0.0), op)
        }
    }
}

#[inline]
fn validate_reduced_view_shape(
    view_shape: &Shape,
    x_shape: &Shape,
    dim: usize,
    role: &str,
    op: &str,
) -> FireResult<()> {
    let keep_shape = reduce_output_shape(x_shape, dim, true)?;
    let drop_shape = reduce_output_shape(x_shape, dim, false)?;
    if view_shape == &keep_shape || view_shape == &drop_shape {
        Ok(())
    } else {
        Err(FireError::ShapeMismatch(format!(
            "{op}: {role} shape {view_shape} does not match reduced shape {keep_shape} or {drop_shape} for input {x_shape} along dim {dim}"
        )))
    }
}

// ============================================================================
// 1. Complex Inverse Hyperbolic Ops (`acosh`, `asinh`, `atanh`)
// ============================================================================

/// Evaluates principal-branch complex inverse hyperbolic functions elementwise on `Complex64` or
/// `Complex128` tensors (`op`: `0 = acosh`, `1 = asinh`, `2 = atanh`).
pub fn run_complex_inv_hyperbolic(
    pool: &Arc<CpuSlabPool>,
    op: u32,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if op > 2 {
        return Err(FireError::InvalidArgument(format!(
            "complex_inv_hyperbolic: unknown op code {op} (expected 0=acosh, 1=asinh, 2=atanh)"
        )));
    }
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex_inv_hyperbolic requires Complex64 or Complex128 dtype, got {}",
            x.dtype
        )));
    }
    validate_view_strides(&x, "complex_inv_hyperbolic")?;
    let src_buf = require_cpu_buf(&x)?;
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(numel, x.dtype, "complex_inv_hyperbolic")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let src = src_buf.as_slice();
    let dst = out.as_mut_slice();
    for flat in 0..numel {
        let idx = view_elem_offset(&x, flat, "complex_inv_hyperbolic")?;
        let z = read_complex_at(src, x.dtype, idx, "complex_inv_hyperbolic")?;
        let res = match op {
            0 => complex_acosh(z),
            1 => complex_asinh(z),
            _ => complex_atanh(z),
        };
        write_complex_at(dst, x.dtype, flat, res, "complex_inv_hyperbolic")?;
    }
    Ok(out)
}

// ============================================================================
// 2. Numerically Stable `logsumexp`
// ============================================================================

/// Computes `log(sum(exp(x), dim))` along `dim` in `f64` precision with max-shift stability,
/// NaN propagation, `-inf` on empty reduction axes, and `+/-inf` parity matching `torch.logsumexp`.
pub fn run_logsumexp(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "logsumexp")?;
    validate_view_strides(&x, "logsumexp")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "logsumexp")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let dst = out.as_mut_slice();
    if axis_len == 0 {
        for idx in 0..out_numel {
            write_f64_at(dst, x.dtype, idx, f64::NEG_INFINITY)?;
        }
        return Ok(out);
    }
    let axis_stride = x.strides.as_slice()[dim];
    let src = src_buf.as_slice();

    for o in 0..outer {
        for i in 0..inner {
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "logsumexp")?;
            let mut max_val = read_f64_at(src, x.dtype, base)?;
            for k in 1..axis_len {
                let off = checked_axis_offset(base, k, axis_stride, "logsumexp")?;
                let v = read_f64_at(src, x.dtype, off)?;
                if v.is_nan() || max_val.is_nan() {
                    max_val = f64::NAN;
                } else if v > max_val {
                    max_val = v;
                }
            }
            let res = if max_val.is_nan() || max_val.is_infinite() {
                max_val
            } else {
                let mut sum_exp = 0.0f64;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "logsumexp")?;
                    let v = read_f64_at(src, x.dtype, off)?;
                    sum_exp += (v - max_val).exp();
                }
                max_val + sum_exp.ln()
            };
            let out_idx = o * inner + i;
            write_f64_at(dst, x.dtype, out_idx, res)?;
        }
    }
    Ok(out)
}

// ============================================================================
// 3 & 4. NaN-Propagating `amax` and `amin`
// ============================================================================

fn run_amax_amin_impl(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_max: bool,
) -> FireResult<PooledCpuBuffer> {
    let op = if is_max { "amax" } else { "amin" };
    ensure_real_scalar_dtype(x.dtype, op)?;
    validate_view_strides(&x, op)?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let src = src_buf.as_slice();
    let dst = out.as_mut_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, op)?;
                let mut acc = read_f64_at(src, x.dtype, base)?;
                for k in 1..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, op)?;
                    let v = read_f64_at(src, x.dtype, off)?;
                    if v.is_nan() || acc.is_nan() {
                        acc = f64::NAN;
                    } else {
                        let replace = if is_max {
                            v > acc
                                || (v == 0.0
                                    && acc == 0.0
                                    && !v.is_sign_negative()
                                    && acc.is_sign_negative())
                        } else {
                            v < acc
                                || (v == 0.0
                                    && acc == 0.0
                                    && v.is_sign_negative()
                                    && !acc.is_sign_negative())
                        };
                        if replace {
                            acc = v;
                        }
                    }
                }
                write_f64_at(dst, x.dtype, o * inner + i, acc)?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, op)?;
                let mut acc = read_i128_at(src, x.dtype, base, op)?;
                for k in 1..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, op)?;
                    let v = read_i128_at(src, x.dtype, off, op)?;
                    if (is_max && v > acc) || (!is_max && v < acc) {
                        acc = v;
                    }
                }
                write_i128_at(dst, x.dtype, o * inner + i, acc, op)?;
            }
        }
    }
    Ok(out)
}

/// Computes the NaN-propagating maximum along `dim` for real numeric and `Bool` tensors.
pub fn run_amax(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    run_amax_amin_impl(pool, x, dim, keepdim, true)
}

/// Computes the NaN-propagating minimum along `dim` for real numeric and `Bool` tensors.
pub fn run_amin(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    run_amax_amin_impl(pool, x, dim, keepdim, false)
}

// ============================================================================
// 5. Tie-Splitting `amax` / `amin` Backward
// ============================================================================

/// Computes the exact tie-splitting backward gradient for `amax` and `amin` along `dim`.
///
/// Matches PyTorch `value_selecting_reduction_backward`: when `y` is `NaN` or `tie_count == 0`,
/// fills the entire reduced slice with `NaN` (even when `grad_out == 0.0`); otherwise writes
/// `share = grad_out / tie_count` to extrema (`x == y`) and `0.0 * share` to non-extrema.
/// Both `y` and `grad_out` may have either `keepdim=true` or `keepdim=false` shapes.
pub fn run_amax_amin_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "amax_amin_backward")?;
    if grad_out.dtype != x.dtype || y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "amax_amin_backward dtype mismatch: grad_out={}, x={}, y={}",
            grad_out.dtype, x.dtype, y.dtype
        )));
    }
    validate_view_strides(&x, "amax_amin_backward")?;
    validate_view_strides(&y, "amax_amin_backward")?;
    validate_view_strides(&grad_out, "amax_amin_backward")?;
    validate_reduced_view_shape(y.shape, x.shape, dim, "y", "amax_amin_backward")?;
    validate_reduced_view_shape(
        grad_out.shape,
        x.shape,
        dim,
        "grad_out",
        "amax_amin_backward",
    )?;

    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "amax_amin_backward: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let y_buf = require_cpu_buf(&y)?;

    let out_numel = x.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "amax_amin_backward")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let y_bytes = y_buf.as_slice();
    let dst = out.as_mut_slice();
    let mut slice_vals = vec![0.0f64; axis_len];

    for o in 0..outer {
        for i in 0..inner {
            let out_idx = o * inner + i;
            let y_val = read_f64_at(
                y_bytes,
                y.dtype,
                view_elem_offset(&y, out_idx, "amax_amin_backward")?,
            )?;
            let g_val = read_f64_at(
                g_bytes,
                grad_out.dtype,
                view_elem_offset(&grad_out, out_idx, "amax_amin_backward")?,
            )?;
            let base = slice_base_offset(
                x.shape,
                x.strides,
                x.offset,
                dim,
                o,
                i,
                "amax_amin_backward",
            )?;

            for (k, slot) in slice_vals.iter_mut().enumerate() {
                let off = checked_axis_offset(base, k, axis_stride, "amax_amin_backward")?;
                *slot = read_f64_at(x_bytes, x.dtype, off)?;
            }

            let mut tie_count = 0usize;
            if !y_val.is_nan() {
                for &xv in &slice_vals {
                    if xv == y_val {
                        tie_count += 1;
                    }
                }
            }

            if y_val.is_nan() || tie_count == 0 {
                for k in 0..axis_len {
                    let dst_flat = (o * axis_len + k) * inner + i;
                    write_f64_at(dst, x.dtype, dst_flat, f64::NAN)?;
                }
            } else {
                let share = g_val / (tie_count as f64);
                let non_tie = 0.0f64 * share;
                for (k, &xv) in slice_vals.iter().enumerate() {
                    let dst_flat = (o * axis_len + k) * inner + i;
                    let val = if xv == y_val { share } else { non_tie };
                    write_f64_at(dst, x.dtype, dst_flat, val)?;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 6. Product Reduction (`prod`)
// ============================================================================

/// Computes the product of elements along `dim` for real numeric and `Bool` tensors.
///
/// An empty reduction dimension (`x.shape.dims()[dim] == 0`) yields the multiplicative identity
/// (`1` / `1.0` / `true`), matching `torch.prod`.
pub fn run_prod(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<PooledCpuBuffer> {
    ensure_real_scalar_dtype(x.dtype, "prod")?;
    validate_view_strides(&x, "prod")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let src_buf = require_cpu_buf(&x)?;

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "prod")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let dst = out.as_mut_slice();
    if axis_len == 0 {
        if x.dtype.is_floating_point() {
            for idx in 0..out_numel {
                write_f64_at(dst, x.dtype, idx, 1.0)?;
            }
        } else {
            for idx in 0..out_numel {
                write_i128_at(dst, x.dtype, idx, 1, "prod")?;
            }
        }
        return Ok(out);
    }
    let axis_stride = x.strides.as_slice()[dim];
    let src = src_buf.as_slice();

    if x.dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1.0f64;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    acc *= read_f64_at(src, x.dtype, off)?;
                }
                write_f64_at(dst, x.dtype, o * inner + i, acc)?;
            }
        }
    } else if x.dtype == DType::Bool {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1i128;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    acc &= i128::from(read_i128_at(src, DType::Bool, off, "prod")? != 0);
                }
                write_i128_at(dst, DType::Bool, o * inner + i, acc, "prod")?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod")?;
                let mut acc = 1i128;
                for k in 0..axis_len {
                    let off = checked_axis_offset(base, k, axis_stride, "prod")?;
                    let v = read_i128_at(src, x.dtype, off, "prod")?;
                    acc = acc.wrapping_mul(v);
                }
                write_i128_at(dst, x.dtype, o * inner + i, acc, "prod")?;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 7. Zero-Safe Prefix-Suffix `prod` Backward
// ============================================================================

/// Computes the division-free backward gradient for `prod` along `dim` using prefix-suffix
/// products in `f64`, remaining exact with zero, one, or multiple zero entries along the axis.
pub fn run_prod_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(x.dtype, "prod_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "prod_backward dtype mismatch: grad_out={}, x={}",
            grad_out.dtype, x.dtype
        )));
    }
    validate_view_strides(&x, "prod_backward")?;
    validate_view_strides(&grad_out, "prod_backward")?;
    validate_reduced_view_shape(grad_out.shape, x.shape, dim, "grad_out", "prod_backward")?;

    let g_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;

    let out_numel = x.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(out_numel, x.dtype, "prod_backward")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok(out);
    }

    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
    let axis_stride = x.strides.as_slice()[dim];

    let g_bytes = g_buf.as_slice();
    let x_bytes = x_buf.as_slice();
    let dst = out.as_mut_slice();

    let mut slice_vals = vec![0.0f64; axis_len];
    let mut prefix = vec![1.0f64; axis_len];
    let mut suffix = vec![1.0f64; axis_len];

    for o in 0..outer {
        for i in 0..inner {
            let out_idx = o * inner + i;
            let g_val = read_f64_at(
                g_bytes,
                grad_out.dtype,
                view_elem_offset(&grad_out, out_idx, "prod_backward")?,
            )?;
            let base = slice_base_offset(x.shape, x.strides, x.offset, dim, o, i, "prod_backward")?;

            for (k, slot) in slice_vals.iter_mut().enumerate() {
                let off = checked_axis_offset(base, k, axis_stride, "prod_backward")?;
                *slot = read_f64_at(x_bytes, x.dtype, off)?;
            }

            prefix[0] = 1.0;
            for k in 1..axis_len {
                prefix[k] = prefix[k - 1] * slice_vals[k - 1];
            }

            suffix[axis_len - 1] = 1.0;
            for k in (0..axis_len - 1).rev() {
                suffix[k] = suffix[k + 1] * slice_vals[k + 1];
            }

            for (k, (&p, &s)) in prefix.iter().zip(suffix.iter()).enumerate() {
                let gx = g_val * p * s;
                let dst_flat = (o * axis_len + k) * inner + i;
                write_f64_at(dst, x.dtype, dst_flat, gx)?;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 8. `count_nonzero` (All 17 DTypes -> `I64`)
// ============================================================================

/// Counts nonzero elements across the entire tensor (`dim == None`) or along a specific axis
/// (`dim == Some(d)`), supporting all 17 `DType` variants and always outputting `DType::I64`.
///
/// Matches PyTorch semantics: `NaN` counts as nonzero, `+/-0.0` counts as zero, and complex
/// elements count as nonzero iff `re != 0.0 || im != 0.0`.
pub fn run_count_nonzero(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: Option<usize>,
) -> FireResult<PooledCpuBuffer> {
    validate_view_strides(&x, "count_nonzero")?;
    let src_buf = require_cpu_buf(&x)?;
    let src = src_buf.as_slice();

    match dim {
        None => {
            let mut out = pool.alloc_zeroed(DType::I64.byte_size())?;
            let numel = x.shape.checked_numel()?;
            let mut count = 0i128;
            for flat in 0..numel {
                let idx = view_elem_offset(&x, flat, "count_nonzero")?;
                if is_nonzero_at(src, x.dtype, idx, "count_nonzero")? {
                    count += 1;
                }
            }
            write_i128_at(out.as_mut_slice(), DType::I64, 0, count, "count_nonzero")?;
            Ok(out)
        }
        Some(d) => {
            let out_shape = reduce_output_shape(x.shape, d, false)?;
            let out_numel = out_shape.checked_numel()?;
            let out_bytes = checked_out_bytes(out_numel, DType::I64, "count_nonzero")?;
            let mut out = pool.alloc_zeroed(out_bytes)?;
            if out_numel == 0 {
                return Ok(out);
            }
            let (outer, axis_len, inner) = axis_layout(x.shape, d)?;
            if axis_len == 0 {
                return Ok(out);
            }
            let axis_stride = x.strides.as_slice()[d];

            let dst = out.as_mut_slice();
            for o in 0..outer {
                for i in 0..inner {
                    let base =
                        slice_base_offset(x.shape, x.strides, x.offset, d, o, i, "count_nonzero")?;
                    let mut count = 0i128;
                    for k in 0..axis_len {
                        let off = checked_axis_offset(base, k, axis_stride, "count_nonzero")?;
                        if is_nonzero_at(src, x.dtype, off, "count_nonzero")? {
                            count += 1;
                        }
                    }
                    write_i128_at(dst, DType::I64, o * inner + i, count, "count_nonzero")?;
                }
            }
            Ok(out)
        }
    }
}

// ============================================================================
// 9 & 10. `addcmul` and `addcdiv`
// ============================================================================

fn validate_ternary_same_shape_dtype(
    input: &TensorView<'_>,
    tensor1: &TensorView<'_>,
    tensor2: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    if input.shape != tensor1.shape || input.shape != tensor2.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: all inputs must have identical shape, got input={}, tensor1={}, tensor2={}",
            input.shape, tensor1.shape, tensor2.shape
        )));
    }
    if input.dtype != tensor1.dtype || input.dtype != tensor2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: all inputs must have identical dtype, got input={}, tensor1={}, tensor2={}",
            input.dtype, tensor1.dtype, tensor2.dtype
        )));
    }
    validate_view_strides(input, op)?;
    validate_view_strides(tensor1, op)?;
    validate_view_strides(tensor2, op)?;
    Ok(())
}

/// Computes `input + value * tensor1 * tensor2` elementwise for float, integer, and complex
/// tensors of identical shape and dtype.
pub fn run_addcmul(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    tensor1: TensorView<'_>,
    tensor2: TensorView<'_>,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_ternary_same_shape_dtype(&input, &tensor1, &tensor2, "addcmul")?;
    let dtype = input.dtype;
    if !(dtype.is_floating_point() || dtype.is_integer() || dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "addcmul requires floating-point, integer, or complex dtype, got {dtype}"
        )));
    }

    let in_buf = require_cpu_buf(&input)?;
    let t1_buf = require_cpu_buf(&tensor1)?;
    let t2_buf = require_cpu_buf(&tensor2)?;

    let numel = input.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(numel, dtype, "addcmul")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let in_bytes = in_buf.as_slice();
    let t1_bytes = t1_buf.as_slice();
    let t2_bytes = t2_buf.as_slice();
    let dst = out.as_mut_slice();

    if dtype.is_floating_point() {
        for flat in 0..numel {
            let a = read_f64_at(in_bytes, dtype, view_elem_offset(&input, flat, "addcmul")?)?;
            let b = read_f64_at(
                t1_bytes,
                dtype,
                view_elem_offset(&tensor1, flat, "addcmul")?,
            )?;
            let c = read_f64_at(
                t2_bytes,
                dtype,
                view_elem_offset(&tensor2, flat, "addcmul")?,
            )?;
            write_f64_at(dst, dtype, flat, a + value * (b * c))?;
        }
    } else if dtype.is_integer() {
        let v = if dtype == DType::U64 && value >= 0.0 {
            i128::from(value as u64)
        } else {
            value as i128
        };
        for flat in 0..numel {
            let a = read_i128_at(
                in_bytes,
                dtype,
                view_elem_offset(&input, flat, "addcmul")?,
                "addcmul",
            )?;
            let b = read_i128_at(
                t1_bytes,
                dtype,
                view_elem_offset(&tensor1, flat, "addcmul")?,
                "addcmul",
            )?;
            let c = read_i128_at(
                t2_bytes,
                dtype,
                view_elem_offset(&tensor2, flat, "addcmul")?,
                "addcmul",
            )?;
            let res = a.wrapping_add(v.wrapping_mul(b.wrapping_mul(c)));
            write_i128_at(dst, dtype, flat, res, "addcmul")?;
        }
    } else {
        for flat in 0..numel {
            let a = read_complex_at(
                in_bytes,
                dtype,
                view_elem_offset(&input, flat, "addcmul")?,
                "addcmul",
            )?;
            let b = read_complex_at(
                t1_bytes,
                dtype,
                view_elem_offset(&tensor1, flat, "addcmul")?,
                "addcmul",
            )?;
            let c = read_complex_at(
                t2_bytes,
                dtype,
                view_elem_offset(&tensor2, flat, "addcmul")?,
                "addcmul",
            )?;
            let res = a.add(b.mul(c).scale(value));
            write_complex_at(dst, dtype, flat, res, "addcmul")?;
        }
    }
    Ok(out)
}

/// Computes `input + value * tensor1 / tensor2` elementwise for float and complex tensors of
/// identical shape and dtype.
pub fn run_addcdiv(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    tensor1: TensorView<'_>,
    tensor2: TensorView<'_>,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_ternary_same_shape_dtype(&input, &tensor1, &tensor2, "addcdiv")?;
    let dtype = input.dtype;
    if !(dtype.is_floating_point() || dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "addcdiv requires floating-point or complex dtype, got {dtype}"
        )));
    }

    let in_buf = require_cpu_buf(&input)?;
    let t1_buf = require_cpu_buf(&tensor1)?;
    let t2_buf = require_cpu_buf(&tensor2)?;

    let numel = input.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(numel, dtype, "addcdiv")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let in_bytes = in_buf.as_slice();
    let t1_bytes = t1_buf.as_slice();
    let t2_bytes = t2_buf.as_slice();
    let dst = out.as_mut_slice();

    if dtype.is_floating_point() {
        for flat in 0..numel {
            let a = read_f64_at(in_bytes, dtype, view_elem_offset(&input, flat, "addcdiv")?)?;
            let b = read_f64_at(
                t1_bytes,
                dtype,
                view_elem_offset(&tensor1, flat, "addcdiv")?,
            )?;
            let c = read_f64_at(
                t2_bytes,
                dtype,
                view_elem_offset(&tensor2, flat, "addcdiv")?,
            )?;
            write_f64_at(dst, dtype, flat, a + value * (b / c))?;
        }
    } else {
        for flat in 0..numel {
            let a = read_complex_at(
                in_bytes,
                dtype,
                view_elem_offset(&input, flat, "addcdiv")?,
                "addcdiv",
            )?;
            let b = read_complex_at(
                t1_bytes,
                dtype,
                view_elem_offset(&tensor1, flat, "addcdiv")?,
                "addcdiv",
            )?;
            let c = read_complex_at(
                t2_bytes,
                dtype,
                view_elem_offset(&tensor2, flat, "addcdiv")?,
                "addcdiv",
            )?;
            let res = a.add(b.div(c).scale(value));
            write_complex_at(dst, dtype, flat, res, "addcdiv")?;
        }
    }
    Ok(out)
}

// ============================================================================
// 11. 3-D Vector Cross Product (`cross`)
// ============================================================================

/// Computes the 3-D vector cross product `a x b` along `dim` (which must have size `3`).
///
/// Supports float, integer, and complex dtypes using un-conjugated complex multiplication
/// matching `torch.linalg.cross`.
pub fn run_cross(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    dim: usize,
) -> FireResult<PooledCpuBuffer> {
    if a.shape != b.shape {
        return Err(FireError::ShapeMismatch(format!(
            "cross: input shapes must match, got a={} and b={}",
            a.shape, b.shape
        )));
    }
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cross: input dtypes must match, got a={} and b={}",
            a.dtype, b.dtype
        )));
    }
    let dtype = a.dtype;
    if !(dtype.is_floating_point() || dtype.is_integer() || dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "cross requires floating-point, integer, or complex dtype, got {dtype}"
        )));
    }
    validate_view_strides(&a, "cross")?;
    validate_view_strides(&b, "cross")?;

    let dims = a.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} out of range for shape {}",
            a.shape
        )));
    }
    if dims[dim] != 3 {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} must have size 3, got {} for shape {}",
            dims[dim], a.shape
        )));
    }

    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let numel = a.shape.checked_numel()?;
    let out_bytes = checked_out_bytes(numel, dtype, "cross")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }

    let (outer, _, inner) = axis_layout(a.shape, dim)?;
    let sa = a.strides.as_slice()[dim];
    let sb = b.strides.as_slice()[dim];

    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let dst = out.as_mut_slice();

    if dtype.is_floating_point() {
        for o in 0..outer {
            for i in 0..inner {
                let base_a = slice_base_offset(a.shape, a.strides, a.offset, dim, o, i, "cross")?;
                let base_b = slice_base_offset(b.shape, b.strides, b.offset, dim, o, i, "cross")?;
                let a0 = read_f64_at(a_bytes, dtype, base_a)?;
                let a1 = read_f64_at(a_bytes, dtype, checked_axis_offset(base_a, 1, sa, "cross")?)?;
                let a2 = read_f64_at(a_bytes, dtype, checked_axis_offset(base_a, 2, sa, "cross")?)?;
                let b0 = read_f64_at(b_bytes, dtype, base_b)?;
                let b1 = read_f64_at(b_bytes, dtype, checked_axis_offset(base_b, 1, sb, "cross")?)?;
                let b2 = read_f64_at(b_bytes, dtype, checked_axis_offset(base_b, 2, sb, "cross")?)?;

                let dst_base = (o * 3) * inner + i;
                write_f64_at(dst, dtype, dst_base, a1 * b2 - a2 * b1)?;
                write_f64_at(dst, dtype, dst_base + inner, a2 * b0 - a0 * b2)?;
                write_f64_at(dst, dtype, dst_base + 2 * inner, a0 * b1 - a1 * b0)?;
            }
        }
    } else if dtype.is_integer() {
        for o in 0..outer {
            for i in 0..inner {
                let base_a = slice_base_offset(a.shape, a.strides, a.offset, dim, o, i, "cross")?;
                let base_b = slice_base_offset(b.shape, b.strides, b.offset, dim, o, i, "cross")?;
                let a0 = read_i128_at(a_bytes, dtype, base_a, "cross")?;
                let a1 = read_i128_at(
                    a_bytes,
                    dtype,
                    checked_axis_offset(base_a, 1, sa, "cross")?,
                    "cross",
                )?;
                let a2 = read_i128_at(
                    a_bytes,
                    dtype,
                    checked_axis_offset(base_a, 2, sa, "cross")?,
                    "cross",
                )?;
                let b0 = read_i128_at(b_bytes, dtype, base_b, "cross")?;
                let b1 = read_i128_at(
                    b_bytes,
                    dtype,
                    checked_axis_offset(base_b, 1, sb, "cross")?,
                    "cross",
                )?;
                let b2 = read_i128_at(
                    b_bytes,
                    dtype,
                    checked_axis_offset(base_b, 2, sb, "cross")?,
                    "cross",
                )?;

                let c0 = a1.wrapping_mul(b2).wrapping_sub(a2.wrapping_mul(b1));
                let c1 = a2.wrapping_mul(b0).wrapping_sub(a0.wrapping_mul(b2));
                let c2 = a0.wrapping_mul(b1).wrapping_sub(a1.wrapping_mul(b0));

                let dst_base = (o * 3) * inner + i;
                write_i128_at(dst, dtype, dst_base, c0, "cross")?;
                write_i128_at(dst, dtype, dst_base + inner, c1, "cross")?;
                write_i128_at(dst, dtype, dst_base + 2 * inner, c2, "cross")?;
            }
        }
    } else {
        for o in 0..outer {
            for i in 0..inner {
                let base_a = slice_base_offset(a.shape, a.strides, a.offset, dim, o, i, "cross")?;
                let base_b = slice_base_offset(b.shape, b.strides, b.offset, dim, o, i, "cross")?;
                let a0 = read_complex_at(a_bytes, dtype, base_a, "cross")?;
                let a1 = read_complex_at(
                    a_bytes,
                    dtype,
                    checked_axis_offset(base_a, 1, sa, "cross")?,
                    "cross",
                )?;
                let a2 = read_complex_at(
                    a_bytes,
                    dtype,
                    checked_axis_offset(base_a, 2, sa, "cross")?,
                    "cross",
                )?;
                let b0 = read_complex_at(b_bytes, dtype, base_b, "cross")?;
                let b1 = read_complex_at(
                    b_bytes,
                    dtype,
                    checked_axis_offset(base_b, 1, sb, "cross")?,
                    "cross",
                )?;
                let b2 = read_complex_at(
                    b_bytes,
                    dtype,
                    checked_axis_offset(base_b, 2, sb, "cross")?,
                    "cross",
                )?;

                let c0 = a1.mul(b2).sub(a2.mul(b1));
                let c1 = a2.mul(b0).sub(a0.mul(b2));
                let c2 = a0.mul(b1).sub(a1.mul(b0));

                let dst_base = (o * 3) * inner + i;
                write_complex_at(dst, dtype, dst_base, c0, "cross")?;
                write_complex_at(dst, dtype, dst_base + inner, c1, "cross")?;
                write_complex_at(dst, dtype, dst_base + 2 * inner, c2, "cross")?;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 12. Diagonal Fill (`fill_diagonal`)
// ============================================================================

/// Returns a contiguous copy of `x` with main diagonal entries overwritten by `fill_value`.
///
/// Requires `rank >= 2`; for `rank > 2`, all dimensions must be equal (`ShapeMismatch` otherwise).
/// For tall 2-D matrices (`rows > cols`) with `wrap == true`, wraps diagonals every `cols + 1`
/// rows matching `torch.Tensor.fill_diagonal_(fill_value, wrap=True)`.
pub fn run_fill_diagonal(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    fill_value: f64,
    wrap: bool,
) -> FireResult<PooledCpuBuffer> {
    let dims = x.shape.dims();
    let rank = dims.len();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "fill_diagonal: expected tensor with at least 2 dimensions, got shape {}",
            x.shape
        )));
    }
    if rank > 2 {
        let n = dims[0];
        if !dims.iter().all(|&d| d == n) {
            return Err(FireError::ShapeMismatch(format!(
                "fill_diagonal: all dimensions of input must be of equal length for rank > 2, got shape {}",
                x.shape
            )));
        }
    }
    validate_view_strides(&x, "fill_diagonal")?;

    let numel = x.shape.checked_numel()?;
    let mut out = materialize_contiguous(pool, x)?;
    if numel == 0 {
        return Ok(out);
    }

    let dst = out.as_mut_slice();
    if rank == 2 {
        let rows = dims[0];
        let cols = dims[1];
        if !wrap || rows <= cols {
            let diag_len = rows.min(cols);
            for i in 0..diag_len {
                let flat = i * cols + i;
                write_scalar_f64_as_dtype(dst, x.dtype, flat, fill_value, "fill_diagonal")?;
            }
        } else {
            let step = cols.checked_add(1).ok_or_else(|| {
                FireError::OutOfBounds("fill_diagonal: wrap row step overflow".into())
            })?;
            let mut row_start = 0usize;
            while row_start < rows {
                for c in 0..cols {
                    let Some(r) = row_start.checked_add(c) else {
                        break;
                    };
                    if r >= rows {
                        break;
                    }
                    let flat = r * cols + c;
                    write_scalar_f64_as_dtype(dst, x.dtype, flat, fill_value, "fill_diagonal")?;
                }
                let Some(next) = row_start.checked_add(step) else {
                    break;
                };
                row_start = next;
            }
        }
    } else {
        let n = dims[0];
        let mut diag_stride = 0usize;
        let mut power = 1usize;
        for d in 0..rank {
            diag_stride = diag_stride.checked_add(power).ok_or_else(|| {
                FireError::OutOfBounds("fill_diagonal: diagonal stride overflow".into())
            })?;
            if d + 1 < rank {
                power = power.checked_mul(n).ok_or_else(|| {
                    FireError::OutOfBounds("fill_diagonal: shape stride overflow".into())
                })?;
            }
        }
        for i in 0..n {
            let flat = i.checked_mul(diag_stride).ok_or_else(|| {
                FireError::OutOfBounds("fill_diagonal: diagonal index overflow".into())
            })?;
            write_scalar_f64_as_dtype(dst, x.dtype, flat, fill_value, "fill_diagonal")?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_pool, StorageBuffer};
    use fire_types::Device;

    #[test]
    fn c128_sqrt_subnormal_avoids_underflow() {
        let min_sub = f64::from_bits(1);
        let z_imag = C128::new(0.0, min_sub).sqrt();
        let expected_diag = 2.0_f64.powi(-538) * std::f64::consts::SQRT_2;
        assert!(z_imag.re > 0.0 && z_imag.re.is_finite());
        assert!(z_imag.im > 0.0 && z_imag.im.is_finite());
        assert!((z_imag.re - expected_diag).abs() <= expected_diag * 1e-12);
        assert!((z_imag.im - expected_diag).abs() <= expected_diag * 1e-12);

        let z_pos_real = C128::new(min_sub, 0.0).sqrt();
        let expected_axis = 2.0_f64.powi(-537);
        assert!((z_pos_real.re - expected_axis).abs() <= expected_axis * 1e-12);
        assert_eq!(z_pos_real.im, 0.0);

        let z_neg_real = C128::new(-min_sub, -0.0).sqrt();
        assert_eq!(z_neg_real.re, 0.0);
        assert!((z_neg_real.im + expected_axis).abs() <= expected_axis * 1e-12);
        assert!(z_neg_real.im.is_sign_negative());
    }

    #[test]
    fn checked_layout_and_offset_overflow_returns_err() {
        let overflow_shape = Shape::new(&[usize::MAX, 2, 3]);
        assert!(matches!(
            axis_layout(&overflow_shape, 2),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            axis_layout(&Shape::new(&[2, 3]), 2),
            Err(FireError::InvalidArgument(_))
        ));

        let s2 = Shape::new(&[2, 3]);
        let st2 = Strides::new(&[3, 1]);
        assert!(matches!(
            slice_base_offset(&s2, &st2, usize::MAX, 1, 1, 0, "test"),
            Err(FireError::OutOfBounds(_))
        ));

        let buf = StorageBuffer::from_bytes(Device::Cpu, &[0u8; 4]).expect("cpu buf");
        let s1 = Shape::new(&[2]);
        let st_contig = Strides::new(&[1]);
        let v_contig = TensorView {
            buf: &buf,
            shape: &s1,
            strides: &st_contig,
            offset: usize::MAX,
            dtype: DType::F32,
        };
        assert!(matches!(
            view_elem_offset(&v_contig, 1, "test"),
            Err(FireError::OutOfBounds(_))
        ));

        let st_big = Strides::new(&[usize::MAX]);
        let v_strided = TensorView {
            buf: &buf,
            shape: &s1,
            strides: &st_big,
            offset: 1,
            dtype: DType::F32,
        };
        assert!(matches!(
            view_elem_offset(&v_strided, 1, "test"),
            Err(FireError::OutOfBounds(_))
        ));

        let big2d = Shape::new(&[usize::MAX, 2]);
        let big2d_st = Strides::new(&[2, 1]);
        let v_big = TensorView {
            buf: &buf,
            shape: &big2d,
            strides: &big2d_st,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(run_fill_diagonal(cpu_pool(), v_big, 1.0, false).is_err());
    }
}
