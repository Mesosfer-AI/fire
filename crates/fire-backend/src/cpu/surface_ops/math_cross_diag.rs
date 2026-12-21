use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult};

use crate::cpu::{materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_surface::axis_layout;
use crate::TensorView;

use super::{
    checked_axis_offset, checked_out_bytes, read_complex_at, read_i128_at, slice_base_offset,
    validate_view_strides, view_elem_offset, write_complex_at, write_i128_at,
};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct C128 {
    pub(super) re: f64,
    pub(super) im: f64,
}

impl C128 {
    #[inline]
    pub(super) const fn new(re: f64, im: f64) -> Self {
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
    pub(super) fn sqrt(self) -> Self {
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
