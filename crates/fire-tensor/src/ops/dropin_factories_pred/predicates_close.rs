//! Elementwise predicates, sign helpers, logical XOR, approximate closeness, and exact
//! tensor equality.

use fire_backend::{run_dropin_pred, run_isclose, run_logical_xor, DropinPredOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::no_grad;
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i128, decode_bytes_to_i64};
use crate::ops::complex_fft::{complex, complex_abs, complex_sub, imag, real};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

fn to_logical_bool(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        no_grad(|| {
            x.real()?
                .ne_scalar(0.0)?
                .logical_or(&x.imag()?.ne_scalar(0.0)?)
        })
    } else if x.dtype() == DType::Bool {
        Ok(x.clone())
    } else {
        no_grad(|| x.to_dtype(DType::Bool))
    }
}

fn int_sgn(x: &Tensor) -> FireResult<Tensor> {
    if x.device() == Device::Meta || x.numel() == 0 {
        return Tensor::zeros(x.dims(), x.dtype(), x.device());
    }
    crate::record_host_fallback(x.device());
    let bytes = x.to_bytes()?;
    if x.dtype() == DType::U64 {
        let mut out = Vec::with_capacity(checked_byte_len(x.numel(), DType::U64)?);
        for &c in bytes.as_chunks::<8>().0 {
            let s: u64 = u64::from(u64::from_le_bytes(c) != 0);
            out.extend_from_slice(&s.to_le_bytes());
        }
        return Tensor::from_bytes(&out, x.dims(), DType::U64, x.device());
    }
    let vals = decode_bytes_to_i64(&bytes, x.dtype())?;
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), x.dtype())?);
    for v in vals {
        let (pat, w) = encode_scalar_i64(v.signum(), x.dtype());
        out.extend_from_slice(&pat[..w]);
    }
    Tensor::from_bytes(&out, x.dims(), x.dtype(), x.device())
}

fn complex_isclose(
    a: &Tensor,
    b: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<Tensor> {
    let a_re = real(a)?;
    let a_im = imag(a)?;
    let b_re = real(b)?;
    let b_im = imag(b)?;
    let exact_eq = a_re
        .eq_tensor(&b_re)?
        .logical_and(&a_im.eq_tensor(&b_im)?)?;
    let diff_abs = complex_abs(&complex_sub(a, b)?)?;
    let b_abs = complex_abs(b)?;
    let real_dt = b_abs.dtype();
    let dev = b_abs.device();
    let rtol_t = Tensor::full_with_dtype(&[], rtol, real_dt, dev)?;
    let atol_t = Tensor::full_with_dtype(&[], atol, real_dt, dev)?;
    let tol = atol_t.add(&rtol_t.mul(&b_abs)?)?;
    let within_tol = isfinite(&diff_abs)?.logical_and(&diff_abs.le_tensor(&tol)?)?;
    let mut close = exact_eq.logical_or(&within_tol)?;
    if equal_nan {
        let a_nan = a_re.isnan()?.logical_or(&a_im.isnan()?)?;
        let b_nan = b_re.isnan()?.logical_or(&b_im.isnan()?)?;
        close = close.logical_or(&a_nan.logical_and(&b_nan)?)?;
    }
    Ok(close)
}

fn run_pred_op(x: &Tensor, op: DropinPredOp, name: &str) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        if matches!(op, DropinPredOp::IsFinite) {
            return no_grad(|| isfinite(&real(x)?)?.logical_and(&isfinite(&imag(x)?)?));
        }
        return Err(FireError::DTypeMismatch(format!(
            "{name}() is not supported for complex dtype {}",
            x.dtype()
        )));
    }
    if x.device() != Device::Meta && x.numel() == 0 {
        return Tensor::from_bool(&[], x.dims(), x.device());
    }
    let buf = x.with_view(|vx| run_dropin_pred(op, vx))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        DType::Bool,
    ))
}

/// Elementwise finiteness test (`!isnan(x) && !isinf(x)`), returning `DType::Bool` (`torch.isfinite`).
pub fn isfinite(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsFinite, "isfinite")
}

/// Elementwise positive infinity test (`x == +Inf`), returning `DType::Bool` (`torch.isposinf`).
pub fn isposinf(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsPosInf, "isposinf")
}

/// Elementwise negative infinity test (`x == -Inf`), returning `DType::Bool` (`torch.isneginf`).
pub fn isneginf(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::IsNegInf, "isneginf")
}

/// Elementwise IEEE-754 / signed-integer sign-bit test (detects `-0.0`), returning `DType::Bool`
/// (`torch.signbit`).
pub fn signbit(x: &Tensor) -> FireResult<Tensor> {
    run_pred_op(x, DropinPredOp::SignBit, "signbit")
}

/// Exact mathematical equality between a lossless integer in `i64::MIN..=u64::MAX` and an
/// IEEE-754 `f64` without lossy rounding.
#[inline]
fn eq_i128_f64(a: i128, b: f64) -> bool {
    if !b.is_finite() || b.fract() != 0.0 {
        return false;
    }
    const MIN_I64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact in f64)
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // +2^64 (exact in f64, strictly > u64::MAX)
    if !(MIN_I64..TWO_POW_64).contains(&b) {
        return false;
    }
    a == (b as i128)
}

/// Lossless decoded values for cross-dtype exact equality in [`tensor_equal`].
enum EqualValues {
    Int(Vec<i128>),
    Float(Vec<f64>),
    Complex(Vec<(f64, f64)>),
}

impl EqualValues {
    fn decode(t: &Tensor) -> FireResult<Self> {
        let dt = t.dtype();
        if dt.is_complex() {
            Ok(Self::Complex(t.to_c128_vec()?))
        } else if dt.is_floating_point() {
            Ok(Self::Float(decode_bytes_to_f64(&t.to_bytes()?, dt)?))
        } else {
            Ok(Self::Int(decode_bytes_to_i128(&t.to_bytes()?, dt)?))
        }
    }

    fn equal(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x == y)
            }
            (Self::Complex(a), Self::Complex(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&(ar, ai), &(br, bi))| ar == br && ai == bi)
            }
            (Self::Int(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| eq_i128_f64(x, y))
            }
            (Self::Float(a), Self::Int(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| eq_i128_f64(y, x))
            }
            (Self::Complex(a), Self::Float(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&(ar, ai), &y)| ai == 0.0 && ar == y)
            }
            (Self::Float(a), Self::Complex(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(&x, &(br, bi))| bi == 0.0 && x == br)
            }
            (Self::Complex(a), Self::Int(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&(ar, ai), &y)| ai == 0.0 && eq_i128_f64(y, ar))
            }
            (Self::Int(a), Self::Complex(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(&x, &(br, bi))| bi == 0.0 && eq_i128_f64(x, br))
            }
        }
    }
}

/// Elementwise real, integer, bool, or complex sign (`self.sign()` for real floats, `-1/0/1` for
/// integers, clone for `Bool`, and `z / |z|` with `0 + 0i` at `z == 0` and `NaN + NaN*i` for
/// non-finite components on `Complex64`/`Complex128`) (`torch.sgn`).
pub fn sgn(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype() == DType::Bool {
        return x.clone_tensor();
    }
    if x.dtype().is_complex() {
        let r = complex_abs(x)?;
        let is_zero = no_grad(|| r.eq_scalar(0.0))?;
        let nonfinite = no_grad(|| isfinite(x)?.logical_not())?;
        let safe_r = r.masked_fill(&is_zero, 1.0)?;
        let out_re = real(x)?
            .div(&safe_r)?
            .masked_fill(&is_zero, 0.0)?
            .masked_fill(&nonfinite, f64::NAN)?;
        let out_im = imag(x)?
            .div(&safe_r)?
            .masked_fill(&is_zero, 0.0)?
            .masked_fill(&nonfinite, f64::NAN)?;
        return complex(&out_re, &out_im);
    }
    if x.dtype().is_integer() {
        return int_sgn(x);
    }
    x.sign()
}

/// Broadcasted elementwise logical exclusive-OR (`bool(a) ^ bool(b)`) returning `DType::Bool`
/// (`torch.logical_xor`).
pub fn logical_xor(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("logical_xor", a, b)?;
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    if a.dtype().is_complex() || b.dtype().is_complex() {
        let a_bool = to_logical_bool(a)?;
        let b_bool = to_logical_bool(b)?;
        return logical_xor(&a_bool, &b_bool);
    }
    if a.device() != Device::Meta && out_shape.numel() == 0 {
        return Tensor::from_bool(&[], out_shape.dims(), a.device());
    }
    let (lhs, rhs) = if a.dtype() == b.dtype() {
        (a.clone(), b.clone())
    } else {
        (to_logical_bool(a)?, to_logical_bool(b)?)
    };
    let buf = Tensor::with_two_views(&lhs, &rhs, |va, vb| run_logical_xor(va, vb, &out_shape))?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool))
}

/// Broadcasted elementwise approximate equality `|a - b| <= atol + rtol * |b|` returning
/// `DType::Bool` (`torch.isclose`).
pub fn isclose(
    a: &Tensor,
    b: &Tensor,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<Tensor> {
    validate_same_device("isclose", a, b)?;
    validate_same_dtype("isclose", a, b)?;
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    if a.dtype().is_complex() {
        if a.device() == Device::Meta {
            return Tensor::zeros(out_shape.dims(), DType::Bool, Device::Meta);
        }
        if out_shape.numel() == 0 {
            return Tensor::from_bool(&[], out_shape.dims(), a.device());
        }
        return no_grad(|| complex_isclose(a, b, rtol, atol, equal_nan));
    }
    if a.device() != Device::Meta && out_shape.numel() == 0 {
        return Tensor::from_bool(&[], out_shape.dims(), a.device());
    }
    let buf = Tensor::with_two_views(a, b, |va, vb| {
        run_isclose(va, vb, &out_shape, rtol, atol, equal_nan)
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool))
}

/// Returns `true` if all broadcasted elements of `a` and `b` satisfy [`isclose`] (`torch.allclose`).
pub fn allclose(a: &Tensor, b: &Tensor, rtol: f64, atol: f64, equal_nan: bool) -> FireResult<bool> {
    validate_same_device("allclose", a, b)?;
    validate_same_dtype("allclose", a, b)?;
    if a.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "Cannot call allclose() on a Meta tensor".into(),
        ));
    }
    isclose(a, b, rtol, atol, equal_nan)?.all()
}

/// Returns `true` if `a` and `b` have identical shape and elementwise exact values
/// (`torch.equal`).
///
/// Follows IEEE-754 equality (`NaN != NaN`, `-0.0 == +0.0`), returns `Ok(false)` when shapes
/// differ, returns `Ok(true)` for same-shape empty tensors regardless of dtype, and compares
/// differing dtypes element-by-element without `i64`/`f64` rounding loss.
pub fn tensor_equal(a: &Tensor, b: &Tensor) -> FireResult<bool> {
    validate_same_device("tensor_equal", a, b)?;
    if a.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "Cannot call tensor_equal() on a Meta tensor".into(),
        ));
    }
    if a.shape() != b.shape() {
        return Ok(false);
    }
    if a.numel() == 0 {
        return Ok(true);
    }
    if a.dtype() != b.dtype() {
        crate::record_host_fallback(a.device());
        let av = EqualValues::decode(a)?;
        let bv = EqualValues::decode(b)?;
        return Ok(av.equal(&bv));
    }
    if a.dtype().is_complex() {
        crate::record_host_fallback(a.device());
        return match a.dtype() {
            DType::Complex64 => Ok(a
                .to_c64_vec()?
                .iter()
                .zip(b.to_c64_vec()?)
                .all(|(&(ar, ai), (br, bi))| ar == br && ai == bi)),
            DType::Complex128 => Ok(a
                .to_c128_vec()?
                .iter()
                .zip(b.to_c128_vec()?)
                .all(|(&(ar, ai), (br, bi))| ar == br && ai == bi)),
            other => Err(FireError::DTypeMismatch(format!(
                "tensor_equal(): unexpected complex dtype {other}"
            ))),
        };
    }
    if a.device() == Device::Cpu {
        let ab = a.to_bytes()?;
        let bb = b.to_bytes()?;
        return match a.dtype() {
            DType::I64
            | DType::I32
            | DType::I16
            | DType::I8
            | DType::U64
            | DType::U32
            | DType::U16
            | DType::U8 => Ok(ab == bb),
            DType::Bool => Ok(ab.iter().zip(&bb).all(|(&x, &y)| (x != 0) == (y != 0))),
            _ => {
                let av = decode_bytes_to_f64(&ab, a.dtype())?;
                let bv = decode_bytes_to_f64(&bb, b.dtype())?;
                Ok(av.iter().zip(&bv).all(|(&x, &y)| x == y))
            }
        };
    }
    a.eq_tensor(b)?.all()
}

impl Tensor {
    /// Elementwise finiteness predicate returning `DType::Bool`.
    pub fn isfinite(&self) -> FireResult<Self> {
        isfinite(self)
    }

    /// Elementwise positive infinity predicate returning `DType::Bool`.
    pub fn isposinf(&self) -> FireResult<Self> {
        isposinf(self)
    }

    /// Elementwise negative infinity predicate returning `DType::Bool`.
    pub fn isneginf(&self) -> FireResult<Self> {
        isneginf(self)
    }

    /// Elementwise sign-bit predicate (detecting `-0.0`) returning `DType::Bool`.
    pub fn signbit(&self) -> FireResult<Self> {
        signbit(self)
    }

    /// Elementwise real or complex sign (`z / |z|` with `0 + 0i` at `z == 0`).
    pub fn sgn(&self) -> FireResult<Self> {
        sgn(self)
    }

    /// Broadcasted elementwise logical exclusive-OR returning `DType::Bool`.
    pub fn logical_xor(&self, other: &Tensor) -> FireResult<Self> {
        logical_xor(self, other)
    }

    /// Broadcasted elementwise approximate equality returning `DType::Bool`.
    pub fn isclose(
        &self,
        other: &Tensor,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> FireResult<Self> {
        isclose(self, other, rtol, atol, equal_nan)
    }

    /// Returns `true` if all broadcasted elements satisfy [`Self::isclose`].
    pub fn allclose(
        &self,
        other: &Tensor,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> FireResult<bool> {
        allclose(self, other, rtol, atol, equal_nan)
    }

    /// Exact tensor equality matching `torch.equal` (`NaN != NaN`, `-0.0 == +0.0`).
    pub fn tensor_equal(&self, other: &Tensor) -> FireResult<bool> {
        tensor_equal(self, other)
    }
}
