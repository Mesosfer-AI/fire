//! Elementwise comparison, float predicate, logical, and boolean reduction operations.

use std::cmp::Ordering;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::ops::validate_same_device;
use crate::tensor::Tensor;

/// Elementwise comparison operator producing a `DType::Bool` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    #[inline]
    const fn op_code(self) -> u32 {
        match self {
            Self::Eq => 0,
            Self::Ne => 1,
            Self::Lt => 2,
            Self::Le => 3,
            Self::Gt => 4,
            Self::Ge => 5,
        }
    }

    #[inline]
    fn eval_ord(self, ord: Option<Ordering>) -> bool {
        match (self, ord) {
            (Self::Ne, None) => true,
            (_, None) => false,
            (Self::Eq, Some(Ordering::Equal)) => true,
            (Self::Ne, Some(Ordering::Less | Ordering::Greater)) => true,
            (Self::Lt, Some(Ordering::Less)) => true,
            (Self::Le, Some(Ordering::Less | Ordering::Equal)) => true,
            (Self::Gt, Some(Ordering::Greater)) => true,
            (Self::Ge, Some(Ordering::Greater | Ordering::Equal)) => true,
            _ => false,
        }
    }
}

#[inline]
fn is_igpu_native_cmp_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::Bool)
}

/// Exact comparison between a lossless integer in `i64::MIN..=u64::MAX` and an IEEE-754 `f64` scalar.
#[inline]
fn cmp_i128_f64(a: i128, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    const MIN_I64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact in f64)
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // +2^64 (exact in f64)
    if b < MIN_I64 {
        return Some(Ordering::Greater);
    }
    if b >= TWO_POW_64 {
        return Some(Ordering::Less);
    }
    let b_floor = b.floor();
    Some(match a.cmp(&(b_floor as i128)) {
        Ordering::Equal if b != b_floor => Ordering::Less,
        ord => ord,
    })
}

/// Exact comparison between an IEEE-754 `f64` and a signed 64-bit integer without precision loss.
#[inline]
fn cmp_f64_i64(a: f64, b: i64) -> Option<Ordering> {
    cmp_i128_f64(i128::from(b), a).map(Ordering::reverse)
}

fn check_byte_multiple(len: usize, dtype: DType) -> FireResult<()> {
    let elem_size = dtype.byte_size();
    if !len.is_multiple_of(elem_size) {
        return Err(FireError::InvalidArgument(format!(
            "Byte length {len} is not a multiple of {dtype} size {elem_size}"
        )));
    }
    Ok(())
}

fn map_chunks<const N: usize, T>(bytes: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|&c| f(c)).collect()
}

/// Decodes contiguous row-major element bytes of any dtype into `Vec<f64>`.
pub(crate) fn decode_bytes_to_f64(b: &[u8], dtype: DType) -> FireResult<Vec<f64>> {
    check_byte_multiple(b.len(), dtype)?;
    Ok(match dtype {
        DType::F64 => map_chunks::<8, _>(b, f64::from_le_bytes),
        DType::F32 => map_chunks::<4, _>(b, |c| f64::from(f32::from_le_bytes(c))),
        DType::F16 => {
            map_chunks::<2, _>(b, |c| DType::f16_bits_to_f32(u16::from_le_bytes(c)) as f64)
        }
        DType::BF16 => {
            map_chunks::<2, _>(b, |c| DType::bf16_bits_to_f32(u16::from_le_bytes(c)) as f64)
        }
        DType::F8E4M3Fn => b
            .iter()
            .map(|&x| f64::from(DType::f8e4m3fn_bits_to_f32(x)))
            .collect(),
        DType::F8E5M2 => b
            .iter()
            .map(|&x| f64::from(DType::f8e5m2_bits_to_f32(x)))
            .collect(),
        DType::I64 => map_chunks::<8, _>(b, |c| i64::from_le_bytes(c) as f64),
        DType::I32 => map_chunks::<4, _>(b, |c| f64::from(i32::from_le_bytes(c))),
        DType::I16 => map_chunks::<2, _>(b, |c| f64::from(i16::from_le_bytes(c))),
        DType::I8 => b.iter().map(|&x| f64::from(x as i8)).collect(),
        DType::U64 => map_chunks::<8, _>(b, |c| u64::from_le_bytes(c) as f64),
        DType::U32 => map_chunks::<4, _>(b, |c| f64::from(u32::from_le_bytes(c))),
        DType::U16 => map_chunks::<2, _>(b, |c| f64::from(u16::from_le_bytes(c))),
        DType::U8 => b.iter().map(|&x| f64::from(x)).collect(),
        DType::Bool => b.iter().map(|&x| if x != 0 { 1.0 } else { 0.0 }).collect(),
        DType::Complex64 => map_chunks::<8, _>(b, |c| {
            f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        }),
        DType::Complex128 => map_chunks::<16, _>(b, |c| {
            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
        }),
    })
}

/// Decodes contiguous row-major element bytes of any integer or `Bool` dtype into `Vec<i64>`.
pub(crate) fn decode_bytes_to_i64(bytes: &[u8], dtype: DType) -> FireResult<Vec<i64>> {
    check_byte_multiple(bytes.len(), dtype)?;
    match dtype {
        DType::I64 => Ok(map_chunks::<8, _>(bytes, i64::from_le_bytes)),
        DType::I32 => Ok(map_chunks::<4, _>(bytes, |c| {
            i64::from(i32::from_le_bytes(c))
        })),
        DType::I16 => Ok(map_chunks::<2, _>(bytes, |c| {
            i64::from(i16::from_le_bytes(c))
        })),
        DType::I8 => Ok(bytes.iter().map(|&b| i64::from(b as i8)).collect()),
        DType::U64 => Ok(map_chunks::<8, _>(bytes, |c| u64::from_le_bytes(c) as i64)),
        DType::U32 => Ok(map_chunks::<4, _>(bytes, |c| {
            i64::from(u32::from_le_bytes(c))
        })),
        DType::U16 => Ok(map_chunks::<2, _>(bytes, |c| {
            i64::from(u16::from_le_bytes(c))
        })),
        DType::U8 => Ok(bytes.iter().map(|&b| i64::from(b)).collect()),
        DType::Bool => Ok(bytes.iter().map(|&b| i64::from(b != 0)).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer or Bool dtype, got {other}"
        ))),
    }
}

/// Losslessly decodes contiguous row-major element bytes of any integer or `Bool` dtype
/// (including full-range `U64`) into `Vec<i128>`.
pub(crate) fn decode_bytes_to_i128(bytes: &[u8], dtype: DType) -> FireResult<Vec<i128>> {
    check_byte_multiple(bytes.len(), dtype)?;
    match dtype {
        DType::I64 => Ok(map_chunks::<8, _>(bytes, |c| {
            i128::from(i64::from_le_bytes(c))
        })),
        DType::I32 => Ok(map_chunks::<4, _>(bytes, |c| {
            i128::from(i32::from_le_bytes(c))
        })),
        DType::I16 => Ok(map_chunks::<2, _>(bytes, |c| {
            i128::from(i16::from_le_bytes(c))
        })),
        DType::I8 => Ok(bytes.iter().map(|&b| i128::from(b as i8)).collect()),
        DType::U64 => Ok(map_chunks::<8, _>(bytes, |c| {
            i128::from(u64::from_le_bytes(c))
        })),
        DType::U32 => Ok(map_chunks::<4, _>(bytes, |c| {
            i128::from(u32::from_le_bytes(c))
        })),
        DType::U16 => Ok(map_chunks::<2, _>(bytes, |c| {
            i128::from(u16::from_le_bytes(c))
        })),
        DType::U8 => Ok(bytes.iter().map(|&b| i128::from(b)).collect()),
        DType::Bool => Ok(bytes.iter().map(|&b| i128::from(b != 0)).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer or Bool dtype, got {other}"
        ))),
    }
}

/// Appends one scalar `f64` value encoded in little-endian bytes for `dtype`.
pub(crate) fn push_f64(out: &mut Vec<u8>, v: f64, dtype: DType) {
    match dtype {
        DType::F64 => out.extend_from_slice(&v.to_le_bytes()),
        DType::F32 => out.extend_from_slice(&(v as f32).to_le_bytes()),
        DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
        DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
        DType::F8E4M3Fn => out.push(DType::f32_to_f8e4m3fn_bits(v as f32)),
        DType::F8E5M2 => out.push(DType::f32_to_f8e5m2_bits(v as f32)),
        DType::I64 => out.extend_from_slice(&(v as i64).to_le_bytes()),
        DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
        DType::I16 => out.extend_from_slice(&(v as i16).to_le_bytes()),
        DType::I8 => out.push((v as i8) as u8),
        DType::U64 => out.extend_from_slice(&(v as u64).to_le_bytes()),
        DType::U32 => out.extend_from_slice(&(v as u32).to_le_bytes()),
        DType::U16 => out.extend_from_slice(&(v as u16).to_le_bytes()),
        DType::U8 => out.push(v as u8),
        DType::Bool => out.push(u8::from(v != 0.0)),
        DType::Complex64 => {
            out.extend_from_slice(&(v as f32).to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
        DType::Complex128 => {
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&0.0f64.to_le_bytes());
        }
    }
}

/// Decodes contiguous row-major element bytes of any dtype into complex `(re, im)` pairs
/// (with `im == 0.0` for non-complex dtypes).
fn decode_bytes_to_complex_f64(bytes: &[u8], dtype: DType) -> FireResult<Vec<(f64, f64)>> {
    check_byte_multiple(bytes.len(), dtype)?;
    match dtype {
        DType::Complex64 => Ok(map_chunks::<8, _>(bytes, |c| {
            (
                f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                f64::from(f32::from_le_bytes([c[4], c[5], c[6], c[7]])),
            )
        })),
        DType::Complex128 => Ok(map_chunks::<16, _>(bytes, |c| {
            (
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]),
            )
        })),
        _ => Ok(decode_bytes_to_f64(bytes, dtype)?
            .into_iter()
            .map(|re| (re, 0.0))
            .collect()),
    }
}

/// Decodes logical elements of any tensor (numeric, complex, or `Bool`) to truthiness.
fn decode_to_bools(t: &Tensor) -> FireResult<Vec<bool>> {
    let bytes = t.to_bytes()?;
    if t.dtype().is_complex() {
        let vals = decode_bytes_to_complex_f64(&bytes, t.dtype())?;
        Ok(vals
            .into_iter()
            .map(|(re, im)| re != 0.0 || im != 0.0)
            .collect())
    } else if t.dtype().is_floating_point() {
        let vals = decode_bytes_to_f64(&bytes, t.dtype())?;
        Ok(vals.into_iter().map(|v| v != 0.0).collect())
    } else {
        let vals = decode_bytes_to_i64(&bytes, t.dtype())?;
        Ok(vals.into_iter().map(|v| v != 0).collect())
    }
}

/// Evaluates a broadcasted binary predicate over two flat logical slices.
fn broadcast_binary_bool<T: Copy>(
    a: &[T],
    a_shape: &Shape,
    b: &[T],
    b_shape: &Shape,
    out_shape: &Shape,
    f: impl Fn(T, T) -> bool,
) -> FireResult<Vec<bool>> {
    let numel = out_shape.numel();
    if a_shape == out_shape && b_shape == out_shape {
        return Ok(a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect());
    }
    let a_st = Strides::contiguous(a_shape).expand(a_shape, out_shape)?;
    let b_st = Strides::contiguous(b_shape).expand(b_shape, out_shape)?;
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let ia = a_st.offset_for_flat(out_shape, 0, flat);
        let ib = b_st.offset_for_flat(out_shape, 0, flat);
        out.push(f(a[ia], b[ib]));
    }
    Ok(out)
}

impl Tensor {
    /// Elementwise broadcasted comparison `self <op> other` returning a `DType::Bool` tensor.
    pub fn compare(&self, op: CompareOp, other: &Tensor) -> FireResult<Tensor> {
        validate_same_device("compare", self, other)?;
        let is_complex = self.dtype().is_complex() || other.dtype().is_complex();
        if is_complex && !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Err(FireError::DTypeMismatch(format!(
                "Ordering comparison {op:?} is not supported for complex dtypes ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        let out_shape = Shape::broadcast(self.shape(), other.shape())?;
        if self.device() == Device::Meta {
            return Tensor::zeros(out_shape.dims(), DType::Bool, Device::Meta);
        }
        if out_shape.numel() == 0 {
            return Tensor::from_bool(&[], out_shape.dims(), self.device());
        }
        let both_exact_int = (self.dtype().is_integer() || self.dtype() == DType::Bool)
            && (other.dtype().is_integer() || other.dtype() == DType::Bool);
        let has_u64 = self.dtype() == DType::U64 || other.dtype() == DType::U64;
        let has_signed_int = matches!(
            self.dtype(),
            DType::I8 | DType::I16 | DType::I32 | DType::I64
        ) || matches!(
            other.dtype(),
            DType::I8 | DType::I16 | DType::I32 | DType::I64
        );
        if matches!(self.device(), Device::Cuda(_))
            && !is_complex
            && !(both_exact_int && has_u64 && has_signed_int)
        {
            let common = if self.dtype() == other.dtype() {
                self.dtype()
            } else {
                DType::promote(self.dtype(), other.dtype())
            };
            let a = if self.dtype() == common {
                self.clone()
            } else {
                crate::autograd::no_grad(|| self.to_dtype(common))?
            };
            let b = if other.dtype() == common {
                other.clone()
            } else {
                crate::autograd::no_grad(|| other.to_dtype(common))?
            };
            let buf = if out_shape.rank() <= 8 {
                Tensor::with_two_views(&a, &b, |va, vb| {
                    fire_backend::run_compare_cuda(va, vb, &out_shape, op.op_code())
                })?
            } else {
                let a_exp = a.expand(out_shape.dims())?.contiguous()?;
                let b_exp = b.expand(out_shape.dims())?.contiguous()?;
                Tensor::with_two_views(&a_exp, &b_exp, |va, vb| {
                    fire_backend::dispatch_gpu_spatial_bwd::run_int_compare_gpu(
                        va,
                        vb,
                        op.op_code(),
                    )
                })?
            };
            return Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool));
        }
        if self.device() == Device::Igpu
            && out_shape.rank() <= 8
            && !has_u64
            && (both_exact_int
                || (is_igpu_native_cmp_dtype(self.dtype())
                    && is_igpu_native_cmp_dtype(other.dtype())))
        {
            let common = DType::promote(self.dtype(), other.dtype());
            let a = if self.dtype() == common {
                self.clone()
            } else {
                crate::autograd::no_grad(|| self.to_dtype(common))?
            };
            let b = if other.dtype() == common {
                other.clone()
            } else {
                crate::autograd::no_grad(|| other.to_dtype(common))?
            };
            match Tensor::with_two_views(&a, &b, |va, vb| {
                fire_backend::run_compare_igpu(va, Some(vb), 0.0, op.op_code(), &out_shape)
            }) {
                Ok(buf) => return Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool)),
                Err(FireError::DTypeMismatch(_))
                    if matches!(common, DType::I16 | DType::U16 | DType::U32 | DType::U64) => {}
                Err(e) => return Err(e),
            }
        }

        crate::record_host_fallback(self.device());
        let (a_bytes, b_bytes) = (self.to_bytes()?, other.to_bytes()?);
        let out =
            if both_exact_int {
                let av = decode_bytes_to_i128(&a_bytes, self.dtype())?;
                let bv = decode_bytes_to_i128(&b_bytes, other.dtype())?;
                broadcast_binary_bool(&av, self.shape(), &bv, other.shape(), &out_shape, |x, y| {
                    op.eval_ord(Some(x.cmp(&y)))
                })?
            } else if is_complex {
                let av = decode_bytes_to_complex_f64(&a_bytes, self.dtype())?;
                let bv = decode_bytes_to_complex_f64(&b_bytes, other.dtype())?;
                broadcast_binary_bool(&av, self.shape(), &bv, other.shape(), &out_shape, |x, y| {
                    match op {
                        CompareOp::Eq => x.0 == y.0 && x.1 == y.1,
                        CompareOp::Ne => x.0 != y.0 || x.1 != y.1,
                        CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => false,
                    }
                })?
            } else {
                let av = decode_bytes_to_f64(&a_bytes, self.dtype())?;
                let bv = decode_bytes_to_f64(&b_bytes, other.dtype())?;
                broadcast_binary_bool(&av, self.shape(), &bv, other.shape(), &out_shape, |x, y| {
                    op.eval_ord(x.partial_cmp(&y))
                })?
            };
        Tensor::from_bool(&out, out_shape.dims(), self.device())
    }

    fn compare_scalar(&self, op: CompareOp, val: f64) -> FireResult<Tensor> {
        if self.dtype().is_complex() && !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Err(FireError::DTypeMismatch(format!(
                "Ordering comparison {op:?} is not supported for complex dtype {}",
                self.dtype()
            )));
        }
        if self.device() == Device::Meta {
            return Tensor::zeros(self.dims(), DType::Bool, Device::Meta);
        }
        if self.numel() == 0 {
            return Tensor::from_bool(&[], self.dims(), self.device());
        }
        if matches!(self.device(), Device::Cuda(_)) && !self.dtype().is_complex() {
            let buf = if self.rank() <= 8 {
                self.with_view(|va| fire_backend::run_compare_scalar_cuda(va, val, op.op_code()))?
            } else {
                let flat = self.contiguous()?.reshape(&[self.numel()])?;
                flat.with_view(|va| fire_backend::run_compare_scalar_cuda(va, val, op.op_code()))?
            };
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        if self.device() == Device::Igpu
            && self.rank() <= 8
            && is_igpu_native_cmp_dtype(self.dtype())
        {
            let buf = self.with_view(|va| {
                fire_backend::run_compare_igpu(va, None, val, op.op_code(), self.shape())
            })?;
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }

        crate::record_host_fallback(self.device());
        let bytes = self.to_bytes()?;
        let out: Vec<bool> = if self.dtype().is_complex() {
            decode_bytes_to_complex_f64(&bytes, self.dtype())?
                .into_iter()
                .map(|(re, im)| match op {
                    CompareOp::Eq => re == val && im == 0.0,
                    CompareOp::Ne => re != val || im != 0.0,
                    CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => false,
                })
                .collect()
        } else if self.dtype().is_floating_point() {
            decode_bytes_to_f64(&bytes, self.dtype())?
                .into_iter()
                .map(|x| op.eval_ord(x.partial_cmp(&val)))
                .collect()
        } else {
            decode_bytes_to_i128(&bytes, self.dtype())?
                .into_iter()
                .map(|x| op.eval_ord(cmp_i128_f64(x, val)))
                .collect()
        };
        Tensor::from_bool(&out, self.dims(), self.device())
    }

    /// Elementwise exact integer scalar comparison `self <op> val` returning a `DType::Bool` tensor.
    pub fn compare_scalar_i64(&self, op: CompareOp, val: i64) -> FireResult<Tensor> {
        if self.dtype().is_complex() && !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Err(FireError::DTypeMismatch(format!(
                "Ordering comparison {op:?} is not supported for complex dtype {}",
                self.dtype()
            )));
        }
        if self.device() == Device::Meta {
            return Tensor::zeros(self.dims(), DType::Bool, Device::Meta);
        }
        if self.numel() == 0 {
            return Tensor::from_bool(&[], self.dims(), self.device());
        }
        if matches!(self.device(), Device::Cuda(_)) && !self.dtype().is_complex() {
            let buf = if self.rank() <= 8 {
                self.with_view(|va| {
                    fire_backend::run_compare_scalar_i64_cuda(va, val, op.op_code())
                })?
            } else {
                let flat = self.contiguous()?.reshape(&[self.numel()])?;
                flat.with_view(|va| {
                    fire_backend::run_compare_scalar_i64_cuda(va, val, op.op_code())
                })?
            };
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        if self.device() == Device::Igpu
            && self.rank() <= 8
            && is_igpu_native_cmp_dtype(self.dtype())
            && (-16_777_216..=16_777_216).contains(&val)
        {
            let buf = self.with_view(|va| {
                fire_backend::run_compare_igpu(va, None, val as f64, op.op_code(), self.shape())
            })?;
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }

        crate::record_host_fallback(self.device());
        let bytes = self.to_bytes()?;
        let out: Vec<bool> = if self.dtype().is_complex() {
            decode_bytes_to_complex_f64(&bytes, self.dtype())?
                .into_iter()
                .map(|(re, im)| {
                    let eq = cmp_f64_i64(re, val) == Some(Ordering::Equal) && im == 0.0;
                    match op {
                        CompareOp::Eq => eq,
                        CompareOp::Ne => !eq,
                        CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => false,
                    }
                })
                .collect()
        } else if self.dtype().is_floating_point() {
            decode_bytes_to_f64(&bytes, self.dtype())?
                .into_iter()
                .map(|x| op.eval_ord(cmp_f64_i64(x, val)))
                .collect()
        } else {
            let v128 = i128::from(val);
            decode_bytes_to_i128(&bytes, self.dtype())?
                .into_iter()
                .map(|x| op.eval_ord(Some(x.cmp(&v128))))
                .collect()
        };
        Tensor::from_bool(&out, self.dims(), self.device())
    }

    /// Elementwise equality `self == other`.
    pub fn eq_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Eq, other)
    }

    /// Elementwise inequality `self != other`.
    pub fn ne_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Ne, other)
    }

    /// Elementwise less-than `self < other`.
    pub fn lt_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Lt, other)
    }

    /// Elementwise less-than-or-equal `self <= other`.
    pub fn le_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Le, other)
    }

    /// Elementwise greater-than `self > other`.
    pub fn gt_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Gt, other)
    }

    /// Elementwise greater-than-or-equal `self >= other`.
    pub fn ge_tensor(&self, other: &Tensor) -> FireResult<Tensor> {
        self.compare(CompareOp::Ge, other)
    }

    /// Elementwise scalar equality `self == val`.
    pub fn eq_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Eq, val)
    }

    /// Elementwise scalar inequality `self != val`.
    pub fn ne_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Ne, val)
    }

    /// Elementwise scalar less-than `self < val`.
    pub fn lt_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Lt, val)
    }

    /// Elementwise scalar less-than-or-equal `self <= val`.
    pub fn le_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Le, val)
    }

    /// Elementwise scalar greater-than `self > val`.
    pub fn gt_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Gt, val)
    }

    /// Elementwise scalar greater-than-or-equal `self >= val`.
    pub fn ge_scalar(&self, val: f64) -> FireResult<Tensor> {
        self.compare_scalar(CompareOp::Ge, val)
    }

    /// Returns a `DType::Bool` tensor indicating which elements are `NaN`.
    pub fn isnan(&self) -> FireResult<Tensor> {
        if matches!(self.device(), Device::Cuda(_)) && self.numel() > 0 {
            let buf = if self.rank() <= 8 {
                self.with_view(|va| fire_backend::run_float_pred_cuda(va, 0))?
            } else {
                let flat = self.contiguous()?.reshape(&[self.numel()])?;
                flat.with_view(|va| fire_backend::run_float_pred_cuda(va, 0))?
            };
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        if self.device() == Device::Igpu
            && self.numel() > 0
            && self.rank() <= 8
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            return self.ne_tensor(self);
        }
        self.float_predicate(f64::is_nan)
    }

    /// Returns a `DType::Bool` tensor indicating which elements are `+Inf` or `-Inf`.
    pub fn isinf(&self) -> FireResult<Tensor> {
        if matches!(self.device(), Device::Cuda(_)) && self.numel() > 0 {
            let buf = if self.rank() <= 8 {
                self.with_view(|va| fire_backend::run_float_pred_cuda(va, 1))?
            } else {
                let flat = self.contiguous()?.reshape(&[self.numel()])?;
                flat.with_view(|va| fire_backend::run_float_pred_cuda(va, 1))?
            };
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        if self.device() == Device::Igpu
            && self.numel() > 0
            && self.rank() <= 8
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            return crate::autograd::no_grad(|| self.abs()?.eq_scalar(f64::INFINITY));
        }
        self.float_predicate(f64::is_infinite)
    }

    fn float_predicate(&self, pred: fn(f64) -> bool) -> FireResult<Tensor> {
        if self.device() == Device::Meta || !self.dtype().is_floating_point() {
            return Tensor::zeros(self.dims(), DType::Bool, self.device());
        }
        if self.numel() == 0 {
            return Tensor::from_bool(&[], self.dims(), self.device());
        }
        crate::record_host_fallback(self.device());
        let bytes = self.to_bytes()?;
        let out: Vec<bool> = decode_bytes_to_f64(&bytes, self.dtype())?
            .into_iter()
            .map(pred)
            .collect();
        Tensor::from_bool(&out, self.dims(), self.device())
    }

    /// Elementwise logical negation (`!bool(x)`) accepting `Bool` or numeric dtypes.
    pub fn logical_not(&self) -> FireResult<Tensor> {
        if self.device() == Device::Meta {
            return Tensor::zeros(self.dims(), DType::Bool, Device::Meta);
        }
        if self.numel() == 0 {
            return Tensor::from_bool(&[], self.dims(), self.device());
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let buf = if self.rank() <= 8 {
                self.with_view(fire_backend::run_logical_not_cuda)?
            } else {
                let flat = self.contiguous()?.reshape(&[self.numel()])?;
                flat.with_view(fire_backend::run_logical_not_cuda)?
            };
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        if self.device() == Device::Igpu
            && self.rank() <= 8
            && is_igpu_native_cmp_dtype(self.dtype())
        {
            let buf =
                self.with_view(|va| fire_backend::run_logical_igpu(va, None, 2, self.shape()))?;
            return Ok(Tensor::from_storage_buffer(
                buf,
                self.shape().clone(),
                DType::Bool,
            ));
        }
        crate::record_host_fallback(self.device());
        let out: Vec<bool> = decode_to_bools(self)?.into_iter().map(|b| !b).collect();
        Tensor::from_bool(&out, self.dims(), self.device())
    }

    /// Broadcasted elementwise logical conjunction (`bool(self) && bool(other)`).
    pub fn logical_and(&self, other: &Tensor) -> FireResult<Tensor> {
        self.logical_binary(other, "logical_and", 0, |a, b| a && b)
    }

    /// Broadcasted elementwise logical disjunction (`bool(self) || bool(other)`).
    pub fn logical_or(&self, other: &Tensor) -> FireResult<Tensor> {
        self.logical_binary(other, "logical_or", 1, |a, b| a || b)
    }

    fn logical_binary(
        &self,
        other: &Tensor,
        op: &str,
        op_code: u32,
        f: fn(bool, bool) -> bool,
    ) -> FireResult<Tensor> {
        validate_same_device(op, self, other)?;
        let out_shape = Shape::broadcast(self.shape(), other.shape())?;
        if self.device() == Device::Meta {
            return Tensor::zeros(out_shape.dims(), DType::Bool, Device::Meta);
        }
        if out_shape.numel() == 0 {
            return Tensor::from_bool(&[], out_shape.dims(), self.device());
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let buf = if out_shape.rank() <= 8 {
                Tensor::with_two_views(self, other, |va, vb| {
                    fire_backend::run_logical_binary_cuda(va, vb, &out_shape, op_code)
                })?
            } else {
                let a_flat = self
                    .expand(out_shape.dims())?
                    .contiguous()?
                    .reshape(&[out_shape.numel()])?;
                let b_flat = other
                    .expand(out_shape.dims())?
                    .contiguous()?
                    .reshape(&[out_shape.numel()])?;
                let flat_sh = Shape::new(&[out_shape.numel()]);
                Tensor::with_two_views(&a_flat, &b_flat, |va, vb| {
                    fire_backend::run_logical_binary_cuda(va, vb, &flat_sh, op_code)
                })?
            };
            return Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool));
        }
        let both_exact_int = (self.dtype().is_integer() || self.dtype() == DType::Bool)
            && (other.dtype().is_integer() || other.dtype() == DType::Bool);
        if self.device() == Device::Igpu
            && out_shape.rank() <= 8
            && (both_exact_int
                || (is_igpu_native_cmp_dtype(self.dtype())
                    && is_igpu_native_cmp_dtype(other.dtype())))
        {
            let (a, b) = if self.dtype() == other.dtype() {
                (self.clone(), other.clone())
            } else {
                let a_bool = if self.dtype() == DType::Bool {
                    self.clone()
                } else {
                    crate::autograd::no_grad(|| self.to_dtype(DType::Bool))?
                };
                let b_bool = if other.dtype() == DType::Bool {
                    other.clone()
                } else {
                    crate::autograd::no_grad(|| other.to_dtype(DType::Bool))?
                };
                (a_bool, b_bool)
            };
            let buf = Tensor::with_two_views(&a, &b, |va, vb| {
                fire_backend::run_logical_igpu(va, Some(vb), op_code, &out_shape)
            })?;
            return Ok(Tensor::from_storage_buffer(buf, out_shape, DType::Bool));
        }
        crate::record_host_fallback(self.device());
        let (av, bv) = (decode_to_bools(self)?, decode_to_bools(other)?);
        let out = broadcast_binary_bool(&av, self.shape(), &bv, other.shape(), &out_shape, f)?;
        Tensor::from_bool(&out, out_shape.dims(), self.device())
    }

    /// Returns `true` if any element evaluates to truthy (`false` for an empty tensor).
    pub fn any(&self) -> FireResult<bool> {
        self.bool_reduce_scalar(false, "any")
    }

    /// Returns `true` if all elements evaluate to truthy (`true` for an empty tensor).
    pub fn all(&self) -> FireResult<bool> {
        self.bool_reduce_scalar(true, "all")
    }

    /// Reduces truthiness across all elements with logical OR, returning a 0-D `Bool` tensor.
    pub fn any_tensor(&self) -> FireResult<Tensor> {
        self.bool_reduce_all_tensor(false)
    }

    /// Reduces truthiness across all elements with logical AND, returning a 0-D `Bool` tensor.
    pub fn all_tensor(&self) -> FireResult<Tensor> {
        self.bool_reduce_all_tensor(true)
    }

    fn bool_reduce_all_tensor(&self, is_all: bool) -> FireResult<Tensor> {
        if self.device() == Device::Meta {
            return Tensor::zeros(&[], DType::Bool, Device::Meta);
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let (sh, buf) =
                self.with_view(|vx| fire_backend::run_any_all_cuda(vx, None, false, is_all))?;
            return Ok(Tensor::from_storage_buffer(buf, sh, DType::Bool));
        }
        if self.device() == Device::Igpu {
            let (sh, buf) =
                self.with_view(|vx| fire_backend::run_any_all_igpu(vx, None, false, is_all))?;
            return Ok(Tensor::from_storage_buffer(buf, sh, DType::Bool));
        }
        Tensor::from_bool(
            &[self.bool_reduce_scalar(is_all, if is_all { "all" } else { "any" })?],
            &[],
            self.device(),
        )
    }

    fn bool_reduce_scalar(&self, is_all: bool, op: &str) -> FireResult<bool> {
        if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "Cannot call {op}() on a Meta tensor"
            )));
        }
        if self.numel() == 0 {
            return Ok(is_all);
        }
        if matches!(self.device(), Device::Cuda(_) | Device::Igpu) {
            return Ok(self.bool_reduce_all_tensor(is_all)?.to_bool_vec()?[0]);
        }
        crate::record_host_fallback(self.device());
        let vals = decode_to_bools(self)?;
        Ok(if is_all {
            !vals.contains(&false)
        } else {
            vals.contains(&true)
        })
    }

    /// Reduces truthiness along `dim` with logical OR, returning a `DType::Bool` tensor.
    pub fn any_dim(&self, dim: isize, keepdim: bool) -> FireResult<Tensor> {
        self.bool_reduce_dim(dim, keepdim, false)
    }

    /// Reduces truthiness along `dim` with logical AND, returning a `DType::Bool` tensor.
    pub fn all_dim(&self, dim: isize, keepdim: bool) -> FireResult<Tensor> {
        self.bool_reduce_dim(dim, keepdim, true)
    }

    fn bool_reduce_dim(&self, dim: isize, keepdim: bool, is_all: bool) -> FireResult<Tensor> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return if is_all {
                self.all_tensor()
            } else {
                self.any_tensor()
            };
        };
        let dims = self.dims();
        let mut out_dims = Vec::with_capacity(dims.len());
        for (i, &sz) in dims.iter().enumerate() {
            if i == d {
                if keepdim {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(sz);
            }
        }
        if self.device() == Device::Meta {
            return Tensor::zeros(&out_dims, DType::Bool, Device::Meta);
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let (sh, buf) =
                self.with_view(|vx| fire_backend::run_any_all_cuda(vx, Some(d), keepdim, is_all))?;
            return Ok(Tensor::from_storage_buffer(buf, sh, DType::Bool));
        }
        if self.device() == Device::Igpu {
            let (sh, buf) =
                self.with_view(|vx| fire_backend::run_any_all_igpu(vx, Some(d), keepdim, is_all))?;
            return Ok(Tensor::from_storage_buffer(buf, sh, DType::Bool));
        }
        let out_numel: usize = out_dims.iter().copied().product();
        if out_numel == 0 {
            return Tensor::from_bool(&[], &out_dims, self.device());
        }
        let axis = dims[d];
        if axis == 0 {
            crate::record_host_fallback(self.device());
            return Tensor::from_bool(&vec![is_all; out_numel], &out_dims, self.device());
        }

        crate::record_host_fallback(self.device());
        let vals = decode_to_bools(self)?;
        let outer: usize = dims[..d].iter().copied().product();
        let inner: usize = dims[d + 1..].iter().copied().product();
        let mut out = vec![is_all; out_numel];
        for o in 0..outer {
            let dst_row = &mut out[o * inner..(o + 1) * inner];
            for a in 0..axis {
                let s = (o * axis + a) * inner;
                for (dst, &src) in dst_row.iter_mut().zip(&vals[s..s + inner]) {
                    if is_all {
                        *dst &= src;
                    } else {
                        *dst |= src;
                    }
                }
            }
        }
        Tensor::from_bool(&out, &out_dims, self.device())
    }
}

#[cfg(test)]
mod complex_compare_tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use super::CompareOp;
    use crate::ops::complex_fft::complex;
    use crate::tensor::Tensor;

    #[test]
    fn complex_ordering_rejected_and_eq_ne_logical_use_both_parts() -> FireResult<()> {
        let a = complex(
            &Tensor::from_f32(&[0.0, 1.0, 1.0, 2.0], &[4], Device::Cpu)?,
            &Tensor::from_f32(&[0.0, 0.0, 1.0, 3.0], &[4], Device::Cpu)?,
        )?;
        let b = complex(
            &Tensor::from_f32(&[0.0, 1.0, 1.0, 2.0], &[4], Device::Cpu)?,
            &Tensor::from_f32(&[1.0, 0.0, 0.0, 3.0], &[4], Device::Cpu)?,
        )?;

        for op in [CompareOp::Lt, CompareOp::Le, CompareOp::Gt, CompareOp::Ge] {
            assert!(matches!(
                a.compare(op, &b),
                Err(FireError::DTypeMismatch(_))
            ));
            assert!(matches!(
                a.compare_scalar(op, 1.0),
                Err(FireError::DTypeMismatch(_))
            ));
            assert!(matches!(
                a.compare_scalar_i64(op, 1),
                Err(FireError::DTypeMismatch(_))
            ));
        }

        assert_eq!(
            a.eq_tensor(&b)?.to_bool_vec()?,
            vec![false, true, false, true]
        );
        assert_eq!(
            a.ne_tensor(&b)?.to_bool_vec()?,
            vec![true, false, true, false]
        );
        assert_eq!(
            a.eq_scalar(1.0)?.to_bool_vec()?,
            vec![false, true, false, false]
        );
        assert_eq!(
            a.ne_scalar(1.0)?.to_bool_vec()?,
            vec![true, false, true, true]
        );
        assert_eq!(
            a.compare_scalar_i64(CompareOp::Eq, 1)?.to_bool_vec()?,
            vec![false, true, false, false]
        );
        assert_eq!(
            a.compare_scalar_i64(CompareOp::Ne, 1)?.to_bool_vec()?,
            vec![true, false, true, true]
        );

        // Truthiness: 0 + 1j is true, 0 + 0j is false.
        let z = complex(
            &Tensor::from_f64(&[0.0, 0.0, 1.0], &[3], Device::Cpu)?,
            &Tensor::from_f64(&[0.0, 1.0, 0.0], &[3], Device::Cpu)?,
        )?;
        assert_eq!(z.logical_not()?.to_bool_vec()?, vec![true, false, false]);
        assert_eq!(z.logical_and(&z)?.to_bool_vec()?, vec![false, true, true]);
        assert_eq!(z.logical_or(&z)?.to_bool_vec()?, vec![false, true, true]);
        assert!(z.any()?);
        assert!(!z.all()?);

        // Empty / Meta complex tensors still reject ordering comparisons.
        let empty_c = Tensor::zeros(&[0], DType::Complex64, Device::Cpu)?;
        assert!(matches!(
            empty_c.lt_tensor(&empty_c),
            Err(FireError::DTypeMismatch(_))
        ));
        let meta_c = Tensor::zeros(&[2], DType::Complex128, Device::Meta)?;
        assert!(matches!(
            meta_c.ge_scalar(0.0),
            Err(FireError::DTypeMismatch(_))
        ));
        Ok(())
    }
}
