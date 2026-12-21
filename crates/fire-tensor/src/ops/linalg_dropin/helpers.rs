use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{no_grad, GradNode, SavedSlot};
use crate::ops::complex_fft::complex;
use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct C128 {
    pub(super) re: f64,
    pub(super) im: f64,
}

impl C128 {
    pub(super) const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub(super) const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub(super) const NAN: Self = Self {
        re: f64::NAN,
        im: f64::NAN,
    };

    #[inline]
    pub(super) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(super) const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub(super) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    pub(super) fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    #[inline]
    pub(super) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub(super) fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(super) const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(super) fn maybe_conj(self, do_conj: bool) -> Self {
        if do_conj {
            self.conj()
        } else {
            self
        }
    }

    #[inline]
    pub(super) fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub(super) fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// Overflow-safe Smith's complex division `self / rhs`.
    #[inline]
    pub(super) fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            if rhs.re == 0.0 {
                return Self::new(self.re / 0.0, self.im / 0.0);
            }
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }

    #[inline]
    pub(super) fn exp(self) -> Self {
        let er = self.re.exp();
        let (s, c) = self.im.sin_cos();
        Self {
            re: er * c,
            im: er * s,
        }
    }
}

#[inline]
pub(super) fn validate_real_linalg_float(op: &str, t: &Tensor) -> FireResult<()> {
    if matches!(t.dtype(), DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32 or F64 dtype, got {}",
            t.dtype()
        )))
    }
}

#[inline]
pub(super) fn validate_linalg_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    if matches!(
        t.dtype(),
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32, F64, Complex64, or Complex128 dtype, got {}",
            t.dtype()
        )))
    }
}

pub(super) fn require_matrix_shape<'a>(
    shape: &'a Shape,
    op: &str,
) -> FireResult<(&'a [usize], usize, usize)> {
    let dims = shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected a tensor with at least 2 dimensions, got shape {shape}"
        )));
    }
    let r = dims.len();
    Ok((&dims[..r - 2], dims[r - 2], dims[r - 1]))
}

pub(super) fn require_square_shape<'a>(
    shape: &'a Shape,
    op: &str,
) -> FireResult<(&'a [usize], usize)> {
    let (batch, m, n) = require_matrix_shape(shape, op)?;
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected square matrices (M == N), got shape {shape}"
        )));
    }
    Ok((batch, m))
}

pub(super) fn checked_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: dimension product overflow for {dims:?}"))
        })
    })
}

pub(super) fn shape_with_tail(batch: &[usize], tail: &[usize]) -> FireResult<Shape> {
    let mut dims = Vec::with_capacity(batch.len() + tail.len());
    dims.extend_from_slice(batch);
    dims.extend_from_slice(tail);
    Shape::try_new(&dims)
}

pub(super) fn check_non_inference_outputs(op: &str, outputs: &[&Tensor]) -> FireResult<()> {
    for (i, t) in outputs.iter().enumerate() {
        if t.is_inference() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: cannot attach autograd graph to inference output {i}"
            )));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn adjoint_or_t(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        x.conj()?.transpose(-2, -1)
    } else {
        x.transpose(-2, -1)
    }
}

pub(super) fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let f32_vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32_vals, shape, device)
        }
        other => {
            let t = Tensor::from_f64(vals, shape, device)?;
            no_grad(|| t.to_dtype(other))
        }
    }
}

pub(super) fn c128_vec_to_tensor(
    vals: &[C128],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    match dtype {
        DType::Complex128 => {
            let pairs: Vec<(f64, f64)> = vals.iter().map(|c| (c.re, c.im)).collect();
            Tensor::from_c128(&pairs, shape, device)
        }
        DType::Complex64 => {
            let pairs: Vec<(f32, f32)> = vals.iter().map(|c| (c.re as f32, c.im as f32)).collect();
            Tensor::from_c64(&pairs, shape, device)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "c128_vec_to_tensor: expected Complex64 or Complex128, got {other}"
        ))),
    }
}

pub(super) fn tensor_to_c128_vec(t: &Tensor) -> FireResult<Vec<C128>> {
    let pairs = t.to_c128_vec()?;
    Ok(pairs
        .into_iter()
        .map(|(re, im)| C128::new(re, im))
        .collect())
}

pub(super) fn batched_eye(
    batch: &[usize],
    n: usize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let out_shape = shape_with_tail(batch, &[n, n])?;
    if n == 0 || device == Device::Meta {
        return Tensor::zeros(out_shape.dims(), dtype, device);
    }
    no_grad(|| {
        let real_dt = dtype.real_dtype();
        let idx = Tensor::arange_i64(0, n as i64, 1, DType::I32, device)?;
        let mask = idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)?;
        let one = Tensor::ones(&[1, 1], real_dt, device)?;
        let zero = Tensor::zeros(&[1, 1], real_dt, device)?;
        let eye_real = Tensor::where_cond(&mask, &one, &zero)?;
        let eye_2d = if dtype.is_complex() {
            let zeros_im = Tensor::zeros(&[n, n], real_dt, device)?;
            complex(&eye_real, &zeros_im)?
        } else {
            eye_real
        };
        if batch.is_empty() {
            Ok(eye_2d)
        } else {
            eye_2d.expand(out_shape.dims())?.contiguous()
        }
    })
}

/// Overflow/underflow-safe Euclidean norm of a slice (Blue's / LAPACK `dnrm2` style).
pub(super) fn norm2_f64(x: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    let mut has_inf = false;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() {
            has_inf = true;
            continue;
        }
        let a = v.abs();
        if a > 0.0 {
            if scale < a {
                let r = scale / a;
                ssq = 1.0 + ssq * r * r;
                scale = a;
            } else {
                let r = a / scale;
                ssq += r * r;
            }
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    scale * ssq.sqrt()
}

/// Overflow/underflow-safe Euclidean norm of a complex slice.
pub(super) fn norm2_c128(x: &[C128]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    let mut has_inf = false;
    for &v in x {
        if v.re.is_nan() || v.im.is_nan() {
            return f64::NAN;
        }
        if v.re.is_infinite() || v.im.is_infinite() {
            has_inf = true;
            continue;
        }
        for c in [v.re.abs(), v.im.abs()] {
            if c > 0.0 {
                if scale < c {
                    let r = scale / c;
                    ssq = 1.0 + ssq * r * r;
                    scale = c;
                } else {
                    let r = c / scale;
                    ssq += r * r;
                }
            }
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    scale * ssq.sqrt()
}

pub(super) struct ZeroGradUnaryBackward {
    pub(super) input: SavedSlot<Tensor>,
}

impl GradNode for ZeroGradUnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, _grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let a = self.input.get()?;
        if a.requires_grad() {
            Ok(vec![Some(Tensor::zeros_like(&a)?)])
        } else {
            Ok(vec![None])
        }
    }

    fn release_variables(&self) {
        self.input.release();
    }
}
