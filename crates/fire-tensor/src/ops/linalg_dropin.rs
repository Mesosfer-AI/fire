//! Wave 11 Group 26A linear algebra extensions (`fire.linalg`):
//! - Matrix functions & powers: [`linalg_matrix_exp`], [`linalg_matrix_power`]
//! - Rank, products & norms: [`linalg_matrix_rank`], [`linalg_multi_dot`], [`linalg_vecdot`],
//!   [`linalg_norm`], [`linalg_diagonal`], [`linalg_vander`]
//! - Householder QR primitives: [`geqrf`], [`linalg_householder_product`], [`ormqr`]
//! - Bunch-Kaufman LDL factorization & solve: [`linalg_ldl_factor_ex`], [`linalg_ldl_factor`],
//!   [`linalg_ldl_solve`]
//! - Extended & checked decompositions/solvers: [`linalg_cholesky_ex`], [`cholesky_solve`],
//!   [`linalg_lu_factor_ex`], [`linalg_solve_ex`]
//! - Tensor linear algebra: [`linalg_tensorsolve`], [`linalg_tensorinv`]
//! - Low-rank & iterative eigensolvers: [`svd_lowrank`], [`pca_lowrank`], [`lobpcg`]

use std::sync::Arc;

use fire_backend::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use fire_types::{finfo, DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::comp_search_grid::vander;
use crate::ops::complex_fft::{complex, imag, real, view_as_complex, view_as_real};
use crate::ops::linalg_full::{
    eigvalsh, inv, lu_factor, matrix_norm, qr, solve, solve_triangular, svd, svdvals, MatrixNormOrd,
};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

// ============================================================================
// Internal Complex f64 Arithmetic & Shape/Validation Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct C128 {
    re: f64,
    im: f64,
}

impl C128 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };
    const NAN: Self = Self {
        re: f64::NAN,
        im: f64::NAN,
    };

    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    #[inline]
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn maybe_conj(self, do_conj: bool) -> Self {
        if do_conj {
            self.conj()
        } else {
            self
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// Overflow-safe Smith's complex division `self / rhs`.
    #[inline]
    fn div(self, rhs: Self) -> Self {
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
    fn exp(self) -> Self {
        let er = self.re.exp();
        let (s, c) = self.im.sin_cos();
        Self {
            re: er * c,
            im: er * s,
        }
    }
}

#[inline]
fn validate_real_linalg_float(op: &str, t: &Tensor) -> FireResult<()> {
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
fn validate_linalg_dtype(op: &str, t: &Tensor) -> FireResult<()> {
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

fn require_matrix_shape<'a>(shape: &'a Shape, op: &str) -> FireResult<(&'a [usize], usize, usize)> {
    let dims = shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected a tensor with at least 2 dimensions, got shape {shape}"
        )));
    }
    let r = dims.len();
    Ok((&dims[..r - 2], dims[r - 2], dims[r - 1]))
}

fn require_square_shape<'a>(shape: &'a Shape, op: &str) -> FireResult<(&'a [usize], usize)> {
    let (batch, m, n) = require_matrix_shape(shape, op)?;
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected square matrices (M == N), got shape {shape}"
        )));
    }
    Ok((batch, m))
}

fn checked_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: dimension product overflow for {dims:?}"))
        })
    })
}

fn shape_with_tail(batch: &[usize], tail: &[usize]) -> FireResult<Shape> {
    let mut dims = Vec::with_capacity(batch.len() + tail.len());
    dims.extend_from_slice(batch);
    dims.extend_from_slice(tail);
    Shape::try_new(&dims)
}

fn check_non_inference_outputs(op: &str, outputs: &[&Tensor]) -> FireResult<()> {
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
fn adjoint_or_t(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        x.conj()?.transpose(-2, -1)
    } else {
        x.transpose(-2, -1)
    }
}

fn f64_vec_to_tensor(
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

fn c128_vec_to_tensor(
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

fn tensor_to_c128_vec(t: &Tensor) -> FireResult<Vec<C128>> {
    let pairs = t.to_c128_vec()?;
    Ok(pairs
        .into_iter()
        .map(|(re, im)| C128::new(re, im))
        .collect())
}

fn batched_eye(batch: &[usize], n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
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
fn norm2_f64(x: &[f64]) -> f64 {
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
fn norm2_c128(x: &[C128]) -> f64 {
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

// ============================================================================
// Dense f64 / c128 Matrix Kernels for Padé, LU, Cholesky, Bunch-Kaufman, LOBPCG
// ============================================================================

/// Higham (2005/2009) Padé `[13/13]` threshold for `f64` (`theta_13`).
const PADE13_THETA: f64 = 5.371_920_351_148_152;

/// Exact Padé `[13/13]` numerator/denominator coefficients `b_k = (26 - k)! / (k! * (13 - k)!)`.
const PADE13_COEFFS: [f64; 14] = [
    64_764_752_532_480_000.0,
    32_382_376_266_240_000.0,
    7_771_770_303_897_600.0,
    1_187_353_796_428_800.0,
    129_060_195_264_000.0,
    10_559_470_521_600.0,
    670_442_572_800.0,
    33_522_128_640.0,
    1_323_241_920.0,
    40_840_800.0,
    960_960.0,
    16_380.0,
    182.0,
    1.0,
];

fn matmul_sq_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; n * n];
    for i in 0..n {
        let row_a = &a[i * n..(i + 1) * n];
        let row_c = &mut c[i * n..(i + 1) * n];
        for (k, &aik) in row_a.iter().enumerate() {
            if aik != 0.0 {
                let row_b = &b[k * n..(k + 1) * n];
                for (dst, &bkj) in row_c.iter_mut().zip(row_b) {
                    *dst += aik * bkj;
                }
            }
        }
    }
    c
}

fn matmul_sq_c128(a: &[C128], b: &[C128], n: usize) -> Vec<C128> {
    let mut c = vec![C128::ZERO; n * n];
    for i in 0..n {
        let row_a = &a[i * n..(i + 1) * n];
        let row_c = &mut c[i * n..(i + 1) * n];
        for (k, &aik) in row_a.iter().enumerate() {
            if !aik.is_zero() {
                let row_b = &b[k * n..(k + 1) * n];
                for (dst, &bkj) in row_c.iter_mut().zip(row_b) {
                    *dst = dst.add(aik.mul(bkj));
                }
            }
        }
    }
    c
}

/// Solves `Q X = P` (`n x n` matrix RHS) via partial-pivoting LU in `f64`.
fn solve_sq_mat_f64(q: &[f64], p: &[f64], n: usize) -> Vec<f64> {
    let mut lu = q.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for j in 0..n {
        let mut best_row = j;
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..n {
            let v = lu[i * n + j].abs();
            if v > best_abs {
                best_abs = v;
                best_row = i;
            }
        }
        piv[j] = best_row;
        if best_row != j {
            for c in 0..n {
                lu.swap(j * n + c, best_row * n + c);
            }
        }
        let diag = lu[j * n + j];
        if diag == 0.0 || !diag.is_finite() {
            return vec![f64::NAN; n * n];
        }
        for i in (j + 1)..n {
            let lij = lu[i * n + j] / diag;
            lu[i * n + j] = lij;
            for c in (j + 1)..n {
                lu[i * n + c] -= lij * lu[j * n + c];
            }
        }
    }

    let mut x = p.to_vec();
    for (j, &row_p) in piv.iter().enumerate() {
        if row_p != j {
            for c in 0..n {
                x.swap(j * n + c, row_p * n + c);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let lik = lu[i * n + k];
            if lik != 0.0 {
                for c in 0..n {
                    x[i * n + c] -= lik * x[k * n + c];
                }
            }
        }
    }
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for c in 0..n {
            let mut sum = x[i * n + c];
            for k in (i + 1)..n {
                sum -= lu[i * n + k] * x[k * n + c];
            }
            x[i * n + c] = sum / diag;
        }
    }
    x
}

/// Solves `Q X = P` (`n x n` complex matrix RHS) via partial-pivoting LU in `C128`.
fn solve_sq_mat_c128(q: &[C128], p: &[C128], n: usize) -> Vec<C128> {
    let mut lu = q.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for j in 0..n {
        let mut best_row = j;
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..n {
            let v = lu[i * n + j].abs();
            if v > best_abs {
                best_abs = v;
                best_row = i;
            }
        }
        piv[j] = best_row;
        if best_row != j {
            for c in 0..n {
                lu.swap(j * n + c, best_row * n + c);
            }
        }
        let diag = lu[j * n + j];
        if diag.is_zero() || !diag.is_finite() {
            return vec![C128::NAN; n * n];
        }
        for i in (j + 1)..n {
            let lij = lu[i * n + j].div(diag);
            lu[i * n + j] = lij;
            for c in (j + 1)..n {
                lu[i * n + c] = lu[i * n + c].sub(lij.mul(lu[j * n + c]));
            }
        }
    }

    let mut x = p.to_vec();
    for (j, &row_p) in piv.iter().enumerate() {
        if row_p != j {
            for c in 0..n {
                x.swap(j * n + c, row_p * n + c);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let lik = lu[i * n + k];
            if !lik.is_zero() {
                for c in 0..n {
                    x[i * n + c] = x[i * n + c].sub(lik.mul(x[k * n + c]));
                }
            }
        }
    }
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for c in 0..n {
            let mut sum = x[i * n + c];
            for k in (i + 1)..n {
                sum = sum.sub(lu[i * n + k].mul(x[k * n + c]));
            }
            x[i * n + c] = sum.div(diag);
        }
    }
    x
}

fn scale_down_pow2_f64(vals: &mut [f64], mut s: u32) {
    while s > 0 {
        let step = s.min(1000);
        let factor = 2.0_f64.powi(-(step as i32));
        for v in vals.iter_mut() {
            *v *= factor;
        }
        s -= step;
    }
}

fn scale_down_pow2_c128(vals: &mut [C128], mut s: u32) {
    while s > 0 {
        let step = s.min(1000);
        let factor = 2.0_f64.powi(-(step as i32));
        for v in vals.iter_mut() {
            *v = v.scale(factor);
        }
        s -= step;
    }
}

/// Higham (2005/2009) Padé `[13/13]` scaling-and-squaring matrix exponential in `f64`.
fn matrix_exp_single_f64(a: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0].exp()];
    }
    let mut max_abs = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return vec![f64::NAN; n * n];
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return eye;
    }

    let mut scaled_norm1 = 0.0f64;
    for j in 0..n {
        let mut col_sum = 0.0f64;
        for i in 0..n {
            col_sum += a[i * n + j].abs() / max_abs;
        }
        if col_sum > scaled_norm1 {
            scaled_norm1 = col_sum;
        }
    }
    let log2_norm1 = max_abs.log2() + scaled_norm1.log2();
    let s_f = (log2_norm1 - PADE13_THETA.log2()).ceil().max(0.0);
    let s: u32 = if !s_f.is_finite() || s_f > 1075.0 {
        1075
    } else {
        s_f as u32
    };

    let mut a_s = a.to_vec();
    scale_down_pow2_f64(&mut a_s, s);

    let nn = n * n;
    let a2 = matmul_sq_f64(&a_s, &a_s, n);
    let a4 = matmul_sq_f64(&a2, &a2, n);
    let a6 = matmul_sq_f64(&a2, &a4, n);

    let b = &PADE13_COEFFS;
    let mut w1 = vec![0.0f64; nn];
    let mut w2 = vec![0.0f64; nn];
    let mut z1 = vec![0.0f64; nn];
    let mut z2 = vec![0.0f64; nn];
    for idx in 0..nn {
        w1[idx] = b[13] * a6[idx] + b[11] * a4[idx] + b[9] * a2[idx];
        w2[idx] = b[7] * a6[idx] + b[5] * a4[idx] + b[3] * a2[idx];
        z1[idx] = b[12] * a6[idx] + b[10] * a4[idx] + b[8] * a2[idx];
        z2[idx] = b[6] * a6[idx] + b[4] * a4[idx] + b[2] * a2[idx];
    }
    for i in 0..n {
        w2[i * n + i] += b[1];
        z2[i * n + i] += b[0];
    }

    let a6_w1 = matmul_sq_f64(&a6, &w1, n);
    let mut u_inner = vec![0.0f64; nn];
    for idx in 0..nn {
        u_inner[idx] = a6_w1[idx] + w2[idx];
    }
    let u = matmul_sq_f64(&a_s, &u_inner, n);

    let a6_z1 = matmul_sq_f64(&a6, &z1, n);
    let mut p_mat = vec![0.0f64; nn];
    let mut q_mat = vec![0.0f64; nn];
    for idx in 0..nn {
        let v = a6_z1[idx] + z2[idx];
        p_mat[idx] = v + u[idx];
        q_mat[idx] = v - u[idx];
    }

    let mut r = solve_sq_mat_f64(&q_mat, &p_mat, n);
    for _ in 0..s {
        r = matmul_sq_f64(&r, &r, n);
        if r.iter().all(|v| v.is_nan()) {
            break;
        }
    }
    r
}

/// Higham (2005/2009) Padé `[13/13]` scaling-and-squaring matrix exponential in `C128`.
fn matrix_exp_single_c128(a: &[C128], n: usize) -> Vec<C128> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0].exp()];
    }
    let mut max_abs = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return vec![C128::NAN; n * n];
        }
        let av = v.re.abs().max(v.im.abs());
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![C128::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C128::ONE;
        }
        return eye;
    }

    let mut scaled_norm1 = 0.0f64;
    for j in 0..n {
        let mut col_sum = 0.0f64;
        for i in 0..n {
            let v = a[i * n + j];
            col_sum += (v.re / max_abs).hypot(v.im / max_abs);
        }
        if col_sum > scaled_norm1 {
            scaled_norm1 = col_sum;
        }
    }
    let log2_norm1 = max_abs.log2() + scaled_norm1.log2();
    let s_f = (log2_norm1 - PADE13_THETA.log2()).ceil().max(0.0);
    let s: u32 = if !s_f.is_finite() || s_f > 1075.0 {
        1075
    } else {
        s_f as u32
    };

    let mut a_s = a.to_vec();
    scale_down_pow2_c128(&mut a_s, s);

    let nn = n * n;
    let a2 = matmul_sq_c128(&a_s, &a_s, n);
    let a4 = matmul_sq_c128(&a2, &a2, n);
    let a6 = matmul_sq_c128(&a2, &a4, n);

    let b = &PADE13_COEFFS;
    let mut w1 = vec![C128::ZERO; nn];
    let mut w2 = vec![C128::ZERO; nn];
    let mut z1 = vec![C128::ZERO; nn];
    let mut z2 = vec![C128::ZERO; nn];
    for idx in 0..nn {
        w1[idx] = a6[idx]
            .scale(b[13])
            .add(a4[idx].scale(b[11]))
            .add(a2[idx].scale(b[9]));
        w2[idx] = a6[idx]
            .scale(b[7])
            .add(a4[idx].scale(b[5]))
            .add(a2[idx].scale(b[3]));
        z1[idx] = a6[idx]
            .scale(b[12])
            .add(a4[idx].scale(b[10]))
            .add(a2[idx].scale(b[8]));
        z2[idx] = a6[idx]
            .scale(b[6])
            .add(a4[idx].scale(b[4]))
            .add(a2[idx].scale(b[2]));
    }
    for i in 0..n {
        w2[i * n + i] = w2[i * n + i].add(C128::from_real(b[1]));
        z2[i * n + i] = z2[i * n + i].add(C128::from_real(b[0]));
    }

    let a6_w1 = matmul_sq_c128(&a6, &w1, n);
    let mut u_inner = vec![C128::ZERO; nn];
    for idx in 0..nn {
        u_inner[idx] = a6_w1[idx].add(w2[idx]);
    }
    let u = matmul_sq_c128(&a_s, &u_inner, n);

    let a6_z1 = matmul_sq_c128(&a6, &z1, n);
    let mut p_mat = vec![C128::ZERO; nn];
    let mut q_mat = vec![C128::ZERO; nn];
    for idx in 0..nn {
        let v = a6_z1[idx].add(z2[idx]);
        p_mat[idx] = v.add(u[idx]);
        q_mat[idx] = v.sub(u[idx]);
    }

    let mut r = solve_sq_mat_c128(&q_mat, &p_mat, n);
    for _ in 0..s {
        r = matmul_sq_c128(&r, &r, n);
        if r.iter().all(|v| v.re.is_nan() && v.im.is_nan()) {
            break;
        }
    }
    r
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

struct MatrixExpBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for MatrixExpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, saved_a) = self.state.get()?;
        if !a_orig.requires_grad() {
            return Ok(vec![None]);
        }
        if a_orig.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a_orig)?)]);
        }
        let a_val = if is_grad_enabled() {
            let _ = saved_a.check_and_get()?;
            &a_orig
        } else {
            saved_a.check_and_get()?
        };
        let n = a_val.dims()[a_val.rank() - 1];
        // Block-triangular Fréchet derivative identity:
        // exp([[A^H, G], [0, A^H]])[0..N, N..2N] == D exp(A)^*(G) == grad_A.
        let a_adj = adjoint_or_t(a_val)?;
        let zeros = Tensor::zeros_like(&a_adj)?;
        let top = Tensor::cat(&[&a_adj, grad_output], -1)?;
        let bot = Tensor::cat(&[&zeros, &a_adj], -1)?;
        let block = Tensor::cat(&[&top, &bot], -2)?;
        let exp_block = linalg_matrix_exp(&block)?;
        let ga_view = exp_block.narrow(-2, 0, n)?.narrow(-1, n, n)?;
        let ga = if ga_view.dtype().is_complex() && is_grad_enabled() {
            ga_view
        } else {
            ga_view.contiguous()?
        };
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ZeroGradUnaryBackward {
    input: SavedSlot<Tensor>,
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

struct HouseholderProductBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for HouseholderProductBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, tau, _, _)| vec![a.clone(), tau.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, tau_orig, saved_a, saved_tau) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_tau = tau_orig.requires_grad();
        if !need_a && !need_tau {
            return Ok(vec![None, None]);
        }
        let a_t = saved_a.check_and_get()?;
        let tau_t = saved_tau.check_and_get()?;

        let (batch, m, n) = require_matrix_shape(a_t.shape(), "householder_product_backward")?;
        let k = tau_t.dims()[tau_t.rank() - 1];
        if a_t.device() == Device::Meta || a_t.numel() == 0 || k == 0 {
            let ga = if need_a {
                Some(Tensor::zeros_like(&a_orig)?)
            } else {
                None
            };
            let gt = if need_tau {
                Some(Tensor::zeros_like(&tau_orig)?)
            } else {
                None
            };
            return Ok(vec![ga, gt]);
        }

        let batch_count = checked_product(batch, "householder_product_backward")?;
        let mat_size = m * n;
        let dev = a_t.device();
        let dt = a_t.dtype();
        crate::record_host_fallback(dev);

        if dt.is_complex() {
            let a_all = tensor_to_c128_vec(a_t)?;
            let tau_all = tensor_to_c128_vec(tau_t)?;
            let g_all = tensor_to_c128_vec(grad_output)?;

            let mut ga_all = vec![C128::ZERO; a_all.len()];
            let mut gt_all = vec![C128::ZERO; tau_all.len()];

            for b in 0..batch_count {
                let a_b = &a_all[b * mat_size..(b + 1) * mat_size];
                let tau_b = &tau_all[b * k..(b + 1) * k];
                let mut g_cur = g_all[b * mat_size..(b + 1) * mat_size].to_vec();
                let ga_b = &mut ga_all[b * mat_size..(b + 1) * mat_size];
                let gt_b = &mut gt_all[b * k..(b + 1) * k];

                // Replay forward states Y_j = Q^{(j+1)} for j = k-1 down to 0 so backward is exact
                // even for arbitrary non-unitary (a, tau).
                let mut ys: Vec<Vec<C128>> = vec![Vec::new(); k];
                let mut q_state = vec![C128::ZERO; mat_size];
                for i in 0..n {
                    q_state[i * n + i] = C128::ONE;
                }
                for j in (0..k).rev() {
                    ys[j] = q_state.clone();
                    if j > 0 {
                        let tj = tau_b[j];
                        if !tj.is_zero() {
                            for col in j..n {
                                let mut dot = q_state[j * n + col];
                                for i in (j + 1)..m {
                                    dot = dot.add(a_b[i * n + j].conj().mul(q_state[i * n + col]));
                                }
                                let s = tj.mul(dot);
                                q_state[j * n + col] = q_state[j * n + col].sub(s);
                                for i in (j + 1)..m {
                                    q_state[i * n + col] =
                                        q_state[i * n + col].sub(s.mul(a_b[i * n + j]));
                                }
                            }
                        }
                    }
                }

                for (j, y_j) in ys.iter().enumerate() {
                    let tau_j = tau_b[j];
                    let tau_conj = tau_j.conj();
                    // w = Y_j^H v_j and z = G^H v_j.
                    let mut w = vec![C128::ZERO; n];
                    let mut z = vec![C128::ZERO; n];
                    for c in 0..n {
                        let mut wy = y_j[j * n + c].conj();
                        let mut zg = g_cur[j * n + c].conj();
                        for i in (j + 1)..m {
                            let vi = a_b[i * n + j];
                            wy = wy.add(y_j[i * n + c].conj().mul(vi));
                            zg = zg.add(g_cur[i * n + c].conj().mul(vi));
                        }
                        w[c] = wy;
                        z[c] = zg;
                    }

                    if need_tau {
                        let mut sum = C128::ZERO;
                        for c in 0..n {
                            sum = sum.add(z[c].conj().mul(w[c]));
                        }
                        gt_b[j] = sum.neg();
                    }

                    if need_a {
                        for i in (j + 1)..m {
                            let mut gw = C128::ZERO;
                            let mut yz = C128::ZERO;
                            for c in 0..n {
                                gw = gw.add(g_cur[i * n + c].mul(w[c]));
                                yz = yz.add(y_j[i * n + c].mul(z[c]));
                            }
                            ga_b[i * n + j] = tau_conj.mul(gw).add(tau_j.mul(yz)).neg();
                        }
                    }

                    // Propagate upstream gradient: G^{(j+1)} = H_j^H G^{(j)}
                    for c in 0..n {
                        let dot = z[c].conj();
                        let s = tau_conj.mul(dot);
                        g_cur[j * n + c] = g_cur[j * n + c].sub(s);
                        for i in (j + 1)..m {
                            g_cur[i * n + c] = g_cur[i * n + c].sub(s.mul(a_b[i * n + j]));
                        }
                    }
                }
            }

            let ga = if need_a {
                Some(c128_vec_to_tensor(&ga_all, a_t.dims(), dt, dev)?)
            } else {
                None
            };
            let gt = if need_tau {
                Some(c128_vec_to_tensor(&gt_all, tau_t.dims(), dt, dev)?)
            } else {
                None
            };
            return Ok(vec![ga, gt]);
        }

        let a_all = a_t.to_f64_vec()?;
        let tau_all = tau_t.to_f64_vec()?;
        let g_all = grad_output.to_f64_vec()?;

        let mut ga_all = vec![0.0f64; a_all.len()];
        let mut gt_all = vec![0.0f64; tau_all.len()];

        for b in 0..batch_count {
            let a_b = &a_all[b * mat_size..(b + 1) * mat_size];
            let tau_b = &tau_all[b * k..(b + 1) * k];
            let mut g_cur = g_all[b * mat_size..(b + 1) * mat_size].to_vec();
            let ga_b = &mut ga_all[b * mat_size..(b + 1) * mat_size];
            let gt_b = &mut gt_all[b * k..(b + 1) * k];

            let mut ys: Vec<Vec<f64>> = vec![Vec::new(); k];
            let mut q_state = vec![0.0f64; mat_size];
            for i in 0..n {
                q_state[i * n + i] = 1.0;
            }
            for j in (0..k).rev() {
                ys[j] = q_state.clone();
                if j > 0 {
                    let tj = tau_b[j];
                    if tj != 0.0 {
                        for col in j..n {
                            let mut dot = q_state[j * n + col];
                            for i in (j + 1)..m {
                                dot += a_b[i * n + j] * q_state[i * n + col];
                            }
                            let s = tj * dot;
                            q_state[j * n + col] -= s;
                            for i in (j + 1)..m {
                                q_state[i * n + col] -= s * a_b[i * n + j];
                            }
                        }
                    }
                }
            }

            for (j, y_j) in ys.iter().enumerate() {
                let tau_j = tau_b[j];
                // w = Y_j^T v_j, z = G^T v_j
                let mut w = vec![0.0f64; n];
                let mut z = vec![0.0f64; n];
                for c in 0..n {
                    let mut wy = y_j[j * n + c];
                    let mut zg = g_cur[j * n + c];
                    for i in (j + 1)..m {
                        let vi = a_b[i * n + j];
                        wy += vi * y_j[i * n + c];
                        zg += vi * g_cur[i * n + c];
                    }
                    w[c] = wy;
                    z[c] = zg;
                }

                if need_tau {
                    let mut sum = 0.0f64;
                    for c in 0..n {
                        sum += z[c] * w[c];
                    }
                    gt_b[j] = -sum;
                }

                if need_a {
                    for i in (j + 1)..m {
                        let mut gw = 0.0f64;
                        let mut yz = 0.0f64;
                        for c in 0..n {
                            gw += g_cur[i * n + c] * w[c];
                            yz += y_j[i * n + c] * z[c];
                        }
                        ga_b[i * n + j] = -tau_j * (gw + yz);
                    }
                }

                // G^{(j+1)} = H_j G^{(j)}
                for c in 0..n {
                    let s = tau_j * z[c];
                    g_cur[j * n + c] -= s;
                    for i in (j + 1)..m {
                        g_cur[i * n + c] -= s * a_b[i * n + j];
                    }
                }
            }
        }

        let ga = if need_a {
            Some(f64_vec_to_tensor(&ga_all, a_t.dims(), dt, dev)?)
        } else {
            None
        };
        let gt = if need_tau {
            Some(f64_vec_to_tensor(&gt_all, tau_t.dims(), dt, dev)?)
        } else {
            None
        };
        Ok(vec![ga, gt])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct CholeskyExBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    upper: bool,
}

impl GradNode for CholeskyExBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, saved_l) = self.state.get()?;
        if !a_orig.requires_grad() {
            return Ok(vec![None]);
        }
        if a_orig.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a_orig)?)]);
        }
        let l = saved_l.check_and_get()?;
        let l_ = if self.upper {
            adjoint_or_t(l)?
        } else {
            l.clone()
        };
        let gl_ = if self.upper {
            adjoint_or_t(grad_output)?
        } else {
            grad_output.clone()
        };
        let half_real = Tensor::full_with_dtype(&[1], 0.5, gl_.dtype().real_dtype(), gl_.device())?;
        let m = adjoint_or_t(&l_)?.matmul(&gl_)?;
        let phi = if m.dtype().is_complex() {
            let n = m.dims()[m.rank() - 1];
            let real_dt = m.dtype().real_dtype();
            let dev = m.device();
            let strict_mask = no_grad(|| Tensor::ones(&[n, n], real_dt, dev)?.tril(-1))?;
            let m_strict = m.mul(&strict_mask)?;
            let m_diag_re = real(&m.diagonal(0, -2, -1)?)?;
            let eye_real = batched_eye(&[], n, real_dt, dev)?;
            let m_diag = m_diag_re.unsqueeze(-1)?.mul(&eye_real)?;
            m_strict
                .add(&adjoint_or_t(&m_strict)?)?
                .add(&m_diag)?
                .mul(&half_real)?
        } else {
            let phi_raw = m.tril(0)?;
            phi_raw
                .add(&phi_raw.tril(-1)?.transpose(-2, -1)?)?
                .mul(&half_real)?
        };
        let step1 = solve_triangular(&adjoint_or_t(&l_)?, &phi, true, true, false)?;
        let raw_ga = solve_triangular(&l_, &step1, false, false, false)?;
        let sym_ga = raw_ga.add(&adjoint_or_t(&raw_ga)?)?.mul(&half_real)?;
        Ok(vec![Some(sym_ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// 1. Matrix Exponential & Power
// ============================================================================

/// Computes the matrix exponential `exp(A)` for square `[..., N, N]` real (`F32`/`F64`) or complex
/// (`Complex64`/`Complex128`) tensors using Higham's scaling-and-squaring Padé `[13/13]` algorithm,
/// with exact block-triangular Fréchet-derivative reverse-mode autograd.
///
/// Matches `torch.linalg.matrix_exp`.
pub fn linalg_matrix_exp(a: &Tensor) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_matrix_exp", a)?;
    let (batch, n) = require_square_shape(a.shape(), "linalg_matrix_exp")?;
    let dt = a.dtype();
    let dev = a.device();

    let raw_out = if dev == Device::Meta || a.numel() == 0 {
        Tensor::zeros(a.dims(), dt, dev)?
    } else {
        let batch_count = checked_product(batch, "linalg_matrix_exp")?;
        let mat_size = n.checked_mul(n).ok_or_else(|| {
            FireError::InvalidArgument("linalg_matrix_exp: matrix size overflow".into())
        })?;
        crate::record_host_fallback(dev);
        if dt.is_complex() {
            let a_vals = tensor_to_c128_vec(a)?;
            let mut out_vals = vec![C128::ZERO; a_vals.len()];
            for b in 0..batch_count {
                let slice = &a_vals[b * mat_size..(b + 1) * mat_size];
                let res = matrix_exp_single_c128(slice, n);
                out_vals[b * mat_size..(b + 1) * mat_size].copy_from_slice(&res);
            }
            c128_vec_to_tensor(&out_vals, a.dims(), dt, dev)?
        } else {
            let a_vals = a.to_f64_vec()?;
            let mut out_vals = vec![0.0f64; a_vals.len()];
            for b in 0..batch_count {
                let slice = &a_vals[b * mat_size..(b + 1) * mat_size];
                let res = matrix_exp_single_f64(slice, n);
                out_vals[b * mat_size..(b + 1) * mat_size].copy_from_slice(&res);
            }
            f64_vec_to_tensor(&out_vals, a.dims(), dt, dev)?
        }
    };

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_out);
    }
    check_non_inference_outputs("linalg_matrix_exp", &[&raw_out])?;
    let node = MatrixExpBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(a)?)),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Raises square matrices `[..., N, N]` to an integer power `n` (positive, zero, or negative) via
/// differentiable binary exponentiation, matching `torch.linalg.matrix_power`.
pub fn linalg_matrix_power(a: &Tensor, n: i64) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_matrix_power", a)?;
    let (batch, dim_n) = require_square_shape(a.shape(), "linalg_matrix_power")?;

    if n == 0 {
        let eye = batched_eye(batch, dim_n, a.dtype(), a.device())?;
        if is_grad_enabled() && a.requires_grad() {
            check_non_inference_outputs("linalg_matrix_power", &[&eye])?;
            let node = ZeroGradUnaryBackward {
                input: SavedSlot::new(a.clone()),
            };
            return Ok(eye.attach_grad_fn(Arc::new(node)));
        }
        return Ok(eye);
    }
    if n == 1 {
        return if a.dtype().is_complex() {
            let one = Tensor::ones(&[], a.dtype().real_dtype(), a.device())?;
            a.mul(&one)
        } else {
            a.clone_tensor()
        };
    }

    let mut base = if n < 0 { inv(a)? } else { a.clone() };
    let mut exp = n.unsigned_abs();
    let mut acc: Option<Tensor> = None;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = Some(match acc {
                Some(prev) => prev.matmul(&base)?,
                None => base.clone(),
            });
        }
        exp >>= 1;
        if exp > 0 {
            base = base.matmul(&base)?;
        }
    }
    acc.ok_or_else(|| FireError::BackendError("linalg_matrix_power: empty exponentiation".into()))
}

// ============================================================================
// 2. Rank, Multi-Dot, Vecdot, Unified Norm, Diagonal & Vandermonde
// ============================================================================

/// Computes the numerical rank of matrices `[..., M, N]` as a `DType::I64` tensor of counts,
/// matching `torch.linalg.matrix_rank`.
pub fn linalg_matrix_rank(
    a: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_matrix_rank", a)?;
    let (batch, m, n) = if hermitian {
        let (b, sq) = require_square_shape(a.shape(), "linalg_matrix_rank")?;
        (b, sq, sq)
    } else {
        require_matrix_shape(a.shape(), "linalg_matrix_rank")?
    };

    if a.device() == Device::Meta {
        return Tensor::zeros(batch, DType::I64, Device::Meta);
    }
    let k = m.min(n);
    if k == 0 || a.numel() == 0 {
        return Tensor::zeros(batch, DType::I64, a.device());
    }

    let real_dt = a.dtype().real_dtype();
    let eff_atol = atol.unwrap_or(0.0);
    let eff_rtol = match rtol {
        Some(r) => r,
        None => {
            if atol.is_some() {
                0.0
            } else {
                (m.max(n) as f64) * finfo(real_dt)?.eps
            }
        }
    };

    let counts = no_grad(|| -> FireResult<Vec<i64>> {
        let s = if hermitian {
            eigvalsh(a, 'L')?.abs()?
        } else {
            svdvals(a)?
        };
        let s_vals = s.to_f64_vec()?;
        let batch_count = checked_product(batch, "linalg_matrix_rank")?;
        let mut ranks = Vec::with_capacity(batch_count);
        for b in 0..batch_count {
            let slice = &s_vals[b * k..(b + 1) * k];
            let mut s_max = 0.0f64;
            let mut has_nan = false;
            for &v in slice {
                if v.is_nan() {
                    has_nan = true;
                    break;
                }
                if v > s_max {
                    s_max = v;
                }
            }
            if has_nan {
                ranks.push(0);
                continue;
            }
            let tol = eff_atol.max(eff_rtol * s_max);
            let count = slice.iter().filter(|&&v| v > tol).count() as i64;
            ranks.push(count);
        }
        Ok(ranks)
    })?;

    Tensor::from_i64(&counts, batch, a.device())
}

fn eval_multi_dot_chain(
    mats: &[Tensor],
    split: &[Vec<usize>],
    i: usize,
    j: usize,
) -> FireResult<Tensor> {
    if i == j {
        return Ok(mats[i].clone());
    }
    let m = split[i][j];
    let left = eval_multi_dot_chain(mats, split, i, m)?;
    let right = eval_multi_dot_chain(mats, split, m + 1, j)?;
    left.matmul(&right)
}

/// Efficiently multiplies two or more 2-D matrices (with optional 1-D first and/or last vectors)
/// using optimal Matrix Chain Multiplication dynamic programming (`O(k^3)`), matching
/// `torch.linalg.multi_dot`.
pub fn linalg_multi_dot(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let k = tensors.len();
    if k < 2 {
        return Err(FireError::InvalidArgument(format!(
            "linalg_multi_dot: expects at least 2 tensors, got {k}"
        )));
    }
    let first = tensors[0];
    let first_1d = first.rank() == 1;
    let last_1d = tensors[k - 1].rank() == 1;

    let mut mats = Vec::with_capacity(k);
    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("linalg_multi_dot", first, t)?;
        validate_same_dtype("linalg_multi_dot", first, t)?;
        if !(t.dtype().is_floating_point() || t.dtype().is_complex()) {
            return Err(FireError::DTypeMismatch(format!(
                "linalg_multi_dot: unsupported dtype {}",
                t.dtype()
            )));
        }
        if idx == 0 && t.rank() == 1 {
            mats.push(t.unsqueeze(0)?);
        } else if idx + 1 == k && t.rank() == 1 {
            mats.push(t.unsqueeze(1)?);
        } else if t.rank() == 2 {
            mats.push(t.clone());
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_multi_dot: tensor {idx} has unsupported rank {} (shape {})",
                t.rank(),
                t.shape()
            )));
        }
    }

    let mut p = Vec::with_capacity(k + 1);
    p.push(mats[0].dims()[0]);
    for (idx, m) in mats.iter().enumerate() {
        if m.dims()[0] != p[idx] {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_multi_dot: dimension mismatch between tensor {} ({:?}) and tensor {} ({:?})",
                idx.saturating_sub(1),
                mats[idx.saturating_sub(1)].dims(),
                idx,
                m.dims()
            )));
        }
        p.push(m.dims()[1]);
    }

    let mut cost = vec![vec![0u128; k]; k];
    let mut split = vec![vec![0usize; k]; k];
    for chain_len in 2..=k {
        for i in 0..=(k - chain_len) {
            let j = i + chain_len - 1;
            let mut best_cost = u128::MAX;
            let mut best_m = i;
            for m in i..j {
                let mul_cost = (p[i] as u128)
                    .saturating_mul(p[m + 1] as u128)
                    .saturating_mul(p[j + 1] as u128);
                let cand = cost[i][m]
                    .saturating_add(cost[m + 1][j])
                    .saturating_add(mul_cost);
                if cand < best_cost {
                    best_cost = cand;
                    best_m = m;
                }
            }
            cost[i][j] = best_cost;
            split[i][j] = best_m;
        }
    }

    let mut out = eval_multi_dot_chain(&mats, &split, 0, k - 1)?;
    if first_1d && last_1d {
        out = out.squeeze_dim(0)?.squeeze_dim(0)?;
    } else if first_1d {
        out = out.squeeze_dim(0)?;
    } else if last_1d {
        out = out.squeeze_dim(-1)?;
    }
    Ok(out)
}

/// Computes the batched vector dot product of `x` and `y` along `dim` (conjugating `x` for complex
/// dtypes), matching `torch.linalg.vecdot`.
pub fn linalg_vecdot(x: &Tensor, y: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_same_device("linalg_vecdot", x, y)?;
    if !(x.dtype().is_floating_point() || x.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_vecdot: unsupported dtype {}",
            x.dtype()
        )));
    }
    if !(y.dtype().is_floating_point() || y.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_vecdot: unsupported dtype {}",
            y.dtype()
        )));
    }
    let out_shape = Shape::broadcast(x.shape(), y.shape())?;
    if out_shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_vecdot: inputs must have at least 1 dimension".into(),
        ));
    }
    let d = out_shape.resolve_dim(dim)?;

    let target_dt = DType::promote(x.dtype(), y.dtype());
    let promote = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == target_dt {
            return Ok(t.clone());
        }
        if target_dt.is_complex() {
            let real_dt = target_dt.real_dtype();
            if t.dtype().is_complex() {
                let re = real(t)?.to_dtype(real_dt)?;
                let im = imag(t)?.to_dtype(real_dt)?;
                complex(&re, &im)
            } else {
                let re = if t.dtype() == real_dt {
                    t.clone()
                } else {
                    t.to_dtype(real_dt)?
                };
                let im = Tensor::zeros(re.dims(), real_dt, re.device())?;
                complex(&re, &im)
            }
        } else {
            t.to_dtype(target_dt)
        }
    };

    let xp = promote(x)?;
    let yp = promote(y)?;
    let x_conj = if target_dt.is_complex() {
        xp.conj()?
    } else {
        xp
    };
    let prod = x_conj.mul(&yp)?;
    if target_dt.is_complex() {
        let as_real = view_as_real(&prod)?;
        let summed = as_real.sum_dim(d as isize, false)?;
        view_as_complex(&summed)
    } else {
        prod.sum_dim(d as isize, false)
    }
}

fn parse_vector_norm_ord(ord: Option<&str>) -> FireResult<f64> {
    let Some(raw) = ord else {
        return Ok(2.0);
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "fro" | "nuc" => Err(FireError::InvalidArgument(format!(
            "linalg_norm: matrix norm order '{raw}' is not valid for vector norms"
        ))),
        _ => {
            let p = s.parse::<f64>().map_err(|_| {
                FireError::InvalidArgument(format!(
                    "linalg_norm: invalid vector norm order '{raw}'"
                ))
            })?;
            if p.is_nan() {
                return Err(FireError::InvalidArgument(
                    "linalg_norm: ord cannot be NaN".into(),
                ));
            }
            Ok(p)
        }
    }
}

fn parse_matrix_norm_ord(ord: Option<&str>) -> FireResult<MatrixNormOrd> {
    let Some(raw) = ord else {
        return Ok(MatrixNormOrd::Fro);
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "fro" => Ok(MatrixNormOrd::Fro),
        "nuc" => Ok(MatrixNormOrd::Nuc),
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(MatrixNormOrd::Inf),
        "-inf" | "-infinity" => Ok(MatrixNormOrd::NegInf),
        _ => match s.parse::<f64>() {
            Ok(2.0) => Ok(MatrixNormOrd::Two),
            Ok(-2.0) => Ok(MatrixNormOrd::NegTwo),
            Ok(1.0) => Ok(MatrixNormOrd::One),
            Ok(-1.0) => Ok(MatrixNormOrd::NegOne),
            Ok(v) if v == f64::INFINITY => Ok(MatrixNormOrd::Inf),
            Ok(v) if v == f64::NEG_INFINITY => Ok(MatrixNormOrd::NegInf),
            _ => Err(FireError::InvalidArgument(format!(
                "linalg_norm: unsupported matrix norm order '{raw}'"
            ))),
        },
    }
}

fn vector_norm_real_or_complex(
    a: &Tensor,
    p: f64,
    dims: &[isize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if a.rank() == 0 {
        if dims.len() > 1 {
            return Err(FireError::InvalidArgument(format!(
                "linalg_norm: duplicate or excess dimensions {dims:?} for 0-D scalar"
            )));
        }
        for &d in dims {
            let _ = a.shape().resolve_dim_or_scalar(d)?;
        }
        if p == 0.0 {
            let raw = no_grad(|| {
                let mag = if a.dtype().is_complex() {
                    a.complex_abs()?
                } else {
                    a.clone()
                };
                let nz = mag.ne_scalar(0.0)?;
                let one = Tensor::ones(&[], mag.dtype(), mag.device())?;
                let zero = Tensor::zeros(&[], mag.dtype(), mag.device())?;
                Tensor::where_cond(&nz, &one, &zero)
            })?;
            if is_grad_enabled() && a.requires_grad() {
                check_non_inference_outputs("linalg_norm", &[&raw])?;
                let node = ZeroGradUnaryBackward {
                    input: SavedSlot::new(a.clone()),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }
        return if a.dtype().is_complex() {
            a.complex_abs()
        } else {
            a.abs()
        };
    }
    if a.dtype().is_complex() {
        let mag = a.complex_abs()?;
        mag.vector_norm(p, dims, keepdim)
    } else {
        a.vector_norm(p, dims, keepdim)
    }
}

/// Computes a vector or matrix norm following PyTorch's exact `torch.linalg.norm` dispatch rules.
pub fn linalg_norm(
    a: &Tensor,
    ord: Option<&str>,
    dims: Option<&[isize]>,
    keepdim: bool,
) -> FireResult<Tensor> {
    if !(a.dtype().is_floating_point() || a.dtype().is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_norm: expected floating-point or complex dtype, got {}",
            a.dtype()
        )));
    }

    match dims {
        Some([d]) => {
            let p = parse_vector_norm_ord(ord)?;
            vector_norm_real_or_complex(a, p, &[*d], keepdim)
        }
        Some([d0, d1]) => {
            let mat_ord = parse_matrix_norm_ord(ord)?;
            matrix_norm(a, mat_ord, (*d0, *d1), keepdim)
        }
        Some([]) => {
            if let Some(o) = ord {
                if a.rank() == 2 {
                    let mat_ord = parse_matrix_norm_ord(Some(o))?;
                    return matrix_norm(a, mat_ord, (0, 1), keepdim);
                }
                if a.rank() <= 1 {
                    let p = parse_vector_norm_ord(Some(o))?;
                    return vector_norm_real_or_complex(a, p, &[], keepdim);
                }
                return Err(FireError::InvalidArgument(format!(
                    "linalg_norm: ord='{o}' with empty dims requires a 1-D or 2-D tensor, got rank {}",
                    a.rank()
                )));
            }
            vector_norm_real_or_complex(a, 2.0, &[], keepdim)
        }
        Some(ds) => Err(FireError::InvalidArgument(format!(
            "linalg_norm: dims must be a 1- or 2-element slice, got {} dims",
            ds.len()
        ))),
        None => match a.rank() {
            0 => {
                let p = parse_vector_norm_ord(ord)?;
                vector_norm_real_or_complex(a, p, &[], keepdim)
            }
            1 => {
                let p = parse_vector_norm_ord(ord)?;
                vector_norm_real_or_complex(a, p, &[0], keepdim)
            }
            2 => {
                let mat_ord = parse_matrix_norm_ord(ord)?;
                matrix_norm(a, mat_ord, (0, 1), keepdim)
            }
            rank => {
                if let Some(o) = ord {
                    return Err(FireError::InvalidArgument(format!(
                        "linalg_norm: when dims is None and ord ('{o}') is specified, \
                         input must be 1-D or 2-D, got {rank}-D shape {}",
                        a.shape()
                    )));
                }
                vector_norm_real_or_complex(a, 2.0, &[], keepdim)
            }
        },
    }
}

/// Alias for [`Tensor::diagonal`] matching `torch.linalg.diagonal` (PyTorch defaults:
/// `offset = 0`, `dim1 = -2`, `dim2 = -1`).
pub fn linalg_diagonal(a: &Tensor, offset: isize, dim1: isize, dim2: isize) -> FireResult<Tensor> {
    a.diagonal(offset, dim1, dim2)
}

/// Generates an increasing Vandermonde matrix `[..., M, N]` (`[1, x, x^2, ..., x^{N-1}]`) from a
/// 1-D or batched `[..., M]` tensor `x`, matching `torch.linalg.vander`.
pub fn linalg_vander(x: &Tensor, n: Option<usize>) -> FireResult<Tensor> {
    if x.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_vander: expects a tensor with at least 1 dimension, got 0-D scalar".into(),
        ));
    }

    let dims = x.dims();
    let m = dims[dims.len() - 1];
    let cols = n.unwrap_or(m);
    let dt = x.dtype();
    let dev = x.device();

    if dt.is_floating_point() || dt.is_complex() {
        let mut out_dims = dims.to_vec();
        out_dims.push(cols);
        if cols == 0 || cols == 1 {
            let raw = if cols == 0 {
                Tensor::zeros(&out_dims, dt, dev)?
            } else {
                Tensor::ones(&out_dims, dt, dev)?
            };
            if is_grad_enabled() && x.requires_grad() {
                check_non_inference_outputs("linalg_vander", &[&raw])?;
                let node = ZeroGradUnaryBackward {
                    input: SavedSlot::new(x.clone()),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }
        let mut powers: Vec<Tensor> = Vec::with_capacity(cols);
        powers.push(Tensor::ones(dims, dt, dev)?);
        powers.push(x.clone());
        for k in 2..cols {
            let half = k / 2;
            let p = powers[half].mul(&powers[k - half])?;
            powers.push(p);
        }
        let refs: Vec<&Tensor> = powers.iter().collect();
        return Tensor::stack(&refs, -1);
    }

    if x.rank() == 1 {
        return vander(x, n, true);
    }
    let flat_len = x.numel();
    let flat = x.reshape(&[flat_len])?;
    let v_flat = vander(&flat, Some(cols), true)?;
    let mut out_dims = dims.to_vec();
    out_dims.push(cols);
    v_flat.reshape(&out_dims)
}

// ============================================================================
// 3. Householder QR Primitives (`geqrf`, `linalg_householder_product`, `ormqr`)
// ============================================================================

fn geqrf_single_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let mut work = a.to_vec();
    let mut taus = vec![0.0f64; k];
    let mut tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        tail.clear();
        for i in (j + 1)..m {
            tail.push(work[i * n + j]);
        }
        let tail_norm = norm2_f64(&tail);
        if tail_norm == 0.0 {
            taus[j] = 0.0;
            continue;
        }
        let full_norm = x0.hypot(tail_norm);
        let alpha = if x0 >= 0.0 { -full_norm } else { full_norm };
        let tau = (alpha - x0) / alpha;
        let denom = x0 - alpha;
        taus[j] = tau;
        work[j * n + j] = alpha;
        for i in (j + 1)..m {
            work[i * n + j] /= denom;
        }

        for col in (j + 1)..n {
            let mut dot = work[j * n + col];
            for i in (j + 1)..m {
                dot += work[i * n + j] * work[i * n + col];
            }
            let s = tau * dot;
            work[j * n + col] -= s;
            for i in (j + 1)..m {
                work[i * n + col] -= s * work[i * n + j];
            }
        }
    }
    (work, taus)
}

fn geqrf_single_c128(a: &[C128], m: usize, n: usize) -> (Vec<C128>, Vec<C128>) {
    let k = m.min(n);
    let mut work = a.to_vec();
    let mut taus = vec![C128::ZERO; k];
    let mut tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        tail.clear();
        for i in (j + 1)..m {
            tail.push(work[i * n + j]);
        }
        let tail_norm = norm2_c128(&tail);
        if tail_norm == 0.0 && x0.im == 0.0 {
            taus[j] = C128::ZERO;
            continue;
        }
        let full_norm = x0.abs().hypot(tail_norm);
        let alpha = if x0.re >= 0.0 { -full_norm } else { full_norm };
        let tau = C128::new((alpha - x0.re) / alpha, -x0.im / alpha);
        let tau_conj = tau.conj();
        let denom = x0.sub(C128::from_real(alpha));
        taus[j] = tau;
        work[j * n + j] = C128::from_real(alpha);
        for i in (j + 1)..m {
            work[i * n + j] = work[i * n + j].div(denom);
        }

        // Apply H_j^H = I - conj(tau) * v * v^H from the left to trailing columns (j+1)..n
        for col in (j + 1)..n {
            let mut dot = work[j * n + col];
            for i in (j + 1)..m {
                dot = dot.add(work[i * n + j].conj().mul(work[i * n + col]));
            }
            let s = tau_conj.mul(dot);
            work[j * n + col] = work[j * n + col].sub(s);
            for i in (j + 1)..m {
                work[i * n + col] = work[i * n + col].sub(s.mul(work[i * n + j]));
            }
        }
    }
    (work, taus)
}

/// Computes the LAPACK-format Householder QR factorization `(H, tau)` with `R` packed in the upper
/// triangle of `H`, unit-diagonal Householder reflector tails below the diagonal, and reflector
/// scaling factors `tau [..., min(M, N)]`, matching `torch.geqrf`.
pub fn geqrf(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_linalg_dtype("geqrf", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "geqrf")?;
    let k = m.min(n);
    let tau_shape = shape_with_tail(batch, &[k])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || a.numel() == 0 {
        return Ok((
            Tensor::zeros(a.dims(), dt, dev)?,
            Tensor::zeros(tau_shape.dims(), dt, dev)?,
        ));
    }

    let batch_count = checked_product(batch, "geqrf")?;
    let mat_size = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("geqrf: matrix size overflow".into()))?;
    crate::record_host_fallback(dev);

    if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(a)?;
        let mut h_all = vec![C128::ZERO; a_vals.len()];
        let mut tau_all = vec![C128::ZERO; tau_shape.checked_numel()?];
        for b in 0..batch_count {
            let (hb, tb) = geqrf_single_c128(&a_vals[b * mat_size..(b + 1) * mat_size], m, n);
            h_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&hb);
            if k > 0 {
                tau_all[b * k..(b + 1) * k].copy_from_slice(&tb);
            }
        }
        Ok((
            c128_vec_to_tensor(&h_all, a.dims(), dt, dev)?,
            c128_vec_to_tensor(&tau_all, tau_shape.dims(), dt, dev)?,
        ))
    } else {
        let a_vals = a.to_f64_vec()?;
        let mut h_all = vec![0.0f64; a_vals.len()];
        let mut tau_all = vec![0.0f64; tau_shape.checked_numel()?];
        for b in 0..batch_count {
            let (hb, tb) = geqrf_single_f64(&a_vals[b * mat_size..(b + 1) * mat_size], m, n);
            h_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&hb);
            if k > 0 {
                tau_all[b * k..(b + 1) * k].copy_from_slice(&tb);
            }
        }
        Ok((
            f64_vec_to_tensor(&h_all, a.dims(), dt, dev)?,
            f64_vec_to_tensor(&tau_all, tau_shape.dims(), dt, dev)?,
        ))
    }
}

fn householder_product_single_f64(
    a: &[f64],
    tau: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let mut q = vec![0.0f64; m * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for j in (0..k).rev() {
        let tj = tau[j];
        if tj == 0.0 {
            continue;
        }
        for col in j..n {
            let mut dot = q[j * n + col];
            for i in (j + 1)..m {
                dot += a[i * n + j] * q[i * n + col];
            }
            let s = tj * dot;
            q[j * n + col] -= s;
            for i in (j + 1)..m {
                q[i * n + col] -= s * a[i * n + j];
            }
        }
    }
    q
}

fn householder_product_single_c128(
    a: &[C128],
    tau: &[C128],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<C128> {
    let mut q = vec![C128::ZERO; m * n];
    for i in 0..n {
        q[i * n + i] = C128::ONE;
    }
    for j in (0..k).rev() {
        let tj = tau[j];
        if tj.is_zero() {
            continue;
        }
        for col in j..n {
            let mut dot = q[j * n + col];
            for i in (j + 1)..m {
                dot = dot.add(a[i * n + j].conj().mul(q[i * n + col]));
            }
            let s = tj.mul(dot);
            q[j * n + col] = q[j * n + col].sub(s);
            for i in (j + 1)..m {
                q[i * n + col] = q[i * n + col].sub(s.mul(a[i * n + j]));
            }
        }
    }
    q
}

/// Computes the first `N` columns of the orthogonal/unitary matrix `Q = H_0 H_1 ... H_{k-1} I_{M,N}`
/// from packed Householder reflectors `(a, tau)` (as returned by [`geqrf`]), with analytical
/// reverse-mode autograd, matching `torch.linalg.householder_product`.
pub fn linalg_householder_product(a: &Tensor, tau: &Tensor) -> FireResult<Tensor> {
    validate_same_device("linalg_householder_product", a, tau)?;
    validate_same_dtype("linalg_householder_product", a, tau)?;
    validate_linalg_dtype("linalg_householder_product", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "linalg_householder_product")?;
    if m < n {
        return Err(FireError::InvalidArgument(format!(
            "linalg_householder_product: expected m >= n (rows >= cols), got shape {}",
            a.shape()
        )));
    }
    if tau.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_householder_product: tau must have at least 1 dimension".into(),
        ));
    }
    let tau_batch = &tau.dims()[..tau.rank() - 1];
    let k = tau.dims()[tau.rank() - 1];
    if tau_batch != batch {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_householder_product: batch dims of a ({batch:?}) and tau ({tau_batch:?}) must match"
        )));
    }
    if k > n {
        return Err(FireError::InvalidArgument(format!(
            "linalg_householder_product: tau last dim ({k}) must be <= a.size(-1) ({n})"
        )));
    }

    let dt = a.dtype();
    let dev = a.device();
    let raw_q = if dev == Device::Meta || a.numel() == 0 {
        Tensor::zeros(a.dims(), dt, dev)?
    } else {
        let batch_count = checked_product(batch, "linalg_householder_product")?;
        let mat_size = m * n;
        crate::record_host_fallback(dev);
        if dt.is_complex() {
            let a_vals = tensor_to_c128_vec(a)?;
            let tau_vals = tensor_to_c128_vec(tau)?;
            let mut q_all = vec![C128::ZERO; a_vals.len()];
            for b in 0..batch_count {
                let qb = householder_product_single_c128(
                    &a_vals[b * mat_size..(b + 1) * mat_size],
                    &tau_vals[b * k..(b + 1) * k],
                    m,
                    n,
                    k,
                );
                q_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&qb);
            }
            c128_vec_to_tensor(&q_all, a.dims(), dt, dev)?
        } else {
            let a_vals = a.to_f64_vec()?;
            let tau_vals = tau.to_f64_vec()?;
            let mut q_all = vec![0.0f64; a_vals.len()];
            for b in 0..batch_count {
                let qb = householder_product_single_f64(
                    &a_vals[b * mat_size..(b + 1) * mat_size],
                    &tau_vals[b * k..(b + 1) * k],
                    m,
                    n,
                    k,
                );
                q_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&qb);
            }
            f64_vec_to_tensor(&q_all, a.dims(), dt, dev)?
        }
    };

    if !is_grad_enabled() || !(a.requires_grad() || tau.requires_grad()) {
        return Ok(raw_q);
    }
    check_non_inference_outputs("linalg_householder_product", &[&raw_q])?;
    let node = HouseholderProductBackward {
        state: SavedSlot::new((
            a.clone(),
            tau.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(tau)?,
        )),
    };
    Ok(raw_q.attach_grad_fn(Arc::new(node)))
}

#[allow(clippy::too_many_arguments)]
fn ormqr_single_f64(
    a: &[f64],
    a_cols: usize,
    tau: &[f64],
    other: &[f64],
    m_o: usize,
    n_o: usize,
    k: usize,
    left: bool,
    transpose: bool,
) -> Vec<f64> {
    let mut c = other.to_vec();
    if k == 0 || m_o == 0 || n_o == 0 {
        return c;
    }
    let mn = if left { m_o } else { n_o };
    let apply_left_j = |c: &mut [f64], j: usize| {
        let tj = tau[j];
        if tj == 0.0 {
            return;
        }
        for col in 0..n_o {
            let mut dot = c[j * n_o + col];
            for i in (j + 1)..mn {
                dot += a[i * a_cols + j] * c[i * n_o + col];
            }
            let s = tj * dot;
            c[j * n_o + col] -= s;
            for i in (j + 1)..mn {
                c[i * n_o + col] -= s * a[i * a_cols + j];
            }
        }
    };
    let apply_right_j = |c: &mut [f64], j: usize| {
        let tj = tau[j];
        if tj == 0.0 {
            return;
        }
        for row in 0..m_o {
            let mut dot = c[row * n_o + j];
            for i in (j + 1)..mn {
                dot += c[row * n_o + i] * a[i * a_cols + j];
            }
            let s = tj * dot;
            c[row * n_o + j] -= s;
            for i in (j + 1)..mn {
                c[row * n_o + i] -= s * a[i * a_cols + j];
            }
        }
    };

    match (left, transpose) {
        (true, false) => {
            for j in (0..k).rev() {
                apply_left_j(&mut c, j);
            }
        }
        (true, true) => {
            for j in 0..k {
                apply_left_j(&mut c, j);
            }
        }
        (false, false) => {
            for j in 0..k {
                apply_right_j(&mut c, j);
            }
        }
        (false, true) => {
            for j in (0..k).rev() {
                apply_right_j(&mut c, j);
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn ormqr_single_c128(
    a: &[C128],
    a_cols: usize,
    tau: &[C128],
    other: &[C128],
    m_o: usize,
    n_o: usize,
    k: usize,
    left: bool,
    transpose: bool,
) -> Vec<C128> {
    let mut c = other.to_vec();
    if k == 0 || m_o == 0 || n_o == 0 {
        return c;
    }
    let mn = if left { m_o } else { n_o };
    let apply_left_j = |c: &mut [C128], j: usize, conj_tau: bool| {
        let tj = tau[j].maybe_conj(conj_tau);
        if tj.is_zero() {
            return;
        }
        for col in 0..n_o {
            let mut dot = c[j * n_o + col];
            for i in (j + 1)..mn {
                dot = dot.add(a[i * a_cols + j].conj().mul(c[i * n_o + col]));
            }
            let s = tj.mul(dot);
            c[j * n_o + col] = c[j * n_o + col].sub(s);
            for i in (j + 1)..mn {
                c[i * n_o + col] = c[i * n_o + col].sub(s.mul(a[i * a_cols + j]));
            }
        }
    };
    let apply_right_j = |c: &mut [C128], j: usize, conj_tau: bool| {
        let tj = tau[j].maybe_conj(conj_tau);
        if tj.is_zero() {
            return;
        }
        for row in 0..m_o {
            let mut dot = c[row * n_o + j];
            for i in (j + 1)..mn {
                dot = dot.add(c[row * n_o + i].mul(a[i * a_cols + j]));
            }
            let s = tj.mul(dot);
            c[row * n_o + j] = c[row * n_o + j].sub(s);
            for i in (j + 1)..mn {
                c[row * n_o + i] = c[row * n_o + i].sub(s.mul(a[i * a_cols + j].conj()));
            }
        }
    };

    match (left, transpose) {
        (true, false) => {
            for j in (0..k).rev() {
                apply_left_j(&mut c, j, false);
            }
        }
        (true, true) => {
            for j in 0..k {
                apply_left_j(&mut c, j, true);
            }
        }
        (false, false) => {
            for j in 0..k {
                apply_right_j(&mut c, j, false);
            }
        }
        (false, true) => {
            for j in (0..k).rev() {
                apply_right_j(&mut c, j, true);
            }
        }
    }
    c
}

/// Multiplies `other` on the left (`Q @ other` / `Q^H @ other`) or right (`other @ Q` / `other @ Q^H`)
/// by the orthogonal/unitary matrix `Q` represented by Householder reflectors `(a, tau)` without
/// forming full `M x M` `Q`, matching `torch.ormqr`.
pub fn ormqr(
    a: &Tensor,
    tau: &Tensor,
    other: &Tensor,
    left: bool,
    transpose: bool,
) -> FireResult<Tensor> {
    validate_same_device("ormqr", a, tau)?;
    validate_same_device("ormqr", a, other)?;
    validate_same_dtype("ormqr", a, tau)?;
    validate_same_dtype("ormqr", a, other)?;
    validate_linalg_dtype("ormqr", a)?;

    let (a_batch, mn, a_cols) = require_matrix_shape(a.shape(), "ormqr")?;
    if tau.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "ormqr: tau must have at least 1 dimension".into(),
        ));
    }
    let tau_batch = &tau.dims()[..tau.rank() - 1];
    let k = tau.dims()[tau.rank() - 1];
    let (o_batch, m_o, n_o) = require_matrix_shape(other.shape(), "ormqr")?;

    let expected_mn = if left { m_o } else { n_o };
    if mn != expected_mn {
        return Err(FireError::ShapeMismatch(format!(
            "ormqr: a.size(-2) ({mn}) must match other.size({}) ({expected_mn}) for left={left}",
            if left { -2 } else { -1 }
        )));
    }
    if k > mn || k > a_cols {
        return Err(FireError::InvalidArgument(format!(
            "ormqr: tau last dim ({k}) must be <= min(a.size(-2)={mn}, a.size(-1)={a_cols})"
        )));
    }

    let b_at = Shape::broadcast(&Shape::try_new(a_batch)?, &Shape::try_new(tau_batch)?)?;
    let out_batch_shape = Shape::broadcast(&b_at, &Shape::try_new(o_batch)?)?;
    let out_batch = out_batch_shape.dims();
    let out_shape = shape_with_tail(out_batch, &[m_o, n_o])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(out_shape.dims(), dt, dev);
    }

    let a_exp_shape = shape_with_tail(out_batch, &[mn, a_cols])?;
    let tau_exp_shape = shape_with_tail(out_batch, &[k])?;
    let a_exp = if a.dims() == a_exp_shape.dims() {
        a.clone()
    } else {
        a.expand(a_exp_shape.dims())?
    };
    let tau_exp = if tau.dims() == tau_exp_shape.dims() {
        tau.clone()
    } else {
        tau.expand(tau_exp_shape.dims())?
    };
    let o_exp = if other.dims() == out_shape.dims() {
        other.clone()
    } else {
        other.expand(out_shape.dims())?
    };

    let batch_count = checked_product(out_batch, "ormqr")?;
    let a_mat = mn * a_cols;
    let o_mat = m_o * n_o;
    crate::record_host_fallback(dev);

    if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(&a_exp)?;
        let tau_vals = tensor_to_c128_vec(&tau_exp)?;
        let o_vals = tensor_to_c128_vec(&o_exp)?;
        let mut out_all = vec![C128::ZERO; o_vals.len()];
        for b in 0..batch_count {
            let res = ormqr_single_c128(
                &a_vals[b * a_mat..(b + 1) * a_mat],
                a_cols,
                &tau_vals[b * k..(b + 1) * k],
                &o_vals[b * o_mat..(b + 1) * o_mat],
                m_o,
                n_o,
                k,
                left,
                transpose,
            );
            out_all[b * o_mat..(b + 1) * o_mat].copy_from_slice(&res);
        }
        c128_vec_to_tensor(&out_all, out_shape.dims(), dt, dev)
    } else {
        let a_vals = a_exp.to_f64_vec()?;
        let tau_vals = tau_exp.to_f64_vec()?;
        let o_vals = o_exp.to_f64_vec()?;
        let mut out_all = vec![0.0f64; o_vals.len()];
        for b in 0..batch_count {
            let res = ormqr_single_f64(
                &a_vals[b * a_mat..(b + 1) * a_mat],
                a_cols,
                &tau_vals[b * k..(b + 1) * k],
                &o_vals[b * o_mat..(b + 1) * o_mat],
                m_o,
                n_o,
                k,
                left,
                transpose,
            );
            out_all[b * o_mat..(b + 1) * o_mat].copy_from_slice(&res);
        }
        f64_vec_to_tensor(&out_all, out_shape.dims(), dt, dev)
    }
}

// ============================================================================
// 4. Bunch-Kaufman Symmetric / Hermitian LDL Factorization & Solve
// ============================================================================

/// Bunch-Kaufman partial-pivoting threshold `(1 + sqrt(17)) / 8`.
const BK_ALPHA: f64 = 0.640_388_203_202_207_6;

/// Unblocked LAPACK `dsytf2` (lower triangle) Bunch-Kaufman factorization in `f64`.
/// Returns `(ld [n, n], pivots_1based [n], info)`.
fn ldl_factor_single_f64(a: &[f64], n: usize) -> (Vec<f64>, Vec<i32>, i32) {
    let mut ld = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            ld[i * n + j] = a[i * n + j];
        }
    }
    let mut pivots = vec![0i32; n];
    let mut info = 0i32;
    let mut k = 0usize;

    while k < n {
        let absakk = ld[k * n + k].abs();
        let mut imax = k;
        let mut colmax = 0.0f64;
        for i in (k + 1)..n {
            let v = ld[i * n + k].abs();
            if v > colmax {
                colmax = v;
                imax = i;
            }
        }

        if absakk.max(colmax) == 0.0 || absakk.is_nan() {
            if info == 0 {
                info = (k + 1) as i32;
            }
            pivots[k] = (k + 1) as i32;
            k += 1;
            continue;
        }

        let (kstep, kp) = if absakk >= BK_ALPHA * colmax {
            (1usize, k)
        } else {
            let mut rowmax = 0.0f64;
            for j in k..imax {
                let v = ld[imax * n + j].abs();
                if v > rowmax {
                    rowmax = v;
                }
            }
            for i in (imax + 1)..n {
                let v = ld[i * n + imax].abs();
                if v > rowmax {
                    rowmax = v;
                }
            }
            if absakk >= BK_ALPHA * colmax * (colmax / rowmax) {
                (1usize, k)
            } else if ld[imax * n + imax].abs() >= BK_ALPHA * rowmax {
                (1usize, imax)
            } else {
                (2usize, imax)
            }
        };

        let kk = k + kstep - 1;
        if kp != kk {
            // 1. Active trailing columns k..kk (only col k when kstep == 2; never prior L cols 0..k)
            for j in k..kk {
                ld.swap(kk * n + j, kp * n + j);
            }
            // 2. Entries strictly between kk and kp (symmetric partner swap in lower triangle)
            for i in (kk + 1)..kp {
                ld.swap(i * n + kk, kp * n + i);
            }
            // 3. Entries strictly below kp
            for i in (kp + 1)..n {
                ld.swap(i * n + kk, i * n + kp);
            }
            // 4. Diagonal entries
            ld.swap(kk * n + kk, kp * n + kp);
        }

        if kstep == 1 {
            pivots[k] = (kp + 1) as i32;
            let d11 = ld[k * n + k];
            if d11 == 0.0 || !d11.is_finite() {
                if info == 0 {
                    info = (k + 1) as i32;
                }
            } else if k + 1 < n {
                let r1 = 1.0 / d11;
                for j in (k + 1)..n {
                    let ljk = ld[j * n + k] * r1;
                    for i in j..n {
                        ld[i * n + j] -= ld[i * n + k] * ljk;
                    }
                }
                for i in (k + 1)..n {
                    ld[i * n + k] *= r1;
                }
            }
            k += 1;
        } else {
            let neg_piv = -((kp + 1) as i32);
            pivots[k] = neg_piv;
            pivots[k + 1] = neg_piv;
            if k + 2 < n {
                let d21 = ld[(k + 1) * n + k];
                let d11 = ld[(k + 1) * n + (k + 1)] / d21;
                let d22 = ld[k * n + k] / d21;
                let denom = d11 * d22 - 1.0;
                if denom == 0.0 || !denom.is_finite() {
                    if info == 0 {
                        info = (k + 1) as i32;
                    }
                } else {
                    let t = 1.0 / denom;
                    let d21_inv = t / d21;
                    for j in (k + 2)..n {
                        let wk = d21_inv * (d11 * ld[j * n + k] - ld[j * n + (k + 1)]);
                        let wkp1 = d21_inv * (d22 * ld[j * n + (k + 1)] - ld[j * n + k]);
                        for i in j..n {
                            ld[i * n + j] -= ld[i * n + k] * wk + ld[i * n + (k + 1)] * wkp1;
                        }
                        ld[j * n + k] = wk;
                        ld[j * n + (k + 1)] = wkp1;
                    }
                }
            } else {
                let d21 = ld[(k + 1) * n + k];
                let det = ld[k * n + k] * ld[(k + 1) * n + (k + 1)] - d21 * d21;
                if (det == 0.0 || !det.is_finite()) && info == 0 {
                    info = (k + 1) as i32;
                }
            }
            k += 2;
        }
    }

    (ld, pivots, info)
}

/// Unblocked LAPACK `zsytf2` / `zhetf2` (lower triangle) Bunch-Kaufman factorization in `C128`.
fn ldl_factor_single_c128(a: &[C128], n: usize, hermitian: bool) -> (Vec<C128>, Vec<i32>, i32) {
    let mut ld = vec![C128::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut v = a[i * n + j];
            if hermitian && i == j {
                v.im = 0.0;
            }
            ld[i * n + j] = v;
        }
    }
    let mut pivots = vec![0i32; n];
    let mut info = 0i32;
    let mut k = 0usize;

    while k < n {
        let absakk = if hermitian {
            ld[k * n + k].re.abs()
        } else {
            ld[k * n + k].abs()
        };
        let mut imax = k;
        let mut colmax = 0.0f64;
        for i in (k + 1)..n {
            let v = ld[i * n + k].abs();
            if v > colmax {
                colmax = v;
                imax = i;
            }
        }

        if absakk.max(colmax) == 0.0 || absakk.is_nan() {
            if info == 0 {
                info = (k + 1) as i32;
            }
            pivots[k] = (k + 1) as i32;
            k += 1;
            continue;
        }

        let (kstep, kp) = if absakk >= BK_ALPHA * colmax {
            (1usize, k)
        } else {
            let mut rowmax = 0.0f64;
            for j in k..imax {
                let v = ld[imax * n + j].abs();
                if v > rowmax {
                    rowmax = v;
                }
            }
            for i in (imax + 1)..n {
                let v = ld[i * n + imax].abs();
                if v > rowmax {
                    rowmax = v;
                }
            }
            let absaimax = if hermitian {
                ld[imax * n + imax].re.abs()
            } else {
                ld[imax * n + imax].abs()
            };
            if absakk >= BK_ALPHA * colmax * (colmax / rowmax) {
                (1usize, k)
            } else if absaimax >= BK_ALPHA * rowmax {
                (1usize, imax)
            } else {
                (2usize, imax)
            }
        };

        let kk = k + kstep - 1;
        if kp != kk {
            for j in k..kk {
                ld.swap(kk * n + j, kp * n + j);
            }
            for i in (kk + 1)..kp {
                let t1 = ld[i * n + kk];
                let t2 = ld[kp * n + i];
                ld[i * n + kk] = t2.maybe_conj(hermitian);
                ld[kp * n + i] = t1.maybe_conj(hermitian);
            }
            for i in (kp + 1)..n {
                ld.swap(i * n + kk, i * n + kp);
            }
            ld.swap(kk * n + kk, kp * n + kp);
            if hermitian {
                ld[kp * n + kk] = ld[kp * n + kk].conj();
            }
        }

        if kstep == 1 {
            pivots[k] = (kp + 1) as i32;
            let d11 = ld[k * n + k];
            if d11.is_zero() || !d11.is_finite() {
                if info == 0 {
                    info = (k + 1) as i32;
                }
            } else if k + 1 < n {
                for j in (k + 1)..n {
                    let ljk = ld[j * n + k].div(d11);
                    let ljk_op = ljk.maybe_conj(hermitian);
                    for i in j..n {
                        ld[i * n + j] = ld[i * n + j].sub(ld[i * n + k].mul(ljk_op));
                    }
                    if hermitian {
                        ld[j * n + j].im = 0.0;
                    }
                }
                for i in (k + 1)..n {
                    ld[i * n + k] = ld[i * n + k].div(d11);
                }
            }
            k += 1;
        } else {
            let neg_piv = -((kp + 1) as i32);
            pivots[k] = neg_piv;
            pivots[k + 1] = neg_piv;
            let d11 = ld[k * n + k];
            let d21 = ld[(k + 1) * n + k];
            let d21_op = d21.maybe_conj(hermitian);
            let d22 = ld[(k + 1) * n + (k + 1)];
            let det = d11.mul(d22).sub(d21.mul(d21_op));
            if det.is_zero() || !det.is_finite() {
                if info == 0 {
                    info = (k + 1) as i32;
                }
            } else if k + 2 < n {
                for j in (k + 2)..n {
                    let ajk = ld[j * n + k];
                    let ajk1 = ld[j * n + (k + 1)];
                    // L[j, k..k+2] @ D_k == A[j, k..k+2]
                    let wk = d22.mul(ajk).sub(d21.mul(ajk1)).div(det);
                    let wkp1 = d11.mul(ajk1).sub(d21_op.mul(ajk)).div(det);
                    let wk_op = wk.maybe_conj(hermitian);
                    let wkp1_op = wkp1.maybe_conj(hermitian);
                    for i in j..n {
                        let upd = ld[i * n + k]
                            .mul(wk_op)
                            .add(ld[i * n + (k + 1)].mul(wkp1_op));
                        ld[i * n + j] = ld[i * n + j].sub(upd);
                    }
                    if hermitian {
                        ld[j * n + j].im = 0.0;
                    }
                    ld[j * n + k] = wk;
                    ld[j * n + (k + 1)] = wkp1;
                }
            }
            k += 2;
        }
    }

    (ld, pivots, info)
}

/// Solves `A X = B` given Bunch-Kaufman `(LD, pivots)` in `f64` (`UPLO = 'L'`).
fn ldl_solve_single_f64(
    ld: &[f64],
    pivots: &[i32],
    b: &[f64],
    n: usize,
    nrhs: usize,
) -> FireResult<Vec<f64>> {
    let mut x = b.to_vec();
    if n == 0 || nrhs == 0 {
        return Ok(x);
    }

    // 1. Forward solve: P L Y = B
    let mut k = 0usize;
    while k < n {
        let piv = pivots[k];
        if piv > 0 {
            let kp = (piv - 1) as usize;
            if kp >= n {
                return Err(FireError::OutOfBounds(format!(
                    "linalg_ldl_solve: pivot[{k}] = {piv} out of bounds for size {n}"
                )));
            }
            if kp != k {
                for c in 0..nrhs {
                    x.swap(k * nrhs + c, kp * nrhs + c);
                }
            }
            for i in (k + 1)..n {
                let lik = ld[i * n + k];
                if lik != 0.0 {
                    for c in 0..nrhs {
                        x[i * nrhs + c] -= lik * x[k * nrhs + c];
                    }
                }
            }
            k += 1;
        } else if piv < 0 {
            if k + 1 >= n || pivots[k + 1] != piv {
                return Err(FireError::InvalidArgument(format!(
                    "linalg_ldl_solve: malformed 2x2 pivot at index {k} ({piv})"
                )));
            }
            let kp = (piv.unsigned_abs() as usize).saturating_sub(1);
            if kp >= n {
                return Err(FireError::OutOfBounds(format!(
                    "linalg_ldl_solve: 2x2 pivot[{k}] = {piv} out of bounds for size {n}"
                )));
            }
            if kp != k + 1 {
                for c in 0..nrhs {
                    x.swap((k + 1) * nrhs + c, kp * nrhs + c);
                }
            }
            for i in (k + 2)..n {
                let lik0 = ld[i * n + k];
                let lik1 = ld[i * n + (k + 1)];
                for c in 0..nrhs {
                    x[i * nrhs + c] -= lik0 * x[k * nrhs + c] + lik1 * x[(k + 1) * nrhs + c];
                }
            }
            k += 2;
        } else {
            return Err(FireError::InvalidArgument(format!(
                "linalg_ldl_solve: invalid zero pivot at index {k}"
            )));
        }
    }

    // 2. Block-diagonal solve: D Z = Y
    k = 0;
    while k < n {
        if pivots[k] > 0 {
            let d = ld[k * n + k];
            for c in 0..nrhs {
                x[k * nrhs + c] /= d;
            }
            k += 1;
        } else {
            let d21 = ld[(k + 1) * n + k];
            let d11 = ld[k * n + k] / d21;
            let d22 = ld[(k + 1) * n + (k + 1)] / d21;
            let denom = d11 * d22 - 1.0;
            for c in 0..nrhs {
                let y0 = x[k * nrhs + c] / d21;
                let y1 = x[(k + 1) * nrhs + c] / d21;
                x[k * nrhs + c] = (d22 * y0 - y1) / denom;
                x[(k + 1) * nrhs + c] = (d11 * y1 - y0) / denom;
            }
            k += 2;
        }
    }

    // 3. Backward solve: L^T P^T X = Z
    let mut kb = n;
    while kb > 0 {
        let idx = kb - 1;
        let piv = pivots[idx];
        if piv > 0 {
            for i in (idx + 1)..n {
                let lik = ld[i * n + idx];
                if lik != 0.0 {
                    for c in 0..nrhs {
                        x[idx * nrhs + c] -= lik * x[i * nrhs + c];
                    }
                }
            }
            let kp = (piv - 1) as usize;
            if kp != idx {
                for c in 0..nrhs {
                    x.swap(idx * nrhs + c, kp * nrhs + c);
                }
            }
            kb -= 1;
        } else {
            if kb < 2 {
                return Err(FireError::InvalidArgument(
                    "linalg_ldl_solve: unmatched 2x2 pivot at index 0".into(),
                ));
            }
            let k0 = idx - 1;
            for i in (idx + 1)..n {
                let lik0 = ld[i * n + k0];
                let lik1 = ld[i * n + idx];
                for c in 0..nrhs {
                    x[k0 * nrhs + c] -= lik0 * x[i * nrhs + c];
                    x[idx * nrhs + c] -= lik1 * x[i * nrhs + c];
                }
            }
            let kp = (piv.unsigned_abs() as usize).saturating_sub(1);
            if kp != idx {
                for c in 0..nrhs {
                    x.swap(idx * nrhs + c, kp * nrhs + c);
                }
            }
            kb -= 2;
        }
    }

    Ok(x)
}

/// Solves `A X = B` given complex Bunch-Kaufman `(LD, pivots)` in `C128` (`UPLO = 'L'`).
fn ldl_solve_single_c128(
    ld: &[C128],
    pivots: &[i32],
    b: &[C128],
    n: usize,
    nrhs: usize,
    hermitian: bool,
) -> FireResult<Vec<C128>> {
    let mut x = b.to_vec();
    if n == 0 || nrhs == 0 {
        return Ok(x);
    }

    // 1. Forward solve: P L Y = B
    let mut k = 0usize;
    while k < n {
        let piv = pivots[k];
        if piv > 0 {
            let kp = (piv - 1) as usize;
            if kp >= n {
                return Err(FireError::OutOfBounds(format!(
                    "linalg_ldl_solve: pivot[{k}] = {piv} out of bounds for size {n}"
                )));
            }
            if kp != k {
                for c in 0..nrhs {
                    x.swap(k * nrhs + c, kp * nrhs + c);
                }
            }
            for i in (k + 1)..n {
                let lik = ld[i * n + k];
                if !lik.is_zero() {
                    for c in 0..nrhs {
                        x[i * nrhs + c] = x[i * nrhs + c].sub(lik.mul(x[k * nrhs + c]));
                    }
                }
            }
            k += 1;
        } else if piv < 0 {
            if k + 1 >= n || pivots[k + 1] != piv {
                return Err(FireError::InvalidArgument(format!(
                    "linalg_ldl_solve: malformed 2x2 pivot at index {k} ({piv})"
                )));
            }
            let kp = (piv.unsigned_abs() as usize).saturating_sub(1);
            if kp >= n {
                return Err(FireError::OutOfBounds(format!(
                    "linalg_ldl_solve: 2x2 pivot[{k}] = {piv} out of bounds for size {n}"
                )));
            }
            if kp != k + 1 {
                for c in 0..nrhs {
                    x.swap((k + 1) * nrhs + c, kp * nrhs + c);
                }
            }
            for i in (k + 2)..n {
                let lik0 = ld[i * n + k];
                let lik1 = ld[i * n + (k + 1)];
                for c in 0..nrhs {
                    let upd = lik0
                        .mul(x[k * nrhs + c])
                        .add(lik1.mul(x[(k + 1) * nrhs + c]));
                    x[i * nrhs + c] = x[i * nrhs + c].sub(upd);
                }
            }
            k += 2;
        } else {
            return Err(FireError::InvalidArgument(format!(
                "linalg_ldl_solve: invalid zero pivot at index {k}"
            )));
        }
    }

    // 2. Block-diagonal solve: D Z = Y
    k = 0;
    while k < n {
        if pivots[k] > 0 {
            let d = ld[k * n + k];
            for c in 0..nrhs {
                x[k * nrhs + c] = x[k * nrhs + c].div(d);
            }
            k += 1;
        } else {
            let d11 = ld[k * n + k];
            let d21 = ld[(k + 1) * n + k];
            let d21_op = d21.maybe_conj(hermitian);
            let d22 = ld[(k + 1) * n + (k + 1)];
            let det = d11.mul(d22).sub(d21.mul(d21_op));
            for c in 0..nrhs {
                let y0 = x[k * nrhs + c];
                let y1 = x[(k + 1) * nrhs + c];
                x[k * nrhs + c] = d22.mul(y0).sub(d21_op.mul(y1)).div(det);
                x[(k + 1) * nrhs + c] = d11.mul(y1).sub(d21.mul(y0)).div(det);
            }
            k += 2;
        }
    }

    // 3. Backward solve: L^H P^T X = Z (or L^T P^T X = Z)
    let mut kb = n;
    while kb > 0 {
        let idx = kb - 1;
        let piv = pivots[idx];
        if piv > 0 {
            for i in (idx + 1)..n {
                let lik = ld[i * n + idx].maybe_conj(hermitian);
                if !lik.is_zero() {
                    for c in 0..nrhs {
                        x[idx * nrhs + c] = x[idx * nrhs + c].sub(lik.mul(x[i * nrhs + c]));
                    }
                }
            }
            let kp = (piv - 1) as usize;
            if kp != idx {
                for c in 0..nrhs {
                    x.swap(idx * nrhs + c, kp * nrhs + c);
                }
            }
            kb -= 1;
        } else {
            if kb < 2 {
                return Err(FireError::InvalidArgument(
                    "linalg_ldl_solve: unmatched 2x2 pivot at index 0".into(),
                ));
            }
            let k0 = idx - 1;
            for i in (idx + 1)..n {
                let lik0 = ld[i * n + k0].maybe_conj(hermitian);
                let lik1 = ld[i * n + idx].maybe_conj(hermitian);
                for c in 0..nrhs {
                    x[k0 * nrhs + c] = x[k0 * nrhs + c].sub(lik0.mul(x[i * nrhs + c]));
                    x[idx * nrhs + c] = x[idx * nrhs + c].sub(lik1.mul(x[i * nrhs + c]));
                }
            }
            let kp = (piv.unsigned_abs() as usize).saturating_sub(1);
            if kp != idx {
                for c in 0..nrhs {
                    x.swap(idx * nrhs + c, kp * nrhs + c);
                }
            }
            kb -= 2;
        }
    }

    Ok(x)
}

/// Computes the Bunch-Kaufman symmetric/Hermitian LDL factorization `(LD, pivots, info)` reading the
/// lower triangle of `a`, supporting both `1x1` and `2x2` pivots with 1-indexed `I32` pivots and
/// error status `info` (`0` on success), matching `torch.linalg.ldl_factor_ex`.
pub fn linalg_ldl_factor_ex(a: &Tensor, hermitian: bool) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("linalg_ldl_factor_ex", a)?;
    let (batch, n) = require_square_shape(a.shape(), "linalg_ldl_factor_ex")?;
    let piv_shape = shape_with_tail(batch, &[n])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || a.numel() == 0 {
        return Ok((
            Tensor::zeros(a.dims(), dt, dev)?,
            Tensor::zeros(piv_shape.dims(), DType::I32, dev)?,
            Tensor::zeros(batch, DType::I32, dev)?,
        ));
    }

    let batch_count = checked_product(batch, "linalg_ldl_factor_ex")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("linalg_ldl_factor_ex: matrix size overflow".into())
    })?;
    crate::record_host_fallback(dev);

    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];
    let mut info_all = vec![0i32; batch_count];

    let ld_tensor = if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(a)?;
        let mut ld_all = vec![C128::ZERO; a_vals.len()];
        for b in 0..batch_count {
            let (ld_b, piv_b, info_b) =
                ldl_factor_single_c128(&a_vals[b * mat_size..(b + 1) * mat_size], n, hermitian);
            ld_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&ld_b);
            piv_all[b * n..(b + 1) * n].copy_from_slice(&piv_b);
            info_all[b] = info_b;
        }
        c128_vec_to_tensor(&ld_all, a.dims(), dt, dev)?
    } else {
        let a_vals = a.to_f64_vec()?;
        let mut ld_all = vec![0.0f64; a_vals.len()];
        for b in 0..batch_count {
            let (ld_b, piv_b, info_b) =
                ldl_factor_single_f64(&a_vals[b * mat_size..(b + 1) * mat_size], n);
            ld_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&ld_b);
            piv_all[b * n..(b + 1) * n].copy_from_slice(&piv_b);
            info_all[b] = info_b;
        }
        f64_vec_to_tensor(&ld_all, a.dims(), dt, dev)?
    };

    let piv_tensor = Tensor::from_i32(&piv_all, piv_shape.dims(), dev)?;
    let info_tensor = Tensor::from_i32(&info_all, batch, dev)?;
    Ok((ld_tensor, piv_tensor, info_tensor))
}

/// Computes the Bunch-Kaufman symmetric/Hermitian LDL factorization `(LD, pivots)`, matching
/// `torch.linalg.ldl_factor`.
pub fn linalg_ldl_factor(a: &Tensor, hermitian: bool) -> FireResult<(Tensor, Tensor)> {
    let (ld, pivots, info) = linalg_ldl_factor_ex(a, hermitian)?;
    if a.device() != Device::Meta && info.numel() > 0 {
        let info_vals = info.to_i32_vec()?;
        if let Some((batch_idx, &code)) = info_vals.iter().enumerate().find(|(_, &v)| v != 0) {
            return Err(FireError::InvalidArgument(format!(
                "linalg_ldl_factor: factorization failed at batch element {batch_idx} (info = {code}; matrix is singular)"
            )));
        }
    }
    Ok((ld, pivots))
}

/// Solves `A X = B` using a Bunch-Kaufman factorization `(ld, pivots)` from
/// [`linalg_ldl_factor`] / [`linalg_ldl_factor_ex`], supporting both 2-D matrix (`[..., N, K]`)
/// and 1-D vector (`[..., N]`) right-hand sides, matching `torch.linalg.ldl_solve`.
pub fn linalg_ldl_solve(
    ld: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    hermitian: bool,
) -> FireResult<Tensor> {
    validate_same_device("linalg_ldl_solve", ld, pivots)?;
    validate_same_device("linalg_ldl_solve", ld, b)?;
    validate_linalg_dtype("linalg_ldl_solve", ld)?;
    validate_same_dtype("linalg_ldl_solve", ld, b)?;
    if pivots.dtype() != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "linalg_ldl_solve: pivots must have dtype I32, got {}",
            pivots.dtype()
        )));
    }
    let (ld_batch, n) = require_square_shape(ld.shape(), "linalg_ldl_solve")?;
    if pivots.rank() == 0 || pivots.dims()[pivots.rank() - 1] != n {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_ldl_solve: pivots shape {} incompatible with ld shape {}",
            pivots.shape(),
            ld.shape()
        )));
    }
    let piv_batch = &pivots.dims()[..pivots.rank() - 1];

    let vec_rhs = is_vector_rhs(ld.dims(), b.dims());
    let b_mat = if vec_rhs {
        if b.rank() == 0 || b.dims()[b.rank() - 1] != n {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_ldl_solve: vector RHS shape {} incompatible with ld shape {}",
                b.shape(),
                ld.shape()
            )));
        }
        b.unsqueeze(-1)?
    } else {
        if b.rank() < 2 || b.dims()[b.rank() - 2] != n {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_ldl_solve: matrix RHS shape {} incompatible with ld shape {}",
                b.shape(),
                ld.shape()
            )));
        }
        b.clone()
    };

    let (b_batch, _b_rows, nrhs) = require_matrix_shape(b_mat.shape(), "linalg_ldl_solve")?;
    let b_lp = Shape::broadcast(&Shape::try_new(ld_batch)?, &Shape::try_new(piv_batch)?)?;
    let out_batch_shape = Shape::broadcast(&b_lp, &Shape::try_new(b_batch)?)?;
    let out_batch = out_batch_shape.dims();
    let sol_mat_shape = shape_with_tail(out_batch, &[n, nrhs])?;
    let out_final_shape = if vec_rhs {
        shape_with_tail(out_batch, &[n])?
    } else {
        sol_mat_shape.clone()
    };

    let dt = ld.dtype();
    let dev = ld.device();
    if dev == Device::Meta || out_final_shape.numel() == 0 {
        return Tensor::zeros(out_final_shape.dims(), dt, dev);
    }

    let ld_exp_shape = shape_with_tail(out_batch, &[n, n])?;
    let piv_exp_shape = shape_with_tail(out_batch, &[n])?;
    let ld_exp = if ld.dims() == ld_exp_shape.dims() {
        ld.clone()
    } else {
        ld.expand(ld_exp_shape.dims())?
    };
    let piv_exp = if pivots.dims() == piv_exp_shape.dims() {
        pivots.clone()
    } else {
        pivots.expand(piv_exp_shape.dims())?
    };
    let b_exp = if b_mat.dims() == sol_mat_shape.dims() {
        b_mat
    } else {
        b_mat.expand(sol_mat_shape.dims())?
    };

    let batch_count = checked_product(out_batch, "linalg_ldl_solve")?;
    let ld_mat = n * n;
    let rhs_mat = n * nrhs;
    crate::record_host_fallback(dev);

    let piv_vals = piv_exp.to_i32_vec()?;
    if dt.is_complex() {
        let ld_vals = tensor_to_c128_vec(&ld_exp)?;
        let b_vals = tensor_to_c128_vec(&b_exp)?;
        let mut x_all = vec![C128::ZERO; b_vals.len()];
        for bi in 0..batch_count {
            let xb = ldl_solve_single_c128(
                &ld_vals[bi * ld_mat..(bi + 1) * ld_mat],
                &piv_vals[bi * n..(bi + 1) * n],
                &b_vals[bi * rhs_mat..(bi + 1) * rhs_mat],
                n,
                nrhs,
                hermitian,
            )?;
            x_all[bi * rhs_mat..(bi + 1) * rhs_mat].copy_from_slice(&xb);
        }
        c128_vec_to_tensor(&x_all, out_final_shape.dims(), dt, dev)
    } else {
        let ld_vals = ld_exp.to_f64_vec()?;
        let b_vals = b_exp.to_f64_vec()?;
        let mut x_all = vec![0.0f64; b_vals.len()];
        for bi in 0..batch_count {
            let xb = ldl_solve_single_f64(
                &ld_vals[bi * ld_mat..(bi + 1) * ld_mat],
                &piv_vals[bi * n..(bi + 1) * n],
                &b_vals[bi * rhs_mat..(bi + 1) * rhs_mat],
                n,
                nrhs,
            )?;
            x_all[bi * rhs_mat..(bi + 1) * rhs_mat].copy_from_slice(&xb);
        }
        f64_vec_to_tensor(&x_all, out_final_shape.dims(), dt, dev)
    }
}

// ============================================================================
// 5. Extended Cholesky, Cholesky Solve, LU Factor Ex, Solve Ex
// ============================================================================

fn cholesky_ex_single_f64(a: &[f64], n: usize, upper: bool) -> (Vec<f64>, i32) {
    let mut out = vec![0.0f64; n * n];
    if !upper {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..j {
                let v = out[j * n + k];
                sum += v * v;
            }
            let diag = a[j * n + j] - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return (out, (j + 1) as i32);
            }
            let ljj = diag.sqrt();
            out[j * n + j] = ljj;
            for i in (j + 1)..n {
                let mut s = 0.0f64;
                for k in 0..j {
                    s += out[i * n + k] * out[j * n + k];
                }
                out[i * n + j] = (a[i * n + j] - s) / ljj;
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f64;
            for k in 0..i {
                let v = out[k * n + i];
                sum += v * v;
            }
            let diag = a[i * n + i] - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return (out, (i + 1) as i32);
            }
            let uii = diag.sqrt();
            out[i * n + i] = uii;
            for j in (i + 1)..n {
                let mut s = 0.0f64;
                for k in 0..i {
                    s += out[k * n + i] * out[k * n + j];
                }
                out[i * n + j] = (a[i * n + j] - s) / uii;
            }
        }
    }
    (out, 0)
}

fn cholesky_ex_single_c128(a: &[C128], n: usize, upper: bool) -> (Vec<C128>, i32) {
    let mut out = vec![C128::ZERO; n * n];
    if !upper {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..j {
                sum += out[j * n + k].norm_sq();
            }
            let diag = a[j * n + j].re - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return (out, (j + 1) as i32);
            }
            let ljj = diag.sqrt();
            out[j * n + j] = C128::from_real(ljj);
            for i in (j + 1)..n {
                let mut s = C128::ZERO;
                for k in 0..j {
                    s = s.add(out[i * n + k].mul(out[j * n + k].conj()));
                }
                out[i * n + j] = a[i * n + j].sub(s).scale(1.0 / ljj);
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f64;
            for k in 0..i {
                sum += out[k * n + i].norm_sq();
            }
            let diag = a[i * n + i].re - sum;
            if !diag.is_finite() || diag <= 0.0 {
                return (out, (i + 1) as i32);
            }
            let uii = diag.sqrt();
            out[i * n + i] = C128::from_real(uii);
            for j in (i + 1)..n {
                let mut s = C128::ZERO;
                for k in 0..i {
                    s = s.add(out[k * n + i].conj().mul(out[k * n + j]));
                }
                out[i * n + j] = a[i * n + j].sub(s).scale(1.0 / uii);
            }
        }
    }
    (out, 0)
}

/// Computes the Cholesky decomposition `(L_or_U, info)` without throwing on non-SPD matrices
/// (setting `info > 0` to the 1-indexed failing leading minor), matching `torch.linalg.cholesky_ex`.
pub fn linalg_cholesky_ex(a: &Tensor, upper: bool) -> FireResult<(Tensor, Tensor)> {
    validate_linalg_dtype("linalg_cholesky_ex", a)?;
    let (batch, n) = require_square_shape(a.shape(), "linalg_cholesky_ex")?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || a.numel() == 0 {
        let raw_l = Tensor::zeros(a.dims(), dt, dev)?;
        let info = Tensor::zeros(batch, DType::I32, dev)?;
        if is_grad_enabled() && a.requires_grad() {
            check_non_inference_outputs("linalg_cholesky_ex", &[&raw_l])?;
            let node = CholeskyExBackward {
                state: SavedSlot::new((a.clone(), SavedTensor::save(&raw_l)?)),
                upper,
            };
            return Ok((raw_l.attach_grad_fn(Arc::new(node)), info));
        }
        return Ok((raw_l, info));
    }

    let batch_count = checked_product(batch, "linalg_cholesky_ex")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("linalg_cholesky_ex: matrix size overflow".into())
    })?;
    crate::record_host_fallback(dev);

    let mut info_all = vec![0i32; batch_count];
    let raw_l = if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(a)?;
        let mut l_all = vec![C128::ZERO; a_vals.len()];
        for b in 0..batch_count {
            let (lb, ib) =
                cholesky_ex_single_c128(&a_vals[b * mat_size..(b + 1) * mat_size], n, upper);
            l_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lb);
            info_all[b] = ib;
        }
        c128_vec_to_tensor(&l_all, a.dims(), dt, dev)?
    } else {
        let a_vals = a.to_f64_vec()?;
        let mut l_all = vec![0.0f64; a_vals.len()];
        for b in 0..batch_count {
            let (lb, ib) =
                cholesky_ex_single_f64(&a_vals[b * mat_size..(b + 1) * mat_size], n, upper);
            l_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lb);
            info_all[b] = ib;
        }
        f64_vec_to_tensor(&l_all, a.dims(), dt, dev)?
    };
    let info = Tensor::from_i32(&info_all, batch, dev)?;

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_l, info));
    }
    check_non_inference_outputs("linalg_cholesky_ex", &[&raw_l])?;
    let node = CholeskyExBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(&raw_l)?)),
        upper,
    };
    Ok((raw_l.attach_grad_fn(Arc::new(node)), info))
}

/// Solves `A X = B` given a Cholesky factor `u` (`A = u @ u^H` when `upper = false`,
/// `A = u^H @ u` when `upper = true`), fully differentiable via two triangular solves, matching
/// `torch.cholesky_solve`.
pub fn cholesky_solve(b: &Tensor, u: &Tensor, upper: bool) -> FireResult<Tensor> {
    validate_same_device("cholesky_solve", b, u)?;
    validate_same_dtype("cholesky_solve", b, u)?;
    validate_linalg_dtype("cholesky_solve", u)?;
    let (_u_batch, n) = require_square_shape(u.shape(), "cholesky_solve")?;
    let (_b_batch, b_rows, _b_cols) = require_matrix_shape(b.shape(), "cholesky_solve")?;
    if b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "cholesky_solve: b.size(-2) ({b_rows}) must match u.size(-1) ({n})"
        )));
    }
    let u_adj = adjoint_or_t(u)?;
    if !upper {
        let y = solve_triangular(u, b, false, true, false)?;
        solve_triangular(&u_adj, &y, true, true, false)
    } else {
        let y = solve_triangular(&u_adj, b, false, true, false)?;
        solve_triangular(u, &y, true, true, false)
    }
}

/// Computes compact partial-pivoting LU factorization `(LU, pivots, info)` without throwing on
/// singular matrices (1-indexed `pivots` and `info: I32`), matching `torch.linalg.lu_factor_ex`.
pub fn linalg_lu_factor_ex(a: &Tensor) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("linalg_lu_factor_ex", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "linalg_lu_factor_ex")?;
    let (lu_t, piv_t) = lu_factor(a)?;
    let dev = a.device();
    if dev == Device::Meta || a.numel() == 0 {
        let info = Tensor::zeros(batch, DType::I32, dev)?;
        return Ok((lu_t, piv_t, info));
    }

    let k = m.min(n);
    let batch_count = checked_product(batch, "linalg_lu_factor_ex")?;
    let info_vals = no_grad(|| -> FireResult<Vec<i32>> {
        let diag = lu_t.diagonal(0, -2, -1)?;
        let mut out = vec![0i32; batch_count];
        if a.dtype().is_complex() {
            let d_vals = tensor_to_c128_vec(&diag)?;
            for (b, slot) in out.iter_mut().enumerate() {
                for j in 0..k {
                    if d_vals[b * k + j].is_zero() {
                        *slot = (j + 1) as i32;
                        break;
                    }
                }
            }
        } else {
            let d_vals = diag.to_f64_vec()?;
            for (b, slot) in out.iter_mut().enumerate() {
                for j in 0..k {
                    if d_vals[b * k + j] == 0.0 {
                        *slot = (j + 1) as i32;
                        break;
                    }
                }
            }
        }
        Ok(out)
    })?;
    let info = Tensor::from_i32(&info_vals, batch, dev)?;
    Ok((lu_t, piv_t, info))
}

/// Solves a single LU-factored `n x n` system `A X = B` (`left=true`) or `X A = B` (`left=false`)
/// in `f64` for a non-singular slice.
fn lu_solve_slice_f64(
    lu: &[f64],
    pivots: &[i32],
    b: &[f64],
    n: usize,
    b_rows: usize,
    b_cols: usize,
    left: bool,
) -> Vec<f64> {
    if !left {
        let mut bt = vec![0.0f64; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bt[c * b_rows + r] = b[r * n + c];
            }
        }
        // Solve A^T X^T = B^T: U^T Z = B^T, L^T Y = Z, X^T = P Y
        let nrhs = b_rows;
        let mut x = bt;
        for i in 0..n {
            let diag = lu[i * n + i];
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in 0..i {
                    sum -= lu[k * n + i] * x[k * nrhs + c];
                }
                x[i * nrhs + c] = sum / diag;
            }
        }
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki = lu[k * n + i];
                if lki != 0.0 {
                    for c in 0..nrhs {
                        x[i * nrhs + c] -= lki * x[k * nrhs + c];
                    }
                }
            }
        }
        for j in (0..n).rev() {
            let p = (pivots[j] - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        let mut out = vec![0.0f64; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                out[r * n + c] = x[c * b_rows + r];
            }
        }
        return out;
    }

    let nrhs = b_cols;
    let mut x = b.to_vec();
    for (j, &p1) in pivots.iter().enumerate() {
        let p = (p1 - 1) as usize;
        if p != j {
            for c in 0..nrhs {
                x.swap(j * nrhs + c, p * nrhs + c);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let lik = lu[i * n + k];
            if lik != 0.0 {
                for c in 0..nrhs {
                    x[i * nrhs + c] -= lik * x[k * nrhs + c];
                }
            }
        }
    }
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for c in 0..nrhs {
            let mut sum = x[i * nrhs + c];
            for k in (i + 1)..n {
                sum -= lu[i * n + k] * x[k * nrhs + c];
            }
            x[i * nrhs + c] = sum / diag;
        }
    }
    x
}

fn lu_solve_slice_c128(
    lu: &[C128],
    pivots: &[i32],
    b: &[C128],
    n: usize,
    b_rows: usize,
    b_cols: usize,
    left: bool,
) -> Vec<C128> {
    if !left {
        let mut bt = vec![C128::ZERO; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bt[c * b_rows + r] = b[r * n + c];
            }
        }
        let nrhs = b_rows;
        let mut x = bt;
        for i in 0..n {
            let diag = lu[i * n + i];
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in 0..i {
                    sum = sum.sub(lu[k * n + i].mul(x[k * nrhs + c]));
                }
                x[i * nrhs + c] = sum.div(diag);
            }
        }
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki = lu[k * n + i];
                if !lki.is_zero() {
                    for c in 0..nrhs {
                        x[i * nrhs + c] = x[i * nrhs + c].sub(lki.mul(x[k * nrhs + c]));
                    }
                }
            }
        }
        for j in (0..n).rev() {
            let p = (pivots[j] - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        let mut out = vec![C128::ZERO; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                out[r * n + c] = x[c * b_rows + r];
            }
        }
        return out;
    }

    let nrhs = b_cols;
    let mut x = b.to_vec();
    for (j, &p1) in pivots.iter().enumerate() {
        let p = (p1 - 1) as usize;
        if p != j {
            for c in 0..nrhs {
                x.swap(j * nrhs + c, p * nrhs + c);
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            let lik = lu[i * n + k];
            if !lik.is_zero() {
                for c in 0..nrhs {
                    x[i * nrhs + c] = x[i * nrhs + c].sub(lik.mul(x[k * nrhs + c]));
                }
            }
        }
    }
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for c in 0..nrhs {
            let mut sum = x[i * nrhs + c];
            for k in (i + 1)..n {
                sum = sum.sub(lu[i * n + k].mul(x[k * nrhs + c]));
            }
            x[i * nrhs + c] = sum.div(diag);
        }
    }
    x
}

/// Solves `A X = B` (`left = true`) or `X A = B` (`left = false`) returning `(solution, info: I32)`
/// without throwing on singular slices (where `info > 0`), matching `torch.linalg.solve_ex`.
pub fn linalg_solve_ex(a: &Tensor, b: &Tensor, left: bool) -> FireResult<(Tensor, Tensor)> {
    validate_same_device("linalg_solve_ex", a, b)?;
    validate_same_dtype("linalg_solve_ex", a, b)?;
    validate_linalg_dtype("linalg_solve_ex", a)?;
    let (a_batch, n) = require_square_shape(a.shape(), "linalg_solve_ex")?;

    let vec_rhs = left && is_vector_rhs(a.dims(), b.dims());
    let b_mat = if vec_rhs {
        if b.rank() == 0 || b.dims()[b.rank() - 1] != n {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_solve_ex: vector RHS shape {} incompatible with A shape {}",
                b.shape(),
                a.shape()
            )));
        }
        b.unsqueeze(-1)?
    } else {
        if b.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_solve_ex: RHS must be at least 2-D for left={left}, got shape {}",
                b.shape()
            )));
        }
        let check_dim = if left {
            b.dims()[b.rank() - 2]
        } else {
            b.dims()[b.rank() - 1]
        };
        if check_dim != n {
            return Err(FireError::ShapeMismatch(format!(
                "linalg_solve_ex: RHS shape {} incompatible with A shape {} for left={left}",
                b.shape(),
                a.shape()
            )));
        }
        b.clone()
    };

    let (b_batch, b_rows, b_cols) = require_matrix_shape(b_mat.shape(), "linalg_solve_ex")?;
    let out_batch_shape = Shape::broadcast(&Shape::try_new(a_batch)?, &Shape::try_new(b_batch)?)?;
    let out_batch = out_batch_shape.dims();
    let sol_mat_shape = shape_with_tail(out_batch, &[b_rows, b_cols])?;
    let out_sol_shape = if vec_rhs {
        shape_with_tail(out_batch, &[n])?
    } else {
        sol_mat_shape.clone()
    };

    let dt = a.dtype();
    let dev = a.device();
    if dev == Device::Meta || out_sol_shape.numel() == 0 {
        return Ok((
            Tensor::zeros(out_sol_shape.dims(), dt, dev)?,
            Tensor::zeros(out_batch, DType::I32, dev)?,
        ));
    }

    let a_exp_shape = shape_with_tail(out_batch, &[n, n])?;
    let a_exp = if a.dims() == a_exp_shape.dims() {
        a.clone()
    } else {
        a.expand(a_exp_shape.dims())?
    };
    let (lu_t, piv_t, info_t) = no_grad(|| linalg_lu_factor_ex(&a_exp))?;
    let info_vals = info_t.to_i32_vec()?;

    // Differentiable fast path when every batch slice is non-singular.
    if info_vals.iter().all(|&v| v == 0) {
        let sol = if left {
            solve(a, b)?
        } else {
            solve(&a.transpose(-2, -1)?, &b.transpose(-2, -1)?)?.transpose(-2, -1)?
        };
        return Ok((sol, info_t));
    }

    // Mixed / singular path: solve non-singular slices cleanly and fill singular slices with NaN.
    let b_exp = if b_mat.dims() == sol_mat_shape.dims() {
        b_mat
    } else {
        b_mat.expand(sol_mat_shape.dims())?
    };
    let batch_count = checked_product(out_batch, "linalg_solve_ex")?;
    let a_mat = n * n;
    let rhs_mat = b_rows * b_cols;
    crate::record_host_fallback(dev);

    let piv_vals = piv_t.to_i32_vec()?;
    let sol = if dt.is_complex() {
        let lu_vals = tensor_to_c128_vec(&lu_t)?;
        let b_vals = tensor_to_c128_vec(&b_exp)?;
        let mut x_all = vec![C128::NAN; b_vals.len()];
        for bi in 0..batch_count {
            if info_vals[bi] == 0 {
                let xb = lu_solve_slice_c128(
                    &lu_vals[bi * a_mat..(bi + 1) * a_mat],
                    &piv_vals[bi * n..(bi + 1) * n],
                    &b_vals[bi * rhs_mat..(bi + 1) * rhs_mat],
                    n,
                    b_rows,
                    b_cols,
                    left,
                );
                x_all[bi * rhs_mat..(bi + 1) * rhs_mat].copy_from_slice(&xb);
            }
        }
        c128_vec_to_tensor(&x_all, out_sol_shape.dims(), dt, dev)?
    } else {
        let lu_vals = lu_t.to_f64_vec()?;
        let b_vals = b_exp.to_f64_vec()?;
        let mut x_all = vec![f64::NAN; b_vals.len()];
        for bi in 0..batch_count {
            if info_vals[bi] == 0 {
                let xb = lu_solve_slice_f64(
                    &lu_vals[bi * a_mat..(bi + 1) * a_mat],
                    &piv_vals[bi * n..(bi + 1) * n],
                    &b_vals[bi * rhs_mat..(bi + 1) * rhs_mat],
                    n,
                    b_rows,
                    b_cols,
                    left,
                );
                x_all[bi * rhs_mat..(bi + 1) * rhs_mat].copy_from_slice(&xb);
            }
        }
        f64_vec_to_tensor(&x_all, out_sol_shape.dims(), dt, dev)?
    };
    Ok((sol, info_t))
}

// ============================================================================
// 6. Tensor Linear Algebra (`linalg_tensorsolve`, `linalg_tensorinv`)
// ============================================================================

/// Solves the tensor equation `tensordot(A, X, dims=X.ndim) = B` with optional axis permutation
/// `dims` moved to the trailing axes of `A` before solving, matching `torch.linalg.tensorsolve`.
pub fn linalg_tensorsolve(a: &Tensor, b: &Tensor, dims: Option<&[isize]>) -> FireResult<Tensor> {
    validate_same_device("linalg_tensorsolve", a, b)?;
    validate_same_dtype("linalg_tensorsolve", a, b)?;
    validate_linalg_dtype("linalg_tensorsolve", a)?;

    let a_moved = match dims {
        Some(ds) if !ds.is_empty() => {
            let rank = a.rank();
            if ds.len() > rank {
                return Err(FireError::InvalidArgument(format!(
                    "linalg_tensorsolve: dims length ({}) exceeds A rank ({rank})",
                    ds.len()
                )));
            }
            let start = rank - ds.len();
            let dest: Vec<isize> = (start..rank).map(|i| i as isize).collect();
            a.movedim(ds, &dest)?
        }
        _ => a.clone(),
    };

    if a_moved.rank() < b.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: A rank ({}) must be >= B rank ({})",
            a_moved.rank(),
            b.rank()
        )));
    }
    let b_rank = b.rank();
    if &a_moved.dims()[..b_rank] != b.dims() {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: leading dimensions of A ({:?}) must match B shape {}",
            &a_moved.dims()[..b_rank],
            b.shape()
        )));
    }

    let x_dims = a_moved.dims()[b_rank..].to_vec();
    let n_b = checked_product(b.dims(), "linalg_tensorsolve")?;
    let n_x = checked_product(&x_dims, "linalg_tensorsolve")?;
    if n_b != n_x {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorsolve: reshaped system [{n_b}, {n_x}] must be square"
        )));
    }

    let a_mat = a_moved.reshape(&[n_b, n_x])?;
    let b_vec = b.reshape(&[n_b])?;
    let x_vec = solve(&a_mat, &b_vec)?;
    x_vec.reshape(&x_dims)
}

/// Computes the multiplicative inverse of tensor `a` with respect to `tensordot(..., dims=ind)`,
/// matching `torch.linalg.tensorinv`.
pub fn linalg_tensorinv(a: &Tensor, ind: usize) -> FireResult<Tensor> {
    validate_linalg_dtype("linalg_tensorinv", a)?;
    if ind == 0 || ind > a.rank() {
        return Err(FireError::InvalidArgument(format!(
            "linalg_tensorinv: ind ({ind}) must satisfy 0 < ind <= rank ({})",
            a.rank()
        )));
    }
    let left_dims = &a.dims()[..ind];
    let right_dims = &a.dims()[ind..];
    let m = checked_product(left_dims, "linalg_tensorinv")?;
    let n = checked_product(right_dims, "linalg_tensorinv")?;
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_tensorinv: prod(shape[..{ind}]) ({m}) must equal prod(shape[{ind}..]) ({n})"
        )));
    }

    let a_mat = a.reshape(&[m, n])?;
    let inv_mat = inv(&a_mat)?;
    let mut out_dims = Vec::with_capacity(a.rank());
    out_dims.extend_from_slice(right_dims);
    out_dims.extend_from_slice(left_dims);
    inv_mat.reshape(&out_dims)
}

// ============================================================================
// 7. Randomized Low-Rank SVD, PCA & LOBPCG
// ============================================================================

fn deterministic_normal_like(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
    if dtype.is_complex() {
        let real_dt = dtype.real_dtype();
        let re_f32 = Tensor::randn(shape, 0, device)?;
        let im_f32 = Tensor::randn(shape, 1, device)?;
        let re = if real_dt == DType::F32 {
            re_f32
        } else {
            re_f32.to_dtype(real_dt)?
        };
        let im = if real_dt == DType::F32 {
            im_f32
        } else {
            im_f32.to_dtype(real_dt)?
        };
        complex(&re, &im)
    } else {
        let r_f32 = Tensor::randn(shape, 0, device)?;
        if dtype == DType::F32 {
            Ok(r_f32)
        } else {
            r_f32.to_dtype(dtype)
        }
    }
}

/// Computes a randomized low-rank SVD `(U, S, V)` such that `A - M ≈ U @ diag(S) @ V^H` using the
/// Halko-Martinsson-Tropp subspace iteration algorithm with deterministic seed `0`, matching
/// `torch.svd_lowrank`.
pub fn svd_lowrank(
    a: &Tensor,
    q: Option<usize>,
    niter: usize,
    m: Option<&Tensor>,
) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("svd_lowrank", a)?;
    let _ = require_matrix_shape(a.shape(), "svd_lowrank")?;
    let a_work = match m {
        Some(mt) => {
            validate_same_device("svd_lowrank", a, mt)?;
            validate_same_dtype("svd_lowrank", a, mt)?;
            a.sub(mt)?
        }
        None => a.clone(),
    };
    let (batch, rows, cols) = require_matrix_shape(a_work.shape(), "svd_lowrank")?;

    let q_eff = q.unwrap_or(6).min(rows.min(cols));
    let dt = a.dtype();
    let dev = a.device();
    if q_eff == 0 {
        let u_shape = shape_with_tail(batch, &[rows, 0])?;
        let s_shape = shape_with_tail(batch, &[0])?;
        let v_shape = shape_with_tail(batch, &[cols, 0])?;
        return Ok((
            Tensor::zeros(u_shape.dims(), dt, dev)?,
            Tensor::zeros(s_shape.dims(), dt.real_dtype(), dev)?,
            Tensor::zeros(v_shape.dims(), dt, dev)?,
        ));
    }

    if rows < cols {
        let (u_t, s, v_t) = svd_lowrank_tall(&adjoint_or_t(&a_work)?, q_eff, niter)?;
        return Ok((v_t, s, u_t));
    }
    svd_lowrank_tall(&a_work, q_eff, niter)
}

fn svd_lowrank_tall(a: &Tensor, q: usize, niter: usize) -> FireResult<(Tensor, Tensor, Tensor)> {
    let (batch, _rows, cols) = require_matrix_shape(a.shape(), "svd_lowrank")?;
    let r_shape = shape_with_tail(batch, &[cols, q])?;
    let r = no_grad(|| deterministic_normal_like(r_shape.dims(), a.dtype(), a.device()))?;

    let a_adj = adjoint_or_t(a)?;
    let (mut q_mat, _) = qr(&a.matmul(&r)?, QrMode::Reduced)?;
    for _ in 0..niter {
        let (q_tmp, _) = qr(&a_adj.matmul(&q_mat)?, QrMode::Reduced)?;
        let (q_next, _) = qr(&a.matmul(&q_tmp)?, QrMode::Reduced)?;
        q_mat = q_next;
    }

    let b = adjoint_or_t(&q_mat)?.matmul(a)?;
    let (u_b, s, vh) = svd(&b, false)?;
    let u = q_mat.matmul(&u_b)?;
    let v = adjoint_or_t(&vh)?;
    Ok((u, s, v))
}

/// Performs low-rank Principal Component Analysis `(U, S, V)` (centering column means when
/// `center = true`) by delegating to [`svd_lowrank`], matching `torch.pca_lowrank`.
pub fn pca_lowrank(
    a: &Tensor,
    q: Option<usize>,
    center: bool,
    niter: usize,
) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_linalg_dtype("pca_lowrank", a)?;
    let (_batch, rows, _cols) = require_matrix_shape(a.shape(), "pca_lowrank")?;
    if !center || rows == 0 {
        return svd_lowrank(a, q, niter, None);
    }
    let mean = if a.dtype().is_complex() {
        let re_mean = real(a)?.mean_dim(-2, true)?;
        let im_mean = imag(a)?.mean_dim(-2, true)?;
        complex(&re_mean, &im_mean)?
    } else {
        a.mean_dim(-2, true)?
    };
    svd_lowrank(a, q, niter, Some(&mean))
}

/// Cyclic Jacobi symmetric eigensolver in `f64` for small projected Rayleigh-Ritz matrices `r x r`.
/// Returns `(eigenvalues, eigenvectors_col_major_in_row_major_buf)` sorted ascending.
fn jacobi_eigh_f64(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if mat.iter().any(|v| !v.is_finite()) {
        return (vec![f64::NAN; n], vec![f64::NAN; n * n]);
    }
    if n == 1 {
        return (vec![mat[0]], vec![1.0]);
    }
    let mut s = vec![0.0f64; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        s[i * n + i] = mat[i * n + i];
        max_abs = max_abs.max(s[i * n + i].abs());
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            s[i * n + j] = avg;
            s[j * n + i] = avg;
            max_abs = max_abs.max(avg.abs());
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if max_abs == 0.0 {
        return (vec![0.0f64; n], v);
    }
    for x in &mut s {
        *x /= max_abs;
    }

    for _sweep in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s[p * n + q];
                let app = s[p * n + p];
                let aqq = s[q * n + q];
                let thresh = 1e-15 * (app.abs() + aqq.abs()).max(1e-300);
                if apq.abs() <= thresh {
                    continue;
                }
                rotated = true;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let rho = sn / (1.0 + c);

                s[p * n + p] = app - t * apq;
                s[q * n + q] = aqq + t * apq;
                s[p * n + q] = 0.0;
                s[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let srp = s[r * n + p];
                    let srq = s[r * n + q];
                    let new_rp = srp - sn * (srq + rho * srp);
                    let new_rq = srq + sn * (srp - rho * srq);
                    s[r * n + p] = new_rp;
                    s[p * n + r] = new_rp;
                    s[r * n + q] = new_rq;
                    s[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp - sn * (vrq + rho * vrp);
                    v[r * n + q] = vrq + sn * (vrp - rho * vrq);
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_i, &b_i| s[a_i * n + a_i].total_cmp(&s[b_i * n + b_i]));

    let mut w = vec![0.0f64; n];
    let mut v_sorted = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        w[new_col] = s[old_col * n + old_col] * max_abs;
        for r in 0..n {
            v_sorted[r * n + new_col] = v[r * n + old_col];
        }
    }
    (w, v_sorted)
}

/// Multiplies `mat [n, n]` by column vector `vec [n]`.
fn matvec_f64(mat: &[f64], vec: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = 0.0f64;
        let row = &mat[i * n..(i + 1) * n];
        for (j, &v) in vec.iter().enumerate() {
            sum += row[j] * v;
        }
        out[i] = sum;
    }
    out
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn apply_b_f64(b_opt: Option<&[f64]>, v: &[f64], n: usize) -> Vec<f64> {
    match b_opt {
        Some(b) => matvec_f64(b, v, n),
        None => v.to_vec(),
    }
}

/// Two-pass Modified B-Gram-Schmidt orthonormalization of column vectors against `existing`
/// B-orthonormal basis `(q_cols, bq_cols)`. Returns newly accepted `(q_new, bq_new)` columns
/// without exceeding total dimension `n`.
fn append_b_orthonormal_f64(
    candidates: &[Vec<f64>],
    b_opt: Option<&[f64]>,
    q_cols: &mut Vec<Vec<f64>>,
    bq_cols: &mut Vec<Vec<f64>>,
    n: usize,
) -> FireResult<()> {
    for cand in candidates {
        if q_cols.len() >= n {
            break;
        }
        let mut v = cand.clone();
        let bv_init = apply_b_f64(b_opt, &v, n);
        let init_sq = dot_f64(&v, &bv_init);
        if !init_sq.is_finite() || init_sq < -1e-10 {
            return Err(FireError::InvalidArgument(
                "lobpcg: B matrix is not symmetric positive-definite".into(),
            ));
        }
        let orig_norm = init_sq.max(0.0).sqrt();
        if orig_norm <= 1e-15 {
            continue;
        }

        for _pass in 0..2 {
            for (qj, bqj) in q_cols.iter().zip(bq_cols.iter()) {
                let proj = dot_f64(bqj, &v);
                for (vi, &qji) in v.iter_mut().zip(qj) {
                    *vi -= proj * qji;
                }
            }
        }
        let bv = apply_b_f64(b_opt, &v, n);
        let sq = dot_f64(&v, &bv);
        if !sq.is_finite() || sq < -1e-10 * orig_norm * orig_norm {
            return Err(FireError::InvalidArgument(
                "lobpcg: B matrix is not symmetric positive-definite".into(),
            ));
        }
        let bn = sq.max(0.0).sqrt();
        if bn > 1e-11 * orig_norm && bn > 1e-14 {
            let inv_bn = 1.0 / bn;
            for x in &mut v {
                *x *= inv_bn;
            }
            let mut bv_norm = bv;
            for x in &mut bv_norm {
                *x *= inv_bn;
            }
            q_cols.push(v);
            bq_cols.push(bv_norm);
        }
    }
    Ok(())
}

/// Runs single-matrix LOBPCG on symmetric `a [n, n]` and optional SPD `b [n, n]`.
#[allow(clippy::too_many_arguments)]
fn lobpcg_single_f64(
    a_raw: &[f64],
    b_raw: Option<&[f64]>,
    x_init: Option<(&[f64], usize)>,
    n: usize,
    k: usize,
    m_target: usize,
    largest: bool,
    tol: f64,
    niter: usize,
) -> FireResult<(Vec<f64>, Vec<f64>)> {
    // Symmetrize A and B cleanly.
    let mut a = vec![0.0f64; n * n];
    let mut norm_a_sq = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a_raw[i * n + j] + a_raw[j * n + i]);
            a[i * n + j] = v;
            norm_a_sq += v * v;
        }
    }
    let norm_a = norm_a_sq.sqrt();

    let (b_sym, norm_b) = match b_raw {
        Some(br) => {
            let mut bs = vec![0.0f64; n * n];
            let mut nb_sq = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let v = 0.5 * (br[i * n + j] + br[j * n + i]);
                    bs[i * n + j] = v;
                    nb_sq += v * v;
                }
            }
            (Some(bs), nb_sq.sqrt())
        }
        None => (None, (n as f64).sqrt()),
    };
    let b_ref = b_sym.as_deref();

    // Build initial subspace X (m columns, B-orthonormal).
    let mut init_cols: Vec<Vec<f64>> = Vec::new();
    let m = if let Some((x_buf, x_cols)) = x_init {
        for c in 0..x_cols {
            let mut col = Vec::with_capacity(n);
            for r in 0..n {
                col.push(x_buf[r * x_cols + c]);
            }
            init_cols.push(col);
        }
        x_cols
    } else {
        let mut rng = Generator::new(0);
        for _ in 0..m_target {
            let mut col = Vec::with_capacity(n);
            for _ in 0..n {
                col.push(f64::from(rng.next_normal_f32()));
            }
            init_cols.push(col);
        }
        m_target
    };

    let mut x_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut bx_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    append_b_orthonormal_f64(&init_cols, b_ref, &mut x_cols, &mut bx_cols, n)?;
    // Complete with standard basis vectors if initial X was rank-deficient.
    for basis in 0..n {
        if x_cols.len() >= m {
            break;
        }
        let mut e = vec![0.0f64; n];
        e[basis] = 1.0;
        append_b_orthonormal_f64(&[e], b_ref, &mut x_cols, &mut bx_cols, n)?;
    }
    let m_eff = x_cols.len();
    if m_eff < k {
        return Err(FireError::InvalidArgument(format!(
            "lobpcg: initial basis rank ({m_eff}) is less than requested k ({k})"
        )));
    }

    // Helper: Rayleigh-Ritz projection on B-orthonormal basis `q_cols`.
    let rayleigh_ritz = |q_cols: &[Vec<f64>]| -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        let r = q_cols.len();
        let aq_cols: Vec<Vec<f64>> = q_cols.iter().map(|q| matvec_f64(&a, q, n)).collect();
        let mut h = vec![0.0f64; r * r];
        for i in 0..r {
            for j in i..r {
                let v = dot_f64(&q_cols[i], &aq_cols[j]);
                h[i * r + j] = v;
                h[j * r + i] = v;
            }
        }
        let (mut vals, mut vecs) = jacobi_eigh_f64(&h, r);
        if largest {
            vals.reverse();
            for row in 0..r {
                for c in 0..(r / 2) {
                    vecs.swap(row * r + c, row * r + (r - 1 - c));
                }
            }
        }
        (vals, vecs, aq_cols)
    };

    // Initial Rayleigh-Ritz on X.
    let (vals0, vecs0, ax0) = rayleigh_ritz(&x_cols);
    let mut lambda = vals0[..m_eff].to_vec();
    let mut x_next = vec![vec![0.0f64; n]; m_eff];
    let mut ax_cols = vec![vec![0.0f64; n]; m_eff];
    let mut bx_next = vec![vec![0.0f64; n]; m_eff];
    for c in 0..m_eff {
        for j in 0..m_eff {
            let coef = vecs0[j * m_eff + c];
            for i in 0..n {
                x_next[c][i] += coef * x_cols[j][i];
                ax_cols[c][i] += coef * ax0[j][i];
                bx_next[c][i] += coef * bx_cols[j][i];
            }
        }
    }
    x_cols = x_next;
    bx_cols = bx_next;

    let mut p_cols: Vec<Vec<f64>> = Vec::new();

    for _iter in 0..niter {
        // Compute residuals R_i = A x_i - lambda_i B x_i for i in 0..m_eff.
        let mut active_w: Vec<Vec<f64>> = Vec::new();
        let mut all_k_converged = true;
        for c in 0..m_eff {
            let mut r_vec = vec![0.0f64; n];
            let lam = lambda[c];
            for i in 0..n {
                r_vec[i] = ax_cols[c][i] - lam * bx_cols[c][i];
            }
            let rn = norm2_f64(&r_vec);
            let thresh = tol * (norm_a + lam.abs() * norm_b).max(1.0);
            if rn > thresh {
                if c < k {
                    all_k_converged = false;
                }
                active_w.push(r_vec);
            }
        }
        if all_k_converged {
            break;
        }

        // Build B-orthonormal trial subspace Q = orth_B([X, W, P]).
        let mut q_cols = x_cols.clone();
        let mut bq_cols = bx_cols.clone();
        append_b_orthonormal_f64(&active_w, b_ref, &mut q_cols, &mut bq_cols, n)?;
        if !p_cols.is_empty() {
            append_b_orthonormal_f64(&p_cols, b_ref, &mut q_cols, &mut bq_cols, n)?;
        }
        let r = q_cols.len();
        if r == m_eff {
            break;
        }

        let (vals, vecs, aq_cols) = rayleigh_ritz(&q_cols);
        lambda = vals[..m_eff].to_vec();

        let mut new_x = vec![vec![0.0f64; n]; m_eff];
        let mut new_ax = vec![vec![0.0f64; n]; m_eff];
        let mut new_bx = vec![vec![0.0f64; n]; m_eff];
        let mut new_p = vec![vec![0.0f64; n]; m_eff];

        for c in 0..m_eff {
            for j in 0..r {
                let coef = vecs[j * r + c];
                for i in 0..n {
                    new_x[c][i] += coef * q_cols[j][i];
                    new_ax[c][i] += coef * aq_cols[j][i];
                    new_bx[c][i] += coef * bq_cols[j][i];
                }
                if j >= m_eff {
                    for i in 0..n {
                        new_p[c][i] += coef * q_cols[j][i];
                    }
                }
            }
        }
        x_cols = new_x;
        ax_cols = new_ax;
        bx_cols = new_bx;
        p_cols = new_p;
    }

    let out_w = lambda[..k].to_vec();
    let mut out_v = vec![0.0f64; n * k];
    for c in 0..k {
        for r in 0..n {
            out_v[r * k + c] = x_cols[c][r];
        }
    }
    Ok((out_w, out_v))
}

/// Computes the `k` largest or smallest eigenpairs `(eigenvalues [..., k], eigenvectors [..., N, k])`
/// of symmetric matrices `A` (or generalized symmetric-definite `A v = lambda B v`) via Locally
/// Optimal Block Preconditioned Conjugate Gradient (LOBPCG), matching `torch.lobpcg`.
#[allow(clippy::too_many_arguments)]
pub fn lobpcg(
    a: &Tensor,
    k: usize,
    b: Option<&Tensor>,
    x: Option<&Tensor>,
    n: Option<usize>,
    largest: bool,
    tol: f64,
    niter: usize,
) -> FireResult<(Tensor, Tensor)> {
    validate_real_linalg_float("lobpcg", a)?;
    let (a_batch, mat_n) = require_square_shape(a.shape(), "lobpcg")?;
    if k > mat_n {
        return Err(FireError::InvalidArgument(format!(
            "lobpcg: requested k ({k}) exceeds matrix size ({mat_n})"
        )));
    }
    if tol.is_nan() {
        return Err(FireError::InvalidArgument(
            "lobpcg: tol cannot be NaN".into(),
        ));
    }

    let mut out_batch_shape = Shape::try_new(a_batch)?;
    if let Some(bt) = b {
        validate_same_device("lobpcg", a, bt)?;
        validate_same_dtype("lobpcg", a, bt)?;
        let (b_batch, bn) = require_square_shape(bt.shape(), "lobpcg")?;
        if bn != mat_n {
            return Err(FireError::ShapeMismatch(format!(
                "lobpcg: B shape {} must match A size {mat_n}",
                bt.shape()
            )));
        }
        out_batch_shape = Shape::broadcast(&out_batch_shape, &Shape::try_new(b_batch)?)?;
    }
    let mut x_cols = 0usize;
    if let Some(xt) = x {
        validate_same_device("lobpcg", a, xt)?;
        validate_same_dtype("lobpcg", a, xt)?;
        let (x_batch, xn, xm) = require_matrix_shape(xt.shape(), "lobpcg")?;
        if xn != mat_n {
            return Err(FireError::ShapeMismatch(format!(
                "lobpcg: X.size(-2) ({xn}) must match A size ({mat_n})"
            )));
        }
        if xm < k {
            return Err(FireError::InvalidArgument(format!(
                "lobpcg: X.size(-1) ({xm}) must be >= k ({k})"
            )));
        }
        x_cols = xm;
        out_batch_shape = Shape::broadcast(&out_batch_shape, &Shape::try_new(x_batch)?)?;
    }

    let out_batch = out_batch_shape.dims();
    let w_shape = shape_with_tail(out_batch, &[k])?;
    let v_shape = shape_with_tail(out_batch, &[mat_n, k])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || k == 0 || mat_n == 0 || w_shape.numel() == 0 {
        return Ok((
            Tensor::zeros(w_shape.dims(), dt, dev)?,
            Tensor::zeros(v_shape.dims(), dt, dev)?,
        ));
    }

    let eff_tol = if tol <= 0.0 {
        finfo(dt)?.eps.sqrt()
    } else {
        tol
    };
    let m_target = n.unwrap_or(k).max(k).min(mat_n);

    let a_exp_shape = shape_with_tail(out_batch, &[mat_n, mat_n])?;
    let a_exp = if a.dims() == a_exp_shape.dims() {
        a.clone()
    } else {
        a.expand(a_exp_shape.dims())?
    };
    let b_vals_opt = match b {
        Some(bt) => {
            let b_exp = if bt.dims() == a_exp_shape.dims() {
                bt.clone()
            } else {
                bt.expand(a_exp_shape.dims())?
            };
            Some(b_exp.to_f64_vec()?)
        }
        None => None,
    };
    let x_vals_opt = match x {
        Some(xt) => {
            let x_exp_shape = shape_with_tail(out_batch, &[mat_n, x_cols])?;
            let x_exp = if xt.dims() == x_exp_shape.dims() {
                xt.clone()
            } else {
                xt.expand(x_exp_shape.dims())?
            };
            Some(x_exp.to_f64_vec()?)
        }
        None => None,
    };

    let batch_count = checked_product(out_batch, "lobpcg")?;
    let mat_size = mat_n * mat_n;
    let x_mat = mat_n * x_cols;
    let v_mat = mat_n * k;
    crate::record_host_fallback(dev);

    let a_vals = a_exp.to_f64_vec()?;
    let mut w_all = vec![0.0f64; w_shape.checked_numel()?];
    let mut v_all = vec![0.0f64; v_shape.checked_numel()?];

    for bi in 0..batch_count {
        let a_slice = &a_vals[bi * mat_size..(bi + 1) * mat_size];
        let b_slice = b_vals_opt
            .as_deref()
            .map(|bv| &bv[bi * mat_size..(bi + 1) * mat_size]);
        let x_slice = x_vals_opt
            .as_deref()
            .map(|xv| (&xv[bi * x_mat..(bi + 1) * x_mat], x_cols));
        let (wb, vb) = lobpcg_single_f64(
            a_slice, b_slice, x_slice, mat_n, k, m_target, largest, eff_tol, niter,
        )?;
        w_all[bi * k..(bi + 1) * k].copy_from_slice(&wb);
        v_all[bi * v_mat..(bi + 1) * v_mat].copy_from_slice(&vb);
    }

    Ok((
        f64_vec_to_tensor(&w_all, w_shape.dims(), dt, dev)?,
        f64_vec_to_tensor(&v_all, v_shape.dims(), dt, dev)?,
    ))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a:.12e}, expected {b:.12e}, diff={:.3e}, tol={tol:.3e}",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn matrix_exp_accuracy_defective_skew_and_gradcheck() -> FireResult<()> {
        // Skew-symmetric rotation matrix: exp([[0, -theta], [theta, 0]]) = [[cos, -sin], [sin, cos]]
        let theta = 1.25f64;
        let rot = Tensor::from_f64(&[0.0, -theta, theta, 0.0], &[2, 2], Device::Cpu)?;
        let exp_rot = linalg_matrix_exp(&rot)?;
        assert_close_f64(
            "matrix_exp.skew",
            &exp_rot.to_f64_vec()?,
            &[theta.cos(), -theta.sin(), theta.sin(), theta.cos()],
            1e-13,
        );

        // Defective Jordan block [[a, 1], [0, a]] -> exp(a) * [[1, 1], [0, 1]]
        let a_val = 2.0f64;
        let jordan = Tensor::from_f64(&[a_val, 1.0, 0.0, a_val], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let ej = linalg_matrix_exp(&jordan)?;
        let ea = a_val.exp();
        assert_close_f64(
            "matrix_exp.jordan",
            &ej.to_f64_vec()?,
            &[ea, ea, 0.0, ea],
            1e-12,
        );

        // Exact Fréchet backward gradcheck on defective AND batched non-normal matrices!
        let cfg = GradcheckConfig::default();
        gradcheck(|xs| linalg_matrix_exp(&xs[0]), &[&jordan], cfg)?;

        let batched = Tensor::from_f64(
            &[
                0.4, -1.2, 0.7, 0.3, 0.8, -0.5, -0.2, 0.6, -0.9, //
                -0.5, 0.9, -0.4, 1.1, 0.2, 0.7, -0.8, 0.3, 0.6,
            ],
            &[2, 3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| linalg_matrix_exp(&xs[0]), &[&batched], cfg)?;

        // ShapeMismatch on non-square input
        let rect = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        assert!(matches!(
            linalg_matrix_exp(&rect),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn matrix_power_rank_multi_dot_vecdot_norm_diagonal_vander() -> FireResult<()> {
        let a =
            Tensor::from_f64(&[2.0, 1.0, 0.5, 3.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let a0 = linalg_matrix_power(&a, 0)?;
        assert_close_f64("pow0", &a0.to_f64_vec()?, &[1.0, 0.0, 0.0, 1.0], 1e-14);
        let a3 = linalg_matrix_power(&a, 3)?;
        let am3 = linalg_matrix_power(&a, -3)?;
        assert_close_f64(
            "pow3*pow-3",
            &a3.matmul(&am3)?.to_f64_vec()?,
            &[1.0, 0.0, 0.0, 1.0],
            1e-12,
        );
        let cfg = GradcheckConfig::default();
        gradcheck(|xs| linalg_matrix_power(&xs[0], 3), &[&a], cfg)?;
        gradcheck(|xs| linalg_matrix_power(&xs[0], -2), &[&a], cfg)?;

        // matrix_rank (general + hermitian)
        let r1 = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
            &[3, 3],
            Device::Cpu,
        )?;
        assert_eq!(
            linalg_matrix_rank(&r1, None, None, false)?.to_i64_vec()?,
            vec![1]
        );
        assert_eq!(
            linalg_matrix_rank(&r1, None, None, true)?.to_i64_vec()?,
            vec![1]
        );

        // multi_dot with 1-D endpoints
        let v0 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        let m1 = Tensor::from_f64(&[1.0, 0.0, 2.0, 0.0, 3.0, 1.0], &[2, 3], Device::Cpu)?;
        let v2 = Tensor::from_f64(&[2.0, -1.0, 3.0], &[3], Device::Cpu)?;
        let md = linalg_multi_dot(&[&v0, &m1, &v2])?;
        assert_eq!(md.dims(), &[] as &[usize]);
        assert_close_f64("multi_dot", &md.to_f64_vec()?, &[8.0], 1e-13);

        // vecdot
        let x = Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y = Tensor::from_f64(&[4.0, -5.0, 6.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let vd = linalg_vecdot(&x, &y, -1)?;
        assert_close_f64("vecdot", &vd.to_f64_vec()?, &[12.0], 1e-13);
        gradcheck(|xs| linalg_vecdot(&xs[0], &xs[1], -1), &[&x, &y], cfg)?;

        // linalg_norm vector & matrix
        assert_close_f64(
            "norm.vec2",
            &linalg_norm(&x, Some("2"), None, false)?.to_f64_vec()?,
            &[14.0f64.sqrt()],
            1e-13,
        );
        assert_close_f64(
            "norm.fro",
            &linalg_norm(&a, Some("fro"), None, false)?.to_f64_vec()?,
            &[(4.0 + 1.0 + 0.25 + 9.0f64).sqrt()],
            1e-13,
        );

        // diagonal & vander (increasing = true!)
        let d = linalg_diagonal(&a, 0, -2, -1)?;
        assert_close_f64("diag", &d.to_f64_vec()?, &[2.0, 3.0], 1e-14);
        let vx = Tensor::from_f64(&[2.0, 3.0], &[2], Device::Cpu)?;
        let vm = linalg_vander(&vx, Some(3))?;
        assert_close_f64(
            "vander.inc",
            &vm.to_f64_vec()?,
            &[1.0, 2.0, 4.0, 1.0, 3.0, 9.0],
            1e-14,
        );
        Ok(())
    }

    #[test]
    fn geqrf_householder_product_ormqr_and_gradcheck() -> FireResult<()> {
        let a = Tensor::from_f64(
            &[
                1.2, -0.5, 0.7, //
                0.8, 1.4, -0.9, //
                -0.6, 0.3, 1.8, //
                0.4, -1.1, 0.5,
            ],
            &[4, 3],
            Device::Cpu,
        )?;
        let (h, tau) = geqrf(&a)?;
        assert_eq!(h.dims(), &[4, 3]);
        assert_eq!(tau.dims(), &[3]);

        let q = linalg_householder_product(&h, &tau)?;
        let r = h.narrow(0, 0, 3)?.triu(0)?;
        assert_close_f64(
            "geqrf.recon",
            &q.matmul(&r)?.to_f64_vec()?,
            &a.to_f64_vec()?,
            1e-12,
        );

        // ormqr matches explicit full Q @ C and Q^T @ C
        let eye4 = batched_eye(&[], 4, DType::F64, Device::Cpu)?;
        let q_full = ormqr(&h, &tau, &eye4, true, false)?;
        let c = Tensor::from_f64(
            &[1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, -0.4],
            &[4, 2],
            Device::Cpu,
        )?;
        assert_close_f64(
            "ormqr.left",
            &ormqr(&h, &tau, &c, true, false)?.to_f64_vec()?,
            &q_full.matmul(&c)?.to_f64_vec()?,
            1e-12,
        );
        assert_close_f64(
            "ormqr.left_t",
            &ormqr(&h, &tau, &c, true, true)?.to_f64_vec()?,
            &q_full.transpose(0, 1)?.matmul(&c)?.to_f64_vec()?,
            1e-12,
        );
        let c_right = c.transpose(0, 1)?.contiguous()?;
        assert_close_f64(
            "ormqr.right",
            &ormqr(&h, &tau, &c_right, false, false)?.to_f64_vec()?,
            &c_right.matmul(&q_full)?.to_f64_vec()?,
            1e-12,
        );
        assert_close_f64(
            "ormqr.right_t",
            &ormqr(&h, &tau, &c_right, false, true)?.to_f64_vec()?,
            &c_right.matmul(&q_full.transpose(0, 1)?)?.to_f64_vec()?,
            1e-12,
        );

        // Gradcheck for linalg_householder_product wrt BOTH h and tau!
        let h_rg = h.with_requires_grad(true);
        let tau_rg = tau.with_requires_grad(true);
        gradcheck(
            |xs| linalg_householder_product(&xs[0], &xs[1]),
            &[&h_rg, &tau_rg],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn ldl_indefinite_1x1_and_2x2_pivots_cholesky_lu_solve_ex() -> FireResult<()> {
        // 1. Indefinite tridiagonal (1x1 pivots)
        let a1 = Tensor::from_f64(
            &[2.0, 1.0, 0.0, 1.0, -3.0, 1.0, 0.0, 1.0, 4.0],
            &[3, 3],
            Device::Cpu,
        )?;
        let (ld1, piv1, info1) = linalg_ldl_factor_ex(&a1, false)?;
        assert_eq!(info1.to_i32_vec()?, vec![0]);
        let b1 = Tensor::from_f64(&[4.0, -2.0, 14.0], &[3], Device::Cpu)?;
        let x1 = linalg_ldl_solve(&ld1, &piv1, &b1, false)?;
        assert_close_f64("ldl.1x1", &x1.to_f64_vec()?, &[1.0, 2.0, 3.0], 1e-12);

        // 2. Zero-diagonal indefinite [[0, 1], [1, 0]] (forces 2x2 pivot!)
        let a2 = Tensor::from_f64(&[0.0, 1.0, 1.0, 0.0], &[2, 2], Device::Cpu)?;
        let (ld2, piv2, info2) = linalg_ldl_factor_ex(&a2, false)?;
        assert_eq!(info2.to_i32_vec()?, vec![0]);
        assert!(piv2.to_i32_vec()?.iter().all(|&p| p < 0));
        let b2 = Tensor::from_f64(&[3.0, 5.0, 7.0, 11.0], &[2, 2], Device::Cpu)?;
        let x2 = linalg_ldl_solve(&ld2, &piv2, &b2, false)?;
        assert_close_f64(
            "ldl.2x2",
            &a2.matmul(&x2)?.to_f64_vec()?,
            &b2.to_f64_vec()?,
            1e-12,
        );

        // 3. 3x3 with 2x2 pivot + row swap
        let a3 = Tensor::from_f64(
            &[0.0, 0.0, 2.0, 0.0, 1.0, 3.0, 2.0, 3.0, 0.0],
            &[3, 3],
            Device::Cpu,
        )?;
        let (ld3, piv3) = linalg_ldl_factor(&a3, false)?;
        let b3 = Tensor::from_f64(&[6.0, 11.0, 8.0], &[3], Device::Cpu)?;
        let x3 = linalg_ldl_solve(&ld3, &piv3, &b3, false)?;
        assert_close_f64("ldl.3x3_2x2", &x3.to_f64_vec()?, &[1.0, 2.0, 3.0], 1e-12);

        // 3b. 4x4 mixed 1x1 at k=0 followed by pivoted 2x2 at k=1 (verifies prior L cols stay unpermuted)
        let a4 = Tensor::from_f64(
            &[
                2.0, 1.0, 0.5, -1.0, //
                1.0, 0.5, 0.25, 4.0, //
                0.5, 0.25, 1.0, -0.5, //
                -1.0, 4.0, -0.5, 0.5,
            ],
            &[4, 4],
            Device::Cpu,
        )?;
        let (ld4, piv4, info4) = linalg_ldl_factor_ex(&a4, false)?;
        assert_eq!(info4.to_i32_vec()?, vec![0]);
        let x4_true = Tensor::from_f64(&[1.0, -2.0, 3.0, 0.5], &[4], Device::Cpu)?;
        let b4 = a4.matmul(&x4_true.unsqueeze(-1)?)?.squeeze_dim(-1)?;
        let x4 = linalg_ldl_solve(&ld4, &piv4, &b4, false)?;
        assert_close_f64(
            "ldl.4x4_mixed",
            &x4.to_f64_vec()?,
            &[1.0, -2.0, 3.0, 0.5],
            1e-12,
        );

        // 4. cholesky_ex on non-SPD sets info > 0 without throwing
        let non_spd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
        let (_l_bad, info_bad) = linalg_cholesky_ex(&non_spd, false)?;
        assert_eq!(info_bad.to_i32_vec()?, vec![2]);

        // 5. cholesky_solve differentiable
        let spd = Tensor::from_f64(&[4.0, 1.0, 1.0, 3.0], &[2, 2], Device::Cpu)?;
        let (l_spd, info_ok) = linalg_cholesky_ex(&spd, false)?;
        assert_eq!(info_ok.to_i32_vec()?, vec![0]);
        let rhs = Tensor::from_f64(&[5.0, 7.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let x_chol = cholesky_solve(&rhs, &l_spd, false)?;
        assert_close_f64(
            "cholesky_solve",
            &spd.matmul(&x_chol)?.to_f64_vec()?,
            &[5.0, 7.0],
            1e-12,
        );
        gradcheck(
            |xs| cholesky_solve(&xs[0], &l_spd, false),
            &[&rhs],
            GradcheckConfig::default(),
        )?;

        // 6. lu_factor_ex & solve_ex on singular matrix
        let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
        let (_lu_s, _piv_s, info_lu) = linalg_lu_factor_ex(&sing)?;
        assert_eq!(info_lu.to_i32_vec()?, vec![2]);
        let (_sol_s, info_sol) = linalg_solve_ex(&sing, &rhs, true)?;
        assert_eq!(info_sol.to_i32_vec()?, vec![2]);
        Ok(())
    }

    #[test]
    fn tensorsolve_tensorinv_lowrank_and_lobpcg() -> FireResult<()> {
        // tensorsolve & tensorinv
        let a_t = Tensor::from_f64(
            &[
                3.0, 0.2, 0.1, 0.4, //
                0.1, 2.5, -0.3, 0.2, //
                -0.2, 0.1, 4.0, 0.5, //
                0.3, -0.4, 0.2, 3.5,
            ],
            &[2, 2, 2, 2],
            Device::Cpu,
        )?;
        let b_t = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let x_t = linalg_tensorsolve(&a_t, &b_t, None)?;
        assert_eq!(x_t.dims(), &[2, 2]);
        let a_inv = linalg_tensorinv(&a_t, 2)?;
        assert_eq!(a_inv.dims(), &[2, 2, 2, 2]);
        let prod = a_t.reshape(&[4, 4])?.matmul(&a_inv.reshape(&[4, 4])?)?;
        let mut eye4 = vec![0.0; 16];
        for i in 0..4 {
            eye4[i * 4 + i] = 1.0;
        }
        assert_close_f64("tensorinv", &prod.to_f64_vec()?, &eye4, 1e-12);

        // svd_lowrank & pca_lowrank
        let m = Tensor::from_f64(
            &[
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                7.0, 8.0, 10.0, //
                2.0, 3.0, 5.0,
            ],
            &[4, 3],
            Device::Cpu,
        )?;
        let (u, s, v) = svd_lowrank(&m, Some(3), 2, None)?;
        let recon = u.mul(&s.unsqueeze(-2)?)?.matmul(&v.transpose(-2, -1)?)?;
        assert_close_f64("svd_lowrank", &recon.to_f64_vec()?, &m.to_f64_vec()?, 1e-10);
        let (_up, sp, _vp) = pca_lowrank(&m, Some(2), true, 2)?;
        assert_eq!(sp.dims(), &[2]);

        // lobpcg (standard + generalized)
        let sym = Tensor::from_f64(
            &[
                5.0, 1.0, 0.2, 0.0, //
                1.0, 3.0, 0.5, 0.1, //
                0.2, 0.5, 1.0, -0.3, //
                0.0, 0.1, -0.3, -2.0,
            ],
            &[4, 4],
            Device::Cpu,
        )?;
        let all_w = eigvalsh(&sym, 'L')?.to_f64_vec()?;
        let (w_lg, v_lg) = lobpcg(&sym, 2, None, None, None, true, 1e-12, 100)?;
        assert_close_f64(
            "lobpcg.largest",
            &w_lg.to_f64_vec()?,
            &[all_w[3], all_w[2]],
            1e-10,
        );
        let res_lg = sym.matmul(&v_lg)?.sub(&v_lg.mul(&w_lg.unsqueeze(-2)?)?)?;
        assert!(res_lg.to_f64_vec()?.iter().all(|v| v.abs() < 1e-9));

        let (w_sm, _) = lobpcg(&sym, 2, None, None, None, false, 1e-12, 100)?;
        assert_close_f64(
            "lobpcg.smallest",
            &w_sm.to_f64_vec()?,
            &[all_w[0], all_w[1]],
            1e-10,
        );

        let spd_b = Tensor::from_f64(
            &[
                2.0, 0.3, 0.0, 0.0, //
                0.3, 1.5, 0.2, 0.0, //
                0.0, 0.2, 2.5, 0.1, //
                0.0, 0.0, 0.1, 1.8,
            ],
            &[4, 4],
            Device::Cpu,
        )?;
        let (wg, vg) = lobpcg(&sym, 2, Some(&spd_b), None, None, true, 1e-12, 100)?;
        let res_g = sym
            .matmul(&vg)?
            .sub(&spd_b.matmul(&vg)?.mul(&wg.unsqueeze(-2)?)?)?;
        assert!(res_g.to_f64_vec()?.iter().all(|v| v.abs() < 1e-9));
        Ok(())
    }

    #[test]
    fn wave11_remediation_matrix_exp_overflow_norm0d_ldl_singular_vander_tensorinv_and_jacobi_nan(
    ) -> FireResult<()> {
        // C2: huge finite entries must not overflow norm1 -> u32::MAX squaring hang
        let huge_f64 = Tensor::full_with_dtype(&[2, 2], 1.0e308, DType::F64, Device::Cpu)?;
        let exp_huge = linalg_matrix_exp(&huge_f64)?;
        assert_eq!(exp_huge.dims(), &[2, 2]);
        assert!(exp_huge
            .to_f64_vec()?
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_positive()));

        let huge_c128 = Tensor::from_c128(&[(1.5e308, 1.5e308); 4], &[2, 2], Device::Cpu)?;
        let exp_huge_c = linalg_matrix_exp(&huge_c128)?;
        assert_eq!(exp_huge_c.dims(), &[2, 2]);

        let zero_m = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        assert_close_f64(
            "matrix_exp.zero",
            &linalg_matrix_exp(&zero_m)?.to_f64_vec()?,
            &[1.0, 0.0, 0.0, 1.0],
            1e-15,
        );

        // M6: linalg_norm on 0-D scalars validates dims and preserves autograd for p == 0.0
        let s_real = Tensor::from_f64(&[-3.0], &[], Device::Cpu)?.with_requires_grad(true);
        assert_close_f64(
            "norm0d.dim0",
            &linalg_norm(&s_real, Some("2"), Some(&[0]), false)?.to_f64_vec()?,
            &[3.0],
            1e-12,
        );
        assert_close_f64(
            "norm0d.dim_neg1",
            &linalg_norm(&s_real, Some("1"), Some(&[-1]), false)?.to_f64_vec()?,
            &[3.0],
            1e-12,
        );
        assert!(linalg_norm(&s_real, None, Some(&[1]), false).is_err());
        assert!(linalg_norm(&s_real, None, Some(&[0, 0]), false).is_err());
        assert!(vector_norm_real_or_complex(&s_real, 2.0, &[0, -1], false).is_err());

        let n0_real = linalg_norm(&s_real, Some("0"), Some(&[0]), false)?;
        assert_close_f64("norm0d.p0", &n0_real.to_f64_vec()?, &[1.0], 1e-12);
        assert!(n0_real.requires_grad());
        n0_real.backward()?;
        assert_close_f64(
            "norm0d.p0.grad",
            &s_real.grad().expect("s_real p0 grad").to_f64_vec()?,
            &[0.0],
            0.0,
        );

        let s_cplx = Tensor::from_c128(&[(3.0, 4.0)], &[], Device::Cpu)?.with_requires_grad(true);
        let n0_cplx = linalg_norm(&s_cplx, Some("0"), Some(&[0]), false)?;
        assert_close_f64("norm0d.cplx.p0", &n0_cplx.to_f64_vec()?, &[1.0], 1e-12);
        assert!(n0_cplx.requires_grad());
        n0_cplx.backward()?;
        assert_eq!(
            s_cplx.grad().expect("s_cplx p0 grad").to_c128_vec()?,
            vec![(0.0, 0.0)]
        );

        // M7: linalg_ldl_factor errors when info != 0 on singular matrices (2-D and batched)
        let sing_zero = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            linalg_ldl_factor(&sing_zero, false),
            Err(FireError::InvalidArgument(_))
        ));
        let sing_rank1 = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            linalg_ldl_factor(&sing_rank1, false),
            Err(FireError::InvalidArgument(_))
        ));
        let batch_sing = Tensor::from_f64(
            &[2.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        assert!(matches!(
            linalg_ldl_factor(&batch_sing, false),
            Err(FireError::InvalidArgument(_))
        ));
        let meta_m = Tensor::zeros(&[2, 2], DType::F64, Device::Meta)?;
        assert!(linalg_ldl_factor(&meta_m, false).is_ok());

        // Minor #4: linalg_vander preserves zero-grad dependency for cols == 0 and cols == 1
        for cols in [0usize, 1usize] {
            let v1 =
                Tensor::from_f64(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
            let out1 = linalg_vander(&v1, Some(cols))?;
            assert_eq!(out1.dims(), &[3, cols]);
            assert!(out1.requires_grad());
            out1.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                "vander1d.grad",
                &v1.grad().expect("v1 grad").to_f64_vec()?,
                &[0.0; 3],
                0.0,
            );

            let v2 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let out2 = linalg_vander(&v2, Some(cols))?;
            assert_eq!(out2.dims(), &[2, 2, cols]);
            assert!(out2.requires_grad());
            out2.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                "vander2d.grad",
                &v2.grad().expect("v2 grad").to_f64_vec()?,
                &[0.0; 4],
                0.0,
            );
        }

        // Minor #8: jacobi_eigh_f64 returns NaN on NaN input; linalg_tensorinv allows ind == rank
        let (wn, vn) = jacobi_eigh_f64(&[f64::NAN, 0.0, 0.0, 1.0], 2);
        assert!(wn.iter().all(|v| v.is_nan()));
        assert!(vn.iter().all(|v| v.is_nan()));

        let t1 = Tensor::from_f64(&[2.0], &[1], Device::Cpu)?;
        assert_close_f64(
            "tensorinv.[1].ind1",
            &linalg_tensorinv(&t1, 1)?.to_f64_vec()?,
            &[0.5],
            1e-14,
        );
        let t11 = Tensor::from_f64(&[2.0], &[1, 1], Device::Cpu)?;
        let ti11 = linalg_tensorinv(&t11, 2)?;
        assert_eq!(ti11.dims(), &[1, 1]);
        assert_close_f64("tensorinv.[1,1].ind2", &ti11.to_f64_vec()?, &[0.5], 1e-14);
        let t22 = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            linalg_tensorinv(&t22, 2),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }
}
