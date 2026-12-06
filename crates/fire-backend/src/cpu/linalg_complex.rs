#![forbid(unsafe_code)]
//! Pure-Rust batched complex linear algebra and general non-symmetric eigensolver kernels
//! (`matmul`, `eig`/`eigvals`, `cholesky`, `lu_factor`, `lu`, `lu_solve`, `solve`,
//! `solve_triangular`, `inv`, `inv_ex`, `det`, `slogdet`, `qr`, `eigh`, `svd`, `lstsq`).
//!
//! All internal numerical computations run in full IEEE-754 double-precision complex arithmetic
//! (`C64 = (f64, f64)`), then encode outputs into `Complex64`/`Complex128` (and matching real
//! `F32`/`F64` or integer `I32`/`I64` dtypes where defined by PyTorch/LAPACK).

use fire_alloc::PooledCpuBuffer;
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use crate::cpu::{read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::{ensure_discrete_gpu_ready, upload_to_discrete_gpu};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_meta_op, unsupported_device_err, StorageBuffer, TensorView,
};

// ---------------------------------------------------------------------------
// Internal double-precision complex scalar arithmetic (`C64`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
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
    const fn from_re(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    const fn neg(self) -> Self {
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

    #[inline]
    fn div_re(self, s: f64) -> Self {
        Self {
            re: self.re / s,
            im: self.im / s,
        }
    }

    #[inline]
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    fn abs_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// Overflow-safe complex division (Smith's algorithm).
    #[inline]
    fn div(self, rhs: Self) -> Self {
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

    /// Principal complex square root avoiding catastrophic cancellation.
    #[inline]
    fn sqrt(self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return Self::ZERO;
        }
        let r = self.abs();
        if !r.is_finite() {
            return Self::NAN;
        }
        if self.re >= 0.0 {
            let t = (0.5 * (r + self.re)).sqrt();
            Self::new(t, self.im / (2.0 * t))
        } else {
            let t = (0.5 * (r - self.re)).sqrt();
            let re = self.im.abs() / (2.0 * t);
            let im = if self.im < 0.0 { -t } else { t };
            Self::new(re, im)
        }
    }
}

/// Overflow/underflow-safe Euclidean 2-norm `sqrt(sum(|z|^2))` (LAPACK `dznrm2` style).
fn cnorm2(x: &[C64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    let mut has_inf = false;
    for &z in x {
        if z.is_nan() {
            return f64::NAN;
        }
        let parts = [z.re, z.im];
        for v in parts {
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
    }
    if has_inf {
        return f64::INFINITY;
    }
    scale * ssq.sqrt()
}

// ---------------------------------------------------------------------------
// Shared validation, shape, and buffer conversion helpers
// ---------------------------------------------------------------------------

#[inline]
fn ensure_complex_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires Complex64 or Complex128 dtype, got {dtype}"
        )))
    }
}

#[inline]
fn eig_output_dtype(dtype: DType, op: &str) -> FireResult<DType> {
    match dtype {
        DType::F32 | DType::Complex64 => Ok(DType::Complex64),
        DType::F64 | DType::Complex128 => Ok(DType::Complex128),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32, F64, Complex64, or Complex128 dtype, got {other}"
        ))),
    }
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {numel} elements of {dtype}"
        ))
    })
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
        return Err(FireError::InvalidArgument(format!(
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

#[inline]
fn read_complex_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<C64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Complex element index {elem_idx} ({start}..{end}) exceeds buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
            let im = f32::from_le_bytes([
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            Ok(C64::new(f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[start + 8],
                bytes[start + 9],
                bytes[start + 10],
                bytes[start + 11],
                bytes[start + 12],
                bytes[start + 13],
                bytes[start + 14],
                bytes[start + 15],
            ]);
            Ok(C64::new(re, im))
        }
        DType::F32 | DType::F64 => Ok(C64::from_re(read_f64_at(bytes, dtype, elem_idx)?)),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected complex or F32/F64 dtype, got {other}"
        ))),
    }
}

fn read_cpu_view_c64(view: TensorView<'_>, op: &str) -> FireResult<Vec<C64>> {
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if numel == 0 {
        return Ok(out);
    }
    if view.is_contiguous() {
        for i in 0..numel {
            let elem = view
                .offset
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: storage offset overflow")))?;
            out.push(read_complex_at(bytes, view.dtype, elem)?);
        }
    } else {
        for flat in 0..numel {
            let elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_complex_at(bytes, view.dtype, elem)?);
        }
    }
    Ok(out)
}

#[inline]
fn ensure_compute_device_ready(device: Device) -> FireResult<()> {
    match device {
        Device::Cpu | Device::Igpu | Device::Meta => Ok(()),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => ensure_discrete_gpu_ready(dev),
    }
}

#[inline]
fn upload_cpu_buf_to_device(device: Device, cpu_buf: PooledCpuBuffer) -> FireResult<StorageBuffer> {
    match device {
        Device::Cpu => Ok(StorageBuffer::Cpu(cpu_buf)),
        Device::Igpu => StorageBuffer::from_bytes(Device::Igpu, cpu_buf.as_slice()),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            upload_to_discrete_gpu(dev, cpu_buf.as_slice())
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn read_any_view_c64(view: TensorView<'_>, op: &str) -> FireResult<Vec<C64>> {
    match view.device() {
        Device::Cpu => read_cpu_view_c64(view, op),
        Device::Igpu => {
            let host = host_copy_buffer(view)?;
            read_cpu_view_c64(rebind_view(view, &host), op)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            ensure_discrete_gpu_ready(dev)?;
            let host = host_copy_buffer(view)?;
            read_cpu_view_c64(rebind_view(view, &host), op)
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn read_cpu_view_i32(view: TensorView<'_>, op: &str) -> FireResult<Vec<i32>> {
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if numel == 0 {
        return Ok(out);
    }
    if view.is_contiguous() {
        for i in 0..numel {
            let elem = view
                .offset
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: storage offset overflow")))?;
            out.push(read_i32_at(bytes, elem)?);
        }
    } else {
        for flat in 0..numel {
            let elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_i32_at(bytes, elem)?);
        }
    }
    Ok(out)
}

fn read_any_view_i32(view: TensorView<'_>, op: &str) -> FireResult<Vec<i32>> {
    match view.device() {
        Device::Cpu => read_cpu_view_i32(view, op),
        Device::Igpu => {
            let host = host_copy_buffer(view)?;
            read_cpu_view_i32(rebind_view(view, &host), op)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            ensure_discrete_gpu_ready(dev)?;
            let host = host_copy_buffer(view)?;
            read_cpu_view_i32(rebind_view(view, &host), op)
        }
        dev => Err(unsupported_device_err(dev)),
    }
}

fn encode_c64_cpu_buf(dtype: DType, vals: &[C64], op: &str) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut out = cpu_pool().alloc_zeroed(byte_len)?;
    if vals.is_empty() {
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    match dtype {
        DType::Complex64 => {
            for (idx, &z) in vals.iter().enumerate() {
                let off = idx * 8;
                dst[off..off + 4].copy_from_slice(&(z.re as f32).to_le_bytes());
                dst[off + 4..off + 8].copy_from_slice(&(z.im as f32).to_le_bytes());
            }
        }
        DType::Complex128 => {
            for (idx, &z) in vals.iter().enumerate() {
                let off = idx * 16;
                dst[off..off + 8].copy_from_slice(&z.re.to_le_bytes());
                dst[off + 8..off + 16].copy_from_slice(&z.im.to_le_bytes());
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected complex output dtype, got {other}"
            )));
        }
    }
    Ok(out)
}

fn encode_c64_to_device(
    device: Device,
    dtype: DType,
    vals: &[C64],
    op: &str,
) -> FireResult<StorageBuffer> {
    let cpu_buf = encode_c64_cpu_buf(dtype, vals, op)?;
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_f64_to_device(
    device: Device,
    dtype: DType,
    vals: &[f64],
    op: &str,
) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        match dtype {
            DType::F64 => {
                for (idx, &v) in vals.iter().enumerate() {
                    let off = idx * 8;
                    dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            DType::F32 => {
                for (idx, &v) in vals.iter().enumerate() {
                    let off = idx * 4;
                    dst[off..off + 4].copy_from_slice(&(v as f32).to_le_bytes());
                }
            }
            _ => {
                for (idx, &v) in vals.iter().enumerate() {
                    write_f64_at(dst, dtype, idx, v)?;
                }
            }
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_i32_to_device(device: Device, vals: &[i32], op: &str) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), DType::I32, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        for (idx, &v) in vals.iter().enumerate() {
            let off = idx * 4;
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_i64_to_device(device: Device, vals: &[i64], op: &str) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), DType::I64, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        let dst = cpu_buf.as_mut_slice();
        for (idx, &v) in vals.iter().enumerate() {
            let off = idx * 8;
            dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
    }
    upload_cpu_buf_to_device(device, cpu_buf)
}

#[inline]
fn record_device_op(device: Device) {
    match device {
        Device::Cpu => record_cpu_op(),
        Device::Igpu | Device::Cuda(_) | Device::Rocm(_) => record_fallback_op(),
        Device::Meta => record_meta_op(),
    }
}

#[derive(Clone, Copy)]
struct LuSolveOpts {
    n: usize,
    b_rows: usize,
    b_cols: usize,
    left: bool,
    adjoint: bool,
    batch_idx: usize,
}

#[derive(Clone, Copy)]
struct TriSolveOpts {
    n: usize,
    b_rows: usize,
    b_cols: usize,
    upper: bool,
    left: bool,
    unitriangular: bool,
    batch_idx: usize,
}

// ---------------------------------------------------------------------------
// Complex Householder & Givens primitives
// ---------------------------------------------------------------------------

/// Builds a Hermitian unitary Householder reflector `P = I - 2 u u^H` (`||u||_2 == 1`)
/// mapping `x` to `alpha * e_0`, returning `Some((u, alpha))` when `x[1..]` has nonzero norm
/// or `None` when `x` is already aligned with `e_0`.
fn householder_unit_reflector(x: &[C64]) -> Option<(Vec<C64>, C64)> {
    if x.len() <= 1 {
        return None;
    }
    let tail_norm = cnorm2(&x[1..]);
    if tail_norm == 0.0 || !tail_norm.is_finite() {
        return None;
    }
    let x0 = x[0];
    let x0_abs = x0.abs();
    let sigma = x0_abs.hypot(tail_norm);
    if sigma == 0.0 || !sigma.is_finite() {
        return None;
    }
    let u_phase = if x0_abs == 0.0 {
        C64::ONE
    } else {
        x0.div_re(x0_abs)
    };
    let alpha = u_phase.scale(-sigma);

    let mut u = Vec::with_capacity(x.len());
    u.push(x0.sub(alpha));
    u.extend_from_slice(&x[1..]);
    let u_norm = cnorm2(&u);
    if u_norm == 0.0 || !u_norm.is_finite() {
        return None;
    }
    for elem in &mut u {
        *elem = elem.div_re(u_norm);
    }
    Some((u, alpha))
}

/// Computes a unitary 2x2 Givens rotation `G = [[c, -conj(s)], [s, conj(c)]]` such that
/// `G^H * [x; y] = [r; 0]` with `r >= 0`. Returns `(c, s)`.
#[inline]
fn complex_givens(x: C64, y: C64) -> (C64, C64) {
    let r = x.abs().hypot(y.abs());
    if r == 0.0 || !r.is_finite() {
        return (C64::ONE, C64::ZERO);
    }
    (x.div_re(r), y.div_re(r))
}

/// Applies `G^H` from the left to rows `(r0, r1)` of an `n`-column matrix `h` over columns `col_start..n`.
/// Here `G = [[c, -conj(s)], [s, conj(c)]]`, so `G^H = [[conj(c), conj(s)], [-s, c]]`.
#[inline]
fn apply_givens_left(
    h: &mut [C64],
    n: usize,
    r0: usize,
    r1: usize,
    col_start: usize,
    c: C64,
    s: C64,
) {
    let cc = c.conj();
    let sc = s.conj();
    let neg_s = s.neg();
    let row0 = r0 * n;
    let row1 = r1 * n;
    for j in col_start..n {
        let a = h[row0 + j];
        let b = h[row1 + j];
        h[row0 + j] = cc.mul(a).add(sc.mul(b));
        h[row1 + j] = neg_s.mul(a).add(c.mul(b));
    }
}

/// Applies `G = [[c, -conj(s)], [s, conj(c)]]` from the right to columns `(c0, c1)` of an
/// `n`-column matrix `m` over rows `0..row_end`.
#[inline]
fn apply_givens_right(
    m: &mut [C64],
    n: usize,
    c0: usize,
    c1: usize,
    row_end: usize,
    c: C64,
    s: C64,
) {
    let cc = c.conj();
    let neg_sc = s.conj().neg();
    for i in 0..row_end {
        let base = i * n;
        let a = m[base + c0];
        let b = m[base + c1];
        m[base + c0] = a.mul(c).add(b.mul(s));
        m[base + c1] = a.mul(neg_sc).add(b.mul(cc));
    }
}

/// Computes the two eigenvalues of a 2x2 complex matrix `[[a, b], [c, d]]` without
/// catastrophic cancellation.
#[inline]
fn eigvals_2x2(a: C64, b: C64, c: C64, d: C64) -> (C64, C64) {
    let half_diff = a.sub(d).scale(0.5);
    let mut disc = half_diff.mul(half_diff).add(b.mul(c)).sqrt();
    // Choose sign of `disc` aligned with `half_diff` so `half_diff + disc` has no cancellation.
    if half_diff.re * disc.re + half_diff.im * disc.im < 0.0 {
        disc = disc.neg();
    }
    let half_tr = a.add(d).scale(0.5);
    let lam1 = half_tr.add(disc);
    let lam2 = half_tr.sub(disc);
    (lam1, lam2)
}

// ---------------------------------------------------------------------------
// Core single-matrix complex numerical algorithms
// ---------------------------------------------------------------------------

/// Radix-2 diagonal similarity balancing `B = D^{-1} A D` (EISPACK/LAPACK `zgebal` style).
/// Returns diagonal scale factors `d` (`d[i] = 2^k`) so eigenvectors transform back via `v[i] *= d[i]`.
fn balance_complex_matrix(h: &mut [C64], n: usize) -> Vec<f64> {
    let mut d = vec![1.0f64; n];
    if n <= 1 {
        return d;
    }
    const RADIX: f64 = 2.0;
    const SQRDX: f64 = RADIX * RADIX;
    const MAX_SWEEPS: usize = 20;

    for _ in 0..MAX_SWEEPS {
        let mut converged = true;
        for i in 0..n {
            let mut c = 0.0f64;
            let mut r = 0.0f64;
            for j in 0..n {
                if j != i {
                    c += h[j * n + i].abs();
                    r += h[i * n + j].abs();
                }
            }
            if c == 0.0 || r == 0.0 || !c.is_finite() || !r.is_finite() {
                continue;
            }
            let s = c + r;
            let mut f = 1.0f64;
            let mut g = r / RADIX;
            while c < g {
                f *= RADIX;
                c *= SQRDX;
            }
            g = r * RADIX;
            while c >= g {
                f /= RADIX;
                c /= SQRDX;
            }
            if (c + r) / f < 0.95 * s {
                let inv_f = 1.0 / f;
                d[i] *= f;
                converged = false;
                for j in 0..n {
                    h[i * n + j] = h[i * n + j].scale(inv_f);
                }
                for j in 0..n {
                    h[j * n + i] = h[j * n + i].scale(f);
                }
            }
        }
        if converged {
            break;
        }
    }
    d
}

/// Reduces a complex `n x n` matrix `h` in place to upper Hessenberg form `U^H A U` via
/// Hermitian unitary Householder reflections. If `u_opt` is `Some(u)`, accumulates `U <- U P`.
fn hessenberg_reduce_complex(h: &mut [C64], mut u_opt: Option<&mut [C64]>, n: usize) {
    if n <= 2 {
        return;
    }
    let mut col_vec = Vec::with_capacity(n);
    for k in 0..(n - 2) {
        let start = k + 1;
        let len = n - start;
        col_vec.clear();
        for i in start..n {
            col_vec.push(h[i * n + k]);
        }
        let Some((u, alpha)) = householder_unit_reflector(&col_vec) else {
            continue;
        };

        // Left multiply: H[start..n, k..n] <- (I - 2 u u^H) H[start..n, k..n]
        for j in (k + 1)..n {
            let mut dot = C64::ZERO;
            for (r, &ur) in u.iter().enumerate().take(len) {
                dot = dot.add(ur.conj().mul(h[(start + r) * n + j]));
            }
            let factor = dot.scale(2.0);
            for (r, &ur) in u.iter().enumerate().take(len) {
                let idx = (start + r) * n + j;
                h[idx] = h[idx].sub(ur.mul(factor));
            }
        }
        h[start * n + k] = alpha;
        for i in (start + 1)..n {
            h[i * n + k] = C64::ZERO;
        }

        // Right multiply: H[0..n, start..n] <- H[0..n, start..n] (I - 2 u u^H)
        for i in 0..n {
            let row = i * n;
            let mut dot = C64::ZERO;
            for r in 0..len {
                dot = dot.add(h[row + start + r].mul(u[r]));
            }
            let factor = dot.scale(2.0);
            for r in 0..len {
                h[row + start + r] = h[row + start + r].sub(factor.mul(u[r].conj()));
            }
        }

        // Accumulate U <- U (I - 2 u u^H)
        if let Some(ref mut u_mat) = u_opt {
            for i in 0..n {
                let row = i * n;
                let mut dot = C64::ZERO;
                for r in 0..len {
                    dot = dot.add(u_mat[row + start + r].mul(u[r]));
                }
                let factor = dot.scale(2.0);
                for r in 0..len {
                    u_mat[row + start + r] = u_mat[row + start + r].sub(factor.mul(u[r].conj()));
                }
            }
        }
    }
}

/// Analytically triangularizes an active 2x2 diagonal block at indices `(lo, lo + 1)` of `h`
/// via a single unitary Givens similarity transformation `G^H H G`.
fn triangularize_2x2_block(h: &mut [C64], u_opt: Option<&mut [C64]>, n: usize, lo: usize) {
    let hi = lo + 1;
    let a = h[lo * n + lo];
    let b = h[lo * n + hi];
    let c_ent = h[hi * n + lo];
    let d = h[hi * n + hi];

    if c_ent.is_zero() {
        return;
    }

    let half_diff = a.sub(d).scale(0.5);
    let mut disc = half_diff.mul(half_diff).add(b.mul(c_ent)).sqrt();
    if half_diff.re * disc.re + half_diff.im * disc.im < 0.0 {
        disc = disc.neg();
    }
    // `lam1 - d = half_diff + disc` has no cancellation.
    let lam1_minus_d = half_diff.add(disc);
    let lam1_minus_a = if !lam1_minus_d.is_zero() {
        b.mul(c_ent).div(lam1_minus_d)
    } else {
        disc.sub(half_diff)
    };

    // Two candidate eigenvectors for `lam1`: `[b, lam1 - a]` and `[lam1 - d, c]`.
    let n1 = b.abs().hypot(lam1_minus_a.abs());
    let n2 = lam1_minus_d.abs().hypot(c_ent.abs());
    let (v0, v1) = if n1 >= n2 {
        (b, lam1_minus_a)
    } else {
        (lam1_minus_d, c_ent)
    };

    let (gc, gs) = complex_givens(v0, v1);
    apply_givens_left(h, n, lo, hi, lo, gc, gs);
    apply_givens_right(h, n, lo, hi, hi + 1, gc, gs);
    h[hi * n + lo] = C64::ZERO;
    if let Some(u_mat) = u_opt {
        apply_givens_right(u_mat, n, lo, hi, n, gc, gs);
    }
}

/// General non-symmetric complex eigensolver on a single `n x n` matrix `a`.
///
/// 1. Scales by max-abs and radix-2 balances `A`.
/// 2. Reduces to complex upper Hessenberg form `H = U^H A_bal U`.
/// 3. Runs implicit single-shift complex QR iteration with Wilkinson shifts, exact 2x2 complex
///    Schur splitting, and complex exceptional shifts to produce upper-triangular Schur form `T`.
/// 4. If `compute_vectors`, computes right eigenvectors of `T` by guarded back-substitution,
///    maps back `V = D U Y`, normalizes each column to unit 2-norm, and canonicalizes phase.
fn eig_single(a: &[C64], n: usize, compute_vectors: bool) -> FireResult<(Vec<C64>, Vec<C64>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut scale = 0.0f64;
    for &z in a {
        if !z.is_finite() {
            return Ok((
                vec![C64::NAN; n],
                if compute_vectors {
                    vec![C64::NAN; n * n]
                } else {
                    Vec::new()
                },
            ));
        }
        let mag = z.abs();
        if mag > scale {
            scale = mag;
        }
    }
    if n == 1 {
        let v = if compute_vectors {
            vec![C64::ONE]
        } else {
            Vec::new()
        };
        return Ok((vec![a[0]], v));
    }
    if scale == 0.0 {
        let mut v = Vec::new();
        if compute_vectors {
            v = vec![C64::ZERO; n * n];
            for i in 0..n {
                v[i * n + i] = C64::ONE;
            }
        }
        return Ok((vec![C64::ZERO; n], v));
    }

    let mut h: Vec<C64> = a.iter().map(|&z| z.div_re(scale)).collect();
    let d_bal = balance_complex_matrix(&mut h, n);

    let mut u_mat = if compute_vectors {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        eye
    } else {
        Vec::new()
    };

    hessenberg_reduce_complex(
        &mut h,
        if compute_vectors {
            Some(u_mat.as_mut_slice())
        } else {
            None
        },
        n,
    );

    // Compute Frobenius norm of Hessenberg matrix for deflation fallback.
    let norm_h = cnorm2(&h).max(1e-300);
    let max_iters = 60usize.saturating_mul(n).max(120);
    let mut total_iters = 0usize;
    let mut iters_since_deflation = 0usize;
    let mut hi = n - 1;

    while hi > 0 {
        // Deflation scan from `hi` down to `1`.
        let mut lo = 0usize;
        for i in (1..=hi).rev() {
            let sub = h[i * n + (i - 1)].abs();
            let diag_sum = h[(i - 1) * n + (i - 1)].abs() + h[i * n + i].abs();
            let ref_scale = if diag_sum > 0.0 { diag_sum } else { norm_h };
            if sub <= f64::EPSILON * ref_scale || sub <= 1e-300 {
                h[i * n + (i - 1)] = C64::ZERO;
                lo = i;
                break;
            }
        }

        if lo == hi {
            hi -= 1;
            iters_since_deflation = 0;
            continue;
        }

        if hi == lo + 1 {
            triangularize_2x2_block(
                &mut h,
                if compute_vectors {
                    Some(u_mat.as_mut_slice())
                } else {
                    None
                },
                n,
                lo,
            );
            iters_since_deflation = 0;
            hi = hi.saturating_sub(2);
            continue;
        }

        if total_iters >= max_iters {
            return Err(FireError::BackendError(
                "eig: complex QR iteration failed to converge".into(),
            ));
        }

        total_iters += 1;
        iters_since_deflation += 1;

        // Choose shift: Wilkinson shift on trailing 2x2 block, or complex exceptional shift
        // when stagnating or encountering a zero-shift cyclic symmetry.
        let h_m1_m1 = h[(hi - 1) * n + (hi - 1)];
        let h_m1_h = h[(hi - 1) * n + hi];
        let h_h_m1 = h[hi * n + (hi - 1)];
        let h_h_h = h[hi * n + hi];

        let (lam1, lam2) = eigvals_2x2(h_m1_m1, h_m1_h, h_h_m1, h_h_h);
        let mut mu = if lam1.sub(h_h_h).abs() <= lam2.sub(h_h_h).abs() {
            lam1
        } else {
            lam2
        };

        let trigger_exceptional = iters_since_deflation.is_multiple_of(10)
            || (iters_since_deflation >= 3
                && iters_since_deflation % 10 == 3
                && mu.abs() <= 1e-12 * norm_h);
        if trigger_exceptional {
            let s = h_h_m1.abs() + h[(hi - 1) * n + (hi - 2)].abs();
            let mag = if s > 0.0 { s } else { norm_h };
            let phase_idx = (total_iters + iters_since_deflation / 10) % 4;
            let shift_dir = match phase_idx {
                0 => C64::new(0.75, 0.4375),
                1 => C64::new(-0.4375, 0.75),
                2 => C64::new(0.25, -0.875),
                _ => C64::new(-0.75, -0.4375),
            };
            mu = h_h_h.add(shift_dir.scale(mag));
        }

        // Implicit single-shift QR step via Givens bulge chasing on `H[lo..=hi, lo..=hi]`.
        let x0 = h[lo * n + lo].sub(mu);
        let y0 = h[(lo + 1) * n + lo];
        let (c0, s0) = complex_givens(x0, y0);
        apply_givens_left(&mut h, n, lo, lo + 1, lo, c0, s0);
        apply_givens_right(&mut h, n, lo, lo + 1, (lo + 3).min(hi + 1), c0, s0);
        if compute_vectors {
            apply_givens_right(&mut u_mat, n, lo, lo + 1, n, c0, s0);
        }

        for k in (lo + 1)..hi {
            let xk = h[k * n + (k - 1)];
            let yk = h[(k + 1) * n + (k - 1)];
            let (ck, sk) = complex_givens(xk, yk);
            apply_givens_left(&mut h, n, k, k + 1, k - 1, ck, sk);
            h[(k + 1) * n + (k - 1)] = C64::ZERO;
            apply_givens_right(&mut h, n, k, k + 1, (k + 3).min(hi + 1), ck, sk);
            if compute_vectors {
                apply_givens_right(&mut u_mat, n, k, k + 1, n, ck, sk);
            }
        }
    }

    // Zero strict lower triangle for clean Schur matrix T.
    for i in 1..n {
        for j in 0..i {
            h[i * n + j] = C64::ZERO;
        }
    }

    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        w.push(h[i * n + i].scale(scale));
    }

    if !compute_vectors {
        return Ok((w, Vec::new()));
    }

    // Compute right eigenvectors of upper-triangular Schur matrix T (`(T - lambda_j I) y = 0`).
    let norm_t = cnorm2(&h).max(1e-300);
    let smin = (f64::EPSILON * norm_t).max(1e-300);
    let mut v_out = vec![C64::ZERO; n * n];
    let mut y = vec![C64::ZERO; n];
    let mut v_col = vec![C64::ZERO; n];

    for j in 0..n {
        for elem in y.iter_mut().take(j) {
            *elem = C64::ZERO;
        }
        y[j] = C64::ONE;
        let lam = h[j * n + j];

        for i in (0..j).rev() {
            let mut rhs = C64::ZERO;
            for k in (i + 1)..=j {
                rhs = rhs.sub(h[i * n + k].mul(y[k]));
            }
            let diag = h[i * n + i].sub(lam);
            let diag_abs = diag.abs();
            if diag_abs <= smin {
                if rhs.abs() <= 16.0 * smin {
                    y[i] = C64::ZERO;
                } else {
                    let perturbed = if diag_abs == 0.0 {
                        C64::from_re(smin)
                    } else {
                        diag.scale(smin / diag_abs)
                    };
                    y[i] = rhs.div(perturbed);
                }
            } else {
                y[i] = rhs.div(diag);
            }

            // Rescale active tail if growth risks overflow (defective / near-defective blocks).
            let yi_abs = y[i].abs();
            if yi_abs > 1e100 && yi_abs.is_finite() {
                for elem in y.iter_mut().take(j + 1).skip(i) {
                    *elem = elem.div_re(yi_abs);
                }
            }
        }

        let y_norm = cnorm2(&y[..=j]);
        if y_norm > 0.0 && y_norm.is_finite() {
            for elem in y.iter_mut().take(j + 1) {
                *elem = elem.div_re(y_norm);
            }
        }

        // Transform back: v_col = D_bal * U[:, 0..=j] * y[0..=j].
        for r in 0..n {
            let row = r * n;
            let mut acc = C64::ZERO;
            for k in 0..=j {
                acc = acc.add(u_mat[row + k].mul(y[k]));
            }
            v_col[r] = acc.scale(d_bal[r]);
        }

        // Normalize eigenvector to unit 2-norm and canonicalize phase so max entry is real positive.
        let v_norm = cnorm2(&v_col);
        if v_norm > 0.0 && v_norm.is_finite() {
            let mut max_abs = -1.0f64;
            let mut max_val = C64::ONE;
            for elem in &mut v_col {
                *elem = elem.div_re(v_norm);
                let mag = elem.abs();
                if mag > max_abs {
                    max_abs = mag;
                    max_val = *elem;
                }
            }
            let phase_conj = if max_abs > 0.0 {
                max_val.conj().div_re(max_abs)
            } else {
                C64::ONE
            };
            for r in 0..n {
                v_out[r * n + j] = v_col[r].mul(phase_conj);
            }
        } else {
            v_out[j * n + j] = C64::ONE;
        }
    }

    Ok((w, v_out))
}

/// Complex Hermitian positive-definite Cholesky decomposition (`L L^H = A` or `U^H U = A`).
/// Reads ONLY the lower triangle when `upper == false`, or ONLY the upper triangle when `upper == true`.
fn cholesky_complex_single(
    a: &[C64],
    n: usize,
    upper: bool,
    batch_idx: usize,
) -> FireResult<Vec<C64>> {
    let mut out = vec![C64::ZERO; n * n];
    if !upper {
        for j in 0..n {
            let mut sum = 0.0f64;
            for k in 0..j {
                sum += out[j * n + k].abs_sq();
            }
            let a_jj = a[j * n + j];
            let diag = if a_jj.is_finite() {
                a_jj.re - sum
            } else {
                f64::NAN
            };
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "complex_cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {j}, pivot={diag})"
                )));
            }
            let ljj = diag.sqrt();
            out[j * n + j] = C64::from_re(ljj);
            for i in (j + 1)..n {
                let mut s = C64::ZERO;
                for k in 0..j {
                    s = s.add(out[i * n + k].mul(out[j * n + k].conj()));
                }
                out[i * n + j] = a[i * n + j].sub(s).div_re(ljj);
            }
        }
    } else {
        for i in 0..n {
            let mut sum = 0.0f64;
            for k in 0..i {
                sum += out[k * n + i].abs_sq();
            }
            let a_ii = a[i * n + i];
            let diag = if a_ii.is_finite() {
                a_ii.re - sum
            } else {
                f64::NAN
            };
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "complex_cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {i}, pivot={diag})"
                )));
            }
            let uii = diag.sqrt();
            out[i * n + i] = C64::from_re(uii);
            for j in (i + 1)..n {
                let mut s = C64::ZERO;
                for k in 0..i {
                    s = s.add(out[k * n + i].conj().mul(out[k * n + j]));
                }
                out[i * n + j] = a[i * n + j].sub(s).div_re(uii);
            }
        }
    }
    Ok(out)
}

/// Partial-pivoting complex LU factorization (`P @ L @ U = A`, LAPACK `zgetrf` convention).
/// Returns `(lu [m, n], pivots_1based [min(m, n)], swap_count)`.
fn lu_factor_complex_single(a: &[C64], m: usize, n: usize) -> (Vec<C64>, Vec<i32>, usize) {
    let k = m.min(n);
    let mut lu = a.to_vec();
    let mut pivots = vec![0i32; k];
    let mut swaps = 0usize;

    for j in 0..k {
        let mut best_row = j;
        let mut best_is_nan = lu[j * n + j].is_nan();
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..m {
            let elem = lu[i * n + j];
            let cand_is_nan = elem.is_nan();
            let cand = elem.abs();
            if (cand_is_nan && !best_is_nan) || (!best_is_nan && cand > best_abs) {
                best_abs = cand;
                best_is_nan = cand_is_nan;
                best_row = i;
            }
        }
        pivots[j] = (best_row + 1) as i32;
        if best_row != j {
            swaps += 1;
            for c in 0..n {
                lu.swap(j * n + c, best_row * n + c);
            }
        }
        let diag = lu[j * n + j];
        if !diag.is_zero() || diag.is_nan() {
            for i in (j + 1)..m {
                let lij = lu[i * n + j].div(diag);
                lu[i * n + j] = lij;
                for c in (j + 1)..n {
                    let prod = lij.mul(lu[j * n + c]);
                    lu[i * n + c] = lu[i * n + c].sub(prod);
                }
            }
        }
    }

    (lu, pivots, swaps)
}

/// Unpacks `(LU [m, n], pivots_1based [k])` into `(P [m, m], L [m, k], U [k, n])` satisfying
/// `P @ L @ U == A`.
fn lu_unpack_complex_single(
    lu: &[C64],
    pivots: &[i32],
    m: usize,
    n: usize,
) -> (Vec<C64>, Vec<C64>, Vec<C64>) {
    let k = m.min(n);
    let mut perm: Vec<usize> = (0..m).collect();
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 >= 1 {
            let p = (p1 - 1) as usize;
            if p < m && p != j {
                perm.swap(j, p);
            }
        }
    }
    let mut p_mat = vec![C64::ZERO; m * m];
    for (col, &row) in perm.iter().enumerate() {
        p_mat[row * m + col] = C64::ONE;
    }

    let mut l_mat = vec![C64::ZERO; m * k];
    for i in 0..m {
        for j in 0..k {
            if i == j {
                l_mat[i * k + j] = C64::ONE;
            } else if i > j {
                l_mat[i * k + j] = lu[i * n + j];
            }
        }
    }

    let mut u_mat = vec![C64::ZERO; k * n];
    for i in 0..k {
        for j in i..n {
            u_mat[i * n + j] = lu[i * n + j];
        }
    }

    (p_mat, l_mat, u_mat)
}

/// Solves a complex square linear system from packed LU (`lu [n, n]`, 1-based `pivots [n]`):
/// - `left = true,  adjoint = false`: `A X = B` (`B [n, nrhs]`)
/// - `left = true,  adjoint = true`:  `A^H X = B` (`B [n, nrhs]`)
/// - `left = false, adjoint = false`: `X A = B` (`B [m, n]`) <=> `A^H X^H = B^H`
/// - `left = false, adjoint = true`:  `X A^H = B` (`B [m, n]`) <=> `A X^H = B^H`
fn lu_solve_complex_single(
    lu: &[C64],
    pivots: &[i32],
    b: &[C64],
    opts: LuSolveOpts,
    op: &str,
) -> FireResult<Vec<C64>> {
    let LuSolveOpts {
        n,
        b_rows,
        b_cols,
        left,
        adjoint,
        batch_idx,
    } = opts;
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 < 1 || (p1 as usize) > n {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pivot[{j}] = {p1} out of range 1..={n} at batch index {batch_idx}"
            )));
        }
        let diag = lu[j * n + j];
        if diag.is_zero() || !diag.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: singular matrix at batch index {batch_idx} (zero or non-finite pivot at index {j})"
            )));
        }
    }

    if !left {
        // Conjugate-transpose both sides:
        //   X A = B    <=> A^H X^H = B^H
        //   X A^H = B  <=> A   X^H = B^H
        let mut bh = vec![C64::ZERO; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bh[c * b_rows + r] = b[r * n + c].conj();
            }
        }
        let xh = lu_solve_complex_single(
            lu,
            pivots,
            &bh,
            LuSolveOpts {
                n,
                b_rows: n,
                b_cols: b_rows,
                left: true,
                adjoint: !adjoint,
                batch_idx,
            },
            op,
        )?;
        let mut x = vec![C64::ZERO; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                x[r * n + c] = xh[c * b_rows + r].conj();
            }
        }
        return Ok(x);
    }

    let nrhs = b_cols;
    let mut x = b.to_vec();
    if n == 0 || nrhs == 0 {
        return Ok(x);
    }

    if !adjoint {
        // 1. Apply P^T: swap rows j and pivots[j]-1 in forward order.
        for (j, &p1) in pivots.iter().enumerate() {
            let p = (p1 - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        // 2. Forward solve L Y = P^T B (unit lower-triangular).
        for i in 0..n {
            for k in 0..i {
                let lik = lu[i * n + k];
                if !lik.is_zero() {
                    for c in 0..nrhs {
                        let prod = lik.mul(x[k * nrhs + c]);
                        x[i * nrhs + c] = x[i * nrhs + c].sub(prod);
                    }
                }
            }
        }
        // 3. Back solve U X = Y (upper-triangular).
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
    } else {
        // A^H X = U^H L^H P^T X = B.
        // 1. Forward solve U^H Z = B.
        for i in 0..n {
            let diag = lu[i * n + i].conj();
            for c in 0..nrhs {
                let mut sum = x[i * nrhs + c];
                for k in 0..i {
                    sum = sum.sub(lu[k * n + i].conj().mul(x[k * nrhs + c]));
                }
                x[i * nrhs + c] = sum.div(diag);
            }
        }
        // 2. Back solve L^H Y = Z (unit upper-triangular).
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki_c = lu[k * n + i].conj();
                if !lki_c.is_zero() {
                    for c in 0..nrhs {
                        let prod = lki_c.mul(x[k * nrhs + c]);
                        x[i * nrhs + c] = x[i * nrhs + c].sub(prod);
                    }
                }
            }
        }
        // 3. Apply P: swap rows j and pivots[j]-1 in reverse order.
        for j in (0..n).rev() {
            let p = (pivots[j] - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
    }

    Ok(x)
}

/// Complex triangular solve on a single pair `(A [n, n], B [b_rows, b_cols])`.
fn solve_triangular_complex_single(
    a: &[C64],
    b: &[C64],
    opts: TriSolveOpts,
) -> FireResult<Vec<C64>> {
    let TriSolveOpts {
        n,
        b_rows,
        b_cols,
        upper,
        left,
        unitriangular,
        batch_idx,
    } = opts;
    if !unitriangular {
        for i in 0..n {
            let d = a[i * n + i];
            if d.is_zero() || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "complex_solve_triangular: singular triangular matrix at batch index {batch_idx} \
                     (diagonal[{i}] = ({}, {}))",
                    d.re, d.im
                )));
            }
        }
    }

    let mut x = b.to_vec();
    if n == 0 || b_rows == 0 || b_cols == 0 {
        return Ok(x);
    }

    if left {
        let nrhs = b_cols;
        if !upper {
            for i in 0..n {
                let diag = a[i * n + i];
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in 0..i {
                        sum = sum.sub(a[i * n + k].mul(x[k * nrhs + c]));
                    }
                    x[i * nrhs + c] = if unitriangular { sum } else { sum.div(diag) };
                }
            }
        } else {
            for i in (0..n).rev() {
                let diag = a[i * n + i];
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in (i + 1)..n {
                        sum = sum.sub(a[i * n + k].mul(x[k * nrhs + c]));
                    }
                    x[i * nrhs + c] = if unitriangular { sum } else { sum.div(diag) };
                }
            }
        }
    } else {
        let m = b_rows;
        if !upper {
            for r in 0..m {
                for c in (0..n).rev() {
                    let mut sum = x[r * n + c];
                    for k in (c + 1)..n {
                        sum = sum.sub(x[r * n + k].mul(a[k * n + c]));
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum.div(a[c * n + c])
                    };
                }
            }
        } else {
            for r in 0..m {
                for c in 0..n {
                    let mut sum = x[r * n + c];
                    for k in 0..c {
                        sum = sum.sub(x[r * n + k].mul(a[k * n + c]));
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum.div(a[c * n + c])
                    };
                }
            }
        }
    }

    Ok(x)
}

/// Complex Householder QR on a single `m x n` matrix (`Q^H Q = I`, `Q R = A`).
fn qr_complex_single(a: &[C64], m: usize, n: usize, mode: QrMode) -> (Vec<C64>, Vec<C64>) {
    let k = m.min(n);
    let r_rows = match mode {
        QrMode::Complete => m,
        QrMode::Reduced | QrMode::R => k,
    };
    let q_cols = match mode {
        QrMode::Complete => m,
        QrMode::Reduced => k,
        QrMode::R => 0,
    };

    let mut work = a.to_vec();
    let mut reflectors: Vec<Option<Vec<C64>>> = Vec::with_capacity(k);
    let mut col_buf = Vec::with_capacity(m);

    for j in 0..k {
        col_buf.clear();
        for i in j..m {
            col_buf.push(work[i * n + j]);
        }
        let refl = householder_unit_reflector(&col_buf);
        if let Some((u, alpha)) = refl {
            let len = m - j;
            work[j * n + j] = alpha;
            for i in (j + 1)..m {
                work[i * n + j] = C64::ZERO;
            }
            for col in (j + 1)..n {
                let mut dot = C64::ZERO;
                for (r, &ur) in u.iter().enumerate().take(len) {
                    dot = dot.add(ur.conj().mul(work[(j + r) * n + col]));
                }
                let factor = dot.scale(2.0);
                for (r, &ur) in u.iter().enumerate().take(len) {
                    let idx = (j + r) * n + col;
                    work[idx] = work[idx].sub(ur.mul(factor));
                }
            }
            reflectors.push(Some(u));
        } else {
            reflectors.push(None);
        }
    }

    let mut r_mat = vec![C64::ZERO; r_rows * n];
    for i in 0..r_rows {
        for j in i..n {
            r_mat[i * n + j] = work[i * n + j];
        }
    }

    let mut q_mat = if mode == QrMode::R {
        Vec::new()
    } else {
        let mut q = vec![C64::ZERO; m * q_cols];
        for i in 0..m.min(q_cols) {
            q[i * q_cols + i] = C64::ONE;
        }

        // Q = P_0 P_1 ... P_{k-1} with P_j = P_j^H = I - 2 u_j u_j^H.
        for j in (0..k).rev() {
            let Some(ref u) = reflectors[j] else {
                continue;
            };
            let len = m - j;
            for col in j..q_cols {
                let mut dot = C64::ZERO;
                for (r, &ur) in u.iter().enumerate().take(len) {
                    dot = dot.add(ur.conj().mul(q[(j + r) * q_cols + col]));
                }
                let factor = dot.scale(2.0);
                for (r, &ur) in u.iter().enumerate().take(len) {
                    let idx = (j + r) * q_cols + col;
                    q[idx] = q[idx].sub(ur.mul(factor));
                }
            }
        }
        q
    };

    // Enforce PyTorch/LAPACK real diagonal gauge (`Im(R_ii) == 0.0`, `Re(R_ii) >= 0.0`)
    // via unitary diagonal phase scaling `Q <- Q D`, `R <- D^H R` (`|d_i| == 1`).
    for i in 0..k {
        let diag = r_mat[i * n + i];
        let mag = diag.abs();
        if mag > 0.0 && mag.is_finite() && (diag.im != 0.0 || diag.re < 0.0) {
            let d = diag.div_re(mag);
            let d_conj = d.conj();
            r_mat[i * n + i] = C64::from_re(mag);
            for j in (i + 1)..n {
                r_mat[i * n + j] = r_mat[i * n + j].mul(d_conj);
            }
            if q_cols > 0 {
                for row in 0..m {
                    q_mat[row * q_cols + i] = q_mat[row * q_cols + i].mul(d);
                }
            }
        } else if diag.im == 0.0 && diag.re.is_finite() {
            r_mat[i * n + i].im = 0.0;
        }
    }

    (q_mat, r_mat)
}

/// Complex cyclic Jacobi Hermitian eigendecomposition reading ONLY the lower (`uplo_upper == false`)
/// or upper (`uplo_upper == true`) triangle of `a [n, n]`.
/// Returns ascending real eigenvalues `w [n]` and unitary eigenvectors `v [n, n]` (`A V = V diag(W)`).
fn eigh_complex_single(a: &[C64], n: usize, uplo_upper: bool) -> (Vec<f64>, Vec<C64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let d = a[0];
        if !d.is_finite() {
            return (vec![f64::NAN], vec![C64::NAN]);
        }
        return (vec![d.re], vec![C64::ONE]);
    }

    // Build explicit Hermitian matrix from ONLY the requested triangle; diagonal is real.
    let mut h = vec![C64::ZERO; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let diag = a[i * n + i];
        if !diag.is_finite() {
            return (vec![f64::NAN; n], vec![C64::NAN; n * n]);
        }
        h[i * n + i] = C64::from_re(diag.re);
        max_abs = max_abs.max(diag.re.abs());
        for j in (i + 1)..n {
            let val = if uplo_upper {
                a[i * n + j]
            } else {
                a[j * n + i].conj()
            };
            if !val.is_finite() {
                return (vec![f64::NAN; n], vec![C64::NAN; n * n]);
            }
            h[i * n + j] = val;
            h[j * n + i] = val.conj();
            max_abs = max_abs.max(val.abs());
        }
    }

    if max_abs == 0.0 {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        return (vec![0.0; n], eye);
    }

    for z in &mut h {
        *z = z.div_re(max_abs);
    }

    let mut v = vec![C64::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    const MAX_SWEEPS: usize = 100;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = h[p * n + q];
                let mag = apq.abs();
                let app = h[p * n + p].re;
                let aqq = h[q * n + q].re;
                let thresh = TOL * (app.abs() + aqq.abs()).max(1e-300);
                if mag <= thresh {
                    continue;
                }
                rotated = true;
                let phase = apq.div_re(mag);
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let s1 = phase.scale(sn);
                let s1_c = s1.conj();

                h[p * n + p] = C64::from_re(app - t * mag);
                h[q * n + q] = C64::from_re(aqq + t * mag);
                h[p * n + q] = C64::ZERO;
                h[q * n + p] = C64::ZERO;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let srp = h[r * n + p];
                    let srq = h[r * n + q];
                    let new_rp = srp.scale(c).sub(srq.mul(s1_c));
                    let new_rq = srp.mul(s1).add(srq.scale(c));
                    h[r * n + p] = new_rp;
                    h[p * n + r] = new_rp.conj();
                    h[r * n + q] = new_rq;
                    h[q * n + r] = new_rq.conj();
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp.scale(c).sub(vrq.mul(s1_c));
                    v[r * n + q] = vrp.mul(s1).add(vrq.scale(c));
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&ai, &bi| h[ai * n + ai].re.total_cmp(&h[bi * n + bi].re));

    let mut w = vec![0.0f64; n];
    let mut v_sorted = vec![C64::ZERO; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        w[new_col] = h[old_col * n + old_col].re * max_abs;
        let mut max_c = -1.0f64;
        let mut max_val = C64::ONE;
        for r in 0..n {
            let val = v[r * n + old_col];
            let ab = val.abs();
            if ab > max_c {
                max_c = ab;
                max_val = val;
            }
        }
        let phase_conj = if max_c > 0.0 {
            max_val.conj().div_re(max_c)
        } else {
            C64::ONE
        };
        for r in 0..n {
            v_sorted[r * n + new_col] = v[r * n + old_col].mul(phase_conj);
        }
    }

    (w, v_sorted)
}

/// One-sided complex Hestenes-Jacobi SVD on a square `n x n` complex matrix `mat`.
/// Returns `(U [n, n], S [n] real descending >= 0, Vh [n, n])` satisfying `U @ diag(S) @ Vh == mat`.
fn svd_square_complex_jacobi(mat: &[C64], n: usize) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let z = mat[0];
        if !z.is_finite() {
            return (vec![C64::NAN], vec![f64::NAN], vec![C64::NAN]);
        }
        let r = z.abs();
        if r == 0.0 {
            return (vec![C64::ONE], vec![0.0], vec![C64::ONE]);
        }
        return (vec![C64::ONE], vec![r], vec![z.div_re(r)]);
    }

    let mut max_abs = 0.0f64;
    for &z in mat {
        if !z.is_finite() {
            return (
                vec![C64::NAN; n * n],
                vec![f64::NAN; n],
                vec![C64::NAN; n * n],
            );
        }
        let mag = z.abs();
        if mag > max_abs {
            max_abs = mag;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![C64::ZERO; n * n];
        for i in 0..n {
            eye[i * n + i] = C64::ONE;
        }
        return (eye.clone(), vec![0.0f64; n], eye);
    }

    let mut b: Vec<C64> = mat.iter().map(|&z| z.div_re(max_abs)).collect();
    let mut v = vec![C64::ZERO; n * n];
    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    const MAX_SWEEPS: usize = 64;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = C64::ZERO;
                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    alpha += bp.abs_sq();
                    beta += bq.abs_sq();
                    gamma = gamma.add(bp.conj().mul(bq));
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                let mag = gamma.abs();
                let thresh = TOL * alpha.sqrt() * beta.sqrt();
                if mag <= thresh {
                    continue;
                }
                rotated = true;
                let phase = gamma.div_re(mag);
                let zeta = (beta - alpha) / (2.0 * mag);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let s1 = phase.scale(sn);
                let s1_c = s1.conj();

                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = bp.scale(c).sub(bq.mul(s1_c));
                    b[i * n + q] = bp.mul(s1).add(bq.scale(c));
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = vp.scale(c).sub(vq.mul(s1_c));
                    v[i * n + q] = vp.mul(s1).add(vq.scale(c));
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let mut norms = vec![0.0f64; n];
    let mut col_buf = vec![C64::ZERO; n];
    for j in 0..n {
        for i in 0..n {
            col_buf[i] = b[i * n + j];
        }
        norms[j] = cnorm2(&col_buf);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&ai, &bi| norms[bi].total_cmp(&norms[ai]));

    let mut s_vals = vec![0.0f64; n];
    let mut u_mat = vec![C64::ZERO; n * n];
    let mut vh_mat = vec![C64::ZERO; n * n];

    for (new_col, &old_col) in order.iter().enumerate() {
        s_vals[new_col] = norms[old_col] * max_abs;
        // Row `new_col` of Vh is `conj(col old_col of V)`.
        for i in 0..n {
            vh_mat[new_col * n + i] = v[i * n + old_col].conj();
        }
    }

    // Build orthonormal U columns via two-pass complex Modified Gram-Schmidt with nullspace completion.
    let mut candidate = vec![C64::ZERO; n];
    let mut best_vec = vec![C64::ZERO; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        let mut accepted = false;
        if sig > 0.0 {
            for i in 0..n {
                candidate[i] = b[i * n + old_col].div_re(sig);
            }
            for _pass in 0..2 {
                for prev in 0..new_col {
                    let mut dot = C64::ZERO;
                    for i in 0..n {
                        dot = dot.add(u_mat[i * n + prev].conj().mul(candidate[i]));
                    }
                    for i in 0..n {
                        candidate[i] = candidate[i].sub(dot.mul(u_mat[i * n + prev]));
                    }
                }
            }
            let rn = cnorm2(&candidate);
            if rn > 0.5 {
                for i in 0..n {
                    u_mat[i * n + new_col] = candidate[i].div_re(rn);
                }
                accepted = true;
            }
        }
        if !accepted {
            let mut best_norm = -1.0f64;
            for basis in 0..n {
                candidate.fill(C64::ZERO);
                candidate[basis] = C64::ONE;
                for _pass in 0..2 {
                    for prev in 0..new_col {
                        let mut dot = C64::ZERO;
                        for i in 0..n {
                            dot = dot.add(u_mat[i * n + prev].conj().mul(candidate[i]));
                        }
                        for i in 0..n {
                            candidate[i] = candidate[i].sub(dot.mul(u_mat[i * n + prev]));
                        }
                    }
                }
                let rn = cnorm2(&candidate);
                if rn > best_norm {
                    best_norm = rn;
                    best_vec.copy_from_slice(&candidate);
                }
            }
            if best_norm > 0.0 {
                for i in 0..n {
                    u_mat[i * n + new_col] = best_vec[i].div_re(best_norm);
                }
            } else {
                u_mat[new_col * n + new_col] = C64::ONE;
            }
        }
    }

    (u_mat, s_vals, vh_mat)
}

/// Canonicalizes complex SVD phases so the largest-magnitude element of each column of `U` (and
/// remaining rows of `Vh`) is real positive, while keeping `U @ diag(S) @ Vh == A` exact.
fn canonicalize_complex_svd_phases(
    u: &mut [C64],
    m: usize,
    u_cols: usize,
    vh: &mut [C64],
    vh_rows: usize,
    n: usize,
    k: usize,
) {
    for j in 0..k {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase = max_val.div_re(max_abs);
            let phase_c = phase.conj();
            for i in 0..m {
                u[i * u_cols + j] = u[i * u_cols + j].mul(phase_c);
            }
            for col in 0..n {
                vh[j * n + col] = vh[j * n + col].mul(phase);
            }
        }
    }
    for j in k..u_cols {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase_c = max_val.conj().div_re(max_abs);
            for i in 0..m {
                u[i * u_cols + j] = u[i * u_cols + j].mul(phase_c);
            }
        }
    }
    for j in k..vh_rows {
        let mut max_abs = -1.0f64;
        let mut max_val = C64::ONE;
        for col in 0..n {
            let val = vh[j * n + col];
            let mag = val.abs();
            if mag > max_abs {
                max_abs = mag;
                max_val = val;
            }
        }
        if max_abs > 0.0 {
            let phase_c = max_val.conj().div_re(max_abs);
            for col in 0..n {
                vh[j * n + col] = vh[j * n + col].mul(phase_c);
            }
        }
    }
}

/// Complex SVD on a tall or square `m x n` matrix (`m >= n`).
fn svd_complex_tall_single(
    a: &[C64],
    m: usize,
    n: usize,
    full_matrices: bool,
) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    let u_cols = if full_matrices { m } else { n };
    if n == 0 {
        let mut u = Vec::new();
        if full_matrices {
            u = vec![C64::ZERO; m * m];
            for i in 0..m {
                u[i * m + i] = C64::ONE;
            }
        }
        return (u, Vec::new(), Vec::new());
    }

    if m == n {
        let (mut u, s, mut vh) = svd_square_complex_jacobi(a, n);
        canonicalize_complex_svd_phases(&mut u, m, n, &mut vh, n, n, n);
        return (u, s, vh);
    }

    // Complex QR pre-reduction: A = Q @ [R_sq; 0] with R_sq [n, n].
    let qr_mode = if full_matrices {
        QrMode::Complete
    } else {
        QrMode::Reduced
    };
    let (q, r) = qr_complex_single(a, m, n, qr_mode);
    let r_sq = &r[..n * n];
    let (u_r, s, mut vh) = svd_square_complex_jacobi(r_sq, n);

    let mut u = vec![C64::ZERO; m * u_cols];
    for i in 0..m {
        for col in 0..n {
            let mut sum = C64::ZERO;
            for l in 0..n {
                sum = sum.add(q[i * u_cols + l].mul(u_r[l * n + col]));
            }
            u[i * u_cols + col] = sum;
        }
        if full_matrices {
            for col in n..m {
                u[i * u_cols + col] = q[i * u_cols + col];
            }
        }
    }
    canonicalize_complex_svd_phases(&mut u, m, u_cols, &mut vh, n, n, n);
    (u, s, vh)
}

/// General single-matrix complex SVD handling both `m >= n` and `m < n`.
fn svd_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
    full_matrices: bool,
) -> (Vec<C64>, Vec<f64>, Vec<C64>) {
    if m >= n {
        return svd_complex_tall_single(a, m, n, full_matrices);
    }
    // Wide matrix (`m < n`): compute SVD of `A^H` (`n x m`), then conjugate-transpose factors back.
    // A^H = U_h diag(S) Vh_h  =>  A = Vh_h^H diag(S) U_h^H.
    let mut ah = vec![C64::ZERO; n * m];
    for i in 0..m {
        for j in 0..n {
            ah[j * m + i] = a[i * n + j].conj();
        }
    }
    let (u_h, s, vh_h) = svd_complex_tall_single(&ah, n, m, full_matrices);
    let vh_rows = if full_matrices { n } else { m };
    let mut u = vec![C64::ZERO; m * m];
    for i in 0..m {
        for j in 0..m {
            u[i * m + j] = vh_h[j * m + i].conj();
        }
    }
    let mut vh = vec![C64::ZERO; vh_rows * n];
    for i in 0..vh_rows {
        for j in 0..n {
            vh[i * n + j] = u_h[j * vh_rows + i].conj();
        }
    }
    canonicalize_complex_svd_phases(&mut u, m, m, &mut vh, vh_rows, n, m);
    (u, s, vh)
}

// ---------------------------------------------------------------------------
// 1. Complex Batched Broadcasted Matmul
// ---------------------------------------------------------------------------

struct ComplexMatmulPlan {
    out_shape: Shape,
    batch_shape: Shape,
    a_batch_shape: Shape,
    b_batch_shape: Shape,
    m: usize,
    k: usize,
    n: usize,
}

fn build_complex_matmul_plan(a: &Shape, b: &Shape) -> FireResult<ComplexMatmulPlan> {
    if a.rank() == 0 || b.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_matmul: requires at least 1D tensors, got {a} and {b}"
        )));
    }
    let a_was_1d = a.rank() == 1;
    let b_was_1d = b.rank() == 1;
    let a_dims = a.dims();
    let b_dims = b.dims();

    let (a_batch, m, k_a) = if a_was_1d {
        (&[] as &[usize], 1usize, a_dims[0])
    } else {
        (
            &a_dims[..a.rank() - 2],
            a_dims[a.rank() - 2],
            a_dims[a.rank() - 1],
        )
    };
    let (b_batch, k_b, n) = if b_was_1d {
        (&[] as &[usize], b_dims[0], 1usize)
    } else {
        (
            &b_dims[..b.rank() - 2],
            b_dims[b.rank() - 2],
            b_dims[b.rank() - 1],
        )
    };

    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "complex_matmul: inner dimension mismatch: {a} vs {b} ({k_a} != {k_b})"
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

    let mut out_dims = Vec::with_capacity(batch_shape.rank() + 2);
    out_dims.extend_from_slice(batch_shape.dims());
    if !a_was_1d {
        out_dims.push(m);
    }
    if !b_was_1d {
        out_dims.push(n);
    }
    let out_shape = Shape::try_new(&out_dims)?;

    Ok(ComplexMatmulPlan {
        out_shape,
        batch_shape,
        a_batch_shape,
        b_batch_shape,
        m,
        k: k_a,
        n,
    })
}

/// Dispatches 1D/2D/N-D batched broadcasted complex matrix multiplication matching `torch.matmul`
/// shape rules for `Complex64` and `Complex128` across CPU, iGPU host-fallback, and Meta devices.
pub fn run_complex_matmul(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "complex_matmul")?;
    ensure_complex_dtype(a.dtype, "complex_matmul")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_matmul: LHS dtype {} does not match RHS dtype {}",
            a.dtype, b.dtype
        )));
    }
    let plan = build_complex_matmul_plan(a.shape, b.shape)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            plan.out_shape.clone(),
            meta::empty_output(&plan.out_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let out_numel = plan.out_shape.checked_numel()?;
    let batch_total = plan.batch_shape.checked_numel()?;
    if batch_total == 0 || plan.m == 0 || plan.n == 0 || plan.k == 0 {
        let zeros = vec![C64::ZERO; out_numel];
        let out_buf = encode_c64_to_device(dev, a.dtype, &zeros, "complex_matmul")?;
        record_device_op(dev);
        return Ok((plan.out_shape, out_buf));
    }

    let a_vals = read_any_view_c64(a, "complex_matmul")?;
    let b_vals = read_any_view_c64(b, "complex_matmul")?;

    let a_bstrides =
        Strides::contiguous(&plan.a_batch_shape).expand(&plan.a_batch_shape, &plan.batch_shape)?;
    let b_bstrides =
        Strides::contiguous(&plan.b_batch_shape).expand(&plan.b_batch_shape, &plan.batch_shape)?;

    let m = plan.m;
    let k = plan.k;
    let n = plan.n;
    let a_mat_size = m.checked_mul(k).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: LHS matrix size overflow".into())
    })?;
    let b_mat_size = k.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: RHS matrix size overflow".into())
    })?;
    let c_mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_matmul: output matrix size overflow".into())
    })?;

    let mut out_all = vec![C64::ZERO; out_numel];
    for bi in 0..batch_total {
        let ia = a_bstrides.offset_for_flat(&plan.batch_shape, 0, bi);
        let ib = b_bstrides.offset_for_flat(&plan.batch_shape, 0, bi);
        let a_slice = &a_vals[ia * a_mat_size..(ia + 1) * a_mat_size];
        let b_slice = &b_vals[ib * b_mat_size..(ib + 1) * b_mat_size];
        let c_slice = &mut out_all[bi * c_mat_size..(bi + 1) * c_mat_size];

        for i in 0..m {
            let a_row = i * k;
            let c_row = i * n;
            for p in 0..k {
                let aip = a_slice[a_row + p];
                let b_row = p * n;
                for j in 0..n {
                    c_slice[c_row + j] = c_slice[c_row + j].add(aip.mul(b_slice[b_row + j]));
                }
            }
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_matmul")?;
    record_device_op(dev);
    Ok((plan.out_shape, out_buf))
}

// ---------------------------------------------------------------------------
// 2. General Non-Symmetric Eigenvalue Decomposition (`eig` / `eigvals`)
// ---------------------------------------------------------------------------

/// Dispatches general batched non-symmetric eigendecomposition (`eig` when `compute_vectors == true`,
/// `eigvals` when `compute_vectors == false`).
///
/// Accepts both real (`F32`, `F64`) and complex (`Complex64`, `Complex128`) square matrices
/// `[..., N, N]`. Outputs always have dtype `Complex64` (for `F32`/`Complex64`) or `Complex128`
/// (for `F64`/`Complex128`), with eigenvalues shape `[..., N]` and optional eigenvectors `[..., N, N]`.
pub fn run_eig(
    a: TensorView<'_>,
    compute_vectors: bool,
) -> FireResult<(StorageBuffer, Option<StorageBuffer>)> {
    let op = if compute_vectors { "eig" } else { "eigvals" };
    let out_dtype = eig_output_dtype(a.dtype, op)?;
    let (batch, n) = require_square_shape(a.shape, op)?;

    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        let w_buf = meta::empty_output(&w_shape, out_dtype);
        let v_buf = compute_vectors.then(|| meta::empty_output(&v_shape, out_dtype));
        return Ok((w_buf, v_buf));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, op)?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: matrix size overflow")))?;
    let a_vals = read_any_view_c64(a, op)?;
    let mut w_all = vec![C64::ZERO; w_shape.checked_numel()?];
    let mut v_all = if compute_vectors {
        vec![C64::ZERO; v_shape.checked_numel()?]
    } else {
        Vec::new()
    };

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (wb, vb) = eig_single(a_slice, n, compute_vectors)?;
        if n > 0 {
            w_all[b * n..(b + 1) * n].copy_from_slice(&wb);
        }
        if compute_vectors && mat_size > 0 {
            v_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&vb);
        }
    }

    let w_buf = encode_c64_to_device(dev, out_dtype, &w_all, op)?;
    let v_buf = if compute_vectors {
        Some(encode_c64_to_device(dev, out_dtype, &v_all, op)?)
    } else {
        None
    };
    record_device_op(dev);
    Ok((w_buf, v_buf))
}

// ---------------------------------------------------------------------------
// 3. Complex Linear Algebra Decompositions & Solvers
// ---------------------------------------------------------------------------

/// Dispatches batched Hermitian positive-definite Cholesky decomposition (`L L^H = A` or
/// `U^H U = A`) for `Complex64`/`Complex128`, rejecting non-PD matrices with `InvalidArgument`.
pub fn run_complex_cholesky(a: TensorView<'_>, upper: bool) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_cholesky")?;
    let (batch, n) = require_square_shape(a.shape, "complex_cholesky")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_cholesky")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_cholesky: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_cholesky")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let fac = cholesky_complex_single(a_slice, n, upper, b)?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&fac);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_cholesky")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex partial-pivoting LU factorization returning `(LU, pivots_1based_i32)`.
pub fn run_complex_lu_factor(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_lu_factor")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_lu_factor")?;
    let k = m.min(n);
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(batch, &[k])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&lu_shape, a.dtype),
            meta::empty_output(&piv_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_lu_factor")?;
    let mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_factor: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_lu_factor")?;
    let mut lu_all = vec![C64::ZERO; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, m, n);
        if mat_size > 0 {
            lu_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lu);
        }
        if k > 0 {
            piv_all[b * k..(b + 1) * k].copy_from_slice(&piv);
        }
    }

    let lu_buf = encode_c64_to_device(dev, a.dtype, &lu_all, "complex_lu_factor")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "complex_lu_factor")?;
    record_device_op(dev);
    Ok((lu_buf, piv_buf))
}

/// Dispatches batched unpacked complex LU factorization returning `(P, L, U)` in the input
/// complex dtype, satisfying `P @ L @ U == A`.
pub fn run_complex_lu(
    a: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_lu")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_lu")?;
    let k = m.min(n);

    let p_shape = shape_with_tail(batch, &[m, m])?;
    let l_shape = shape_with_tail(batch, &[m, k])?;
    let u_shape = shape_with_tail(batch, &[k, n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&p_shape, a.dtype),
            meta::empty_output(&l_shape, a.dtype),
            meta::empty_output(&u_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_lu")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: matrix size overflow".into()))?;
    let p_mat_size = m
        .checked_mul(m)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: P matrix size overflow".into()))?;
    let l_mat_size = m
        .checked_mul(k)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: L matrix size overflow".into()))?;
    let u_mat_size = k
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_lu: U matrix size overflow".into()))?;

    let a_vals = read_any_view_c64(a, "complex_lu")?;
    let mut p_all = vec![C64::ZERO; p_shape.checked_numel()?];
    let mut l_all = vec![C64::ZERO; l_shape.checked_numel()?];
    let mut u_all = vec![C64::ZERO; u_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, m, n);
        let (pb, lb, ub) = lu_unpack_complex_single(&lu, &piv, m, n);
        if p_mat_size > 0 {
            p_all[b * p_mat_size..(b + 1) * p_mat_size].copy_from_slice(&pb);
        }
        if l_mat_size > 0 {
            l_all[b * l_mat_size..(b + 1) * l_mat_size].copy_from_slice(&lb);
        }
        if u_mat_size > 0 {
            u_all[b * u_mat_size..(b + 1) * u_mat_size].copy_from_slice(&ub);
        }
    }

    let p_buf = encode_c64_to_device(dev, a.dtype, &p_all, "complex_lu")?;
    let l_buf = encode_c64_to_device(dev, a.dtype, &l_all, "complex_lu")?;
    let u_buf = encode_c64_to_device(dev, a.dtype, &u_all, "complex_lu")?;
    record_device_op(dev);
    Ok((p_buf, l_buf, u_buf))
}

/// Dispatches batched complex `lu_solve(LU, pivots, B, left, adjoint)` with batch broadcasting.
/// When `adjoint == true`, solves with the conjugate transpose `A^H`.
pub fn run_complex_lu_solve(
    lu: TensorView<'_>,
    pivots: TensorView<'_>,
    b: TensorView<'_>,
    left: bool,
    adjoint: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(lu.device(), pivots.device(), "complex_lu_solve")?;
    ensure_same_device(lu.device(), b.device(), "complex_lu_solve")?;
    ensure_complex_dtype(lu.dtype, "complex_lu_solve")?;
    if lu.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lu_solve: LU dtype {} does not match B dtype {}",
            lu.dtype, b.dtype
        )));
    }
    if pivots.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lu_solve: pivots must have dtype I32, got {}",
            pivots.dtype
        )));
    }

    let (lu_batch, n) = require_square_shape(lu.shape, "complex_lu_solve")?;
    let expected_piv = shape_with_tail(lu_batch, &[n])?;
    if pivots.shape != &expected_piv {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve: expected pivots shape {expected_piv}, got {}",
            pivots.shape
        )));
    }
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "complex_lu_solve")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve(left=true): A has size {n}x{n}, but B has shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lu_solve(left=false): A has size {n}x{n}, but B has shape {}",
            b.shape
        )));
    }

    let lu_batch_shape = Shape::new(lu_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&lu_batch_shape, &b_batch_shape)?;
    let out_shape = shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?;

    let dev = lu.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, lu.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let lu_st = Strides::contiguous(&lu_batch_shape).expand(&lu_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;
    let lu_mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_solve: LU matrix size overflow".into())
    })?;
    let b_mat_size = b_rows.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lu_solve: B matrix size overflow".into())
    })?;

    let lu_vals = read_any_view_c64(lu, "complex_lu_solve")?;
    let piv_vals = read_any_view_i32(pivots, "complex_lu_solve")?;
    let b_vals = read_any_view_c64(b, "complex_lu_solve")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_lu = lu_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_vals[idx_lu * lu_mat_size..(idx_lu + 1) * lu_mat_size];
        let piv_slice = &piv_vals[idx_lu * n..(idx_lu + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_complex_single(
            lu_slice,
            piv_slice,
            b_slice,
            LuSolveOpts {
                n,
                b_rows,
                b_cols,
                left,
                adjoint,
                batch_idx: bi,
            },
            "complex_lu_solve",
        )?;
        if b_mat_size > 0 {
            out_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let out_buf = encode_c64_to_device(dev, lu.dtype, &out_all, "complex_lu_solve")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex linear solve (`A X = B` when `left == true`, `X A = B` when
/// `left == false`), supporting both vector (`[..., N]`) and matrix (`[..., N, K]` / `[..., M, N]`)
/// right-hand sides with batch broadcasting.
pub fn run_complex_solve(
    a: TensorView<'_>,
    b: TensorView<'_>,
    left: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_solve")?;
    ensure_complex_dtype(a.dtype, "complex_solve")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_solve: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "complex_solve")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        let vec_len = dims[r - 1];
        if left {
            (&dims[..r - 1], vec_len, 1usize)
        } else {
            (&dims[..r - 1], 1usize, vec_len)
        }
    } else {
        require_matrix_shape(b.shape, "complex_solve")?
    };
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve(left=true): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve(left=false): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;
    let x_shape = if vec_rhs {
        shape_with_tail(out_batch_shape.dims(), &[n])?
    } else {
        shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&x_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: matrix size overflow".into()))?;
    let b_mat_size = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: RHS size overflow".into()))?;

    let a_vals = read_any_view_c64(a, "complex_solve")?;
    let b_vals = read_any_view_c64(b, "complex_solve")?;

    let mut lu_all = vec![C64::ZERO; a.shape.checked_numel()?];
    let piv_numel = a_batch_count
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_solve: pivot size overflow".into()))?;
    let mut piv_all = vec![0i32; piv_numel];

    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        for j in 0..n {
            let d = lu[j * n + j];
            if d.is_zero() || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "complex_solve: singular matrix at batch index {ai} (pivot[{j}] = ({}, {}))",
                    d.re, d.im
                )));
            }
        }
        if a_mat_size > 0 {
            lu_all[ai * a_mat_size..(ai + 1) * a_mat_size].copy_from_slice(&lu);
        }
        if n > 0 {
            piv_all[ai * n..(ai + 1) * n].copy_from_slice(&piv);
        }
    }

    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;
    let mut x_all = vec![C64::ZERO; x_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_all[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let piv_slice = &piv_all[idx_a * n..(idx_a + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_complex_single(
            lu_slice,
            piv_slice,
            b_slice,
            LuSolveOpts {
                n,
                b_rows,
                b_cols,
                left,
                adjoint: false,
                batch_idx: bi,
            },
            "complex_solve",
        )?;
        if b_mat_size > 0 {
            x_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let x_buf = encode_c64_to_device(dev, a.dtype, &x_all, "complex_solve")?;
    record_device_op(dev);
    Ok(x_buf)
}

/// Dispatches batched complex triangular solve (`A X = B` or `X A = B`) with batch broadcasting.
pub fn run_complex_solve_triangular(
    a: TensorView<'_>,
    b: TensorView<'_>,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_solve_triangular")?;
    ensure_complex_dtype(a.dtype, "complex_solve_triangular")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_solve_triangular: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "complex_solve_triangular")?;
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "complex_solve_triangular")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve_triangular(left=true): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "complex_solve_triangular(left=false): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;
    let out_shape = shape_with_tail(out_batch_shape.dims(), &[b_rows, b_cols])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_solve_triangular: matrix size overflow".into())
    })?;
    let b_mat_size = b_rows.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_solve_triangular: RHS size overflow".into())
    })?;
    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;

    let a_vals = read_any_view_c64(a, "complex_solve_triangular")?;
    let b_vals = read_any_view_c64(b, "complex_solve_triangular")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = solve_triangular_complex_single(
            a_slice,
            b_slice,
            TriSolveOpts {
                n,
                b_rows,
                b_cols,
                upper,
                left,
                unitriangular,
                batch_idx: bi,
            },
        )?;
        if b_mat_size > 0 {
            out_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_solve_triangular")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex matrix inverse rejecting singular matrices with `InvalidArgument`.
pub fn run_complex_inv(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_inv")?;
    let (batch, n) = require_square_shape(a.shape, "complex_inv")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&out_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_inv")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_inv: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_inv")?;
    let mut out_all = vec![C64::ZERO; out_shape.checked_numel()?];

    let mut eye = vec![C64::ZERO; mat_size];
    for i in 0..n {
        eye[i * n + i] = C64::ONE;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        let inv_b = lu_solve_complex_single(
            &lu,
            &piv,
            &eye,
            LuSolveOpts {
                n,
                b_rows: n,
                b_cols: n,
                left: true,
                adjoint: false,
                batch_idx: b,
            },
            "complex_inv",
        )?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
        }
    }

    let out_buf = encode_c64_to_device(dev, a.dtype, &out_all, "complex_inv")?;
    record_device_op(dev);
    Ok(out_buf)
}

/// Dispatches batched complex matrix inverse without erroring on singular slices, returning
/// `(inv [Complex], info [I32])` where singular slices have `info > 0`.
pub fn run_complex_inv_ex(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_inv_ex")?;
    let (batch, n) = require_square_shape(a.shape, "complex_inv_ex")?;
    let inv_shape = a.shape.clone();
    let info_shape = Shape::try_new(batch)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&inv_shape, a.dtype),
            meta::empty_output(&info_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_inv_ex")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_inv_ex: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_inv_ex")?;
    let mut inv_all = vec![C64::ZERO; inv_shape.checked_numel()?];
    let mut info_all = vec![0i32; info_shape.checked_numel()?];

    let mut eye = vec![C64::ZERO; mat_size];
    for i in 0..n {
        eye[i * n + i] = C64::ONE;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            info_all[b] = 0;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::NAN);
            }
            continue;
        }
        let (lu, piv, _) = lu_factor_complex_single(a_slice, n, n);
        let mut singular_idx = 0i32;
        let mut has_nan_pivot = false;
        for j in 0..n {
            let d = lu[j * n + j];
            if d.is_nan() {
                has_nan_pivot = true;
                break;
            }
            if singular_idx == 0 && (d.is_zero() || !d.is_finite()) {
                singular_idx = (j + 1) as i32;
            }
        }
        if has_nan_pivot {
            info_all[b] = 0;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::NAN);
            }
            continue;
        }
        info_all[b] = singular_idx;
        if singular_idx == 0 {
            let inv_b = lu_solve_complex_single(
                &lu,
                &piv,
                &eye,
                LuSolveOpts {
                    n,
                    b_rows: n,
                    b_cols: n,
                    left: true,
                    adjoint: false,
                    batch_idx: b,
                },
                "complex_inv_ex",
            )?;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
            }
        } else if mat_size > 0 {
            inv_all[b * mat_size..(b + 1) * mat_size].fill(C64::new(f64::INFINITY, 0.0));
        }
    }

    let inv_buf = encode_c64_to_device(dev, a.dtype, &inv_all, "complex_inv_ex")?;
    let info_buf = encode_i32_to_device(dev, &info_all, "complex_inv_ex")?;
    record_device_op(dev);
    Ok((inv_buf, info_buf))
}

/// Dispatches batched LU-based complex determinant returning buffer of shape `batch` in `a.dtype`.
pub fn run_complex_det(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_complex_dtype(a.dtype, "complex_det")?;
    let (batch, n) = require_square_shape(a.shape, "complex_det")?;
    let det_shape = Shape::try_new(batch)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(meta::empty_output(&det_shape, a.dtype));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_det")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_det: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_det")?;
    let mut det_all = vec![C64::ONE; det_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            det_all[b] = C64::NAN;
            continue;
        }
        let (lu, _, swaps) = lu_factor_complex_single(a_slice, n, n);
        let mut prod = if swaps.is_multiple_of(2) {
            C64::ONE
        } else {
            C64::from_re(-1.0)
        };
        for i in 0..n {
            prod = prod.mul(lu[i * n + i]);
        }
        det_all[b] = prod;
    }

    let det_buf = encode_c64_to_device(dev, a.dtype, &det_all, "complex_det")?;
    record_device_op(dev);
    Ok(det_buf)
}

/// Dispatches batched complex `slogdet` returning `(sign [Complex], logabsdet [REAL F32/F64])`.
/// For non-singular matrices, `sign = det / |det|` (unit modulus) and `logabsdet = ln(|det|)`.
/// For singular matrices, `sign = 0 + 0i` and `logabsdet = -inf`.
pub fn run_complex_slogdet(a: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_slogdet")?;
    let (batch, n) = require_square_shape(a.shape, "complex_slogdet")?;
    let out_shape = Shape::try_new(batch)?;
    let real_dtype = a.dtype.real_dtype();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&out_shape, a.dtype),
            meta::empty_output(&out_shape, real_dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_slogdet")?;
    let mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_slogdet: matrix size overflow".into())
    })?;
    let a_vals = read_any_view_c64(a, "complex_slogdet")?;
    let out_numel = out_shape.checked_numel()?;
    let mut sign_all = vec![C64::ONE; out_numel];
    let mut logabs_all = vec![0.0f64; out_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        if a_slice.iter().any(|z| z.is_nan()) {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::NAN;
            continue;
        }
        let (lu, _, swaps) = lu_factor_complex_single(a_slice, n, n);
        let mut sgn = if swaps.is_multiple_of(2) {
            C64::ONE
        } else {
            C64::from_re(-1.0)
        };
        let mut log_sum = 0.0f64;
        let mut has_nan = false;
        let mut is_zero = false;
        let mut has_inf = false;

        for i in 0..n {
            let d = lu[i * n + i];
            if d.is_nan() {
                has_nan = true;
                break;
            }
            let mag = d.abs();
            if mag == 0.0 {
                is_zero = true;
            } else if mag.is_infinite() {
                has_inf = true;
            } else {
                sgn = sgn.mul(d.div_re(mag));
                log_sum += mag.ln();
            }
        }

        if has_nan || (is_zero && has_inf) {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::NAN;
        } else if is_zero {
            sign_all[b] = C64::ZERO;
            logabs_all[b] = f64::NEG_INFINITY;
        } else if has_inf {
            sign_all[b] = C64::NAN;
            logabs_all[b] = f64::INFINITY;
        } else {
            let s_mag = sgn.abs();
            sign_all[b] = if s_mag > 0.0 {
                sgn.div_re(s_mag)
            } else {
                C64::ONE
            };
            logabs_all[b] = log_sum;
        }
    }

    let sign_buf = encode_c64_to_device(dev, a.dtype, &sign_all, "complex_slogdet")?;
    let logabs_buf = encode_f64_to_device(dev, real_dtype, &logabs_all, "complex_slogdet")?;
    record_device_op(dev);
    Ok((sign_buf, logabs_buf))
}

/// Dispatches batched complex Householder QR decomposition returning `(Q, R)` in `a.dtype`,
/// satisfying `Q^H Q = I` and `Q R = A`.
pub fn run_complex_qr(
    a: TensorView<'_>,
    mode: QrMode,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_qr")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_qr")?;
    let k = m.min(n);

    let q_shape = match mode {
        QrMode::Reduced => shape_with_tail(batch, &[m, k])?,
        QrMode::Complete => shape_with_tail(batch, &[m, m])?,
        QrMode::R => Shape::new(&[0]),
    };
    let r_shape = match mode {
        QrMode::Reduced | QrMode::R => shape_with_tail(batch, &[k, n])?,
        QrMode::Complete => shape_with_tail(batch, &[m, n])?,
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&q_shape, a.dtype),
            meta::empty_output(&r_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_qr")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_qr: matrix size overflow".into()))?;
    let q_numel = q_shape.checked_numel()?;
    let r_numel = r_shape.checked_numel()?;
    let q_mat_size = q_numel.checked_div(batch_count).unwrap_or(0);
    let r_mat_size = r_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_c64(a, "complex_qr")?;
    let mut q_all = vec![C64::ZERO; q_numel];
    let mut r_all = vec![C64::ZERO; r_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (qb, rb) = qr_complex_single(a_slice, m, n, mode);
        if mode != QrMode::R && q_mat_size > 0 {
            q_all[b * q_mat_size..(b + 1) * q_mat_size].copy_from_slice(&qb);
        }
        if r_mat_size > 0 {
            r_all[b * r_mat_size..(b + 1) * r_mat_size].copy_from_slice(&rb);
        }
    }

    let q_buf = encode_c64_to_device(dev, a.dtype, &q_all, "complex_qr")?;
    let r_buf = encode_c64_to_device(dev, a.dtype, &r_all, "complex_qr")?;
    record_device_op(dev);
    Ok((q_buf, r_buf))
}

/// Dispatches batched Hermitian eigendecomposition returning `(W [REAL F32/F64 ascending],
/// V [Complex64/Complex128 unitary])` satisfying `A V = V diag(W)` and `V^H V = I`.
pub fn run_complex_eigh(
    a: TensorView<'_>,
    uplo_upper: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_eigh")?;
    let (batch, n) = require_square_shape(a.shape, "complex_eigh")?;
    let real_dtype = a.dtype.real_dtype();

    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&w_shape, real_dtype),
            meta::empty_output(&v_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_eigh")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_eigh: matrix size overflow".into()))?;
    let a_vals = read_any_view_c64(a, "complex_eigh")?;
    let mut w_all = vec![0.0f64; w_shape.checked_numel()?];
    let mut v_all = vec![C64::ZERO; v_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (wb, vb) = eigh_complex_single(a_slice, n, uplo_upper);
        if n > 0 {
            w_all[b * n..(b + 1) * n].copy_from_slice(&wb);
        }
        if mat_size > 0 {
            v_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&vb);
        }
    }

    let w_buf = encode_f64_to_device(dev, real_dtype, &w_all, "complex_eigh")?;
    let v_buf = encode_c64_to_device(dev, a.dtype, &v_all, "complex_eigh")?;
    record_device_op(dev);
    Ok((w_buf, v_buf))
}

/// Dispatches batched complex SVD returning `(U [Complex], S [REAL F32/F64 descending], Vh [Complex])`
/// satisfying `U @ diag(S) @ Vh = A`, `U^H U = I`, and `Vh Vh^H = I`.
pub fn run_complex_svd(
    a: TensorView<'_>,
    full_matrices: bool,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_complex_dtype(a.dtype, "complex_svd")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "complex_svd")?;
    let k = m.min(n);
    let real_dtype = a.dtype.real_dtype();

    let u_shape = shape_with_tail(batch, &[m, if full_matrices { m } else { k }])?;
    let s_shape = shape_with_tail(batch, &[k])?;
    let vh_shape = shape_with_tail(batch, &[if full_matrices { n } else { k }, n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            meta::empty_output(&u_shape, a.dtype),
            meta::empty_output(&s_shape, real_dtype),
            meta::empty_output(&vh_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "complex_svd")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("complex_svd: matrix size overflow".into()))?;
    let u_numel = u_shape.checked_numel()?;
    let s_numel = s_shape.checked_numel()?;
    let vh_numel = vh_shape.checked_numel()?;
    let u_mat_size = u_numel.checked_div(batch_count).unwrap_or(0);
    let vh_mat_size = vh_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_c64(a, "complex_svd")?;
    let mut u_all = vec![C64::ZERO; u_numel];
    let mut s_all = vec![0.0f64; s_numel];
    let mut vh_all = vec![C64::ZERO; vh_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (ub, sb, vhb) = svd_complex_single(a_slice, m, n, full_matrices);
        if u_mat_size > 0 {
            u_all[b * u_mat_size..(b + 1) * u_mat_size].copy_from_slice(&ub);
        }
        if k > 0 {
            s_all[b * k..(b + 1) * k].copy_from_slice(&sb);
        }
        if vh_mat_size > 0 {
            vh_all[b * vh_mat_size..(b + 1) * vh_mat_size].copy_from_slice(&vhb);
        }
    }

    let u_buf = encode_c64_to_device(dev, a.dtype, &u_all, "complex_svd")?;
    let s_buf = encode_f64_to_device(dev, real_dtype, &s_all, "complex_svd")?;
    let vh_buf = encode_c64_to_device(dev, a.dtype, &vh_all, "complex_svd")?;
    record_device_op(dev);
    Ok((u_buf, s_buf, vh_buf))
}

/// Dispatches SVD-based batched minimum-norm complex least squares `lstsq(A, B, rcond)`.
/// Returns `(solution [Complex], residuals [REAL F32/F64], rank [I64], singular_values [REAL F32/F64])`.
pub fn run_complex_lstsq(
    a: TensorView<'_>,
    b: TensorView<'_>,
    rcond: Option<f64>,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "complex_lstsq")?;
    ensure_complex_dtype(a.dtype, "complex_lstsq")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_lstsq: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, m, n) = require_matrix_shape(a.shape, "complex_lstsq")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lstsq: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape, "complex_lstsq")?
    };
    if b_rows != m {
        return Err(FireError::ShapeMismatch(format!(
            "complex_lstsq: A has {m} rows, incompatible with B shape {}",
            b.shape
        )));
    }

    let k = m.min(n);
    let real_dtype = a.dtype.real_dtype();
    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

    let sol_shape = if vec_rhs {
        shape_with_tail(out_batch_shape.dims(), &[n])?
    } else {
        shape_with_tail(out_batch_shape.dims(), &[n, b_cols])?
    };
    let rank_shape = Shape::try_new(a_batch)?;
    let sv_shape = shape_with_tail(a_batch, &[k])?;

    let dev = a.device();
    if dev == Device::Meta {
        let res_shape = if m > n {
            if vec_rhs {
                out_batch_shape.clone()
            } else {
                shape_with_tail(out_batch_shape.dims(), &[b_cols])?
            }
        } else {
            Shape::new(&[0])
        };
        record_meta_op();
        return Ok((
            meta::empty_output(&sol_shape, a.dtype),
            meta::empty_output(&res_shape, real_dtype),
            meta::empty_output(&rank_shape, DType::I64),
            meta::empty_output(&sv_shape, real_dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let eps = finfo(a.dtype)?.eps;
    let eff_rcond = match rcond {
        Some(r) if r >= 0.0 => r,
        _ => eps * (m.max(n) as f64),
    };

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = m.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: A matrix size overflow".into())
    })?;
    let b_mat_size = m.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: B matrix size overflow".into())
    })?;
    let x_mat_size = n.checked_mul(b_cols).ok_or_else(|| {
        FireError::InvalidArgument("complex_lstsq: solution matrix size overflow".into())
    })?;

    let a_vals = read_any_view_c64(a, "complex_lstsq")?;
    let b_vals = read_any_view_c64(b, "complex_lstsq")?;

    struct ComplexLstsqSvdSlice {
        u: Vec<C64>,
        s: Vec<f64>,
        vh: Vec<C64>,
        cutoff: f64,
    }

    let mut svd_cache: Vec<ComplexLstsqSvdSlice> = Vec::with_capacity(a_batch_count);
    let mut rank_all = vec![0i64; rank_shape.checked_numel()?];
    let mut sv_all = vec![0.0f64; sv_shape.checked_numel()?];
    let mut all_full_col_rank = m > n;

    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (u, s, vh) = svd_complex_single(a_slice, m, n, false);
        let s_max = s.first().copied().unwrap_or(0.0);
        let cutoff = eff_rcond * s_max;
        let mut r_cnt = 0usize;
        for &sv in &s {
            if sv > cutoff {
                r_cnt += 1;
            }
        }
        rank_all[ai] = r_cnt as i64;
        if r_cnt != n {
            all_full_col_rank = false;
        }
        if k > 0 {
            sv_all[ai * k..(ai + 1) * k].copy_from_slice(&s);
        }
        svd_cache.push(ComplexLstsqSvdSlice { u, s, vh, cutoff });
    }

    let compute_residuals = all_full_col_rank && a_batch_count > 0;
    let res_shape = if compute_residuals {
        if vec_rhs {
            out_batch_shape.clone()
        } else {
            shape_with_tail(out_batch_shape.dims(), &[b_cols])?
        }
    } else {
        Shape::new(&[0])
    };

    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;

    let mut sol_all = vec![C64::ZERO; sol_shape.checked_numel()?];
    let mut res_all = vec![0.0f64; res_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let ComplexLstsqSvdSlice { u, s, vh, cutoff } = &svd_cache[idx_a];

        // 1. scaled_uhb = diag(s_inv) @ U^H @ B  (shape k x b_cols).
        let mut scaled_uhb = vec![C64::ZERO; k * b_cols];
        for r in 0..k {
            if s[r] > *cutoff {
                let sr = s[r];
                for c in 0..b_cols {
                    let mut sum = C64::ZERO;
                    for i in 0..m {
                        sum = sum.add(u[i * k + r].conj().mul(b_slice[i * b_cols + c]));
                    }
                    scaled_uhb[r * b_cols + c] = sum.div_re(sr);
                }
            }
        }

        // 2. X = Vh^H @ scaled_uhb  (shape n x b_cols).
        let x_dst = &mut sol_all[bi * x_mat_size..(bi + 1) * x_mat_size];
        for i in 0..n {
            for c in 0..b_cols {
                let mut sum = C64::ZERO;
                for r in 0..k {
                    sum = sum.add(vh[r * n + i].conj().mul(scaled_uhb[r * b_cols + c]));
                }
                x_dst[i * b_cols + c] = sum;
            }
        }

        // 3. Residuals: ||A X - B||_2^2 per column when m > n and full column rank.
        if compute_residuals && b_cols > 0 {
            for c in 0..b_cols {
                let mut sq_sum = 0.0f64;
                for i in 0..m {
                    let mut ax = C64::ZERO;
                    for j in 0..n {
                        ax = ax.add(a_slice[i * n + j].mul(x_dst[j * b_cols + c]));
                    }
                    let diff = ax.sub(b_slice[i * b_cols + c]);
                    sq_sum += diff.abs_sq();
                }
                res_all[bi * b_cols + c] = sq_sum;
            }
        }
    }

    let sol_buf = encode_c64_to_device(dev, a.dtype, &sol_all, "complex_lstsq")?;
    let res_buf = encode_f64_to_device(dev, real_dtype, &res_all, "complex_lstsq")?;
    let rank_buf = encode_i64_to_device(dev, &rank_all, "complex_lstsq")?;
    let sv_buf = encode_f64_to_device(dev, real_dtype, &sv_all, "complex_lstsq")?;
    record_device_op(dev);

    Ok((sol_buf, res_buf, rank_buf, sv_buf))
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests (Complex64 < 1e-5, Complex128 < 1e-11)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn c128_buf(vals: &[(f64, f64)]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 16);
        for &(re, im) in vals {
            bytes.extend_from_slice(&re.to_le_bytes());
            bytes.extend_from_slice(&im.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn c64_buf(vals: &[(f64, f64)]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &(re, im) in vals {
            bytes.extend_from_slice(&(re as f32).to_le_bytes());
            bytes.extend_from_slice(&(im as f32).to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn f32_buf(vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn decode_c(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<C64>> {
        let bytes = buf.copy_to_host_bytes()?;
        let n = bytes.len() / dtype.byte_size();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(read_complex_at(&bytes, dtype, i)?);
        }
        Ok(out)
    }

    fn decode_real(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<f64>> {
        let bytes = buf.copy_to_host_bytes()?;
        let n = bytes.len() / dtype.byte_size();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(read_f64_at(&bytes, dtype, i)?);
        }
        Ok(out)
    }

    fn matmul_c(a: &[C64], b: &[C64], m: usize, k: usize, n: usize) -> Vec<C64> {
        let mut c = vec![C64::ZERO; m * n];
        for i in 0..m {
            for p in 0..k {
                let aip = a[i * k + p];
                for j in 0..n {
                    c[i * n + j] = c[i * n + j].add(aip.mul(b[p * n + j]));
                }
            }
        }
        c
    }

    fn conj_transpose(a: &[C64], m: usize, n: usize) -> Vec<C64> {
        let mut ah = vec![C64::ZERO; n * m];
        for i in 0..m {
            for j in 0..n {
                ah[j * m + i] = a[i * n + j].conj();
            }
        }
        ah
    }

    fn max_diff(a: &[C64], b: &[C64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x.sub(*y).abs())
            .fold(0.0f64, f64::max)
    }

    fn eye_c(n: usize) -> Vec<C64> {
        let mut e = vec![C64::ZERO; n * n];
        for i in 0..n {
            e[i * n + i] = C64::ONE;
        }
        e
    }

    fn verify_eig_residual(a: &[C64], w: &[C64], v: &[C64], n: usize, tol: f64) {
        // Check A V == V diag(W) and ||v_j||_2 == 1.
        let av = matmul_c(a, v, n, n, n);
        let mut vw = vec![C64::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                vw[r * n + c] = v[r * n + c].mul(w[c]);
            }
        }
        let err = max_diff(&av, &vw);
        assert!(err < tol, "||A V - V diag(W)||_inf = {err:e} >= {tol:e}");

        for c in 0..n {
            let col: Vec<C64> = (0..n).map(|r| v[r * n + c]).collect();
            let norm = cnorm2(&col);
            assert!(
                (norm - 1.0).abs() < tol,
                "eigenvector {c} norm = {norm} (expected 1.0)"
            );
        }
    }

    #[test]
    fn eig_real_rotation_and_small_sizes() -> FireResult<()> {
        // 2x2 real 90-degree rotation [[0, -1], [1, 0]] -> eigenvalues +-i.
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);
        let a_f64 = f64_buf(&[0.0, -1.0, 1.0, 0.0])?;
        let va64 = TensorView {
            buf: &a_f64,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::F64,
        };
        let (w_b, v_opt) = run_eig(va64, true)?;
        let w = decode_c(&w_b, DType::Complex128)?;
        let v = decode_c(&v_opt.expect("eig vectors"), DType::Complex128)?;
        let a_c: Vec<C64> = [0.0, -1.0, 1.0, 0.0]
            .into_iter()
            .map(C64::from_re)
            .collect();
        verify_eig_residual(&a_c, &w, &v, 2, 1e-12);
        let mut ims: Vec<f64> = w.iter().map(|z| z.im).collect();
        ims.sort_by(f64::total_cmp);
        assert!(w[0].re.abs() < 1e-12 && w[1].re.abs() < 1e-12);
        assert!((ims[0] + 1.0).abs() < 1e-12 && (ims[1] - 1.0).abs() < 1e-12);

        // eigvals only (`compute_vectors == false`) on F32 -> Complex64.
        let a_f32 = f32_buf(&[0.0, -1.0, 1.0, 0.0])?;
        let va32 = TensorView {
            buf: &a_f32,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::F32,
        };
        let (w32_b, v32_opt) = run_eig(va32, false)?;
        assert!(v32_opt.is_none());
        let w32 = decode_c(&w32_b, DType::Complex64)?;
        let mut ims32: Vec<f64> = w32.iter().map(|z| z.im).collect();
        ims32.sort_by(f64::total_cmp);
        assert!((ims32[0] + 1.0).abs() < 1e-6 && (ims32[1] - 1.0).abs() < 1e-6);

        // N = 0 and N = 1 edge cases.
        let s0 = Shape::new(&[0, 0]);
        let st0 = Strides::contiguous(&s0);
        let b0 = c128_buf(&[])?;
        let (w0, v0) = run_eig(
            TensorView {
                buf: &b0,
                shape: &s0,
                strides: &st0,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        assert_eq!(w0.byte_len(), 0);
        assert_eq!(v0.expect("v0").byte_len(), 0);

        let s1 = Shape::new(&[1, 1]);
        let st1 = Strides::contiguous(&s1);
        let b1 = c128_buf(&[(3.5, -2.25)])?;
        let (w1, v1) = run_eig(
            TensorView {
                buf: &b1,
                shape: &s1,
                strides: &st1,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        let w1_v = decode_c(&w1, DType::Complex128)?;
        let v1_v = decode_c(&v1.expect("v1"), DType::Complex128)?;
        assert_eq!(w1_v, vec![C64::new(3.5, -2.25)]);
        assert_eq!(v1_v, vec![C64::ONE]);
        Ok(())
    }

    #[test]
    fn eig_3x3_nonsymmetric_cyclic_complex_defective_and_batched() -> FireResult<()> {
        // 3x3 real non-symmetric with 1 real + 1 complex conjugate pair.
        let s3 = Shape::new(&[3, 3]);
        let st3 = Strides::contiguous(&s3);
        let m_real = [1.0, 2.0, 3.0, 0.0, 4.0, -5.0, 1.0, 2.0, 1.0];
        let b_real = f64_buf(&m_real)?;
        let (wr, vr) = run_eig(
            TensorView {
                buf: &b_real,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::F64,
            },
            true,
        )?;
        let a_real_c: Vec<C64> = m_real.into_iter().map(C64::from_re).collect();
        verify_eig_residual(
            &a_real_c,
            &decode_c(&wr, DType::Complex128)?,
            &decode_c(&vr.expect("vr"), DType::Complex128)?,
            3,
            1e-11,
        );

        // 3x3 cyclic permutation [[0,0,1],[1,0,0],[0,1,0]] -> cube roots of unity.
        let m_cyc = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let b_cyc = f64_buf(&m_cyc)?;
        let (wc, vc) = run_eig(
            TensorView {
                buf: &b_cyc,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::F64,
            },
            true,
        )?;
        let w_cyc = decode_c(&wc, DType::Complex128)?;
        let v_cyc = decode_c(&vc.expect("vc"), DType::Complex128)?;
        let a_cyc_c: Vec<C64> = m_cyc.into_iter().map(C64::from_re).collect();
        verify_eig_residual(&a_cyc_c, &w_cyc, &v_cyc, 3, 1e-11);
        for z in &w_cyc {
            // Every eigenvalue must satisfy z^3 == 1.
            let z3 = z.mul(*z).mul(*z);
            assert!(z3.sub(C64::ONE).abs() < 1e-11);
        }

        // 3x3 general complex matrix.
        let m_cplx = [
            (2.0, 1.0),
            (-1.0, 3.0),
            (0.5, -0.5),
            (4.0, -2.0),
            (1.0, 0.0),
            (2.0, 1.5),
            (-0.5, 1.0),
            (3.0, -1.0),
            (-2.0, 2.5),
        ];
        let b_c128 = c128_buf(&m_cplx)?;
        let (w128, v128) = run_eig(
            TensorView {
                buf: &b_c128,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        let a_cplx: Vec<C64> = m_cplx.iter().map(|&(r, i)| C64::new(r, i)).collect();
        verify_eig_residual(
            &a_cplx,
            &decode_c(&w128, DType::Complex128)?,
            &decode_c(&v128.expect("v128"), DType::Complex128)?,
            3,
            1e-11,
        );

        // Defective 3x3 Jordan block [[3, 1, 0], [0, 3, 1], [0, 0, 3]].
        let m_def = [
            (3.0, 0.0),
            (1.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (3.0, 0.0),
            (1.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (3.0, 0.0),
        ];
        let b_def = c128_buf(&m_def)?;
        let (wd, vd) = run_eig(
            TensorView {
                buf: &b_def,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        let a_def: Vec<C64> = m_def.iter().map(|&(r, i)| C64::new(r, i)).collect();
        verify_eig_residual(
            &a_def,
            &decode_c(&wd, DType::Complex128)?,
            &decode_c(&vd.expect("vd"), DType::Complex128)?,
            3,
            1e-11,
        );

        // Batched [2, 3, 3] Complex64.
        let mut batched_vals = Vec::with_capacity(18);
        batched_vals.extend_from_slice(&m_cplx);
        batched_vals.extend_from_slice(&m_def);
        let sb = Shape::new(&[2, 3, 3]);
        let stb = Strides::contiguous(&sb);
        let bb = c64_buf(&batched_vals)?;
        let (wb, vb) = run_eig(
            TensorView {
                buf: &bb,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::Complex64,
            },
            true,
        )?;
        let wb_v = decode_c(&wb, DType::Complex64)?;
        let vb_v = decode_c(&vb.expect("vb"), DType::Complex64)?;
        verify_eig_residual(&a_cplx, &wb_v[0..3], &vb_v[0..9], 3, 1e-5);
        verify_eig_residual(&a_def, &wb_v[3..6], &vb_v[9..18], 3, 1e-5);
        Ok(())
    }

    #[test]
    fn complex_matmul_1d_2d_and_batched_broadcast() -> FireResult<()> {
        // 1D @ 1D -> scalar []
        let s1 = Shape::new(&[2]);
        let st1 = Strides::contiguous(&s1);
        let va_buf = c128_buf(&[(1.0, 2.0), (3.0, -1.0)])?;
        let vb_buf = c128_buf(&[(2.0, -1.0), (0.5, 4.0)])?;
        let (s_dot, b_dot) = run_complex_matmul(
            TensorView {
                buf: &va_buf,
                shape: &s1,
                strides: &st1,
                offset: 0,
                dtype: DType::Complex128,
            },
            TensorView {
                buf: &vb_buf,
                shape: &s1,
                strides: &st1,
                offset: 0,
                dtype: DType::Complex128,
            },
        )?;
        assert_eq!(s_dot.dims(), &[] as &[usize]);
        // (1+2i)(2-i) + (3-i)(0.5+4i) = (4+3i) + (5.5+11.5i) = (9.5, 14.5)
        let dot = decode_c(&b_dot, DType::Complex128)?;
        assert!(dot[0].sub(C64::new(9.5, 14.5)).abs() < 1e-12);

        // Broadcasted [2, 1, 2, 3] @ [1, 2, 3, 2] -> [2, 2, 2, 2]
        let sa = Shape::new(&[2, 1, 2, 3]);
        let sb = Shape::new(&[1, 2, 3, 2]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let a_data: Vec<(f64, f64)> = (0..12)
            .map(|k| (k as f64 * 0.5 - 2.0, (k as f64) * 0.25))
            .collect();
        let b_data: Vec<(f64, f64)> = (0..12)
            .map(|k| (1.0 - k as f64 * 0.3, (k as f64) * 0.4 - 1.0))
            .collect();
        let ab = c64_buf(&a_data)?;
        let bb = c64_buf(&b_data)?;
        let (out_s, out_b) = run_complex_matmul(
            TensorView {
                buf: &ab,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::Complex64,
            },
            TensorView {
                buf: &bb,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::Complex64,
            },
        )?;
        assert_eq!(out_s.dims(), &[2, 2, 2, 2]);
        let out_c = decode_c(&out_b, DType::Complex64)?;
        let a_c: Vec<C64> = a_data.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b_c: Vec<C64> = b_data.iter().map(|&(r, i)| C64::new(r, i)).collect();
        for b0 in 0..2 {
            for b1 in 0..2 {
                let expected = matmul_c(
                    &a_c[b0 * 6..(b0 + 1) * 6],
                    &b_c[b1 * 6..(b1 + 1) * 6],
                    2,
                    3,
                    2,
                );
                let flat_b = b0 * 2 + b1;
                assert!(max_diff(&out_c[flat_b * 4..(flat_b + 1) * 4], &expected) < 1e-5);
            }
        }

        // Meta device support.
        let m_a = meta::empty_output(&sa, DType::Complex128);
        let m_b = meta::empty_output(&sb, DType::Complex128);
        let (ms, mb) = run_complex_matmul(
            TensorView {
                buf: &m_a,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: DType::Complex128,
            },
            TensorView {
                buf: &m_b,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: DType::Complex128,
            },
        )?;
        assert_eq!(ms.dims(), &[2, 2, 2, 2]);
        assert_eq!(mb.device(), Device::Meta);
        assert_eq!(mb.byte_len(), 16 * 16);
        Ok(())
    }

    #[test]
    fn complex_cholesky_lu_solve_triangular_inv_det_slogdet() -> FireResult<()> {
        // Construct Hermitian PD matrix H = M^H M + I.
        let m_vals = [
            C64::new(2.0, 1.0),
            C64::new(-1.0, 0.5),
            C64::new(0.5, -1.5),
            C64::new(1.0, -2.0),
            C64::new(3.0, 0.5),
            C64::new(-0.5, 1.0),
            C64::new(-1.5, 0.25),
            C64::new(0.75, -1.0),
            C64::new(2.5, 1.0),
        ];
        let mh = conj_transpose(&m_vals, 3, 3);
        let mut hpd = matmul_c(&mh, &m_vals, 3, 3, 3);
        for i in 0..3 {
            hpd[i * 3 + i] = hpd[i * 3 + i].add(C64::ONE);
        }

        let s3 = Shape::new(&[3, 3]);
        let st3 = Strides::contiguous(&s3);
        let hpd_pairs: Vec<(f64, f64)> = hpd.iter().map(|z| (z.re, z.im)).collect();
        let hpd_buf = c128_buf(&hpd_pairs)?;
        let vh = TensorView {
            buf: &hpd_buf,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        };

        // Cholesky lower (L L^H = H) and upper (U^H U = H).
        let l_c = decode_c(&run_complex_cholesky(vh, false)?, DType::Complex128)?;
        let u_c = decode_c(&run_complex_cholesky(vh, true)?, DType::Complex128)?;
        let llh = matmul_c(&l_c, &conj_transpose(&l_c, 3, 3), 3, 3, 3);
        let uhu = matmul_c(&conj_transpose(&u_c, 3, 3), &u_c, 3, 3, 3);
        assert!(max_diff(&llh, &hpd) < 1e-12);
        assert!(max_diff(&uhu, &hpd) < 1e-12);
        for i in 0..3 {
            assert!(l_c[i * 3 + i].re > 0.0 && l_c[i * 3 + i].im == 0.0);
            assert!(u_c[i * 3 + i].re > 0.0 && u_c[i * 3 + i].im == 0.0);
        }

        // Non-PD matrix rejected cleanly.
        let non_pd = c128_buf(&[(-1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (2.0, 0.0)])?;
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);
        assert!(run_complex_cholesky(
            TensorView {
                buf: &non_pd,
                shape: &s2,
                strides: &st2,
                offset: 0,
                dtype: DType::Complex128,
            },
            false
        )
        .is_err());

        // General complex matrix M: LU, lu_factor, lu_solve (left/adjoint), solve, solve_triangular, inv, inv_ex, det, slogdet.
        let m_pairs: Vec<(f64, f64)> = m_vals.iter().map(|z| (z.re, z.im)).collect();
        let m_buf = c128_buf(&m_pairs)?;
        let vm = TensorView {
            buf: &m_buf,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        };

        let (p_b, l_b, u_b) = run_complex_lu(vm)?;
        let p = decode_c(&p_b, DType::Complex128)?;
        let l = decode_c(&l_b, DType::Complex128)?;
        let u = decode_c(&u_b, DType::Complex128)?;
        let plu = matmul_c(&p, &matmul_c(&l, &u, 3, 3, 3), 3, 3, 3);
        assert!(max_diff(&plu, &m_vals) < 1e-12);

        let (lu_b, piv_b) = run_complex_lu_factor(vm)?;
        let spiv = Shape::new(&[3]);
        let stpiv = Strides::contiguous(&spiv);
        let rhs_shape = Shape::new(&[3, 2]);
        let rhs_st = Strides::contiguous(&rhs_shape);
        let rhs_pairs = [
            (1.0, -1.0),
            (2.0, 0.5),
            (-0.5, 3.0),
            (1.5, -2.0),
            (0.25, 1.25),
            (-3.0, 0.0),
        ];
        let rhs_c: Vec<C64> = rhs_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let rhs_buf = c128_buf(&rhs_pairs)?;
        let vrhs = TensorView {
            buf: &rhs_buf,
            shape: &rhs_shape,
            strides: &rhs_st,
            offset: 0,
            dtype: DType::Complex128,
        };
        let vlu = TensorView {
            buf: &lu_b,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        };
        let vpiv = TensorView {
            buf: &piv_b,
            shape: &spiv,
            strides: &stpiv,
            offset: 0,
            dtype: DType::I32,
        };

        // lu_solve: A X = B and A^H X = B.
        let x_left = decode_c(
            &run_complex_lu_solve(vlu, vpiv, vrhs, true, false)?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&m_vals, &x_left, 3, 3, 2), &rhs_c) < 1e-12);

        let x_adj = decode_c(
            &run_complex_lu_solve(vlu, vpiv, vrhs, true, true)?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&mh, &x_adj, 3, 3, 2), &rhs_c) < 1e-12);

        // lu_solve right: X A = B_r and X A^H = B_r with B_r [2, 3].
        let r23_s = Shape::new(&[2, 3]);
        let r23_st = Strides::contiguous(&r23_s);
        let vr23 = TensorView {
            buf: &rhs_buf,
            shape: &r23_s,
            strides: &r23_st,
            offset: 0,
            dtype: DType::Complex128,
        };
        let x_right = decode_c(
            &run_complex_lu_solve(vlu, vpiv, vr23, false, false)?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&x_right, &m_vals, 2, 3, 3), &rhs_c) < 1e-12);

        let x_right_adj = decode_c(
            &run_complex_lu_solve(vlu, vpiv, vr23, false, true)?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&x_right_adj, &mh, 2, 3, 3), &rhs_c) < 1e-12);

        // solve: matrix RHS (left=true, left=false) + vector RHS [3].
        let sol_l = decode_c(&run_complex_solve(vm, vrhs, true)?, DType::Complex128)?;
        assert!(max_diff(&matmul_c(&m_vals, &sol_l, 3, 3, 2), &rhs_c) < 1e-12);
        let sol_r = decode_c(&run_complex_solve(vm, vr23, false)?, DType::Complex128)?;
        assert!(max_diff(&matmul_c(&sol_r, &m_vals, 2, 3, 3), &rhs_c) < 1e-12);

        let v1_s = Shape::new(&[3]);
        let v1_st = Strides::contiguous(&v1_s);
        let v1_buf = c128_buf(&[(1.0, 2.0), (-3.0, 0.5), (0.5, -1.0)])?;
        let v1_c = [C64::new(1.0, 2.0), C64::new(-3.0, 0.5), C64::new(0.5, -1.0)];
        let sol_vec = decode_c(
            &run_complex_solve(
                vm,
                TensorView {
                    buf: &v1_buf,
                    shape: &v1_s,
                    strides: &v1_st,
                    offset: 0,
                    dtype: DType::Complex128,
                },
                true,
            )?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&m_vals, &sol_vec, 3, 3, 1), &v1_c) < 1e-12);

        // solve_triangular using U (upper, left) and L (lower, unitriangular, right).
        let x_tri_u = decode_c(
            &run_complex_solve_triangular(
                TensorView {
                    buf: &u_b,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::Complex128,
                },
                vrhs,
                true,
                true,
                false,
            )?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&u, &x_tri_u, 3, 3, 2), &rhs_c) < 1e-12);

        let x_tri_l = decode_c(
            &run_complex_solve_triangular(
                TensorView {
                    buf: &l_b,
                    shape: &s3,
                    strides: &st3,
                    offset: 0,
                    dtype: DType::Complex128,
                },
                vr23,
                false,
                false,
                true,
            )?,
            DType::Complex128,
        )?;
        assert!(max_diff(&matmul_c(&x_tri_l, &l, 2, 3, 3), &rhs_c) < 1e-12);

        // inv and inv_ex.
        let inv_m = decode_c(&run_complex_inv(vm)?, DType::Complex128)?;
        assert!(max_diff(&matmul_c(&m_vals, &inv_m, 3, 3, 3), &eye_c(3)) < 1e-12);

        let (inv_ex_b, info_b) = run_complex_inv_ex(vm)?;
        assert_eq!(info_b.copy_to_host_i32()?, vec![0]);
        assert!(max_diff(&decode_c(&inv_ex_b, DType::Complex128)?, &inv_m) < 1e-12);

        // Singular inv_ex returns info > 0 instead of error.
        let sing_buf = c128_buf(&[(1.0, 1.0), (2.0, 2.0), (2.0, 2.0), (4.0, 4.0)])?;
        let (_, sing_info) = run_complex_inv_ex(TensorView {
            buf: &sing_buf,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::Complex128,
        })?;
        assert!(sing_info.copy_to_host_i32()?[0] > 0);

        // det and slogdet consistency (`sign * exp(logabsdet) == det`, `logabsdet` is REAL).
        let det = decode_c(&run_complex_det(vm)?, DType::Complex128)?[0];
        let (sign_b, logabs_b) = run_complex_slogdet(vm)?;
        let sign = decode_c(&sign_b, DType::Complex128)?[0];
        let logabs = decode_real(&logabs_b, DType::F64)?[0];
        assert!((sign.abs() - 1.0).abs() < 1e-12);
        assert!(sign.scale(logabs.exp()).sub(det).abs() < 1e-11);

        // Singular slogdet: sign == 0, logabsdet == -inf.
        let (s_sign_b, s_log_b) = run_complex_slogdet(TensorView {
            buf: &sing_buf,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::Complex128,
        })?;
        assert_eq!(decode_c(&s_sign_b, DType::Complex128)?[0], C64::ZERO);
        assert_eq!(decode_real(&s_log_b, DType::F64)?[0], f64::NEG_INFINITY);
        Ok(())
    }

    #[test]
    fn complex_qr_eigh_svd_and_lstsq_c64_and_c128() -> FireResult<()> {
        // Rectangular 4x3 complex matrix for QR, SVD, lstsq.
        let a_pairs = [
            (1.0, 2.0),
            (-0.5, 1.0),
            (2.0, -1.5),
            (0.0, -1.0),
            (3.0, 0.5),
            (-1.0, 2.0),
            (2.5, 0.25),
            (1.0, -2.0),
            (0.5, 1.0),
            (-1.5, 1.0),
            (0.5, 1.5),
            (2.0, 0.0),
        ];
        let a_c: Vec<C64> = a_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let s43 = Shape::new(&[4, 3]);
        let st43 = Strides::contiguous(&s43);

        for (dtype, tol) in [(DType::Complex64, 1e-5), (DType::Complex128, 1e-11)] {
            let real_dt = dtype.real_dtype();
            let ab = if dtype == DType::Complex64 {
                c64_buf(&a_pairs)?
            } else {
                c128_buf(&a_pairs)?
            };
            let va = TensorView {
                buf: &ab,
                shape: &s43,
                strides: &st43,
                offset: 0,
                dtype,
            };

            // QR (Reduced & Complete).
            let (qr_q_b, qr_r_b) = run_complex_qr(va, QrMode::Reduced)?;
            let q = decode_c(&qr_q_b, dtype)?;
            let r = decode_c(&qr_r_b, dtype)?;
            assert!(max_diff(&matmul_c(&conj_transpose(&q, 4, 3), &q, 3, 4, 3), &eye_c(3)) < tol);
            assert!(max_diff(&matmul_c(&q, &r, 4, 3, 3), &a_c) < tol);

            let (qc_b, rc_b) = run_complex_qr(va, QrMode::Complete)?;
            let qc = decode_c(&qc_b, dtype)?;
            let rc = decode_c(&rc_b, dtype)?;
            assert!(
                max_diff(
                    &matmul_c(&conj_transpose(&qc, 4, 4), &qc, 4, 4, 4),
                    &eye_c(4)
                ) < tol
            );
            assert!(max_diff(&matmul_c(&qc, &rc, 4, 4, 3), &a_c) < tol);

            // SVD (reduced & full, tall 4x3 and wide 3x4).
            let (u_b, s_b, vh_b) = run_complex_svd(va, false)?;
            let u = decode_c(&u_b, dtype)?;
            let s = decode_real(&s_b, real_dt)?;
            let vh = decode_c(&vh_b, dtype)?;
            assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] > 0.0);
            assert!(max_diff(&matmul_c(&conj_transpose(&u, 4, 3), &u, 3, 4, 3), &eye_c(3)) < tol);
            assert!(
                max_diff(
                    &matmul_c(&vh, &conj_transpose(&vh, 3, 3), 3, 3, 3),
                    &eye_c(3)
                ) < tol
            );
            let mut us = vec![C64::ZERO; 4 * 3];
            for i in 0..4 {
                for j in 0..3 {
                    us[i * 3 + j] = u[i * 3 + j].scale(s[j]);
                }
            }
            assert!(max_diff(&matmul_c(&us, &vh, 4, 3, 3), &a_c) < tol);

            // Wide SVD (3x4, full_matrices = true).
            let s34 = Shape::new(&[3, 4]);
            let st34 = Strides::contiguous(&s34);
            let va_w = TensorView {
                buf: &ab,
                shape: &s34,
                strides: &st34,
                offset: 0,
                dtype,
            };
            let (uw_b, sw_b, vhw_b) = run_complex_svd(va_w, true)?;
            let uw = decode_c(&uw_b, dtype)?;
            let sw = decode_real(&sw_b, real_dt)?;
            let vhw = decode_c(&vhw_b, dtype)?;
            assert!(
                max_diff(
                    &matmul_c(&conj_transpose(&uw, 3, 3), &uw, 3, 3, 3),
                    &eye_c(3)
                ) < tol
            );
            assert!(
                max_diff(
                    &matmul_c(&vhw, &conj_transpose(&vhw, 4, 4), 4, 4, 4),
                    &eye_c(4)
                ) < tol
            );
            let mut sigma_mat = vec![C64::ZERO; 3 * 4];
            for i in 0..3 {
                sigma_mat[i * 4 + i] = C64::from_re(sw[i]);
            }
            let recon_w = matmul_c(&matmul_c(&uw, &sigma_mat, 3, 3, 4), &vhw, 3, 4, 4);
            assert!(max_diff(&recon_w, &a_c) < tol);

            // Overdetermined lstsq: normal equations A^H (A X - B) == 0 and residuals == ||A X - B||^2.
            let b_pairs = [(1.0, -0.5), (2.0, 1.0), (-1.0, 0.5), (0.5, 2.0)];
            let b_c: Vec<C64> = b_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
            let sb4 = Shape::new(&[4]);
            let stb4 = Strides::contiguous(&sb4);
            let bb = if dtype == DType::Complex64 {
                c64_buf(&b_pairs)?
            } else {
                c128_buf(&b_pairs)?
            };
            let (sol_b, res_b, rank_b, sv_b) = run_complex_lstsq(
                va,
                TensorView {
                    buf: &bb,
                    shape: &sb4,
                    strides: &stb4,
                    offset: 0,
                    dtype,
                },
                None,
            )?;
            let sol = decode_c(&sol_b, dtype)?;
            let res = decode_real(&res_b, real_dt)?;
            let rank = rank_b.copy_to_host_i64()?;
            let sv = decode_real(&sv_b, real_dt)?;
            assert_eq!(rank, vec![3]);
            assert_eq!(sv.len(), 3);
            let ax = matmul_c(&a_c, &sol, 4, 3, 1);
            let diff: Vec<C64> = ax.iter().zip(&b_c).map(|(x, y)| x.sub(*y)).collect();
            let ah_diff = matmul_c(&conj_transpose(&a_c, 4, 3), &diff, 3, 4, 1);
            for z in &ah_diff {
                assert!(z.abs() < tol, "normal eq residual {z:?}");
            }
            let expected_res: f64 = diff.iter().map(|z| z.abs_sq()).sum();
            assert!((res[0] - expected_res).abs() < tol);
        }

        // Hermitian eigh (both uplo_upper = false and uplo_upper = true).
        let herm = [
            (4.0, 0.0),
            (1.0, -2.0),
            (-0.5, 1.5),
            (1.0, 2.0),
            (-1.0, 0.0),
            (2.0, -0.5),
            (-0.5, -1.5),
            (2.0, 0.5),
            (3.0, 0.0),
        ];
        let herm_c: Vec<C64> = herm.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let s3 = Shape::new(&[3, 3]);
        let st3 = Strides::contiguous(&s3);
        let hb = c128_buf(&herm)?;
        let vh = TensorView {
            buf: &hb,
            shape: &s3,
            strides: &st3,
            offset: 0,
            dtype: DType::Complex128,
        };
        for upper in [false, true] {
            let (w_b, v_b) = run_complex_eigh(vh, upper)?;
            let w = decode_real(&w_b, DType::F64)?;
            let v = decode_c(&v_b, DType::Complex128)?;
            assert!(w[0] <= w[1] && w[1] <= w[2]);
            assert!(max_diff(&matmul_c(&conj_transpose(&v, 3, 3), &v, 3, 3, 3), &eye_c(3)) < 1e-12);
            let w_c: Vec<C64> = w.into_iter().map(C64::from_re).collect();
            verify_eig_residual(&herm_c, &w_c, &v, 3, 1e-11);
        }

        Ok(())
    }

    #[test]
    fn edge_cases_companion_6x6_subnormal_strided_triangles_and_underdetermined() -> FireResult<()>
    {
        // 1. Companion matrix for x^4 + 1 = 0 (all 4 roots on unit circle, zero diagonal).
        let s4 = Shape::new(&[4, 4]);
        let st4 = Strides::contiguous(&s4);
        let comp = [
            0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let b_comp = f64_buf(&comp)?;
        let (wc, vc) = run_eig(
            TensorView {
                buf: &b_comp,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::F64,
            },
            true,
        )?;
        let comp_c: Vec<C64> = comp.into_iter().map(C64::from_re).collect();
        let w_comp = decode_c(&wc, DType::Complex128)?;
        let v_comp = decode_c(&vc.expect("vc"), DType::Complex128)?;
        verify_eig_residual(&comp_c, &w_comp, &v_comp, 4, 1e-11);
        for z in &w_comp {
            let z2 = z.mul(*z);
            let z4 = z2.mul(z2);
            assert!(
                z4.add(C64::ONE).abs() < 1e-11,
                "root {z:?} failed z^4 + 1 = 0"
            );
        }

        // 2. 6x6 general non-symmetric complex matrix.
        let s6 = Shape::new(&[6, 6]);
        let st6 = Strides::contiguous(&s6);
        let mut m6_pairs = Vec::with_capacity(36);
        for i in 0..6 {
            for j in 0..6 {
                let re = ((i * 7 + j * 11 + 3) % 13) as f64 - 6.0;
                let im = ((i * 5 + j * 13 + 1) % 11) as f64 - 5.0;
                m6_pairs.push((re, im));
            }
        }
        let m6_c: Vec<C64> = m6_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b_m6 = c128_buf(&m6_pairs)?;
        let (w6_b, v6_b) = run_eig(
            TensorView {
                buf: &b_m6,
                shape: &s6,
                strides: &st6,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        verify_eig_residual(
            &m6_c,
            &decode_c(&w6_b, DType::Complex128)?,
            &decode_c(&v6_b.expect("v6"), DType::Complex128)?,
            6,
            1e-11,
        );

        // 3. Subnormal 1e-315 scaling does not overflow in eig, eigh, or svd.
        let sub = 1e-315f64;
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);
        let b_sub = c128_buf(&[(sub, 0.0), (0.0, 0.0), (0.0, 0.0), (2.0 * sub, 0.0)])?;
        let v_sub = TensorView {
            buf: &b_sub,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::Complex128,
        };
        let (we_sub, _) = run_eig(v_sub, true)?;
        let we_vals = decode_c(&we_sub, DType::Complex128)?;
        assert!(we_vals.iter().all(|z| z.is_finite() && z.abs() > 0.0));

        let (wh_sub, _) = run_complex_eigh(v_sub, false)?;
        let wh_vals = decode_real(&wh_sub, DType::F64)?;
        assert!(wh_vals.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(((wh_vals[0] - sub) / sub).abs() < 1e-6);

        let (_, sv_sub, _) = run_complex_svd(v_sub, true)?;
        let sv_vals = decode_real(&sv_sub, DType::F64)?;
        assert!(sv_vals.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(((sv_vals[0] - 2.0 * sub) / (2.0 * sub)).abs() < 1e-6);

        // 4. Unused triangle containing NaN is ignored by cholesky and eigh.
        let tri_nan_lower = c128_buf(&[(4.0, 0.0), (f64::NAN, f64::NAN), (1.0, 2.0), (5.0, 0.0)])?;
        let vl_nan = TensorView {
            buf: &tri_nan_lower,
            shape: &s2,
            strides: &st2,
            offset: 0,
            dtype: DType::Complex128,
        };
        let chol_l = decode_c(&run_complex_cholesky(vl_nan, false)?, DType::Complex128)?;
        assert!(chol_l.iter().all(|z| z.is_finite()));
        let (eh_w, eh_v) = run_complex_eigh(vl_nan, false)?;
        assert!(decode_real(&eh_w, DType::F64)?
            .iter()
            .all(|v| v.is_finite()));
        assert!(decode_c(&eh_v, DType::Complex128)?
            .iter()
            .all(|z| z.is_finite()));

        // 5. Rectangular wide QR (3x5, QrMode::R) and wide LU (2x4).
        let s35 = Shape::new(&[3, 5]);
        let st35 = Strides::contiguous(&s35);
        let wide_pairs: Vec<(f64, f64)> = (0..15)
            .map(|k| ((k as f64) * 0.7 - 4.0, (k as f64) * 0.3 - 2.0))
            .collect();
        let wide_c: Vec<C64> = wide_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b_wide = c128_buf(&wide_pairs)?;
        let vw = TensorView {
            buf: &b_wide,
            shape: &s35,
            strides: &st35,
            offset: 0,
            dtype: DType::Complex128,
        };
        let (q_empty, r_only) = run_complex_qr(vw, QrMode::R)?;
        assert_eq!(q_empty.byte_len(), 0);
        assert_eq!(decode_c(&r_only, DType::Complex128)?.len(), 15);

        let (pw_b, lw_b, uw_b) = run_complex_lu(vw)?;
        let pw = decode_c(&pw_b, DType::Complex128)?;
        let lw = decode_c(&lw_b, DType::Complex128)?;
        let uw = decode_c(&uw_b, DType::Complex128)?;
        let recon_lu = matmul_c(&pw, &matmul_c(&lw, &uw, 3, 3, 5), 3, 3, 5);
        assert!(max_diff(&recon_lu, &wide_c) < 1e-11);

        // 6. Underdetermined lstsq (2x4): exact A X = B with empty residuals.
        let s24 = Shape::new(&[2, 4]);
        let st24 = Strides::contiguous(&s24);
        let a24_pairs = [
            (1.0, 1.0),
            (2.0, -1.0),
            (-1.0, 0.5),
            (0.5, 2.0),
            (-2.0, 0.5),
            (1.0, 1.5),
            (3.0, -1.0),
            (0.0, 1.0),
        ];
        let a24_c: Vec<C64> = a24_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b2_pairs = [(1.0, -2.0), (3.0, 0.5)];
        let b2_c: Vec<C64> = b2_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let a24_b = c128_buf(&a24_pairs)?;
        let b2_b = c128_buf(&b2_pairs)?;
        let sb2 = Shape::new(&[2]);
        let stb2 = Strides::contiguous(&sb2);
        let (sol_u, res_u, rank_u, sv_u) = run_complex_lstsq(
            TensorView {
                buf: &a24_b,
                shape: &s24,
                strides: &st24,
                offset: 0,
                dtype: DType::Complex128,
            },
            TensorView {
                buf: &b2_b,
                shape: &sb2,
                strides: &stb2,
                offset: 0,
                dtype: DType::Complex128,
            },
            None,
        )?;
        assert_eq!(res_u.byte_len(), 0);
        assert_eq!(rank_u.copy_to_host_i64()?, vec![2]);
        assert_eq!(decode_real(&sv_u, DType::F64)?.len(), 2);
        let sol_u_c = decode_c(&sol_u, DType::Complex128)?;
        assert!(max_diff(&matmul_c(&a24_c, &sol_u_c, 2, 4, 1), &b2_c) < 1e-11);

        // 7. Non-contiguous (transposed) TensorView read test on run_complex_det.
        let t_buf = c128_buf(&[(1.0, 2.0), (3.0, -1.0), (0.0, 4.0), (2.0, 1.0)])?;
        let st_transposed = Strides::new(&[1, 2]);
        let det_t = decode_c(
            &run_complex_det(TensorView {
                buf: &t_buf,
                shape: &s2,
                strides: &st_transposed,
                offset: 0,
                dtype: DType::Complex128,
            })?,
            DType::Complex128,
        )?[0];
        // det(A^T) == det(A) = (1+2i)(2+i) - (3-i)(4i) = (0+5i) - (4+12i) = (-4, -7)
        assert!(det_t.sub(C64::new(-4.0, -7.0)).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn stress_eig_12x12_repeated_purely_imag_poorly_scaled_and_meta_all() -> FireResult<()> {
        // 1. 12x12 general non-symmetric complex matrix: check residual, trace, and determinant.
        let n12 = 12usize;
        let s12 = Shape::new(&[n12, n12]);
        let st12 = Strides::contiguous(&s12);
        let mut pairs12 = Vec::with_capacity(n12 * n12);
        let mut trace_a = C64::ZERO;
        for i in 0..n12 {
            for j in 0..n12 {
                let seed = (i * 31 + j * 17 + 5) as f64;
                let re = (seed * 0.73).sin() * 2.5 + if i == j { 0.4 * (i as f64) } else { 0.0 };
                let im = (seed * 1.19).cos() * 2.0;
                if i == j {
                    trace_a = trace_a.add(C64::new(re, im));
                }
                pairs12.push((re, im));
            }
        }
        let a12: Vec<C64> = pairs12.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b12 = c128_buf(&pairs12)?;
        let v12 = TensorView {
            buf: &b12,
            shape: &s12,
            strides: &st12,
            offset: 0,
            dtype: DType::Complex128,
        };
        let (w12_b, vec12_b) = run_eig(v12, true)?;
        let w12 = decode_c(&w12_b, DType::Complex128)?;
        let vec12 = decode_c(&vec12_b.expect("vec12"), DType::Complex128)?;
        verify_eig_residual(&a12, &w12, &vec12, n12, 1e-10);

        let sum_w = w12.iter().fold(C64::ZERO, |acc, &z| acc.add(z));
        assert!(sum_w.sub(trace_a).abs() < 1e-10, "trace mismatch");
        let prod_w = w12.iter().fold(C64::ONE, |acc, &z| acc.mul(z));
        let det12 = decode_c(&run_complex_det(v12)?, DType::Complex128)?[0];
        assert!(
            prod_w.sub(det12).abs() / det12.abs().max(1.0) < 1e-10,
            "det(A) vs prod(W) mismatch"
        );

        // 2. Rotated diagonalizable matrix with repeated eigenvalues (U diag(2, 2, -1+3i, -1+3i) U^H).
        let s4 = Shape::new(&[4, 4]);
        let st4 = Strides::contiguous(&s4);
        let seed_q = [
            (1.0, 0.5),
            (-0.5, 1.0),
            (0.25, -0.75),
            (1.5, 0.25),
            (0.5, -1.0),
            (2.0, 0.25),
            (-1.0, 0.5),
            (0.0, 1.0),
            (-0.75, 0.25),
            (0.5, 1.25),
            (1.5, -0.5),
            (-0.5, -1.0),
            (1.0, -0.5),
            (-1.0, 0.0),
            (0.5, 1.0),
            (2.0, -0.75),
        ];
        let b_sq = c128_buf(&seed_q)?;
        let (q4_b, _) = run_complex_qr(
            TensorView {
                buf: &b_sq,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::Complex128,
            },
            QrMode::Complete,
        )?;
        let q4 = decode_c(&q4_b, DType::Complex128)?;
        let q4h = conj_transpose(&q4, 4, 4);
        let mut diag4 = vec![C64::ZERO; 16];
        diag4[0] = C64::new(2.0, 0.0);
        diag4[5] = C64::new(2.0, 0.0);
        diag4[10] = C64::new(-1.0, 3.0);
        diag4[15] = C64::new(-1.0, 3.0);
        let rep_mat = matmul_c(&matmul_c(&q4, &diag4, 4, 4, 4), &q4h, 4, 4, 4);
        let rep_pairs: Vec<(f64, f64)> = rep_mat.iter().map(|z| (z.re, z.im)).collect();
        let rep_b = c128_buf(&rep_pairs)?;
        let (w_rep_b, v_rep_b) = run_eig(
            TensorView {
                buf: &rep_b,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        let w_rep = decode_c(&w_rep_b, DType::Complex128)?;
        let v_rep_buf = v_rep_b.expect("v_rep");
        let v_rep = decode_c(&v_rep_buf, DType::Complex128)?;
        verify_eig_residual(&rep_mat, &w_rep, &v_rep, 4, 1e-11);
        // Eigenvectors for diagonalizable repeated eigenvalues must remain full-rank.
        let det_v_rep = decode_c(
            &run_complex_det(TensorView {
                buf: &v_rep_buf,
                shape: &s4,
                strides: &st4,
                offset: 0,
                dtype: DType::Complex128,
            })?,
            DType::Complex128,
        )?[0];
        assert!(
            det_v_rep.abs() > 0.1,
            "repeated eigenvectors collapsed: det={det_v_rep:?}"
        );

        // 3. Purely imaginary 3x3 & poorly-scaled 3x3 (balancing check).
        let s3 = Shape::new(&[3, 3]);
        let st3 = Strides::contiguous(&s3);
        let imag_pairs = [
            (0.0, 0.0),
            (0.0, 2.0),
            (0.0, 0.0),
            (0.0, 2.0),
            (0.0, 0.0),
            (0.0, -1.0),
            (0.0, 0.0),
            (0.0, -1.0),
            (0.0, 0.0),
        ];
        let imag_c: Vec<C64> = imag_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b_im = c128_buf(&imag_pairs)?;
        let (wim, vim) = run_eig(
            TensorView {
                buf: &b_im,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        verify_eig_residual(
            &imag_c,
            &decode_c(&wim, DType::Complex128)?,
            &decode_c(&vim.expect("vim"), DType::Complex128)?,
            3,
            1e-11,
        );

        let scaled_pairs = [
            (1.0, 0.0),
            (1e6, 0.0),
            (0.0, 0.0),
            (1e-6, 0.0),
            (2.0, 1.0),
            (1e5, 0.0),
            (0.0, 0.0),
            (1e-5, 0.0),
            (-3.0, 0.5),
        ];
        let scaled_c: Vec<C64> = scaled_pairs.iter().map(|&(r, i)| C64::new(r, i)).collect();
        let b_sc = c128_buf(&scaled_pairs)?;
        let (wsc, vsc) = run_eig(
            TensorView {
                buf: &b_sc,
                shape: &s3,
                strides: &st3,
                offset: 0,
                dtype: DType::Complex128,
            },
            true,
        )?;
        verify_eig_residual(
            &scaled_c,
            &decode_c(&wsc, DType::Complex128)?,
            &decode_c(&vsc.expect("vsc"), DType::Complex128)?,
            3,
            1e-9,
        );

        // 4. Rank-deficient overdetermined lstsq (4x3 rank 2): empty residuals and rank == 2.
        let s43 = Shape::new(&[4, 3]);
        let st43 = Strides::contiguous(&s43);
        let rd_pairs = [
            (1.0, 1.0),
            (0.0, 1.0),
            (2.0, 2.0),
            (2.0, -1.0),
            (1.0, 0.0),
            (4.0, -2.0),
            (-1.0, 2.0),
            (1.0, 1.0),
            (-2.0, 4.0),
            (0.5, 0.5),
            (-1.0, 2.0),
            (1.0, 1.0),
        ];
        let rd_b = c128_buf(&rd_pairs)?;
        let sb4 = Shape::new(&[4]);
        let stb4 = Strides::contiguous(&sb4);
        let rhs4 = c128_buf(&[(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0), (2.0, -1.0)])?;
        let (_, res_rd, rank_rd, _) = run_complex_lstsq(
            TensorView {
                buf: &rd_b,
                shape: &s43,
                strides: &st43,
                offset: 0,
                dtype: DType::Complex128,
            },
            TensorView {
                buf: &rhs4,
                shape: &sb4,
                strides: &stb4,
                offset: 0,
                dtype: DType::Complex128,
            },
            None,
        )?;
        assert_eq!(rank_rd.copy_to_host_i64()?, vec![2]);
        assert_eq!(res_rd.byte_len(), 0);

        // 5. Device::Meta coverage across all 16 public entry points.
        let sm = Shape::new(&[2, 3, 3]);
        let stm = Strides::contiguous(&sm);
        let sp = Shape::new(&[2, 3]);
        let stp = Strides::contiguous(&sp);
        let m_c = meta::empty_output(&sm, DType::Complex64);
        let m_p = meta::empty_output(&sp, DType::I32);
        let vm = TensorView {
            buf: &m_c,
            shape: &sm,
            strides: &stm,
            offset: 0,
            dtype: DType::Complex64,
        };
        let vp = TensorView {
            buf: &m_p,
            shape: &sp,
            strides: &stp,
            offset: 0,
            dtype: DType::I32,
        };
        assert_eq!(run_complex_matmul(vm, vm)?.1.device(), Device::Meta);
        assert_eq!(run_eig(vm, true)?.0.device(), Device::Meta);
        assert_eq!(run_complex_cholesky(vm, false)?.device(), Device::Meta);
        assert_eq!(run_complex_lu_factor(vm)?.0.device(), Device::Meta);
        assert_eq!(run_complex_lu(vm)?.0.device(), Device::Meta);
        assert_eq!(
            run_complex_lu_solve(vm, vp, vm, true, true)?.device(),
            Device::Meta
        );
        assert_eq!(run_complex_solve(vm, vm, true)?.device(), Device::Meta);
        assert_eq!(
            run_complex_solve_triangular(vm, vm, true, true, false)?.device(),
            Device::Meta
        );
        assert_eq!(run_complex_inv(vm)?.device(), Device::Meta);
        assert_eq!(run_complex_inv_ex(vm)?.1.device(), Device::Meta);
        assert_eq!(run_complex_det(vm)?.device(), Device::Meta);
        let (msign, mlog) = run_complex_slogdet(vm)?;
        assert_eq!(msign.byte_len(), 2 * 8);
        assert_eq!(mlog.byte_len(), 2 * 4);
        assert_eq!(
            run_complex_qr(vm, QrMode::Reduced)?.0.device(),
            Device::Meta
        );
        let (mew, mev) = run_complex_eigh(vm, false)?;
        assert_eq!(mew.byte_len(), 2 * 3 * 4);
        assert_eq!(mev.byte_len(), 2 * 9 * 8);
        let (msu, mss, msvh) = run_complex_svd(vm, false)?;
        assert_eq!(msu.byte_len(), 2 * 9 * 8);
        assert_eq!(mss.byte_len(), 2 * 3 * 4);
        assert_eq!(msvh.byte_len(), 2 * 9 * 8);
        let (msol, mres, mrank, msv) = run_complex_lstsq(vm, vm, None)?;
        assert_eq!(msol.byte_len(), 2 * 9 * 8);
        assert_eq!(mres.byte_len(), 0);
        assert_eq!(mrank.byte_len(), 2 * 8);
        assert_eq!(msv.byte_len(), 2 * 3 * 4);

        Ok(())
    }

    #[test]
    fn complex_qr_real_diagonal_all_modes_and_shapes() -> FireResult<()> {
        let cases = [
            (
                "square_3x3",
                3,
                3,
                vec![
                    (1.2, -0.7),
                    (-0.5, 2.1),
                    (0.8, 1.3),
                    (-2.0, 0.4),
                    (1.5, -1.2),
                    (0.3, -0.9),
                    (0.6, 1.8),
                    (-1.1, -0.5),
                    (2.2, 0.7),
                ],
            ),
            (
                "tall_4x3",
                4,
                3,
                vec![
                    (1.0, 2.0),
                    (-0.5, 1.0),
                    (2.0, -1.5),
                    (0.0, -1.0),
                    (3.0, 0.5),
                    (-1.0, 2.0),
                    (2.5, 0.25),
                    (1.0, -2.0),
                    (0.5, 1.0),
                    (-1.5, 1.0),
                    (0.5, 1.5),
                    (2.0, 0.0),
                ],
            ),
            (
                "wide_3x5",
                3,
                5,
                (0..15)
                    .map(|idx| ((idx as f64) * 0.7 - 4.0, (idx as f64) * 0.45 - 2.5))
                    .collect(),
            ),
            (
                "row_1x3",
                1,
                3,
                vec![(-1.5, 2.0), (0.5, -1.25), (3.0, 0.75)],
            ),
            (
                "real_valued_2x2",
                2,
                2,
                vec![(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)],
            ),
        ];

        for (dtype, tol) in [(DType::Complex64, 1e-5), (DType::Complex128, 1e-11)] {
            for (name, m, n, pairs) in &cases {
                let m = *m;
                let n = *n;
                let k = m.min(n);
                let shape = Shape::new(&[m, n]);
                let strides = Strides::contiguous(&shape);
                let buf = if dtype == DType::Complex64 {
                    c64_buf(pairs)?
                } else {
                    c128_buf(pairs)?
                };
                let a_c: Vec<C64> = if dtype == DType::Complex64 {
                    pairs
                        .iter()
                        .map(|&(r, i)| C64::new((r as f32) as f64, (i as f32) as f64))
                        .collect()
                } else {
                    pairs.iter().map(|&(r, i)| C64::new(r, i)).collect()
                };
                let view = TensorView {
                    buf: &buf,
                    shape: &shape,
                    strides: &strides,
                    offset: 0,
                    dtype,
                };

                let (q_red_b, r_red_b) = run_complex_qr(view, QrMode::Reduced)?;
                let q_red = decode_c(&q_red_b, dtype)?;
                let r_red = decode_c(&r_red_b, dtype)?;
                assert!(
                    max_diff(&matmul_c(&q_red, &r_red, m, k, n), &a_c) < tol,
                    "{name} ({dtype}) Reduced Q@R != A"
                );
                assert!(
                    max_diff(
                        &matmul_c(&conj_transpose(&q_red, m, k), &q_red, k, m, k),
                        &eye_c(k)
                    ) < tol,
                    "{name} ({dtype}) Reduced Q^H@Q != I"
                );

                let (q_cmp_b, r_cmp_b) = run_complex_qr(view, QrMode::Complete)?;
                let q_cmp = decode_c(&q_cmp_b, dtype)?;
                let r_cmp = decode_c(&r_cmp_b, dtype)?;
                assert!(
                    max_diff(&matmul_c(&q_cmp, &r_cmp, m, m, n), &a_c) < tol,
                    "{name} ({dtype}) Complete Q@R != A"
                );
                assert!(
                    max_diff(
                        &matmul_c(&conj_transpose(&q_cmp, m, m), &q_cmp, m, m, m),
                        &eye_c(m)
                    ) < tol,
                    "{name} ({dtype}) Complete Q^H@Q != I"
                );

                let (q_r_b, r_only_b) = run_complex_qr(view, QrMode::R)?;
                assert_eq!(q_r_b.byte_len(), 0);
                let r_only = decode_c(&r_only_b, dtype)?;

                for i in 0..k {
                    let dr = r_red[i * n + i];
                    let dc = r_cmp[i * n + i];
                    let do_ = r_only[i * n + i];
                    assert_eq!(dr.im, 0.0, "{name} ({dtype}) Reduced R[{i},{i}].im != 0");
                    assert_eq!(dc.im, 0.0, "{name} ({dtype}) Complete R[{i},{i}].im != 0");
                    assert_eq!(do_.im, 0.0, "{name} ({dtype}) R-mode R[{i},{i}].im != 0");
                    assert!(dr.re >= 0.0 && dc.re >= 0.0 && do_.re >= 0.0);
                }
                assert!(max_diff(&r_only, &r_red) == 0.0);
                assert!(max_diff(&r_cmp[..k * n], &r_red) == 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn complex_lu_det_slogdet_inv_ex_nan_propagation() -> FireResult<()> {
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);

        // Direct LU pivot check on [[0, 1], [NaN, 1]]: NaN must be pivoted and propagated.
        let a1_c = [C64::ZERO, C64::ONE, C64::new(f64::NAN, 0.0), C64::ONE];
        let (lu1, piv1, _) = lu_factor_complex_single(&a1_c, 2, 2);
        assert_eq!(piv1[0], 2);
        assert!(lu1[0].is_nan() && lu1[3].is_nan());

        let nan_cases: [(&str, [(f64, f64); 4]); 4] = [
            (
                "nan_below_zero_pivot",
                [(0.0, 0.0), (1.0, 0.0), (f64::NAN, 0.0), (1.0, 0.0)],
            ),
            (
                "nan_off_diag_zero_col",
                [(0.0, 0.0), (f64::NAN, 0.0), (0.0, 0.0), (1.0, 0.0)],
            ),
            (
                "imag_nan_below_zero_pivot",
                [(0.0, 0.0), (1.0, 0.0), (0.0, f64::NAN), (1.0, 0.0)],
            ),
            (
                "inf_elimination_nan_pivot",
                [
                    (1.0, 0.0),
                    (f64::INFINITY, 0.0),
                    (1.0, 0.0),
                    (f64::INFINITY, 0.0),
                ],
            ),
        ];

        for dtype in [DType::Complex64, DType::Complex128] {
            let real_dt = dtype.real_dtype();
            for (name, pairs) in &nan_cases {
                let buf = if dtype == DType::Complex64 {
                    c64_buf(pairs)?
                } else {
                    c128_buf(pairs)?
                };
                let view = TensorView {
                    buf: &buf,
                    shape: &s2,
                    strides: &st2,
                    offset: 0,
                    dtype,
                };

                let det = decode_c(&run_complex_det(view)?, dtype)?[0];
                assert!(
                    det.is_nan(),
                    "{name} ({dtype}): expected NaN det, got {det:?}"
                );

                let (sign_b, log_b) = run_complex_slogdet(view)?;
                let sign = decode_c(&sign_b, dtype)?[0];
                let logabs = decode_real(&log_b, real_dt)?[0];
                assert!(
                    sign.is_nan() && logabs.is_nan(),
                    "{name} ({dtype}): expected (NaN, NaN) slogdet, got ({sign:?}, {logabs:?})"
                );

                let (inv_b, info_b) = run_complex_inv_ex(view)?;
                let inv = decode_c(&inv_b, dtype)?;
                let info = info_b.copy_to_host_i32()?[0];
                assert_eq!(info, 0, "{name} ({dtype}): expected info == 0");
                for (idx, z) in inv.iter().enumerate() {
                    assert!(
                        z.is_nan() && !z.re.is_infinite() && !z.im.is_infinite(),
                        "{name} ({dtype}): inv[{idx}] expected NaN (not inf), got {z:?}"
                    );
                }
            }
        }
        Ok(())
    }
}
