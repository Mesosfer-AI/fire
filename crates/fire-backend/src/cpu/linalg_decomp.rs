//! Pure-Rust batched `F32`/`F64` linear algebra decompositions and solvers (`qr`, `svd`,
//! `cholesky`, `lu`, `lu_factor`, `lu_solve`, `solve`, `solve_triangular`, `inv`, `eigh`,
//! `det`, `slogdet`, `lstsq`).
//!
//! All numerical factorizations execute internally in 64-bit IEEE-754 (`f64`) precision for
//! rock-solid stability across both `DType::F32` and `DType::F64` inputs, then encode outputs
//! back in the input tensor's dtype.

use fire_alloc::PooledCpuBuffer;
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::{read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::{ensure_discrete_gpu_ready, upload_to_discrete_gpu};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_meta_op, unsupported_device_err, StorageBuffer, TensorView,
};

/// Factor return mode for [`run_qr`], matching `torch.linalg.qr(..., mode=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QrMode {
    /// Reduced QR: `Q [..., M, K]`, `R [..., K, N]` where `K = min(M, N)`.
    Reduced,
    /// Complete QR: `Q [..., M, M]`, `R [..., M, N]`.
    Complete,
    /// R-only QR: `Q [0]`, `R [..., K, N]` where `K = min(M, N)`.
    R,
}

/// Backend buffers returned by [`run_svd`].
pub struct SvdBackendOutput {
    pub u: (Shape, StorageBuffer),
    pub s: (Shape, StorageBuffer),
    pub vh: (Shape, StorageBuffer),
}

/// Backend buffers returned by [`run_lu`].
pub struct LuBackendOutput {
    pub p: (Shape, StorageBuffer),
    pub l: (Shape, StorageBuffer),
    pub u: (Shape, StorageBuffer),
}

/// Backend buffers returned by [`run_solve`].
pub struct SolveBackendOutput {
    pub solution: (Shape, StorageBuffer),
    pub lu: (Shape, StorageBuffer),
    pub pivots: (Shape, StorageBuffer),
}

/// Backend buffers returned by [`run_det`].
pub struct DetBackendOutput {
    pub det: (Shape, StorageBuffer),
    pub lu: (Shape, StorageBuffer),
    pub pivots: (Shape, StorageBuffer),
}

/// Backend buffers returned by [`run_slogdet`].
pub struct SlogdetBackendOutput {
    pub sign: (Shape, StorageBuffer),
    pub logabsdet: (Shape, StorageBuffer),
    pub lu: (Shape, StorageBuffer),
    pub pivots: (Shape, StorageBuffer),
}

/// Backend buffers returned by [`run_lstsq`].
pub struct LstsqBackendOutput {
    pub solution: (Shape, StorageBuffer),
    pub residuals: (Shape, StorageBuffer),
    pub rank: (Shape, StorageBuffer),
    pub singular_values: (Shape, StorageBuffer),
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
// Shared validation, shape, and buffer conversion helpers
// ---------------------------------------------------------------------------

#[inline]
fn ensure_linalg_float(dtype: DType, op: &str) -> FireResult<()> {
    if matches!(dtype, DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32 or F64 dtype, got {dtype}"
        )))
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

/// NumPy / PyTorch vector-RHS detection for `solve` and `lstsq`.
#[inline]
pub fn is_vector_rhs(a_dims: &[usize], b_dims: &[usize]) -> bool {
    let a_rank = a_dims.len();
    let b_rank = b_dims.len();
    b_rank == 1 || (a_rank >= 2 && a_rank - 1 == b_rank && b_dims == &a_dims[..a_rank - 1])
}

fn parse_uplo(uplo: char, op: &str) -> FireResult<bool> {
    match uplo {
        'L' | 'l' => Ok(false),
        'U' | 'u' => Ok(true),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: expected uplo 'L' or 'U', got '{other}'"
        ))),
    }
}

fn read_cpu_view_f64(view: TensorView<'_>, op: &str) -> FireResult<Vec<f64>> {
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
            out.push(read_f64_at(bytes, view.dtype, elem)?);
        }
    } else {
        for flat in 0..numel {
            let elem = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_f64_at(bytes, view.dtype, elem)?);
        }
    }
    Ok(out)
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

fn read_any_view_f64(view: TensorView<'_>, op: &str) -> FireResult<Vec<f64>> {
    match view.device() {
        Device::Cpu => read_cpu_view_f64(view, op),
        Device::Igpu => {
            let host = host_copy_buffer(view)?;
            read_cpu_view_f64(rebind_view(view, &host), op)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            ensure_discrete_gpu_ready(dev)?;
            let host = host_copy_buffer(view)?;
            read_cpu_view_f64(rebind_view(view, &host), op)
        }
        dev => Err(unsupported_device_err(dev)),
    }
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

fn encode_f64_cpu_buf(dtype: DType, vals: &[f64], op: &str) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_byte_len(vals.len(), dtype, op)?;
    let mut out = cpu_pool().alloc_zeroed(byte_len)?;
    if vals.is_empty() {
        return Ok(out);
    }
    match dtype {
        DType::F64 => {
            let dst = out.as_mut_slice();
            for (idx, &v) in vals.iter().enumerate() {
                let off = idx * 8;
                dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
            }
        }
        DType::F32 => {
            let dst = out.as_f32_mut_slice();
            for (d, &v) in dst.iter_mut().zip(vals) {
                *d = v as f32;
            }
        }
        _ => {
            let dst = out.as_mut_slice();
            for (idx, &v) in vals.iter().enumerate() {
                write_f64_at(dst, dtype, idx, v)?;
            }
        }
    }
    Ok(out)
}

fn encode_f64_to_device(
    device: Device,
    dtype: DType,
    vals: &[f64],
    op: &str,
) -> FireResult<StorageBuffer> {
    let cpu_buf = encode_f64_cpu_buf(dtype, vals, op)?;
    upload_cpu_buf_to_device(device, cpu_buf)
}

fn encode_i32_to_device(device: Device, vals: &[i32], op: &str) -> FireResult<StorageBuffer> {
    let byte_len = checked_byte_len(vals.len(), DType::I32, op)?;
    let mut cpu_buf = cpu_pool().alloc_zeroed(byte_len)?;
    if !vals.is_empty() {
        cpu_buf.as_i32_mut_slice().copy_from_slice(vals);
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

// ---------------------------------------------------------------------------
// Core single-matrix f64 numerical algorithms
// ---------------------------------------------------------------------------

/// Overflow/underflow-safe Euclidean norm of a slice (Blue's / LAPACK `dnrm2` style).
fn norm2(x: &[f64]) -> f64 {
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

/// Householder QR on a single `m x n` row-major matrix `a` using LAPACK `dgeqrf` / `dlarfg`
/// sign convention (`alpha = if x0 >= 0.0 { -norm } else { norm }`).
///
/// Returns `(q_opt, r)` where:
/// - `QrMode::Reduced`: `Q [m, k]`, `R [k, n]`
/// - `QrMode::Complete`: `Q [m, m]`, `R [m, n]`
/// - `QrMode::R`: `Q []`, `R [k, n]`
fn qr_single(a: &[f64], m: usize, n: usize, mode: QrMode) -> (Vec<f64>, Vec<f64>) {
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

    // Working copy of A (`m x n`), overwritten in place with R in upper triangle and
    // Householder reflector tails below the diagonal.
    let mut work = a.to_vec();
    let mut taus = vec![0.0f64; k];
    let mut col_tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        col_tail.clear();
        for i in (j + 1)..m {
            col_tail.push(work[i * n + j]);
        }
        let tail_norm = norm2(&col_tail);
        if tail_norm == 0.0 {
            taus[j] = 0.0;
            continue;
        }
        let full_norm = x0.hypot(tail_norm);
        // LAPACK `dlarfg` sign convention: beta = -copysign(norm, x0)
        let alpha = if x0 >= 0.0 { -full_norm } else { full_norm };
        let tau = (alpha - x0) / alpha;
        let denom = x0 - alpha;
        taus[j] = tau;
        work[j * n + j] = alpha;
        for i in (j + 1)..m {
            work[i * n + j] /= denom;
        }

        // Apply H_j = I - tau * v * v^T from the left to trailing columns (j+1)..n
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

    // Extract clean upper-triangular R of shape `r_rows x n`.
    let mut r_mat = vec![0.0f64; r_rows * n];
    for i in 0..r_rows {
        for col in i..n {
            r_mat[i * n + col] = work[i * n + col];
        }
    }

    if mode == QrMode::R {
        return (Vec::new(), r_mat);
    }

    // Accumulate Q (`m x q_cols`) by applying H_j in reverse order to I[:, :q_cols] (`dorgqr`).
    let mut q_mat = vec![0.0f64; m * q_cols];
    for i in 0..m.min(q_cols) {
        q_mat[i * q_cols + i] = 1.0;
    }

    for j in (0..k).rev() {
        let tau = taus[j];
        if tau == 0.0 {
            continue;
        }
        for col in j..q_cols {
            let mut dot = q_mat[j * q_cols + col];
            for i in (j + 1)..m {
                dot += work[i * n + j] * q_mat[i * q_cols + col];
            }
            let s = tau * dot;
            q_mat[j * q_cols + col] -= s;
            for i in (j + 1)..m {
                q_mat[i * q_cols + col] -= s * work[i * n + j];
            }
        }
    }

    (q_mat, r_mat)
}

/// One-sided Hestenes-Jacobi SVD on a square `n x n` row-major matrix `mat`.
/// Returns `(u [n, n], s [n], vh [n, n])` with `s` sorted descending (`s >= 0`) and
/// orthonormal `u`, `vh` such that `u @ diag(s) @ vh == mat`.
fn svd_square_jacobi(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let v = mat[0];
        if v.is_nan() {
            return (vec![f64::NAN], vec![f64::NAN], vec![f64::NAN]);
        }
        if v >= 0.0 {
            return (vec![1.0], vec![v], vec![1.0]);
        }
        return (vec![1.0], vec![-v], vec![-1.0]);
    }

    let mut max_abs = 0.0f64;
    for &x in mat {
        if !x.is_finite() {
            return (
                vec![f64::NAN; n * n],
                vec![f64::NAN; n],
                vec![f64::NAN; n * n],
            );
        }
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return (eye.clone(), vec![0.0f64; n], eye);
    }

    let mut b: Vec<f64> = mat.iter().map(|&x| x / max_abs).collect();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    const MAX_SWEEPS: usize = 64;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                let thresh = TOL * alpha.sqrt() * beta.sqrt();
                if gamma.abs() <= thresh {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + zeta.hypot(1.0))
                } else {
                    -1.0 / (-zeta + zeta.hypot(1.0))
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..n {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = c * bp - s * bq;
                    b[i * n + q] = s * bp + c * bq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    // Column norms give scaled singular values.
    let mut norms = vec![0.0f64; n];
    let mut col_buf = vec![0.0f64; n];
    for j in 0..n {
        for i in 0..n {
            col_buf[i] = b[i * n + j];
        }
        norms[j] = norm2(&col_buf);
    }

    // Sort indices in descending order of singular value.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_idx, &b_idx| norms[b_idx].total_cmp(&norms[a_idx]));

    let mut s_vals = vec![0.0f64; n];
    let mut u_mat = vec![0.0f64; n * n];
    let mut vh_mat = vec![0.0f64; n * n];

    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        s_vals[new_col] = sig * max_abs;
        // Row `new_col` of Vh is column `old_col` of V.
        for i in 0..n {
            vh_mat[new_col * n + i] = v[i * n + old_col];
        }
    }

    // Build orthonormal U columns with two-pass Modified Gram-Schmidt and nullspace completion
    // for zero/numerically-zero singular values.
    for (new_col, &old_col) in order.iter().enumerate() {
        let sig = norms[old_col];
        let mut candidate = vec![0.0f64; n];
        let mut accepted = false;
        if sig > 0.0 {
            let inv_sig = 1.0 / sig;
            for i in 0..n {
                candidate[i] = b[i * n + old_col] * inv_sig;
            }
            for _pass in 0..2 {
                for prev in 0..new_col {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += u_mat[i * n + prev] * candidate[i];
                    }
                    for i in 0..n {
                        candidate[i] -= dot * u_mat[i * n + prev];
                    }
                }
            }
            let rn = norm2(&candidate);
            if rn > 0.5 {
                let inv_rn = 1.0 / rn;
                for i in 0..n {
                    u_mat[i * n + new_col] = candidate[i] * inv_rn;
                }
                accepted = true;
            }
        }
        if !accepted {
            // Pick standard basis vector with maximal projection onto the orthogonal complement.
            let mut best_norm = -1.0f64;
            let mut best_vec = vec![0.0f64; n];
            for basis in 0..n {
                candidate.fill(0.0);
                candidate[basis] = 1.0;
                for _pass in 0..2 {
                    for prev in 0..new_col {
                        let mut dot = 0.0f64;
                        for i in 0..n {
                            dot += u_mat[i * n + prev] * candidate[i];
                        }
                        for i in 0..n {
                            candidate[i] -= dot * u_mat[i * n + prev];
                        }
                    }
                }
                let rn = norm2(&candidate);
                if rn > best_norm {
                    best_norm = rn;
                    best_vec.copy_from_slice(&candidate);
                }
            }
            if best_norm > 0.0 {
                let inv_rn = 1.0 / best_norm;
                for i in 0..n {
                    u_mat[i * n + new_col] = best_vec[i] * inv_rn;
                }
            } else {
                u_mat[new_col * n + new_col] = 1.0;
            }
        }
    }

    (u_mat, s_vals, vh_mat)
}

/// Canonicalizes SVD singular vector signs: for each `j in 0..k`, ensures the largest-magnitude
/// element in column `j` of `U` is non-negative by simultaneously negating column `j` of `U`
/// and row `j` of `Vh`. This preserves `U @ diag(S) @ Vh == A` and keeps `(U, Vh)` smooth under
/// small input perturbations.
fn canonicalize_svd_signs(
    u: &mut [f64],
    m: usize,
    u_cols: usize,
    vh: &mut [f64],
    vh_rows: usize,
    n: usize,
    k: usize,
) {
    for j in 0..k {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for i in 0..m {
                u[i * u_cols + j] = -u[i * u_cols + j];
            }
            for col in 0..n {
                vh[j * n + col] = -vh[j * n + col];
            }
        }
    }
    for j in k..u_cols {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for i in 0..m {
            let val = u[i * u_cols + j];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for i in 0..m {
                u[i * u_cols + j] = -u[i * u_cols + j];
            }
        }
    }
    for j in k..vh_rows {
        let mut max_abs = -1.0f64;
        let mut max_val = 0.0f64;
        for col in 0..n {
            let val = vh[j * n + col];
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
                max_val = val;
            }
        }
        if max_val < 0.0 {
            for col in 0..n {
                vh[j * n + col] = -vh[j * n + col];
            }
        }
    }
}

/// SVD on a single `m x n` matrix with `m >= n`.
fn svd_tall_single(
    a: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
    compute_uv: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n);
    let u_cols = if full_matrices { m } else { n };
    if n == 0 {
        let mut u = Vec::new();
        if compute_uv && full_matrices {
            u = vec![0.0f64; m * m];
            for i in 0..m {
                u[i * m + i] = 1.0;
            }
        }
        return (u, Vec::new(), Vec::new());
    }

    if m == n {
        let (mut u, s, mut vh) = svd_square_jacobi(a, n);
        if !compute_uv {
            return (Vec::new(), s, Vec::new());
        }
        canonicalize_svd_signs(&mut u, m, n, &mut vh, n, n, n);
        return (u, s, vh);
    }

    // QR pre-reduction: A = Q @ [R_sq; 0] with R_sq [n, n]
    let qr_mode = if !compute_uv {
        QrMode::R
    } else if full_matrices {
        QrMode::Complete
    } else {
        QrMode::Reduced
    };
    let (q, r) = qr_single(a, m, n, qr_mode);
    // Top n x n block of R (for Complete mode R has m rows, top n rows are R_sq)
    let r_sq = &r[..n * n];
    let (u_r, s, mut vh) = svd_square_jacobi(r_sq, n);
    if !compute_uv {
        return (Vec::new(), s, Vec::new());
    }

    // U[:, :n] = Q[:, :n] @ U_r; if full_matrices, U[:, n:] = Q[:, n:]
    let mut u = vec![0.0f64; m * u_cols];
    for i in 0..m {
        for col in 0..n {
            let mut sum = 0.0f64;
            for l in 0..n {
                sum += q[i * u_cols + l] * u_r[l * n + col];
            }
            u[i * u_cols + col] = sum;
        }
        if full_matrices {
            for col in n..m {
                u[i * u_cols + col] = q[i * u_cols + col];
            }
        }
    }
    canonicalize_svd_signs(&mut u, m, u_cols, &mut vh, n, n, n);
    (u, s, vh)
}

/// General single-matrix SVD handling both `m >= n` and `m < n`.
fn svd_single(
    a: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
    compute_uv: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m >= n {
        return svd_tall_single(a, m, n, full_matrices, compute_uv);
    }
    // Wide matrix (`m < n`): compute SVD of A^T (`n x m`), then transpose factors back.
    let mut at = vec![0.0f64; n * m];
    for i in 0..m {
        for j in 0..n {
            at[j * m + i] = a[i * n + j];
        }
    }
    let (u_t, s, vh_t) = svd_tall_single(&at, n, m, full_matrices, compute_uv);
    if !compute_uv {
        return (Vec::new(), s, Vec::new());
    }
    let vh_rows = if full_matrices { n } else { m };
    // U = Vh_t^T (`m x m`)
    let mut u = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            u[i * m + j] = vh_t[j * m + i];
        }
    }
    // Vh = U_t^T (`vh_rows x n`) where U_t is `n x vh_rows`
    let mut vh = vec![0.0f64; vh_rows * n];
    for i in 0..vh_rows {
        for j in 0..n {
            vh[i * n + j] = u_t[j * vh_rows + i];
        }
    }
    canonicalize_svd_signs(&mut u, m, m, &mut vh, vh_rows, n, m);
    (u, s, vh)
}

/// Cholesky decomposition on a single `n x n` symmetric positive-definite matrix.
/// Reads ONLY the lower triangle when `upper == false`, or ONLY the upper triangle when `upper == true`.
fn cholesky_single(a: &[f64], n: usize, upper: bool, batch_idx: usize) -> FireResult<Vec<f64>> {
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
                return Err(FireError::InvalidArgument(format!(
                    "cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {j}, pivot={diag})"
                )));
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
                return Err(FireError::InvalidArgument(format!(
                    "cholesky: matrix at batch index {batch_idx} is not positive-definite \
                     (non-positive minor at leading index {i}, pivot={diag})"
                )));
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
    Ok(out)
}

/// Partial-pivoting LU factorization (`P @ L @ U = A`, LAPACK `dgetrf` convention) on `m x n`.
/// Returns `(lu [m, n], pivots_1based [min(m, n)], swap_count)`.
fn lu_factor_single(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<i32>, usize) {
    let k = m.min(n);
    let mut lu = a.to_vec();
    let mut pivots = vec![0i32; k];
    let mut swaps = 0usize;

    for j in 0..k {
        let mut best_row = j;
        let mut best_abs = lu[j * n + j].abs();
        for i in (j + 1)..m {
            let cand = lu[i * n + j].abs();
            if cand > best_abs {
                best_abs = cand;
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
        if diag != 0.0 {
            for i in (j + 1)..m {
                let lij = lu[i * n + j] / diag;
                lu[i * n + j] = lij;
                for c in (j + 1)..n {
                    lu[i * n + c] -= lij * lu[j * n + c];
                }
            }
        }
    }

    (lu, pivots, swaps)
}

/// Unpacks `(LU [m, n], pivots_1based [k])` into `(P [m, m], L [m, k], U [k, n])` such that
/// `P @ L @ U == A`.
fn lu_unpack_single(
    lu: &[f64],
    pivots: &[i32],
    m: usize,
    n: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let mut perm: Vec<usize> = (0..m).collect();
    for (j, &p1) in pivots.iter().enumerate() {
        let p = (p1 - 1) as usize;
        if p < m && p != j {
            perm.swap(j, p);
        }
    }
    let mut p_mat = vec![0.0f64; m * m];
    for (col, &row) in perm.iter().enumerate() {
        p_mat[row * m + col] = 1.0;
    }

    let mut l_mat = vec![0.0f64; m * k];
    for i in 0..m {
        for j in 0..k {
            if i == j {
                l_mat[i * k + j] = 1.0;
            } else if i > j {
                l_mat[i * k + j] = lu[i * n + j];
            }
        }
    }

    let mut u_mat = vec![0.0f64; k * n];
    for i in 0..k {
        for j in i..n {
            u_mat[i * n + j] = lu[i * n + j];
        }
    }

    (p_mat, l_mat, u_mat)
}

/// Solves a square linear system using packed LU (`lu [n, n]`, 1-based `pivots [n]`) on RHS `b`.
/// - `left = true, adjoint = false`: `A X = B` (`B [n, nrhs]`)
/// - `left = true, adjoint = true`: `A^T X = B` (`B [n, nrhs]`)
/// - `left = false, adjoint = false`: `X A = B` (`B [m, n]`)
/// - `left = false, adjoint = true`: `X A^T = B` (`B [m, n]`)
fn lu_solve_single(
    lu: &[f64],
    pivots: &[i32],
    b: &[f64],
    opts: LuSolveOpts,
    op: &str,
) -> FireResult<Vec<f64>> {
    let LuSolveOpts {
        n,
        b_rows,
        b_cols,
        left,
        adjoint,
        batch_idx,
    } = opts;
    // Validate pivots and singularity up front.
    for (j, &p1) in pivots.iter().enumerate() {
        if p1 < 1 || (p1 as usize) > n {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pivot[{j}] = {p1} out of range 1..={n} at batch index {batch_idx}"
            )));
        }
        let diag = lu[j * n + j];
        if diag == 0.0 || !diag.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: singular matrix at batch index {batch_idx} (zero or non-finite pivot at index {j})"
            )));
        }
    }

    if !left {
        // X A = B  <=>  A^T X^T = B^T
        // X A^T = B  <=>  A X^T = B^T
        let mut bt = vec![0.0f64; n * b_rows];
        for r in 0..b_rows {
            for c in 0..n {
                bt[c * b_rows + r] = b[r * n + c];
            }
        }
        let xt = lu_solve_single(
            lu,
            pivots,
            &bt,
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
        let mut x = vec![0.0f64; b_rows * n];
        for r in 0..b_rows {
            for c in 0..n {
                x[r * n + c] = xt[c * b_rows + r];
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
        // 1. Apply P^T: swap rows j and pivots[j]-1 in forward order
        for (j, &p1) in pivots.iter().enumerate() {
            let p = (p1 - 1) as usize;
            if p != j {
                for c in 0..nrhs {
                    x.swap(j * nrhs + c, p * nrhs + c);
                }
            }
        }
        // 2. Forward solve L Y = P^T B (L unit lower-triangular)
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
        // 3. Back solve U X = Y (U upper-triangular)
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
    } else {
        // A^T X = U^T L^T P^T X = B
        // 1. Forward solve U^T Z = B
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
        // 2. Back solve L^T Y = Z (L^T unit upper-triangular)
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
        // 3. Apply P: swap rows j and pivots[j]-1 in reverse order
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

/// Triangular solve on a single pair `(A [n, n], B [b_rows, b_cols])`.
fn solve_triangular_single(a: &[f64], b: &[f64], opts: TriSolveOpts) -> FireResult<Vec<f64>> {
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
            if d == 0.0 || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "solve_triangular: singular triangular matrix at batch index {batch_idx} \
                     (diagonal[{i}] = {d})"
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
            // Lower triangular: A X = B
            for i in 0..n {
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in 0..i {
                        sum -= a[i * n + k] * x[k * nrhs + c];
                    }
                    x[i * nrhs + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[i * n + i]
                    };
                }
            }
        } else {
            // Upper triangular: A X = B
            for i in (0..n).rev() {
                for c in 0..nrhs {
                    let mut sum = x[i * nrhs + c];
                    for k in (i + 1)..n {
                        sum -= a[i * n + k] * x[k * nrhs + c];
                    }
                    x[i * nrhs + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[i * n + i]
                    };
                }
            }
        }
    } else {
        // Right solve: X A = B (`X` and `B` have shape `m x n`)
        let m = b_rows;
        if !upper {
            // A lower triangular => solve columns from n-1 down to 0
            for r in 0..m {
                for c in (0..n).rev() {
                    let mut sum = x[r * n + c];
                    for k in (c + 1)..n {
                        sum -= x[r * n + k] * a[k * n + c];
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[c * n + c]
                    };
                }
            }
        } else {
            // A upper triangular => solve columns from 0 up to n-1
            for r in 0..m {
                for c in 0..n {
                    let mut sum = x[r * n + c];
                    for k in 0..c {
                        sum -= x[r * n + k] * a[k * n + c];
                    }
                    x[r * n + c] = if unitriangular {
                        sum
                    } else {
                        sum / a[c * n + c]
                    };
                }
            }
        }
    }

    Ok(x)
}

/// Cyclic Jacobi symmetric eigendecomposition reading ONLY lower (`upper == false`) or upper
/// (`upper == true`) triangle of `a [n, n]`. Returns ascending eigenvalues `w [n]` and
/// orthonormal eigenvectors `v [n, n]` (`A = V @ diag(w) @ V^T`).
fn eigh_single(a: &[f64], n: usize, upper: bool, compute_v: bool) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        let val = a[0];
        let v = if compute_v {
            vec![if val.is_nan() { f64::NAN } else { 1.0 }]
        } else {
            Vec::new()
        };
        return (vec![val], v);
    }

    // Symmetrize reading ONLY the requested triangle.
    let mut s = vec![0.0f64; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let diag = a[i * n + i];
        if !diag.is_finite() {
            return (
                vec![f64::NAN; n],
                if compute_v {
                    vec![f64::NAN; n * n]
                } else {
                    Vec::new()
                },
            );
        }
        s[i * n + i] = diag;
        max_abs = max_abs.max(diag.abs());
        for j in (i + 1)..n {
            let val = if upper { a[i * n + j] } else { a[j * n + i] };
            if !val.is_finite() {
                return (
                    vec![f64::NAN; n],
                    if compute_v {
                        vec![f64::NAN; n * n]
                    } else {
                        Vec::new()
                    },
                );
            }
            s[i * n + j] = val;
            s[j * n + i] = val;
            max_abs = max_abs.max(val.abs());
        }
    }

    if max_abs == 0.0 {
        let mut v = Vec::new();
        if compute_v {
            v = vec![0.0f64; n * n];
            for i in 0..n {
                v[i * n + i] = 1.0;
            }
        }
        return (vec![0.0f64; n], v);
    }

    for x in &mut s {
        *x /= max_abs;
    }

    let mut v = if compute_v {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        eye
    } else {
        Vec::new()
    };

    const MAX_SWEEPS: usize = 100;
    const TOL: f64 = 1e-15;

    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s[p * n + q];
                let app = s[p * n + p];
                let aqq = s[q * n + q];
                let thresh = TOL * (app.abs() + aqq.abs()).max(1e-300);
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

                if compute_v {
                    for r in 0..n {
                        let vrp = v[r * n + p];
                        let vrq = v[r * n + q];
                        v[r * n + p] = vrp - sn * (vrq + rho * vrp);
                        v[r * n + q] = vrq + sn * (vrp - rho * vrq);
                    }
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
    for (new_idx, &old_idx) in order.iter().enumerate() {
        w[new_idx] = s[old_idx * n + old_idx] * max_abs;
    }

    if !compute_v {
        return (w, Vec::new());
    }

    let mut v_sorted = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        let mut max_c = -1.0f64;
        let mut max_val = 0.0f64;
        for r in 0..n {
            let val = v[r * n + old_col];
            let ab = val.abs();
            if ab > max_c {
                max_c = ab;
                max_val = val;
            }
        }
        let sign = if max_val < 0.0 { -1.0 } else { 1.0 };
        for r in 0..n {
            v_sorted[r * n + new_col] = sign * v[r * n + old_col];
        }
    }

    (w, v_sorted)
}

// ---------------------------------------------------------------------------
// Public batched dispatch entry points (CPU / iGPU host-fallback / Meta)
// ---------------------------------------------------------------------------

/// Dispatches batched Householder QR decomposition (`Q, R`) matching LAPACK `geqrf`.
pub fn run_qr(
    a: TensorView<'_>,
    mode: QrMode,
) -> FireResult<(Shape, StorageBuffer, Shape, StorageBuffer)> {
    ensure_linalg_float(a.dtype, "qr")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "qr")?;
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
            q_shape.clone(),
            meta::empty_output(&q_shape, a.dtype),
            r_shape.clone(),
            meta::empty_output(&r_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "qr")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("qr: matrix size overflow".into()))?;
    let q_numel = q_shape.checked_numel()?;
    let r_numel = r_shape.checked_numel()?;
    let q_mat_size = q_numel.checked_div(batch_count).unwrap_or(0);
    let r_mat_size = r_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_f64(a, "qr")?;
    let mut q_all = vec![0.0f64; q_numel];
    let mut r_all = vec![0.0f64; r_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (qb, rb) = qr_single(a_slice, m, n, mode);
        if mode != QrMode::R && q_mat_size > 0 {
            q_all[b * q_mat_size..(b + 1) * q_mat_size].copy_from_slice(&qb);
        }
        if r_mat_size > 0 {
            r_all[b * r_mat_size..(b + 1) * r_mat_size].copy_from_slice(&rb);
        }
    }

    let q_buf = encode_f64_to_device(dev, a.dtype, &q_all, "qr")?;
    let r_buf = encode_f64_to_device(dev, a.dtype, &r_all, "qr")?;
    record_device_op(dev);
    Ok((q_shape, q_buf, r_shape, r_buf))
}

/// Dispatches batched SVD (`U, S, Vh`) or singular-values-only (`compute_uv == false`).
pub fn run_svd(
    a: TensorView<'_>,
    full_matrices: bool,
    compute_uv: bool,
) -> FireResult<SvdBackendOutput> {
    let op = if compute_uv { "svd" } else { "svdvals" };
    ensure_linalg_float(a.dtype, op)?;
    let (batch, m, n) = require_matrix_shape(a.shape, op)?;
    let k = m.min(n);

    let u_shape = if compute_uv {
        shape_with_tail(batch, &[m, if full_matrices { m } else { k }])?
    } else {
        Shape::new(&[0])
    };
    let s_shape = shape_with_tail(batch, &[k])?;
    let vh_shape = if compute_uv {
        shape_with_tail(batch, &[if full_matrices { n } else { k }, n])?
    } else {
        Shape::new(&[0])
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(SvdBackendOutput {
            u: (u_shape.clone(), meta::empty_output(&u_shape, a.dtype)),
            s: (s_shape.clone(), meta::empty_output(&s_shape, a.dtype)),
            vh: (vh_shape.clone(), meta::empty_output(&vh_shape, a.dtype)),
        });
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, op)?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: matrix size overflow")))?;
    let u_numel = u_shape.checked_numel()?;
    let s_numel = s_shape.checked_numel()?;
    let vh_numel = vh_shape.checked_numel()?;
    let u_mat_size = u_numel.checked_div(batch_count).unwrap_or(0);
    let vh_mat_size = vh_numel.checked_div(batch_count).unwrap_or(0);

    let a_vals = read_any_view_f64(a, op)?;
    let mut u_all = vec![0.0f64; u_numel];
    let mut s_all = vec![0.0f64; s_numel];
    let mut vh_all = vec![0.0f64; vh_numel];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (ub, sb, vhb) = svd_single(a_slice, m, n, full_matrices, compute_uv);
        if compute_uv && u_mat_size > 0 {
            u_all[b * u_mat_size..(b + 1) * u_mat_size].copy_from_slice(&ub);
        }
        if k > 0 {
            s_all[b * k..(b + 1) * k].copy_from_slice(&sb);
        }
        if compute_uv && vh_mat_size > 0 {
            vh_all[b * vh_mat_size..(b + 1) * vh_mat_size].copy_from_slice(&vhb);
        }
    }

    let u_buf = encode_f64_to_device(dev, a.dtype, &u_all, op)?;
    let s_buf = encode_f64_to_device(dev, a.dtype, &s_all, op)?;
    let vh_buf = encode_f64_to_device(dev, a.dtype, &vh_all, op)?;
    record_device_op(dev);
    Ok(SvdBackendOutput {
        u: (u_shape, u_buf),
        s: (s_shape, s_buf),
        vh: (vh_shape, vh_buf),
    })
}

/// Dispatches batched Cholesky decomposition (`L` or `U = L^T`) rejecting non-PD inputs.
pub fn run_cholesky(a: TensorView<'_>, upper: bool) -> FireResult<(Shape, StorageBuffer)> {
    ensure_linalg_float(a.dtype, "cholesky")?;
    let (batch, n) = require_square_shape(a.shape, "cholesky")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "cholesky")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("cholesky: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "cholesky")?;
    let mut out_all = vec![0.0f64; out_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let fac = cholesky_single(a_slice, n, upper, b)?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&fac);
        }
    }

    let out_buf = encode_f64_to_device(dev, a.dtype, &out_all, "cholesky")?;
    record_device_op(dev);
    Ok((out_shape, out_buf))
}

/// Dispatches batched partial-pivoting LU factorization returning `(LU, pivots_1based_i32)`.
pub fn run_lu_factor(
    a: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer, Shape, StorageBuffer)> {
    ensure_linalg_float(a.dtype, "lu_factor")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "lu_factor")?;
    let k = m.min(n);
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(batch, &[k])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            lu_shape.clone(),
            meta::empty_output(&lu_shape, a.dtype),
            piv_shape.clone(),
            meta::empty_output(&piv_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "lu_factor")?;
    let mat_size = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("lu_factor: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "lu_factor")?;
    let mut lu_all = vec![0.0f64; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_single(a_slice, m, n);
        if mat_size > 0 {
            lu_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lu);
        }
        if k > 0 {
            piv_all[b * k..(b + 1) * k].copy_from_slice(&piv);
        }
    }

    let lu_buf = encode_f64_to_device(dev, a.dtype, &lu_all, "lu_factor")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "lu_factor")?;
    record_device_op(dev);
    Ok((lu_shape, lu_buf, piv_shape, piv_buf))
}

/// Dispatches batched unpacked LU factorization `(P, L, U)` satisfying `P @ L @ U == A`.
pub fn run_lu(a: TensorView<'_>) -> FireResult<LuBackendOutput> {
    ensure_linalg_float(a.dtype, "lu")?;
    let (batch, m, n) = require_matrix_shape(a.shape, "lu")?;
    let k = m.min(n);

    let p_shape = shape_with_tail(batch, &[m, m])?;
    let l_shape = shape_with_tail(batch, &[m, k])?;
    let u_shape = shape_with_tail(batch, &[k, n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(LuBackendOutput {
            p: (p_shape.clone(), meta::empty_output(&p_shape, a.dtype)),
            l: (l_shape.clone(), meta::empty_output(&l_shape, a.dtype)),
            u: (u_shape.clone(), meta::empty_output(&u_shape, a.dtype)),
        });
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "lu")?;
    let mat_in = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("lu: matrix size overflow".into()))?;
    let p_mat_size = m
        .checked_mul(m)
        .ok_or_else(|| FireError::InvalidArgument("lu: P matrix size overflow".into()))?;
    let l_mat_size = m
        .checked_mul(k)
        .ok_or_else(|| FireError::InvalidArgument("lu: L matrix size overflow".into()))?;
    let u_mat_size = k
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("lu: U matrix size overflow".into()))?;

    let a_vals = read_any_view_f64(a, "lu")?;
    let mut p_all = vec![0.0f64; p_shape.checked_numel()?];
    let mut l_all = vec![0.0f64; l_shape.checked_numel()?];
    let mut u_all = vec![0.0f64; u_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_in..(b + 1) * mat_in];
        let (lu, piv, _) = lu_factor_single(a_slice, m, n);
        let (pb, lb, ub) = lu_unpack_single(&lu, &piv, m, n);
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

    let p_buf = encode_f64_to_device(dev, a.dtype, &p_all, "lu")?;
    let l_buf = encode_f64_to_device(dev, a.dtype, &l_all, "lu")?;
    let u_buf = encode_f64_to_device(dev, a.dtype, &u_all, "lu")?;
    record_device_op(dev);
    Ok(LuBackendOutput {
        p: (p_shape, p_buf),
        l: (l_shape, l_buf),
        u: (u_shape, u_buf),
    })
}

/// Dispatches batched `lu_solve(LU, pivots, B, left, adjoint)` with batch broadcasting.
pub fn run_lu_solve(
    lu: TensorView<'_>,
    pivots: TensorView<'_>,
    b: TensorView<'_>,
    left: bool,
    adjoint: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(lu.device(), pivots.device(), "lu_solve")?;
    ensure_same_device(lu.device(), b.device(), "lu_solve")?;
    ensure_linalg_float(lu.dtype, "lu_solve")?;
    if lu.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lu_solve: LU dtype {} does not match B dtype {}",
            lu.dtype, b.dtype
        )));
    }
    if pivots.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "lu_solve: pivots must have dtype I32, got {}",
            pivots.dtype
        )));
    }

    let (lu_batch, n) = require_square_shape(lu.shape, "lu_solve")?;
    let expected_piv = shape_with_tail(lu_batch, &[n])?;
    if pivots.shape != &expected_piv {
        return Err(FireError::ShapeMismatch(format!(
            "lu_solve: expected pivots shape {expected_piv}, got {}",
            pivots.shape
        )));
    }
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "lu_solve")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "lu_solve(left=true): A has size {n}x{n}, but B has shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "lu_solve(left=false): A has size {n}x{n}, but B has shape {}",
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
        return Ok((out_shape.clone(), meta::empty_output(&out_shape, lu.dtype)));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let lu_st = Strides::contiguous(&lu_batch_shape).expand(&lu_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;
    let lu_mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("lu_solve: LU matrix size overflow".into()))?;
    let b_mat_size = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("lu_solve: B matrix size overflow".into()))?;

    let lu_vals = read_any_view_f64(lu, "lu_solve")?;
    let piv_vals = read_any_view_i32(pivots, "lu_solve")?;
    let b_vals = read_any_view_f64(b, "lu_solve")?;
    let mut out_all = vec![0.0f64; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_lu = lu_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_vals[idx_lu * lu_mat_size..(idx_lu + 1) * lu_mat_size];
        let piv_slice = &piv_vals[idx_lu * n..(idx_lu + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_single(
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
            "lu_solve",
        )?;
        if b_mat_size > 0 {
            out_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let out_buf = encode_f64_to_device(dev, lu.dtype, &out_all, "lu_solve")?;
    record_device_op(dev);
    Ok((out_shape, out_buf))
}

/// Dispatches batched linear solve `A X = B` supporting both matrix (`[..., N, K]`) and vector
/// (`[..., N]`) right-hand sides with batch broadcasting. Returns `(X, LU, pivots)` where `LU`
/// and `pivots` have `A`'s batch shape (reusable by `SolveBackward`).
pub fn run_solve(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<SolveBackendOutput> {
    ensure_same_device(a.device(), b.device(), "solve")?;
    ensure_linalg_float(a.dtype, "solve")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "solve: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "solve")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "solve: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape, "solve")?
    };
    if b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "solve: A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }

    let a_batch_shape = Shape::new(a_batch);
    let b_batch_shape = Shape::new(b_batch);
    let out_batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;
    let x_shape = if vec_rhs {
        shape_with_tail(out_batch_shape.dims(), &[n])?
    } else {
        shape_with_tail(out_batch_shape.dims(), &[n, b_cols])?
    };
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(a_batch, &[n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(SolveBackendOutput {
            solution: (x_shape.clone(), meta::empty_output(&x_shape, a.dtype)),
            lu: (lu_shape.clone(), meta::empty_output(&lu_shape, a.dtype)),
            pivots: (
                piv_shape.clone(),
                meta::empty_output(&piv_shape, DType::I32),
            ),
        });
    }
    ensure_compute_device_ready(dev)?;

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("solve: matrix size overflow".into()))?;
    let b_mat_size = n
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("solve: RHS size overflow".into()))?;

    let a_vals = read_any_view_f64(a, "solve")?;
    let b_vals = read_any_view_f64(b, "solve")?;

    let mut lu_all = vec![0.0f64; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];
    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (lu, piv, _) = lu_factor_single(a_slice, n, n);
        for j in 0..n {
            let d = lu[j * n + j];
            if d == 0.0 || !d.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "solve: singular matrix at batch index {ai} (pivot[{j}] = {d})"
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
    let mut x_all = vec![0.0f64; x_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let lu_slice = &lu_all[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let piv_slice = &piv_all[idx_a * n..(idx_a + 1) * n];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = lu_solve_single(
            lu_slice,
            piv_slice,
            b_slice,
            LuSolveOpts {
                n,
                b_rows: n,
                b_cols,
                left: true,
                adjoint: false,
                batch_idx: bi,
            },
            "solve",
        )?;
        if b_mat_size > 0 {
            x_all[bi * b_mat_size..(bi + 1) * b_mat_size].copy_from_slice(&xb);
        }
    }

    let x_buf = encode_f64_to_device(dev, a.dtype, &x_all, "solve")?;
    let lu_buf = encode_f64_to_device(dev, a.dtype, &lu_all, "solve")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "solve")?;
    record_device_op(dev);
    Ok(SolveBackendOutput {
        solution: (x_shape, x_buf),
        lu: (lu_shape, lu_buf),
        pivots: (piv_shape, piv_buf),
    })
}

/// Dispatches batched triangular solve (`A X = B` or `X A = B`) with batch broadcasting.
pub fn run_solve_triangular(
    a: TensorView<'_>,
    b: TensorView<'_>,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "solve_triangular")?;
    ensure_linalg_float(a.dtype, "solve_triangular")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "solve_triangular: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, n) = require_square_shape(a.shape, "solve_triangular")?;
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape, "solve_triangular")?;
    if left && b_rows != n {
        return Err(FireError::ShapeMismatch(format!(
            "solve_triangular(left=true): A has size {n}x{n}, incompatible with B shape {}",
            b.shape
        )));
    }
    if !left && b_cols != n {
        return Err(FireError::ShapeMismatch(format!(
            "solve_triangular(left=false): A has size {n}x{n}, incompatible with B shape {}",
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
        return Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)));
    }
    ensure_compute_device_ready(dev)?;

    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = n.checked_mul(n).ok_or_else(|| {
        FireError::InvalidArgument("solve_triangular: matrix size overflow".into())
    })?;
    let b_mat_size = b_rows
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("solve_triangular: RHS size overflow".into()))?;
    let a_st = Strides::contiguous(&a_batch_shape).expand(&a_batch_shape, &out_batch_shape)?;
    let b_st = Strides::contiguous(&b_batch_shape).expand(&b_batch_shape, &out_batch_shape)?;

    let a_vals = read_any_view_f64(a, "solve_triangular")?;
    let b_vals = read_any_view_f64(b, "solve_triangular")?;
    let mut out_all = vec![0.0f64; out_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let xb = solve_triangular_single(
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

    let out_buf = encode_f64_to_device(dev, a.dtype, &out_all, "solve_triangular")?;
    record_device_op(dev);
    Ok((out_shape, out_buf))
}

/// Dispatches batched LU-based matrix inverse rejecting singular matrices with `InvalidArgument`.
pub fn run_inv(a: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_linalg_float(a.dtype, "inv")?;
    let (batch, n) = require_square_shape(a.shape, "inv")?;
    let out_shape = a.shape.clone();
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "inv")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("inv: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "inv")?;
    let mut out_all = vec![0.0f64; out_shape.checked_numel()?];

    let mut eye = vec![0.0f64; mat_size];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_single(a_slice, n, n);
        let inv_b = lu_solve_single(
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
            "inv",
        )?;
        if mat_size > 0 {
            out_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
        }
    }

    let out_buf = encode_f64_to_device(dev, a.dtype, &out_all, "inv")?;
    record_device_op(dev);
    Ok((out_shape, out_buf))
}

/// Dispatches batched matrix inverse without erroring on singular matrices, returning `(inv, info)`
/// where singular batch slices have `info > 0` and `inv` filled with `+Inf` (used by `cond`).
pub fn run_inv_ex(a: TensorView<'_>) -> FireResult<(Shape, StorageBuffer, Shape, StorageBuffer)> {
    ensure_linalg_float(a.dtype, "inv_ex")?;
    let (batch, n) = require_square_shape(a.shape, "inv_ex")?;
    let inv_shape = a.shape.clone();
    let info_shape = Shape::try_new(batch)?;
    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            inv_shape.clone(),
            meta::empty_output(&inv_shape, a.dtype),
            info_shape.clone(),
            meta::empty_output(&info_shape, DType::I32),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "inv_ex")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("inv_ex: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "inv_ex")?;
    let mut inv_all = vec![0.0f64; inv_shape.checked_numel()?];
    let mut info_all = vec![0i32; info_shape.checked_numel()?];

    let mut eye = vec![0.0f64; mat_size];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, _) = lu_factor_single(a_slice, n, n);
        let mut singular_idx = 0i32;
        for j in 0..n {
            let d = lu[j * n + j];
            if d == 0.0 || !d.is_finite() {
                singular_idx = (j + 1) as i32;
                break;
            }
        }
        info_all[b] = singular_idx;
        if singular_idx == 0 {
            let inv_b = lu_solve_single(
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
                "inv_ex",
            )?;
            if mat_size > 0 {
                inv_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&inv_b);
            }
        } else if mat_size > 0 {
            inv_all[b * mat_size..(b + 1) * mat_size].fill(f64::INFINITY);
        }
    }

    let inv_buf = encode_f64_to_device(dev, a.dtype, &inv_all, "inv_ex")?;
    let info_buf = encode_i32_to_device(dev, &info_all, "inv_ex")?;
    record_device_op(dev);
    Ok((inv_shape, inv_buf, info_shape, info_buf))
}

/// Dispatches batched symmetric eigendecomposition (`w, V`) or eigenvalues-only (`compute_v == false`).
pub fn run_eigh(
    a: TensorView<'_>,
    uplo: char,
    compute_v: bool,
) -> FireResult<(Shape, StorageBuffer, Shape, StorageBuffer)> {
    let op = if compute_v { "eigh" } else { "eigvalsh" };
    ensure_linalg_float(a.dtype, op)?;
    let upper = parse_uplo(uplo, op)?;
    let (batch, n) = require_square_shape(a.shape, op)?;

    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = if compute_v {
        a.shape.clone()
    } else {
        Shape::new(&[0])
    };

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok((
            w_shape.clone(),
            meta::empty_output(&w_shape, a.dtype),
            v_shape.clone(),
            meta::empty_output(&v_shape, a.dtype),
        ));
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, op)?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: matrix size overflow")))?;
    let a_vals = read_any_view_f64(a, op)?;
    let mut w_all = vec![0.0f64; w_shape.checked_numel()?];
    let mut v_all = vec![0.0f64; v_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (wb, vb) = eigh_single(a_slice, n, upper, compute_v);
        if n > 0 {
            w_all[b * n..(b + 1) * n].copy_from_slice(&wb);
        }
        if compute_v && mat_size > 0 {
            v_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&vb);
        }
    }

    let w_buf = encode_f64_to_device(dev, a.dtype, &w_all, op)?;
    let v_buf = encode_f64_to_device(dev, a.dtype, &v_all, op)?;
    record_device_op(dev);
    Ok((w_shape, w_buf, v_shape, v_buf))
}

/// Dispatches batched LU-based determinant returning `(det, LU, pivots)`.
pub fn run_det(a: TensorView<'_>) -> FireResult<DetBackendOutput> {
    ensure_linalg_float(a.dtype, "det")?;
    let (batch, n) = require_square_shape(a.shape, "det")?;
    let det_shape = Shape::try_new(batch)?;
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(batch, &[n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(DetBackendOutput {
            det: (det_shape.clone(), meta::empty_output(&det_shape, a.dtype)),
            lu: (lu_shape.clone(), meta::empty_output(&lu_shape, a.dtype)),
            pivots: (
                piv_shape.clone(),
                meta::empty_output(&piv_shape, DType::I32),
            ),
        });
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "det")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("det: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "det")?;
    let mut det_all = vec![1.0f64; det_shape.checked_numel()?];
    let mut lu_all = vec![0.0f64; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, swaps) = lu_factor_single(a_slice, n, n);
        let mut prod = if swaps % 2 == 0 { 1.0f64 } else { -1.0f64 };
        for i in 0..n {
            prod *= lu[i * n + i];
        }
        det_all[b] = prod;
        if mat_size > 0 {
            lu_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lu);
        }
        if n > 0 {
            piv_all[b * n..(b + 1) * n].copy_from_slice(&piv);
        }
    }

    let det_buf = encode_f64_to_device(dev, a.dtype, &det_all, "det")?;
    let lu_buf = encode_f64_to_device(dev, a.dtype, &lu_all, "det")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "det")?;
    record_device_op(dev);
    Ok(DetBackendOutput {
        det: (det_shape, det_buf),
        lu: (lu_shape, lu_buf),
        pivots: (piv_shape, piv_buf),
    })
}

/// Dispatches batched LU-based `(sign, logabsdet, LU, pivots)` handling singular matrices
/// (`sign = 0`, `logabsdet = -inf`) cleanly without overflow/underflow.
pub fn run_slogdet(a: TensorView<'_>) -> FireResult<SlogdetBackendOutput> {
    ensure_linalg_float(a.dtype, "slogdet")?;
    let (batch, n) = require_square_shape(a.shape, "slogdet")?;
    let out_shape = Shape::try_new(batch)?;
    let lu_shape = a.shape.clone();
    let piv_shape = shape_with_tail(batch, &[n])?;

    let dev = a.device();
    if dev == Device::Meta {
        record_meta_op();
        return Ok(SlogdetBackendOutput {
            sign: (out_shape.clone(), meta::empty_output(&out_shape, a.dtype)),
            logabsdet: (out_shape.clone(), meta::empty_output(&out_shape, a.dtype)),
            lu: (lu_shape.clone(), meta::empty_output(&lu_shape, a.dtype)),
            pivots: (
                piv_shape.clone(),
                meta::empty_output(&piv_shape, DType::I32),
            ),
        });
    }
    ensure_compute_device_ready(dev)?;

    let batch_count = checked_product(batch, "slogdet")?;
    let mat_size = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("slogdet: matrix size overflow".into()))?;
    let a_vals = read_any_view_f64(a, "slogdet")?;
    let out_numel = out_shape.checked_numel()?;
    let mut sign_all = vec![1.0f64; out_numel];
    let mut logabs_all = vec![0.0f64; out_numel];
    let mut lu_all = vec![0.0f64; lu_shape.checked_numel()?];
    let mut piv_all = vec![0i32; piv_shape.checked_numel()?];

    for b in 0..batch_count {
        let a_slice = &a_vals[b * mat_size..(b + 1) * mat_size];
        let (lu, piv, swaps) = lu_factor_single(a_slice, n, n);
        let mut sgn = if swaps % 2 == 0 { 1.0f64 } else { -1.0f64 };
        let mut log_sum = 0.0f64;
        let mut has_nan = false;
        let mut is_zero = false;

        for i in 0..n {
            let d = lu[i * n + i];
            if d.is_nan() {
                has_nan = true;
                break;
            }
            if d == 0.0 {
                is_zero = true;
            } else {
                if d < 0.0 {
                    sgn = -sgn;
                }
                log_sum += d.abs().ln();
            }
        }

        if has_nan {
            sign_all[b] = f64::NAN;
            logabs_all[b] = f64::NAN;
        } else if is_zero {
            sign_all[b] = 0.0;
            logabs_all[b] = f64::NEG_INFINITY;
        } else {
            sign_all[b] = sgn;
            logabs_all[b] = log_sum;
        }

        if mat_size > 0 {
            lu_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&lu);
        }
        if n > 0 {
            piv_all[b * n..(b + 1) * n].copy_from_slice(&piv);
        }
    }

    let sign_buf = encode_f64_to_device(dev, a.dtype, &sign_all, "slogdet")?;
    let logabs_buf = encode_f64_to_device(dev, a.dtype, &logabs_all, "slogdet")?;
    let lu_buf = encode_f64_to_device(dev, a.dtype, &lu_all, "slogdet")?;
    let piv_buf = encode_i32_to_device(dev, &piv_all, "slogdet")?;
    record_device_op(dev);
    Ok(SlogdetBackendOutput {
        sign: (out_shape.clone(), sign_buf),
        logabsdet: (out_shape, logabs_buf),
        lu: (lu_shape, lu_buf),
        pivots: (piv_shape, piv_buf),
    })
}

/// Dispatches SVD-based (`gelsd`-equivalent) batched minimum-norm least squares `lstsq(A, B, rcond)`.
pub fn run_lstsq(
    a: TensorView<'_>,
    b: TensorView<'_>,
    rcond: Option<f64>,
) -> FireResult<LstsqBackendOutput> {
    ensure_same_device(a.device(), b.device(), "lstsq")?;
    ensure_linalg_float(a.dtype, "lstsq")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "lstsq: A dtype {} does not match B dtype {}",
            a.dtype, b.dtype
        )));
    }
    let (a_batch, m, n) = require_matrix_shape(a.shape, "lstsq")?;
    if b.shape.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "lstsq: B must have at least 1 dimension, got shape {}",
            b.shape
        )));
    }
    let vec_rhs = is_vector_rhs(a.shape.dims(), b.shape.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let r = b.shape.rank();
        let dims = b.shape.dims();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape, "lstsq")?
    };
    if b_rows != m {
        return Err(FireError::ShapeMismatch(format!(
            "lstsq: A has {m} rows, incompatible with B shape {}",
            b.shape
        )));
    }

    let k = m.min(n);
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
        // On Meta device we cannot inspect runtime rank, so mirror PyTorch meta shape when m > n.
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
        return Ok(LstsqBackendOutput {
            solution: (sol_shape.clone(), meta::empty_output(&sol_shape, a.dtype)),
            residuals: (res_shape.clone(), meta::empty_output(&res_shape, a.dtype)),
            rank: (
                rank_shape.clone(),
                meta::empty_output(&rank_shape, DType::I64),
            ),
            singular_values: (sv_shape.clone(), meta::empty_output(&sv_shape, a.dtype)),
        });
    }
    ensure_compute_device_ready(dev)?;

    let eps = finfo(a.dtype)?.eps;
    let eff_rcond = match rcond {
        Some(r) if r >= 0.0 => r,
        _ => eps * (m.max(n) as f64),
    };

    let a_batch_count = a_batch_shape.checked_numel()?;
    let out_batch_count = out_batch_shape.checked_numel()?;
    let a_mat_size = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("lstsq: A matrix size overflow".into()))?;
    let b_mat_size = m
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("lstsq: B matrix size overflow".into()))?;
    let x_mat_size = n
        .checked_mul(b_cols)
        .ok_or_else(|| FireError::InvalidArgument("lstsq: solution matrix size overflow".into()))?;

    let a_vals = read_any_view_f64(a, "lstsq")?;
    let b_vals = read_any_view_f64(b, "lstsq")?;

    struct LstsqSvdSlice {
        u: Vec<f64>,
        s: Vec<f64>,
        vh: Vec<f64>,
        cutoff: f64,
    }

    // Compute SVD once per unique batch slice of A.
    let mut svd_cache: Vec<LstsqSvdSlice> = Vec::with_capacity(a_batch_count);
    let mut rank_all = vec![0i64; rank_shape.checked_numel()?];
    let mut sv_all = vec![0.0f64; sv_shape.checked_numel()?];
    let mut all_full_col_rank = m > n;

    for ai in 0..a_batch_count {
        let a_slice = &a_vals[ai * a_mat_size..(ai + 1) * a_mat_size];
        let (u, s, vh) = svd_single(a_slice, m, n, false, true);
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
        svd_cache.push(LstsqSvdSlice { u, s, vh, cutoff });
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

    let mut sol_all = vec![0.0f64; sol_shape.checked_numel()?];
    let mut res_all = vec![0.0f64; res_shape.checked_numel()?];

    for bi in 0..out_batch_count {
        let idx_a = a_st.offset_for_flat(&out_batch_shape, 0, bi);
        let idx_b = b_st.offset_for_flat(&out_batch_shape, 0, bi);
        let a_slice = &a_vals[idx_a * a_mat_size..(idx_a + 1) * a_mat_size];
        let b_slice = &b_vals[idx_b * b_mat_size..(idx_b + 1) * b_mat_size];
        let LstsqSvdSlice { u, s, vh, cutoff } = &svd_cache[idx_a];

        // 1. scaled_utb = diag(s_inv) @ U^T @ B  (shape k x b_cols)
        let mut scaled_utb = vec![0.0f64; k * b_cols];
        for r in 0..k {
            if s[r] > *cutoff {
                let sr = s[r];
                for c in 0..b_cols {
                    let mut sum = 0.0f64;
                    for i in 0..m {
                        sum += u[i * k + r] * b_slice[i * b_cols + c];
                    }
                    scaled_utb[r * b_cols + c] = sum / sr;
                }
            }
        }

        // 2. X = Vh^T @ scaled_utb  (shape n x b_cols)
        let x_dst = &mut sol_all[bi * x_mat_size..(bi + 1) * x_mat_size];
        for i in 0..n {
            for c in 0..b_cols {
                let mut sum = 0.0f64;
                for r in 0..k {
                    sum += vh[r * n + i] * scaled_utb[r * b_cols + c];
                }
                x_dst[i * b_cols + c] = sum;
            }
        }

        // 3. Residuals: ||A X - B||_2^2 per column when m > n and full column rank
        if compute_residuals && b_cols > 0 {
            for c in 0..b_cols {
                let mut sq_sum = 0.0f64;
                for i in 0..m {
                    let mut ax = 0.0f64;
                    for j in 0..n {
                        ax += a_slice[i * n + j] * x_dst[j * b_cols + c];
                    }
                    let diff = ax - b_slice[i * b_cols + c];
                    sq_sum += diff * diff;
                }
                res_all[bi * b_cols + c] = sq_sum;
            }
        }
    }

    let sol_buf = encode_f64_to_device(dev, a.dtype, &sol_all, "lstsq")?;
    let res_buf = encode_f64_to_device(dev, a.dtype, &res_all, "lstsq")?;
    let rank_buf = encode_i64_to_device(dev, &rank_all, "lstsq")?;
    let sv_buf = encode_f64_to_device(dev, a.dtype, &sv_all, "lstsq")?;
    record_device_op(dev);

    Ok(LstsqBackendOutput {
        solution: (sol_shape, sol_buf),
        residuals: (res_shape, res_buf),
        rank: (rank_shape, rank_buf),
        singular_values: (sv_shape, sv_buf),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn decode_f64(buf: &StorageBuffer) -> FireResult<Vec<f64>> {
        let bytes = buf.copy_to_host_bytes()?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect())
    }

    #[test]
    fn tiny_scale_matrix_solve_inv_and_triangular_succeed() -> FireResult<()> {
        let scale = 1e-35f64;
        let a_s = Shape::new(&[2, 2]);
        let a_st = Strides::contiguous(&a_s);
        let b_s = Shape::new(&[2, 1]);
        let b_st = Strides::contiguous(&b_s);

        let a_b = f64_buf(&[scale, 0.0, 0.0, scale])?;
        let b_b = f64_buf(&[2.0 * scale, -3.0 * scale])?;
        let va = TensorView {
            buf: &a_b,
            shape: &a_s,
            strides: &a_st,
            offset: 0,
            dtype: DType::F64,
        };
        let vb = TensorView {
            buf: &b_b,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype: DType::F64,
        };

        let solved = decode_f64(&run_solve(va, vb)?.solution.1)?;
        assert!((solved[0] - 2.0).abs() < 1e-12);
        assert!((solved[1] + 3.0).abs() < 1e-12);

        let inv = decode_f64(&run_inv(va)?.1)?;
        assert!(((inv[0] - 1e35) / 1e35).abs() < 1e-12);
        assert!(((inv[3] - 1e35) / 1e35).abs() < 1e-12);

        let (_, inv_ex_b, _, info_b) = run_inv_ex(va)?;
        assert_eq!(info_b.copy_to_host_i32()?, vec![0]);
        let inv_ex = decode_f64(&inv_ex_b)?;
        assert!(((inv_ex[0] - 1e35) / 1e35).abs() < 1e-12);

        let tri = decode_f64(&run_solve_triangular(va, vb, true, true, false)?.1)?;
        assert!((tri[0] - 2.0).abs() < 1e-12);
        assert!((tri[1] + 3.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn norm2_handles_multi_inf_and_nan() {
        assert_eq!(norm2(&[f64::INFINITY, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm2(&[f64::INFINITY, f64::NEG_INFINITY]), f64::INFINITY);
        assert_eq!(norm2(&[f64::NEG_INFINITY, 1.0]), f64::INFINITY);
        assert!(norm2(&[f64::INFINITY, f64::NAN]).is_nan());
        assert!(norm2(&[1.0, f64::NAN]).is_nan());
    }

    #[test]
    fn subnormal_svd_and_eigh_avoid_overflow() -> FireResult<()> {
        let sub = 1e-315f64;
        let a_s = Shape::new(&[2, 2]);
        let a_st = Strides::contiguous(&a_s);
        let a_b = f64_buf(&[sub, 0.0, 0.0, sub])?;
        let va = TensorView {
            buf: &a_b,
            shape: &a_s,
            strides: &a_st,
            offset: 0,
            dtype: DType::F64,
        };

        let svd = run_svd(va, true, true)?;
        let s_vals = decode_f64(&svd.s.1)?;
        assert!(s_vals.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(((s_vals[0] - sub) / sub).abs() < 1e-6);

        let (_, w_b, _, _) = run_eigh(va, 'L', true)?;
        let w_vals = decode_f64(&w_b)?;
        assert!(w_vals.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(((w_vals[0] - sub) / sub).abs() < 1e-6);
        Ok(())
    }
}
