use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::linalg_decomp::QrMode;
use crate::{meta, record_meta_op, StorageBuffer, TensorView};

use super::super::{
    checked_product, encode_c64_to_device, encode_f64_to_device, encode_i32_to_device,
    ensure_complex_dtype, ensure_compute_device_ready, read_any_view_c64, record_device_op,
    require_matrix_shape, require_square_shape, shape_with_tail,
};
use super::cholesky_lu_solve::{lu_factor_complex_single, lu_solve_complex_single, LuSolveOpts};
use super::{householder_unit_reflector, C64};

/// Complex Householder QR on a single `m x n` matrix (`Q^H Q = I`, `Q R = A`).
pub(in super::super) fn qr_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
    mode: QrMode,
) -> (Vec<C64>, Vec<C64>) {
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
