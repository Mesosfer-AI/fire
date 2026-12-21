use fire_backend::cpu::linalg_decomp::is_vector_rhs;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::helpers::{
    c128_vec_to_tensor, checked_product, f64_vec_to_tensor, require_matrix_shape,
    require_square_shape, shape_with_tail, tensor_to_c128_vec, validate_linalg_dtype, C128,
};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
