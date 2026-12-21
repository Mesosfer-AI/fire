use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::linalg_decomp::is_vector_rhs;
use crate::{ensure_same_device, meta, record_meta_op, StorageBuffer, TensorView};

use super::super::{
    checked_product, encode_c64_to_device, encode_i32_to_device, ensure_complex_dtype,
    ensure_compute_device_ready, read_any_view_c64, read_any_view_i32, record_device_op,
    require_matrix_shape, require_square_shape, shape_with_tail,
};
use super::C64;

#[derive(Clone, Copy)]
pub(super) struct LuSolveOpts {
    pub(super) n: usize,
    pub(super) b_rows: usize,
    pub(super) b_cols: usize,
    pub(super) left: bool,
    pub(super) adjoint: bool,
    pub(super) batch_idx: usize,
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
pub(in super::super) fn lu_factor_complex_single(
    a: &[C64],
    m: usize,
    n: usize,
) -> (Vec<C64>, Vec<i32>, usize) {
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
pub(super) fn lu_solve_complex_single(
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
