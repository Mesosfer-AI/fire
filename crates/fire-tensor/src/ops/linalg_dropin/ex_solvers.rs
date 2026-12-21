use std::sync::Arc;

use fire_backend::cpu::linalg_decomp::is_vector_rhs;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::helpers::{
    adjoint_or_t, batched_eye, c128_vec_to_tensor, check_non_inference_outputs, checked_product,
    f64_vec_to_tensor, require_matrix_shape, require_square_shape, shape_with_tail,
    tensor_to_c128_vec, validate_linalg_dtype, C128,
};
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::complex_fft::real;
use crate::ops::linalg_full::{lu_factor, solve, solve_triangular};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
