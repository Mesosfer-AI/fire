use std::sync::Arc;

use fire_types::{Device, FireError, FireResult};

use super::helpers::{
    adjoint_or_t, batched_eye, c128_vec_to_tensor, check_non_inference_outputs, checked_product,
    f64_vec_to_tensor, require_square_shape, tensor_to_c128_vec, validate_linalg_dtype,
    ZeroGradUnaryBackward, C128,
};
use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::linalg_full::inv;
use crate::tensor::Tensor;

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
        let a_val = saved_a.check_and_get()?;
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
