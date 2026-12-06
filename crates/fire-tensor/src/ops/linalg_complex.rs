//! Differentiable complex `fire.linalg` & general non-symmetric `eig`/`eigvals` (Group 21).
//!
//! Provides:
//! - General non-symmetric [`eig`] and [`eigvals`] for `F32`, `F64`, `Complex64`, and `Complex128`
//!   with analytical Wirtinger / real-projected autograd.
//! - Full `Complex64` / `Complex128` dispatchers with exact PyTorch return dtypes and analytical
//!   Wirtinger backward passes seamlessly invoked by `fire_tensor::ops::linalg_full`.

use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_complex::{
    run_complex_cholesky, run_complex_det, run_complex_eigh, run_complex_inv, run_complex_inv_ex,
    run_complex_lstsq, run_complex_lu, run_complex_lu_factor, run_complex_lu_solve, run_complex_qr,
    run_complex_slogdet, run_complex_solve, run_complex_solve_triangular, run_complex_svd, run_eig,
};
use fire_backend::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::complex_fft::{complex, imag, real, view_as_complex, view_as_real};
use crate::ops::linalg_full::{LstsqResult, MatrixNormOrd};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Shared complex matrix & autograd helpers
// ---------------------------------------------------------------------------

/// Conjugate transpose (`X^H = conj(X^T)`) over the last two matrix axes.
#[inline]
pub(crate) fn adjoint(x: &Tensor) -> FireResult<Tensor> {
    x.conj()?.transpose(-2, -1)
}

/// Reduces a broadcasted complex (or real) gradient tensor back to `target_shape`
/// without CPU fallback on iGPU and preserving autograd.
pub(crate) fn reduce_complex_grad_to_shape(
    grad: &Tensor,
    target_shape: &Shape,
) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if !grad.dtype().is_complex() {
        return reduce_grad_to_shape(grad, target_shape);
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce complex gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    let mut cur = view_as_real(grad)?;
    let target_real_rank = target_dims.len() + 1;
    while cur.rank() > target_real_rank {
        cur = cur.sum_dim(0, false)?;
    }
    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce complex gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }
    view_as_complex(&cur)
}

#[inline]
fn validate_complex_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    if t.dtype().is_complex() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires Complex64 or Complex128 dtype, got {}",
            t.dtype()
        )))
    }
}

#[inline]
fn eig_out_dtype(op: &str, dtype: DType) -> FireResult<DType> {
    match dtype {
        DType::F32 | DType::Complex64 => Ok(DType::Complex64),
        DType::F64 | DType::Complex128 => Ok(DType::Complex128),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32, F64, Complex64, or Complex128 dtype, got {other}"
        ))),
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
fn parse_uplo(op: &str, uplo: char) -> FireResult<bool> {
    match uplo {
        'L' | 'l' => Ok(false),
        'U' | 'u' => Ok(true),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: uplo must be 'L' or 'U', got '{other}'"
        ))),
    }
}

/// Real scalar constant matching the component precision (`F32` for `Complex64`, `F64` for `Complex128`).
#[inline]
fn real_scalar_const_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype().real_dtype(), like.device())
}

/// Builds an `[n, n]` `DType::Bool` diagonal mask (`true` iff `i == j`) on `device`.
fn diag_bool_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Tensor::zeros(&[0, 0], DType::Bool, device);
    }
    let idx = Tensor::arange_i64(0, n as i64, 1, DType::I32, device)?;
    idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)
}

/// Embeds a batched real or complex vector `v [..., n]` into a diagonal matrix `[..., n, n]`,
/// preserving autograd (including `Complex64`/`Complex128`).
fn diag_embed_any(v: &Tensor) -> FireResult<Tensor> {
    let rank = v.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "diag_embed_any requires rank >= 1".into(),
        ));
    }
    let n = v.dims()[rank - 1];
    if n == 0 {
        let mut out_dims = v.dims().to_vec();
        out_dims.push(0);
        return Tensor::zeros(&out_dims, v.dtype(), v.device());
    }
    let real_dt = v.dtype().real_dtype();
    let eye = no_grad(|| -> FireResult<Tensor> {
        let mask = diag_bool_mask(n, v.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, v.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, v.device())?;
        Tensor::where_cond(&mask, &one, &zero)
    })?;
    v.unsqueeze(-1)?.mul(&eye)
}

/// Zeroes the main diagonal of `[..., n, n]` (real or complex), differentiable for both.
fn zero_diag_any(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let real_dt = mat.dtype().real_dtype();
    let off_mask = no_grad(|| -> FireResult<Tensor> {
        let mask = diag_bool_mask(n, mat.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, mat.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, mat.device())?;
        Tensor::where_cond(&mask, &zero, &one)
    })?;
    mat.mul(&off_mask)
}

/// Replaces the main diagonal of `[..., n, n]` (real or complex) with `1.0`, differentiable for both.
fn set_diag_to_one_any(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let real_dt = mat.dtype().real_dtype();
    let (off_mask, eye) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let mask = diag_bool_mask(n, mat.device())?;
        let zero = Tensor::zeros(&[1, 1], real_dt, mat.device())?;
        let one = Tensor::ones(&[1, 1], real_dt, mat.device())?;
        let off = Tensor::where_cond(&mask, &zero, &one)?;
        let diag = Tensor::where_cond(&mask, &one, &zero)?;
        Ok((off, diag))
    })?;
    mat.mul(&off_mask)?.add(&eye)
}

/// Differentiable lower-triangular mask for complex or real tensors.
fn complex_tril(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() {
        return x.tril(diagonal);
    }
    let dims = x.dims();
    let r = dims.len();
    let rows = dims[r - 2];
    let cols = dims[r - 1];
    let mask = no_grad(|| {
        Tensor::ones(&[rows, cols], x.dtype().real_dtype(), x.device())?.tril(diagonal)
    })?;
    x.mul(&mask)
}

/// Differentiable upper-triangular mask for complex or real tensors.
fn complex_triu(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() {
        return x.triu(diagonal);
    }
    let dims = x.dims();
    let r = dims.len();
    let rows = dims[r - 2];
    let cols = dims[r - 1];
    let mask = no_grad(|| {
        Tensor::ones(&[rows, cols], x.dtype().real_dtype(), x.device())?.triu(diagonal)
    })?;
    x.mul(&mask)
}

/// Converts a real tensor `x` (`F32`/`F64`) to its complex counterpart (`Complex64`/`Complex128`)
/// with zero imaginary part.
fn real_to_complex(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
    complex(x, &zeros)
}

/// Unpacks complex `(LU [..., m, n], pivots [..., k])` into `(P, L, U)` in `lu.dtype()`.
fn unpack_complex_lu_tensors(lu: &Tensor, pivots: &Tensor) -> FireResult<(Tensor, Tensor, Tensor)> {
    let dims = lu.dims();
    let rank = dims.len();
    let m = dims[rank - 2];
    let n = dims[rank - 1];
    let k = m.min(n);
    let batch = &dims[..rank - 2];

    no_grad(|| {
        let l_base = if n == k {
            lu.clone()
        } else {
            lu.narrow(-1, 0, k)?
        };
        let u_base = if m == k {
            lu.clone()
        } else {
            lu.narrow(-2, 0, k)?
        };
        let l_strict = l_base.tril(-1)?;
        let ones_k = Tensor::ones(&[k], lu.dtype(), lu.device())?;
        let eye_k = diag_embed_any(&ones_k)?;
        let l = if m == k {
            l_strict.add(&eye_k)?
        } else {
            let mut pad_dims = batch.to_vec();
            pad_dims.push(m - k);
            pad_dims.push(k);
            let bottom_zeros = Tensor::zeros(&pad_dims, lu.dtype(), lu.device())?;
            let mut top_eye_dims = batch.to_vec();
            top_eye_dims.push(k);
            top_eye_dims.push(k);
            let eye_batch = eye_k.expand(&top_eye_dims)?;
            let l_eye = Tensor::cat(&[&eye_batch, &bottom_zeros], -2)?;
            l_strict.add(&l_eye)?
        };
        let u = u_base.triu(0)?;

        let mut p_dims = batch.to_vec();
        p_dims.push(m);
        p_dims.push(m);
        if lu.device() == Device::Meta || lu.numel() == 0 {
            let p = Tensor::zeros(&p_dims, lu.dtype(), lu.device())?;
            return Ok((p, l, u));
        }

        let batch_count: usize = batch.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                FireError::InvalidArgument("complex_lu_unpack: batch size overflow".into())
            })
        })?;
        let piv_vals = pivots.to_i32_vec()?;
        let p_mat_size = m.checked_mul(m).ok_or_else(|| {
            FireError::InvalidArgument("complex_lu_unpack: permutation matrix size overflow".into())
        })?;
        let p_numel = batch_count.checked_mul(p_mat_size).ok_or_else(|| {
            FireError::InvalidArgument("complex_lu_unpack: permutation tensor overflow".into())
        })?;
        let mut p_real = vec![0.0f64; p_numel];
        for b in 0..batch_count {
            let mut perm: Vec<usize> = (0..m).collect();
            for j in 0..k {
                let p1 = piv_vals[b * k + j];
                if p1 < 1 || (p1 as usize) > m {
                    return Err(FireError::OutOfBounds(format!(
                        "complex_lu_unpack: pivot[{j}] = {p1} out of bounds for size {m}"
                    )));
                }
                let p_idx = (p1 - 1) as usize;
                if p_idx != j {
                    perm.swap(j, p_idx);
                }
            }
            for (col, &row) in perm.iter().enumerate() {
                p_real[b * p_mat_size + row * m + col] = 1.0;
            }
        }
        let real_dt = lu.dtype().real_dtype();
        let p_f64 = Tensor::from_f64(&p_real, &p_dims, lu.device())?;
        let p_r = if real_dt == DType::F64 {
            p_f64
        } else {
            p_f64.to_dtype(real_dt)?
        };
        let p = real_to_complex(&p_r)?;
        Ok((p, l, u))
    })
}

/// Complex Golub-Pereyra Wirtinger backward for `pinv` (matching PyTorch `pinv_backward`).
fn complex_pinv_backward_impl(grad: &Tensor, pinv_a: &Tensor, a: &Tensor) -> FireResult<Tensor> {
    let rank = a.rank();
    let m = a.dims()[rank - 2];
    let n = a.dims()[rank - 1];
    let pinv_ah = adjoint(pinv_a)?;
    let grad_h = adjoint(grad)?;

    if m <= n {
        let k = grad_h.matmul(pinv_a)?;
        let k_pinv_ah = k.matmul(&pinv_ah)?;
        let term1 = adjoint(&pinv_a.matmul(&k)?)?.neg()?;
        let term2 = k_pinv_ah.sub(&a.matmul(pinv_a)?.matmul(&k_pinv_ah)?)?;
        let term3 = pinv_ah
            .matmul(pinv_a)?
            .matmul(&grad_h.sub(&k.matmul(a)?)?)?;
        term1.add(&term2)?.add(&term3)
    } else {
        let k = pinv_a.matmul(&grad_h)?;
        let pinv_ah_k = pinv_ah.matmul(&k)?;
        let term1 = adjoint(&k.matmul(pinv_a)?)?.neg()?;
        let term2 = grad_h
            .sub(&a.matmul(&k)?)?
            .matmul(pinv_a)?
            .matmul(&pinv_ah)?;
        let term3 = pinv_ah_k.sub(&pinv_ah_k.matmul(pinv_a)?.matmul(a)?)?;
        term1.add(&term2)?.add(&term3)
    }
}

/// Complex Wirtinger backward for `lu` / `lu_factor` (matching PyTorch `linalg_lu_backward`).
fn complex_lu_backward_impl(
    l_grad: Option<&Tensor>,
    u_grad: Option<&Tensor>,
    p: &Tensor,
    l: &Tensor,
    u: &Tensor,
) -> FireResult<Option<Tensor>> {
    if l_grad.is_none() && u_grad.is_none() {
        return Ok(None);
    }
    let m = l.dims()[l.rank() - 2];
    let n = u.dims()[u.rank() - 1];
    let k = m.min(n);

    if m == n {
        let mut a_grad: Option<Tensor> = match l_grad {
            Some(lg) => Some(complex_tril(&adjoint(l)?.matmul(lg)?, -1)?),
            None => None,
        };
        if let Some(ug) = u_grad {
            let u_term = complex_triu(&ug.matmul(&adjoint(u)?)?, 0)?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&u_term)?,
                None => u_term,
            });
        }
        let mut g = a_grad.ok_or_else(|| {
            FireError::BackendError("complex_lu_backward_impl: empty gradient accumulator".into())
        })?;
        g = complex_solve_triangular(&adjoint(u)?, &g, false, false, false)?;
        g = complex_solve_triangular(&adjoint(l)?, &g, true, true, true)?;
        Ok(Some(p.matmul(&g)?))
    } else if m < n {
        let u1 = u.narrow(-1, 0, k)?;
        let u2 = u.narrow(-1, k, n - k)?;
        let mut a_grad: Option<Tensor> = match l_grad {
            Some(lg) => Some(adjoint(l)?.matmul(lg)?),
            None => None,
        };
        if let Some(ug) = u_grad {
            let u_term = complex_triu(ug, 0)?.matmul(&adjoint(u)?)?.neg()?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&u_term)?,
                None => u_term,
            });
        }
        let g_tril = complex_tril(
            &a_grad.ok_or_else(|| {
                FireError::BackendError("complex_lu_backward_impl: empty wide accumulator".into())
            })?,
            -1,
        )?;
        let mut g = complex_solve_triangular(&adjoint(&u1)?, &g_tril, false, false, false)?;
        if let Some(ug) = u_grad {
            let ug1 = complex_triu(&ug.narrow(-1, 0, k)?, 0)?;
            let ug2 = ug.narrow(-1, k, n - k)?;
            g = Tensor::cat(&[&g.add(&ug1)?, &ug2], -1)?;
        }
        g = complex_solve_triangular(&adjoint(l)?, &g, true, true, true)?;
        if u_grad.is_none() {
            let z2 = Tensor::zeros_like(&u2)?;
            g = Tensor::cat(&[&g, &z2], -1)?;
        }
        Ok(Some(p.matmul(&g)?))
    } else {
        let l1 = l.narrow(-2, 0, k)?;
        let l2 = l.narrow(-2, k, m - k)?;
        let mut a_grad: Option<Tensor> = match u_grad {
            Some(ug) => Some(ug.matmul(&adjoint(u)?)?),
            None => None,
        };
        if let Some(lg) = l_grad {
            let l_term = adjoint(l)?.matmul(&complex_tril(lg, -1)?)?.neg()?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&l_term)?,
                None => l_term,
            });
        }
        let g_triu = complex_triu(
            &a_grad.ok_or_else(|| {
                FireError::BackendError("complex_lu_backward_impl: empty tall accumulator".into())
            })?,
            0,
        )?;
        let mut g = complex_solve_triangular(&adjoint(&l1)?, &g_triu, true, true, true)?;
        if let Some(lg) = l_grad {
            let lg1 = complex_tril(&lg.narrow(-2, 0, k)?, -1)?;
            let lg2 = lg.narrow(-2, k, m - k)?;
            g = Tensor::cat(&[&g.add(&lg1)?, &lg2], -2)?;
        }
        g = complex_solve_triangular(&adjoint(u)?, &g, false, false, false)?;
        if l_grad.is_none() {
            let z2 = Tensor::zeros_like(&l2)?;
            g = Tensor::cat(&[&g, &z2], -2)?;
        }
        Ok(Some(p.matmul(&g)?))
    }
}

/// Complex Wirtinger backward for `svd` (matching PyTorch `svd_backward` including the
/// complex diagonal phase coupling term `j_term`).
fn complex_svd_backward_impl(
    g_u_in: Option<&Tensor>,
    g_s_in: Option<&Tensor>,
    g_vh_in: Option<&Tensor>,
    u_full: &Tensor,
    s: &Tensor,
    vh_full: &Tensor,
    full_matrices: bool,
) -> FireResult<Option<Tensor>> {
    if g_u_in.is_none() && g_s_in.is_none() && g_vh_in.is_none() {
        return Ok(None);
    }

    let k = s.dims()[s.rank() - 1];
    let u = if full_matrices {
        u_full.narrow(-1, 0, k)?
    } else {
        u_full.clone()
    };
    let vh = if full_matrices {
        vh_full.narrow(-2, 0, k)?
    } else {
        vh_full.clone()
    };
    let g_u = match g_u_in {
        Some(g) if full_matrices => Some(g.narrow(-1, 0, k)?),
        Some(g) => Some(g.clone()),
        None => None,
    };
    let g_vh = match g_vh_in {
        Some(g) if full_matrices => Some(g.narrow(-2, 0, k)?),
        Some(g) => Some(g.clone()),
        None => None,
    };

    let m = u.dims()[u.rank() - 2];
    let n = vh.dims()[vh.rank() - 1];

    // Fast path when only singular values are differentiated.
    if g_u.is_none() && g_vh.is_none() {
        let Some(gs) = g_s_in else {
            return Ok(None);
        };
        let ga = if m >= n {
            u.matmul(&gs.unsqueeze(-1)?.mul(&vh)?)?
        } else {
            u.mul(&gs.unsqueeze(-2)?)?.matmul(&vh)?
        };
        return Ok(Some(ga));
    }

    let j_u = match &g_u {
        Some(gu) => Some(adjoint(&u)?.matmul(gu)?),
        None => None,
    };
    // Note: j_vh_h = Vh @ gVh^H = (gVh @ Vh^H)^H, so skew(j_vh_h) = J_V^H - J_V.
    let j_vh_h = match &g_vh {
        Some(gvh) => Some(vh.matmul(&adjoint(gvh)?)?),
        None => None,
    };

    let skew_h = |x: &Tensor| -> FireResult<Tensor> { x.sub(&adjoint(x)?) };
    let ug = match &j_u {
        Some(ju) => Some(zero_diag_any(&skew_h(ju)?)?),
        None => None,
    };
    let vg = match &j_vh_h {
        Some(jv) => Some(zero_diag_any(&skew_h(jv)?)?),
        None => None,
    };

    let s2 = s.mul(s)?;
    let e_raw = s2.unsqueeze(-2)?.sub(&s2.unsqueeze(-1)?)?;
    let e = set_diag_to_one_any(&e_raw)?;

    let mut core = match (&ug, &vg) {
        (Some(ug_t), Some(vg_t)) => ug_t
            .mul(&s.unsqueeze(-2)?)?
            .add(&s.unsqueeze(-1)?.mul(vg_t)?)?
            .div(&e)?,
        (Some(ug_t), None) => ug_t.div(&e)?.mul(&s.unsqueeze(-2)?)?,
        (None, Some(vg_t)) => s.unsqueeze(-1)?.mul(&vg_t.div(&e)?)?,
        (None, None) => {
            return Err(FireError::BackendError(
                "complex_svd_backward_impl: missing gU/gVh".into(),
            ));
        }
    };

    if let Some(gs) = g_s_in {
        core = core.add(&diag_embed_any(gs)?)?;
    }

    // Verify phase-invariance of complex singular-vector loss on non-Meta devices
    // (matching PyTorch `FunctionsManual.cpp:3974-3985`):
    //   Im(diag(U^H gU)) + Im(diag(Vh gVh^H)) ≈ 0.
    if u.device() != Device::Meta && k > 0 {
        let violated = no_grad(|| -> FireResult<bool> {
            let phase_err = match (&j_u, &j_vh_h) {
                (Some(ju), Some(jv_h)) => {
                    imag(&ju.diagonal(0, -2, -1)?)?.add(&imag(&jv_h.diagonal(0, -2, -1)?)?)?
                }
                (Some(ju), None) => imag(&ju.diagonal(0, -2, -1)?)?,
                (None, Some(jv_h)) => imag(&jv_h.diagonal(0, -2, -1)?)?,
                (None, None) => return Ok(false),
            }
            .abs()?;
            let scale = match (&g_u, &g_vh) {
                (Some(gu), Some(gvh)) => {
                    let su = gu.abs()?.square()?.sum_dim(-2, false)?.sqrt()?;
                    let sv = gvh.abs()?.square()?.sum_dim(-1, false)?.sqrt()?;
                    su.add(&sv)?
                }
                (Some(gu), None) => gu.abs()?.square()?.sum_dim(-2, false)?.sqrt()?,
                (None, Some(gvh)) => gvh.abs()?.square()?.sum_dim(-1, false)?.sqrt()?,
                (None, None) => return Ok(false),
            };
            let atol = scalar_const_f64_like(1e-2, &phase_err)?;
            let rtol = scalar_const_f64_like(1e-2, &phase_err)?;
            let tol = atol.add(&rtol.mul(&scale)?)?;
            phase_err.gt_tensor(&tol)?.any()
        })?;
        if violated {
            return Err(FireError::InvalidArgument(
                "svd_backward: The singular vectors in U and Vh are not unique for complex inputs; \
                 the loss function must be invariant to complex phase transformations of singular vectors"
                    .into(),
            ));
        }
    }

    // Complex diagonal phase coupling term:
    // i * 0.5 * (Im(diag(U^H gU)) + Im(diag(gVh Vh^H))) / s.
    // Since j_vh_h = (gVh Vh^H)^H, Im(diag(gVh Vh^H)) = -Im(diag(j_vh_h)).
    let im_diag_sum: Option<Tensor> = match (&j_u, &j_vh_h) {
        (Some(ju), Some(jv_h)) => {
            let im_u = imag(&ju.diagonal(0, -2, -1)?)?;
            let im_v = imag(&jv_h.diagonal(0, -2, -1)?)?.neg()?;
            Some(im_u.add(&im_v)?)
        }
        (Some(ju), None) => Some(imag(&ju.diagonal(0, -2, -1)?)?),
        (None, Some(jv_h)) => Some(imag(&jv_h.diagonal(0, -2, -1)?)?.neg()?),
        (None, None) => None,
    };
    if let Some(im_sum) = im_diag_sum {
        let half = scalar_const_f64_like(0.5, s)?;
        let zero_s = Tensor::zeros_like(s)?;
        let one_s = Tensor::ones_like(s)?;
        let nonzero = no_grad(|| s.gt_scalar(0.0))?;
        let safe_s = no_grad(|| Tensor::where_cond(&nonzero, s, &one_s))?;
        let diag_im = Tensor::where_cond(&nonzero, &im_sum.mul(&half)?.div(&safe_s)?, &zero_s)?;
        let diag_c = complex(&zero_s, &diag_im)?;
        core = core.add(&diag_embed_any(&diag_c)?)?;
    }

    let ga = if m > n {
        if let Some(gu) = &g_u {
            let gu_sinv = gu.div(&s.unsqueeze(-2)?)?;
            let proj = gu_sinv.sub(&u.matmul(&adjoint(&u)?.matmul(&gu_sinv)?)?)?;
            u.matmul(&core)?.add(&proj)?.matmul(&vh)?
        } else {
            u.matmul(&core.matmul(&vh)?)?
        }
    } else if m < n {
        if let Some(gvh) = &g_vh {
            let sinv_gvh = gvh.div(&s.unsqueeze(-1)?)?;
            let proj = sinv_gvh.sub(&sinv_gvh.matmul(&adjoint(&vh)?)?.matmul(&vh)?)?;
            u.matmul(&core.matmul(&vh)?.add(&proj)?)?
        } else {
            u.matmul(&core)?.matmul(&vh)?
        }
    } else {
        u.matmul(&core.matmul(&vh)?)?
    };

    Ok(Some(ga))
}

/// Verifies that a loss depending on complex eigenvectors `V` is invariant to per-column phase
/// transformations `v_j -> e^{i theta_j} v_j` (matching PyTorch `FunctionsManual.cpp:4090-4103`).
fn check_eigenvector_phase_invariance(op: &str, vh_gv: &Tensor, gv: &Tensor) -> FireResult<()> {
    let violated = no_grad(|| -> FireResult<bool> {
        let im_diag = imag(&vh_gv.diagonal(0, -2, -1)?)?.abs()?;
        let col_norm = gv.abs()?.square()?.sum_dim(-2, false)?.sqrt()?;
        let atol = scalar_const_f64_like(1e-2, &im_diag)?;
        let rtol = scalar_const_f64_like(1e-2, &im_diag)?;
        let tol = atol.add(&rtol.mul(&col_norm)?)?;
        im_diag.gt_tensor(&tol)?.any()
    })?;
    if violated {
        return Err(FireError::InvalidArgument(format!(
            "{op}: The eigenvectors in V are not unique for complex outputs; \
             the loss function must be invariant to complex phase transformations of eigenvectors"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. General Non-Symmetric `eig` / `eigvals` (Real + Complex)
// ---------------------------------------------------------------------------

struct EigSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    input_is_real: bool,
    liveness: Arc<()>,
}

impl Drop for EigSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct EigBackward {
    shared: Arc<EigSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for EigBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_w, saved_v) = self.shared.state.get()?;
        let g_w = grad_outputs.first().and_then(Option::as_ref);
        let g_v = grad_outputs.get(1).and_then(Option::as_ref);
        if g_w.is_none() && g_v.is_none() {
            return Ok(vec![None]);
        }
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let w = saved_w.check_and_get()?;
        let v = saved_v.check_and_get()?;
        let vh = adjoint(v)?;

        // Wirtinger formula for A V = V diag(w):
        //   dL/dA = V^{-H} (diag(g_w) + F^* ⊙ (V^H g_v)) V^H
        // where F^*_{ij} = 1 / (w_j^* - w_i^*) for i != j and 0 for i == j.
        let rhs = match (g_w, g_v) {
            (Some(gw), None) => gw.unsqueeze(-1)?.mul(&vh)?,
            (_, Some(gv)) => {
                // Project G_V onto the tangent space of unit-norm columns (||v_j||_2 = 1):
                //   V^H (G_V - V diag(Re(diag(V^H G_V)))) = V^H G_V - (V^H V) diag(Re(diag(V^H G_V)))
                let vh_gv = vh.matmul(gv)?;
                if a.device() != Device::Meta {
                    check_eigenvector_phase_invariance("eig_backward", &vh_gv, gv)?;
                }
                let diag_re = real(&vh_gv.diagonal(0, -2, -1)?)?;
                let vh_v = vh.matmul(v)?;
                let projected = vh_gv.sub(&vh_v.mul(&diag_re.unsqueeze(-2)?)?)?;
                let vh_gv_off = zero_diag_any(&projected)?;
                let e_conj_raw = w.unsqueeze(-2)?.sub(&w.unsqueeze(-1)?)?.conj()?;
                let e_conj = set_diag_to_one_any(&e_conj_raw)?;
                let mut core = vh_gv_off.div(&e_conj)?;
                if let Some(gw) = g_w {
                    core = core.add(&diag_embed_any(gw)?)?;
                }
                core.matmul(&vh)?
            }
            (None, None) => return Ok(vec![None]),
        };

        let ga_c = complex_solve(&vh, &rhs)?;
        let ga = if self.shared.input_is_real {
            real(&ga_c)?
        } else {
            ga_c
        };
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct EigvalsBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_is_real: bool,
}

impl GradNode for EigvalsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_v) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let v = saved_v.check_and_get()?;
        let vh = adjoint(v)?;
        let rhs = grad_output.unsqueeze(-1)?.mul(&vh)?;
        let ga_c = complex_solve(&vh, &rhs)?;
        let ga = if self.input_is_real {
            real(&ga_c)?
        } else {
            ga_c
        };
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes the general non-symmetric eigendecomposition `A @ V = V @ diag(W)` for real
/// (`F32`, `F64`) or complex (`Complex64`, `Complex128`) square matrices `[..., N, N]`,
/// matching `torch.linalg.eig`.
///
/// Always returns `(eigenvalues [..., N], eigenvectors [..., N, N])` in `Complex64` (for
/// `F32`/`Complex64`) or `Complex128` (for `F64`/`Complex128`), with analytical Wirtinger /
/// real-projected backward.
pub fn eig(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    let out_dtype = eig_out_dtype("eig", a.dtype())?;
    let (batch, n) = require_square_shape(a.shape(), "eig")?;
    let w_shape = shape_with_tail(batch, &[n])?;
    let v_shape = a.shape().clone();

    let (w_buf, v_buf_opt) = a.with_view(|va| run_eig(va, true))?;
    let v_buf = v_buf_opt
        .ok_or_else(|| FireError::BackendError("eig: backend omitted eigenvector buffer".into()))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, out_dtype);
    let raw_v = Tensor::from_storage_buffer(v_buf, v_shape, out_dtype);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_w, raw_v));
    }
    check_non_inference_outputs("eig", &[&raw_w, &raw_v])?;

    let shared = Arc::new(EigSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_w)?,
            SavedTensor::save(&raw_v)?,
        )),
        input_is_real: !a.dtype().is_complex(),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let w_out = raw_w.attach_grad_fn(Arc::new(EigBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let v_out = raw_v.attach_grad_fn(Arc::new(EigBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((w_out, v_out))
}

/// Computes only the eigenvalues `W [..., N]` of a general non-symmetric real (`F32`, `F64`)
/// or complex (`Complex64`, `Complex128`) square matrix `[..., N, N]`, matching
/// `torch.linalg.eigvals`.
///
/// Always returns `Complex64` (for `F32`/`Complex64`) or `Complex128` (for `F64`/`Complex128`),
/// with analytical Wirtinger / real-projected backward.
pub fn eigvals(a: &Tensor) -> FireResult<Tensor> {
    let out_dtype = eig_out_dtype("eigvals", a.dtype())?;
    let (batch, n) = require_square_shape(a.shape(), "eigvals")?;
    let w_shape = shape_with_tail(batch, &[n])?;

    let need_grad = is_grad_enabled() && a.requires_grad();
    let (w_buf, v_buf_opt) = a.with_view(|va| run_eig(va, need_grad))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, out_dtype);

    if !need_grad {
        return Ok(raw_w);
    }
    check_non_inference_outputs("eigvals", &[&raw_w])?;
    let v_buf = v_buf_opt.ok_or_else(|| {
        FireError::BackendError("eigvals: backend omitted eigenvector buffer for backward".into())
    })?;
    let raw_v = Tensor::from_storage_buffer(v_buf, a.shape().clone(), out_dtype);
    let node = EigvalsBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(&raw_v)?)),
        input_is_real: !a.dtype().is_complex(),
    };
    Ok(raw_w.attach_grad_fn(Arc::new(node)))
}

// ---------------------------------------------------------------------------
// 2. Complex Analytical GradNodes for All `fire.linalg` Decompositions & Solvers
// ---------------------------------------------------------------------------

struct ComplexQrSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    mode: QrMode,
    liveness: Arc<()>,
}

impl Drop for ComplexQrSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexQrBackward {
    shared: Arc<ComplexQrSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexQrBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_q, saved_r) = self.shared.state.get()?;
        if self.shared.mode == QrMode::R {
            return Err(FireError::InvalidArgument(
                "qr: backward is not supported for QrMode::R; use QrMode::Reduced".into(),
            ));
        }
        let g_q = grad_outputs.first().and_then(Option::as_ref);
        let g_r = grad_outputs.get(1).and_then(Option::as_ref);
        let q = saved_q.check_and_get()?;
        let r = saved_r.check_and_get()?;
        let m = q.dims()[q.rank() - 2];
        let n = r.dims()[r.rank() - 1];

        if self.shared.mode == QrMode::Complete && m > n {
            return Err(FireError::InvalidArgument(
                "qr: backward is not supported for QrMode::Complete when M > N".into(),
            ));
        }
        if g_q.is_none() && g_r.is_none() {
            return Ok(vec![None]);
        }
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }

        // M = gR @ R^H - Q^H @ gQ
        let g_tmp = match (g_q, g_r) {
            (Some(gq), Some(gr)) => gr.matmul(&adjoint(r)?)?.sub(&adjoint(q)?.matmul(gq)?)?,
            (Some(gq), None) => adjoint(q)?.matmul(gq)?.neg()?,
            (None, Some(gr)) => gr.matmul(&adjoint(r)?)?,
            (None, None) => return Ok(vec![None]),
        };

        let ga = if m >= n {
            // Exact PyTorch/LAPACK real-diagonal-R gauge (`FunctionsManual.cpp:4455-4475`):
            // sym = triu(M, 1) + triu(M, 1)^H + diag(Re(diag(M)) + 0i).
            let strict_upper = complex_triu(&g_tmp, 1)?;
            let diag_re_part = real(&g_tmp.diagonal(0, -2, -1)?)?;
            let zeros_real = Tensor::zeros_like(&diag_re_part)?;
            let diag_re = complex(&diag_re_part, &zeros_real)?;
            let sym = strict_upper
                .add(&adjoint(&strict_upper)?)?
                .add(&diag_embed_any(&diag_re)?)?;
            let mut rhs = q.matmul(&sym)?;
            if let Some(gq) = g_q {
                rhs = rhs.add(gq)?;
            }
            complex_solve_triangular(&adjoint(r)?, &rhs, false, false, false)?
        } else {
            // Exact PyTorch/LAPACK real-diagonal-R gauge for wide matrices (m < n):
            // tril_skew = tril(N - N^H, -1) + diag(0 + i * Im(diag(N))), where N = -M.
            let neg_g = g_tmp.neg()?;
            let strict_lower = complex_tril(&neg_g.sub(&adjoint(&neg_g)?)?, -1)?;
            let diag_im_part = imag(&neg_g.diagonal(0, -2, -1)?)?;
            let zeros_real = Tensor::zeros_like(&diag_im_part)?;
            let diag_im = complex(&zeros_real, &diag_im_part)?;
            let tril_skew = strict_lower.add(&diag_embed_any(&diag_im)?)?;
            let rhs = q.matmul(&tril_skew)?;
            let r1 = r.narrow(-1, 0, m)?;
            let ga_left = complex_solve_triangular(&adjoint(&r1)?, &rhs, false, false, false)?;
            let mut pad_dims = r.dims().to_vec();
            let last = pad_dims.len() - 1;
            pad_dims[last] = n - m;
            let zeros_right = Tensor::zeros(&pad_dims, r.dtype(), r.device())?;
            let mut full = Tensor::cat(&[&ga_left, &zeros_right], -1)?;
            if let Some(gr) = g_r {
                full = full.add(&q.matmul(gr)?)?;
            }
            full
        };

        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct ComplexSvdSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    full_matrices: bool,
    liveness: Arc<()>,
}

impl Drop for ComplexSvdSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexSvdBackward {
    shared: Arc<ComplexSvdSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexSvdBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_u, saved_s, saved_vh) = self.shared.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let u = saved_u.check_and_get()?;
        let s = saved_s.check_and_get()?;
        let vh = saved_vh.check_and_get()?;
        let g_u = grad_outputs.first().and_then(Option::as_ref);
        let g_s = grad_outputs.get(1).and_then(Option::as_ref);
        let g_vh = grad_outputs.get(2).and_then(Option::as_ref);
        let ga = complex_svd_backward_impl(g_u, g_s, g_vh, u, s, vh, self.shared.full_matrices)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct ComplexSvdvalsBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for ComplexSvdvalsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_u, saved_vh) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let u = saved_u.check_and_get()?;
        let vh = saved_vh.check_and_get()?;
        let m = u.dims()[u.rank() - 2];
        let n = vh.dims()[vh.rank() - 1];
        let ga = if m >= n {
            u.matmul(&grad_output.unsqueeze(-1)?.mul(vh)?)?
        } else {
            u.mul(&grad_output.unsqueeze(-2)?)?.matmul(vh)?
        };
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexCholeskyBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    upper: bool,
}

impl GradNode for ComplexCholeskyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_l) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let l = if is_grad_enabled() && a.requires_grad() {
            complex_cholesky(saved_a.check_and_get()?, self.upper)?
        } else {
            saved_l.check_and_get()?.clone()
        };
        let l_ = if self.upper { adjoint(&l)? } else { l };
        let gl_ = if self.upper {
            adjoint(grad_output)?
        } else {
            grad_output.clone()
        };

        let half = real_scalar_const_like(0.5, &gl_)?;
        let m = adjoint(&l_)?.matmul(&gl_)?;
        let m_strict = complex_tril(&m, -1)?;
        let m_diag_re = real(&m.diagonal(0, -2, -1)?)?;
        let m_diag = diag_embed_any(&m_diag_re)?;
        let phi = m_strict
            .add(&adjoint(&m_strict)?)?
            .add(&m_diag)?
            .mul(&half)?;
        let step1 = complex_solve_triangular(&adjoint(&l_)?, &phi, true, true, false)?;
        let raw_ga = complex_solve_triangular(&l_, &step1, false, false, false)?;
        let herm_ga = raw_ga.add(&adjoint(&raw_ga)?)?.mul(&half)?;
        Ok(vec![Some(herm_ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexLuSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for ComplexLuSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexLuBackward {
    shared: Arc<ComplexLuSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexLuBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_p, saved_l, saved_u) = self.shared.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let g_p = grad_outputs.first().and_then(Option::as_ref);
        let g_l = grad_outputs.get(1).and_then(Option::as_ref);
        let g_u = grad_outputs.get(2).and_then(Option::as_ref);
        if g_l.is_none() && g_u.is_none() {
            return Ok(vec![if g_p.is_some() {
                Some(Tensor::zeros_like(&a)?)
            } else {
                None
            }]);
        }
        let p = saved_p.check_and_get()?;
        let l = saved_l.check_and_get()?;
        let u = saved_u.check_and_get()?;
        let ga = complex_lu_backward_impl(g_l, g_u, p, l, u)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct ComplexLuFactorBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for ComplexLuFactorBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_lu, saved_piv) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let lu_t = saved_lu.check_and_get()?;
        let piv_t = saved_piv.check_and_get()?;
        let (p, l, u) = unpack_complex_lu_tensors(lu_t, piv_t)?;
        let m = lu_t.dims()[lu_t.rank() - 2];
        let n = lu_t.dims()[lu_t.rank() - 1];
        let k = m.min(n);
        let l_grad = grad_output.narrow(-1, 0, k)?;
        let u_grad = grad_output.narrow(-2, 0, k)?;
        let ga = complex_lu_backward_impl(Some(&l_grad), Some(&u_grad), &p, &l, &u)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexLuSolveBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    left: bool,
    adjoint_flag: bool,
}

impl GradNode for ComplexLuSolveBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(lu, b, _, _, _)| vec![lu.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (lu_orig, b_orig, saved_lu, saved_piv, saved_x) = self.state.get()?;
        let lu_val = saved_lu.check_and_get()?;
        let piv_val = saved_piv.check_and_get()?;
        let x_val = saved_x.check_and_get()?;

        let g_b = if b_orig.requires_grad() {
            let gb_full =
                complex_lu_solve(lu_val, piv_val, grad_output, self.left, !self.adjoint_flag)?;
            Some(reduce_complex_grad_to_shape(&gb_full, b_orig.shape())?)
        } else {
            None
        };

        let g_lu = if lu_orig.requires_grad() {
            let (p, l, u) = unpack_complex_lu_tensors(lu_val, piv_val)?;
            let raw_lu = if self.left != self.adjoint_flag {
                let gx_op = if self.left {
                    grad_output.clone()
                } else {
                    adjoint(grad_output)?
                };
                let x_op = if self.left {
                    adjoint(x_val)?
                } else {
                    x_val.clone()
                };
                let prod = gx_op.matmul(&x_op)?.neg()?;
                let g_r = complex_solve_triangular(&adjoint(&u)?, &prod, false, true, false)?;
                let g_l = complex_tril(
                    &complex_solve_triangular(
                        &adjoint(&l)?,
                        &g_r.matmul(&adjoint(&u)?)?,
                        true,
                        true,
                        true,
                    )?,
                    -1,
                )?;
                g_l.add(&complex_triu(&g_r, 0)?)?
            } else {
                let x_op = if self.left {
                    x_val.clone()
                } else {
                    adjoint(x_val)?
                };
                let gx_op = if self.left {
                    adjoint(grad_output)?
                } else {
                    grad_output.clone()
                };
                let g_r0 = adjoint(&p)?
                    .matmul(&x_op)?
                    .matmul(&gx_op)?
                    .matmul(&p)?
                    .neg()?;
                let g_r = complex_solve_triangular(&adjoint(&l)?, &g_r0, true, false, true)?;
                let g_u = complex_triu(
                    &complex_solve_triangular(
                        &adjoint(&u)?,
                        &adjoint(&l)?.matmul(&g_r)?,
                        false,
                        false,
                        false,
                    )?,
                    0,
                )?;
                complex_tril(&g_r, -1)?.add(&g_u)?
            };
            Some(reduce_complex_grad_to_shape(&raw_lu, lu_orig.shape())?)
        } else {
            None
        };

        Ok(vec![g_lu, g_b])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexSolveBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    vec_rhs: bool,
}

impl GradNode for ComplexSolveBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_x) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_b = b_orig.requires_grad();
        if !need_a && !need_b {
            return Ok(vec![None, None]);
        }

        let gx_mat = if self.vec_rhs {
            grad_output.unsqueeze(-1)?
        } else {
            grad_output.clone()
        };
        let a_val = saved_a.check_and_get()?;
        let gb_mat = complex_solve(&adjoint(a_val)?, &gx_mat)?;

        let ga = if need_a {
            let x_val = if is_grad_enabled() {
                complex_solve(a_val, saved_b.check_and_get()?)?
            } else {
                saved_x.check_and_get()?.clone()
            };
            let x_mat = if self.vec_rhs {
                x_val.unsqueeze(-1)?
            } else {
                x_val
            };
            let raw_ga = gb_mat.matmul(&adjoint(&x_mat)?)?.neg()?;
            Some(reduce_complex_grad_to_shape(&raw_ga, a_orig.shape())?)
        } else {
            None
        };

        let gb = if need_b {
            let raw_gb = if self.vec_rhs {
                gb_mat.squeeze_dim(-1)?
            } else {
                gb_mat
            };
            Some(reduce_complex_grad_to_shape(&raw_gb, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexSolveTriangularBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    upper: bool,
    left: bool,
    unitriangular: bool,
}

impl GradNode for ComplexSolveTriangularBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_x) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_b = b_orig.requires_grad();
        if !need_a && !need_b {
            return Ok(vec![None, None]);
        }

        let a_val = saved_a.check_and_get()?;
        let gb_full = complex_solve_triangular(
            &adjoint(a_val)?,
            grad_output,
            !self.upper,
            self.left,
            self.unitriangular,
        )?;

        let ga = if need_a {
            let x_val = if is_grad_enabled() {
                complex_solve_triangular(
                    a_val,
                    saved_b.check_and_get()?,
                    self.upper,
                    self.left,
                    self.unitriangular,
                )?
            } else {
                saved_x.check_and_get()?.clone()
            };
            let x_h = adjoint(&x_val)?;
            let raw = if self.left {
                gb_full.matmul(&x_h)?.neg()?
            } else {
                x_h.matmul(&gb_full)?.neg()?
            };
            let diag_off = isize::from(self.unitriangular);
            let masked = if self.upper {
                complex_triu(&raw, diag_off)?
            } else {
                complex_tril(&raw, -diag_off)?
            };
            Some(reduce_complex_grad_to_shape(&masked, a_orig.shape())?)
        } else {
            None
        };

        let gb = if need_b {
            Some(reduce_complex_grad_to_shape(&gb_full, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexInvBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    is_ex: bool,
}

impl GradNode for ComplexInvBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_inv) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let inv_val = if is_grad_enabled() && a.requires_grad() {
            if self.is_ex {
                complex_inv_ex(saved_a.check_and_get()?)?.0
            } else {
                complex_inv(saved_a.check_and_get()?)?
            }
        } else {
            saved_inv.check_and_get()?.clone()
        };
        let inv_h = adjoint(&inv_val)?;
        let ga = inv_h.matmul(&grad_output.matmul(&inv_h)?)?.neg()?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexPinvBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    rcond: Option<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
}

impl GradNode for ComplexPinvBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_pinv) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let a_val = saved_a.check_and_get()?;
        let pinv_val = if is_grad_enabled() && a.requires_grad() {
            complex_pinv(a_val, self.rcond, self.atol, self.rtol)?
        } else {
            saved_pinv.check_and_get()?.clone()
        };
        let ga = complex_pinv_backward_impl(grad_output, &pinv_val, a_val)?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexEighSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for ComplexEighSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexEighBackward {
    shared: Arc<ComplexEighSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexEighBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_w, saved_v) = self.shared.state.get()?;
        let g_w = grad_outputs.first().and_then(Option::as_ref);
        let g_v = grad_outputs.get(1).and_then(Option::as_ref);
        if g_w.is_none() && g_v.is_none() {
            return Ok(vec![None]);
        }
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let w = saved_w.check_and_get()?;
        let v = saved_v.check_and_get()?;
        let vh = adjoint(v)?;
        let half = real_scalar_const_like(0.5, v)?;

        let raw_ga = match g_v {
            None => {
                let Some(gw) = g_w else {
                    return Ok(vec![None]);
                };
                v.mul(&gw.unsqueeze(-2)?)?.matmul(&vh)?
            }
            Some(gv) => {
                let vh_gv = vh.matmul(gv)?;
                if a.device() != Device::Meta {
                    check_eigenvector_phase_invariance("eigh_backward", &vh_gv, gv)?;
                }
                // Skew-Hermitian off-diagonal part: 0.5 * (V^H gV - gV^H V) with zeroed diagonal.
                let skew = zero_diag_any(&vh_gv.sub(&adjoint(&vh_gv)?)?.mul(&half)?)?;
                let e_raw = w.unsqueeze(-2)?.sub(&w.unsqueeze(-1)?)?;
                let e = set_diag_to_one_any(&e_raw)?;
                let mut core = skew.div(&e)?;
                if let Some(gw) = g_w {
                    core = core.add(&diag_embed_any(gw)?)?;
                }
                v.matmul(&core.matmul(&vh)?)?
            }
        };

        let herm_ga = raw_ga.add(&adjoint(&raw_ga)?)?.mul(&half)?;
        Ok(vec![Some(herm_ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct ComplexEigvalshBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for ComplexEigvalshBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_v) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let v = saved_v.check_and_get()?;
        let half = real_scalar_const_like(0.5, v)?;
        let raw_ga = v.mul(&grad_output.unsqueeze(-2)?)?.matmul(&adjoint(v)?)?;
        let herm_ga = raw_ga.add(&adjoint(&raw_ga)?)?.mul(&half)?;
        Ok(vec![Some(herm_ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexDetBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for ComplexDetBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_det) = self.state.get()?;
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let n = a.dims()[a.rank() - 1];
        if n == 1 {
            let ga = grad_output
                .unsqueeze(-1)?
                .unsqueeze(-1)?
                .expand(a.dims())?
                .contiguous()?;
            return Ok(vec![Some(ga)]);
        }

        let a_val = saved_a.check_and_get()?;
        let det_val = saved_det.check_and_get()?;

        let is_singular_any = if a.device() == Device::Meta {
            false
        } else {
            no_grad(|| -> FireResult<bool> { det_val.abs()?.lt_scalar(1e-12)?.any() })?
        };

        let ga = if is_singular_any {
            // Exact complex adjugate Wirtinger gradient via SVD:
            //   dL/dA = g_y * conj(det(U)) * conj(det(Vh)) * U @ diag(D) @ Vh
            // where D_i = prod_{j != i} S_j.
            let (u, s, vh) = complex_svd(a_val, false)?;
            let det_uv_conj = no_grad(|| complex_det(&u)?.mul(&complex_det(&vh)?)?.conj())?;
            let alpha = grad_output.mul(&det_uv_conj)?;
            let mut one_dims = s.dims().to_vec();
            let last = one_dims.len() - 1;
            one_dims[last] = 1;
            let ones_1 = Tensor::ones(&one_dims, s.dtype(), s.device())?;
            let prefix = Tensor::cat(&[&ones_1, &s.narrow(-1, 0, n - 1)?.cumprod(-1)?], -1)?;
            let suffix_rev = s
                .narrow(-1, 1, n - 1)?
                .flip(&[-1])?
                .cumprod(-1)?
                .flip(&[-1])?;
            let suffix = Tensor::cat(&[&suffix_rev, &ones_1], -1)?;
            let d_diag = prefix.mul(&suffix)?.mul(&alpha.unsqueeze(-1)?)?;
            u.mul(&d_diag.unsqueeze(-2)?)?.matmul(&vh)?
        } else {
            let det_for_bwd = if is_grad_enabled() && a.requires_grad() {
                complex_det(a_val)?
            } else {
                det_val.clone()
            };
            // dL/dA = g_y * conj(det(A)) * A^{-H}
            let scale = grad_output.mul(&det_for_bwd.conj()?)?;
            let mut vec_dims = a.dims()[..a.rank() - 1].to_vec();
            let last = vec_dims.len() - 1;
            vec_dims[last] = n;
            let d_vec = scale.unsqueeze(-1)?.expand(&vec_dims)?;
            let d_mat = diag_embed_any(&d_vec)?;
            complex_solve(&adjoint(a_val)?, &d_mat)?
        };

        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexSlogdetSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for ComplexSlogdetSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexSlogdetBackward {
    shared: Arc<ComplexSlogdetSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexSlogdetBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_sign) = self.shared.state.get()?;
        let g_sign = grad_outputs.first().and_then(Option::as_ref);
        let g_logabs = grad_outputs.get(1).and_then(Option::as_ref);
        if g_sign.is_none() && g_logabs.is_none() {
            return Ok(vec![None]);
        }
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }

        // Complex Wirtinger slogdet gradient:
        //   dL/dA = (g_logabs + i * Im(conj(sign) * g_sign)) * A^{-H}
        let batch_dims = &a.dims()[..a.rank() - 2];
        let real_dt = a.dtype().real_dtype();
        let coeff_re = match g_logabs {
            Some(g) => g.clone(),
            None => Tensor::zeros(batch_dims, real_dt, a.device())?,
        };
        let coeff_im = match g_sign {
            Some(gs) => {
                let s = saved_sign.check_and_get()?;
                imag(&s.conj()?.mul(gs)?)?
            }
            None => Tensor::zeros(batch_dims, real_dt, a.device())?,
        };
        let coeff = complex(&coeff_re, &coeff_im)?;

        let n = a.dims()[a.rank() - 1];
        let mut vec_dims = a.dims()[..a.rank() - 1].to_vec();
        let last = vec_dims.len() - 1;
        vec_dims[last] = n;
        let d_vec = coeff.unsqueeze(-1)?.expand(&vec_dims)?;
        let d_mat = diag_embed_any(&d_vec)?;
        let a_val = saved_a.check_and_get()?;
        let ga = complex_solve(&adjoint(a_val)?, &d_mat)?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct ComplexLstsqSharedState {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    vec_rhs: bool,
    rcond: Option<f64>,
    liveness: Arc<()>,
}

impl Drop for ComplexLstsqSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct ComplexLstsqBackward {
    shared: Arc<ComplexLstsqSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for ComplexLstsqBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, b, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, self.total_outs))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; self.total_outs];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_x) = self.shared.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_b = b_orig.requires_grad();
        let g_sol = grad_outputs.first().and_then(Option::as_ref);
        let g_res = grad_outputs
            .get(1)
            .and_then(Option::as_ref)
            .filter(|t| t.numel() > 0);
        let g_sv = grad_outputs.get(2).and_then(Option::as_ref);

        if (!need_a && !need_b) || (g_sol.is_none() && g_res.is_none() && g_sv.is_none()) {
            return Ok(vec![None, None]);
        }

        let a_val = saved_a.check_and_get()?;
        let b_val = saved_b.check_and_get()?;
        let x_val = saved_x.check_and_get()?;
        let vec_rhs = self.shared.vec_rhs;

        let b_mat = if vec_rhs {
            b_val.unsqueeze(-1)?
        } else {
            b_val.clone()
        };

        let mut ga_acc: Option<Tensor> = None;
        let mut gb_acc: Option<Tensor> = None;

        if let Some(gx_raw) = g_sol {
            let gx = if vec_rhs {
                gx_raw.unsqueeze(-1)?
            } else {
                gx_raw.clone()
            };
            let eff_rcond = self.shared.rcond.filter(|&r| r >= 0.0);
            let pinv_a = complex_pinv(a_val, eff_rcond, None, None)?;
            if need_a {
                let pinv_grad = gx.matmul(&adjoint(&b_mat)?)?;
                let ga_x = reduce_complex_grad_to_shape(
                    &complex_pinv_backward_impl(&pinv_grad, &pinv_a, a_val)?,
                    a_orig.shape(),
                )?;
                ga_acc = Some(ga_x);
            }
            if need_b {
                let gb_mat = adjoint(&pinv_a)?.matmul(&gx)?;
                let gb_unsq = if vec_rhs {
                    gb_mat.squeeze_dim(-1)?
                } else {
                    gb_mat
                };
                gb_acc = Some(reduce_complex_grad_to_shape(&gb_unsq, b_orig.shape())?);
            }
        }

        if let Some(gl_raw) = g_res {
            let x_mat = if vec_rhs {
                x_val.unsqueeze(-1)?
            } else {
                x_val.clone()
            };
            let resid = a_val.matmul(&x_mat)?.sub(&b_mat)?;
            let gl = if vec_rhs {
                gl_raw.unsqueeze(-1)?.unsqueeze(-2)?
            } else {
                gl_raw.unsqueeze(-2)?
            };
            let two = real_scalar_const_like(2.0, &resid)?;
            let gl_r = gl.mul(&resid)?;
            if need_a {
                let ga_l = reduce_complex_grad_to_shape(
                    &gl_r.matmul(&adjoint(&x_mat)?)?.mul(&two)?,
                    a_orig.shape(),
                )?;
                ga_acc = Some(match ga_acc {
                    Some(prev) => prev.add(&ga_l)?,
                    None => ga_l,
                });
            }
            if need_b {
                let gb_l_mat = gl_r.mul(&two)?.neg()?;
                let gb_l_unsq = if vec_rhs {
                    gb_l_mat.squeeze_dim(-1)?
                } else {
                    gb_l_mat
                };
                let gb_l = reduce_complex_grad_to_shape(&gb_l_unsq, b_orig.shape())?;
                gb_acc = Some(match gb_acc {
                    Some(prev) => prev.add(&gb_l)?,
                    None => gb_l,
                });
            }
        }

        if let Some(gsv) = g_sv {
            if need_a {
                let (u, _, vh) = no_grad(|| complex_svd(a_val, false))?;
                let m = u.dims()[u.rank() - 2];
                let n = vh.dims()[vh.rank() - 1];
                let ga_sv = if m >= n {
                    u.matmul(&gsv.unsqueeze(-1)?.mul(&vh)?)?
                } else {
                    u.mul(&gsv.unsqueeze(-2)?)?.matmul(&vh)?
                };
                ga_acc = Some(match ga_acc {
                    Some(prev) => prev.add(&ga_sv)?,
                    None => ga_sv,
                });
            }
        }

        Ok(vec![ga_acc, gb_acc])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

// ---------------------------------------------------------------------------
// 3. Complex `fire.linalg` Entrypoints Dispatched from `linalg_full.rs`
// ---------------------------------------------------------------------------

pub(crate) fn complex_qr(a: &Tensor, mode: QrMode) -> FireResult<(Tensor, Tensor)> {
    validate_complex_dtype("qr", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "qr")?;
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

    let (q_buf, r_buf) = a.with_view(|va| run_complex_qr(va, mode))?;
    let raw_q = Tensor::from_storage_buffer(q_buf, q_shape, a.dtype());
    let raw_r = Tensor::from_storage_buffer(r_buf, r_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_q, raw_r));
    }
    check_non_inference_outputs("qr", &[&raw_q, &raw_r])?;

    let shared = Arc::new(ComplexQrSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_q)?,
            SavedTensor::save(&raw_r)?,
        )),
        mode,
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let q_out = if mode == QrMode::R {
        raw_q
    } else {
        raw_q.attach_grad_fn(Arc::new(ComplexQrBackward {
            shared: Arc::clone(&shared),
            group_id: gid,
            out_idx: 0,
            total_outs: 2,
        }))
    };
    let r_out = raw_r.attach_grad_fn(Arc::new(ComplexQrBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((q_out, r_out))
}

pub(crate) fn complex_svd(a: &Tensor, full_matrices: bool) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_complex_dtype("svd", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "svd")?;
    let k = m.min(n);
    let real_dt = a.dtype().real_dtype();
    let u_shape = shape_with_tail(batch, &[m, if full_matrices { m } else { k }])?;
    let s_shape = shape_with_tail(batch, &[k])?;
    let vh_shape = shape_with_tail(batch, &[if full_matrices { n } else { k }, n])?;

    let (u_buf, s_buf, vh_buf) = a.with_view(|va| run_complex_svd(va, full_matrices))?;
    let raw_u = Tensor::from_storage_buffer(u_buf, u_shape, a.dtype());
    let raw_s = Tensor::from_storage_buffer(s_buf, s_shape, real_dt);
    let raw_vh = Tensor::from_storage_buffer(vh_buf, vh_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_u, raw_s, raw_vh));
    }
    check_non_inference_outputs("svd", &[&raw_u, &raw_s, &raw_vh])?;

    let shared = Arc::new(ComplexSvdSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_u)?,
            SavedTensor::save(&raw_s)?,
            SavedTensor::save(&raw_vh)?,
        )),
        full_matrices,
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let u_out = raw_u.attach_grad_fn(Arc::new(ComplexSvdBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let s_out = raw_s.attach_grad_fn(Arc::new(ComplexSvdBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let vh_out = raw_vh.attach_grad_fn(Arc::new(ComplexSvdBackward {
        shared,
        group_id: gid,
        out_idx: 2,
        total_outs: 3,
    }));
    Ok((u_out, s_out, vh_out))
}

pub(crate) fn complex_svdvals(a: &Tensor) -> FireResult<Tensor> {
    validate_complex_dtype("svdvals", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "svdvals")?;
    let k = m.min(n);
    let real_dt = a.dtype().real_dtype();
    let u_shape = shape_with_tail(batch, &[m, k])?;
    let s_shape = shape_with_tail(batch, &[k])?;
    let vh_shape = shape_with_tail(batch, &[k, n])?;

    let (u_buf, s_buf, vh_buf) = a.with_view(|va| run_complex_svd(va, false))?;
    let raw_s = Tensor::from_storage_buffer(s_buf, s_shape, real_dt);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_s);
    }
    check_non_inference_outputs("svdvals", &[&raw_s])?;
    let raw_u = Tensor::from_storage_buffer(u_buf, u_shape, a.dtype());
    let raw_vh = Tensor::from_storage_buffer(vh_buf, vh_shape, a.dtype());
    let node = ComplexSvdvalsBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_u)?,
            SavedTensor::save(&raw_vh)?,
        )),
    };
    Ok(raw_s.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_cholesky(a: &Tensor, upper: bool) -> FireResult<Tensor> {
    validate_complex_dtype("cholesky", a)?;
    let _ = require_square_shape(a.shape(), "cholesky")?;
    let out_buf = a.with_view(|va| run_complex_cholesky(va, upper))?;
    let raw_l = Tensor::from_storage_buffer(out_buf, a.shape().clone(), a.dtype());
    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_l);
    }
    check_non_inference_outputs("cholesky", &[&raw_l])?;
    let node = ComplexCholeskyBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(a)?, SavedTensor::save(&raw_l)?)),
        upper,
    };
    Ok(raw_l.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_lu_factor(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_complex_dtype("lu_factor", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "lu_factor")?;
    let k = m.min(n);
    let piv_shape = shape_with_tail(batch, &[k])?;

    let (lu_buf, piv_buf) = a.with_view(run_complex_lu_factor)?;
    let raw_lu = Tensor::from_storage_buffer(lu_buf, a.shape().clone(), a.dtype());
    let pivots = Tensor::from_storage_buffer(piv_buf, piv_shape, DType::I32);
    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_lu, pivots));
    }
    check_non_inference_outputs("lu_factor", &[&raw_lu])?;
    let node = ComplexLuFactorBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_lu)?,
            SavedTensor::save(&pivots)?,
        )),
    };
    Ok((raw_lu.attach_grad_fn(Arc::new(node)), pivots))
}

pub(crate) fn complex_lu(a: &Tensor) -> FireResult<(Tensor, Tensor, Tensor)> {
    validate_complex_dtype("lu", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "lu")?;
    let k = m.min(n);
    let p_shape = shape_with_tail(batch, &[m, m])?;
    let l_shape = shape_with_tail(batch, &[m, k])?;
    let u_shape = shape_with_tail(batch, &[k, n])?;

    let (p_buf, l_buf, u_buf) = a.with_view(run_complex_lu)?;
    let raw_p = Tensor::from_storage_buffer(p_buf, p_shape, a.dtype());
    let raw_l = Tensor::from_storage_buffer(l_buf, l_shape, a.dtype());
    let raw_u = Tensor::from_storage_buffer(u_buf, u_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_p, raw_l, raw_u));
    }
    check_non_inference_outputs("lu", &[&raw_p, &raw_l, &raw_u])?;

    let shared = Arc::new(ComplexLuSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_p)?,
            SavedTensor::save(&raw_l)?,
            SavedTensor::save(&raw_u)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let p_out = raw_p.attach_grad_fn(Arc::new(ComplexLuBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let l_out = raw_l.attach_grad_fn(Arc::new(ComplexLuBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let u_out = raw_u.attach_grad_fn(Arc::new(ComplexLuBackward {
        shared,
        group_id: gid,
        out_idx: 2,
        total_outs: 3,
    }));
    Ok((p_out, l_out, u_out))
}

pub(crate) fn complex_lu_solve(
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    adjoint_flag: bool,
) -> FireResult<Tensor> {
    validate_same_device("lu_solve", lu, pivots)?;
    validate_same_device("lu_solve", lu, b)?;
    validate_complex_dtype("lu_solve", lu)?;
    validate_same_dtype("lu_solve", lu, b)?;

    let (lu_batch, _) = require_square_shape(lu.shape(), "lu_solve")?;
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape(), "lu_solve")?;
    let out_batch = Shape::broadcast(&Shape::new(lu_batch), &Shape::new(b_batch))?;
    let out_shape = shape_with_tail(out_batch.dims(), &[b_rows, b_cols])?;

    let out_buf = Tensor::with_three_views(lu, pivots, b, |vlu, vp, vb| {
        run_complex_lu_solve(vlu, vp, vb, left, adjoint_flag)
    })?;
    let raw_x = Tensor::from_storage_buffer(out_buf, out_shape, lu.dtype());

    if !is_grad_enabled() || !(lu.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("lu_solve", &[&raw_x])?;
    let node = ComplexLuSolveBackward {
        state: SavedSlot::new((
            lu.clone(),
            b.clone(),
            SavedTensor::save(lu)?,
            SavedTensor::save(pivots)?,
            SavedTensor::save(&raw_x)?,
        )),
        left,
        adjoint_flag,
    };
    Ok(raw_x.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_solve(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("solve", a, b)?;
    validate_complex_dtype("solve", a)?;
    validate_same_dtype("solve", a, b)?;

    let (a_batch, n) = require_square_shape(a.shape(), "solve")?;
    if b.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "solve: B must have at least 1 dimension, got shape {}",
            b.shape()
        )));
    }
    let vec_rhs = is_vector_rhs(a.dims(), b.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let dims = b.dims();
        let r = dims.len();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape(), "solve")?
    };
    let out_batch = Shape::broadcast(&Shape::new(a_batch), &Shape::new(b_batch))?;
    let x_shape = if vec_rhs {
        shape_with_tail(out_batch.dims(), &[n])?
    } else {
        shape_with_tail(out_batch.dims(), &[b_rows, b_cols])?
    };

    let out_buf = Tensor::with_two_views(a, b, |va, vb| run_complex_solve(va, vb, true))?;
    let raw_x = Tensor::from_storage_buffer(out_buf, x_shape, a.dtype());

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("solve", &[&raw_x])?;
    let node = ComplexSolveBackward {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
            SavedTensor::save(&raw_x)?,
        )),
        vec_rhs,
    };
    Ok(raw_x.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_solve_triangular(
    a: &Tensor,
    b: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> FireResult<Tensor> {
    validate_same_device("solve_triangular", a, b)?;
    validate_complex_dtype("solve_triangular", a)?;
    validate_same_dtype("solve_triangular", a, b)?;

    let (a_batch, _) = require_square_shape(a.shape(), "solve_triangular")?;
    let (b_batch, b_rows, b_cols) = require_matrix_shape(b.shape(), "solve_triangular")?;
    let out_batch = Shape::broadcast(&Shape::new(a_batch), &Shape::new(b_batch))?;
    let out_shape = shape_with_tail(out_batch.dims(), &[b_rows, b_cols])?;

    let out_buf = Tensor::with_two_views(a, b, |va, vb| {
        run_complex_solve_triangular(va, vb, upper, left, unitriangular)
    })?;
    let raw_x = Tensor::from_storage_buffer(out_buf, out_shape, a.dtype());

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("solve_triangular", &[&raw_x])?;
    let node = ComplexSolveTriangularBackward {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
            SavedTensor::save(&raw_x)?,
        )),
        upper,
        left,
        unitriangular,
    };
    Ok(raw_x.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_inv(a: &Tensor) -> FireResult<Tensor> {
    validate_complex_dtype("inv", a)?;
    let _ = require_square_shape(a.shape(), "inv")?;
    let out_buf = a.with_view(run_complex_inv)?;
    let raw_inv = Tensor::from_storage_buffer(out_buf, a.shape().clone(), a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_inv);
    }
    check_non_inference_outputs("inv", &[&raw_inv])?;
    let node = ComplexInvBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_inv)?,
        )),
        is_ex: false,
    };
    Ok(raw_inv.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_inv_ex(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_complex_dtype("inv_ex", a)?;
    let (batch, _) = require_square_shape(a.shape(), "inv_ex")?;
    let info_shape = Shape::try_new(batch)?;

    let (inv_buf, info_buf) = a.with_view(run_complex_inv_ex)?;
    let raw_inv = Tensor::from_storage_buffer(inv_buf, a.shape().clone(), a.dtype());
    let info = Tensor::from_storage_buffer(info_buf, info_shape, DType::I32);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_inv, info));
    }
    check_non_inference_outputs("inv_ex", &[&raw_inv])?;
    let node = ComplexInvBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_inv)?,
        )),
        is_ex: true,
    };
    Ok((raw_inv.attach_grad_fn(Arc::new(node)), info))
}

pub(crate) fn complex_pinv(
    a: &Tensor,
    rcond: Option<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> FireResult<Tensor> {
    validate_complex_dtype("pinv", a)?;
    if a.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "pinv: expected tensor with at least 2 dimensions, got shape {}",
            a.shape()
        )));
    }
    if rcond.is_some() && (atol.is_some() || rtol.is_some()) {
        return Err(FireError::InvalidArgument(
            "pinv: cannot specify both rcond and atol/rtol".into(),
        ));
    }

    let dims = a.dims();
    let m = dims[dims.len() - 2];
    let n = dims[dims.len() - 1];
    let (eff_atol, eff_rtol) = if let Some(rc) = rcond {
        (0.0, rc)
    } else {
        let a_tol = atol.unwrap_or(0.0);
        let r_tol = match rtol {
            Some(r) => r,
            None => {
                if atol.is_some_and(|v| v > 0.0) {
                    0.0
                } else {
                    (m.max(n) as f64) * finfo(a.dtype())?.eps
                }
            }
        };
        (a_tol, r_tol)
    };

    let mut out_dims = dims[..dims.len() - 2].to_vec();
    out_dims.push(n);
    out_dims.push(m);
    let out_shape = Shape::try_new(&out_dims)?;

    let raw_pinv = if a.device() == Device::Meta || a.numel() == 0 {
        Tensor::zeros(out_shape.dims(), a.dtype(), a.device())?
    } else {
        no_grad(|| -> FireResult<Tensor> {
            let (u, s, vh) = complex_svd(a, false)?;
            let s_max = s.narrow(-1, 0, 1)?;
            let atol_t = scalar_const_f64_like(eff_atol, &s)?;
            let rtol_t = scalar_const_f64_like(eff_rtol, &s)?;
            let tol = atol_t.maximum(&rtol_t.mul(&s_max)?)?;
            let keep = s.gt_tensor(&tol)?;
            let safe_s = Tensor::where_cond(&keep, &s, &Tensor::ones_like(&s)?)?;
            let zero = Tensor::zeros_like(&s)?;
            let s_inv = Tensor::where_cond(&keep, &safe_s.reciprocal()?, &zero)?;
            // A^+ = Vh^H @ diag(s_inv) @ U^H
            let v = adjoint(&vh)?;
            let uh = adjoint(&u)?;
            v.mul(&s_inv.unsqueeze(-2)?)?.matmul(&uh)
        })?
    };

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_pinv);
    }
    check_non_inference_outputs("pinv", &[&raw_pinv])?;
    let node = ComplexPinvBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_pinv)?,
        )),
        rcond,
        atol,
        rtol,
    };
    Ok(raw_pinv.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_eigh(a: &Tensor, uplo: char) -> FireResult<(Tensor, Tensor)> {
    validate_complex_dtype("eigh", a)?;
    let uplo_upper = parse_uplo("eigh", uplo)?;
    let (batch, n) = require_square_shape(a.shape(), "eigh")?;
    let real_dt = a.dtype().real_dtype();
    let w_shape = shape_with_tail(batch, &[n])?;

    let (w_buf, v_buf) = a.with_view(|va| run_complex_eigh(va, uplo_upper))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, real_dt);
    let raw_v = Tensor::from_storage_buffer(v_buf, a.shape().clone(), a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_w, raw_v));
    }
    check_non_inference_outputs("eigh", &[&raw_w, &raw_v])?;

    let shared = Arc::new(ComplexEighSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_w)?,
            SavedTensor::save(&raw_v)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let w_out = raw_w.attach_grad_fn(Arc::new(ComplexEighBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let v_out = raw_v.attach_grad_fn(Arc::new(ComplexEighBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((w_out, v_out))
}

pub(crate) fn complex_eigvalsh(a: &Tensor, uplo: char) -> FireResult<Tensor> {
    validate_complex_dtype("eigvalsh", a)?;
    let uplo_upper = parse_uplo("eigvalsh", uplo)?;
    let (batch, n) = require_square_shape(a.shape(), "eigvalsh")?;
    let real_dt = a.dtype().real_dtype();
    let w_shape = shape_with_tail(batch, &[n])?;

    let (w_buf, v_buf) = a.with_view(|va| run_complex_eigh(va, uplo_upper))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, real_dt);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_w);
    }
    check_non_inference_outputs("eigvalsh", &[&raw_w])?;
    let raw_v = Tensor::from_storage_buffer(v_buf, a.shape().clone(), a.dtype());
    let node = ComplexEigvalshBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(&raw_v)?)),
    };
    Ok(raw_w.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_det(a: &Tensor) -> FireResult<Tensor> {
    validate_complex_dtype("det", a)?;
    let (batch, _) = require_square_shape(a.shape(), "det")?;
    let det_shape = Shape::try_new(batch)?;

    let det_buf = a.with_view(run_complex_det)?;
    let raw_det = Tensor::from_storage_buffer(det_buf, det_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_det);
    }
    check_non_inference_outputs("det", &[&raw_det])?;
    let node = ComplexDetBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_det)?,
        )),
    };
    Ok(raw_det.attach_grad_fn(Arc::new(node)))
}

pub(crate) fn complex_slogdet(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_complex_dtype("slogdet", a)?;
    let (batch, _) = require_square_shape(a.shape(), "slogdet")?;
    let out_shape = Shape::try_new(batch)?;
    let real_dt = a.dtype().real_dtype();

    let (sign_buf, log_buf) = a.with_view(run_complex_slogdet)?;
    let raw_sign = Tensor::from_storage_buffer(sign_buf, out_shape.clone(), a.dtype());
    let raw_log = Tensor::from_storage_buffer(log_buf, out_shape, real_dt);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_sign, raw_log));
    }
    check_non_inference_outputs("slogdet", &[&raw_sign, &raw_log])?;

    let shared = Arc::new(ComplexSlogdetSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_sign)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let sign_out = raw_sign.attach_grad_fn(Arc::new(ComplexSlogdetBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let log_out = raw_log.attach_grad_fn(Arc::new(ComplexSlogdetBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((sign_out, log_out))
}

pub(crate) fn complex_matrix_norm(
    a: &Tensor,
    ord: MatrixNormOrd,
    dims: (isize, isize),
    keepdim: bool,
) -> FireResult<Tensor> {
    validate_complex_dtype("matrix_norm", a)?;
    if a.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "matrix_norm: expected tensor with at least 2 dimensions, got shape {}",
            a.shape()
        )));
    }
    let d0 = a.shape().resolve_dim(dims.0)?;
    let d1 = a.shape().resolve_dim(dims.1)?;
    if d0 == d1 {
        return Err(FireError::InvalidArgument(format!(
            "matrix_norm: dims must be distinct, got ({}, {})",
            dims.0, dims.1
        )));
    }
    let real_dt = a.dtype().real_dtype();

    match ord {
        MatrixNormOrd::Fro => {
            // Exact smooth Frobenius norm via view_as_real: sqrt(sum(re^2 + im^2)).
            let rank = a.rank();
            let r = view_as_real(a)?;
            let out = r.vector_norm(2.0, &[d0 as isize, d1 as isize, rank as isize], keepdim)?;
            if keepdim {
                out.squeeze_dim(-1)
            } else {
                Ok(out)
            }
        }
        MatrixNormOrd::Nuc | MatrixNormOrd::Two | MatrixNormOrd::NegTwo => {
            let rank = a.rank();
            let mut perm = Vec::with_capacity(rank);
            for i in 0..rank {
                if i != d0 && i != d1 {
                    perm.push(i);
                }
            }
            perm.push(d0);
            perm.push(d1);

            let moved = a.permute(&perm)?;
            let k = moved.dims()[rank - 2].min(moved.dims()[rank - 1]);
            let reduced = if k == 0 {
                if ord == MatrixNormOrd::NegTwo {
                    return Err(FireError::InvalidArgument(
                        "matrix_norm: cannot compute -2 norm of an empty matrix".into(),
                    ));
                }
                let batch_dims = &moved.dims()[..rank - 2];
                Tensor::zeros(batch_dims, real_dt, a.device())?
            } else {
                let s = complex_svdvals(&moved)?;
                match ord {
                    MatrixNormOrd::Nuc => s.sum_dim(-1, false)?,
                    MatrixNormOrd::Two => s.narrow(-1, 0, 1)?.squeeze_dim(-1)?,
                    MatrixNormOrd::NegTwo => s.narrow(-1, k - 1, 1)?.squeeze_dim(-1)?,
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "matrix_norm: unexpected SVD norm order {other:?}"
                        )));
                    }
                }
            };

            if !keepdim {
                return Ok(reduced);
            }
            let mut inv_perm = vec![0usize; rank];
            for (out_pos, &src_axis) in perm.iter().enumerate() {
                inv_perm[src_axis] = out_pos;
            }
            reduced.unsqueeze(-1)?.unsqueeze(-1)?.permute(&inv_perm)
        }
        MatrixNormOrd::One | MatrixNormOrd::NegOne | MatrixNormOrd::Inf | MatrixNormOrd::NegInf => {
            let (sum_d, ext_d) = match ord {
                MatrixNormOrd::One | MatrixNormOrd::NegOne => (d0, d1),
                MatrixNormOrd::Inf | MatrixNormOrd::NegInf => (d1, d0),
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "matrix_norm: unexpected L1/Inf norm order {other:?}"
                    )));
                }
            };
            let l1 = a.abs()?.sum_dim(sum_d as isize, keepdim)?;
            let ext_adj = if !keepdim && sum_d < ext_d {
                ext_d - 1
            } else {
                ext_d
            };
            let is_max = matches!(ord, MatrixNormOrd::One | MatrixNormOrd::Inf);
            if l1.dims()[ext_adj] == 0 {
                if !is_max {
                    return Err(FireError::InvalidArgument(
                        "matrix_norm: cannot compute negative matrix norm over an empty dimension"
                            .into(),
                    ));
                }
                let mut out_dims = l1.dims().to_vec();
                if keepdim {
                    out_dims[ext_adj] = 1;
                } else {
                    out_dims.remove(ext_adj);
                }
                return Tensor::zeros(&out_dims, real_dt, a.device());
            }
            if is_max {
                l1.max_dim(ext_adj as isize, keepdim)
            } else {
                l1.min_dim(ext_adj as isize, keepdim).map(|(v, _)| v)
            }
        }
    }
}

pub(crate) fn complex_cond(a: &Tensor, p: Option<MatrixNormOrd>) -> FireResult<Tensor> {
    validate_complex_dtype("cond", a)?;
    if a.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "cond: expected tensor with at least 2 dimensions, got shape {}",
            a.shape()
        )));
    }
    let ord = p.unwrap_or(MatrixNormOrd::Two);
    let dims = a.dims();
    let m = dims[dims.len() - 2];
    let n = dims[dims.len() - 1];
    let batch_dims = &dims[..dims.len() - 2];
    let real_dt = a.dtype().real_dtype();

    if !matches!(ord, MatrixNormOrd::Two | MatrixNormOrd::NegTwo) && m != n {
        return Err(FireError::InvalidArgument(format!(
            "cond({ord:?}): expected square matrices (M == N), got shape {}",
            a.shape()
        )));
    }

    if a.numel() == 0 && a.device() != Device::Meta {
        return Tensor::zeros(batch_dims, real_dt, a.device());
    }

    match ord {
        MatrixNormOrd::Two | MatrixNormOrd::NegTwo => {
            let s = complex_svdvals(a)?;
            let k = m.min(n);
            if k == 0 {
                return Tensor::zeros(batch_dims, real_dt, a.device());
            }
            let s_max = s.narrow(-1, 0, 1)?.squeeze_dim(-1)?;
            let s_min = s.narrow(-1, k - 1, 1)?.squeeze_dim(-1)?;
            if ord == MatrixNormOrd::Two {
                s_max.div(&s_min)
            } else {
                s_min.div(&s_max)
            }
        }
        MatrixNormOrd::Nuc => {
            let s = complex_svdvals(a)?;
            let s_sum = s.sum_dim(-1, false)?;
            let inv_sum = s.reciprocal()?.sum_dim(-1, false)?;
            s_sum.mul(&inv_sum)
        }
        other => {
            if a.device() == Device::Meta {
                let norm_a = complex_matrix_norm(a, other, (-2, -1), false)?;
                let inv_a = complex_inv(a)?;
                let norm_inv = complex_matrix_norm(&inv_a, other, (-2, -1), false)?;
                return norm_a.mul(&norm_inv);
            }
            let inv_a = match complex_inv(a) {
                Ok(t) => t,
                Err(FireError::InvalidArgument(_)) => {
                    let (inv_t, _) = complex_inv_ex(a)?;
                    inv_t
                }
                Err(e) => return Err(e),
            };
            let norm_a = complex_matrix_norm(a, other, (-2, -1), false)?;
            let norm_inv = complex_matrix_norm(&inv_a, other, (-2, -1), false)?;
            let prod = norm_a.mul(&norm_inv)?;
            let a_has_nan = no_grad(|| {
                view_as_real(a)?
                    .isnan()?
                    .any_dim(-1, false)?
                    .any_dim(-1, false)?
                    .any_dim(-1, false)
            })?;
            let singular_nan = prod.isnan()?.logical_and(&a_has_nan.logical_not()?)?;
            let inf = scalar_const_f64_like(f64::INFINITY, &prod)?;
            Tensor::where_cond(&singular_nan, &inf, &prod)
        }
    }
}

pub(crate) fn complex_lstsq(a: &Tensor, b: &Tensor, rcond: Option<f64>) -> FireResult<LstsqResult> {
    validate_same_device("lstsq", a, b)?;
    validate_complex_dtype("lstsq", a)?;
    validate_same_dtype("lstsq", a, b)?;

    let (a_batch, m, n) = require_matrix_shape(a.shape(), "lstsq")?;
    if b.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "lstsq: B must have at least 1 dimension, got shape {}",
            b.shape()
        )));
    }
    let vec_rhs = is_vector_rhs(a.dims(), b.dims());
    let (b_batch, b_rows, b_cols) = if vec_rhs {
        let dims = b.dims();
        let r = dims.len();
        (&dims[..r - 1], dims[r - 1], 1usize)
    } else {
        require_matrix_shape(b.shape(), "lstsq")?
    };
    if b_rows != m {
        return Err(FireError::ShapeMismatch(format!(
            "lstsq: A has {m} rows, incompatible with B shape {}",
            b.shape()
        )));
    }

    let k = m.min(n);
    let real_dt = a.dtype().real_dtype();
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

    let (sol_buf, res_buf, rank_buf, sv_buf) =
        Tensor::with_two_views(a, b, |va, vb| run_complex_lstsq(va, vb, rcond))?;

    let rank = Tensor::from_storage_buffer(rank_buf, rank_shape, DType::I64);
    let full_res_shape = if vec_rhs {
        out_batch_shape.clone()
    } else {
        shape_with_tail(out_batch_shape.dims(), &[b_cols])?
    };
    let res_shape = if a.device() == Device::Meta {
        if m > n {
            full_res_shape
        } else {
            Shape::new(&[0])
        }
    } else if res_buf.byte_len() > 0 {
        full_res_shape
    } else if m > n && a_batch_shape.checked_numel()? > 0 && full_res_shape.checked_numel()? == 0 {
        let all_full_col_rank = rank.to_i64_vec()?.iter().all(|&r| r == n as i64);
        if all_full_col_rank {
            full_res_shape
        } else {
            Shape::new(&[0])
        }
    } else {
        Shape::new(&[0])
    };

    let raw_sol = Tensor::from_storage_buffer(sol_buf, sol_shape, a.dtype());
    let raw_res = Tensor::from_storage_buffer(res_buf, res_shape, real_dt);
    let raw_sv = Tensor::from_storage_buffer(sv_buf, sv_shape, real_dt);

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(LstsqResult {
            solution: raw_sol,
            residuals: raw_res,
            rank,
            singular_values: raw_sv,
        });
    }
    check_non_inference_outputs("lstsq", &[&raw_sol, &raw_res, &raw_sv])?;

    let shared = Arc::new(ComplexLstsqSharedState {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
            SavedTensor::save(&raw_sol)?,
        )),
        vec_rhs,
        rcond,
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let sol_out = raw_sol.attach_grad_fn(Arc::new(ComplexLstsqBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let res_out = raw_res.attach_grad_fn(Arc::new(ComplexLstsqBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let sv_out = raw_sv.attach_grad_fn(Arc::new(ComplexLstsqBackward {
        shared,
        group_id: gid,
        out_idx: 2,
        total_outs: 3,
    }));

    Ok(LstsqResult {
        solution: sol_out,
        residuals: res_out,
        rank,
        singular_values: sv_out,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Complex `matmul`, `eig`/`eigvals`, all complex `linalg`,
// Wirtinger & real finite-difference gradchecks, Meta device, error contracts)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::autograd::{grad, grad_ext, no_grad};
    use crate::ops::complex_fft::{complex, imag, real};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use crate::ops::linalg_complex::{adjoint, eig, eigvals};
    use crate::ops::linalg_full::{
        cholesky, cond, det, eigh, eigvalsh, inv, inv_ex, lstsq, lu, lu_factor, lu_solve,
        matrix_norm, pinv, qr, slogdet, solve, solve_triangular, svd, svdvals, MatrixNormOrd,
        QrMode,
    };
    use crate::tensor::Tensor;

    fn assert_c128_close(label: &str, got: &[(f64, f64)], expected: &[(f64, f64)], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&(gr, gi), &(er, ei))) in got.iter().zip(expected).enumerate() {
            let err = (gr - er).hypot(gi - ei);
            assert!(
                err <= tol,
                "{label}[{i}]: got ({gr:.10e}, {gi:.10e}), expected ({er:.10e}, {ei:.10e}), diff={err:.3e} > tol={tol:.3e}"
            );
        }
    }

    fn assert_f64_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            let err = (g - e).abs();
            assert!(
                err <= tol,
                "{label}[{i}]: got {g:.10e}, expected {e:.10e}, diff={err:.3e} > tol={tol:.3e}"
            );
        }
    }

    /// Finite-difference Wirtinger gradcheck for a scalar real loss `f(re, im) -> F64 scalar`
    /// where `z = complex(re, im)` is passed into the complex operation under test.
    fn complex_gradcheck<F>(
        label: &str,
        data: &[(f64, f64)],
        shape: &[usize],
        eps: f64,
        tol: f64,
        f: F,
    ) -> FireResult<()>
    where
        F: Fn(&Tensor) -> FireResult<Tensor>,
    {
        let re_vals: Vec<f64> = data.iter().map(|&(r, _)| r).collect();
        let im_vals: Vec<f64> = data.iter().map(|&(_, i)| i).collect();
        let re = Tensor::from_f64(&re_vals, shape, Device::Cpu)?.with_requires_grad(true);
        let im = Tensor::from_f64(&im_vals, shape, Device::Cpu)?.with_requires_grad(true);
        let z = complex(&re, &im)?;
        let loss = f(&z)?;
        let grads = grad(&[&loss], &[&re, &im], None, false, false)?;
        let ga_re = grads[0].as_ref().expect("re grad").to_f64_vec()?;
        let ga_im = grads[1].as_ref().expect("im grad").to_f64_vec()?;

        let eval = |r: &[f64], i: &[f64]| -> FireResult<f64> {
            no_grad(|| {
                let tr = Tensor::from_f64(r, shape, Device::Cpu)?;
                let ti = Tensor::from_f64(i, shape, Device::Cpu)?;
                let tz = complex(&tr, &ti)?;
                Ok(f(&tz)?.to_f64_vec()?[0])
            })
        };

        let mut work_r = re_vals.clone();
        let mut work_i = im_vals.clone();
        for idx in 0..data.len() {
            work_r[idx] = re_vals[idx] + eps;
            let lp = eval(&work_r, &work_i)?;
            work_r[idx] = re_vals[idx] - eps;
            let lm = eval(&work_r, &work_i)?;
            work_r[idx] = re_vals[idx];
            let num_r = (lp - lm) / (2.0 * eps);
            let diff_r = (ga_re[idx] - num_r).abs();
            assert!(
                diff_r <= tol + 1e-3 * num_r.abs(),
                "{label} re[{idx}]: analytic={:.10e}, numeric={num_r:.10e}, diff={diff_r:.3e}",
                ga_re[idx]
            );

            work_i[idx] = im_vals[idx] + eps;
            let lp = eval(&work_r, &work_i)?;
            work_i[idx] = im_vals[idx] - eps;
            let lm = eval(&work_r, &work_i)?;
            work_i[idx] = im_vals[idx];
            let num_i = (lp - lm) / (2.0 * eps);
            let diff_i = (ga_im[idx] - num_i).abs();
            assert!(
                diff_i <= tol + 1e-3 * num_i.abs(),
                "{label} im[{idx}]: analytic={:.10e}, numeric={num_i:.10e}, diff={diff_i:.3e}",
                ga_im[idx]
            );
        }
        Ok(())
    }

    fn weighted_complex_loss(t: &Tensor) -> FireResult<Tensor> {
        let n = t.numel();
        let wr: Vec<f64> = (0..n)
            .map(|k| ((k as f64 + 1.0) * 0.61 + 0.3).sin())
            .collect();
        let wi: Vec<f64> = (0..n)
            .map(|k| ((k as f64 + 1.0) * 0.87 - 0.2).cos())
            .collect();
        let w = Tensor::from_c128(
            &wr.into_iter().zip(wi).collect::<Vec<_>>(),
            t.dims(),
            t.device(),
        )?;
        real(&t.mul(&w)?)?.sum_dims(&[], false)
    }

    #[test]
    fn complex_matmul_forward_and_wirtinger_gradcheck_all_ranks() -> FireResult<()> {
        // 1. (1D, 1D) dot
        let a1 = [(1.0, 2.0), (-0.5, 0.7), (0.3, -1.1)];
        let b1 = [(0.4, -0.8), (1.2, 0.3), (-0.6, 0.5)];
        let tb1 = Tensor::from_c128(&b1, &[3], Device::Cpu)?;
        complex_gradcheck("matmul_1d_1d", &a1, &[3], 1e-6, 1e-5, |a| {
            weighted_complex_loss(&a.matmul(&tb1)?)
        })?;

        // 2. (1D, 2D) and (2D, 1D)
        let m23 = [
            (0.5, -0.2),
            (1.1, 0.4),
            (-0.3, 0.8),
            (0.9, 0.1),
            (-0.6, -0.5),
            (0.2, 0.7),
        ];
        let tm23 = Tensor::from_c128(&m23, &[2, 3], Device::Cpu)?;
        let tm32 = Tensor::from_c128(&m23, &[3, 2], Device::Cpu)?;
        complex_gradcheck("matmul_1d_2d_a", &a1, &[3], 1e-6, 1e-5, |a| {
            weighted_complex_loss(&a.matmul(&tm32)?)
        })?;
        complex_gradcheck("matmul_1d_2d_b", &m23, &[3, 2], 1e-6, 1e-5, |b| {
            let ta = Tensor::from_c128(&a1, &[3], Device::Cpu)?;
            weighted_complex_loss(&ta.matmul(b)?)
        })?;
        complex_gradcheck("matmul_2d_1d_a", &m23, &[2, 3], 1e-6, 1e-5, |a| {
            weighted_complex_loss(&a.matmul(&tb1)?)
        })?;
        complex_gradcheck("matmul_2d_1d_b", &b1, &[3], 1e-6, 1e-5, |b| {
            weighted_complex_loss(&tm23.matmul(b)?)
        })?;

        // 3. Batched broadcasting [2, 1, 2, 3] @ [1, 2, 3, 2] -> [2, 2, 2, 2]
        let a_b: Vec<(f64, f64)> = (0..12)
            .map(|i| ((i as f64) * 0.3 - 1.0, ((i as f64) * 0.5).cos()))
            .collect();
        let b_b: Vec<(f64, f64)> = (0..12)
            .map(|i| (((i as f64) * 0.7).sin(), (i as f64) * 0.2 - 0.8))
            .collect();
        let tb_b = Tensor::from_c128(&b_b, &[1, 2, 3, 2], Device::Cpu)?;
        let ta_b = Tensor::from_c128(&a_b, &[2, 1, 2, 3], Device::Cpu)?;
        complex_gradcheck("matmul_batched_a", &a_b, &[2, 1, 2, 3], 1e-6, 1e-5, |a| {
            weighted_complex_loss(&a.matmul(&tb_b)?)
        })?;
        complex_gradcheck("matmul_batched_b", &b_b, &[1, 2, 3, 2], 1e-6, 1e-5, |b| {
            weighted_complex_loss(&ta_b.matmul(b)?)
        })?;

        // 4. Complex64 forward check + dtype mismatch rejection
        let c64_a = Tensor::from_c64(&[(1.0, 2.0), (3.0, -1.0)], &[1, 2], Device::Cpu)?;
        let c64_b = Tensor::from_c64(&[(2.0, 1.0), (-1.0, 4.0)], &[2, 1], Device::Cpu)?;
        let prod = c64_a.matmul(&c64_b)?;
        assert_eq!(prod.dtype(), DType::Complex64);
        // (1+2i)(2+i) + (3-i)(-1+4i) = (0+5i) + (1+13i) = 1 + 18i
        assert_c128_close("c64 matmul", &prod.to_c128_vec()?, &[(1.0, 18.0)], 1e-5);

        let f32_b = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
        assert!(matches!(
            c64_a.matmul(&f32_b),
            Err(FireError::DTypeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn eig_and_eigvals_real_and_complex_forward_and_gradcheck() -> FireResult<()> {
        // 1. Real 2x2 rotation/shear matrix with complex conjugate eigenvalues:
        // [[1, -2], [3, 1]] => eigenvalues 1 +- i*sqrt(6)
        let rot_data = [1.0f64, -2.0, 3.0, 1.0];
        let a_real = Tensor::from_f64(&rot_data, &[2, 2], Device::Cpu)?;
        let (w, v) = eig(&a_real)?;
        assert_eq!(w.dtype(), DType::Complex128);
        assert_eq!(v.dtype(), DType::Complex128);
        assert_eq!(w.dims(), &[2]);
        assert_eq!(v.dims(), &[2, 2]);
        // Verify A @ V == V @ diag(W)
        let a_c = complex(&a_real, &Tensor::zeros_like(&a_real)?)?;
        let lhs = a_c.matmul(&v)?;
        let rhs = v.mul(&w.unsqueeze(-2)?)?;
        assert_c128_close(
            "eig real AV == VW",
            &lhs.to_c128_vec()?,
            &rhs.to_c128_vec()?,
            1e-11,
        );

        let w_only = eigvals(&a_real)?;
        assert_eq!(w_only.dtype(), DType::Complex128);
        assert_c128_close(
            "eigvals matches eig",
            &w_only.to_c128_vec()?,
            &w.to_c128_vec()?,
            1e-11,
        );

        // F32 -> Complex64 check
        let a_f32 = Tensor::from_f32(&[1.0, -2.0, 3.0, 1.0], &[2, 2], Device::Cpu)?;
        let (wf, vf) = a_f32.eig()?;
        assert_eq!(wf.dtype(), DType::Complex64);
        assert_eq!(vf.dtype(), DType::Complex64);

        // 2. Real F64 gradcheck on eigvals & eig (gauge-invariant losses)
        let a_rc = Tensor::from_f64(
            &[2.3, -1.1, 0.5, 0.8, 1.4, -0.9, -0.4, 1.2, -0.7],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let ev = eigvals(&xs[0])?;
                let r = real(&ev)?;
                let im = imag(&ev)?;
                r.square()?.add(&im.square()?)?.sum_dims(&[], false)
            },
            &[&a_rc],
            GradcheckConfig {
                eps: 1e-6,
                atol: 1e-5,
                rtol: 1e-3,
            },
        )?;
        gradcheck(
            |xs| {
                let (ew, ev) = eig(&xs[0])?;
                // Gauge-invariant loss depending on BOTH eigenvalues and eigenvectors:
                // sum_j |w_j|^2 + sum_{i,j} |v_{ij}|^4  (phase-invariant per eigenvector column!)
                let w_term = ew.abs()?.square()?.sum_dims(&[], false)?;
                let v_abs2 = ev.abs()?.square()?;
                let v_term = v_abs2.square()?.sum_dims(&[], false)?;
                w_term.add(&v_term)
            },
            &[&a_rc],
            GradcheckConfig {
                eps: 1e-6,
                atol: 1e-4,
                rtol: 1e-3,
            },
        )?;

        // 3. Complex128 eig & eigvals forward + Wirtinger gradcheck (distinct eigenvalues)
        let c_mat = [
            (2.1, 0.4),
            (-0.6, 0.8),
            (0.3, -0.5),
            (0.5, -0.3),
            (-1.2, 0.9),
            (0.7, 0.2),
            (-0.4, 0.6),
            (0.2, -0.7),
            (0.8, -1.3),
        ];
        let tc = Tensor::from_c128(&c_mat, &[3, 3], Device::Cpu)?;
        let (cw, cv) = eig(&tc)?;
        let lhs_c = tc.matmul(&cv)?;
        let rhs_c = cv.mul(&cw.unsqueeze(-2)?)?;
        assert_c128_close(
            "eig complex AV == VW",
            &lhs_c.to_c128_vec()?,
            &rhs_c.to_c128_vec()?,
            1e-11,
        );

        complex_gradcheck("eigvals_c128", &c_mat, &[3, 3], 1e-6, 1e-4, |a| {
            let ew = eigvals(a)?;
            let r = real(&ew)?;
            let im = imag(&ew)?;
            // Symmetric smooth real function of eigenvalues (invariant to ordering)
            r.square()?
                .mul(&r)?
                .add(&im.square()?)?
                .sum_dims(&[], false)
        })?;
        complex_gradcheck("eig_c128_wv", &c_mat, &[3, 3], 1e-6, 1e-4, |a| {
            let (ew, ev) = eig(a)?;
            let w_term = ew.abs()?.square()?.sum_dims(&[], false)?;
            let v_abs2 = ev.abs()?.square()?;
            let v_term = v_abs2.square()?.sum_dims(&[], false)?;
            w_term.add(&v_term)
        })?;

        // 4. Non-square & rank < 2 ShapeMismatch error & Meta device
        let non_sq = Tensor::from_c64(&[(1.0, 0.0); 6], &[2, 3], Device::Cpu)?;
        assert!(matches!(eig(&non_sq), Err(FireError::ShapeMismatch(_))));
        assert!(matches!(eigvals(&non_sq), Err(FireError::ShapeMismatch(_))));
        let vec_1d = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;
        assert!(matches!(eig(&vec_1d), Err(FireError::ShapeMismatch(_))));
        assert!(matches!(eigvals(&vec_1d), Err(FireError::ShapeMismatch(_))));
        let meta_a = Tensor::zeros(&[2, 3, 3], DType::F32, Device::Meta)?;
        let (mw, mv) = eig(&meta_a)?;
        assert_eq!(mw.device(), Device::Meta);
        assert_eq!(mw.dtype(), DType::Complex64);
        assert_eq!(mw.dims(), &[2, 3]);
        assert_eq!(mv.dims(), &[2, 3, 3]);
        Ok(())
    }

    #[test]
    fn complex_linalg_full_suite_forward_dtypes_and_gradchecks() -> FireResult<()> {
        // Non-singular 3x3 complex matrix
        let a_data = [
            (2.2, 0.5),
            (-0.4, 0.7),
            (0.3, -0.2),
            (0.6, -0.3),
            (1.9, -0.8),
            (-0.5, 0.4),
            (-0.2, 0.6),
            (0.4, 0.3),
            (2.5, 0.9),
        ];
        let b_data = [
            (1.0, -0.5),
            (0.3, 0.8),
            (-0.7, 0.4),
            (0.9, 0.2),
            (0.5, -1.1),
            (-0.2, 0.6),
        ];
        let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?;
        let b = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;

        // --- 1. Cholesky (Hermitian PD: H = A^H @ A + 0.5 I) ---
        let h_t = no_grad(|| -> FireResult<Tensor> {
            let eye = Tensor::from_c128(
                &[
                    (0.5, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.5, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.5, 0.0),
                ],
                &[3, 3],
                Device::Cpu,
            )?;
            adjoint(&a)?.matmul(&a)?.add(&eye)
        })?;
        let l_chol = cholesky(&h_t, false)?;
        let u_chol = cholesky(&h_t, true)?;
        assert_eq!(l_chol.dtype(), DType::Complex128);
        assert_c128_close(
            "cholesky L L^H == H",
            &l_chol.matmul(&adjoint(&l_chol)?)?.to_c128_vec()?,
            &h_t.to_c128_vec()?,
            1e-11,
        );
        assert_c128_close(
            "cholesky U^H U == H",
            &adjoint(&u_chol)?.matmul(&u_chol)?.to_c128_vec()?,
            &h_t.to_c128_vec()?,
            1e-11,
        );
        // Cholesky Wirtinger gradcheck on Hermitian input built via 0.5*(Z + Z^H) + 4*I
        for upper in [false, true] {
            complex_gradcheck("cholesky", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
                let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
                let eye4 = Tensor::from_c128(
                    &[
                        (4.0, 0.0),
                        (0.0, 0.0),
                        (0.0, 0.0),
                        (0.0, 0.0),
                        (4.0, 0.0),
                        (0.0, 0.0),
                        (0.0, 0.0),
                        (0.0, 0.0),
                        (4.0, 0.0),
                    ],
                    &[3, 3],
                    Device::Cpu,
                )?;
                let herm = z.add(&adjoint(z)?)?.mul(&half)?.add(&eye4)?;
                let fac = cholesky(&herm, upper)?;
                weighted_complex_loss(&fac)
            })?;
        }

        // --- 2. LU, lu_factor, lu_solve ---
        let (p, l, u) = lu(&a)?;
        assert_eq!(p.dtype(), DType::Complex128);
        assert_c128_close(
            "lu PLU == A",
            &p.matmul(&l)?.matmul(&u)?.to_c128_vec()?,
            &a.to_c128_vec()?,
            1e-11,
        );
        let (lu_fac, piv) = lu_factor(&a)?;
        assert_eq!(piv.dtype(), DType::I32);
        let x_lus = lu_solve(&lu_fac, &piv, &b, true, false)?;
        assert_c128_close(
            "lu_solve A X == B",
            &a.matmul(&x_lus)?.to_c128_vec()?,
            &b.to_c128_vec()?,
            1e-11,
        );
        complex_gradcheck("lu", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let (_, l_t, u_t) = lu(z)?;
            weighted_complex_loss(&l_t)?.add(&weighted_complex_loss(&u_t)?)
        })?;
        complex_gradcheck("lu_factor", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let (lf, _) = lu_factor(z)?;
            weighted_complex_loss(&lf)
        })?;
        complex_gradcheck("lu_solve_b", &b_data, &[3, 2], 1e-6, 1e-4, |zb| {
            let x = lu_solve(&lu_fac, &piv, zb, true, true)?;
            weighted_complex_loss(&x)
        })?;
        complex_gradcheck("lu_solve_lu", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
            let (lf, pv) = lu_factor(za)?;
            let x = lu_solve(&lf, &pv, &b, true, false)?;
            weighted_complex_loss(&x)
        })?;

        // --- 3. solve & solve_triangular ---
        let x_sol = solve(&a, &b)?;
        assert_c128_close(
            "solve A X == B",
            &a.matmul(&x_sol)?.to_c128_vec()?,
            &b.to_c128_vec()?,
            1e-11,
        );
        complex_gradcheck("solve_a", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
            weighted_complex_loss(&solve(za, &b)?)
        })?;
        complex_gradcheck("solve_b", &b_data, &[3, 2], 1e-6, 1e-4, |zb| {
            weighted_complex_loss(&solve(&a, zb)?)
        })?;
        complex_gradcheck("solve_tri_upper", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
            weighted_complex_loss(&solve_triangular(za, &b, true, true, false)?)
        })?;
        complex_gradcheck(
            "solve_tri_lower_right",
            &a_data,
            &[3, 3],
            1e-6,
            1e-4,
            |za| {
                let bt = adjoint(&b)?;
                weighted_complex_loss(&solve_triangular(za, &bt, false, false, true)?)
            },
        )?;

        // --- 4. inv & inv_ex ---
        let a_inv = inv(&a)?;
        let (a_inv_ex, info) = inv_ex(&a)?;
        assert_eq!(info.dtype(), DType::I32);
        assert_eq!(info.to_i32_vec()?, vec![0]);
        assert_c128_close(
            "inv_ex == inv",
            &a_inv_ex.to_c128_vec()?,
            &a_inv.to_c128_vec()?,
            1e-12,
        );
        complex_gradcheck("inv", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
            weighted_complex_loss(&inv(za)?)
        })?;
        complex_gradcheck("inv_ex", &a_data, &[3, 3], 1e-6, 1e-4, |za| {
            weighted_complex_loss(&inv_ex(za)?.0)
        })?;

        // --- 5. pinv (tall 3x2 and wide 2x3) ---
        let tall = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;
        let ptall = pinv(&tall, None, None, None)?;
        assert_eq!(ptall.dims(), &[2, 3]);
        assert_c128_close(
            "pinv A A^+ A == A",
            &tall.matmul(&ptall)?.matmul(&tall)?.to_c128_vec()?,
            &tall.to_c128_vec()?,
            1e-11,
        );
        complex_gradcheck("pinv_tall", &b_data, &[3, 2], 1e-6, 1e-4, |z| {
            weighted_complex_loss(&pinv(z, None, None, None)?)
        })?;
        complex_gradcheck("pinv_wide", &b_data, &[2, 3], 1e-6, 1e-4, |z| {
            weighted_complex_loss(&pinv(z, None, None, None)?)
        })?;

        // --- 6. qr (square, tall, wide) ---
        let (q, r) = qr(&a, QrMode::Reduced)?;
        assert_c128_close(
            "qr Q R == A",
            &q.matmul(&r)?.to_c128_vec()?,
            &a.to_c128_vec()?,
            1e-11,
        );
        // Gauge-invariant loss on QR: sum(|Q|^4) + sum(|R|^2)
        complex_gradcheck("qr_square", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let (qt, rt) = qr(z, QrMode::Reduced)?;
            let q_term = qt.abs()?.square()?.square()?.sum_dims(&[], false)?;
            let r_term = rt.abs()?.square()?.sum_dims(&[], false)?;
            q_term.add(&r_term)
        })?;
        complex_gradcheck("qr_wide", &b_data, &[2, 3], 1e-6, 1e-4, |z| {
            let (qt, rt) = qr(z, QrMode::Reduced)?;
            let q_term = qt.abs()?.square()?.square()?.sum_dims(&[], false)?;
            let r_term = rt.abs()?.square()?.sum_dims(&[], false)?;
            q_term.add(&r_term)
        })?;

        // --- 7. svd & svdvals (REAL F64 singular values + complex phase-coupled U @ Vh gradcheck!) ---
        let (u_s, s_s, vh_s) = svd(&a, false)?;
        assert_eq!(u_s.dtype(), DType::Complex128);
        assert_eq!(s_s.dtype(), DType::F64);
        assert_eq!(vh_s.dtype(), DType::Complex128);
        let sv_only = svdvals(&a)?;
        assert_eq!(sv_only.dtype(), DType::F64);
        assert_f64_close(
            "svdvals == svd.s",
            &sv_only.to_f64_vec()?,
            &s_s.to_f64_vec()?,
            1e-11,
        );
        // U @ Vh is phase-gauge-invariant AND exercises the complex diagonal j_term!
        complex_gradcheck("svd_uvh_phase", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let (ut, st, vht) = svd(z, false)?;
            let polar_factor = ut.matmul(&vht)?;
            let s_term = st.square()?.sum_dims(&[], false)?;
            weighted_complex_loss(&polar_factor)?.add(&s_term)
        })?;
        complex_gradcheck("svd_tall", &b_data, &[3, 2], 1e-6, 1e-4, |z| {
            let (ut, st, vht) = svd(z, false)?;
            weighted_complex_loss(&ut.matmul(&vht)?)?.add(&st.sum_dims(&[], false)?)
        })?;
        complex_gradcheck("svdvals", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let st = svdvals(z)?;
            st.square()?.sum_dims(&[], false)
        })?;

        // --- 8. eigh & eigvalsh (REAL F64 eigenvalues) ---
        let (ew_h, ev_h) = eigh(&h_t, 'L')?;
        assert_eq!(ew_h.dtype(), DType::F64);
        assert_eq!(ev_h.dtype(), DType::Complex128);
        let ewh_only = eigvalsh(&h_t, 'U')?;
        assert_eq!(ewh_only.dtype(), DType::F64);
        assert_f64_close(
            "eigvalsh == eigh.w",
            &ewh_only.to_f64_vec()?,
            &ew_h.to_f64_vec()?,
            1e-11,
        );
        complex_gradcheck("eigh", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
            let herm = z.add(&adjoint(z)?)?.mul(&half)?;
            let (w_t, v_t) = eigh(&herm, 'L')?;
            let w_term = w_t.square()?.sum_dims(&[], false)?;
            let v_term = v_t.abs()?.square()?.square()?.sum_dims(&[], false)?;
            w_term.add(&v_term)
        })?;
        complex_gradcheck("eigvalsh", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
            let herm = z.add(&adjoint(z)?)?.mul(&half)?;
            eigvalsh(&herm, 'U')?.square()?.sum_dims(&[], false)
        })?;

        // --- 9. det & slogdet (sign Complex + logabsdet REAL F64) ---
        let d_val = det(&a)?;
        let (sgn, logabs) = slogdet(&a)?;
        assert_eq!(d_val.dtype(), DType::Complex128);
        assert_eq!(sgn.dtype(), DType::Complex128);
        assert_eq!(logabs.dtype(), DType::F64);
        let recon_det = sgn.mul(&logabs.exp()?)?;
        assert_c128_close(
            "slogdet recon == det",
            &recon_det.to_c128_vec()?,
            &d_val.to_c128_vec()?,
            1e-11,
        );
        complex_gradcheck("det", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            weighted_complex_loss(&det(z)?)
        })?;
        complex_gradcheck("slogdet_both", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            let (s_t, l_t) = slogdet(z)?;
            weighted_complex_loss(&s_t)?.add(&l_t)
        })?;

        // --- 10. matrix_norm & cond (ALL return REAL F32/F64) ---
        for ord in [
            MatrixNormOrd::Fro,
            MatrixNormOrd::Nuc,
            MatrixNormOrd::One,
            MatrixNormOrd::NegOne,
            MatrixNormOrd::Two,
            MatrixNormOrd::NegTwo,
            MatrixNormOrd::Inf,
            MatrixNormOrd::NegInf,
        ] {
            let nrm = matrix_norm(&a, ord, (-2, -1), false)?;
            assert_eq!(
                nrm.dtype(),
                DType::F64,
                "matrix_norm({ord:?}) must be real F64"
            );
        }
        complex_gradcheck("matrix_norm_fro", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            matrix_norm(z, MatrixNormOrd::Fro, (-2, -1), false)
        })?;
        complex_gradcheck("matrix_norm_nuc", &a_data, &[3, 3], 1e-6, 1e-4, |z| {
            matrix_norm(z, MatrixNormOrd::Nuc, (-2, -1), false)
        })?;
        let c2 = cond(&a, None)?;
        let cfro = cond(&a, Some(MatrixNormOrd::Fro))?;
        assert_eq!(c2.dtype(), DType::F64);
        assert_eq!(cfro.dtype(), DType::F64);
        complex_gradcheck("cond_two", &a_data, &[3, 3], 1e-6, 1e-4, |z| cond(z, None))?;

        // --- 11. lstsq (solution Complex, residuals REAL, rank I64, singular_values REAL) ---
        let over_a = Tensor::from_c128(&b_data, &[3, 2], Device::Cpu)?;
        let over_b = Tensor::from_c128(&[(1.0, 0.2), (-0.5, 0.7), (0.3, -0.4)], &[3], Device::Cpu)?;
        let ls = lstsq(&over_a, &over_b, None)?;
        assert_eq!(ls.solution.dtype(), DType::Complex128);
        assert_eq!(ls.residuals.dtype(), DType::F64);
        assert_eq!(ls.rank.dtype(), DType::I64);
        assert_eq!(ls.singular_values.dtype(), DType::F64);
        assert_eq!(ls.rank.to_i64_vec()?, vec![2]);
        complex_gradcheck("lstsq_a", &b_data, &[3, 2], 1e-6, 1e-4, |za| {
            let res = lstsq(za, &over_b, None)?;
            weighted_complex_loss(&res.solution)?
                .add(&res.residuals.sum_dims(&[], false)?)?
                .add(&res.singular_values.sum_dims(&[], false)?)
        })?;
        complex_gradcheck(
            "lstsq_b",
            &[(1.0, 0.2), (-0.5, 0.7), (0.3, -0.4)],
            &[3],
            1e-6,
            1e-4,
            |zb| {
                let res = lstsq(&over_a, zb, None)?;
                weighted_complex_loss(&res.solution)?.add(&res.residuals.sum_dims(&[], false)?)
            },
        )?;

        // --- 12. Complex64 return dtypes sanity ---
        let a64 = Tensor::from_c64(
            &[(2.0, 0.0), (0.5, 0.5), (0.5, -0.5), (3.0, 0.0)],
            &[2, 2],
            Device::Cpu,
        )?;
        assert_eq!(svdvals(&a64)?.dtype(), DType::F32);
        assert_eq!(eigvalsh(&a64, 'L')?.dtype(), DType::F32);
        assert_eq!(eigh(&a64, 'L')?.0.dtype(), DType::F32);
        assert_eq!(eigh(&a64, 'L')?.1.dtype(), DType::Complex64);
        assert_eq!(slogdet(&a64)?.0.dtype(), DType::Complex64);
        assert_eq!(slogdet(&a64)?.1.dtype(), DType::F32);
        assert_eq!(
            matrix_norm(&a64, MatrixNormOrd::Two, (-2, -1), false)?.dtype(),
            DType::F32
        );
        assert_eq!(cond(&a64, None)?.dtype(), DType::F32);

        // --- 13. Singular complex det adjugate backward, singular inv_ex/slogdet/cond, batched & Meta ---
        // Rank-1 singular 2x2 complex matrix: [[1+i, 2+2i], [2-i, 4-2i]] (col 1 = 2 * col 0)
        let sing_data = [(1.0, 1.0), (2.0, 2.0), (2.0, -1.0), (4.0, -2.0)];
        let sing = Tensor::from_c128(&sing_data, &[2, 2], Device::Cpu)?;
        let (_, sing_info) = inv_ex(&sing)?;
        assert!(
            sing_info.to_i32_vec()?[0] > 0,
            "singular inv_ex must report info > 0"
        );
        let (s_sgn, s_log) = slogdet(&sing)?;
        assert_c128_close(
            "singular slogdet sign",
            &s_sgn.to_c128_vec()?,
            &[(0.0, 0.0)],
            1e-12,
        );
        assert_eq!(s_log.to_f64_vec()?[0], f64::NEG_INFINITY);
        assert!(cond(&sing, Some(MatrixNormOrd::Fro))?.to_f64_vec()?[0].is_infinite());
        complex_gradcheck(
            "det_singular_adjugate",
            &sing_data,
            &[2, 2],
            1e-6,
            1e-4,
            |z| weighted_complex_loss(&det(z)?),
        )?;

        // Batched [2, 2, 2] complex ops + Meta shape/dtype inference
        let bat = Tensor::from_c64(
            &[
                (2.0, 0.5),
                (-0.3, 0.4),
                (0.2, -0.5),
                (1.8, 0.2),
                (1.5, -0.3),
                (0.4, 0.1),
                (-0.2, 0.6),
                (2.2, -0.4),
            ],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        let (bw, bv) = eig(&bat)?;
        assert_eq!(bw.dims(), &[2, 2]);
        assert_eq!(bv.dims(), &[2, 2, 2]);
        let (bu, bs, bvh) = svd(&bat, false)?;
        assert_eq!(bu.dims(), &[2, 2, 2]);
        assert_eq!(bs.dims(), &[2, 2]);
        assert_eq!(bs.dtype(), DType::F32);
        assert_eq!(bvh.dims(), &[2, 2, 2]);

        let ma = Tensor::zeros(&[2, 3, 3], DType::Complex64, Device::Meta)?;
        let mb = Tensor::zeros(&[2, 3, 2], DType::Complex64, Device::Meta)?;
        assert_eq!(cholesky(&ma, false)?.dtype(), DType::Complex64);
        assert_eq!(lu_factor(&ma)?.1.dtype(), DType::I32);
        assert_eq!(lu(&ma)?.0.dims(), &[2, 3, 3]);
        assert_eq!(solve(&ma, &mb)?.dims(), &[2, 3, 2]);
        assert_eq!(
            solve_triangular(&ma, &mb, true, true, false)?.dims(),
            &[2, 3, 2]
        );
        assert_eq!(inv(&ma)?.dtype(), DType::Complex64);
        assert_eq!(inv_ex(&ma)?.1.dims(), &[2]);
        assert_eq!(pinv(&ma, None, None, None)?.dtype(), DType::Complex64);
        assert_eq!(qr(&ma, QrMode::Reduced)?.0.dims(), &[2, 3, 3]);
        assert_eq!(svd(&ma, false)?.1.dtype(), DType::F32);
        assert_eq!(eigh(&ma, 'L')?.0.dtype(), DType::F32);
        assert_eq!(det(&ma)?.dims(), &[2]);
        assert_eq!(slogdet(&ma)?.1.dtype(), DType::F32);
        assert_eq!(
            matrix_norm(&ma, MatrixNormOrd::Fro, (-2, -1), false)?.dtype(),
            DType::F32
        );
        assert_eq!(cond(&ma, None)?.dtype(), DType::F32);
        let mls = lstsq(&ma, &mb, None)?;
        assert_eq!(mls.solution.dtype(), DType::Complex64);
        assert_eq!(mls.residuals.dtype(), DType::F32);
        assert_eq!(mls.rank.dtype(), DType::I64);
        assert_eq!(mls.singular_values.dtype(), DType::F32);
        Ok(())
    }

    #[test]
    fn complex_qr_non_phase_invariant_gradcheck_square_tall_wide() -> FireResult<()> {
        // Explicit Complex128/F64 finite-difference gradcheck for non-phase-invariant losses
        // on Q, R, and (Q + R) across square (3x3), tall (4x3), and wide (3x4) matrices,
        // verifying the exact PyTorch/LAPACK real-diagonal-R gauge in ComplexQrBackward.
        let sq_3x3 = [
            (2.2, 0.5),
            (-0.4, 0.7),
            (0.3, -0.2),
            (0.6, -0.3),
            (1.9, -0.8),
            (-0.5, 0.4),
            (-0.2, 0.6),
            (0.4, 0.3),
            (2.5, 0.9),
        ];
        let tall_4x3 = [
            (1.4, -0.6),
            (0.3, 0.8),
            (-0.7, 0.2),
            (0.5, 0.9),
            (-1.2, 0.4),
            (0.8, -0.3),
            (-0.4, -0.7),
            (1.6, -0.5),
            (0.2, 1.1),
            (0.9, -0.2),
            (-0.6, 0.7),
            (1.3, 0.5),
        ];
        let wide_3x4 = [
            (1.7, 0.4),
            (-0.5, 0.9),
            (0.6, -0.3),
            (-0.2, 0.8),
            (0.4, -1.1),
            (1.8, 0.3),
            (-0.7, 0.5),
            (0.9, -0.6),
            (-0.3, 0.7),
            (0.5, -0.4),
            (1.5, 0.9),
            (-0.8, 0.2),
        ];

        type QrCase<'a> = (&'a str, &'a [(f64, f64)], &'a [usize]);
        let cases: &[QrCase<'_>] = &[
            ("square_3x3", &sq_3x3, &[3, 3]),
            ("tall_4x3", &tall_4x3, &[4, 3]),
            ("wide_3x4", &wide_3x4, &[3, 4]),
        ];

        for &(name, data, shape) in cases {
            // Verify forward real-nonnegative diagonal gauge on R.
            let t = Tensor::from_c128(data, shape, Device::Cpu)?;
            let (qf, rf) = qr(&t, QrMode::Reduced)?;
            assert_c128_close(
                &format!("qr_{name}_recon"),
                &qf.matmul(&rf)?.to_c128_vec()?,
                data,
                1e-11,
            );
            let r_diag = rf.diagonal(0, -2, -1)?.to_c128_vec()?;
            for (i, &(re, im)) in r_diag.iter().enumerate() {
                assert!(
                    re >= 0.0 && im.abs() <= 1e-12,
                    "qr_{name} R[{i},{i}] must be real >= 0, got ({re}, {im})"
                );
            }

            // Non-phase-invariant loss on R alone.
            complex_gradcheck(&format!("qr_{name}_r_only"), data, shape, 1e-6, 1e-4, |z| {
                let (_, rt) = qr(z, QrMode::Reduced)?;
                weighted_complex_loss(&rt)
            })?;
            // Non-phase-invariant loss on Q alone.
            complex_gradcheck(&format!("qr_{name}_q_only"), data, shape, 1e-6, 1e-4, |z| {
                let (qt, _) = qr(z, QrMode::Reduced)?;
                weighted_complex_loss(&qt)
            })?;
            // Non-phase-invariant combined loss on Q and R simultaneously.
            complex_gradcheck(
                &format!("qr_{name}_q_and_r"),
                data,
                shape,
                1e-6,
                1e-4,
                |z| {
                    let (qt, rt) = qr(z, QrMode::Reduced)?;
                    weighted_complex_loss(&qt)?.add(&weighted_complex_loss(&rt)?)
                },
            )?;
        }
        Ok(())
    }

    #[test]
    fn complex_inv_ex_create_graph_with_singular_batch_slice() -> FireResult<()> {
        // Slice 0: well-conditioned invertible 2x2 complex matrix.
        // Slice 1: rank-1 singular 2x2 complex matrix (col 1 = 2 * col 0).
        let vals = [
            (2.0, 0.5),
            (-0.4, 0.7),
            (0.3, -0.6),
            (1.8, -0.3),
            (1.0, 1.0),
            (2.0, 2.0),
            (2.0, -1.0),
            (4.0, -2.0),
        ];
        let re_vals: Vec<f64> = vals.iter().map(|&(r, _)| r).collect();
        let im_vals: Vec<f64> = vals.iter().map(|&(_, i)| i).collect();
        let re = Tensor::from_f64(&re_vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let im = Tensor::from_f64(&im_vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let a = complex(&re, &im)?;
        let (ainv, info) = inv_ex(&a)?;
        assert_eq!(info.to_i32_vec()?[0], 0);
        assert!(info.to_i32_vec()?[1] > 0);

        // First-order grad with create_graph=true must NOT error on singular slice 1.
        // Extract slice 0 after real/imag projection so NarrowBackward operates on F64.
        let wr = Tensor::from_f64(&[0.6, -0.3, 0.8, 0.4], &[1, 2, 2], Device::Cpu)?;
        let wi = Tensor::from_f64(&[-0.5, 0.9, -0.2, 0.7], &[1, 2, 2], Device::Cpu)?;
        let loss = real(&ainv)?
            .narrow(0, 0, 1)?
            .mul(&wr)?
            .add(&imag(&ainv)?.narrow(0, 0, 1)?.mul(&wi)?)?
            .sum_dims(&[], false)?;
        let g1 = grad_ext(&[loss], &[re.clone(), im.clone()], None, false, true, false)?;
        let g1_re = g1[0].as_ref().expect("g1_re");
        let g1_im = g1[1].as_ref().expect("g1_im");
        assert!(g1_re.requires_grad());
        assert!(g1_im.requires_grad());

        // Second-order derivative wrt slice 0 must succeed and match finite differences.
        let w = Tensor::from_f64(&[0.7, -0.4, 0.3, 1.1], &[1, 2, 2], Device::Cpu)?;
        let h_loss = g1_re
            .narrow(0, 0, 1)?
            .mul(&w)?
            .sum_dims(&[], false)?
            .add(&g1_im.narrow(0, 0, 1)?.mul(&w)?.sum_dims(&[], false)?)?;
        let g2 = grad_ext(&[h_loss], &[re, im], None, false, false, false)?;
        let g2_re_slice0 = g2[0]
            .as_ref()
            .expect("g2_re")
            .narrow(0, 0, 1)?
            .to_f64_vec()?;
        let g2_im_slice0 = g2[1]
            .as_ref()
            .expect("g2_im")
            .narrow(0, 0, 1)?
            .to_f64_vec()?;

        let eval_g1_proj = |rv: &[f64], iv: &[f64]| -> FireResult<f64> {
            let tr = Tensor::from_f64(rv, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
            let ti = Tensor::from_f64(iv, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
            let tz = complex(&tr, &ti)?;
            let (ti_inv, _) = inv_ex(&tz)?;
            let l = real(&ti_inv)?
                .narrow(0, 0, 1)?
                .mul(&wr)?
                .add(&imag(&ti_inv)?.narrow(0, 0, 1)?.mul(&wi)?)?
                .sum_dims(&[], false)?;
            let gs = grad(&[&l], &[&tr, &ti], None, false, false)?;
            let gr = gs[0].as_ref().expect("gr").narrow(0, 0, 1)?.mul(&w)?;
            let gi = gs[1].as_ref().expect("gi").narrow(0, 0, 1)?.mul(&w)?;
            Ok(gr.add(&gi)?.sum_dims(&[], false)?.to_f64_vec()?[0])
        };

        let eps = 1e-6;
        for idx in 0..4 {
            let mut rp = re_vals.clone();
            let mut rm = re_vals.clone();
            rp[idx] += eps;
            rm[idx] -= eps;
            let fd_r = (eval_g1_proj(&rp, &im_vals)? - eval_g1_proj(&rm, &im_vals)?) / (2.0 * eps);
            assert!(
                (g2_re_slice0[idx] - fd_r).abs() <= 1e-4,
                "complex inv_ex g2_re[{idx}]: got {}, fd={fd_r}",
                g2_re_slice0[idx]
            );

            let mut ip = im_vals.clone();
            let mut im_v = im_vals.clone();
            ip[idx] += eps;
            im_v[idx] -= eps;
            let fd_i =
                (eval_g1_proj(&re_vals, &ip)? - eval_g1_proj(&re_vals, &im_v)?) / (2.0 * eps);
            assert!(
                (g2_im_slice0[idx] - fd_i).abs() <= 1e-4,
                "complex inv_ex g2_im[{idx}]: got {}, fd={fd_i}",
                g2_im_slice0[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn complex_phase_invariance_guards_svd_eig_and_eigh() -> FireResult<()> {
        let a_data = [
            (2.2, 0.5),
            (-0.4, 0.7),
            (0.3, -0.2),
            (0.6, -0.3),
            (1.9, -0.8),
            (-0.5, 0.4),
            (-0.2, 0.6),
            (0.4, 0.3),
            (2.5, 0.9),
        ];

        // 1. ComplexSvdBackward: reject phase-dependent losses on U, Vh, and U+Vh.
        for mode in 0..3 {
            let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let (u, _, vh) = svd(&a, false)?;
            let loss = match mode {
                0 => weighted_complex_loss(&u)?,
                1 => weighted_complex_loss(&vh)?,
                _ => weighted_complex_loss(&u)?.add(&weighted_complex_loss(&vh)?)?,
            };
            let err = grad(&[&loss], &[&a], None, false, false)
                .expect_err("expected phase-invariance error for SVD");
            assert!(
                matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("svd_backward: The singular vectors in U and Vh are not unique")),
                "unexpected SVD error for mode {mode}: {err:?}"
            );
        }
        // Phase-invariant U-only, Vh-only, and U@Vh losses must pass.
        {
            let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let (u, _, _) = svd(&a, false)?;
            let loss = u.abs()?.square()?.square()?.sum_dims(&[], false)?;
            assert!(grad(&[&loss], &[&a], None, false, false)?[0].is_some());
        }
        {
            let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let (_, _, vh) = svd(&a, false)?;
            let loss = vh.abs()?.square()?.square()?.sum_dims(&[], false)?;
            assert!(grad(&[&loss], &[&a], None, false, false)?[0].is_some());
        }

        // 2. EigBackward: reject phase-dependent V loss on both complex and real inputs.
        {
            let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let (_, v) = eig(&a)?;
            let loss = weighted_complex_loss(&v)?;
            let err = grad(&[&loss], &[&a], None, false, false)
                .expect_err("expected phase-invariance error for complex eig");
            assert!(matches!(err, FireError::InvalidArgument(_)));
        }
        {
            let a_real = Tensor::from_f64(&[1.0, -2.0, 3.0, 1.0], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
            let (_, v) = eig(&a_real)?;
            let loss = weighted_complex_loss(&v)?;
            let err = grad(&[&loss], &[&a_real], None, false, false)
                .expect_err("expected phase-invariance error for real eig with complex V");
            assert!(matches!(err, FireError::InvalidArgument(_)));
        }

        // 3. ComplexEighBackward: reject phase-dependent V loss on Hermitian matrix.
        {
            let half = Tensor::full_with_dtype(&[], 0.5, DType::F64, Device::Cpu)?;
            let a = Tensor::from_c128(&a_data, &[3, 3], Device::Cpu)?.with_requires_grad(true);
            let herm = a.add(&adjoint(&a)?)?.mul(&half)?;
            let (_, v) = eigh(&herm, 'L')?;
            let loss = weighted_complex_loss(&v)?;
            let err = grad(&[&loss], &[&a], None, false, false)
                .expect_err("expected phase-invariance error for complex eigh");
            assert!(matches!(err, FireError::InvalidArgument(_)));
        }

        // 4. Meta device skips value-based phase check cleanly.
        {
            let ma =
                Tensor::zeros(&[3, 3], DType::Complex64, Device::Meta)?.with_requires_grad(true);
            let (mu, _, mvh) = svd(&ma, false)?;
            let ml = real(&mu)?
                .sum_dims(&[], false)?
                .add(&real(&mvh)?.sum_dims(&[], false)?)?;
            assert!(grad(&[&ml], &[&ma], None, false, false)?[0].is_some());

            let (_, mv) = eig(&ma)?;
            let ml_eig = real(&mv)?.sum_dims(&[], false)?;
            assert!(grad(&[&ml_eig], &[&ma], None, false, false)?[0].is_some());

            let (_, mvh_eigh) = eigh(&ma, 'L')?;
            let ml_eigh = real(&mvh_eigh)?.sum_dims(&[], false)?;
            assert!(grad(&[&ml_eigh], &[&ma], None, false, false)?[0].is_some());
        }
        Ok(())
    }
}
