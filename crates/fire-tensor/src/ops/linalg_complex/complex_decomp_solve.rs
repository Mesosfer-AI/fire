use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_complex::{
    run_complex_cholesky, run_complex_lu, run_complex_lu_factor, run_complex_lu_solve,
    run_complex_qr, run_complex_solve, run_complex_solve_triangular, run_complex_svd,
};
use fire_backend::cpu::linalg_decomp::{is_vector_rhs, QrMode};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::helpers::{
    adjoint, check_non_inference_outputs, complex_tril, complex_triu, diag_embed_any,
    real_scalar_const_like, real_to_complex, reduce_complex_grad_to_shape, require_matrix_shape,
    require_square_shape, set_diag_to_one_any, shape_with_tail, validate_complex_dtype,
    zero_diag_any,
};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::complex_fft::{complex, imag, real};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
