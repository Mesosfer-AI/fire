//! Differentiable `fire.linalg` tensor operations (`qr`, `svd`, `svdvals`, `cholesky`,
//! `lu_factor`, `lu`, `lu_solve`, `solve`, `solve_triangular`, `inv`, `pinv`, `eigh`,
//! `eigvalsh`, `det`, `slogdet`, `matrix_norm`, `cond`, `lstsq`, `kron`, `cross`).

use std::sync::{Arc, Weak};

pub use fire_backend::cpu::linalg_decomp::QrMode;
use fire_backend::cpu::linalg_decomp::{
    is_vector_rhs, run_cholesky, run_det, run_eigh, run_inv, run_inv_ex, run_lstsq, run_lu,
    run_lu_factor, run_lu_solve, run_qr, run_slogdet, run_solve, run_solve_triangular, run_svd,
};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

pub use crate::ops::linalg_complex::{eig, eigvals};
pub use crate::ops::longtail_ops::matrix_sqrth;

/// Matrix norm order selector for [`matrix_norm`] and [`cond`], matching `torch.linalg.matrix_norm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixNormOrd {
    /// Frobenius norm: `sqrt(sum(|A_ij|^2))`.
    Fro,
    /// Nuclear norm: sum of singular values.
    Nuc,
    /// Maximum column L1 sum: `max_j sum_i |A_ij|`.
    One,
    /// Minimum column L1 sum: `min_j sum_i |A_ij|`.
    NegOne,
    /// Spectral norm: largest singular value `s_max`.
    Two,
    /// Smallest singular value `s_min`.
    NegTwo,
    /// Maximum row L1 sum: `max_i sum_j |A_ij|`.
    Inf,
    /// Minimum row L1 sum: `min_i sum_j |A_ij|`.
    NegInf,
}

/// Output bundle of [`lstsq`], matching PyTorch `torch.linalg.lstsq` named tuple.
#[derive(Debug, Clone)]
pub struct LstsqResult {
    pub solution: Tensor,
    pub residuals: Tensor,
    pub rank: Tensor,
    pub singular_values: Tensor,
}

// ---------------------------------------------------------------------------
// Differentiable matrix-algebra helpers for backward passes
// ---------------------------------------------------------------------------

/// Builds an `[n, n]` `DType::Bool` diagonal mask (`true` iff `i == j`) on `device`.
fn diag_bool_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Tensor::zeros(&[0, 0], DType::Bool, device);
    }
    let idx = Tensor::arange_i64(0, n as i64, 1, DType::I32, device)?;
    idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)
}

/// Embeds a batched vector `v [..., n]` into a batched diagonal matrix `[..., n, n]`
/// using fully differentiable operations (`Cpu`, `Igpu`, and `Meta` safe).
fn diag_embed_batched(v: &Tensor) -> FireResult<Tensor> {
    let rank = v.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "diag_embed_batched requires rank >= 1".into(),
        ));
    }
    let n = v.dims()[rank - 1];
    if n == 0 {
        let mut out_dims = v.dims().to_vec();
        out_dims.push(0);
        return Tensor::zeros(&out_dims, v.dtype(), v.device());
    }
    let mask = no_grad(|| diag_bool_mask(n, v.device()))?;
    let eye = no_grad(|| {
        let one = Tensor::ones(&[1, 1], v.dtype(), v.device())?;
        let zero = Tensor::zeros(&[1, 1], v.dtype(), v.device())?;
        Tensor::where_cond(&mask, &one, &zero)
    })?;
    v.unsqueeze(-1)?.mul(&eye)
}

/// Replaces the main diagonal of `[..., n, n]` matrix `mat` with `1.0` (differentiable).
fn set_diag_to_one(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let mask = no_grad(|| diag_bool_mask(n, mat.device()))?;
    mat.masked_fill(&mask, 1.0)
}

#[inline]
fn validate_linalg_float(op: &str, t: &Tensor) -> FireResult<()> {
    if matches!(t.dtype(), DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32 or F64 dtype, got {}",
            t.dtype()
        )))
    }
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

/// Unpacks `(LU [..., m, n], pivots [..., k])` into `(P, L, U)` using `run_lu` logic on CPU/Meta.
fn unpack_lu_tensors(lu: &Tensor, pivots: &Tensor) -> FireResult<(Tensor, Tensor, Tensor)> {
    let dims = lu.dims();
    let rank = dims.len();
    let m = dims[rank - 2];
    let n = dims[rank - 1];
    let k = m.min(n);
    let batch = &dims[..rank - 2];

    // Extract L and U via differentiable-safe triu/tril views under no_grad.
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
        let eye_k = diag_embed_batched(&ones_k)?;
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
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument("lu_unpack: batch size overflow".into()))
        })?;
        let piv_vals = pivots.to_i32_vec()?;
        let p_mat_size = m.checked_mul(m).ok_or_else(|| {
            FireError::InvalidArgument("lu_unpack: permutation matrix size overflow".into())
        })?;
        let p_numel = batch_count.checked_mul(p_mat_size).ok_or_else(|| {
            FireError::InvalidArgument("lu_unpack: permutation tensor numel overflow".into())
        })?;
        let mut p_data = vec![0.0f64; p_numel];
        for b in 0..batch_count {
            let mut perm: Vec<usize> = (0..m).collect();
            for j in 0..k {
                let p1 = piv_vals[b * k + j];
                if p1 < 1 || (p1 as usize) > m {
                    return Err(FireError::OutOfBounds(format!(
                        "lu_unpack: pivot[{j}] = {p1} out of bounds for size {m}"
                    )));
                }
                let p = (p1 - 1) as usize;
                if p != j {
                    perm.swap(j, p);
                }
            }
            for (col, &row) in perm.iter().enumerate() {
                p_data[b * p_mat_size + row * m + col] = 1.0;
            }
        }
        let p_f64 = Tensor::from_f64(&p_data, &p_dims, lu.device())?;
        let p = if lu.dtype() == DType::F64 {
            p_f64
        } else {
            p_f64.to_dtype(lu.dtype())?
        };
        Ok((p, l, u))
    })
}

/// Shared Golub-Pereyra analytical backward for `pinv` (matching PyTorch `pinv_backward`).
fn pinv_backward_impl(grad: &Tensor, pinv_a: &Tensor, a: &Tensor) -> FireResult<Tensor> {
    let rank = a.rank();
    let m = a.dims()[rank - 2];
    let n = a.dims()[rank - 1];
    let pinv_ah = pinv_a.transpose(-2, -1)?;
    let grad_h = grad.transpose(-2, -1)?;

    if m <= n {
        let k = grad_h.matmul(pinv_a)?;
        let k_pinv_ah = k.matmul(&pinv_ah)?;
        let term1 = pinv_a.matmul(&k)?.transpose(-2, -1)?.neg()?;
        let term2 = k_pinv_ah.sub(&a.matmul(pinv_a)?.matmul(&k_pinv_ah)?)?;
        let term3 = pinv_ah
            .matmul(pinv_a)?
            .matmul(&grad_h.sub(&k.matmul(a)?)?)?;
        term1.add(&term2)?.add(&term3)
    } else {
        let k = pinv_a.matmul(&grad_h)?;
        let pinv_ah_k = pinv_ah.matmul(&k)?;
        let term1 = k.matmul(pinv_a)?.transpose(-2, -1)?.neg()?;
        let term2 = grad_h
            .sub(&a.matmul(&k)?)?
            .matmul(pinv_a)?
            .matmul(&pinv_ah)?;
        let term3 = pinv_ah_k.sub(&pinv_ah_k.matmul(pinv_a)?.matmul(a)?)?;
        term1.add(&term2)?.add(&term3)
    }
}

/// Shared analytical backward for `lu` / `lu_factor` (matching PyTorch `linalg_lu_backward`).
fn lu_backward_impl(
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
            Some(lg) => Some(l.transpose(-2, -1)?.matmul(lg)?.tril(-1)?),
            None => None,
        };
        if let Some(ug) = u_grad {
            let u_term = ug.matmul(&u.transpose(-2, -1)?)?.triu(0)?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&u_term)?,
                None => u_term,
            });
        }
        let mut g = a_grad.ok_or_else(|| {
            FireError::BackendError("lu_backward_impl: empty gradient accumulator".into())
        })?;
        g = solve_triangular(&u.transpose(-2, -1)?, &g, false, false, false)?;
        g = solve_triangular(&l.transpose(-2, -1)?, &g, true, true, true)?;
        Ok(Some(p.matmul(&g)?))
    } else if m < n {
        let u1 = u.narrow(-1, 0, k)?;
        let u2 = u.narrow(-1, k, n - k)?;
        let mut a_grad: Option<Tensor> = match l_grad {
            Some(lg) => Some(l.transpose(-2, -1)?.matmul(lg)?),
            None => None,
        };
        if let Some(ug) = u_grad {
            let u_term = ug.triu(0)?.matmul(&u.transpose(-2, -1)?)?.neg()?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&u_term)?,
                None => u_term,
            });
        }
        let g_tril = a_grad
            .ok_or_else(|| {
                FireError::BackendError("lu_backward_impl: empty wide accumulator".into())
            })?
            .tril(-1)?;
        let mut g = solve_triangular(&u1.transpose(-2, -1)?, &g_tril, false, false, false)?;
        if let Some(ug) = u_grad {
            let ug1 = ug.narrow(-1, 0, k)?.triu(0)?;
            let ug2 = ug.narrow(-1, k, n - k)?;
            g = Tensor::cat(&[&g.add(&ug1)?, &ug2], -1)?;
        }
        g = solve_triangular(&l.transpose(-2, -1)?, &g, true, true, true)?;
        if u_grad.is_none() {
            let z2 = Tensor::zeros_like(&u2)?;
            g = Tensor::cat(&[&g, &z2], -1)?;
        }
        Ok(Some(p.matmul(&g)?))
    } else {
        let l1 = l.narrow(-2, 0, k)?;
        let l2 = l.narrow(-2, k, m - k)?;
        let mut a_grad: Option<Tensor> = match u_grad {
            Some(ug) => Some(ug.matmul(&u.transpose(-2, -1)?)?),
            None => None,
        };
        if let Some(lg) = l_grad {
            let l_term = l.transpose(-2, -1)?.matmul(&lg.tril(-1)?)?.neg()?;
            a_grad = Some(match a_grad {
                Some(prev) => prev.add(&l_term)?,
                None => l_term,
            });
        }
        let g_triu = a_grad
            .ok_or_else(|| {
                FireError::BackendError("lu_backward_impl: empty tall accumulator".into())
            })?
            .triu(0)?;
        let mut g = solve_triangular(&l1.transpose(-2, -1)?, &g_triu, true, true, true)?;
        if let Some(lg) = l_grad {
            let lg1 = lg.narrow(-2, 0, k)?.tril(-1)?;
            let lg2 = lg.narrow(-2, k, m - k)?;
            g = Tensor::cat(&[&g.add(&lg1)?, &lg2], -2)?;
        }
        g = solve_triangular(&u.transpose(-2, -1)?, &g, false, false, false)?;
        if l_grad.is_none() {
            let z2 = Tensor::zeros_like(&l2)?;
            g = Tensor::cat(&[&g, &z2], -2)?;
        }
        Ok(Some(p.matmul(&g)?))
    }
}

/// Shared analytical backward for `svd` (matching PyTorch `svd_backward`).
fn svd_backward_impl(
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

    // Fast path when only singular values are differentiated (safe even for degenerate/zero S).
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

    let skew = |x: &Tensor| -> FireResult<Tensor> { x.sub(&x.transpose(-2, -1)?) };
    let ut_gu = match &g_u {
        Some(gu) => Some(skew(&u.transpose(-2, -1)?.matmul(gu)?)?),
        None => None,
    };
    let vh_gvh = match &g_vh {
        Some(gvh) => Some(skew(&vh.matmul(&gvh.transpose(-2, -1)?)?)?),
        None => None,
    };

    let s2 = s.mul(s)?;
    let e_raw = s2.unsqueeze(-2)?.sub(&s2.unsqueeze(-1)?)?;
    let e = set_diag_to_one(&e_raw)?;

    let mut core = match (&ut_gu, &vh_gvh) {
        (Some(ug), Some(vg)) => ug
            .mul(&s.unsqueeze(-2)?)?
            .add(&s.unsqueeze(-1)?.mul(vg)?)?
            .div(&e)?,
        (Some(ug), None) => ug.div(&e)?.mul(&s.unsqueeze(-2)?)?,
        (None, Some(vg)) => s.unsqueeze(-1)?.mul(&vg.div(&e)?)?,
        (None, None) => {
            return Err(FireError::BackendError(
                "svd_backward_impl: unreachable missing gU/gVh".into(),
            ));
        }
    };

    if let Some(gs) = g_s_in {
        core = core.add(&diag_embed_batched(gs)?)?;
    }

    let ga = if m > n {
        if let Some(gu) = &g_u {
            let gu_sinv = gu.div(&s.unsqueeze(-2)?)?;
            let proj = gu_sinv.sub(&u.matmul(&u.transpose(-2, -1)?.matmul(&gu_sinv)?)?)?;
            u.matmul(&core)?.add(&proj)?.matmul(&vh)?
        } else {
            u.matmul(&core.matmul(&vh)?)?
        }
    } else if m < n {
        if let Some(gvh) = &g_vh {
            let sinv_gvh = gvh.div(&s.unsqueeze(-1)?)?;
            let proj = sinv_gvh.sub(&sinv_gvh.matmul(&vh.transpose(-2, -1)?)?.matmul(&vh)?)?;
            u.matmul(&core.matmul(&vh)?.add(&proj)?)?
        } else {
            u.matmul(&core)?.matmul(&vh)?
        }
    } else {
        u.matmul(&core.matmul(&vh)?)?
    };

    Ok(Some(ga))
}

// ---------------------------------------------------------------------------
// Analytical GradNode implementations (all using SavedSlot + release_variables)
// ---------------------------------------------------------------------------

struct QrSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    mode: QrMode,
    liveness: Arc<()>,
}

impl Drop for QrSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct QrBackward {
    shared: Arc<QrSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for QrBackward {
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

        // g_tmp = gR @ R^T - Q^T @ gQ (matches PyTorch `linalg_qr_backward`)
        let g_tmp = match (g_q, g_r) {
            (Some(gq), Some(gr)) => gr
                .matmul(&r.transpose(-2, -1)?)?
                .sub(&q.transpose(-2, -1)?.matmul(gq)?)?,
            (Some(gq), None) => q.transpose(-2, -1)?.matmul(gq)?.neg()?,
            (None, Some(gr)) => gr.matmul(&r.transpose(-2, -1)?)?,
            (None, None) => return Ok(vec![None]),
        };

        let ga = if m >= n {
            // copyltu(R @ gR^T - gQ^T @ Q) == triu(g_tmp) + triu(g_tmp, 1)^T
            let upper = g_tmp.triu(0)?;
            let sym = upper.add(&upper.triu(1)?.transpose(-2, -1)?)?;
            let mut rhs = q.matmul(&sym)?;
            if let Some(gq) = g_q {
                rhs = rhs.add(gq)?;
            }
            solve_triangular(&r.transpose(-2, -1)?, &rhs, false, false, false)?
        } else {
            // Wide case (m < n): PyTorch `linalg_qr_backward` lines 4467-4485
            let neg_g = g_tmp.neg()?;
            let tril_skew = neg_g.sub(&neg_g.transpose(-2, -1)?)?.tril(0)?;
            let rhs = q.matmul(&tril_skew)?;
            let r1 = r.narrow(-1, 0, m)?;
            let ga_left = solve_triangular(&r1.transpose(-2, -1)?, &rhs, false, false, false)?;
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

struct SvdSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    full_matrices: bool,
    liveness: Arc<()>,
}

impl Drop for SvdSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct SvdBackward {
    shared: Arc<SvdSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for SvdBackward {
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
        let ga = svd_backward_impl(g_u, g_s, g_vh, u, s, vh, self.shared.full_matrices)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct SvdvalsBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for SvdvalsBackward {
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

struct CholeskyBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    upper: bool,
}

impl GradNode for CholeskyBackward {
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
            cholesky(saved_a.check_and_get()?, self.upper)?
        } else {
            saved_l.check_and_get()?.clone()
        };
        let l_ = if self.upper { l.transpose(-2, -1)? } else { l };
        let gl_ = if self.upper {
            grad_output.transpose(-2, -1)?
        } else {
            grad_output.clone()
        };

        let half = scalar_const_f64_like(0.5, &gl_)?;
        let phi_raw = l_.transpose(-2, -1)?.matmul(&gl_)?.tril(0)?;
        let phi = phi_raw
            .add(&phi_raw.tril(-1)?.transpose(-2, -1)?)?
            .mul(&half)?;
        let step1 = solve_triangular(&l_.transpose(-2, -1)?, &phi, true, true, false)?;
        let raw_ga = solve_triangular(&l_, &step1, false, false, false)?;
        let sym_ga = raw_ga.add(&raw_ga.transpose(-2, -1)?)?.mul(&half)?;
        Ok(vec![Some(sym_ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LuSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for LuSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct LuBackward {
    shared: Arc<LuSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for LuBackward {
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
        let ga = lu_backward_impl(g_l, g_u, p, l, u)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct LuFactorBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for LuFactorBackward {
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
        let (p, l, u) = unpack_lu_tensors(lu_t, piv_t)?;
        let m = lu_t.dims()[lu_t.rank() - 2];
        let n = lu_t.dims()[lu_t.rank() - 1];
        let k = m.min(n);
        let l_grad = grad_output.narrow(-1, 0, k)?;
        let u_grad = grad_output.narrow(-2, 0, k)?;
        let ga = lu_backward_impl(Some(&l_grad), Some(&u_grad), &p, &l, &u)?;
        Ok(vec![ga])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct LuSolveBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    left: bool,
    adjoint: bool,
}

impl GradNode for LuSolveBackward {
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
            let gb_full = lu_solve(lu_val, piv_val, grad_output, self.left, !self.adjoint)?;
            Some(reduce_grad_to_shape(&gb_full, b_orig.shape())?)
        } else {
            None
        };

        let g_lu = if lu_orig.requires_grad() {
            let (p, l, u) = unpack_lu_tensors(lu_val, piv_val)?;
            let raw_lu = if self.left != self.adjoint {
                let gx_op = if self.left {
                    grad_output.clone()
                } else {
                    grad_output.transpose(-2, -1)?
                };
                let x_op = if self.left {
                    x_val.transpose(-2, -1)?
                } else {
                    x_val.clone()
                };
                let prod = gx_op.matmul(&x_op)?.neg()?;
                let g_r = solve_triangular(&u.transpose(-2, -1)?, &prod, false, true, false)?;
                let g_l = solve_triangular(
                    &l.transpose(-2, -1)?,
                    &g_r.matmul(&u.transpose(-2, -1)?)?,
                    true,
                    true,
                    true,
                )?
                .tril(-1)?;
                g_l.add(&g_r.triu(0)?)?
            } else {
                let x_op = if self.left {
                    x_val.clone()
                } else {
                    x_val.transpose(-2, -1)?
                };
                let gx_op = if self.left {
                    grad_output.transpose(-2, -1)?
                } else {
                    grad_output.clone()
                };
                let g_r0 = p
                    .transpose(-2, -1)?
                    .matmul(&x_op)?
                    .matmul(&gx_op)?
                    .matmul(&p)?
                    .neg()?;
                let g_r = solve_triangular(&l.transpose(-2, -1)?, &g_r0, true, false, true)?;
                let g_u = solve_triangular(
                    &u.transpose(-2, -1)?,
                    &l.transpose(-2, -1)?.matmul(&g_r)?,
                    false,
                    false,
                    false,
                )?
                .triu(0)?;
                g_r.tril(-1)?.add(&g_u)?
            };
            Some(reduce_grad_to_shape(&raw_lu, lu_orig.shape())?)
        } else {
            None
        };

        Ok(vec![g_lu, g_b])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct SolveBackward {
    state: SavedSlot<(
        Tensor,
        Tensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
    )>,
    vec_rhs: bool,
}

impl GradNode for SolveBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _, _, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b, saved_x, saved_lu, saved_piv) = self.state.get()?;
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

        let gb_mat = if is_grad_enabled() {
            let a_val = saved_a.check_and_get()?;
            solve(&a_val.transpose(-2, -1)?, &gx_mat)?
        } else {
            let lu_val = saved_lu.check_and_get()?;
            let piv_val = saved_piv.check_and_get()?;
            lu_solve(lu_val, piv_val, &gx_mat, true, true)?
        };

        let ga = if need_a {
            let x_val = if is_grad_enabled() {
                solve(saved_a.check_and_get()?, saved_b.check_and_get()?)?
            } else {
                saved_x.check_and_get()?.clone()
            };
            let x_mat = if self.vec_rhs {
                x_val.unsqueeze(-1)?
            } else {
                x_val
            };
            let raw_ga = gb_mat.matmul(&x_mat.transpose(-2, -1)?)?.neg()?;
            Some(reduce_grad_to_shape(&raw_ga, a_orig.shape())?)
        } else {
            None
        };

        let gb = if need_b {
            let raw_gb = if self.vec_rhs {
                gb_mat.squeeze_dim(-1)?
            } else {
                gb_mat
            };
            Some(reduce_grad_to_shape(&raw_gb, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct SolveTriangularBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    upper: bool,
    left: bool,
    unitriangular: bool,
}

impl GradNode for SolveTriangularBackward {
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
        let gb_full = solve_triangular(
            &a_val.transpose(-2, -1)?,
            grad_output,
            !self.upper,
            self.left,
            self.unitriangular,
        )?;

        let ga = if need_a {
            let x_val = if is_grad_enabled() {
                solve_triangular(
                    a_val,
                    saved_b.check_and_get()?,
                    self.upper,
                    self.left,
                    self.unitriangular,
                )?
            } else {
                saved_x.check_and_get()?.clone()
            };
            let x_t = x_val.transpose(-2, -1)?;
            let raw = if self.left {
                gb_full.matmul(&x_t)?.neg()?
            } else {
                x_t.matmul(&gb_full)?.neg()?
            };
            let diag_off = isize::from(self.unitriangular);
            let masked = if self.upper {
                raw.triu(diag_off)?
            } else {
                raw.tril(-diag_off)?
            };
            Some(reduce_grad_to_shape(&masked, a_orig.shape())?)
        } else {
            None
        };

        let gb = if need_b {
            Some(reduce_grad_to_shape(&gb_full, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct InvBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    is_ex: bool,
}

impl GradNode for InvBackward {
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
                inv_ex(saved_a.check_and_get()?)?.0
            } else {
                inv(saved_a.check_and_get()?)?
            }
        } else {
            saved_inv.check_and_get()?.clone()
        };
        let inv_t = inv_val.transpose(-2, -1)?;
        let ga = inv_t.matmul(&grad_output.matmul(&inv_t)?)?.neg()?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PinvBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    rcond: Option<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
}

impl GradNode for PinvBackward {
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
            pinv(a_val, self.rcond, self.atol, self.rtol)?
        } else {
            saved_pinv.check_and_get()?.clone()
        };
        let ga = pinv_backward_impl(grad_output, &pinv_val, a_val)?;
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct EighSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for EighSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct EighBackward {
    shared: Arc<EighSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for EighBackward {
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
        let vt = v.transpose(-2, -1)?;
        let half = scalar_const_f64_like(0.5, v)?;

        let raw_ga = match g_v {
            None => {
                let Some(gw) = g_w else {
                    return Ok(vec![None]);
                };
                v.mul(&gw.unsqueeze(-2)?)?.matmul(&vt)?
            }
            Some(gv) => {
                let vt_gv = vt.matmul(gv)?;
                let skew = vt_gv.sub(&vt_gv.transpose(-2, -1)?)?.mul(&half)?;
                let e_raw = w.unsqueeze(-2)?.sub(&w.unsqueeze(-1)?)?;
                let e = set_diag_to_one(&e_raw)?;
                let mut core = skew.div(&e)?;
                if let Some(gw) = g_w {
                    core = core.add(&diag_embed_batched(gw)?)?;
                }
                v.matmul(&core.matmul(&vt)?)?
            }
        };

        let sym_ga = raw_ga.add(&raw_ga.transpose(-2, -1)?)?.mul(&half)?;
        Ok(vec![Some(sym_ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct EigvalshBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for EigvalshBackward {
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
        let half = scalar_const_f64_like(0.5, v)?;
        let raw_ga = v
            .mul(&grad_output.unsqueeze(-2)?)?
            .matmul(&v.transpose(-2, -1)?)?;
        let sym_ga = raw_ga.add(&raw_ga.transpose(-2, -1)?)?.mul(&half)?;
        Ok(vec![Some(sym_ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct DetBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for DetBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, saved_a, saved_det, saved_lu, saved_piv) = self.state.get()?;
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
        let lu_val = saved_lu.check_and_get()?;
        let piv_val = saved_piv.check_and_get()?;

        let is_singular_any = if a.device() == Device::Meta {
            false
        } else {
            no_grad(|| -> FireResult<bool> {
                let diag = lu_val.diagonal(0, -2, -1)?;
                let near_zero = diag.abs()?.lt_scalar(1e-12)?;
                near_zero.any()
            })?
        };

        let ga = if is_singular_any {
            // Exact adjugate gradient via SVD: d(det)/dA = det(U) * det(Vh) * U @ diag(D) @ Vh
            // where D_i = prod_{j != i} S_j (handles rank n-1 and <= n-2 without division by zero).
            let (u, s, vh) = svd(a_val, false)?;
            let sign_uv = no_grad(|| det(&u)?.mul(&det(&vh)?))?;
            let alpha = sign_uv.mul(grad_output)?;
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
                det(a_val)?
            } else {
                det_val.clone()
            };
            let scale = grad_output.mul(&det_for_bwd)?;
            let mut vec_dims = a.dims()[..a.rank() - 1].to_vec();
            let last = vec_dims.len() - 1;
            vec_dims[last] = n;
            let d_vec = scale.unsqueeze(-1)?.expand(&vec_dims)?;
            let d_mat = diag_embed_batched(&d_vec)?;
            if is_grad_enabled() {
                solve(&a_val.transpose(-2, -1)?, &d_mat)?
            } else {
                lu_solve(lu_val, piv_val, &d_mat, true, true)?
            }
        };

        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct SlogdetSharedState {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    liveness: Arc<()>,
}

impl Drop for SlogdetSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct SlogdetBackward {
    shared: Arc<SlogdetSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for SlogdetBackward {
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
        let (a, saved_a, saved_lu, saved_piv) = self.shared.state.get()?;
        let g_sign = grad_outputs.first().and_then(Option::as_ref);
        let g_logabs = grad_outputs.get(1).and_then(Option::as_ref);
        let Some(g) = g_logabs else {
            return Ok(vec![if g_sign.is_some() {
                Some(Tensor::zeros_like(&a)?)
            } else {
                None
            }]);
        };
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }
        let n = a.dims()[a.rank() - 1];
        let mut vec_dims = a.dims()[..a.rank() - 1].to_vec();
        let last = vec_dims.len() - 1;
        vec_dims[last] = n;
        let d_vec = g.unsqueeze(-1)?.expand(&vec_dims)?;
        let d_mat = diag_embed_batched(&d_vec)?;

        let ga = if is_grad_enabled() {
            let a_val = saved_a.check_and_get()?;
            solve(&a_val.transpose(-2, -1)?, &d_mat)?
        } else {
            let lu_val = saved_lu.check_and_get()?;
            let piv_val = saved_piv.check_and_get()?;
            lu_solve(lu_val, piv_val, &d_mat, true, true)?
        };
        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct LstsqSharedState {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
    vec_rhs: bool,
    rcond: Option<f64>,
    liveness: Arc<()>,
}

impl Drop for LstsqSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct LstsqBackward {
    shared: Arc<LstsqSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for LstsqBackward {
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
            let pinv_a = pinv(a_val, eff_rcond, None, None)?;
            if need_a {
                let pinv_grad = gx.matmul(&b_mat.transpose(-2, -1)?)?;
                let ga_x = reduce_grad_to_shape(
                    &pinv_backward_impl(&pinv_grad, &pinv_a, a_val)?,
                    a_orig.shape(),
                )?;
                ga_acc = Some(ga_x);
            }
            if need_b {
                let gb_mat = pinv_a.transpose(-2, -1)?.matmul(&gx)?;
                let gb_unsq = if vec_rhs {
                    gb_mat.squeeze_dim(-1)?
                } else {
                    gb_mat
                };
                gb_acc = Some(reduce_grad_to_shape(&gb_unsq, b_orig.shape())?);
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
            let two = scalar_const_f64_like(2.0, &resid)?;
            let gl_r = gl.mul(&resid)?;
            if need_a {
                let ga_l = reduce_grad_to_shape(
                    &gl_r.matmul(&x_mat.transpose(-2, -1)?)?.mul(&two)?,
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
                let gb_l = reduce_grad_to_shape(&gb_l_unsq, b_orig.shape())?;
                gb_acc = Some(match gb_acc {
                    Some(prev) => prev.add(&gb_l)?,
                    None => gb_l,
                });
            }
        }

        if let Some(gsv) = g_sv {
            if need_a {
                let (u, _, vh) = no_grad(|| svd(a_val, false))?;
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
// Public differentiable `fire.linalg` operations
// ---------------------------------------------------------------------------

/// Computes the QR decomposition `A = Q @ R` using Householder reflections with LAPACK `geqrf`
/// sign convention, matching `torch.linalg.qr`.
pub fn qr(a: &Tensor, mode: QrMode) -> FireResult<(Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_qr(a, mode);
    }
    validate_linalg_float("qr", a)?;
    let (q_shape, q_buf, r_shape, r_buf) = a.with_view(|va| run_qr(va, mode))?;
    let raw_q = Tensor::from_storage_buffer(q_buf, q_shape, a.dtype());
    let raw_r = Tensor::from_storage_buffer(r_buf, r_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_q, raw_r));
    }
    check_non_inference_outputs("qr", &[&raw_q, &raw_r])?;

    let shared = Arc::new(QrSharedState {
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
        raw_q.attach_grad_fn(Arc::new(QrBackward {
            shared: Arc::clone(&shared),
            group_id: gid,
            out_idx: 0,
            total_outs: 2,
        }))
    };
    let r_out = raw_r.attach_grad_fn(Arc::new(QrBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((q_out, r_out))
}

/// Computes the singular value decomposition `A = U @ diag(S) @ Vh` with singular values `S >= 0`
/// sorted in descending order, matching `torch.linalg.svd`.
pub fn svd(a: &Tensor, full_matrices: bool) -> FireResult<(Tensor, Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_svd(a, full_matrices);
    }
    validate_linalg_float("svd", a)?;
    let out = a.with_view(|va| run_svd(va, full_matrices, true))?;
    let raw_u = Tensor::from_storage_buffer(out.u.1, out.u.0, a.dtype());
    let raw_s = Tensor::from_storage_buffer(out.s.1, out.s.0, a.dtype());
    let raw_vh = Tensor::from_storage_buffer(out.vh.1, out.vh.0, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_u, raw_s, raw_vh));
    }
    check_non_inference_outputs("svd", &[&raw_u, &raw_s, &raw_vh])?;

    let shared = Arc::new(SvdSharedState {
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
    let u_out = raw_u.attach_grad_fn(Arc::new(SvdBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let s_out = raw_s.attach_grad_fn(Arc::new(SvdBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let vh_out = raw_vh.attach_grad_fn(Arc::new(SvdBackward {
        shared,
        group_id: gid,
        out_idx: 2,
        total_outs: 3,
    }));
    Ok((u_out, s_out, vh_out))
}

/// Computes only the singular values `S` in descending order, matching `torch.linalg.svdvals`.
pub fn svdvals(a: &Tensor) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_svdvals(a);
    }
    validate_linalg_float("svdvals", a)?;
    let need_grad = is_grad_enabled() && a.requires_grad();
    let out = a.with_view(|va| run_svd(va, false, need_grad))?;
    let raw_s = Tensor::from_storage_buffer(out.s.1, out.s.0, a.dtype());
    if !need_grad {
        return Ok(raw_s);
    }
    check_non_inference_outputs("svdvals", &[&raw_s])?;
    let raw_u = Tensor::from_storage_buffer(out.u.1, out.u.0, a.dtype());
    let raw_vh = Tensor::from_storage_buffer(out.vh.1, out.vh.0, a.dtype());
    let node = SvdvalsBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_u)?,
            SavedTensor::save(&raw_vh)?,
        )),
    };
    Ok(raw_s.attach_grad_fn(Arc::new(node)))
}

/// Computes the Cholesky decomposition `L` (`L @ L^T = A`, `upper=false`) or `U`
/// (`U^T @ U = A`, `upper=true`), rejecting non-positive-definite matrices, matching
/// `torch.linalg.cholesky`.
pub fn cholesky(a: &Tensor, upper: bool) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_cholesky(a, upper);
    }
    validate_linalg_float("cholesky", a)?;
    let (out_shape, out_buf) = a.with_view(|va| run_cholesky(va, upper))?;
    let raw_l = Tensor::from_storage_buffer(out_buf, out_shape, a.dtype());
    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_l);
    }
    check_non_inference_outputs("cholesky", &[&raw_l])?;
    let node = CholeskyBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(a)?, SavedTensor::save(&raw_l)?)),
        upper,
    };
    Ok(raw_l.attach_grad_fn(Arc::new(node)))
}

/// Computes compact partial-pivoting LU factorization `(LU, pivots)` with 1-based `I32` pivots,
/// matching `torch.linalg.lu_factor`.
pub fn lu_factor(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_lu_factor(a);
    }
    validate_linalg_float("lu_factor", a)?;
    let (lu_shape, lu_buf, piv_shape, piv_buf) = a.with_view(run_lu_factor)?;
    let raw_lu = Tensor::from_storage_buffer(lu_buf, lu_shape, a.dtype());
    let pivots = Tensor::from_storage_buffer(piv_buf, piv_shape, DType::I32);
    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_lu, pivots));
    }
    check_non_inference_outputs("lu_factor", &[&raw_lu])?;
    let node = LuFactorBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_lu)?,
            SavedTensor::save(&pivots)?,
        )),
    };
    Ok((raw_lu.attach_grad_fn(Arc::new(node)), pivots))
}

/// Computes unpacked partial-pivoting LU decomposition `(P, L, U)` satisfying `P @ L @ U = A`,
/// matching `torch.linalg.lu`.
pub fn lu(a: &Tensor) -> FireResult<(Tensor, Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_lu(a);
    }
    validate_linalg_float("lu", a)?;
    let out = a.with_view(run_lu)?;
    let raw_p = Tensor::from_storage_buffer(out.p.1, out.p.0, a.dtype());
    let raw_l = Tensor::from_storage_buffer(out.l.1, out.l.0, a.dtype());
    let raw_u = Tensor::from_storage_buffer(out.u.1, out.u.0, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_p, raw_l, raw_u));
    }
    check_non_inference_outputs("lu", &[&raw_p, &raw_l, &raw_u])?;

    let shared = Arc::new(LuSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_p)?,
            SavedTensor::save(&raw_l)?,
            SavedTensor::save(&raw_u)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let p_out = raw_p.attach_grad_fn(Arc::new(LuBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let l_out = raw_l.attach_grad_fn(Arc::new(LuBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let u_out = raw_u.attach_grad_fn(Arc::new(LuBackward {
        shared,
        group_id: gid,
        out_idx: 2,
        total_outs: 3,
    }));
    Ok((p_out, l_out, u_out))
}

/// Solves a square system using a compact LU factorization `(lu, pivots)` from [`lu_factor`],
/// matching `torch.linalg.lu_solve`.
pub fn lu_solve(
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    adjoint: bool,
) -> FireResult<Tensor> {
    if lu.dtype().is_complex() || b.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_lu_solve(lu, pivots, b, left, adjoint);
    }
    validate_same_device("lu_solve", lu, pivots)?;
    validate_same_device("lu_solve", lu, b)?;
    validate_linalg_float("lu_solve", lu)?;
    validate_same_dtype("lu_solve", lu, b)?;

    let (out_shape, out_buf) = Tensor::with_three_views(lu, pivots, b, |vlu, vp, vb| {
        run_lu_solve(vlu, vp, vb, left, adjoint)
    })?;
    let raw_x = Tensor::from_storage_buffer(out_buf, out_shape, lu.dtype());

    if !is_grad_enabled() || !(lu.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("lu_solve", &[&raw_x])?;
    let node = LuSolveBackward {
        state: SavedSlot::new((
            lu.clone(),
            b.clone(),
            SavedTensor::save(lu)?,
            SavedTensor::save(pivots)?,
            SavedTensor::save(&raw_x)?,
        )),
        left,
        adjoint,
    };
    Ok(raw_x.attach_grad_fn(Arc::new(node)))
}

/// Solves the linear system `A @ X = B` for square `A` and matrix or vector `B` (with batch
/// broadcasting), rejecting singular `A`, matching `torch.linalg.solve`.
pub fn solve(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    if a.dtype().is_complex() || b.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_solve(a, b);
    }
    validate_same_device("solve", a, b)?;
    validate_linalg_float("solve", a)?;
    validate_same_dtype("solve", a, b)?;

    let out = Tensor::with_two_views(a, b, run_solve)?;
    let raw_x = Tensor::from_storage_buffer(out.solution.1, out.solution.0, a.dtype());

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("solve", &[&raw_x])?;

    let lu_t = Tensor::from_storage_buffer(out.lu.1, out.lu.0, a.dtype());
    let piv_t = Tensor::from_storage_buffer(out.pivots.1, out.pivots.0, DType::I32);
    let vec_rhs = is_vector_rhs(a.dims(), b.dims());
    let node = SolveBackward {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
            SavedTensor::save(&raw_x)?,
            SavedTensor::save(&lu_t)?,
            SavedTensor::save(&piv_t)?,
        )),
        vec_rhs,
    };
    Ok(raw_x.attach_grad_fn(Arc::new(node)))
}

/// Solves a triangular linear system `A @ X = B` (`left=true`) or `X @ A = B` (`left=false`)
/// with batch broadcasting, matching `torch.linalg.solve_triangular`.
pub fn solve_triangular(
    a: &Tensor,
    b: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> FireResult<Tensor> {
    if a.dtype().is_complex() || b.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_solve_triangular(
            a,
            b,
            upper,
            left,
            unitriangular,
        );
    }
    validate_same_device("solve_triangular", a, b)?;
    validate_linalg_float("solve_triangular", a)?;
    validate_same_dtype("solve_triangular", a, b)?;

    let (out_shape, out_buf) = Tensor::with_two_views(a, b, |va, vb| {
        run_solve_triangular(va, vb, upper, left, unitriangular)
    })?;
    let raw_x = Tensor::from_storage_buffer(out_buf, out_shape, a.dtype());

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(raw_x);
    }
    check_non_inference_outputs("solve_triangular", &[&raw_x])?;
    let node = SolveTriangularBackward {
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

/// Computes the matrix inverse `A^{-1}` via partial-pivoting LU, rejecting singular matrices,
/// matching `torch.linalg.inv`.
pub fn inv(a: &Tensor) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_inv(a);
    }
    validate_linalg_float("inv", a)?;
    let (out_shape, out_buf) = a.with_view(run_inv)?;
    let raw_inv = Tensor::from_storage_buffer(out_buf, out_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_inv);
    }
    check_non_inference_outputs("inv", &[&raw_inv])?;
    let node = InvBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_inv)?,
        )),
        is_ex: false,
    };
    Ok(raw_inv.attach_grad_fn(Arc::new(node)))
}

/// Computes the matrix inverse `(A^{-1}, info)` without erroring on singular slices (where
/// `info > 0`), matching `torch.linalg.inv_ex`.
pub fn inv_ex(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_inv_ex(a);
    }
    validate_linalg_float("inv_ex", a)?;
    let (inv_shape, inv_buf, info_shape, info_buf) = a.with_view(run_inv_ex)?;
    let raw_inv = Tensor::from_storage_buffer(inv_buf, inv_shape, a.dtype());
    let info = Tensor::from_storage_buffer(info_buf, info_shape, DType::I32);

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_inv, info));
    }
    check_non_inference_outputs("inv_ex", &[&raw_inv])?;
    let node = InvBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_inv)?,
        )),
        is_ex: true,
    };
    Ok((raw_inv.attach_grad_fn(Arc::new(node)), info))
}

/// Computes the SVD-based Moore-Penrose pseudoinverse `A^+`, matching `torch.linalg.pinv`.
///
/// Tolerance precedence matches PyTorch:
/// - If `rcond` is provided (and `atol`/`rtol` are `None`), uses `tol = rcond * s_max`.
/// - Otherwise `atol` defaults to `0.0`, and `rtol` defaults to `max(M, N) * eps` (or `0.0` when
///   `atol > 0.0` is specified without `rtol`), using `tol = max(atol, rtol * s_max)`.
pub fn pinv(
    a: &Tensor,
    rcond: Option<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_pinv(a, rcond, atol, rtol);
    }
    validate_linalg_float("pinv", a)?;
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
            let (u, s, vh) = svd(a, false)?;
            let s_max = s.narrow(-1, 0, 1)?;
            let atol_t = scalar_const_f64_like(eff_atol, &s)?;
            let rtol_t = scalar_const_f64_like(eff_rtol, &s)?;
            let tol = atol_t.maximum(&rtol_t.mul(&s_max)?)?;
            let keep = s.gt_tensor(&tol)?;
            let safe_s = Tensor::where_cond(&keep, &s, &Tensor::ones_like(&s)?)?;
            let zero = Tensor::zeros_like(&s)?;
            let s_inv = Tensor::where_cond(&keep, &safe_s.reciprocal()?, &zero)?;
            // A^+ = Vh^T @ diag(s_inv) @ U^T
            let v = vh.transpose(-2, -1)?;
            let ut = u.transpose(-2, -1)?;
            v.mul(&s_inv.unsqueeze(-2)?)?.matmul(&ut)
        })?
    };

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_pinv);
    }
    check_non_inference_outputs("pinv", &[&raw_pinv])?;
    let node = PinvBackward {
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

/// Computes the symmetric eigendecomposition `A = V @ diag(w) @ V^T` reading ONLY the lower
/// (`'L'`) or upper (`'U'`) triangle, with eigenvalues `w` in ascending order, matching
/// `torch.linalg.eigh`.
pub fn eigh(a: &Tensor, uplo: char) -> FireResult<(Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_eigh(a, uplo);
    }
    validate_linalg_float("eigh", a)?;
    let (w_shape, w_buf, v_shape, v_buf) = a.with_view(|va| run_eigh(va, uplo, true))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, a.dtype());
    let raw_v = Tensor::from_storage_buffer(v_buf, v_shape, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_w, raw_v));
    }
    check_non_inference_outputs("eigh", &[&raw_w, &raw_v])?;

    let shared = Arc::new(EighSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(&raw_w)?,
            SavedTensor::save(&raw_v)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let w_out = raw_w.attach_grad_fn(Arc::new(EighBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let v_out = raw_v.attach_grad_fn(Arc::new(EighBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((w_out, v_out))
}

/// Computes only the ascending eigenvalues `w` of a symmetric matrix reading ONLY `'L'` or `'U'`,
/// matching `torch.linalg.eigvalsh`.
pub fn eigvalsh(a: &Tensor, uplo: char) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_eigvalsh(a, uplo);
    }
    validate_linalg_float("eigvalsh", a)?;
    let need_grad = is_grad_enabled() && a.requires_grad();
    let (w_shape, w_buf, v_shape, v_buf) = a.with_view(|va| run_eigh(va, uplo, need_grad))?;
    let raw_w = Tensor::from_storage_buffer(w_buf, w_shape, a.dtype());
    if !need_grad {
        return Ok(raw_w);
    }
    check_non_inference_outputs("eigvalsh", &[&raw_w])?;
    let raw_v = Tensor::from_storage_buffer(v_buf, v_shape, a.dtype());
    let node = EigvalshBackward {
        state: SavedSlot::new((a.clone(), SavedTensor::save(&raw_v)?)),
    };
    Ok(raw_w.attach_grad_fn(Arc::new(node)))
}

/// Computes the determinant `det(A)` via partial-pivoting LU, matching `torch.linalg.det`.
pub fn det(a: &Tensor) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_det(a);
    }
    validate_linalg_float("det", a)?;
    let out = a.with_view(run_det)?;
    let raw_det = Tensor::from_storage_buffer(out.det.1, out.det.0, a.dtype());
    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_det);
    }
    check_non_inference_outputs("det", &[&raw_det])?;
    let lu_t = Tensor::from_storage_buffer(out.lu.1, out.lu.0, a.dtype());
    let piv_t = Tensor::from_storage_buffer(out.pivots.1, out.pivots.0, DType::I32);
    let node = DetBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_det)?,
            SavedTensor::save(&lu_t)?,
            SavedTensor::save(&piv_t)?,
        )),
    };
    Ok(raw_det.attach_grad_fn(Arc::new(node)))
}

/// Computes `(sign, logabsdet)` of square matrices (returning `(0, -inf)` for singular inputs),
/// matching `torch.linalg.slogdet`.
pub fn slogdet(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_slogdet(a);
    }
    validate_linalg_float("slogdet", a)?;
    let out = a.with_view(run_slogdet)?;
    let raw_sign = Tensor::from_storage_buffer(out.sign.1, out.sign.0, a.dtype());
    let raw_log = Tensor::from_storage_buffer(out.logabsdet.1, out.logabsdet.0, a.dtype());

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_sign, raw_log));
    }
    check_non_inference_outputs("slogdet", &[&raw_sign, &raw_log])?;

    let lu_t = Tensor::from_storage_buffer(out.lu.1, out.lu.0, a.dtype());
    let piv_t = Tensor::from_storage_buffer(out.pivots.1, out.pivots.0, DType::I32);
    let shared = Arc::new(SlogdetSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&lu_t)?,
            SavedTensor::save(&piv_t)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let sign_out = raw_sign.attach_grad_fn(Arc::new(SlogdetBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let log_out = raw_log.attach_grad_fn(Arc::new(SlogdetBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((sign_out, log_out))
}

/// Computes a differentiable matrix norm along `dims = (dim0, dim1)`, matching
/// `torch.linalg.matrix_norm`.
pub fn matrix_norm(
    a: &Tensor,
    ord: MatrixNormOrd,
    dims: (isize, isize),
    keepdim: bool,
) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_matrix_norm(a, ord, dims, keepdim);
    }
    if a.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "matrix_norm: expected tensor with at least 2 dimensions, got shape {}",
            a.shape()
        )));
    }
    match ord {
        MatrixNormOrd::Nuc | MatrixNormOrd::Two | MatrixNormOrd::NegTwo => {
            validate_linalg_float("matrix_norm", a)?;
        }
        _ => {
            validate_float_dtype("matrix_norm", a)?;
        }
    }

    let d0 = a.shape().resolve_dim(dims.0)?;
    let d1 = a.shape().resolve_dim(dims.1)?;
    if d0 == d1 {
        return Err(FireError::InvalidArgument(format!(
            "matrix_norm: dims must be distinct, got ({}, {})",
            dims.0, dims.1
        )));
    }

    match ord {
        MatrixNormOrd::Fro => a.vector_norm(2.0, &[dims.0, dims.1], keepdim),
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
                Tensor::zeros(batch_dims, a.dtype(), a.device())?
            } else {
                let s = svdvals(&moved)?;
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
                return Tensor::zeros(&out_dims, a.dtype(), a.device());
            }
            if is_max {
                l1.max_dim(ext_adj as isize, keepdim)
            } else {
                l1.min_dim(ext_adj as isize, keepdim).map(|(v, _)| v)
            }
        }
    }
}

/// Computes the condition number of matrices in `a` wrt norm `p` (defaults to 2-norm `s_max / s_min`),
/// matching `torch.linalg.cond`.
pub fn cond(a: &Tensor, p: Option<MatrixNormOrd>) -> FireResult<Tensor> {
    if a.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_cond(a, p);
    }
    validate_linalg_float("cond", a)?;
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

    if !matches!(ord, MatrixNormOrd::Two | MatrixNormOrd::NegTwo) && m != n {
        return Err(FireError::InvalidArgument(format!(
            "cond({ord:?}): expected square matrices (M == N), got shape {}",
            a.shape()
        )));
    }

    if a.numel() == 0 && a.device() != Device::Meta {
        return Tensor::zeros(batch_dims, a.dtype(), a.device());
    }

    match ord {
        MatrixNormOrd::Two | MatrixNormOrd::NegTwo => {
            let s = svdvals(a)?;
            let k = m.min(n);
            if k == 0 {
                return Tensor::zeros(batch_dims, a.dtype(), a.device());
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
            let s = svdvals(a)?;
            let s_sum = s.sum_dim(-1, false)?;
            let inv_sum = s.reciprocal()?.sum_dim(-1, false)?;
            s_sum.mul(&inv_sum)
        }
        other => {
            if a.device() == Device::Meta {
                let norm_a = matrix_norm(a, other, (-2, -1), false)?;
                let inv_a = inv(a)?;
                let norm_inv = matrix_norm(&inv_a, other, (-2, -1), false)?;
                return norm_a.mul(&norm_inv);
            }
            // Use differentiable `inv(a)` whenever invertible; fall back to `run_inv_ex` (+Inf)
            // on singular matrices for NumPy / PyTorch parity.
            let inv_a = match inv(a) {
                Ok(t) => t,
                Err(FireError::InvalidArgument(_)) => {
                    let (inv_shape, inv_buf, _, _) = a.with_view(run_inv_ex)?;
                    Tensor::from_storage_buffer(inv_buf, inv_shape, a.dtype())
                }
                Err(e) => return Err(e),
            };
            let norm_a = matrix_norm(a, other, (-2, -1), false)?;
            let norm_inv = matrix_norm(&inv_a, other, (-2, -1), false)?;
            let prod = norm_a.mul(&norm_inv)?;
            let a_has_nan = a.isnan()?.any_dim(-1, false)?.any_dim(-1, false)?;
            let singular_nan = prod.isnan()?.logical_and(&a_has_nan.logical_not()?)?;
            let inf = scalar_const_f64_like(f64::INFINITY, &prod)?;
            Tensor::where_cond(&singular_nan, &inf, &prod)
        }
    }
}

/// Computes the minimum-norm least-squares solution to `min_X ||A @ X - B||_F` via SVD
/// (`gelsd`-equivalent), handling overdetermined, underdetermined, and rank-deficient systems,
/// matching `torch.linalg.lstsq`.
pub fn lstsq(a: &Tensor, b: &Tensor, rcond: Option<f64>) -> FireResult<LstsqResult> {
    if a.dtype().is_complex() || b.dtype().is_complex() {
        return crate::ops::linalg_complex::complex_lstsq(a, b, rcond);
    }
    validate_same_device("lstsq", a, b)?;
    validate_linalg_float("lstsq", a)?;
    validate_same_dtype("lstsq", a, b)?;

    let out = Tensor::with_two_views(a, b, |va, vb| run_lstsq(va, vb, rcond))?;
    let raw_sol = Tensor::from_storage_buffer(out.solution.1, out.solution.0, a.dtype());
    let raw_res = Tensor::from_storage_buffer(out.residuals.1, out.residuals.0, a.dtype());
    let rank = Tensor::from_storage_buffer(out.rank.1, out.rank.0, DType::I64);
    let raw_sv =
        Tensor::from_storage_buffer(out.singular_values.1, out.singular_values.0, a.dtype());

    if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
        return Ok(LstsqResult {
            solution: raw_sol,
            residuals: raw_res,
            rank,
            singular_values: raw_sv,
        });
    }
    check_non_inference_outputs("lstsq", &[&raw_sol, &raw_res, &raw_sv])?;

    let vec_rhs = is_vector_rhs(a.dims(), b.dims());
    let shared = Arc::new(LstsqSharedState {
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
    let sol_out = raw_sol.attach_grad_fn(Arc::new(LstsqBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 3,
    }));
    let res_out = raw_res.attach_grad_fn(Arc::new(LstsqBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 1,
        total_outs: 3,
    }));
    let sv_out = raw_sv.attach_grad_fn(Arc::new(LstsqBackward {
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

/// Maximum interleaved rank handled by the differentiable `reshape -> mul -> reshape` graph path
/// (matches OpenCL iGPU native strided/broadcast kernel rank ceiling of 8).
const KRON_GRAPH_MAX_RANK: usize = 8;

/// Sums a real floating-point or complex tensor along a single axis `dim` (dropping `dim`).
fn kron_sum_axis(t: &Tensor, dim: usize) -> FireResult<Tensor> {
    if t.dtype().is_complex() {
        let re = crate::ops::complex_fft::real(t)?.sum_dim(dim as isize, false)?;
        let im = crate::ops::complex_fft::imag(t)?.sum_dim(dim as isize, false)?;
        crate::ops::complex_fft::complex(&re, &im)
    } else {
        t.sum_dim(dim as isize, false)
    }
}

/// Casts a Kronecker backward gradient back to the original input's dtype (real projection when a
/// real input was promoted to complex).
fn kron_cast_grad_back(grad: Tensor, orig_dtype: DType) -> FireResult<Tensor> {
    if grad.dtype() == orig_dtype {
        return Ok(grad);
    }
    if grad.dtype().is_complex() {
        if orig_dtype.is_complex() {
            let rdt = orig_dtype.real_dtype();
            let re = crate::ops::complex_fft::real(&grad)?.to_dtype(rdt)?;
            let im = crate::ops::complex_fft::imag(&grad)?.to_dtype(rdt)?;
            crate::ops::complex_fft::complex(&re, &im)
        } else {
            crate::ops::complex_fft::real(&grad)?.to_dtype(orig_dtype)
        }
    } else {
        grad.to_dtype(orig_dtype)
    }
}

/// Differentiable backward for high-rank (`2 * max_dim > KRON_GRAPH_MAX_RANK`) Kronecker products.
struct KronBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    out_dtype: DType,
}

impl GradNode for KronBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_b = b_orig.requires_grad();
        if !need_a && !need_b {
            return Ok(vec![None, None]);
        }
        if grad_output.numel() == 0 {
            let ga = need_a.then(|| Tensor::zeros_like(&a_orig)).transpose()?;
            let gb = need_b.then(|| Tensor::zeros_like(&b_orig)).transpose()?;
            return Ok(vec![ga, gb]);
        }

        let max_dim = a_orig.rank().max(b_orig.rank());
        let pad_a = max_dim - a_orig.rank();
        let pad_b = max_dim - b_orig.rank();
        let mut interleaved = Vec::with_capacity(2 * max_dim);
        let mut a_shape = Vec::with_capacity(2 * max_dim);
        let mut b_shape = Vec::with_capacity(2 * max_dim);
        for i in 0..max_dim {
            let da = if i >= pad_a {
                a_orig.dims()[i - pad_a]
            } else {
                1
            };
            let db = if i >= pad_b {
                b_orig.dims()[i - pad_b]
            } else {
                1
            };
            interleaved.push(da);
            interleaved.push(db);
            a_shape.push(da);
            a_shape.push(1);
            b_shape.push(1);
            b_shape.push(db);
        }

        let g_res = grad_output.reshape(&interleaved)?;
        let is_complex = self.out_dtype.is_complex();

        let ga = if need_a {
            let b_val = crate::ops::longtail_ops::promote_tensor_dtype(
                saved_b.check_and_get()?,
                self.out_dtype,
            )?;
            let b_eff = if is_complex { b_val.conj()? } else { b_val };
            let mut acc = g_res.mul(&b_eff.reshape(&b_shape)?)?;
            for d in (0..max_dim).rev() {
                acc = kron_sum_axis(&acc, 2 * d + 1)?;
            }
            Some(kron_cast_grad_back(
                acc.reshape(a_orig.dims())?,
                a_orig.dtype(),
            )?)
        } else {
            None
        };

        let gb = if need_b {
            let a_val = crate::ops::longtail_ops::promote_tensor_dtype(
                saved_a.check_and_get()?,
                self.out_dtype,
            )?;
            let a_eff = if is_complex { a_val.conj()? } else { a_val };
            let mut acc = g_res.mul(&a_eff.reshape(&a_shape)?)?;
            for d in (0..max_dim).rev() {
                acc = kron_sum_axis(&acc, 2 * d)?;
            }
            Some(kron_cast_grad_back(
                acc.reshape(b_orig.dims())?,
                b_orig.dtype(),
            )?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes the N-D Kronecker product of `a` and `b` (left-padding the shorter rank with `1`s)
/// across float, complex, integer (including `I16`/`U16`/`U32`/`U64`), and `Bool` dtypes with
/// PyTorch-matching dtype promotion and full reverse/higher-order autograd, matching `torch.kron`.
pub fn kron(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("kron", a, b)?;

    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let max_dim = a.rank().max(b.rank());
    let need_grad = is_grad_enabled()
        && out_dtype.supports_autograd()
        && (a.requires_grad() || b.requires_grad());

    if need_grad && 2 * max_dim <= KRON_GRAPH_MAX_RANK {
        let a_p = crate::ops::longtail_ops::promote_tensor_dtype(a, out_dtype)?;
        let b_p = crate::ops::longtail_ops::promote_tensor_dtype(b, out_dtype)?;
        if max_dim == 0 {
            return a_p.mul(&b_p);
        }

        let pad_a = max_dim - a_p.rank();
        let pad_b = max_dim - b_p.rank();
        let mut a_shape = Vec::with_capacity(2 * max_dim);
        let mut b_shape = Vec::with_capacity(2 * max_dim);
        let mut out_shape = Vec::with_capacity(max_dim);

        for i in 0..max_dim {
            let da = if i >= pad_a { a_p.dims()[i - pad_a] } else { 1 };
            let db = if i >= pad_b { b_p.dims()[i - pad_b] } else { 1 };
            a_shape.push(da);
            a_shape.push(1);
            b_shape.push(1);
            b_shape.push(db);
            let prod = da.checked_mul(db).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "kron: output dimension {i} overflow ({da} * {db})"
                ))
            })?;
            out_shape.push(prod);
        }
        let _ = Shape::try_new(&out_shape)?;

        return a_p
            .reshape(&a_shape)?
            .mul(&b_p.reshape(&b_shape)?)?
            .reshape(&out_shape);
    }

    let (out_shape, out_buf) =
        Tensor::with_two_views(a, b, |va, vb| fire_backend::run_kron(va, vb, out_dtype))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !need_grad {
        return Ok(raw_out);
    }
    check_non_inference_outputs("kron", &[&raw_out])?;
    let node = KronBackward {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
        )),
        out_dtype,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Computes the 3-element vector cross product `a x b` along `dim` with broadcast support,
/// rejecting dimensions whose size is not `3`, matching `torch.linalg.cross`.
pub fn cross(a: &Tensor, b: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_same_device("cross", a, b)?;
    validate_same_dtype("cross", a, b)?;
    validate_float_dtype("cross", a)?;

    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    let rank = out_shape.rank();
    if rank == 0 {
        return Err(FireError::InvalidArgument(
            "cross: inputs must have at least 1 dimension of size 3".into(),
        ));
    }
    let d = out_shape.resolve_dim(dim)?;

    // Verify that both inputs have explicit size 3 along the target axis (not broadcast from 1).
    let a_axis_size = if d < rank - a.rank() {
        1
    } else {
        a.dims()[d - (rank - a.rank())]
    };
    let b_axis_size = if d < rank - b.rank() {
        1
    } else {
        b.dims()[d - (rank - b.rank())]
    };
    if a_axis_size != 3 || b_axis_size != 3 {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} (resolved {d}) must have size 3 in both inputs, \
             got {a_axis_size} and {b_axis_size}"
        )));
    }

    let a_exp = a.expand(out_shape.dims())?;
    let b_exp = b.expand(out_shape.dims())?;
    let d_isize = d as isize;
    let a0 = a_exp.select(d_isize, 0)?;
    let a1 = a_exp.select(d_isize, 1)?;
    let a2 = a_exp.select(d_isize, 2)?;
    let b0 = b_exp.select(d_isize, 0)?;
    let b1 = b_exp.select(d_isize, 1)?;
    let b2 = b_exp.select(d_isize, 2)?;

    let c0 = a1.mul(&b2)?.sub(&a2.mul(&b1)?)?;
    let c1 = a2.mul(&b0)?.sub(&a0.mul(&b2)?)?;
    let c2 = a0.mul(&b1)?.sub(&a1.mul(&b0)?)?;
    Tensor::stack(&[&c0, &c1, &c2], d_isize)
}

// ---------------------------------------------------------------------------
// Ergonomic `Tensor` forwarding methods
// ---------------------------------------------------------------------------

impl Tensor {
    /// QR decomposition `A = Q @ R` (see [`qr`]).
    pub fn qr(&self, mode: QrMode) -> FireResult<(Tensor, Tensor)> {
        qr(self, mode)
    }

    /// Singular value decomposition `A = U @ diag(S) @ Vh` (see [`svd`]).
    pub fn svd(&self, full_matrices: bool) -> FireResult<(Tensor, Tensor, Tensor)> {
        svd(self, full_matrices)
    }

    /// Singular values in descending order (see [`svdvals`]).
    pub fn svdvals(&self) -> FireResult<Tensor> {
        svdvals(self)
    }

    /// Cholesky decomposition `L` or `U = L^T` (see [`cholesky`]).
    pub fn cholesky(&self, upper: bool) -> FireResult<Tensor> {
        cholesky(self, upper)
    }

    /// Compact partial-pivoting LU factorization `(LU, pivots)` (see [`lu_factor`]).
    pub fn lu_factor(&self) -> FireResult<(Tensor, Tensor)> {
        lu_factor(self)
    }

    /// Unpacked partial-pivoting LU decomposition `(P, L, U)` (see [`lu`]).
    pub fn lu(&self) -> FireResult<(Tensor, Tensor, Tensor)> {
        lu(self)
    }

    /// Linear solve `self @ X = b` (see [`solve`]).
    pub fn solve(&self, b: &Tensor) -> FireResult<Tensor> {
        solve(self, b)
    }

    /// Triangular linear solve (see [`solve_triangular`]).
    pub fn solve_triangular(
        &self,
        b: &Tensor,
        upper: bool,
        left: bool,
        unitriangular: bool,
    ) -> FireResult<Tensor> {
        solve_triangular(self, b, upper, left, unitriangular)
    }

    /// Matrix inverse `self^{-1}` (see [`inv`]).
    pub fn inv(&self) -> FireResult<Tensor> {
        inv(self)
    }

    /// Matrix inverse `(self^{-1}, info)` without erroring on singular slices (see [`inv_ex`]).
    pub fn inv_ex(&self) -> FireResult<(Tensor, Tensor)> {
        inv_ex(self)
    }

    /// General non-symmetric eigendecomposition `(W, V)` (see [`eig`]).
    pub fn eig(&self) -> FireResult<(Tensor, Tensor)> {
        eig(self)
    }

    /// General non-symmetric eigenvalues `W` (see [`eigvals`]).
    pub fn eigvals(&self) -> FireResult<Tensor> {
        eigvals(self)
    }

    /// Moore-Penrose pseudoinverse `self^+` (see [`pinv`]).
    pub fn pinv(
        &self,
        rcond: Option<f64>,
        atol: Option<f64>,
        rtol: Option<f64>,
    ) -> FireResult<Tensor> {
        pinv(self, rcond, atol, rtol)
    }

    /// Symmetric eigendecomposition `(w, V)` (see [`eigh`]).
    pub fn eigh(&self, uplo: char) -> FireResult<(Tensor, Tensor)> {
        eigh(self, uplo)
    }

    /// Symmetric eigenvalues in ascending order (see [`eigvalsh`]).
    pub fn eigvalsh(&self, uplo: char) -> FireResult<Tensor> {
        eigvalsh(self, uplo)
    }

    /// Matrix determinant (see [`det`]).
    pub fn det(&self) -> FireResult<Tensor> {
        det(self)
    }

    /// Signed log-absolute determinant `(sign, logabsdet)` (see [`slogdet`]).
    pub fn slogdet(&self) -> FireResult<(Tensor, Tensor)> {
        slogdet(self)
    }

    /// Matrix norm along `dims` (see [`matrix_norm`]).
    pub fn matrix_norm(
        &self,
        ord: MatrixNormOrd,
        dims: (isize, isize),
        keepdim: bool,
    ) -> FireResult<Tensor> {
        matrix_norm(self, ord, dims, keepdim)
    }

    /// Matrix condition number wrt norm `p` (see [`cond`]).
    pub fn cond(&self, p: Option<MatrixNormOrd>) -> FireResult<Tensor> {
        cond(self, p)
    }

    /// Minimum-norm least squares `min_X ||self @ X - b||_F` (see [`lstsq`]).
    pub fn lstsq(&self, b: &Tensor, rcond: Option<f64>) -> FireResult<LstsqResult> {
        lstsq(self, b, rcond)
    }

    /// N-D Kronecker product (see [`kron`]).
    pub fn kron(&self, other: &Tensor) -> FireResult<Tensor> {
        kron(self, other)
    }

    /// 3-element vector cross product along `dim` (see [`cross`]).
    pub fn cross(&self, other: &Tensor, dim: isize) -> FireResult<Tensor> {
        cross(self, other, dim)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests (F32 & F64, batched, Meta, gradcheck, error contracts)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::autograd::{grad, grad_ext};
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn make_tensor(vals: &[f64], shape: &[usize], dtype: DType) -> FireResult<Tensor> {
        let t = Tensor::from_f64(vals, shape, Device::Cpu)?;
        if dtype == DType::F64 {
            Ok(t)
        } else {
            t.to_dtype(dtype)
        }
    }

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(
            got.len(),
            expected.len(),
            "{label}: length mismatch ({} vs {})",
            got.len(),
            expected.len()
        );
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a:.12e}, expected {b:.12e}, diff={:.12e}, tol={tol:.3e}",
                (a - b).abs()
            );
        }
    }

    fn identity_vec(batch: usize, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; batch * n * n];
        for b in 0..batch {
            for i in 0..n {
                out[b * n * n + i * n + i] = 1.0;
            }
        }
        out
    }

    fn well_conditioned_2x3x3() -> Vec<f64> {
        vec![
            // Batch 0 (distinct row/col L1 sums so max/min matrix norms have no tie kink)
            2.15, -0.7, 0.4, //
            0.5, 1.8, -0.9, //
            -0.3, 0.6, 2.4, //
            // Batch 1
            1.7, 0.85, -0.5, //
            -0.6, 2.3, 0.4, //
            0.9, -0.2, 1.9,
        ]
    }

    fn spd_2x3x3() -> Vec<f64> {
        vec![
            // Batch 0: symmetric positive definite
            4.2, 0.8, -0.5, //
            0.8, 3.5, 0.6, //
            -0.5, 0.6, 2.9, //
            // Batch 1: symmetric positive definite
            5.1, -0.9, 0.4, //
            -0.9, 3.8, -0.7, //
            0.4, -0.7, 4.4,
        ]
    }

    #[test]
    fn qr_modes_f32_f64_batched_and_lapack_sign() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };

            // Tall 4x3 matrix: verify Reduced, Complete, R modes and LAPACK sign on R[0, 0]
            let a_vals = vec![
                1.0, 2.0, -1.0, //
                2.0, -1.0, 3.0, //
                -2.0, 4.0, 1.0, //
                0.5, -1.5, 2.5,
            ];
            let a = make_tensor(&a_vals, &[4, 3], dtype)?;
            let (q_red, r_red) = qr(&a, QrMode::Reduced)?;
            assert_eq!(q_red.dims(), &[4, 3]);
            assert_eq!(r_red.dims(), &[3, 3]);
            assert_eq!(q_red.dtype(), dtype);
            assert_eq!(r_red.dtype(), dtype);

            // LAPACK geqrf sign convention: since a[0,0] = +1.0 >= 0, R[0,0] == -||col0|| < 0
            let r00 = r_red.to_f64_vec()?[0];
            let col0_norm = (1.0f64 + 4.0 + 4.0 + 0.25).sqrt();
            assert!(
                (r00 - (-col0_norm)).abs() < tol,
                "R[0,0]={r00}, exp={}",
                -col0_norm
            );

            // Reconstruct Q @ R == A and Q^T @ Q == I
            assert_close_f64(
                "qr_red.recon",
                &q_red.matmul(&r_red)?.to_f64_vec()?,
                &a_vals,
                tol,
            );
            assert_close_f64(
                "qr_red.ortho",
                &q_red.transpose(-2, -1)?.matmul(&q_red)?.to_f64_vec()?,
                &identity_vec(1, 3),
                tol,
            );

            let (q_comp, r_comp) = qr(&a, QrMode::Complete)?;
            assert_eq!(q_comp.dims(), &[4, 4]);
            assert_eq!(r_comp.dims(), &[4, 3]);
            assert_close_f64(
                "qr_comp.recon",
                &q_comp.matmul(&r_comp)?.to_f64_vec()?,
                &a_vals,
                tol,
            );
            assert_close_f64(
                "qr_comp.ortho",
                &q_comp.transpose(-2, -1)?.matmul(&q_comp)?.to_f64_vec()?,
                &identity_vec(1, 4),
                tol,
            );

            let (q_empty, r_only) = qr(&a, QrMode::R)?;
            assert_eq!(q_empty.dims(), &[0]);
            assert_eq!(r_only.dims(), &[3, 3]);
            assert_close_f64(
                "qr_r.match",
                &r_only.to_f64_vec()?,
                &r_red.to_f64_vec()?,
                tol,
            );

            // Wide 3x4 matrix
            let w_vals = vec![
                -1.5, 0.7, 2.1, -0.4, //
                0.8, 1.9, -1.2, 0.6, //
                1.1, -0.5, 0.9, 2.3,
            ];
            let w = make_tensor(&w_vals, &[3, 4], dtype)?;
            let (qw, rw) = qr(&w, QrMode::Reduced)?;
            assert_eq!(qw.dims(), &[3, 3]);
            assert_eq!(rw.dims(), &[3, 4]);
            assert_close_f64(
                "qr_wide.recon",
                &qw.matmul(&rw)?.to_f64_vec()?,
                &w_vals,
                tol,
            );

            // Batched [2, 3, 3]
            let b_vals = well_conditioned_2x3x3();
            let b = make_tensor(&b_vals, &[2, 3, 3], dtype)?;
            let (qb, rb) = qr(&b, QrMode::Reduced)?;
            assert_eq!(qb.dims(), &[2, 3, 3]);
            assert_eq!(rb.dims(), &[2, 3, 3]);
            assert_close_f64(
                "qr_batch.recon",
                &qb.matmul(&rb)?.to_f64_vec()?,
                &b_vals,
                tol,
            );
            assert_close_f64(
                "qr_batch.ortho",
                &qb.transpose(-2, -1)?.matmul(&qb)?.to_f64_vec()?,
                &identity_vec(2, 3),
                tol,
            );
        }
        Ok(())
    }

    #[test]
    fn qr_gradcheck_f64() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // Tall 4x3 Reduced
        let a_tall = Tensor::from_f64(
            &[
                1.3, -0.7, 0.4, //
                0.6, 1.9, -0.8, //
                -0.5, 0.4, 2.2, //
                0.9, -1.1, 0.7,
            ],
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (q, r) = qr(&xs[0], QrMode::Reduced)?;
                q.mul(&q)?
                    .sum_dims(&[], false)?
                    .add(&r.sum_dims(&[], false)?)
            },
            &[&a_tall],
            cfg,
        )?;

        // Square batched [2, 3, 3] Complete
        let a_batch = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (q, r) = qr(&xs[0], QrMode::Complete)?;
                q.add(&r)
            },
            &[&a_batch],
            cfg,
        )?;

        // Wide 2x4 Reduced
        let a_wide = Tensor::from_f64(
            &[1.2, -0.5, 0.8, 0.3, -0.4, 1.7, 0.6, -0.9],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (q, r) = qr(&xs[0], QrMode::Reduced)?;
                let q_term = q.matmul(&r)?;
                q_term.add(&r)
            },
            &[&a_wide],
            cfg,
        )?;

        // Error contracts: Complete with M > N and mode R reject backward
        let (qc, rc) = qr(&a_tall, QrMode::Complete)?;
        let err_comp = qc
            .sum_dims(&[], false)?
            .add(&rc.sum_dims(&[], false)?)?
            .backward();
        assert!(matches!(err_comp, Err(FireError::InvalidArgument(_))));

        let (_, rr) = qr(&a_tall, QrMode::R)?;
        let err_r = rr.sum_dims(&[], false)?.backward();
        assert!(matches!(err_r, Err(FireError::InvalidArgument(_))));

        Ok(())
    }

    #[test]
    fn svd_and_svdvals_f32_f64_batched_tall_wide() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };

            // Tall 4x2 (reduced and full)
            let tall_vals = vec![1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1];
            let tall = make_tensor(&tall_vals, &[4, 2], dtype)?;
            let (u, s, vh) = svd(&tall, false)?;
            assert_eq!(u.dims(), &[4, 2]);
            assert_eq!(s.dims(), &[2]);
            assert_eq!(vh.dims(), &[2, 2]);
            let s_vec = s.to_f64_vec()?;
            assert!(s_vec[0] >= s_vec[1] && s_vec[1] >= 0.0);
            let recon = u.mul(&s.unsqueeze(-2)?)?.matmul(&vh)?;
            assert_close_f64("svd_tall.recon", &recon.to_f64_vec()?, &tall_vals, tol);
            assert_close_f64(
                "svd_tall.u_ortho",
                &u.transpose(-2, -1)?.matmul(&u)?.to_f64_vec()?,
                &identity_vec(1, 2),
                tol,
            );
            assert_close_f64(
                "svd_tall.vh_ortho",
                &vh.matmul(&vh.transpose(-2, -1)?)?.to_f64_vec()?,
                &identity_vec(1, 2),
                tol,
            );

            let (uf, sf, vhf) = svd(&tall, true)?;
            assert_eq!(uf.dims(), &[4, 4]);
            assert_eq!(sf.dims(), &[2]);
            assert_eq!(vhf.dims(), &[2, 2]);
            assert_close_f64(
                "svd_tall_full.u_ortho",
                &uf.transpose(-2, -1)?.matmul(&uf)?.to_f64_vec()?,
                &identity_vec(1, 4),
                tol,
            );
            assert_close_f64("svdvals_match", &svdvals(&tall)?.to_f64_vec()?, &s_vec, tol);

            // Wide 2x4 (reduced and full)
            let wide_vals = vec![1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9];
            let wide = make_tensor(&wide_vals, &[2, 4], dtype)?;
            let (uw, sw, vhw) = svd(&wide, false)?;
            assert_eq!(uw.dims(), &[2, 2]);
            assert_eq!(sw.dims(), &[2]);
            assert_eq!(vhw.dims(), &[2, 4]);
            let recon_w = uw.mul(&sw.unsqueeze(-2)?)?.matmul(&vhw)?;
            assert_close_f64("svd_wide.recon", &recon_w.to_f64_vec()?, &wide_vals, tol);
            let (_, _, vhw_full) = svd(&wide, true)?;
            assert_eq!(vhw_full.dims(), &[4, 4]);
            assert_close_f64(
                "svd_wide_full.vh_ortho",
                &vhw_full
                    .matmul(&vhw_full.transpose(-2, -1)?)?
                    .to_f64_vec()?,
                &identity_vec(1, 4),
                tol,
            );

            // Batched [2, 3, 3]
            let b_vals = well_conditioned_2x3x3();
            let b = make_tensor(&b_vals, &[2, 3, 3], dtype)?;
            let (ub, sb, vhb) = svd(&b, false)?;
            assert_eq!(ub.dims(), &[2, 3, 3]);
            assert_eq!(sb.dims(), &[2, 3]);
            assert_eq!(vhb.dims(), &[2, 3, 3]);
            let recon_b = ub.mul(&sb.unsqueeze(-2)?)?.matmul(&vhb)?;
            assert_close_f64("svd_batch.recon", &recon_b.to_f64_vec()?, &b_vals, tol);

            // Rank-deficient matrix (exact 0 singular value)
            let rd = make_tensor(
                &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
                &[3, 3],
                dtype,
            )?;
            let (urd, srd, vhrd) = svd(&rd, false)?;
            let srd_v = srd.to_f64_vec()?;
            assert!((srd_v[0] - 14.0).abs() < tol * 10.0);
            assert!(srd_v[1].abs() < tol * 10.0);
            assert!(srd_v[2].abs() < tol * 10.0);
            assert_close_f64(
                "svd_rank1.u_ortho",
                &urd.transpose(-2, -1)?.matmul(&urd)?.to_f64_vec()?,
                &identity_vec(1, 3),
                tol,
            );
            assert_close_f64(
                "svd_rank1.recon",
                &urd.mul(&srd.unsqueeze(-2)?)?.matmul(&vhrd)?.to_f64_vec()?,
                &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
                tol * 10.0,
            );
        }
        Ok(())
    }

    #[test]
    fn svd_and_svdvals_gradcheck_f64() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // Batched square [2, 3, 3]: full U, S, Vh gradients
        let a_sq = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (u, s, vh) = svd(&xs[0], false)?;
                let u_sq = u.mul(&u)?.sum_dims(&[], false)?;
                let s_sum = s.sum_dims(&[], false)?;
                let v_sq = vh.mul(&vh)?.sum_dims(&[], false)?;
                u_sq.add(&s_sum)?.add(&v_sq)
            },
            &[&a_sq],
            cfg,
        )?;

        // Tall 4x2: tests (I - U U^T) gU S^{-1} V^T term
        let a_tall = Tensor::from_f64(
            &[1.4, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.2],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (u, s, vh) = svd(&xs[0], false)?;
                let w = Tensor::from_f64(
                    &[0.3, -0.7, 0.5, 0.2, -0.4, 0.8, 0.6, -0.1],
                    &[4, 2],
                    Device::Cpu,
                )?;
                u.mul(&w)?
                    .sum_dims(&[], false)?
                    .add(&s.sum_dims(&[], false)?)?
                    .add(&vh.sum_dims(&[], false)?)
            },
            &[&a_tall],
            cfg,
        )?;

        // Wide 2x4: tests U S^{-1} gVh (I - V V^T) term
        let a_wide = Tensor::from_f64(
            &[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (u, s, vh) = svd(&xs[0], false)?;
                let w = Tensor::from_f64(
                    &[0.2, -0.5, 0.7, -0.3, 0.6, 0.1, -0.8, 0.4],
                    &[2, 4],
                    Device::Cpu,
                )?;
                vh.mul(&w)?
                    .sum_dims(&[], false)?
                    .add(&s.sum_dims(&[], false)?)?
                    .add(&u.sum_dims(&[], false)?)
            },
            &[&a_wide],
            cfg,
        )?;

        // svdvals gradient check + degenerate/zero singular value safety (no NaN!)
        gradcheck(|xs| svdvals(&xs[0]), &[&a_sq], cfg)?;

        let deg = Tensor::from_f64(
            &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (_, s_deg, _) = svd(&deg, false)?;
        s_deg.sum_dims(&[], false)?.backward()?;
        let g_deg = deg.grad().expect("deg grad").to_f64_vec()?;
        assert!(
            g_deg.iter().all(|v| v.is_finite()),
            "expected finite grad for degenerate S, got {g_deg:?}"
        );

        Ok(())
    }

    #[test]
    fn cholesky_f32_f64_batched_gradcheck_and_errors() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let vals = spd_2x3x3();
            let a = make_tensor(&vals, &[2, 3, 3], dtype)?;

            let l = cholesky(&a, false)?;
            assert_eq!(l.dims(), &[2, 3, 3]);
            assert_close_f64(
                "cholesky_lower.recon",
                &l.matmul(&l.transpose(-2, -1)?)?.to_f64_vec()?,
                &vals,
                tol,
            );

            let u = cholesky(&a, true)?;
            assert_close_f64(
                "cholesky_upper.recon",
                &u.transpose(-2, -1)?.matmul(&u)?.to_f64_vec()?,
                &vals,
                tol,
            );
            assert_close_f64(
                "cholesky_upper_eq_lt",
                &u.to_f64_vec()?,
                &l.transpose(-2, -1)?.to_f64_vec()?,
                tol,
            );
        }

        // Gradcheck on symmetric parameterization 0.5 * (X + X^T) for upper=false and upper=true
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(&spd_2x3x3(), &[2, 3, 3], Device::Cpu)?.with_requires_grad(true);
        for upper in [false, true] {
            gradcheck(
                |xs| {
                    let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
                    let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
                    cholesky(&sym, upper)
                },
                &[&x],
                cfg,
            )?;
        }

        // Error contracts: non-PD and non-square
        let non_pd = Tensor::from_f64(&[1.0, 2.0, 2.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            cholesky(&non_pd, false),
            Err(FireError::InvalidArgument(_))
        ));
        let non_sq = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[2, 3], Device::Cpu)?;
        assert!(matches!(
            cholesky(&non_sq, false),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn lu_lu_factor_lu_solve_f32_f64_and_gradcheck() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a_vals = well_conditioned_2x3x3();
            let a = make_tensor(&a_vals, &[2, 3, 3], dtype)?;
            let (p, l, u) = lu(&a)?;
            assert_eq!(p.dims(), &[2, 3, 3]);
            assert_eq!(l.dims(), &[2, 3, 3]);
            assert_eq!(u.dims(), &[2, 3, 3]);
            let recon = p.matmul(&l)?.matmul(&u)?;
            assert_close_f64("lu.recon", &recon.to_f64_vec()?, &a_vals, tol);

            // Rectangular 4x3 LU
            let rect_vals = vec![
                0.2, 1.5, -0.4, //
                2.1, -0.7, 0.8, //
                -1.3, 0.4, 1.9, //
                0.6, 1.1, -0.9,
            ];
            let rect = make_tensor(&rect_vals, &[4, 3], dtype)?;
            let (pr, lr, ur) = lu(&rect)?;
            assert_eq!(pr.dims(), &[4, 4]);
            assert_eq!(lr.dims(), &[4, 3]);
            assert_eq!(ur.dims(), &[3, 3]);
            assert_close_f64(
                "lu_rect.recon",
                &pr.matmul(&lr)?.matmul(&ur)?.to_f64_vec()?,
                &rect_vals,
                tol,
            );

            // lu_factor + lu_solve for all 4 (left, adjoint) combinations
            let (lu_fac, pivs) = lu_factor(&a)?;
            assert_eq!(pivs.dtype(), DType::I32);
            assert_eq!(pivs.dims(), &[2, 3]);
            let b_left = make_tensor(
                &[
                    1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
                ],
                &[2, 3, 2],
                dtype,
            )?;
            for adjoint in [false, true] {
                let x = lu_solve(&lu_fac, &pivs, &b_left, true, adjoint)?;
                let lhs = if adjoint {
                    a.transpose(-2, -1)?.matmul(&x)?
                } else {
                    a.matmul(&x)?
                };
                assert_close_f64(
                    "lu_solve_left",
                    &lhs.to_f64_vec()?,
                    &b_left.to_f64_vec()?,
                    tol,
                );
            }
            let b_right = make_tensor(
                &[
                    1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
                ],
                &[2, 2, 3],
                dtype,
            )?;
            for adjoint in [false, true] {
                let x = lu_solve(&lu_fac, &pivs, &b_right, false, adjoint)?;
                let lhs = if adjoint {
                    x.matmul(&a.transpose(-2, -1)?)?
                } else {
                    x.matmul(&a)?
                };
                assert_close_f64(
                    "lu_solve_right",
                    &lhs.to_f64_vec()?,
                    &b_right.to_f64_vec()?,
                    tol,
                );
            }
        }

        // Gradcheck for lu (square + rectangular) and lu_solve
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |xs| {
                let (_, l, u) = lu(&xs[0])?;
                l.add(&u)
            },
            &[&a],
            cfg,
        )?;

        let (lu_raw, pivs) = lu_factor(&a.detach())?;
        let lu_in = lu_raw.with_requires_grad(true);
        let b_in = Tensor::from_f64(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        for adjoint in [false, true] {
            gradcheck(
                |xs| lu_solve(&xs[0], &xs[1], &xs[2], true, adjoint),
                &[&lu_in, &pivs, &b_in],
                cfg,
            )?;
        }
        Ok(())
    }

    #[test]
    fn solve_and_solve_triangular_f32_f64_gradcheck_and_errors() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
            let b_mat = make_tensor(
                &[
                    1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
                ],
                &[2, 3, 2],
                dtype,
            )?;
            let x_mat = solve(&a, &b_mat)?;
            assert_eq!(x_mat.dims(), &[2, 3, 2]);
            assert_close_f64(
                "solve_mat",
                &a.matmul(&x_mat)?.to_f64_vec()?,
                &b_mat.to_f64_vec()?,
                tol,
            );

            // Vector RHS [2, 3] and broadcasted 1D vector RHS [3]
            let b_vec = make_tensor(&[1.0, -0.5, 2.0, -1.5, 0.8, 1.2], &[2, 3], dtype)?;
            let x_vec = solve(&a, &b_vec)?;
            assert_eq!(x_vec.dims(), &[2, 3]);
            assert_close_f64(
                "solve_vec",
                &a.matmul(&x_vec.unsqueeze(-1)?)?
                    .squeeze_dim(-1)?
                    .to_f64_vec()?,
                &b_vec.to_f64_vec()?,
                tol,
            );

            let b_1d = make_tensor(&[1.0, -2.0, 0.5], &[3], dtype)?;
            let x_1d = solve(&a, &b_1d)?;
            assert_eq!(x_1d.dims(), &[2, 3]);
            assert_close_f64(
                "solve_1d_bcast",
                &a.matmul(&x_1d.unsqueeze(-1)?)?
                    .squeeze_dim(-1)?
                    .to_f64_vec()?,
                &[1.0, -2.0, 0.5, 1.0, -2.0, 0.5],
                tol,
            );
        }

        // Gradcheck for solve (matrix and vector RHS)
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        let b_mat = Tensor::from_f64(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| solve(&xs[0], &xs[1]), &[&a, &b_mat], cfg)?;

        let b_vec = Tensor::from_f64(&[1.0, -0.5, 2.0, -1.5, 0.8, 1.2], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|xs| solve(&xs[0], &xs[1]), &[&a, &b_vec], cfg)?;

        // Gradcheck for solve_triangular across ALL 8 (upper, left, unitriangular) combinations
        let tri_a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        let tri_b_l = Tensor::from_f64(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let tri_b_r = Tensor::from_f64(
            &[
                1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.7, 1.4, -0.3, 2.2, 0.1, -1.5,
            ],
            &[2, 2, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        for upper in [false, true] {
            for left in [true, false] {
                for unitriangular in [false, true] {
                    let b_use = if left { &tri_b_l } else { &tri_b_r };
                    gradcheck(
                        |xs| solve_triangular(&xs[0], &xs[1], upper, left, unitriangular),
                        &[&tri_a, b_use],
                        cfg,
                    )?;
                }
            }
        }

        // Singular error contract
        let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
        let rhs = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        assert!(matches!(
            solve(&sing, &rhs),
            Err(FireError::InvalidArgument(_))
        ));

        let zero_diag = Tensor::from_f64(&[1.0, 0.0, 2.0, 0.0], &[2, 2], Device::Cpu)?;
        let rhs2 = Tensor::from_f64(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
        assert!(matches!(
            solve_triangular(&zero_diag, &rhs2, false, true, false),
            Err(FireError::InvalidArgument(_))
        ));

        Ok(())
    }

    #[test]
    fn inv_and_pinv_f32_f64_gradcheck_and_errors() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
            let inv_a = inv(&a)?;
            assert_close_f64(
                "inv.a_inva",
                &a.matmul(&inv_a)?.to_f64_vec()?,
                &identity_vec(2, 3),
                tol,
            );

            // Tall 4x2 pseudoinverse: A^+ @ A == I_2
            let tall = make_tensor(&[1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1], &[4, 2], dtype)?;
            let pt = pinv(&tall, None, None, None)?;
            assert_eq!(pt.dims(), &[2, 4]);
            assert_close_f64(
                "pinv_tall.left_inv",
                &pt.matmul(&tall)?.to_f64_vec()?,
                &identity_vec(1, 2),
                tol,
            );

            // Wide 2x4 pseudoinverse: A @ A^+ == I_2
            let wide = make_tensor(&[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9], &[2, 4], dtype)?;
            let pw = pinv(&wide, None, None, None)?;
            assert_eq!(pw.dims(), &[4, 2]);
            assert_close_f64(
                "pinv_wide.right_inv",
                &wide.matmul(&pw)?.to_f64_vec()?,
                &identity_vec(1, 2),
                tol,
            );

            // Rank-deficient Moore-Penrose identity: A @ A^+ @ A == A and A^+ @ A @ A^+ == A^+
            let rd = make_tensor(&[1.0, 2.0, 2.0, 4.0], &[2, 2], dtype)?;
            let prd = pinv(&rd, None, None, None)?;
            assert_close_f64(
                "pinv_rd.mp1",
                &rd.matmul(&prd)?.matmul(&rd)?.to_f64_vec()?,
                &[1.0, 2.0, 2.0, 4.0],
                tol * 10.0,
            );
            assert_close_f64(
                "pinv_rd.mp2",
                &prd.matmul(&rd)?.matmul(&prd)?.to_f64_vec()?,
                &prd.to_f64_vec()?,
                tol * 10.0,
            );
        }

        // Gradcheck for inv and pinv (square, tall, wide)
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|xs| inv(&xs[0]), &[&a], cfg)?;
        gradcheck(|xs| pinv(&xs[0], None, None, None), &[&a], cfg)?;

        let tall = Tensor::from_f64(
            &[1.2, -0.5, 0.7, 1.8, -0.9, 0.4, 0.3, -1.1],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| pinv(&xs[0], None, None, None), &[&tall], cfg)?;

        let wide = Tensor::from_f64(
            &[1.5, -0.3, 0.8, 0.2, -0.6, 1.4, -0.7, 0.9],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(|xs| pinv(&xs[0], None, None, None), &[&wide], cfg)?;

        // Singular inv error contract
        let sing = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(inv(&sing), Err(FireError::InvalidArgument(_))));
        Ok(())
    }

    #[test]
    fn eigh_and_eigvalsh_f32_f64_uplo_and_gradcheck() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let vals = spd_2x3x3();
            let a = make_tensor(&vals, &[2, 3, 3], dtype)?;
            let (w, v) = eigh(&a, 'L')?;
            assert_eq!(w.dims(), &[2, 3]);
            assert_eq!(v.dims(), &[2, 3, 3]);

            // Ascending order per batch
            let wv = w.to_f64_vec()?;
            assert!(wv[0] <= wv[1] && wv[1] <= wv[2]);
            assert!(wv[3] <= wv[4] && wv[4] <= wv[5]);

            // A == V @ diag(w) @ V^T and V^T @ V == I
            let recon = v.mul(&w.unsqueeze(-2)?)?.matmul(&v.transpose(-2, -1)?)?;
            assert_close_f64("eigh.recon", &recon.to_f64_vec()?, &vals, tol);
            assert_close_f64(
                "eigh.ortho",
                &v.transpose(-2, -1)?.matmul(&v)?.to_f64_vec()?,
                &identity_vec(2, 3),
                tol,
            );
            assert_close_f64(
                "eigvalsh.match",
                &eigvalsh(&a, 'L')?.to_f64_vec()?,
                &wv,
                tol,
            );

            // Verify UPLO='L' ignores upper triangle and UPLO='U' ignores lower triangle
            let asym = make_tensor(
                &[
                    3.0, 99.0, -88.0, //
                    0.5, 2.0, 77.0, //
                    -0.4, 0.3, 4.0,
                ],
                &[3, 3],
                dtype,
            )?;
            let (wl, vl) = eigh(&asym, 'L')?;
            let recon_l = vl.mul(&wl.unsqueeze(-2)?)?.matmul(&vl.transpose(-2, -1)?)?;
            let expected_sym_l = vec![3.0, 0.5, -0.4, 0.5, 2.0, 0.3, -0.4, 0.3, 4.0];
            assert_close_f64("eigh_uplo_L", &recon_l.to_f64_vec()?, &expected_sym_l, tol);

            let (wu, vu) = eigh(&asym.transpose(0, 1)?, 'U')?;
            assert_close_f64("eigh_uplo_U_w", &wu.to_f64_vec()?, &wl.to_f64_vec()?, tol);
            let recon_u = vu.mul(&wu.unsqueeze(-2)?)?.matmul(&vu.transpose(-2, -1)?)?;
            assert_close_f64("eigh_uplo_U", &recon_u.to_f64_vec()?, &expected_sym_l, tol);
        }

        // Gradcheck for eigh (both w and V) and eigvalsh on symmetric parameterization
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(&spd_2x3x3(), &[2, 3, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
                let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
                let (w, v) = eigh(&sym, 'L')?;
                let v_term = v.mul(&v)?.sum_dims(&[], false)?;
                w.sum_dims(&[], false)?.add(&v_term)
            },
            &[&x],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let half = Tensor::full_with_dtype(&[1], 0.5, DType::F64, Device::Cpu)?;
                let sym = xs[0].add(&xs[0].transpose(-2, -1)?)?.mul(&half)?;
                eigvalsh(&sym, 'U')
            },
            &[&x],
            cfg,
        )?;

        // Invalid uplo error contract
        let a = Tensor::from_f64(&[1.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(eigh(&a, 'X'), Err(FireError::InvalidArgument(_))));
        Ok(())
    }

    #[test]
    fn det_and_slogdet_f32_f64_singular_and_gradcheck() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a = make_tensor(&well_conditioned_2x3x3(), &[2, 3, 3], dtype)?;
            let d = det(&a)?;
            let (s, lad) = slogdet(&a)?;
            assert_eq!(d.dims(), &[2]);
            assert_eq!(s.dims(), &[2]);
            assert_eq!(lad.dims(), &[2]);

            let d_v = d.to_f64_vec()?;
            let s_v = s.to_f64_vec()?;
            let lad_v = lad.to_f64_vec()?;
            for i in 0..2 {
                assert!((s_v[i] * lad_v[i].exp() - d_v[i]).abs() < tol * d_v[i].abs().max(1.0));
            }

            // Singular matrix: det == 0, slogdet == (0, -inf)
            let sing = make_tensor(&[1.0, 2.0, 2.0, 4.0], &[2, 2], dtype)?;
            assert_eq!(det(&sing)?.to_f64_vec()?, vec![0.0]);
            let (ss, sl) = slogdet(&sing)?;
            assert_eq!(ss.to_f64_vec()?, vec![0.0]);
            assert_eq!(sl.to_f64_vec()?, vec![f64::NEG_INFINITY]);
        }

        // Gradcheck for non-singular det, rank-(n-1) singular det (adjugate!), and slogdet
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|xs| det(&xs[0]), &[&a], cfg)?;
        gradcheck(|xs| Ok(slogdet(&xs[0])?.1), &[&a], cfg)?;

        // Singular rank-1 2x2 matrix: det([[a, b], [c, d]]) = ad - bc
        // At [[1, 2], [2, 4]], grad = [[4, -2], [-2, 1]]!
        let sing =
            Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| det(&xs[0]), &[&sing], cfg)?;
        let g_sing = grad(&[&det(&sing)?], &[&sing], None, false, false)?[0]
            .clone()
            .expect("singular det grad");
        assert_close_f64(
            "det_sing.adj",
            &g_sing.to_f64_vec()?,
            &[4.0, -2.0, -2.0, 1.0],
            1e-12,
        );

        // Higher-order create_graph=true on det
        let a2 =
            Tensor::from_f64(&[2.0, 1.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let d2 = det(&a2)?;
        let g1 = grad_ext(&[d2], std::slice::from_ref(&a2), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert_close_f64("det.g1", &g1.to_f64_vec()?, &[4.0, -3.0, -1.0, 2.0], 1e-12);
        let w = Tensor::from_f64(&[1.0, 0.0, 0.0, 0.0], &[2, 2], Device::Cpu)?;
        // d(g1[0,0])/dA = d(A[1,1])/dA = [[0, 0], [0, 1]]
        let g2 = grad_ext(
            &[g1.mul(&w)?.sum_dims(&[], false)?],
            &[a2],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_close_f64("det.g2", &g2.to_f64_vec()?, &[0.0, 0.0, 0.0, 1.0], 1e-11);

        Ok(())
    }

    #[test]
    fn matrix_norm_and_cond_f32_f64_and_gradcheck() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a = make_tensor(&[1.0, -2.0, 3.0, -4.0], &[2, 2], dtype)?;
            let sv = svdvals(&a)?.to_f64_vec()?;

            assert_close_f64(
                "norm.fro",
                &matrix_norm(&a, MatrixNormOrd::Fro, (-2, -1), false)?.to_f64_vec()?,
                &[30.0f64.sqrt()],
                tol,
            );
            assert_close_f64(
                "norm.nuc",
                &matrix_norm(&a, MatrixNormOrd::Nuc, (-2, -1), false)?.to_f64_vec()?,
                &[sv[0] + sv[1]],
                tol,
            );
            assert_close_f64(
                "norm.two",
                &matrix_norm(&a, MatrixNormOrd::Two, (-2, -1), false)?.to_f64_vec()?,
                &[sv[0]],
                tol,
            );
            assert_close_f64(
                "norm.neg_two",
                &matrix_norm(&a, MatrixNormOrd::NegTwo, (-2, -1), false)?.to_f64_vec()?,
                &[sv[1]],
                tol,
            );
            // Col L1 sums: |1|+|3|=4, |-2|+|-4|=6 -> One=6, NegOne=4
            assert_close_f64(
                "norm.one",
                &matrix_norm(&a, MatrixNormOrd::One, (-2, -1), false)?.to_f64_vec()?,
                &[6.0],
                tol,
            );
            assert_close_f64(
                "norm.neg_one",
                &matrix_norm(&a, MatrixNormOrd::NegOne, (-2, -1), false)?.to_f64_vec()?,
                &[4.0],
                tol,
            );
            // Row L1 sums: |1|+|-2|=3, |3|+|-4|=7 -> Inf=7, NegInf=3
            assert_close_f64(
                "norm.inf",
                &matrix_norm(&a, MatrixNormOrd::Inf, (-2, -1), false)?.to_f64_vec()?,
                &[7.0],
                tol,
            );
            assert_close_f64(
                "norm.neg_inf",
                &matrix_norm(&a, MatrixNormOrd::NegInf, (-2, -1), false)?.to_f64_vec()?,
                &[3.0],
                tol,
            );

            // Condition numbers
            assert_close_f64(
                "cond.2",
                &cond(&a, None)?.to_f64_vec()?,
                &[sv[0] / sv[1]],
                tol * 10.0,
            );
            assert_close_f64(
                "cond.-2",
                &cond(&a, Some(MatrixNormOrd::NegTwo))?.to_f64_vec()?,
                &[sv[1] / sv[0]],
                tol * 10.0,
            );
            // A^-1 = [[-2, 1], [-1.5, 0.5]], ||A||_1 = 6, ||A^-1||_1 = max(3.5, 1.5) = 3.5 => 21
            assert_close_f64(
                "cond.1",
                &cond(&a, Some(MatrixNormOrd::One))?.to_f64_vec()?,
                &[21.0],
                tol * 10.0,
            );
            // ||A||_inf = 7, ||A^-1||_inf = max(3, 2) = 3 => 21
            assert_close_f64(
                "cond.inf",
                &cond(&a, Some(MatrixNormOrd::Inf))?.to_f64_vec()?,
                &[21.0],
                tol * 10.0,
            );
        }

        // Batched keepdim + non-adjacent dims
        let b = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?;
        let n_keep = matrix_norm(&b, MatrixNormOrd::Nuc, (1, 2), true)?;
        assert_eq!(n_keep.dims(), &[2, 1, 1]);

        // Gradcheck across all 8 matrix norms + cond
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&well_conditioned_2x3x3(), &[2, 3, 3], Device::Cpu)?
            .with_requires_grad(true);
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
            gradcheck(|xs| matrix_norm(&xs[0], ord, (-2, -1), false), &[&a], cfg)?;
        }
        gradcheck(|xs| cond(&xs[0], None), &[&a], cfg)?;
        gradcheck(|xs| cond(&xs[0], Some(MatrixNormOrd::Fro)), &[&a], cfg)?;
        Ok(())
    }

    #[test]
    fn lstsq_over_under_rank_deficient_and_gradcheck() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-11 } else { 1e-4 };

            // 1. Overdetermined 4x2 full rank: normal equations A^T (A X - B) == 0
            let a_over = make_tensor(&[1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0], &[4, 2], dtype)?;
            let b_over = make_tensor(&[1.1, 1.9, 3.2, 3.8], &[4], dtype)?;
            let res_over = lstsq(&a_over, &b_over, None)?;
            assert_eq!(res_over.solution.dims(), &[2]);
            assert_eq!(res_over.residuals.dims(), &[] as &[usize]);
            assert_eq!(res_over.rank.dtype(), DType::I64);
            assert_eq!(res_over.rank.item_i64()?, 2);
            assert_eq!(res_over.singular_values.dims(), &[2]);

            let r_vec = a_over
                .matmul(&res_over.solution.unsqueeze(-1)?)?
                .squeeze_dim(-1)?
                .sub(&b_over)?;
            let normal = a_over.transpose(0, 1)?.matmul(&r_vec.unsqueeze(-1)?)?;
            assert_close_f64("lstsq_over.normal", &normal.to_f64_vec()?, &[0.0, 0.0], tol);
            let exp_res = r_vec.mul(&r_vec)?.sum_dims(&[], false)?.to_f64_vec()?;
            assert_close_f64(
                "lstsq_over.residuals",
                &res_over.residuals.to_f64_vec()?,
                &exp_res,
                tol,
            );

            // 2. Underdetermined 2x4: minimum-norm exact fit A X == B, residuals empty [0]
            let a_under = make_tensor(&[1.0, 2.0, -1.0, 0.5, 0.5, -1.0, 2.0, 1.5], &[2, 4], dtype)?;
            let b_under = make_tensor(&[3.0, -1.0, 2.0, 4.0], &[2, 2], dtype)?;
            let res_under = lstsq(&a_under, &b_under, None)?;
            assert_eq!(res_under.solution.dims(), &[4, 2]);
            assert_eq!(res_under.residuals.dims(), &[0]);
            assert_eq!(res_under.rank.item_i64()?, 2);
            assert_close_f64(
                "lstsq_under.fit",
                &a_under.matmul(&res_under.solution)?.to_f64_vec()?,
                &b_under.to_f64_vec()?,
                tol,
            );

            // 3. Rank-deficient 3x2 (col2 = 2 * col1): rank == 1, residuals empty [0]
            let a_rd = make_tensor(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], dtype)?;
            let b_rd = make_tensor(&[5.0, 10.0, 15.0], &[3], dtype)?;
            let res_rd = lstsq(&a_rd, &b_rd, None)?;
            assert_eq!(res_rd.rank.item_i64()?, 1);
            assert_eq!(res_rd.residuals.dims(), &[0]);
            // Minimum-norm solution to x1 + 2*x2 = 5 is x = [1, 2]
            assert_close_f64(
                "lstsq_rd.min_norm",
                &res_rd.solution.to_f64_vec()?,
                &[1.0, 2.0],
                tol,
            );
        }

        // Gradcheck for lstsq (solution + residuals)
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(
            &[1.0, 0.5, 0.8, 1.7, -0.4, 1.2, 0.9, -0.6],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b = Tensor::from_f64(
            &[1.1, -0.4, 2.3, 0.7, -1.2, 0.9, 0.5, 1.4],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let r = lstsq(&xs[0], &xs[1], None)?;
                r.solution
                    .sum_dims(&[], false)?
                    .add(&r.residuals.sum_dims(&[], false)?)
            },
            &[&a, &b],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn kron_and_cross_f32_f64_gradcheck_and_errors() -> FireResult<()> {
        for dtype in [DType::F32, DType::F64] {
            let tol = if dtype == DType::F64 { 1e-12 } else { 1e-5 };
            let a = make_tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dtype)?;
            let b = make_tensor(&[0.0, 5.0, 6.0, 7.0], &[2, 2], dtype)?;
            let k = kron(&a, &b)?;
            assert_eq!(k.dims(), &[4, 4]);
            assert_close_f64(
                "kron_2x2",
                &k.to_f64_vec()?,
                &[
                    0.0, 5.0, 0.0, 10.0, //
                    6.0, 7.0, 12.0, 14.0, //
                    0.0, 15.0, 0.0, 20.0, //
                    18.0, 21.0, 24.0, 28.0,
                ],
                tol,
            );

            // Different ranks: [2, 2] kron [3] -> [2, 6]
            let v = make_tensor(&[1.0, -1.0, 2.0], &[3], dtype)?;
            let kv = kron(&a, &v)?;
            assert_eq!(kv.dims(), &[2, 6]);
            assert_close_f64(
                "kron_mixed_rank",
                &kv.to_f64_vec()?,
                &[
                    1.0, -1.0, 2.0, 2.0, -2.0, 4.0, 3.0, -3.0, 6.0, 4.0, -4.0, 8.0,
                ],
                tol,
            );

            // Cross product with broadcasting: [2, 3] x [1, 3]
            let u = make_tensor(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], dtype)?;
            let w = make_tensor(&[0.0, 1.0, 0.0], &[1, 3], dtype)?;
            let c = cross(&u, &w, -1)?;
            assert_eq!(c.dims(), &[2, 3]);
            assert_close_f64(
                "cross_bcast",
                &c.to_f64_vec()?,
                &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                tol,
            );
        }

        // Gradcheck for kron and cross
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&[1.2, -0.5, 0.7, 2.1], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let b = Tensor::from_f64(&[-0.3, 1.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| kron(&xs[0], &xs[1]), &[&a, &b], cfg)?;

        let u = Tensor::from_f64(&[1.2, -0.7, 0.5, -0.4, 1.6, 0.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let v = Tensor::from_f64(&[0.8, 1.1, -0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| cross(&xs[0], &xs[1], -1), &[&u, &v], cfg)?;

        // Invalid cross dimension size != 3 error contract
        let bad = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            cross(&bad, &bad, -1),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn meta_device_shape_inference_all_ops() -> FireResult<()> {
        let a_sq = Tensor::zeros(&[2, 3, 3], DType::F32, Device::Meta)?;
        let a_tall = Tensor::zeros(&[2, 4, 3], DType::F64, Device::Meta)?;
        let b_mat = Tensor::zeros(&[2, 3, 2], DType::F32, Device::Meta)?;
        let b_vec = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
        let b_tall = Tensor::zeros(&[2, 4, 2], DType::F64, Device::Meta)?;

        let (q, r) = qr(&a_tall, QrMode::Reduced)?;
        assert_eq!(q.dims(), &[2, 4, 3]);
        assert_eq!(r.dims(), &[2, 3, 3]);
        let (qc, rc) = qr(&a_tall, QrMode::Complete)?;
        assert_eq!(qc.dims(), &[2, 4, 4]);
        assert_eq!(rc.dims(), &[2, 4, 3]);

        let (u, s, vh) = svd(&a_tall, false)?;
        assert_eq!(u.dims(), &[2, 4, 3]);
        assert_eq!(s.dims(), &[2, 3]);
        assert_eq!(vh.dims(), &[2, 3, 3]);
        assert_eq!(svdvals(&a_tall)?.dims(), &[2, 3]);

        assert_eq!(cholesky(&a_sq, false)?.dims(), &[2, 3, 3]);
        let (lu_f, pivs) = lu_factor(&a_sq)?;
        assert_eq!(lu_f.dims(), &[2, 3, 3]);
        assert_eq!(pivs.dims(), &[2, 3]);
        let (p, l, u_lu) = lu(&a_tall)?;
        assert_eq!(p.dims(), &[2, 4, 4]);
        assert_eq!(l.dims(), &[2, 4, 3]);
        assert_eq!(u_lu.dims(), &[2, 3, 3]);
        assert_eq!(
            lu_solve(&lu_f, &pivs, &b_mat, true, false)?.dims(),
            &[2, 3, 2]
        );

        assert_eq!(solve(&a_sq, &b_mat)?.dims(), &[2, 3, 2]);
        assert_eq!(solve(&a_sq, &b_vec)?.dims(), &[2, 3]);
        assert_eq!(
            solve_triangular(&a_sq, &b_mat, true, true, false)?.dims(),
            &[2, 3, 2]
        );
        assert_eq!(inv(&a_sq)?.dims(), &[2, 3, 3]);
        assert_eq!(pinv(&a_tall, None, None, None)?.dims(), &[2, 3, 4]);

        let (w, v) = eigh(&a_sq, 'L')?;
        assert_eq!(w.dims(), &[2, 3]);
        assert_eq!(v.dims(), &[2, 3, 3]);
        assert_eq!(eigvalsh(&a_sq, 'U')?.dims(), &[2, 3]);

        assert_eq!(det(&a_sq)?.dims(), &[2]);
        let (sg, lad) = slogdet(&a_sq)?;
        assert_eq!(sg.dims(), &[2]);
        assert_eq!(lad.dims(), &[2]);

        assert_eq!(
            matrix_norm(&a_sq, MatrixNormOrd::Fro, (-2, -1), false)?.dims(),
            &[2]
        );
        assert_eq!(
            matrix_norm(&a_sq, MatrixNormOrd::Nuc, (-2, -1), true)?.dims(),
            &[2, 1, 1]
        );
        assert_eq!(cond(&a_sq, None)?.dims(), &[2]);
        assert_eq!(cond(&a_sq, Some(MatrixNormOrd::Fro))?.dims(), &[2]);

        let ls = lstsq(&a_tall, &b_tall, None)?;
        assert_eq!(ls.solution.dims(), &[2, 3, 2]);
        assert_eq!(ls.residuals.dims(), &[2, 2]);
        assert_eq!(ls.rank.dims(), &[2]);
        assert_eq!(ls.singular_values.dims(), &[2, 3]);

        assert_eq!(kron(&a_sq, &b_mat)?.dims(), &[4, 9, 6]);
        let c1 = Tensor::zeros(&[2, 3], DType::F32, Device::Meta)?;
        let c2 = Tensor::zeros(&[1, 3], DType::F32, Device::Meta)?;
        assert_eq!(cross(&c1, &c2, -1)?.dims(), &[2, 3]);
        Ok(())
    }

    #[test]
    fn cond_preserves_nan_pinv_second_order_and_lstsq_negative_rcond() -> FireResult<()> {
        // 1) cond preserves genuine NaN inputs while still returning +Inf for singular non-NaN inputs.
        let mat_batch = Tensor::from_f64(
            &[
                1.0,
                2.0,
                2.0,
                4.0, // batch 0: singular -> +Inf
                1.0,
                f64::NAN,
                0.0,
                1.0, // batch 1: genuine NaN -> NaN
            ],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        for ord in [MatrixNormOrd::Fro, MatrixNormOrd::One, MatrixNormOrd::Inf] {
            let c = cond(&mat_batch, Some(ord))?.to_f64_vec()?;
            assert!(
                c[0].is_infinite() && c[0].is_sign_positive(),
                "cond({ord:?}) singular batch[0] should be +Inf, got {}",
                c[0]
            );
            assert!(
                c[1].is_nan(),
                "cond({ord:?}) NaN batch[1] must preserve NaN, got {}",
                c[1]
            );
        }

        // 2) PinvBackward 2nd-order create_graph=true propagates d(pinvA)/dA accurately (square, tall, wide).
        let cases: &[(&str, &[f64], &[usize])] = &[
            ("square", &[2.0, 0.5, -0.3, 1.8], &[2, 2]),
            ("tall", &[1.2, -0.5, 0.7, 1.8, -0.9, 0.4], &[3, 2]),
            ("wide", &[1.5, -0.3, 0.8, -0.6, 1.4, -0.7], &[2, 3]),
        ];
        let eps = 1e-6_f64;
        for &(label, vals, shape) in cases {
            let w_out: Vec<f64> = (0..vals.len())
                .map(|i| ((i as f64) * 0.53 + 0.2).cos())
                .collect();
            let v_in: Vec<f64> = (0..vals.len())
                .map(|i| ((i as f64) * 0.37 - 0.1).sin())
                .collect();
            let out_shape = [shape[1], shape[0]];
            let w_t = Tensor::from_f64(&w_out, &out_shape, Device::Cpu)?;
            let v_t = Tensor::from_f64(&v_in, shape, Device::Cpu)?;

            let a = Tensor::from_f64(vals, shape, Device::Cpu)?.with_requires_grad(true);
            let y = pinv(&a, None, None, None)?
                .mul(&w_t)?
                .sum_dims(&[], false)?;
            let g1 = grad_ext(&[y], std::slice::from_ref(&a), None, false, true, false)?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing pinv g1".into()))?;
            let g2 = grad_ext(
                &[g1.mul(&v_t)?.sum_dims(&[], false)?],
                std::slice::from_ref(&a),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing pinv g2".into()))?;

            let mut expected = vec![0.0_f64; vals.len()];
            for i in 0..vals.len() {
                let mut xp = vals.to_vec();
                let mut xm = vals.to_vec();
                xp[i] += eps;
                xm[i] -= eps;
                let ap = Tensor::from_f64(&xp, shape, Device::Cpu)?.with_requires_grad(true);
                let am = Tensor::from_f64(&xm, shape, Device::Cpu)?.with_requires_grad(true);
                let gp = grad_ext(
                    &[pinv(&ap, None, None, None)?
                        .mul(&w_t)?
                        .sum_dims(&[], false)?],
                    &[ap],
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .ok_or_else(|| FireError::InvalidArgument("missing pinv gp".into()))?
                    .to_f64_vec()?;
                let gm = grad_ext(
                    &[pinv(&am, None, None, None)?
                        .mul(&w_t)?
                        .sum_dims(&[], false)?],
                    &[am],
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .ok_or_else(|| FireError::InvalidArgument("missing pinv gm".into()))?
                    .to_f64_vec()?;
                let fp: f64 = gp.iter().zip(&v_in).map(|(p, v)| p * v).sum();
                let fm: f64 = gm.iter().zip(&v_in).map(|(m, v)| m * v).sum();
                expected[i] = (fp - fm) / (2.0 * eps);
            }
            assert_close_f64(
                &format!("pinv.g2.{label}"),
                &g2.to_f64_vec()?,
                &expected,
                1e-5,
            );
        }

        // 3) LstsqBackward normalizes negative rcond (e.g. -1.0) to default tolerance (matching rcond=None).
        let a_rd_neg = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let b_rd_neg =
            Tensor::from_f64(&[5.0, 10.0, 15.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let res_neg = lstsq(&a_rd_neg, &b_rd_neg, Some(-1.0))?;
        let grads_neg = grad_ext(
            &[res_neg.solution.sum_dims(&[], false)?],
            &[a_rd_neg, b_rd_neg],
            None,
            false,
            false,
            false,
        )?;

        let a_rd_def = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0, 3.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let b_rd_def =
            Tensor::from_f64(&[5.0, 10.0, 15.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let res_def = lstsq(&a_rd_def, &b_rd_def, None)?;
        let grads_def = grad_ext(
            &[res_def.solution.sum_dims(&[], false)?],
            &[a_rd_def, b_rd_def],
            None,
            false,
            false,
            false,
        )?;
        assert_close_f64(
            "lstsq.neg_rcond.ga",
            &grads_neg[0]
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing ga".into()))?
                .to_f64_vec()?,
            &grads_def[0]
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing ga def".into()))?
                .to_f64_vec()?,
            1e-12,
        );
        assert_close_f64(
            "lstsq.neg_rcond.gb",
            &grads_neg[1]
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing gb".into()))?
                .to_f64_vec()?,
            &grads_def[1]
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing gb def".into()))?
                .to_f64_vec()?,
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn inv_ex_create_graph_with_singular_batch_slice() -> FireResult<()> {
        // Batch 0: well-conditioned invertible 2x2 matrix.
        // Batch 1: singular 2x2 matrix (row 1 = 2 * row 0).
        let vals = [2.0f64, 0.5, -0.3, 1.8, 1.0, 2.0, 2.0, 4.0];
        let w = Tensor::from_f64(&[0.6, -0.4, 0.9, 1.2], &[1, 2, 2], Device::Cpu)?;
        let v = Tensor::from_f64(&[0.5, 0.8, -0.7, 0.3], &[1, 2, 2], Device::Cpu)?;

        let a = Tensor::from_f64(&vals, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
        let (ainv, info) = inv_ex(&a)?;
        assert_eq!(info.to_i32_vec()?[0], 0);
        assert!(info.to_i32_vec()?[1] > 0);

        let y = ainv.narrow(0, 0, 1)?.mul(&w)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&a), None, false, true, false)?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing inv_ex g1".into()))?;
        assert!(g1.requires_grad());

        let g2 = grad_ext(
            &[g1.narrow(0, 0, 1)?.mul(&v)?.sum_dims(&[], false)?],
            std::slice::from_ref(&a),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::InvalidArgument("missing inv_ex g2".into()))?
            .narrow(0, 0, 1)?
            .to_f64_vec()?;

        let eps = 1e-6_f64;
        let mut expected = vec![0.0_f64; 4];
        let v_vec = v.to_f64_vec()?;
        for i in 0..4 {
            let mut xp = vals;
            let mut xm = vals;
            xp[i] += eps;
            xm[i] -= eps;
            let ap = Tensor::from_f64(&xp, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
            let am = Tensor::from_f64(&xm, &[2, 2, 2], Device::Cpu)?.with_requires_grad(true);
            let gp = grad_ext(
                &[inv_ex(&ap)?
                    .0
                    .narrow(0, 0, 1)?
                    .mul(&w)?
                    .sum_dims(&[], false)?],
                &[ap],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing inv_ex gp".into()))?
                .narrow(0, 0, 1)?
                .to_f64_vec()?;
            let gm = grad_ext(
                &[inv_ex(&am)?
                    .0
                    .narrow(0, 0, 1)?
                    .mul(&w)?
                    .sum_dims(&[], false)?],
                &[am],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::InvalidArgument("missing inv_ex gm".into()))?
                .narrow(0, 0, 1)?
                .to_f64_vec()?;
            let fp: f64 = gp.iter().zip(&v_vec).map(|(p, vi)| p * vi).sum();
            let fm: f64 = gm.iter().zip(&v_vec).map(|(m, vi)| m * vi).sum();
            expected[i] = (fp - fm) / (2.0 * eps);
        }
        assert_close_f64("inv_ex.g2.slice0", &g2, &expected, 1e-5);
        Ok(())
    }
}
