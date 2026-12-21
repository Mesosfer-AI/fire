use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_decomp::{run_eigh, run_qr, run_svd, QrMode};
use fire_types::{FireError, FireResult};

use super::lu_cholesky_solve::solve_triangular;
use super::{
    check_non_inference_outputs, diag_embed_batched, eig, eigvals, set_diag_to_one,
    validate_linalg_float,
};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::scalar_const_f64_like;
use crate::tensor::Tensor;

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

    /// General non-symmetric eigendecomposition `(W, V)` (see [`eig`]).
    pub fn eig(&self) -> FireResult<(Tensor, Tensor)> {
        eig(self)
    }

    /// General non-symmetric eigenvalues `W` (see [`eigvals`]).
    pub fn eigvals(&self) -> FireResult<Tensor> {
        eigvals(self)
    }

    /// Symmetric eigendecomposition `(w, V)` (see [`eigh`]).
    pub fn eigh(&self, uplo: char) -> FireResult<(Tensor, Tensor)> {
        eigh(self, uplo)
    }

    /// Symmetric eigenvalues in ascending order (see [`eigvalsh`]).
    pub fn eigvalsh(&self, uplo: char) -> FireResult<Tensor> {
        eigvalsh(self, uplo)
    }
}
