use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_decomp::{
    is_vector_rhs, run_det, run_inv, run_inv_ex, run_lstsq, run_slogdet,
};
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use super::decomp_qr_svd_eigh::{svd, svdvals};
use super::lu_cholesky_solve::{lu_solve, solve};
use super::{check_non_inference_outputs, diag_embed_batched, validate_linalg_float};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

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

impl Tensor {
    /// Matrix inverse `self^{-1}` (see [`inv`]).
    pub fn inv(&self) -> FireResult<Tensor> {
        inv(self)
    }

    /// Matrix inverse `(self^{-1}, info)` without erroring on singular slices (see [`inv_ex`]).
    pub fn inv_ex(&self) -> FireResult<(Tensor, Tensor)> {
        inv_ex(self)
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
}
