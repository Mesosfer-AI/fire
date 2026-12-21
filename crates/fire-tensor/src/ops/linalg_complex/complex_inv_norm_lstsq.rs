use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_complex::{
    run_complex_det, run_complex_eigh, run_complex_inv, run_complex_inv_ex, run_complex_lstsq,
    run_complex_slogdet,
};
use fire_backend::cpu::linalg_decomp::is_vector_rhs;
use fire_types::{finfo, DType, Device, FireError, FireResult, Shape};

use super::complex_decomp_solve::{complex_solve, complex_svd, complex_svdvals};
use super::helpers::{
    adjoint, check_eigenvector_phase_invariance, check_non_inference_outputs, diag_embed_any,
    real_scalar_const_like, reduce_complex_grad_to_shape, require_matrix_shape,
    require_square_shape, set_diag_to_one_any, shape_with_tail, validate_complex_dtype,
    zero_diag_any,
};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::complex_fft::{complex, imag, view_as_real};
use crate::ops::linalg_full::{LstsqResult, MatrixNormOrd};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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
