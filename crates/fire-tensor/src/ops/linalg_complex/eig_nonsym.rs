use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_complex::run_eig;
use fire_types::{DType, Device, FireError, FireResult};

use super::complex_decomp_solve::complex_solve;
use super::helpers::{
    adjoint, check_eigenvector_phase_invariance, check_non_inference_outputs, diag_embed_any,
    require_square_shape, set_diag_to_one_any, shape_with_tail, zero_diag_any,
};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::complex_fft::real;
use crate::tensor::Tensor;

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
