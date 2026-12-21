use std::sync::{Arc, Weak};

use fire_backend::cpu::linalg_decomp::{
    is_vector_rhs, run_cholesky, run_lu, run_lu_factor, run_lu_solve, run_solve,
    run_solve_triangular,
};
use fire_types::{DType, Device, FireError, FireResult};

use super::{check_non_inference_outputs, diag_embed_batched, validate_linalg_float};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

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

impl Tensor {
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
}
