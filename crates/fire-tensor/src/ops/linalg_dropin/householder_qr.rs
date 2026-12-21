use std::sync::Arc;

use fire_types::{Device, FireError, FireResult, Shape};

use super::helpers::{
    c128_vec_to_tensor, check_non_inference_outputs, checked_product, f64_vec_to_tensor,
    norm2_c128, norm2_f64, require_matrix_shape, shape_with_tail, tensor_to_c128_vec,
    validate_linalg_dtype, C128,
};
use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct HouseholderProductBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for HouseholderProductBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, tau, _, _)| vec![a.clone(), tau.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, tau_orig, saved_a, saved_tau) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_tau = tau_orig.requires_grad();
        if !need_a && !need_tau {
            return Ok(vec![None, None]);
        }
        let a_t = saved_a.check_and_get()?;
        let tau_t = saved_tau.check_and_get()?;

        let (batch, m, n) = require_matrix_shape(a_t.shape(), "householder_product_backward")?;
        let k = tau_t.dims()[tau_t.rank() - 1];
        if a_t.device() == Device::Meta || a_t.numel() == 0 || k == 0 {
            let ga = if need_a {
                Some(Tensor::zeros_like(&a_orig)?)
            } else {
                None
            };
            let gt = if need_tau {
                Some(Tensor::zeros_like(&tau_orig)?)
            } else {
                None
            };
            return Ok(vec![ga, gt]);
        }

        let batch_count = checked_product(batch, "householder_product_backward")?;
        let mat_size = m * n;
        let dev = a_t.device();
        let dt = a_t.dtype();
        crate::record_host_fallback(dev);

        if dt.is_complex() {
            let a_all = tensor_to_c128_vec(a_t)?;
            let tau_all = tensor_to_c128_vec(tau_t)?;
            let g_all = tensor_to_c128_vec(grad_output)?;

            let mut ga_all = vec![C128::ZERO; a_all.len()];
            let mut gt_all = vec![C128::ZERO; tau_all.len()];

            for b in 0..batch_count {
                let a_b = &a_all[b * mat_size..(b + 1) * mat_size];
                let tau_b = &tau_all[b * k..(b + 1) * k];
                let mut g_cur = g_all[b * mat_size..(b + 1) * mat_size].to_vec();
                let ga_b = &mut ga_all[b * mat_size..(b + 1) * mat_size];
                let gt_b = &mut gt_all[b * k..(b + 1) * k];

                // Replay forward states Y_j = Q^{(j+1)} for j = k-1 down to 0 so backward is exact
                // even for arbitrary non-unitary (a, tau).
                let mut ys: Vec<Vec<C128>> = vec![Vec::new(); k];
                let mut q_state = vec![C128::ZERO; mat_size];
                for i in 0..n {
                    q_state[i * n + i] = C128::ONE;
                }
                for j in (0..k).rev() {
                    ys[j] = q_state.clone();
                    if j > 0 {
                        let tj = tau_b[j];
                        if !tj.is_zero() {
                            for col in j..n {
                                let mut dot = q_state[j * n + col];
                                for i in (j + 1)..m {
                                    dot = dot.add(a_b[i * n + j].conj().mul(q_state[i * n + col]));
                                }
                                let s = tj.mul(dot);
                                q_state[j * n + col] = q_state[j * n + col].sub(s);
                                for i in (j + 1)..m {
                                    q_state[i * n + col] =
                                        q_state[i * n + col].sub(s.mul(a_b[i * n + j]));
                                }
                            }
                        }
                    }
                }

                for (j, y_j) in ys.iter().enumerate() {
                    let tau_j = tau_b[j];
                    let tau_conj = tau_j.conj();
                    // w = Y_j^H v_j and z = G^H v_j.
                    let mut w = vec![C128::ZERO; n];
                    let mut z = vec![C128::ZERO; n];
                    for c in 0..n {
                        let mut wy = y_j[j * n + c].conj();
                        let mut zg = g_cur[j * n + c].conj();
                        for i in (j + 1)..m {
                            let vi = a_b[i * n + j];
                            wy = wy.add(y_j[i * n + c].conj().mul(vi));
                            zg = zg.add(g_cur[i * n + c].conj().mul(vi));
                        }
                        w[c] = wy;
                        z[c] = zg;
                    }

                    if need_tau {
                        let mut sum = C128::ZERO;
                        for c in 0..n {
                            sum = sum.add(z[c].conj().mul(w[c]));
                        }
                        gt_b[j] = sum.neg();
                    }

                    if need_a {
                        for i in (j + 1)..m {
                            let mut gw = C128::ZERO;
                            let mut yz = C128::ZERO;
                            for c in 0..n {
                                gw = gw.add(g_cur[i * n + c].mul(w[c]));
                                yz = yz.add(y_j[i * n + c].mul(z[c]));
                            }
                            ga_b[i * n + j] = tau_conj.mul(gw).add(tau_j.mul(yz)).neg();
                        }
                    }

                    // Propagate upstream gradient: G^{(j+1)} = H_j^H G^{(j)}
                    for c in 0..n {
                        let dot = z[c].conj();
                        let s = tau_conj.mul(dot);
                        g_cur[j * n + c] = g_cur[j * n + c].sub(s);
                        for i in (j + 1)..m {
                            g_cur[i * n + c] = g_cur[i * n + c].sub(s.mul(a_b[i * n + j]));
                        }
                    }
                }
            }

            let ga = if need_a {
                Some(c128_vec_to_tensor(&ga_all, a_t.dims(), dt, dev)?)
            } else {
                None
            };
            let gt = if need_tau {
                Some(c128_vec_to_tensor(&gt_all, tau_t.dims(), dt, dev)?)
            } else {
                None
            };
            return Ok(vec![ga, gt]);
        }

        let a_all = a_t.to_f64_vec()?;
        let tau_all = tau_t.to_f64_vec()?;
        let g_all = grad_output.to_f64_vec()?;

        let mut ga_all = vec![0.0f64; a_all.len()];
        let mut gt_all = vec![0.0f64; tau_all.len()];

        for b in 0..batch_count {
            let a_b = &a_all[b * mat_size..(b + 1) * mat_size];
            let tau_b = &tau_all[b * k..(b + 1) * k];
            let mut g_cur = g_all[b * mat_size..(b + 1) * mat_size].to_vec();
            let ga_b = &mut ga_all[b * mat_size..(b + 1) * mat_size];
            let gt_b = &mut gt_all[b * k..(b + 1) * k];

            let mut ys: Vec<Vec<f64>> = vec![Vec::new(); k];
            let mut q_state = vec![0.0f64; mat_size];
            for i in 0..n {
                q_state[i * n + i] = 1.0;
            }
            for j in (0..k).rev() {
                ys[j] = q_state.clone();
                if j > 0 {
                    let tj = tau_b[j];
                    if tj != 0.0 {
                        for col in j..n {
                            let mut dot = q_state[j * n + col];
                            for i in (j + 1)..m {
                                dot += a_b[i * n + j] * q_state[i * n + col];
                            }
                            let s = tj * dot;
                            q_state[j * n + col] -= s;
                            for i in (j + 1)..m {
                                q_state[i * n + col] -= s * a_b[i * n + j];
                            }
                        }
                    }
                }
            }

            for (j, y_j) in ys.iter().enumerate() {
                let tau_j = tau_b[j];
                // w = Y_j^T v_j, z = G^T v_j
                let mut w = vec![0.0f64; n];
                let mut z = vec![0.0f64; n];
                for c in 0..n {
                    let mut wy = y_j[j * n + c];
                    let mut zg = g_cur[j * n + c];
                    for i in (j + 1)..m {
                        let vi = a_b[i * n + j];
                        wy += vi * y_j[i * n + c];
                        zg += vi * g_cur[i * n + c];
                    }
                    w[c] = wy;
                    z[c] = zg;
                }

                if need_tau {
                    let mut sum = 0.0f64;
                    for c in 0..n {
                        sum += z[c] * w[c];
                    }
                    gt_b[j] = -sum;
                }

                if need_a {
                    for i in (j + 1)..m {
                        let mut gw = 0.0f64;
                        let mut yz = 0.0f64;
                        for c in 0..n {
                            gw += g_cur[i * n + c] * w[c];
                            yz += y_j[i * n + c] * z[c];
                        }
                        ga_b[i * n + j] = -tau_j * (gw + yz);
                    }
                }

                // G^{(j+1)} = H_j G^{(j)}
                for c in 0..n {
                    let s = tau_j * z[c];
                    g_cur[j * n + c] -= s;
                    for i in (j + 1)..m {
                        g_cur[i * n + c] -= s * a_b[i * n + j];
                    }
                }
            }
        }

        let ga = if need_a {
            Some(f64_vec_to_tensor(&ga_all, a_t.dims(), dt, dev)?)
        } else {
            None
        };
        let gt = if need_tau {
            Some(f64_vec_to_tensor(&gt_all, tau_t.dims(), dt, dev)?)
        } else {
            None
        };
        Ok(vec![ga, gt])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn geqrf_single_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let k = m.min(n);
    let mut work = a.to_vec();
    let mut taus = vec![0.0f64; k];
    let mut tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        tail.clear();
        for i in (j + 1)..m {
            tail.push(work[i * n + j]);
        }
        let tail_norm = norm2_f64(&tail);
        if tail_norm == 0.0 {
            taus[j] = 0.0;
            continue;
        }
        let full_norm = x0.hypot(tail_norm);
        let alpha = if x0 >= 0.0 { -full_norm } else { full_norm };
        let tau = (alpha - x0) / alpha;
        let denom = x0 - alpha;
        taus[j] = tau;
        work[j * n + j] = alpha;
        for i in (j + 1)..m {
            work[i * n + j] /= denom;
        }

        for col in (j + 1)..n {
            let mut dot = work[j * n + col];
            for i in (j + 1)..m {
                dot += work[i * n + j] * work[i * n + col];
            }
            let s = tau * dot;
            work[j * n + col] -= s;
            for i in (j + 1)..m {
                work[i * n + col] -= s * work[i * n + j];
            }
        }
    }
    (work, taus)
}

fn geqrf_single_c128(a: &[C128], m: usize, n: usize) -> (Vec<C128>, Vec<C128>) {
    let k = m.min(n);
    let mut work = a.to_vec();
    let mut taus = vec![C128::ZERO; k];
    let mut tail = Vec::with_capacity(m);

    for j in 0..k {
        let x0 = work[j * n + j];
        tail.clear();
        for i in (j + 1)..m {
            tail.push(work[i * n + j]);
        }
        let tail_norm = norm2_c128(&tail);
        if tail_norm == 0.0 && x0.im == 0.0 {
            taus[j] = C128::ZERO;
            continue;
        }
        let full_norm = x0.abs().hypot(tail_norm);
        let alpha = if x0.re >= 0.0 { -full_norm } else { full_norm };
        let tau = C128::new((alpha - x0.re) / alpha, -x0.im / alpha);
        let tau_conj = tau.conj();
        let denom = x0.sub(C128::from_real(alpha));
        taus[j] = tau;
        work[j * n + j] = C128::from_real(alpha);
        for i in (j + 1)..m {
            work[i * n + j] = work[i * n + j].div(denom);
        }

        // Apply H_j^H = I - conj(tau) * v * v^H from the left to trailing columns (j+1)..n
        for col in (j + 1)..n {
            let mut dot = work[j * n + col];
            for i in (j + 1)..m {
                dot = dot.add(work[i * n + j].conj().mul(work[i * n + col]));
            }
            let s = tau_conj.mul(dot);
            work[j * n + col] = work[j * n + col].sub(s);
            for i in (j + 1)..m {
                work[i * n + col] = work[i * n + col].sub(s.mul(work[i * n + j]));
            }
        }
    }
    (work, taus)
}

/// Computes the LAPACK-format Householder QR factorization `(H, tau)` with `R` packed in the upper
/// triangle of `H`, unit-diagonal Householder reflector tails below the diagonal, and reflector
/// scaling factors `tau [..., min(M, N)]`, matching `torch.geqrf`.
pub fn geqrf(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_linalg_dtype("geqrf", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "geqrf")?;
    let k = m.min(n);
    let tau_shape = shape_with_tail(batch, &[k])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || a.numel() == 0 {
        return Ok((
            Tensor::zeros(a.dims(), dt, dev)?,
            Tensor::zeros(tau_shape.dims(), dt, dev)?,
        ));
    }

    let batch_count = checked_product(batch, "geqrf")?;
    let mat_size = m
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("geqrf: matrix size overflow".into()))?;
    crate::record_host_fallback(dev);

    if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(a)?;
        let mut h_all = vec![C128::ZERO; a_vals.len()];
        let mut tau_all = vec![C128::ZERO; tau_shape.checked_numel()?];
        for b in 0..batch_count {
            let (hb, tb) = geqrf_single_c128(&a_vals[b * mat_size..(b + 1) * mat_size], m, n);
            h_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&hb);
            if k > 0 {
                tau_all[b * k..(b + 1) * k].copy_from_slice(&tb);
            }
        }
        Ok((
            c128_vec_to_tensor(&h_all, a.dims(), dt, dev)?,
            c128_vec_to_tensor(&tau_all, tau_shape.dims(), dt, dev)?,
        ))
    } else {
        let a_vals = a.to_f64_vec()?;
        let mut h_all = vec![0.0f64; a_vals.len()];
        let mut tau_all = vec![0.0f64; tau_shape.checked_numel()?];
        for b in 0..batch_count {
            let (hb, tb) = geqrf_single_f64(&a_vals[b * mat_size..(b + 1) * mat_size], m, n);
            h_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&hb);
            if k > 0 {
                tau_all[b * k..(b + 1) * k].copy_from_slice(&tb);
            }
        }
        Ok((
            f64_vec_to_tensor(&h_all, a.dims(), dt, dev)?,
            f64_vec_to_tensor(&tau_all, tau_shape.dims(), dt, dev)?,
        ))
    }
}

fn householder_product_single_f64(
    a: &[f64],
    tau: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let mut q = vec![0.0f64; m * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for j in (0..k).rev() {
        let tj = tau[j];
        if tj == 0.0 {
            continue;
        }
        for col in j..n {
            let mut dot = q[j * n + col];
            for i in (j + 1)..m {
                dot += a[i * n + j] * q[i * n + col];
            }
            let s = tj * dot;
            q[j * n + col] -= s;
            for i in (j + 1)..m {
                q[i * n + col] -= s * a[i * n + j];
            }
        }
    }
    q
}

fn householder_product_single_c128(
    a: &[C128],
    tau: &[C128],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<C128> {
    let mut q = vec![C128::ZERO; m * n];
    for i in 0..n {
        q[i * n + i] = C128::ONE;
    }
    for j in (0..k).rev() {
        let tj = tau[j];
        if tj.is_zero() {
            continue;
        }
        for col in j..n {
            let mut dot = q[j * n + col];
            for i in (j + 1)..m {
                dot = dot.add(a[i * n + j].conj().mul(q[i * n + col]));
            }
            let s = tj.mul(dot);
            q[j * n + col] = q[j * n + col].sub(s);
            for i in (j + 1)..m {
                q[i * n + col] = q[i * n + col].sub(s.mul(a[i * n + j]));
            }
        }
    }
    q
}

/// Computes the first `N` columns of the orthogonal/unitary matrix `Q = H_0 H_1 ... H_{k-1} I_{M,N}`
/// from packed Householder reflectors `(a, tau)` (as returned by [`geqrf`]), with analytical
/// reverse-mode autograd, matching `torch.linalg.householder_product`.
pub fn linalg_householder_product(a: &Tensor, tau: &Tensor) -> FireResult<Tensor> {
    validate_same_device("linalg_householder_product", a, tau)?;
    validate_same_dtype("linalg_householder_product", a, tau)?;
    validate_linalg_dtype("linalg_householder_product", a)?;
    let (batch, m, n) = require_matrix_shape(a.shape(), "linalg_householder_product")?;
    if m < n {
        return Err(FireError::InvalidArgument(format!(
            "linalg_householder_product: expected m >= n (rows >= cols), got shape {}",
            a.shape()
        )));
    }
    if tau.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "linalg_householder_product: tau must have at least 1 dimension".into(),
        ));
    }
    let tau_batch = &tau.dims()[..tau.rank() - 1];
    let k = tau.dims()[tau.rank() - 1];
    if tau_batch != batch {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_householder_product: batch dims of a ({batch:?}) and tau ({tau_batch:?}) must match"
        )));
    }
    if k > n {
        return Err(FireError::InvalidArgument(format!(
            "linalg_householder_product: tau last dim ({k}) must be <= a.size(-1) ({n})"
        )));
    }

    let dt = a.dtype();
    let dev = a.device();
    let raw_q = if dev == Device::Meta || a.numel() == 0 {
        Tensor::zeros(a.dims(), dt, dev)?
    } else {
        let batch_count = checked_product(batch, "linalg_householder_product")?;
        let mat_size = m * n;
        crate::record_host_fallback(dev);
        if dt.is_complex() {
            let a_vals = tensor_to_c128_vec(a)?;
            let tau_vals = tensor_to_c128_vec(tau)?;
            let mut q_all = vec![C128::ZERO; a_vals.len()];
            for b in 0..batch_count {
                let qb = householder_product_single_c128(
                    &a_vals[b * mat_size..(b + 1) * mat_size],
                    &tau_vals[b * k..(b + 1) * k],
                    m,
                    n,
                    k,
                );
                q_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&qb);
            }
            c128_vec_to_tensor(&q_all, a.dims(), dt, dev)?
        } else {
            let a_vals = a.to_f64_vec()?;
            let tau_vals = tau.to_f64_vec()?;
            let mut q_all = vec![0.0f64; a_vals.len()];
            for b in 0..batch_count {
                let qb = householder_product_single_f64(
                    &a_vals[b * mat_size..(b + 1) * mat_size],
                    &tau_vals[b * k..(b + 1) * k],
                    m,
                    n,
                    k,
                );
                q_all[b * mat_size..(b + 1) * mat_size].copy_from_slice(&qb);
            }
            f64_vec_to_tensor(&q_all, a.dims(), dt, dev)?
        }
    };

    if !is_grad_enabled() || !(a.requires_grad() || tau.requires_grad()) {
        return Ok(raw_q);
    }
    check_non_inference_outputs("linalg_householder_product", &[&raw_q])?;
    let node = HouseholderProductBackward {
        state: SavedSlot::new((
            a.clone(),
            tau.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(tau)?,
        )),
    };
    Ok(raw_q.attach_grad_fn(Arc::new(node)))
}

#[allow(clippy::too_many_arguments)]
fn ormqr_single_f64(
    a: &[f64],
    a_cols: usize,
    tau: &[f64],
    other: &[f64],
    m_o: usize,
    n_o: usize,
    k: usize,
    left: bool,
    transpose: bool,
) -> Vec<f64> {
    let mut c = other.to_vec();
    if k == 0 || m_o == 0 || n_o == 0 {
        return c;
    }
    let mn = if left { m_o } else { n_o };
    let apply_left_j = |c: &mut [f64], j: usize| {
        let tj = tau[j];
        if tj == 0.0 {
            return;
        }
        for col in 0..n_o {
            let mut dot = c[j * n_o + col];
            for i in (j + 1)..mn {
                dot += a[i * a_cols + j] * c[i * n_o + col];
            }
            let s = tj * dot;
            c[j * n_o + col] -= s;
            for i in (j + 1)..mn {
                c[i * n_o + col] -= s * a[i * a_cols + j];
            }
        }
    };
    let apply_right_j = |c: &mut [f64], j: usize| {
        let tj = tau[j];
        if tj == 0.0 {
            return;
        }
        for row in 0..m_o {
            let mut dot = c[row * n_o + j];
            for i in (j + 1)..mn {
                dot += c[row * n_o + i] * a[i * a_cols + j];
            }
            let s = tj * dot;
            c[row * n_o + j] -= s;
            for i in (j + 1)..mn {
                c[row * n_o + i] -= s * a[i * a_cols + j];
            }
        }
    };

    match (left, transpose) {
        (true, false) => {
            for j in (0..k).rev() {
                apply_left_j(&mut c, j);
            }
        }
        (true, true) => {
            for j in 0..k {
                apply_left_j(&mut c, j);
            }
        }
        (false, false) => {
            for j in 0..k {
                apply_right_j(&mut c, j);
            }
        }
        (false, true) => {
            for j in (0..k).rev() {
                apply_right_j(&mut c, j);
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn ormqr_single_c128(
    a: &[C128],
    a_cols: usize,
    tau: &[C128],
    other: &[C128],
    m_o: usize,
    n_o: usize,
    k: usize,
    left: bool,
    transpose: bool,
) -> Vec<C128> {
    let mut c = other.to_vec();
    if k == 0 || m_o == 0 || n_o == 0 {
        return c;
    }
    let mn = if left { m_o } else { n_o };
    let apply_left_j = |c: &mut [C128], j: usize, conj_tau: bool| {
        let tj = tau[j].maybe_conj(conj_tau);
        if tj.is_zero() {
            return;
        }
        for col in 0..n_o {
            let mut dot = c[j * n_o + col];
            for i in (j + 1)..mn {
                dot = dot.add(a[i * a_cols + j].conj().mul(c[i * n_o + col]));
            }
            let s = tj.mul(dot);
            c[j * n_o + col] = c[j * n_o + col].sub(s);
            for i in (j + 1)..mn {
                c[i * n_o + col] = c[i * n_o + col].sub(s.mul(a[i * a_cols + j]));
            }
        }
    };
    let apply_right_j = |c: &mut [C128], j: usize, conj_tau: bool| {
        let tj = tau[j].maybe_conj(conj_tau);
        if tj.is_zero() {
            return;
        }
        for row in 0..m_o {
            let mut dot = c[row * n_o + j];
            for i in (j + 1)..mn {
                dot = dot.add(c[row * n_o + i].mul(a[i * a_cols + j]));
            }
            let s = tj.mul(dot);
            c[row * n_o + j] = c[row * n_o + j].sub(s);
            for i in (j + 1)..mn {
                c[row * n_o + i] = c[row * n_o + i].sub(s.mul(a[i * a_cols + j].conj()));
            }
        }
    };

    match (left, transpose) {
        (true, false) => {
            for j in (0..k).rev() {
                apply_left_j(&mut c, j, false);
            }
        }
        (true, true) => {
            for j in 0..k {
                apply_left_j(&mut c, j, true);
            }
        }
        (false, false) => {
            for j in 0..k {
                apply_right_j(&mut c, j, false);
            }
        }
        (false, true) => {
            for j in (0..k).rev() {
                apply_right_j(&mut c, j, true);
            }
        }
    }
    c
}

/// Multiplies `other` on the left (`Q @ other` / `Q^H @ other`) or right (`other @ Q` / `other @ Q^H`)
/// by the orthogonal/unitary matrix `Q` represented by Householder reflectors `(a, tau)` without
/// forming full `M x M` `Q`, matching `torch.ormqr`.
pub fn ormqr(
    a: &Tensor,
    tau: &Tensor,
    other: &Tensor,
    left: bool,
    transpose: bool,
) -> FireResult<Tensor> {
    validate_same_device("ormqr", a, tau)?;
    validate_same_device("ormqr", a, other)?;
    validate_same_dtype("ormqr", a, tau)?;
    validate_same_dtype("ormqr", a, other)?;
    validate_linalg_dtype("ormqr", a)?;

    let (a_batch, mn, a_cols) = require_matrix_shape(a.shape(), "ormqr")?;
    if tau.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "ormqr: tau must have at least 1 dimension".into(),
        ));
    }
    let tau_batch = &tau.dims()[..tau.rank() - 1];
    let k = tau.dims()[tau.rank() - 1];
    let (o_batch, m_o, n_o) = require_matrix_shape(other.shape(), "ormqr")?;

    let expected_mn = if left { m_o } else { n_o };
    if mn != expected_mn {
        return Err(FireError::ShapeMismatch(format!(
            "ormqr: a.size(-2) ({mn}) must match other.size({}) ({expected_mn}) for left={left}",
            if left { -2 } else { -1 }
        )));
    }
    if k > mn || k > a_cols {
        return Err(FireError::InvalidArgument(format!(
            "ormqr: tau last dim ({k}) must be <= min(a.size(-2)={mn}, a.size(-1)={a_cols})"
        )));
    }

    let b_at = Shape::broadcast(&Shape::try_new(a_batch)?, &Shape::try_new(tau_batch)?)?;
    let out_batch_shape = Shape::broadcast(&b_at, &Shape::try_new(o_batch)?)?;
    let out_batch = out_batch_shape.dims();
    let out_shape = shape_with_tail(out_batch, &[m_o, n_o])?;
    let dt = a.dtype();
    let dev = a.device();

    if dev == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(out_shape.dims(), dt, dev);
    }

    let a_exp_shape = shape_with_tail(out_batch, &[mn, a_cols])?;
    let tau_exp_shape = shape_with_tail(out_batch, &[k])?;
    let a_exp = if a.dims() == a_exp_shape.dims() {
        a.clone()
    } else {
        a.expand(a_exp_shape.dims())?
    };
    let tau_exp = if tau.dims() == tau_exp_shape.dims() {
        tau.clone()
    } else {
        tau.expand(tau_exp_shape.dims())?
    };
    let o_exp = if other.dims() == out_shape.dims() {
        other.clone()
    } else {
        other.expand(out_shape.dims())?
    };

    let batch_count = checked_product(out_batch, "ormqr")?;
    let a_mat = mn * a_cols;
    let o_mat = m_o * n_o;
    crate::record_host_fallback(dev);

    if dt.is_complex() {
        let a_vals = tensor_to_c128_vec(&a_exp)?;
        let tau_vals = tensor_to_c128_vec(&tau_exp)?;
        let o_vals = tensor_to_c128_vec(&o_exp)?;
        let mut out_all = vec![C128::ZERO; o_vals.len()];
        for b in 0..batch_count {
            let res = ormqr_single_c128(
                &a_vals[b * a_mat..(b + 1) * a_mat],
                a_cols,
                &tau_vals[b * k..(b + 1) * k],
                &o_vals[b * o_mat..(b + 1) * o_mat],
                m_o,
                n_o,
                k,
                left,
                transpose,
            );
            out_all[b * o_mat..(b + 1) * o_mat].copy_from_slice(&res);
        }
        c128_vec_to_tensor(&out_all, out_shape.dims(), dt, dev)
    } else {
        let a_vals = a_exp.to_f64_vec()?;
        let tau_vals = tau_exp.to_f64_vec()?;
        let o_vals = o_exp.to_f64_vec()?;
        let mut out_all = vec![0.0f64; o_vals.len()];
        for b in 0..batch_count {
            let res = ormqr_single_f64(
                &a_vals[b * a_mat..(b + 1) * a_mat],
                a_cols,
                &tau_vals[b * k..(b + 1) * k],
                &o_vals[b * o_mat..(b + 1) * o_mat],
                m_o,
                n_o,
                k,
                left,
                transpose,
            );
            out_all[b * o_mat..(b + 1) * o_mat].copy_from_slice(&res);
        }
        f64_vec_to_tensor(&out_all, out_shape.dims(), dt, dev)
    }
}
