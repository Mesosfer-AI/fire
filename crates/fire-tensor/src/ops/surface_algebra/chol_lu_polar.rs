//! Linear algebra routines (`cholesky_inverse`, `lu_unpack`, `linalg_polar`) and smooth
//! Sylvester adjoint differentiation.

use std::sync::{Arc, Weak};

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::ternary_blas_cross::validate_float_or_complex;
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::indexing::validate_index_dtype;
use crate::ops::linalg_complex::adjoint;
use crate::ops::linalg_full::{eigh, solve, solve_triangular, svd};
use crate::ops::{scalar_const_f64_like, validate_same_device};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

/// Matrix conjugate transpose (`X^H`) for complex tensors or transpose (`X^T`) for real tensors.
#[inline]
fn matrix_adj(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        adjoint(x)
    } else {
        x.transpose(-2, -1)
    }
}

/// Validates that `t` has a linear-algebra supported dtype (`F32`, `F64`, `Complex64`, `Complex128`).
#[inline]
fn validate_linalg_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    if matches!(
        t.dtype(),
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}(): requires F32, F64, Complex64, or Complex128 dtype, got {}",
            t.dtype()
        )))
    }
}

/// Rejects attaching autograd nodes to outputs created inside `inference_mode`.
fn check_non_inference_outputs(op: &str, outputs: &[&Tensor]) -> FireResult<()> {
    for (i, t) in outputs.iter().enumerate() {
        if t.is_inference() {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): cannot attach autograd graph to inference output {i}"
            )));
        }
    }
    Ok(())
}

/// Differentiable lower-triangular extraction supporting both real and complex tensors.
fn tri_lower(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() || !x.requires_grad() {
        return x.tril(diagonal);
    }
    crate::ops::complex_fft::complex(&x.real()?.tril(diagonal)?, &x.imag()?.tril(diagonal)?)
}

/// Differentiable upper-triangular extraction supporting both real and complex tensors.
fn tri_upper(x: &Tensor, diagonal: isize) -> FireResult<Tensor> {
    if !x.dtype().is_complex() || !is_grad_enabled() || !x.requires_grad() {
        return x.triu(diagonal);
    }
    crate::ops::complex_fft::complex(&x.real()?.triu(diagonal)?, &x.imag()?.triu(diagonal)?)
}

/// Decodes a validated `I32` or `I64` tensor into a host `Vec<i64>`.
fn decode_index_vec_i64(t: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => t.to_i64_vec(),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}(): expected I32 or I64 index tensor, got {other}"
        ))),
    }
}

/// Differentiable backward for the Hermitian positive-definite Sylvester equation
/// `W P + P W = R`: given upstream `G_W`, solves `Z P + P Z = G_W` recursively via
/// [`solve_sylvester_pd`] and returns `G_P = -(W^H Z + Z W^H)` and `G_R = Z`,
/// supporting arbitrary higher-order differentiation without differentiating through `eigh`/`svd`.
struct SylvesterPdBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for SylvesterPdBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(p, r, _, _, _)| vec![p.clone(), r.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (p_orig, r_orig, saved_p, saved_r, saved_w) = self.state.get()?;
        let need_p = p_orig.requires_grad();
        let need_r = r_orig.requires_grad();
        if !need_p && !need_r {
            return Ok(vec![None, None]);
        }
        let p_val = saved_p.check_and_get()?;
        if p_val.numel() == 0 {
            let gp = need_p.then(|| Tensor::zeros_like(&p_orig)).transpose()?;
            let gr = need_r.then(|| Tensor::zeros_like(&r_orig)).transpose()?;
            return Ok(vec![gp, gr]);
        }

        let z = solve_sylvester_pd(p_val, grad_output)?;
        let gp = if need_p {
            let w_val = if is_grad_enabled() {
                let r_val = saved_r.check_and_get()?;
                solve_sylvester_pd(p_val, r_val)?
            } else {
                saved_w.check_and_get()?.clone()
            };
            let wh = matrix_adj(&w_val)?;
            Some(wh.matmul(&z)?.add(&z.matmul(&wh)?)?.neg()?)
        } else {
            None
        };
        let gr = if need_r { Some(z) } else { None };
        Ok(vec![gp, gr])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Solves the Hermitian positive-definite Sylvester equation `W P + P W = R` smoothly
/// (even at repeated eigenvalues of `P`) using `eigh` under `no_grad` and attaching
/// [`SylvesterPdBackward`] so higher-order differentiation never differentiates through `eigh`/`svd`.
fn solve_sylvester_pd(p: &Tensor, r: &Tensor) -> FireResult<Tensor> {
    let raw_w = no_grad(|| -> FireResult<Tensor> {
        if p.numel() == 0 {
            return Tensor::zeros_like(r);
        }
        let (s, v) = eigh(p, 'L')?;
        let vh = matrix_adj(&v)?;
        let s_sum = s.unsqueeze(-1)?.add(&s.unsqueeze(-2)?)?;
        let core = vh.matmul(r)?.matmul(&v)?.div(&s_sum)?;
        v.matmul(&core)?.matmul(&vh)
    })?;

    if !is_grad_enabled() || !(p.requires_grad() || r.requires_grad()) {
        return Ok(raw_w);
    }
    check_non_inference_outputs("solve_sylvester_pd", &[&raw_w])?;
    let node = SylvesterPdBackward {
        state: SavedSlot::new((
            p.clone(),
            r.clone(),
            SavedTensor::save(p)?,
            SavedTensor::save(r)?,
            SavedTensor::save(&raw_w)?,
        )),
    };
    Ok(raw_w.attach_grad_fn(Arc::new(node)))
}

/// Shared multi-output autograd state for [`linalg_polar`].
struct PolarSharedState {
    state: SavedSlot<(
        Tensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
        SavedTensor,
    )>,
    liveness: Arc<()>,
}

impl Drop for PolarSharedState {
    fn drop(&mut self) {
        self.state.release();
    }
}

/// Exact analytical multi-output backward for right polar decomposition `A = U P` (`M >= N`),
/// solving the Sylvester equation `W P + P W = M - M^H` with strictly positive denominators
/// `s_i + s_j` (smooth even at repeated singular values, including higher-order `create_graph`).
struct PolarBackward {
    shared: Arc<PolarSharedState>,
    group_id: u64,
    out_idx: usize,
    total_outs: usize,
}

impl GradNode for PolarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(a, _, _, _, _, _)| vec![a.clone()])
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
        let (a, saved_a, saved_u, saved_p, saved_s, saved_vh) = self.shared.state.get()?;
        let g_u = grad_outputs.first().and_then(Option::as_ref);
        let g_p = grad_outputs.get(1).and_then(Option::as_ref);
        if g_u.is_none() && g_p.is_none() {
            return Ok(vec![None]);
        }
        if a.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a)?)]);
        }

        let (u, p, s_vh_opt) = if is_grad_enabled() && a.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            let (u_live, p_live) = linalg_polar(a_val)?;
            (u_live, p_live, None)
        } else {
            (
                saved_u.check_and_get()?.clone(),
                saved_p.check_and_get()?.clone(),
                Some((
                    saved_s.check_and_get()?.clone(),
                    saved_vh.check_and_get()?.clone(),
                )),
            )
        };

        let u_h = matrix_adj(&u)?;
        let half = scalar_const_f64_like(0.5, &p)?;

        let gp_sym = match g_p {
            Some(gp) => Some(gp.add(&matrix_adj(gp)?)?.mul(&half)?),
            None => None,
        };
        let uh_gu = match g_u {
            Some(gu) => Some(u_h.matmul(gu)?),
            None => None,
        };

        // M = U^H G_U - G_P_sym P; solve W P + P W = M - M^H (smooth even when singular values repeat).
        let m_mat = match (&uh_gu, &gp_sym) {
            (Some(ug), Some(gps)) => ug.sub(&gps.matmul(&p)?)?,
            (Some(ug), None) => ug.clone(),
            (None, Some(gps)) => gps.matmul(&p)?.neg()?,
            (None, None) => return Ok(vec![None]),
        };
        let m_skew_2 = m_mat.sub(&matrix_adj(&m_mat)?)?;

        let w = if let Some((ref s, ref vh)) = s_vh_opt {
            let v = matrix_adj(vh)?;
            let s_sum = s.unsqueeze(-1)?.add(&s.unsqueeze(-2)?)?;
            let core = vh.matmul(&m_skew_2)?.matmul(&v)?.div(&s_sum)?;
            v.matmul(&core)?.matmul(vh)?
        } else {
            solve_sylvester_pd(&p, &m_skew_2)?
        };

        let in_sub = match &gp_sym {
            Some(gps) => u.matmul(&gps.add(&w)?)?,
            None => u.matmul(&w)?,
        };

        let rank = u.rank();
        let m_rows = u.dims()[rank - 2];
        let n_cols = u.dims()[rank - 1];
        let ga = if m_rows > n_cols {
            if let (Some(gu), Some(ug)) = (g_u, &uh_gu) {
                let proj_gu = gu.sub(&u.matmul(ug)?)?;
                let orth = if let Some((ref s, ref vh)) = s_vh_opt {
                    let v = matrix_adj(vh)?;
                    proj_gu.matmul(&v)?.div(&s.unsqueeze(-2)?)?.matmul(vh)?
                } else {
                    matrix_adj(&solve(&p, &matrix_adj(&proj_gu)?)?)?
                };
                in_sub.add(&orth)?
            } else {
                in_sub
            }
        } else {
            in_sub
        };

        Ok(vec![Some(ga)])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

struct CholeskyInverseBackward {
    upper: bool,
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for CholeskyInverseBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(u, _, _)| vec![u.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, u_saved, y_saved) = self.state.get()?;
        let u = u_saved.unpack()?;
        let y = if is_grad_enabled() && u.requires_grad() {
            cholesky_inverse(&u, self.upper)?
        } else {
            y_saved.unpack()?
        };
        let sym_g = grad_output.add(&matrix_adj(grad_output)?)?;
        let gu = if self.upper {
            u.matmul(&y)?.matmul(&sym_g)?.matmul(&y)?.neg()?
        } else {
            y.matmul(&sym_g)?.matmul(&y)?.matmul(&u)?.neg()?
        };
        Ok(vec![Some(gu)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes the inverse of a symmetric/Hermitian positive-definite matrix `A` from its Cholesky
/// factor `u` (`A = L L^H` when `upper = false`, `A = U^H U` when `upper = true`), ignoring the
/// unused strict triangle in forward, matching `torch.cholesky_inverse`.
///
/// Backward matches PyTorch's exact analytical derivative:
/// `-Y @ (G + G^H) @ Y @ L` (`upper = false`) or `-U @ Y @ (G + G^H) @ Y` (`upper = true`),
/// supporting first- and higher-order (`create_graph = true`) autograd.
pub fn cholesky_inverse(u: &Tensor, upper: bool) -> FireResult<Tensor> {
    validate_linalg_dtype("cholesky_inverse", u)?;
    let rank = u.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "cholesky_inverse(): expected tensor with at least 2 dimensions [..., N, N], got shape {}",
            u.shape()
        )));
    }
    let dims = u.dims();
    let m = dims[rank - 2];
    let n = dims[rank - 1];
    if m != n {
        return Err(FireError::ShapeMismatch(format!(
            "cholesky_inverse(): expected square matrices (M == N), got shape {}",
            u.shape()
        )));
    }

    let raw_out = no_grad(|| {
        let eye = Tensor::eye(n, Some(n), u.dtype(), u.device())?;
        let x = solve_triangular(u, &eye, upper, true, false)?;
        let inv_raw = if upper {
            x.matmul(&matrix_adj(&x)?)?
        } else {
            matrix_adj(&x)?.matmul(&x)?
        };
        let half = scalar_const_f64_like(0.5, &inv_raw)?;
        inv_raw.add(&matrix_adj(&inv_raw)?)?.mul(&half)
    })?;

    if !is_grad_enabled() || !u.requires_grad() {
        return Ok(raw_out);
    }

    let node = CholeskyInverseBackward {
        upper,
        state: SavedSlot::new((
            u.clone(),
            SavedTensor::save(u)?,
            SavedTensor::save(&raw_out)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Unpacks a compact partial-pivoting LU factorization `(lu_data [..., M, N], lu_pivots [..., K])`
/// (with 1-based pivot indices in `1..=M`, `K = min(M, N)`) into `(P, L, U)` satisfying
/// `P @ L @ U == A`, matching `torch.lu_unpack`.
pub fn lu_unpack(
    lu_data: &Tensor,
    lu_pivots: &Tensor,
    unpack_data: bool,
    unpack_pivots: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    validate_same_device("lu_unpack", lu_data, lu_pivots)?;
    validate_float_or_complex("lu_unpack", lu_data)?;
    validate_index_dtype("lu_unpack", lu_pivots)?;

    let rank = lu_data.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "lu_unpack(): lu_data must have at least 2 dimensions [..., M, N], got shape {}",
            lu_data.shape()
        )));
    }
    let dims = lu_data.dims();
    let batch = &dims[..rank - 2];
    let m = dims[rank - 2];
    let n = dims[rank - 1];
    let k = m.min(n);

    if lu_pivots.rank() != rank - 1
        || &lu_pivots.dims()[..rank - 2] != batch
        || lu_pivots.dims()[rank - 2] != k
    {
        return Err(FireError::ShapeMismatch(format!(
            "lu_unpack(): lu_pivots shape {} does not match lu_data shape {} (expected batch {:?}, K={k})",
            lu_pivots.shape(),
            lu_data.shape(),
            batch
        )));
    }

    let dtype = lu_data.dtype();
    let device = lu_data.device();

    let (l_opt, u_opt) = if unpack_data {
        let l_base = if n == k {
            lu_data.clone()
        } else {
            lu_data.narrow(-1, 0, k)?
        };
        let l = if k == 0 {
            let mut l_dims = batch.to_vec();
            l_dims.push(m);
            l_dims.push(0);
            Tensor::zeros(&l_dims, dtype, device)?
        } else {
            let l_strict = tri_lower(&l_base, -1)?;
            let eye_mk = no_grad(|| Tensor::eye(m, Some(k), dtype, device))?;
            l_strict.add(&eye_mk)?
        };

        let u_base = if m == k {
            lu_data.clone()
        } else {
            lu_data.narrow(-2, 0, k)?
        };
        let u = tri_upper(&u_base, 0)?;
        (Some(l), Some(u))
    } else {
        (None, None)
    };

    let p_opt = if unpack_pivots {
        let mut p_dims = batch.to_vec();
        p_dims.push(m);
        p_dims.push(m);
        let p_shape = Shape::try_new(&p_dims)?;
        let p_numel = p_shape.checked_numel()?;

        if device == Device::Meta || p_numel == 0 {
            Some(Tensor::zeros(&p_dims, dtype, device)?)
        } else {
            let batch_count: usize = batch.iter().try_fold(1usize, |acc, &sz| {
                acc.checked_mul(sz).ok_or_else(|| {
                    FireError::InvalidArgument("lu_unpack(): batch count overflow".into())
                })
            })?;
            let p_mat_size = m.checked_mul(m).ok_or_else(|| {
                FireError::InvalidArgument("lu_unpack(): permutation matrix size overflow".into())
            })?;

            crate::record_host_fallback(device);
            let piv_vals = decode_index_vec_i64(lu_pivots, "lu_unpack")?;
            let (one_pat, width) = encode_scalar(1.0, dtype);
            let mut p_bytes = vec![0u8; checked_byte_len(p_numel, dtype)?];

            for b in 0..batch_count {
                let mut perm: Vec<usize> = (0..m).collect();
                for j in 0..k {
                    let p1 = piv_vals[b * k + j];
                    if p1 < 1 || usize::try_from(p1).map_or(true, |v| v > m) {
                        return Err(FireError::OutOfBounds(format!(
                            "lu_unpack(): pivot[{j}] = {p1} out of bounds for size {m}"
                        )));
                    }
                    let p = (p1 - 1) as usize;
                    if p != j {
                        perm.swap(j, p);
                    }
                }
                let mat_base = b * p_mat_size;
                for (col, &row) in perm.iter().enumerate() {
                    let off = (mat_base + row * m + col) * width;
                    p_bytes[off..off + width].copy_from_slice(&one_pat[..width]);
                }
            }

            Some(Tensor::from_bytes(&p_bytes, &p_dims, dtype, device)?)
        }
    } else {
        None
    };

    Ok((p_opt, l_opt, u_opt))
}

/// Computes the right polar decomposition `A = U @ P` for real (`F32`/`F64`) or complex
/// (`Complex64`/`Complex128`) matrices `A [..., M, N]` with `M >= N`, matching
/// `torch.linalg.polar`.
///
/// `U [..., M, N]` has orthonormal columns (`U^H U = I_N`) and `P [..., N, N]` is
/// symmetric/Hermitian positive semi-definite (`P = (A^H A)^{1/2}`).
///
/// Backward uses the exact closed-form Sylvester adjoint with strictly positive denominators
/// `s_i + s_j`, remaining smooth even at repeated singular values (e.g. `A = I`).
pub fn linalg_polar(a: &Tensor) -> FireResult<(Tensor, Tensor)> {
    validate_linalg_dtype("linalg_polar", a)?;
    let rank = a.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_polar(): expected tensor with at least 2 dimensions [..., M, N], got shape {}",
            a.shape()
        )));
    }
    let dims = a.dims();
    let m = dims[rank - 2];
    let n = dims[rank - 1];
    if m < n {
        return Err(FireError::ShapeMismatch(format!(
            "linalg_polar(): requires M >= N, got shape {}",
            a.shape()
        )));
    }

    let batch = &dims[..rank - 2];
    if a.numel() == 0 {
        let mut p_dims = batch.to_vec();
        p_dims.push(n);
        p_dims.push(n);
        let raw_u = Tensor::zeros(dims, a.dtype(), a.device())?;
        let raw_p = Tensor::zeros(&p_dims, a.dtype(), a.device())?;
        if !is_grad_enabled() || !a.requires_grad() {
            return Ok((raw_u, raw_p));
        }
        check_non_inference_outputs("linalg_polar", &[&raw_u, &raw_p])?;
        let s_empty = {
            let mut s_dims = batch.to_vec();
            s_dims.push(n);
            Tensor::zeros(&s_dims, a.dtype().real_dtype(), a.device())?
        };
        let vh_empty = Tensor::zeros(&p_dims, a.dtype(), a.device())?;
        let shared = Arc::new(PolarSharedState {
            state: SavedSlot::new((
                a.clone(),
                SavedTensor::save(a)?,
                SavedTensor::save(&raw_u)?,
                SavedTensor::save(&raw_p)?,
                SavedTensor::save(&s_empty)?,
                SavedTensor::save(&vh_empty)?,
            )),
            liveness: Arc::new(()),
        });
        let gid = next_multi_output_group_id();
        let u_out = raw_u.attach_grad_fn(Arc::new(PolarBackward {
            shared: Arc::clone(&shared),
            group_id: gid,
            out_idx: 0,
            total_outs: 2,
        }));
        let p_out = raw_p.attach_grad_fn(Arc::new(PolarBackward {
            shared,
            group_id: gid,
            out_idx: 1,
            total_outs: 2,
        }));
        return Ok((u_out, p_out));
    }

    let (raw_u, raw_p, s, vh) = no_grad(|| -> FireResult<(Tensor, Tensor, Tensor, Tensor)> {
        let (u_svd, s_val, vh_val) = svd(a, false)?;
        let u_mat = u_svd.matmul(&vh_val)?;
        let v_mat = matrix_adj(&vh_val)?;
        let p_raw = v_mat.matmul(&s_val.unsqueeze(-1)?.mul(&vh_val)?)?;
        let half = scalar_const_f64_like(0.5, &p_raw)?;
        let p_mat = p_raw.add(&matrix_adj(&p_raw)?)?.mul(&half)?;
        Ok((u_mat, p_mat, s_val, vh_val))
    })?;

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok((raw_u, raw_p));
    }
    check_non_inference_outputs("linalg_polar", &[&raw_u, &raw_p])?;

    let shared = Arc::new(PolarSharedState {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_u)?,
            SavedTensor::save(&raw_p)?,
            SavedTensor::save(&s)?,
            SavedTensor::save(&vh)?,
        )),
        liveness: Arc::new(()),
    });
    let gid = next_multi_output_group_id();
    let u_out = raw_u.attach_grad_fn(Arc::new(PolarBackward {
        shared: Arc::clone(&shared),
        group_id: gid,
        out_idx: 0,
        total_outs: 2,
    }));
    let p_out = raw_p.attach_grad_fn(Arc::new(PolarBackward {
        shared,
        group_id: gid,
        out_idx: 1,
        total_outs: 2,
    }));
    Ok((u_out, p_out))
}

impl Tensor {
    /// Computes the inverse of an SPD/HPD matrix from its Cholesky factor (see [`cholesky_inverse`]).
    pub fn cholesky_inverse(&self, upper: bool) -> FireResult<Self> {
        cholesky_inverse(self, upper)
    }

    /// Unpacks compact partial-pivoting LU factors into `(P, L, U)` (see [`lu_unpack`]).
    pub fn lu_unpack(
        lu_data: &Tensor,
        lu_pivots: &Tensor,
        unpack_data: bool,
        unpack_pivots: bool,
    ) -> FireResult<(Option<Self>, Option<Self>, Option<Self>)> {
        lu_unpack(lu_data, lu_pivots, unpack_data, unpack_pivots)
    }

    /// Right polar decomposition `self = U @ P` for `M >= N` matrices (see [`linalg_polar`]).
    pub fn linalg_polar(&self) -> FireResult<(Self, Self)> {
        linalg_polar(self)
    }
}
