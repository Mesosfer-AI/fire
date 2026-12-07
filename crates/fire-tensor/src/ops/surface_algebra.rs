//! Wave 12 algebra, fused arithmetic, cross product, combinations, gradient, `histogramdd`,
//! `cholesky_inverse`, `lu_unpack`, and `linalg.polar` matching PyTorch 2.14.1 forward and
//! reverse-mode / higher-order autograd semantics.
//!
//! - Fused ternary arithmetic: [`addcmul`], [`addcdiv`] (native `fire_backend::run_addcmul` /
//!   `run_addcdiv` with `cpu_fallback_ops == 0` on OpenCL iGPU, broadcast un-reducing, complex
//!   Wirtinger support, and `create_graph = true` / `F64` `gradgradcheck` support).
//! - BLAS-style multiply-add: [`addmv`], [`addbmm`] with `beta == 0.0` NaN-safe autograd
//!   preservation matching `baddbmm` / `addr`.
//! - Cross product: [`cross`] (and [`Tensor::linalg_cross`]) dispatching natively to
//!   `fire_backend::run_cross` across float, integer, and complex dtypes with Wirtinger &
//!   higher-order autograd.
//! - Combinatorics, calculus, and histograms: [`combinations`], [`gradient`], [`histogramdd`].
//! - Linear algebra: [`cholesky_inverse`], [`lu_unpack`], [`linalg_polar`] (exact closed-form
//!   multi-output polar backward with `s_i + s_j` denominators, smooth even at repeated singular
//!   values).

use std::sync::{Arc, Weak};

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::amp::autocast_low_precision;
use crate::ops::indexing::validate_index_dtype;
use crate::ops::linalg_complex::{adjoint, reduce_complex_grad_to_shape};
use crate::ops::linalg_full::{eigh, solve, solve_triangular, svd};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Internal Shared Helpers
// ============================================================================

/// Scales a real floating-point or complex tensor by a real `f64` factor while preserving
/// full `F64` precision and autograd.
#[inline]
fn scale_tensor_f64(t: &Tensor, factor: f64) -> FireResult<Tensor> {
    if factor == 1.0 {
        return Ok(t.clone());
    }
    let c = scalar_const_f64_like(factor, t)?;
    t.mul(&c)
}

/// Reduces a broadcasted real or complex gradient tensor back to `target_shape`,
/// preserving higher-order autograd (`create_graph = true`) and zero OpenCL iGPU fallback.
#[inline]
fn unbroadcast_grad(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if grad.dtype().is_complex() {
        reduce_complex_grad_to_shape(grad, target_shape)
    } else {
        reduce_grad_to_shape(grad, target_shape)
    }
}

/// Matrix conjugate transpose (`X^H`) for complex tensors or transpose (`X^T`) for real tensors.
#[inline]
fn matrix_adj(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        adjoint(x)
    } else {
        x.transpose(-2, -1)
    }
}

/// Validates that `t` has a floating-point or complex dtype.
#[inline]
fn validate_float_or_complex(op: &str, t: &Tensor) -> FireResult<()> {
    if t.dtype().is_floating_point() || t.dtype().is_complex() {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}(): expected floating-point or complex dtype, got {}",
            t.dtype()
        )))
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

/// Concatenates tensors along `dim`, preserving autograd for both real floating-point and complex
/// dtypes.
fn cat_differentiable(tensors: &[&Tensor], dim: isize) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "cat_differentiable(): expects a non-empty tensor slice".into(),
        ));
    };
    if first.dtype().is_complex() && is_grad_enabled() && tensors.iter().any(|t| t.requires_grad())
    {
        let d = first.shape().resolve_dim(dim)?;
        let mut real_parts = Vec::with_capacity(tensors.len());
        for &t in tensors {
            real_parts.push(t.view_as_real()?);
        }
        let refs: Vec<&Tensor> = real_parts.iter().collect();
        return Tensor::cat(&refs, d as isize)?.view_as_complex();
    }
    Tensor::cat(tensors, dim)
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

/// Greatest common divisor for overflow-safe binomial coefficient computation.
#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes exact `C(n, r)` with checked overflow protection.
fn checked_binomial(n: usize, r: usize) -> FireResult<usize> {
    if r > n {
        return Ok(0);
    }
    let k = r.min(n - r);
    let mut acc: u128 = 1;
    for i in 1..=k {
        let num = (n - k + i) as u128;
        let den = i as u128;
        let g = gcd_u128(acc, den);
        acc = (acc / g)
            .checked_mul(num / (den / g))
            .ok_or_else(|| FireError::InvalidArgument("combinations(): count overflow".into()))?;
    }
    usize::try_from(acc)
        .map_err(|_| FireError::InvalidArgument("combinations(): count overflows usize".into()))
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

/// Preserves `bias` in the autograd graph when `beta == 0.0` in [`addmv`] / [`addbmm`] without
/// evaluating `0.0 * bias` (preventing `0.0 * NaN = NaN` in both forward and backward).
struct ZeroBiasKeepRhsBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ZeroBiasKeepRhsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(bias, rhs)| vec![bias.clone(), rhs.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (bias, rhs) = self.state.get()?;
        let g_bias = if bias.requires_grad() {
            Some(Tensor::zeros_like(&bias)?)
        } else {
            None
        };
        let g_rhs = if rhs.requires_grad() {
            Some(grad_output.clone())
        } else {
            None
        };
        Ok(vec![g_bias, g_rhs])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Zero-gradient node for empty-batch (`B == 0`) `addbmm` contractions.
struct ZeroInputsBackward {
    inputs: SavedSlot<Vec<Tensor>>,
}

impl GradNode for ZeroInputsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, _grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        let mut grads = Vec::with_capacity(inputs.len());
        for inp in &inputs {
            if inp.requires_grad() {
                grads.push(Some(Tensor::zeros_like(inp)?));
            } else {
                grads.push(None);
            }
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

/// Differentiable backward for `y = input + value * (tensor1 * tensor2)` supporting broadcast
/// un-reduction, complex Wirtinger conjugation, and higher-order `create_graph = true`.
struct AddcmulBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    value: f64,
}

impl GradNode for AddcmulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, t1, t2, _, _)| vec![inp.clone(), t1.clone(), t2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp, t1, t2, saved_t1, saved_t2) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();

        let g_inp = if inp.requires_grad() {
            Some(unbroadcast_grad(grad_output, inp.shape())?)
        } else {
            None
        };

        let need_t1 = t1.requires_grad();
        let need_t2 = t2.requires_grad();
        if !need_t1 && !need_t2 {
            return Ok(vec![g_inp, None, None]);
        }

        let g_scaled = scale_tensor_f64(grad_output, self.value)?;

        let g_t1 = if need_t1 {
            let t2_val = saved_t2.check_and_get()?;
            let t2_eff = if is_complex {
                t2_val.conj()?
            } else {
                t2_val.clone()
            };
            let raw = g_scaled.mul(&t2_eff)?;
            Some(unbroadcast_grad(&raw, t1.shape())?)
        } else {
            None
        };

        let g_t2 = if need_t2 {
            let t1_val = saved_t1.check_and_get()?;
            let t1_eff = if is_complex {
                t1_val.conj()?
            } else {
                t1_val.clone()
            };
            let raw = g_scaled.mul(&t1_eff)?;
            Some(unbroadcast_grad(&raw, t2.shape())?)
        } else {
            None
        };

        Ok(vec![g_inp, g_t1, g_t2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable backward for `y = input + value * (tensor1 / tensor2)` supporting broadcast
/// un-reduction, complex Wirtinger conjugation, and higher-order `create_graph = true`.
struct AddcdivBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    value: f64,
}

impl GradNode for AddcdivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, t1, t2, _, _)| vec![inp.clone(), t1.clone(), t2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp, t1, t2, saved_t1, saved_t2) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();

        let g_inp = if inp.requires_grad() {
            Some(unbroadcast_grad(grad_output, inp.shape())?)
        } else {
            None
        };

        let need_t1 = t1.requires_grad();
        let need_t2 = t2.requires_grad();
        if !need_t1 && !need_t2 {
            return Ok(vec![g_inp, None, None]);
        }

        let g_scaled = scale_tensor_f64(grad_output, self.value)?;
        let t2_val = saved_t2.check_and_get()?;
        let t2_eff = if is_complex {
            t2_val.conj()?
        } else {
            t2_val.clone()
        };

        let g_t1 = if need_t1 {
            let raw = g_scaled.div(&t2_eff)?;
            Some(unbroadcast_grad(&raw, t1.shape())?)
        } else {
            None
        };

        let g_t2 = if need_t2 {
            let t1_val = saved_t1.check_and_get()?;
            let t1_eff = if is_complex {
                t1_val.conj()?
            } else {
                t1_val.clone()
            };
            let denom = t2_eff.mul(&t2_eff)?;
            let raw = g_scaled.mul(&t1_eff)?.neg()?.div(&denom)?;
            Some(unbroadcast_grad(&raw, t2.shape())?)
        } else {
            None
        };

        Ok(vec![g_inp, g_t1, g_t2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable backward for `cross(a, b, dim)` supporting real and complex Wirtinger
/// gradients (`grad_a = b.conj() x grad_out`, `grad_b = grad_out x a.conj()`), broadcasting,
/// and higher-order `create_graph = true`.
struct CrossBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for CrossBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let is_complex = grad_output.dtype().is_complex();
        let d_opt = Some(self.dim as isize);

        let g_a = if a.requires_grad() {
            let b_val = saved_b.check_and_get()?;
            let b_eff = if is_complex {
                b_val.conj()?
            } else {
                b_val.clone()
            };
            let raw = cross(&b_eff, grad_output, d_opt)?;
            Some(unbroadcast_grad(&raw, a.shape())?)
        } else {
            None
        };

        let g_b = if b.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            let a_eff = if is_complex {
                a_val.conj()?
            } else {
                a_val.clone()
            };
            let raw = cross(grad_output, &a_eff, d_opt)?;
            Some(unbroadcast_grad(&raw, b.shape())?)
        } else {
            None
        };

        Ok(vec![g_a, g_b])
    }

    fn release_variables(&self) {
        self.state.release();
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

// ============================================================================
// 1. Fused Ternary Arithmetic (`addcmul`, `addcdiv`)
// ============================================================================

/// Computes broadcasted `input + value * (tensor1 * tensor2)` via native backend dispatch
/// (`cpu_fallback_ops == 0` on OpenCL iGPU), matching `torch.addcmul`.
///
/// Supports full reverse-mode and higher-order (`create_graph = true`) autograd with broadcast
/// un-reduction and complex Wirtinger conjugation.
pub fn addcmul(
    input: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    value: f64,
) -> FireResult<Tensor> {
    validate_same_device("addcmul", input, tensor1)?;
    validate_same_device("addcmul", input, tensor2)?;
    validate_same_dtype("addcmul", input, tensor1)?;
    validate_same_dtype("addcmul", input, tensor2)?;
    let dtype = input.dtype();
    if dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "addcmul(): Bool dtype is not supported".into(),
        ));
    }

    let s12 = Shape::broadcast(tensor1.shape(), tensor2.shape())?;
    let out_shape = Shape::broadcast(input.shape(), &s12)?;

    let inp_exp = no_grad(|| input.expand(out_shape.dims()))?;
    let t1_exp = no_grad(|| tensor1.expand(out_shape.dims()))?;
    let t2_exp = no_grad(|| tensor2.expand(out_shape.dims()))?;

    let out_buf = Tensor::with_three_views(&inp_exp, &t1_exp, &t2_exp, |vi, v1, v2| {
        fire_backend::run_addcmul(vi, v1, v2, value)
    })?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (input.requires_grad() || tensor1.requires_grad() || tensor2.requires_grad())
    {
        Some(Arc::new(AddcmulBackward {
            state: SavedSlot::new((
                input.clone(),
                tensor1.clone(),
                tensor2.clone(),
                SavedTensor::save(tensor1)?,
                SavedTensor::save(tensor2)?,
            )),
            value,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

/// Computes broadcasted `input + value * (tensor1 / tensor2)` via native backend dispatch
/// (`cpu_fallback_ops == 0` on OpenCL iGPU), matching `torch.addcdiv`.
///
/// Supports full reverse-mode and higher-order (`create_graph = true`) autograd with broadcast
/// un-reduction and complex Wirtinger conjugation.
pub fn addcdiv(
    input: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    value: f64,
) -> FireResult<Tensor> {
    validate_same_device("addcdiv", input, tensor1)?;
    validate_same_device("addcdiv", input, tensor2)?;
    validate_same_dtype("addcdiv", input, tensor1)?;
    validate_same_dtype("addcdiv", input, tensor2)?;
    validate_float_or_complex("addcdiv", input)?;
    let dtype = input.dtype();

    let s12 = Shape::broadcast(tensor1.shape(), tensor2.shape())?;
    let out_shape = Shape::broadcast(input.shape(), &s12)?;

    let inp_exp = no_grad(|| input.expand(out_shape.dims()))?;
    let t1_exp = no_grad(|| tensor1.expand(out_shape.dims()))?;
    let t2_exp = no_grad(|| tensor2.expand(out_shape.dims()))?;

    let out_buf = Tensor::with_three_views(&inp_exp, &t1_exp, &t2_exp, |vi, v1, v2| {
        fire_backend::run_addcdiv(vi, v1, v2, value)
    })?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (input.requires_grad() || tensor1.requires_grad() || tensor2.requires_grad())
    {
        Some(Arc::new(AddcdivBackward {
            state: SavedSlot::new((
                input.clone(),
                tensor1.clone(),
                tensor2.clone(),
                SavedTensor::save(tensor1)?,
                SavedTensor::save(tensor2)?,
            )),
            value,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

// ============================================================================
// 2. Matrix-Vector & Batched Matrix Multiply-Add (`addmv`, `addbmm`)
// ============================================================================

/// Computes `beta * input + alpha * (mat @ vec)` for 2-D `mat [M, K]`, 1-D `vec [K]`, and
/// `input` broadcastable to `[M]`, matching `torch.addmv`.
///
/// When `beta == 0.0`, `input` is not multiplied by `0.0` (so `NaN`s in `input` do not pollute
/// the output) while preserving a zero gradient for `input` if `input.requires_grad()`.
pub fn addmv(
    input: &Tensor,
    mat: &Tensor,
    vec: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addmv", input, mat)?;
    validate_same_device("addmv", mat, vec)?;

    let is_complex =
        input.dtype().is_complex() || mat.dtype().is_complex() || vec.dtype().is_complex();
    let (bias, m, v) = if is_complex {
        validate_same_dtype("addmv", input, mat)?;
        validate_same_dtype("addmv", mat, vec)?;
        (input.clone(), mat.clone(), vec.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let m = autocast_low_precision(mat)?;
        let v = autocast_low_precision(vec)?;
        validate_same_dtype("addmv", &bias, &m)?;
        validate_same_dtype("addmv", &m, &v)?;
        validate_float_dtype("addmv", &bias)?;
        (bias, m, v)
    };

    if m.rank() != 2 || v.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): expected 2D mat [M, K] and 1D vec [K], got {} and {}",
            m.shape(),
            v.shape()
        )));
    }
    if m.dims()[1] != v.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): size mismatch between mat {} and vec {}",
            m.shape(),
            v.shape()
        )));
    }
    let out_shape = Shape::try_new(&[m.dims()[0]])?;
    let bcast = Shape::broadcast(bias.shape(), &out_shape)?;
    if bcast != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addmv(): input shape {} cannot broadcast to output shape {out_shape}",
            bias.shape()
        )));
    }

    let mv = m.matmul(&v.unsqueeze(1)?)?.squeeze_dim(1)?;
    let rhs = scale_tensor_f64(&mv, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

/// Computes `beta * input + alpha * sum_b (batch1[b] @ batch2[b])` for 3-D `batch1 [B, M, K]`,
/// 3-D `batch2 [B, K, N]`, and `input` broadcastable to `[M, N]`, matching `torch.addbmm`.
///
/// When `beta == 0.0`, `input` is not multiplied by `0.0` (so `NaN`s in `input` do not pollute
/// the output) while preserving a zero gradient for `input` if `input.requires_grad()`.
pub fn addbmm(
    input: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addbmm", input, batch1)?;
    validate_same_device("addbmm", batch1, batch2)?;

    let is_complex =
        input.dtype().is_complex() || batch1.dtype().is_complex() || batch2.dtype().is_complex();
    let (bias, b1, b2) = if is_complex {
        validate_same_dtype("addbmm", input, batch1)?;
        validate_same_dtype("addbmm", batch1, batch2)?;
        (input.clone(), batch1.clone(), batch2.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let b1 = autocast_low_precision(batch1)?;
        let b2 = autocast_low_precision(batch2)?;
        validate_same_dtype("addbmm", &bias, &b1)?;
        validate_same_dtype("addbmm", &b1, &b2)?;
        validate_float_dtype("addbmm", &bias)?;
        (bias, b1, b2)
    };

    if b1.rank() != 3 || b2.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): expected 3D batch1 [B, M, K] and batch2 [B, K, N], got {} and {}",
            b1.shape(),
            b2.shape()
        )));
    }
    if b1.dims()[0] != b2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): batch size mismatch ({} vs {})",
            b1.shape(),
            b2.shape()
        )));
    }
    if b1.dims()[2] != b2.dims()[1] {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): inner dimension mismatch ({} vs {})",
            b1.shape(),
            b2.shape()
        )));
    }

    let m = b1.dims()[1];
    let n = b2.dims()[2];
    let out_shape = Shape::try_new(&[m, n])?;
    let bcast = Shape::broadcast(bias.shape(), &out_shape)?;
    if bcast != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addbmm(): input shape {} cannot broadcast to output shape {out_shape}",
            bias.shape()
        )));
    }

    let bmm_sum = if b1.dims()[0] == 0 {
        let raw = Tensor::zeros(&[m, n], b1.dtype(), b1.device())?;
        if is_grad_enabled() && (b1.requires_grad() || b2.requires_grad()) {
            let mut deps = Vec::new();
            if b1.requires_grad() {
                deps.push(b1);
            }
            if b2.requires_grad() {
                deps.push(b2);
            }
            raw.attach_grad_fn(Arc::new(ZeroInputsBackward {
                inputs: SavedSlot::new(deps),
            }))
        } else {
            raw
        }
    } else {
        let prod = b1.matmul(&b2)?;
        if is_complex {
            prod.view_as_real()?.sum_dim(0, false)?.view_as_complex()?
        } else {
            prod.sum_dims(&[0], false)?
        }
    };

    let rhs = scale_tensor_f64(&bmm_sum, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

// ============================================================================
// 3. Cross Product (`cross` / `linalg_cross`)
// ============================================================================

/// Computes the 3-element vector cross product `a x b` along optional `dim` via native backend
/// dispatch (`fire_backend::run_cross`, `cpu_fallback_ops == 0` on OpenCL iGPU), supporting
/// floating-point, integer, and complex (`Complex64`/`Complex128`) dtypes with exact Wirtinger
/// and higher-order (`create_graph = true`) autograd, matching `torch.cross` / `torch.linalg.cross`.
///
/// If `dim` is `None`, selects the first dimension of size 3.
pub fn cross(a: &Tensor, b: &Tensor, dim: Option<isize>) -> FireResult<Tensor> {
    validate_same_device("cross", a, b)?;
    validate_same_dtype("cross", a, b)?;
    let dtype = a.dtype();
    if dtype == DType::Bool {
        return Err(FireError::DTypeMismatch(
            "cross(): Bool dtype is not supported".into(),
        ));
    }

    if a.rank() != b.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "cross(): inputs must have the same number of dimensions, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let rank = a.rank();
    let d = match dim {
        Some(raw_d) => {
            if rank == 0 {
                return Err(FireError::ShapeMismatch(
                    "cross(): inputs must have at least 1 dimension of size 3".into(),
                ));
            }
            let resolved = a.shape().resolve_dim(raw_d)?;
            if a.dims()[resolved] != 3 || b.dims()[resolved] != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "cross(): dimension {raw_d} (resolved {resolved}) must have size 3 in both inputs, got {} and {}",
                    a.shape(),
                    b.shape()
                )));
            }
            resolved
        }
        None => (0..rank)
            .find(|&i| a.dims()[i] == 3 && b.dims()[i] == 3)
            .ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "cross(): no dimension of size 3 found in both inputs {} and {}",
                    a.shape(),
                    b.shape()
                ))
            })?,
    };
    let out_shape = Shape::broadcast(a.shape(), b.shape())?;

    let a_exp = no_grad(|| a.expand(out_shape.dims()))?;
    let b_exp = no_grad(|| b.expand(out_shape.dims()))?;

    let out_buf =
        Tensor::with_two_views(&a_exp, &b_exp, |va, vb| fire_backend::run_cross(va, vb, d))?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
        && dtype.supports_autograd()
        && (a.requires_grad() || b.requires_grad())
    {
        Some(Arc::new(CrossBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(a)?,
                SavedTensor::save(b)?,
            )),
            dim: d,
        }))
    } else {
        None
    };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, dtype, grad_fn,
    ))
}

// ============================================================================
// 4. Combinations (`combinations`)
// ============================================================================

/// Generates all length-`r` combinations of elements from 1-D tensor `input` in exact
/// lexicographic order, returning shape `[num_combos, r]` of the same dtype and device,
/// matching `torch.combinations`.
///
/// Uses native `take_along_dim` + `reshape` so OpenCL iGPU execution incurs zero CPU fallback
/// and preserves autograd for floating-point inputs.
pub fn combinations(input: &Tensor, r: usize, with_replacement: bool) -> FireResult<Tensor> {
    if input.rank() != 1 {
        return Err(FireError::InvalidArgument(format!(
            "combinations(): expected a 1D tensor, got shape {}",
            input.shape()
        )));
    }
    let n = input.dims()[0];
    let dtype = input.dtype();
    let device = input.device();

    if r == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }
    if n == 0 || (!with_replacement && r > n) {
        let out = Tensor::zeros(&[0, r], dtype, device)?;
        if is_grad_enabled() && input.requires_grad() && dtype.supports_autograd() {
            return Ok(out.attach_grad_fn(Arc::new(ZeroInputsBackward {
                inputs: SavedSlot::new(vec![input.clone()]),
            })));
        }
        return Ok(out);
    }

    let num_combos = if with_replacement {
        let top = n
            .checked_add(r - 1)
            .ok_or_else(|| FireError::InvalidArgument("combinations(): size overflow".into()))?;
        checked_binomial(top, r)?
    } else {
        checked_binomial(n, r)?
    };
    let total_indices = num_combos.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument("combinations(): output numel overflow".into())
    })?;

    if device == Device::Meta {
        return Tensor::zeros(&[num_combos, r], dtype, Device::Meta);
    }

    let mut cur: Vec<usize> = if with_replacement {
        vec![0usize; r]
    } else {
        (0..r).collect()
    };

    let idx_tensor = if n <= i32::MAX as usize {
        let mut flat = Vec::with_capacity(total_indices);
        loop {
            for &c in &cur {
                flat.push(c as i32);
            }
            let mut pos = None;
            for i in (0..r).rev() {
                let limit = if with_replacement { n - 1 } else { n - r + i };
                if cur[i] < limit {
                    pos = Some(i);
                    break;
                }
            }
            let Some(p) = pos else {
                break;
            };
            cur[p] += 1;
            for j in (p + 1)..r {
                cur[j] = if with_replacement {
                    cur[p]
                } else {
                    cur[j - 1] + 1
                };
            }
        }
        Tensor::from_i32(&flat, &[total_indices], device)?
    } else {
        let mut flat = Vec::with_capacity(total_indices);
        loop {
            for &c in &cur {
                let c_i64 = i64::try_from(c).map_err(|_| {
                    FireError::InvalidArgument("combinations(): index overflows i64".into())
                })?;
                flat.push(c_i64);
            }
            let mut pos = None;
            for i in (0..r).rev() {
                let limit = if with_replacement { n - 1 } else { n - r + i };
                if cur[i] < limit {
                    pos = Some(i);
                    break;
                }
            }
            let Some(p) = pos else {
                break;
            };
            cur[p] += 1;
            for j in (p + 1)..r {
                cur[j] = if with_replacement {
                    cur[p]
                } else {
                    cur[j - 1] + 1
                };
            }
        }
        Tensor::from_i64(&flat, &[total_indices], device)?
    };

    input
        .take_along_dim(&idx_tensor, 0)?
        .reshape(&[num_combos, r])
}

// ============================================================================
// 5. Numerical Gradient (`gradient`)
// ============================================================================

/// Estimates the partial derivatives of `input` along `dims` (defaults to all dimensions) using
/// second-order centered differences in the interior and first- or second-order (`edge_order` in
/// `{1, 2}`) one-sided differences at the boundaries, matching `torch.gradient`.
///
/// Composed strictly from differentiable `narrow`, arithmetic, and `cat` primitives so both
/// forward and backward execute with zero CPU fallback on OpenCL iGPU.
pub fn gradient(
    input: &Tensor,
    spacing: Option<&[f64]>,
    dims: Option<&[isize]>,
    edge_order: usize,
) -> FireResult<Vec<Tensor>> {
    validate_float_or_complex("gradient", input)?;
    if edge_order != 1 && edge_order != 2 {
        return Err(FireError::InvalidArgument(format!(
            "gradient(): edge_order must be 1 or 2, got {edge_order}"
        )));
    }

    let rank = input.rank();
    let resolved_dims: Vec<usize> = match dims {
        None => (0..rank).collect(),
        Some(raw_dims) => {
            let mut seen = vec![false; rank];
            let mut out = Vec::with_capacity(raw_dims.len());
            for &raw_d in raw_dims {
                let d = input.shape().resolve_dim(raw_d)?;
                if seen[d] {
                    return Err(FireError::InvalidArgument(format!(
                        "gradient(): duplicate dimension {raw_d} (resolved {d})"
                    )));
                }
                seen[d] = true;
                out.push(d);
            }
            out
        }
    };

    let spacings: Vec<f64> = match spacing {
        None => vec![1.0; resolved_dims.len()],
        Some(sp) => {
            if sp.len() == 1 {
                vec![sp[0]; resolved_dims.len()]
            } else if sp.len() == resolved_dims.len() {
                sp.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "gradient(): spacing length ({}) must be 1 or match dims length ({})",
                    sp.len(),
                    resolved_dims.len()
                )));
            }
        }
    };

    let min_len = edge_order + 1;
    let mut outputs = Vec::with_capacity(resolved_dims.len());

    for (&d, &h) in resolved_dims.iter().zip(&spacings) {
        let n = input.dims()[d];
        if n < min_len {
            return Err(FireError::InvalidArgument(format!(
                "gradient(): dimension {d} has size {n}, which is smaller than edge_order + 1 ({min_len})"
            )));
        }

        let d_i = d as isize;
        let two_h_t = scalar_const_f64_like(2.0 * h, input)?;

        let (left, right) = if edge_order == 1 {
            let h_t = scalar_const_f64_like(h, input)?;
            let l = input
                .narrow(d_i, 1, 1)?
                .sub(&input.narrow(d_i, 0, 1)?)?
                .div(&h_t)?;
            let r = input
                .narrow(d_i, n - 1, 1)?
                .sub(&input.narrow(d_i, n - 2, 1)?)?
                .div(&h_t)?;
            (l, r)
        } else {
            let c_neg3 = scalar_const_f64_like(-3.0, input)?;
            let c_3 = scalar_const_f64_like(3.0, input)?;
            let c_4 = scalar_const_f64_like(4.0, input)?;
            let l = input
                .narrow(d_i, 0, 1)?
                .mul(&c_neg3)?
                .add(&input.narrow(d_i, 1, 1)?.mul(&c_4)?)?
                .sub(&input.narrow(d_i, 2, 1)?)?
                .div(&two_h_t)?;
            let r = input
                .narrow(d_i, n - 1, 1)?
                .mul(&c_3)?
                .sub(&input.narrow(d_i, n - 2, 1)?.mul(&c_4)?)?
                .add(&input.narrow(d_i, n - 3, 1)?)?
                .div(&two_h_t)?;
            (l, r)
        };

        let grad_d = if n == 2 {
            cat_differentiable(&[&left, &right], d_i)?
        } else {
            let mid = input
                .narrow(d_i, 2, n - 2)?
                .sub(&input.narrow(d_i, 0, n - 2)?)?
                .div(&two_h_t)?;
            cat_differentiable(&[&left, &mid, &right], d_i)?
        };
        outputs.push(grad_d);
    }

    Ok(outputs)
}

// ============================================================================
// 6. Multidimensional Histogram (`histogramdd`)
// ============================================================================

/// Computes a multidimensional histogram `(hist, bin_edges)` over sample coordinates of shape
/// `[..., D]` (flattening leading dimensions to `[N, D]`), matching `torch.histogramdd`.
///
/// Bin intervals are half-open `[edge[k], edge[k + 1])` for `k < b - 1` and closed
/// `[edge[b - 1], edge[b]]` on the final bin. When `density == true`, each bin count is divided by
/// `total_in_range * bin_volume`.
pub fn histogramdd(
    input: &Tensor,
    bins: &[usize],
    range: Option<&[(f64, f64)]>,
    density: bool,
) -> FireResult<(Tensor, Vec<Tensor>)> {
    validate_float_dtype("histogramdd", input)?;
    let rank = input.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "histogramdd(): input must have at least 2 dimensions [..., D], got shape {}",
            input.shape()
        )));
    }
    let dims = input.dims();
    let d_count = dims[rank - 1];
    if d_count == 0 {
        return Err(FireError::InvalidArgument(
            "histogramdd(): coordinate dimension D must be >= 1".into(),
        ));
    }
    if bins.len() != d_count {
        return Err(FireError::InvalidArgument(format!(
            "histogramdd(): bins length ({}) must match input last dimension ({d_count})",
            bins.len()
        )));
    }
    let mut total_bins = 1usize;
    for (ax, &b) in bins.iter().enumerate() {
        if b == 0 {
            return Err(FireError::InvalidArgument(format!(
                "histogramdd(): bins[{ax}] must be >= 1, got 0"
            )));
        }
        total_bins = total_bins.checked_mul(b).ok_or_else(|| {
            FireError::InvalidArgument("histogramdd(): total bin count overflow".into())
        })?;
    }
    if let Some(rng) = range {
        if rng.len() != d_count {
            return Err(FireError::InvalidArgument(format!(
                "histogramdd(): range length ({}) must match input last dimension ({d_count})",
                rng.len()
            )));
        }
        for (ax, &(lo, hi)) in rng.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "histogramdd(): range[{ax}] = ({lo}, {hi}) must be finite"
                )));
            }
            if lo > hi {
                return Err(FireError::InvalidArgument(format!(
                    "histogramdd(): range[{ax}] lower bound {lo} exceeds upper bound {hi}"
                )));
            }
        }
    }

    let dtype = input.dtype();
    let device = input.device();
    let n_samples: usize = dims[..rank - 1].iter().try_fold(1usize, |acc, &sz| {
        acc.checked_mul(sz).ok_or_else(|| {
            FireError::InvalidArgument("histogramdd(): sample count overflow".into())
        })
    })?;

    if device == Device::Meta {
        let hist = Tensor::zeros(bins, dtype, Device::Meta)?;
        let mut edges = Vec::with_capacity(d_count);
        for &b in bins {
            edges.push(Tensor::zeros(&[b + 1], dtype, Device::Meta)?);
        }
        return Ok((hist, edges));
    }

    let mut bin_strides = vec![1usize; d_count];
    for ax in (0..d_count.saturating_sub(1)).rev() {
        bin_strides[ax] = bin_strides[ax + 1] * bins[ax + 1];
    }

    // Native zero-fallback OpenCL iGPU path when explicit ranges are provided on F32.
    if device == Device::Igpu
        && dtype == DType::F32
        && n_samples > 0
        && total_bins <= 8_388_607
        && range.is_some()
    {
        if let Some(rng) = range {
            return no_grad(|| -> FireResult<(Tensor, Vec<Tensor>)> {
                let flat_x = input.reshape(&[n_samples, d_count])?;
                let mut edges_tensors = Vec::with_capacity(d_count);
                let mut flat_bin_f = Tensor::zeros(&[n_samples], DType::F32, device)?;
                let mut in_range = Tensor::full_with_dtype(&[n_samples], 1.0, DType::Bool, device)?;

                for ax in 0..d_count {
                    let b = bins[ax];
                    let (mut lo, mut hi) = rng[ax];
                    if lo == hi {
                        lo -= 0.5;
                        hi += 0.5;
                    }
                    let edges_d = Tensor::linspace(lo, hi, b + 1, dtype, device)?;
                    let col = flat_x.select(1, ax as isize)?;
                    let lo_f = f64::from(lo as f32);
                    let hi_f = f64::from(hi as f32);
                    let in_ax = col.ge_scalar(lo_f)?.logical_and(&col.le_scalar(hi_f)?)?;
                    in_range = in_range.logical_and(&in_ax)?;

                    // `right = true` (upper_bound): first edge strictly greater than `col`.
                    let pos_i32 = edges_d.searchsorted(&col, true, true)?;
                    let pos_f = pos_i32.to_dtype(DType::F32)?;
                    let one_f = Tensor::full_with_dtype(&[], 1.0, DType::F32, device)?;
                    let bin_k = pos_f.sub(&one_f)?.clamp(Some(0.0), Some((b - 1) as f64))?;
                    let stride_f =
                        Tensor::full_with_dtype(&[], bin_strides[ax] as f64, DType::F32, device)?;
                    flat_bin_f = flat_bin_f.add(&bin_k.mul(&stride_f)?)?;
                    edges_tensors.push(edges_d);
                }

                let zeros_n = Tensor::zeros(&[n_samples], DType::F32, device)?;
                let ones_n = Tensor::ones(&[n_samples], DType::F32, device)?;
                let safe_idx =
                    Tensor::where_cond(&in_range, &flat_bin_f, &zeros_n)?.to_dtype(DType::I32)?;
                let weights = Tensor::where_cond(&in_range, &ones_n, &zeros_n)?;

                let counts_flat = Tensor::zeros(&[total_bins], DType::F32, device)?
                    .scatter_add(0, &safe_idx, &weights)?;
                let mut hist = counts_flat.reshape(bins)?;

                if density {
                    let total_t = weights.sum_dims(&[], false)?;
                    let mut vol = Tensor::ones(bins, DType::F32, device)?;
                    for ax in 0..d_count {
                        let b = bins[ax];
                        let ed = &edges_tensors[ax];
                        let w = ed.narrow(0, 1, b)?.sub(&ed.narrow(0, 0, b)?)?;
                        let mut view_shape = vec![1usize; d_count];
                        view_shape[ax] = b;
                        vol = vol.mul(&w.reshape(&view_shape)?)?;
                    }
                    hist = hist.div(&vol.mul(&total_t)?)?;
                }
                Ok((hist, edges_tensors))
            });
        }
    }

    crate::record_host_fallback(device);
    let data = if n_samples == 0 {
        Vec::new()
    } else {
        input.to_f64_vec()?
    };

    let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(d_count);
    for ax in 0..d_count {
        let (mut lo, mut hi) = if let Some(rng) = range {
            rng[ax]
        } else if n_samples == 0 {
            (0.0, 1.0)
        } else {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for i in 0..n_samples {
                let v = data[i * d_count + ax];
                if !v.is_finite() {
                    return Err(FireError::InvalidArgument(format!(
                        "histogramdd(): non-finite value encountered along dim {ax} without explicit range"
                    )));
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            (min_v, max_v)
        };
        if lo == hi {
            lo -= 0.5;
            hi += 0.5;
        }
        bounds.push((lo, hi));
    }

    let quantize = |v: f64| -> f64 {
        match dtype {
            DType::F32 => f64::from(v as f32),
            DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(v as f32))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v as f32))),
            DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(
                v as f32,
            ))),
            DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(
                v as f32,
            ))),
            _ => v,
        }
    };

    let mut edge_vecs: Vec<Vec<f64>> = Vec::with_capacity(d_count);
    let mut edges_tensors: Vec<Tensor> = Vec::with_capacity(d_count);
    for (ax, &b) in bins.iter().enumerate() {
        let (lo, hi) = bounds[ax];
        let denom = b as f64;
        let mut ev = Vec::with_capacity(b + 1);
        for k in 0..=b {
            let raw = if k == b {
                hi
            } else {
                lo + (hi - lo) * (k as f64) / denom
            };
            ev.push(quantize(raw));
        }
        edges_tensors.push(Tensor::linspace(lo, hi, b + 1, dtype, device)?);
        edge_vecs.push(ev);
    }

    let mut counts = vec![0.0f64; total_bins];
    let mut total_in_range = 0.0f64;
    for i in 0..n_samples {
        let mut flat_bin = 0usize;
        let mut valid = true;
        for ax in 0..d_count {
            let v = data[i * d_count + ax];
            let edges = &edge_vecs[ax];
            let b = bins[ax];
            let lo = edges[0];
            let hi = edges[b];
            if !v.is_finite() || v < lo || v > hi {
                valid = false;
                break;
            }
            let k = if v == hi {
                b - 1
            } else {
                let pos = edges.partition_point(|&e| e <= v);
                pos.saturating_sub(1).min(b - 1)
            };
            flat_bin += k * bin_strides[ax];
        }
        if valid {
            counts[flat_bin] += 1.0;
            total_in_range += 1.0;
        }
    }

    if density {
        for (flat_idx, slot) in counts.iter_mut().enumerate() {
            let mut rem = flat_idx;
            let mut vol = 1.0f64;
            for ax in 0..d_count {
                let k = rem / bin_strides[ax];
                rem %= bin_strides[ax];
                vol *= edge_vecs[ax][k + 1] - edge_vecs[ax][k];
            }
            *slot /= total_in_range * vol;
        }
    }

    let mut hist_bytes = Vec::with_capacity(checked_byte_len(total_bins, dtype)?);
    for &c in &counts {
        let (pat, width) = encode_scalar(c, dtype);
        hist_bytes.extend_from_slice(&pat[..width]);
    }
    let hist = Tensor::from_bytes(&hist_bytes, bins, dtype, device)?;
    Ok((hist, edges_tensors))
}

// ============================================================================
// 7. Cholesky Inverse (`cholesky_inverse`)
// ============================================================================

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

// ============================================================================
// 8. LU Unpack (`lu_unpack`)
// ============================================================================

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

// ============================================================================
// 9. Right Polar Decomposition (`linalg_polar`)
// ============================================================================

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

// ============================================================================
// 10. Ergonomic `Tensor` Inherent Methods
// ============================================================================

impl Tensor {
    /// Elementwise fused multiply-add `self + value * (tensor1 * tensor2)` (see [`addcmul`]).
    pub fn addcmul(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        addcmul(self, tensor1, tensor2, value)
    }

    /// Elementwise fused divide-add `self + value * (tensor1 / tensor2)` (see [`addcdiv`]).
    pub fn addcdiv(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        addcdiv(self, tensor1, tensor2, value)
    }

    /// Matrix-vector multiply-add `beta * self + alpha * (mat @ vec)` (see [`addmv`]).
    pub fn addmv(&self, mat: &Tensor, vec: &Tensor, beta: f64, alpha: f64) -> FireResult<Self> {
        addmv(self, mat, vec, beta, alpha)
    }

    /// Summed batched matrix multiply-add `beta * self + alpha * sum_b(b1[b] @ b2[b])` (see [`addbmm`]).
    pub fn addbmm(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<Self> {
        addbmm(self, batch1, batch2, beta, alpha)
    }

    /// Vector cross product `self x other` along optional `dim` supporting float, integer, and
    /// complex dtypes with Wirtinger autograd (see [`cross`]).
    ///
    /// Named `linalg_cross` on `Tensor` to preserve backward compatibility with the existing
    /// Wave 9 `Tensor::cross(&self, other: &Tensor, dim: isize)` signature in `ops::linalg_full`.
    pub fn linalg_cross(&self, other: &Tensor, dim: Option<isize>) -> FireResult<Self> {
        cross(self, other, dim)
    }

    /// Generates all length-`r` lexicographic combinations of a 1-D tensor (see [`combinations`]).
    pub fn combinations(&self, r: usize, with_replacement: bool) -> FireResult<Self> {
        combinations(self, r, with_replacement)
    }

    /// Estimates numerical partial derivatives along `dims` (see [`gradient`]).
    pub fn gradient(
        &self,
        spacing: Option<&[f64]>,
        dims: Option<&[isize]>,
        edge_order: usize,
    ) -> FireResult<Vec<Self>> {
        gradient(self, spacing, dims, edge_order)
    }

    /// Computes a multidimensional histogram `(hist, bin_edges)` (see [`histogramdd`]).
    pub fn histogramdd(
        &self,
        bins: &[usize],
        range: Option<&[(f64, f64)]>,
        density: bool,
    ) -> FireResult<(Self, Vec<Self>)> {
        histogramdd(self, bins, range, density)
    }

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

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::autograd::grad_ext;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
    use crate::ops::gradgradcheck::{gradgradcheck, GradgradcheckConfig};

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

    #[test]
    fn addcmul_addcdiv_broadcast_gradcheck_and_second_order() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let inp = Tensor::from_f64(&[0.5, -1.0, 2.0, 0.2, 1.3, -0.7], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let t1 =
            Tensor::from_f64(&[1.2, -0.4, 0.9], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        let t2 = Tensor::from_f64(&[1.5, -2.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);

        gradcheck(
            |xs| xs[0].addcmul(&xs[1], &xs[2], 0.75),
            &[&inp, &t1, &t2],
            cfg,
        )?;
        gradcheck(
            |xs| xs[0].addcdiv(&xs[1], &xs[2], -0.5),
            &[&inp, &t1, &t2],
            cfg,
        )?;

        // Second-order (`create_graph = true`) verification on addcmul:
        // f(x, t1, t2) = sum(x + 1.4 * t1 * t2) => g1_t1 = 1.4 * t2, g1_t2 = 1.4 * t1
        // => d/dt1 sum(g1_t1^2 + g1_t2^2) = 2 * 1.4^2 * t1.
        let x = Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
        let a = Tensor::from_f64(&[0.5, -0.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(&[-0.2, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
        let y = x.addcmul(&a, &b, 1.4)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[y],
            &[x.clone(), a.clone(), b.clone()],
            None,
            false,
            true,
            false,
        )?;
        let g1_a = g1[1]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing g1_a".into()))?;
        let g1_b = g1[2]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing g1_b".into()))?;
        let sq = g1_a
            .mul(g1_a)?
            .sum_dims(&[], false)?
            .add(&g1_b.mul(g1_b)?.sum_dims(&[], false)?)?;
        let g2 = grad_ext(&[sq], &[a.clone(), b.clone()], None, false, false, false)?;
        let g2_a = g2[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing g2_a".into()))?;
        let g2_b = g2[1]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing g2_b".into()))?;
        let k = 2.0 * 1.4 * 1.4;
        assert_close_f64(
            "addcmul.g2_a",
            &g2_a.to_f64_vec()?,
            &[0.5 * k, -0.4 * k, 0.8 * k],
            1e-11,
        );
        assert_close_f64(
            "addcmul.g2_b",
            &g2_b.to_f64_vec()?,
            &[-0.2 * k, 0.9 * k, 0.3 * k],
            1e-11,
        );
        Ok(())
    }

    #[test]
    fn addmv_addbmm_beta0_nan_guard_and_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let inp1 = Tensor::from_f64(&[0.5, -1.2, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        let mat = Tensor::from_f64(
            &[
                1.0, -0.5, 0.2, 0.7, -0.3, 1.4, 0.6, -0.9, 0.4, 0.8, -1.1, 0.5,
            ],
            &[3, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let vec =
            Tensor::from_f64(&[0.3, -0.8, 1.2, 0.5], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| xs[0].addmv(&xs[1], &xs[2], 0.6, 1.4),
            &[&inp1, &mat, &vec],
            cfg,
        )?;

        let nan_v = Tensor::full_with_dtype(&[3], f64::NAN, DType::F64, Device::Cpu)?
            .with_requires_grad(true);
        let y_mv = nan_v.addmv(&mat, &vec, 0.0, 1.25)?;
        assert!(y_mv.to_f64_vec()?.iter().all(|v| v.is_finite()));
        let g_mv = grad_ext(
            &[y_mv.sum_dims(&[], false)?],
            &[nan_v.clone(), mat.clone(), vec.clone()],
            None,
            false,
            false,
            false,
        )?;
        assert_close_f64(
            "addmv.beta0.g_in",
            &g_mv[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("missing addmv g_in".into()))?
                .to_f64_vec()?,
            &[0.0; 3],
            0.0,
        );

        let inp2 = Tensor::from_f64(&[0.4, -0.6, 0.9, -0.2, 0.5, 0.1], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let b1 = Tensor::from_f64(
            &(0..16).map(|i| (i as f64) * 0.17 - 1.1).collect::<Vec<_>>(),
            &[2, 2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b2 = Tensor::from_f64(
            &(0..24).map(|i| (i as f64) * 0.13 - 0.9).collect::<Vec<_>>(),
            &[2, 4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| xs[0].addbmm(&xs[1], &xs[2], 0.8, 0.5),
            &[&inp2, &b1, &b2],
            cfg,
        )?;

        let nan_m = Tensor::full_with_dtype(&[2, 3], f64::NAN, DType::F64, Device::Cpu)?
            .with_requires_grad(true);
        let y_bmm = nan_m.addbmm(&b1, &b2, 0.0, 1.0)?;
        assert!(y_bmm.to_f64_vec()?.iter().all(|v| v.is_finite()));
        let g_bmm = grad_ext(
            &[y_bmm.sum_dims(&[], false)?],
            &[nan_m],
            None,
            false,
            false,
            false,
        )?;
        assert_close_f64(
            "addbmm.beta0.g_in",
            &g_bmm[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("missing addbmm g_in".into()))?
                .to_f64_vec()?,
            &[0.0; 6],
            0.0,
        );
        Ok(())
    }

    #[test]
    fn cross_real_complex_combinations_gradient_histogramdd() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let a = Tensor::from_f64(&[1.2, -0.7, 0.5, -0.4, 1.6, 0.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let b = Tensor::from_f64(&[0.8, 1.1, -0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|xs| xs[0].linalg_cross(&xs[1], Some(-1)), &[&a, &b], cfg)?;

        let bad = Tensor::zeros(&[2, 4], DType::F32, Device::Cpu)?;
        assert!(matches!(
            bad.linalg_cross(&bad, Some(-1)),
            Err(FireError::ShapeMismatch(_))
        ));

        // Complex cross product Wirtinger check: a = (1, 0, 0), b = (0, i, 0), c = (0, 0, i).
        let ca = Tensor::from_c128(&[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)], &[3], Device::Cpu)?
            .with_requires_grad(true);
        let cb = Tensor::from_c128(&[(0.0, 0.0), (0.0, 1.0), (0.0, 0.0)], &[3], Device::Cpu)?
            .with_requires_grad(true);
        let cc = ca.linalg_cross(&cb, None)?;
        let loss = cc.imag()?.narrow(0, 2, 1)?.squeeze_dim(0)?;
        let cg = grad_ext(&[loss], &[ca, cb], None, false, false, false)?;
        let ga_v = cg[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing complex cross ga".into()))?
            .to_c128_vec()?;
        let gb_v = cg[1]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("missing complex cross gb".into()))?
            .to_c128_vec()?;
        assert!((ga_v[0].0 - 1.0).abs() < 1e-12 && ga_v[0].1.abs() < 1e-12);
        assert!(gb_v[1].0.abs() < 1e-12 && (gb_v[1].1 - 1.0).abs() < 1e-12);

        // Combinations
        let v4 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let c_no = v4.combinations(2, false)?;
        assert_eq!(c_no.dims(), &[6, 2]);
        assert_close_f64(
            "combinations.no_rep",
            &c_no.to_f64_vec()?,
            &[1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 3.0, 2.0, 4.0, 3.0, 4.0],
            1e-12,
        );
        let v3 = Tensor::from_f64(&[1.5, 2.5, 4.0], &[3], Device::Cpu)?;
        let c_rep = v3.combinations(2, true)?;
        assert_eq!(c_rep.dims(), &[6, 2]);
        assert_close_f64(
            "combinations.with_rep",
            &c_rep.to_f64_vec()?,
            &[1.5, 1.5, 1.5, 2.5, 1.5, 4.0, 2.5, 2.5, 2.5, 4.0, 4.0, 4.0],
            1e-12,
        );
        assert_eq!(v3.combinations(0, false)?.dims(), &[0]);
        assert_eq!(v3.combinations(5, false)?.dims(), &[0, 5]);

        // Cross product rejects mismatched ranks and size-1 broadcast along cross dim.
        let r1 = Tensor::zeros(&[3], DType::F64, Device::Cpu)?;
        let r2 = Tensor::zeros(&[2, 3], DType::F64, Device::Cpu)?;
        let r2_one = Tensor::zeros(&[2, 1], DType::F64, Device::Cpu)?;
        assert!(matches!(
            r2.linalg_cross(&r1, Some(-1)),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            r2.linalg_cross(&r2_one, Some(-1)),
            Err(FireError::ShapeMismatch(_))
        ));

        // Combinations empty [0, r] preserves requires_grad and produces zero grad.
        let v3_g = v3.clone_tensor()?.with_requires_grad(true);
        let c_empty = v3_g.combinations(5, false)?;
        assert_eq!(c_empty.dims(), &[0, 5]);
        assert!(c_empty.requires_grad());
        let go_empty = Tensor::zeros(&[0, 5], DType::F64, Device::Cpu)?;
        let g_empty = grad_ext(&[c_empty], &[v3_g], Some(&[go_empty]), false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing empty combinations grad".into()))?;
        assert_close_f64(
            "combinations.empty.grad",
            &g_empty.to_f64_vec()?,
            &[0.0; 3],
            0.0,
        );

        // Gradient (edge_order 1 and 2)
        let gx = Tensor::from_f64(
            &[1.0, 4.0, 9.0, 16.0, 2.0, 5.0, 11.0, 20.0],
            &[2, 4],
            Device::Cpu,
        )?;
        let g1 = gx.gradient(Some(&[0.5]), Some(&[1]), 1)?;
        assert_eq!(g1.len(), 1);
        assert_close_f64(
            "gradient.e1",
            &g1[0].to_f64_vec()?,
            &[6.0, 8.0, 12.0, 14.0, 6.0, 9.0, 15.0, 18.0],
            1e-12,
        );

        // Histogramdd (counts and density)
        let pts = Tensor::from_f64(
            &[0.1, 0.2, 0.4, 0.8, 0.8, 0.9, 0.6, 0.6, 0.2, 0.3],
            &[5, 2],
            Device::Cpu,
        )?;
        let (h_cnt, edges) = pts.histogramdd(&[2, 2], Some(&[(0.0, 1.0), (0.0, 1.0)]), false)?;
        assert_eq!(h_cnt.dims(), &[2, 2]);
        assert_eq!(edges.len(), 2);
        assert_close_f64(
            "histogramdd.counts",
            &h_cnt.to_f64_vec()?,
            &[2.0, 1.0, 0.0, 2.0],
            1e-12,
        );

        let pts_d = Tensor::from_f64(
            &[0.3, 0.4, 1.2, 0.6, 1.6, 1.8, 0.5, 1.5],
            &[4, 2],
            Device::Cpu,
        )?;
        let (h_den, _) = pts_d.histogramdd(&[2, 2], Some(&[(0.0, 2.0), (0.0, 2.0)]), true)?;
        assert_close_f64(
            "histogramdd.density",
            &h_den.to_f64_vec()?,
            &[0.25; 4],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn cholesky_inverse_lu_unpack_and_linalg_polar_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // Cholesky inverse lower & upper + gradcheck
        let l = Tensor::from_f64(
            &[2.3, 0.0, 0.0, 0.35, 1.5, 0.0, -0.2, 0.45, 2.0],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let u = l.transpose(0, 1)?.contiguous()?.with_requires_grad(true);
        gradcheck(|xs| xs[0].tril(0)?.cholesky_inverse(false), &[&l], cfg)?;
        gradcheck(|xs| xs[0].triu(0)?.cholesky_inverse(true), &[&u], cfg)?;

        // LU unpack P @ L @ U reconstruction
        let a_mat = Tensor::from_f64(
            &[2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0],
            &[3, 3],
            Device::Cpu,
        )?;
        let (lu_data, lu_piv) = a_mat.lu_factor()?;
        let (p_opt, l_opt, u_opt) = Tensor::lu_unpack(&lu_data, &lu_piv, true, true)?;
        let p = p_opt.ok_or_else(|| FireError::BackendError("missing P".into()))?;
        let l_m = l_opt.ok_or_else(|| FireError::BackendError("missing L".into()))?;
        let u_m = u_opt.ok_or_else(|| FireError::BackendError("missing U".into()))?;
        let recon = p.matmul(&l_m)?.matmul(&u_m)?;
        assert_close_f64(
            "lu_unpack.recon",
            &recon.to_f64_vec()?,
            &a_mat.to_f64_vec()?,
            1e-11,
        );

        // Polar decomposition: square, tall, and repeated singular values (identity)
        let sq = Tensor::from_f64(
            &[2.2, 0.7, -0.4, -0.6, 1.9, 0.8, 0.5, -0.3, 2.5],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (u_sq, p_sq) = sq.linalg_polar()?;
        assert_close_f64(
            "polar.sq.recon",
            &u_sq.matmul(&p_sq)?.to_f64_vec()?,
            &sq.to_f64_vec()?,
            1e-11,
        );
        gradcheck(
            |xs| {
                let (u_p, p_p) = xs[0].linalg_polar()?;
                u_p.sum_dims(&[], false)?.add(&p_p.sum_dims(&[], false)?)
            },
            &[&sq],
            cfg,
        )?;

        let tall = Tensor::from_f64(
            &[1.8, -0.4, 0.6, 2.1, -0.9, 0.7, 0.5, -1.2],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (u_t, p_t) = tall.linalg_polar()?;
        assert_close_f64(
            "polar.tall.recon",
            &u_t.matmul(&p_t)?.to_f64_vec()?,
            &tall.to_f64_vec()?,
            1e-11,
        );
        gradcheck(
            |xs| {
                let (u_p, p_p) = xs[0].linalg_polar()?;
                let w = scalar_const_f64_like(0.5, &p_p)?;
                u_p.sum_dims(&[], false)?
                    .add(&p_p.mul(&w)?.sum_dims(&[], false)?)
            },
            &[&tall],
            cfg,
        )?;

        // Repeated singular values (A = I_3): smooth finite gradient with zero NaN.
        let eye3 = Tensor::eye(3, Some(3), DType::F64, Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                let (u_p, p_p) = xs[0].linalg_polar()?;
                u_p.sum_dims(&[], false)?.add(&p_p.sum_dims(&[], false)?)
            },
            &[&eye3],
            cfg,
        )?;

        // Reject wide matrix (M < N)
        let wide = Tensor::zeros(&[2, 3], DType::F64, Device::Cpu)?;
        assert!(matches!(
            wide.linalg_polar(),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn lu_unpack_complex_inf_nan_opposite_triangle_exact_zero() -> FireResult<()> {
        let piv = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;

        // Inf/NaN in upper triangle must not leak into L forward or backward.
        let lu_for_l = Tensor::from_c128(
            &[
                (f64::INFINITY, f64::NAN),
                (f64::NAN, f64::NEG_INFINITY),
                (0.5, -0.25),
                (f64::INFINITY, f64::INFINITY),
            ],
            &[2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (_, l_opt, _) = Tensor::lu_unpack(&lu_for_l, &piv, true, false)?;
        let l = l_opt.ok_or_else(|| FireError::BackendError("missing complex L".into()))?;
        let l_vals = l.to_c128_vec()?;
        assert_eq!(l_vals[0], (1.0, 0.0));
        assert_eq!(l_vals[1], (0.0, 0.0));
        assert_eq!(l_vals[2], (0.5, -0.25));
        assert_eq!(l_vals[3], (1.0, 0.0));
        let loss_l = l
            .real()?
            .sum_dims(&[], false)?
            .add(&l.imag()?.sum_dims(&[], false)?)?;
        let gl = grad_ext(&[loss_l], &[lu_for_l], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing complex L grad".into()))?
            .to_c128_vec()?;
        assert_eq!(gl[0], (0.0, 0.0));
        assert_eq!(gl[1], (0.0, 0.0));
        assert_eq!(gl[2], (1.0, 1.0));
        assert_eq!(gl[3], (0.0, 0.0));

        // Inf/NaN in strictly lower triangle must not leak into U forward or backward.
        let lu_for_u = Tensor::from_c128(
            &[
                (2.0, 1.0),
                (-1.5, 0.5),
                (f64::INFINITY, f64::NAN),
                (3.0, -0.5),
            ],
            &[2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (_, _, u_opt) = Tensor::lu_unpack(&lu_for_u, &piv, true, false)?;
        let u = u_opt.ok_or_else(|| FireError::BackendError("missing complex U".into()))?;
        let u_vals = u.to_c128_vec()?;
        assert_eq!(u_vals[0], (2.0, 1.0));
        assert_eq!(u_vals[1], (-1.5, 0.5));
        assert_eq!(u_vals[2], (0.0, 0.0));
        assert_eq!(u_vals[3], (3.0, -0.5));
        let loss_u = u
            .real()?
            .sum_dims(&[], false)?
            .add(&u.imag()?.sum_dims(&[], false)?)?;
        let gu = grad_ext(&[loss_u], &[lu_for_u], None, false, false, false)?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing complex U grad".into()))?
            .to_c128_vec()?;
        assert_eq!(gu[0], (1.0, 1.0));
        assert_eq!(gu[1], (1.0, 1.0));
        assert_eq!(gu[2], (0.0, 0.0));
        assert_eq!(gu[3], (1.0, 1.0));
        Ok(())
    }

    #[test]
    fn linalg_polar_gradgradcheck_identity_and_tall() -> FireResult<()> {
        let cfg = GradgradcheckConfig::default();

        // Repeated singular values (A = I_3): smooth 2nd-order gradients with zero NaN.
        let eye3 = Tensor::eye(3, Some(3), DType::F64, Device::Cpu)?.with_requires_grad(true);
        gradgradcheck(
            |xs| {
                let (u, p) = xs[0].linalg_polar()?;
                Ok(vec![u, p])
            },
            &[eye3],
            None,
            cfg,
        )?;

        // Non-symmetric 3x3 square matrix.
        let sq = Tensor::from_f64(
            &[2.2, 0.7, -0.4, -0.6, 1.9, 0.8, 0.5, -0.3, 2.5],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradgradcheck(
            |xs| {
                let (u, p) = xs[0].linalg_polar()?;
                Ok(vec![u, p])
            },
            &[sq],
            None,
            cfg,
        )?;

        // Tall 4x2 matrix (exercises orthogonal-complement `solve(&p, ...)` in 2nd-order graph).
        let tall = Tensor::from_f64(
            &[1.8, -0.4, 0.6, 2.1, -0.9, 0.7, 0.5, -1.2],
            &[4, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradgradcheck(
            |xs| {
                let (u, p) = xs[0].linalg_polar()?;
                Ok(vec![u, p])
            },
            &[tall],
            None,
            cfg,
        )?;

        // Complex128 2nd-order finite-difference check at identity and tall 3x2 matrices.
        type ComplexPolarCase<'a> = (&'a str, Vec<(f64, f64)>, &'a [usize]);
        let cases: [ComplexPolarCase<'_>; 2] = [
            (
                "c128.eye2",
                vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
                &[2, 2],
            ),
            (
                "c128.tall3x2",
                vec![
                    (1.7, -0.3),
                    (0.4, 0.5),
                    (-0.6, 0.8),
                    (1.9, -0.2),
                    (0.5, 0.4),
                    (-0.7, 0.6),
                ],
                &[3, 2],
            ),
        ];
        let eps = 1e-6_f64;
        for (label, data, shape) in cases {
            let n_el = data.len();
            let w_re: Vec<f64> = (0..n_el).map(|i| 0.35 + 0.21 * (i as f64)).collect();
            let w_im: Vec<f64> = (0..n_el).map(|i| -0.4 + 0.17 * (i as f64)).collect();
            let w_re_t = Tensor::from_f64(&w_re, shape, Device::Cpu)?;
            let w_im_t = Tensor::from_f64(&w_im, shape, Device::Cpu)?;

            let eval_g1 = |vals: &[(f64, f64)],
                           create_graph: bool|
             -> FireResult<(Tensor, Tensor)> {
                let a = Tensor::from_c128(vals, shape, Device::Cpu)?.with_requires_grad(true);
                let (u, p) = a.linalg_polar()?;
                let loss = u
                    .real()?
                    .sum_dims(&[], false)?
                    .add(&u.imag()?.sum_dims(&[], false)?)?
                    .add(&p.real()?.sum_dims(&[], false)?)?
                    .add(&p.imag()?.sum_dims(&[], false)?)?;
                let g1 = grad_ext(
                    &[loss],
                    std::slice::from_ref(&a),
                    None,
                    false,
                    create_graph,
                    false,
                )?[0]
                    .clone()
                    .ok_or_else(|| FireError::BackendError("missing complex polar g1".into()))?;
                Ok((a, g1))
            };

            let (a0, g1_live) = eval_g1(&data, true)?;
            let g2_loss = g1_live
                .real()?
                .mul(&w_re_t)?
                .sum_dims(&[], false)?
                .add(&g1_live.imag()?.mul(&w_im_t)?.sum_dims(&[], false)?)?;
            let g2_ana = grad_ext(&[g2_loss], &[a0], None, false, false, false)?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing complex polar g2".into()))?
                .to_c128_vec()?;

            let project = |vals: &[(f64, f64)]| -> FireResult<f64> {
                let (_, g1) = eval_g1(vals, false)?;
                let gv = g1.to_c128_vec()?;
                Ok(gv
                    .iter()
                    .enumerate()
                    .map(|(i, &(re, im))| re * w_re[i] + im * w_im[i])
                    .sum())
            };

            let mut work = data;
            for i in 0..n_el {
                let orig = work[i];
                work[i] = (orig.0 + eps, orig.1);
                let fp = project(&work)?;
                work[i] = (orig.0 - eps, orig.1);
                let fm = project(&work)?;
                let num_re = (fp - fm) / (2.0 * eps);

                work[i] = (orig.0, orig.1 + eps);
                let gp = project(&work)?;
                work[i] = (orig.0, orig.1 - eps);
                let gm = project(&work)?;
                let num_im = (gp - gm) / (2.0 * eps);
                work[i] = orig;

                assert!(
                    g2_ana[i].0.is_finite() && g2_ana[i].1.is_finite(),
                    "{label}[{i}]: non-finite complex 2nd grad {:?}",
                    g2_ana[i]
                );
                assert!(
                    (g2_ana[i].0 - num_re).abs() <= 1e-4 + 1e-3 * num_re.abs(),
                    "{label}[{i}].re: ana={}, num={num_re}",
                    g2_ana[i].0
                );
                assert!(
                    (g2_ana[i].1 - num_im).abs() <= 1e-4 + 1e-3 * num_im.abs(),
                    "{label}[{i}].im: ana={}, num={num_im}",
                    g2_ana[i].1
                );
            }
        }
        Ok(())
    }

    #[test]
    fn histogramdd_fp8_quantization_matches_linspace() -> FireResult<()> {
        for dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let pts_f32 = Tensor::from_f32(&[0.5, 0.5, 1.5, 1.5, 2.5, 0.5], &[3, 2], Device::Cpu)?;
            let pts = pts_f32.to_dtype(dt)?;
            let (hist, edges) = pts.histogramdd(&[2, 2], Some(&[(0.0, 3.0), (0.0, 2.0)]), false)?;
            assert_eq!(hist.dtype(), dt);
            assert_eq!(hist.dims(), &[2, 2]);
            assert_eq!(edges.len(), 2);
            let total: f64 = hist.to_f64_vec()?.into_iter().sum();
            assert!(
                (total - 3.0).abs() < 1e-6,
                "{dt}: expected total count 3, got {total}"
            );
        }
        Ok(())
    }
}
