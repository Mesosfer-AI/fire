//! Wave 13 longtail tensor operations: [`ger`], [`msort`], [`renorm`], [`hardshrink`],
//! and [`matrix_sqrth`], with full reverse-mode and higher-order (`create_graph = true`)
//! autograd support and zero CPU fallback on native GPU backends.

use std::sync::Arc;

use fire_types::{finfo, DType, Device, FireError, FireResult};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i128};
use crate::ops::complex_fft::{complex, imag, real};
use crate::ops::linalg_complex::adjoint;
use crate::ops::linalg_full::{eigh, kron};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

/// Exact PyTorch `RenormKernel.cpp` denominator epsilon (`1e-7`).
const RENORM_EPS: f64 = 1e-7;

// ============================================================================
// Internal Helpers
// ============================================================================

/// Matrix conjugate transpose (`X^H`) for complex tensors or transpose (`X^T`) for real tensors.
#[inline]
fn matrix_adj(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        adjoint(x)
    } else {
        x.transpose(-2, -1)
    }
}

/// Promotes `t` to `target_dtype`, preserving autograd for real floating-point and complex inputs.
pub(crate) fn promote_tensor_dtype(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        return Ok(t.clone());
    }
    if target_dtype.is_complex() {
        let real_dt = target_dtype.real_dtype();
        if t.dtype().is_complex() {
            let re = real(t)?.to_dtype(real_dt)?;
            let im = imag(t)?.to_dtype(real_dt)?;
            return complex(&re, &im);
        }
        let re = if t.dtype().is_floating_point() {
            t.to_dtype(real_dt)?
        } else {
            no_grad(|| t.to_dtype(real_dt))?
        };
        let im = Tensor::zeros(re.dims(), real_dt, re.device())?;
        return complex(&re, &im);
    }
    if target_dtype.is_floating_point() && t.dtype().is_floating_point() {
        t.to_dtype(target_dtype)
    } else {
        no_grad(|| t.to_dtype(target_dtype))
    }
}

/// Zeroes entries where `zero_mask` is `true` for both real and complex tensors.
fn mask_zero_any(x: &Tensor, zero_mask: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        let re = real(x)?;
        let im = imag(x)?;
        let zero_r = Tensor::zeros_like(&re)?;
        let out_re = Tensor::where_cond(zero_mask, &zero_r, &re)?;
        let out_im = Tensor::where_cond(zero_mask, &zero_r, &im)?;
        complex(&out_re, &out_im)
    } else {
        let zero = Tensor::zeros_like(x)?;
        Tensor::where_cond(zero_mask, &zero, x)
    }
}

/// Rejects attaching autograd nodes to outputs created inside `inference_mode`.
fn check_non_inference_output(op: &str, out: &Tensor) -> FireResult<()> {
    if out.is_inference() {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): cannot attach autograd graph to inference output"
        )));
    }
    Ok(())
}

/// Quantizes `lambd` to the exact representable precision of `dtype` so boundary comparisons
/// (`|x| == lambd`) match PyTorch 2.x consistently across CPU, `create_graph = true`, and iGPU.
#[inline]
fn quantize_hardshrink_lambd(lambd: f64, dtype: DType) -> f64 {
    let q = match dtype {
        DType::F64 => lambd,
        DType::F32 => f64::from(lambd as f32),
        DType::F16 => f64::from(DType::f16_bits_to_f32(DType::f32_to_f16_bits(lambd as f32))),
        DType::BF16 => f64::from(DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(
            lambd as f32,
        ))),
        DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(DType::f32_to_f8e4m3fn_bits(
            lambd as f32,
        ))),
        DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(DType::f32_to_f8e5m2_bits(
            lambd as f32,
        ))),
        _ => lambd,
    };
    if q == 0.0 {
        0.0
    } else {
        q
    }
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

/// Zero-gradient backward node for empty unary tensors (`numel == 0`).
struct ZeroUnaryBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ZeroUnaryBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, _grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let x = self.input.get()?;
        if x.requires_grad() {
            Ok(vec![Some(Tensor::zeros_like(&x)?)])
        } else {
            Ok(vec![None])
        }
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// Analytical + higher-order (`create_graph = true`) backward for [`renorm`].
struct RenormBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    p: f64,
    dim: usize,
    maxnorm: f64,
}

impl GradNode for RenormBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_val = saved_x.check_and_get()?;

        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_val, |vg, vx| {
                fire_backend::run_renorm_backward(vg, vx, self.p, self.dim, self.maxnorm)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }

        if x_val.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(grad_output)?)]);
        }

        let reduce_dims: Vec<isize> = (0..x_val.rank())
            .filter(|&ax| ax != self.dim)
            .map(|ax| ax as isize)
            .collect();

        let n = if reduce_dims.is_empty() {
            x_val.abs()?
        } else {
            x_val.vector_norm(self.p, &reduce_dims, true)?
        };

        let eps = scalar_const_f64_like(RENORM_EPS, &n)?;
        let one = scalar_const_f64_like(1.0, &n)?;
        let zero = scalar_const_f64_like(0.0, &n)?;
        let maxnorm_t = scalar_const_f64_like(self.maxnorm, &n)?;

        let invnorm = one.div(&n.add(&eps)?)?;
        let scale = maxnorm_t.mul(&invnorm)?;
        let dot_gx = if reduce_dims.is_empty() {
            grad_output.mul(x_val)?
        } else {
            grad_output.mul(x_val)?.sum_dims(&reduce_dims, true)?
        };

        let dn_dx = if reduce_dims.is_empty() || self.p == 1.0 {
            x_val.sign()?
        } else if self.p == 2.0 {
            let n_zero = no_grad(|| n.eq_scalar(0.0))?;
            let safe_n = Tensor::where_cond(&n_zero, &one, &n)?;
            let raw = x_val.div(&safe_n)?;
            Tensor::where_cond(&n_zero, &zero, &raw)?
        } else if self.p == f64::INFINITY {
            let ties_mask = no_grad(|| x_val.abs()?.eq_tensor(&n)?.logical_or(&x_val.isnan()?))?;
            let ties_f = no_grad(|| ties_mask.to_dtype(x_val.dtype()))?;
            let ties_cnt = no_grad(|| ties_f.sum_dims(&reduce_dims, true))?;
            let cnt_zero = no_grad(|| ties_cnt.eq_scalar(0.0))?;
            let safe_cnt = no_grad(|| Tensor::where_cond(&cnt_zero, &one, &ties_cnt))?;
            let raw = x_val.sign()?.mul(&ties_f)?.div(&safe_cnt)?;
            Tensor::where_cond(&cnt_zero, &zero, &raw)?
        } else if self.p > 2.0 {
            let n_zero = no_grad(|| n.eq_scalar(0.0))?;
            let safe_n = Tensor::where_cond(&n_zero, &one, &n)?;
            let abs_x = x_val.abs()?;
            let x_zero = no_grad(|| abs_x.eq_scalar(0.0))?;
            let safe_abs = Tensor::where_cond(&x_zero, &one, &abs_x)?;
            let abs_pow = Tensor::where_cond(&x_zero, &zero, &safe_abs.pow_scalar(self.p - 2.0)?)?;
            let denom = safe_n.pow_scalar(self.p - 1.0)?;
            let raw = x_val.mul(&abs_pow)?.div(&denom)?;
            Tensor::where_cond(&n_zero, &zero, &raw)?
        } else {
            let n_zero = no_grad(|| n.eq_scalar(0.0))?;
            let safe_n = Tensor::where_cond(&n_zero, &one, &n)?;
            let abs_x = x_val.abs()?;
            let x_zero = no_grad(|| abs_x.eq_scalar(0.0))?;
            let safe_abs = Tensor::where_cond(&x_zero, &one, &abs_x)?;
            let ratio = safe_abs.div(&safe_n)?.pow_scalar(self.p - 1.0)?;
            let raw = x_val.sign()?.mul(&ratio)?;
            let mask_zero = no_grad(|| x_zero.logical_or(&n_zero))?;
            Tensor::where_cond(&mask_zero, &zero, &raw)?
        };

        let active_dx = scale.mul(&grad_output.sub(&invnorm.mul(&dot_gx)?.mul(&dn_dx)?)?)?;
        let active = no_grad(|| n.gt_scalar(self.maxnorm))?;
        let dx = Tensor::where_cond(&active, &active_dx, grad_output)?;
        Ok(vec![Some(dx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical + higher-order (`create_graph = true`) backward for [`hardshrink`].
struct HardshrinkBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    lambd: f64,
}

impl GradNode for HardshrinkBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_val = saved_x.check_and_get()?;

        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_val, |vg, vx| {
                fire_backend::run_hardshrink_backward(vg, vx, self.lambd)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }

        let in_range = no_grad(|| {
            x_val
                .ge_scalar(-self.lambd)?
                .logical_and(&x_val.le_scalar(self.lambd)?)
        })?;
        let zero = Tensor::zeros_like(grad_output)?;
        Ok(vec![Some(Tensor::where_cond(
            &in_range,
            &zero,
            grad_output,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Solves `W = V @ ((V^H R V) / (s_i + s_j)) @ V^H` with safe zero-eigenvalue masking.
fn sylvester_apply_eig(v: &Tensor, s: &Tensor, r: &Tensor) -> FireResult<Tensor> {
    let vh = matrix_adj(v)?;
    let m = vh.matmul(r)?.matmul(v)?;
    let denom = s.unsqueeze(-1)?.add(&s.unsqueeze(-2)?)?;
    let eps = finfo(s.dtype())?.eps;
    let s_max = s.max_dim(-1, true)?;
    let tol = s_max
        .mul(&scalar_const_f64_like(eps, &s_max)?)?
        .unsqueeze(-1)?;
    let zero_mask = denom.le_tensor(&tol)?;
    let one_r = Tensor::ones(&[1], s.dtype(), s.device())?;
    let safe_denom = Tensor::where_cond(&zero_mask, &one_r, &denom)?;
    let raw_core = m.div(&safe_denom)?;
    let core = mask_zero_any(&raw_core, &zero_mask)?;
    v.matmul(&core)?.matmul(&vh)
}

/// Differentiable backward for the Hermitian PSD Sylvester equation `W P + P W = R`,
/// enabling arbitrary higher-order differentiation (`create_graph = true`) without
/// differentiating through `eigh`.
struct SylvesterPsdBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for SylvesterPsdBackward {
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

        let z = solve_sylvester_psd(p_val, grad_output)?;
        let gp = if need_p {
            let w_val = if is_grad_enabled() {
                let r_val = saved_r.check_and_get()?;
                solve_sylvester_psd(p_val, r_val)?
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

/// Solves the Hermitian PSD Sylvester equation `W P + P W = R` smoothly (even at repeated
/// eigenvalues of `P`) using `eigh` under `no_grad` and attaching [`SylvesterPsdBackward`].
fn solve_sylvester_psd(p: &Tensor, r: &Tensor) -> FireResult<Tensor> {
    let raw_w = no_grad(|| -> FireResult<Tensor> {
        if p.numel() == 0 {
            return Tensor::zeros_like(r);
        }
        let half = scalar_const_f64_like(0.5, p)?;
        let p_herm = p.add(&matrix_adj(p)?)?.mul(&half)?;
        let (s, v) = eigh(&p_herm, 'L')?;
        let s_pos = s.clamp(Some(0.0), None)?;
        sylvester_apply_eig(&v, &s_pos, r)
    })?;

    if !is_grad_enabled() || !(p.requires_grad() || r.requires_grad()) {
        return Ok(raw_w);
    }
    check_non_inference_output("solve_sylvester_psd", &raw_w)?;
    let node = SylvesterPsdBackward {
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

/// Analytical + higher-order (`create_graph = true`) backward for [`matrix_sqrth`].
struct MatrixSqrthBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor, SavedTensor)>,
}

impl GradNode for MatrixSqrthBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, _, _, _)| vec![a.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, saved_a, saved_v, saved_s) = self.state.get()?;
        if !a_orig.requires_grad() {
            return Ok(vec![None]);
        }
        if a_orig.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros_like(&a_orig)?)]);
        }
        if a_orig.device() == Device::Meta {
            return Ok(vec![Some(Tensor::zeros(
                a_orig.dims(),
                a_orig.dtype(),
                Device::Meta,
            )?)]);
        }

        let half = scalar_const_f64_like(0.5, grad_output)?;
        let g_sym = grad_output.add(&matrix_adj(grad_output)?)?.mul(&half)?;

        if is_grad_enabled() {
            let a_val = saved_a.check_and_get()?;
            let s_live = matrix_sqrth(a_val)?;
            let da = solve_sylvester_psd(&s_live, &g_sym)?;
            return Ok(vec![Some(da)]);
        }

        let v = saved_v.check_and_get()?;
        let s = saved_s.check_and_get()?;
        let da = sylvester_apply_eig(v, s, &g_sym)?;
        Ok(vec![Some(da)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

// ============================================================================
// Public Operations
// ============================================================================

/// Outer product of two strictly 1-D vectors `v1 [M]` and `v2 [N]` returning `[M, N]`
/// (with dtype promotion and full autograd), matching `torch.ger`.
pub fn ger(v1: &Tensor, v2: &Tensor) -> FireResult<Tensor> {
    validate_same_device("ger", v1, v2)?;
    if v1.rank() != 1 || v2.rank() != 1 {
        return Err(FireError::InvalidArgument(format!(
            "ger: expected 1D tensors, got {} and {}",
            v1.shape(),
            v2.shape()
        )));
    }
    let out_dtype = DType::promote(v1.dtype(), v2.dtype());
    let a = promote_tensor_dtype(v1, out_dtype)?;
    let b = promote_tensor_dtype(v2, out_dtype)?;

    if out_dtype.is_floating_point() {
        a.outer(&b)
    } else if out_dtype.is_complex() {
        a.unsqueeze(1)?.mul(&b.unsqueeze(0)?)
    } else {
        kron(&a.unsqueeze(1)?, &b.unsqueeze(0)?)
    }
}

/// Sorts elements in ascending order along the first dimension (`dim = 0`), matching `torch.msort`.
///
/// For 0-D scalars returns a cloned scalar preserving autograd; for `>= 1`-D tensors delegates
/// to `x.sort(0, false)?.0`.
pub fn msort(x: &Tensor) -> FireResult<Tensor> {
    if x.dtype().is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "msort: sorting is not supported for complex dtype {}",
            x.dtype()
        )));
    }
    if x.rank() == 0 {
        return x.clone_tensor();
    }
    Ok(x.sort(0, false)?.0)
}

/// Renormalizes each sub-tensor along `dim` whose `p`-norm exceeds `maxnorm` by multiplying by
/// `maxnorm / (norm + 1e-7)`, matching `torch.renorm`.
pub fn renorm(x: &Tensor, p: f64, dim: isize, maxnorm: f64) -> FireResult<Tensor> {
    validate_float_dtype("renorm", x)?;
    if x.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "renorm: expected tensor with rank >= 1, got 0-D tensor".into(),
        ));
    }
    let d = x.shape().resolve_dim(dim)?;
    if p.is_nan() || p <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm: p must be > 0, got {p}"
        )));
    }
    if maxnorm.is_nan() || maxnorm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm: maxnorm must be non-negative and non-NaN, got {maxnorm}"
        )));
    }
    if maxnorm.is_infinite() {
        return x.clone_tensor();
    }

    let out_buf = x.with_view(|vx| fire_backend::run_renorm(vx, p, d, maxnorm))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    if !is_grad_enabled() || !x.requires_grad() {
        return Ok(raw_out);
    }
    check_non_inference_output("renorm", &raw_out)?;
    let node = RenormBackward {
        state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        p,
        dim: d,
        maxnorm,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Applies elementwise hard shrinkage: `x` if `|x| > lambd` (or `NaN`), else `0.0`,
/// matching `torch.nn.functional.hardshrink`.
pub fn hardshrink(x: &Tensor, lambd: f64) -> FireResult<Tensor> {
    validate_float_dtype("hardshrink", x)?;
    if lambd.is_nan() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "hardshrink: lambd must be >= 0.0 (and non-NaN), got {lambd}"
        )));
    }

    let q_lambd = quantize_hardshrink_lambd(lambd, x.dtype());
    let out_buf = x.with_view(|vx| fire_backend::run_hardshrink(vx, q_lambd))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    if !is_grad_enabled() || !x.requires_grad() {
        return Ok(raw_out);
    }
    check_non_inference_output("hardshrink", &raw_out)?;
    let node = HardshrinkBackward {
        state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        lambd: q_lambd,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Computes the Hermitian / symmetric positive-semidefinite matrix square root
/// `S = V @ diag(sqrt(clamp(lambda, 0))) @ V^H` for `[..., N, N]` inputs (`F32`, `F64`,
/// `Complex64`, `Complex128`), matching `torch.linalg.matrix_sqrth`.
///
/// Supports analytical first-order backward (reusing the forward eigendecomposition) and smooth
/// arbitrary-order (`create_graph = true`) backward via the Hermitian Sylvester equation
/// `X S + S X = 0.5 * (G + G^H)`.
pub fn matrix_sqrth(a: &Tensor) -> FireResult<Tensor> {
    if !matches!(
        a.dtype(),
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "matrix_sqrth: requires F32, F64, Complex64, or Complex128 dtype, got {}",
            a.dtype()
        )));
    }
    let rank = a.rank();
    if rank < 2 || a.dims()[rank - 2] != a.dims()[rank - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "matrix_sqrth: expected square matrices [..., N, N], got shape {}",
            a.shape()
        )));
    }

    if a.numel() == 0 {
        let raw = Tensor::zeros(a.dims(), a.dtype(), a.device())?;
        if !is_grad_enabled() || !a.requires_grad() {
            return Ok(raw);
        }
        check_non_inference_output("matrix_sqrth", &raw)?;
        return Ok(raw.attach_grad_fn(Arc::new(ZeroUnaryBackward {
            input: SavedSlot::new(a.clone()),
        })));
    }

    if a.device() == Device::Meta {
        let raw = Tensor::zeros(a.dims(), a.dtype(), Device::Meta)?;
        if !is_grad_enabled() || !a.requires_grad() {
            return Ok(raw);
        }
        check_non_inference_output("matrix_sqrth", &raw)?;
        let n = a.dims()[rank - 1];
        let mut eval_dims = a.dims()[..rank - 1].to_vec();
        eval_dims[rank - 2] = n;
        let dummy_v = Tensor::zeros(a.dims(), a.dtype(), Device::Meta)?;
        let dummy_s = Tensor::zeros(&eval_dims, a.dtype().real_dtype(), Device::Meta)?;
        return Ok(raw.attach_grad_fn(Arc::new(MatrixSqrthBackward {
            state: SavedSlot::new((
                a.clone(),
                SavedTensor::save(a)?,
                SavedTensor::save(&dummy_v)?,
                SavedTensor::save(&dummy_s)?,
            )),
        })));
    }

    let (raw_out, raw_v, raw_sqrt_lam) = no_grad(|| -> FireResult<(Tensor, Tensor, Tensor)> {
        let half = scalar_const_f64_like(0.5, a)?;
        let a_herm = a.add(&matrix_adj(a)?)?.mul(&half)?;
        let (evals, evecs) = eigh(&a_herm, 'L')?;
        let sqrt_lam = evals.clamp(Some(0.0), None)?.sqrt()?;
        let v_scaled = evecs.mul(&sqrt_lam.unsqueeze(-2)?)?;
        let s = v_scaled.matmul(&matrix_adj(&evecs)?)?;
        Ok((s, evecs, sqrt_lam))
    })?;

    if !is_grad_enabled() || !a.requires_grad() {
        return Ok(raw_out);
    }
    check_non_inference_output("matrix_sqrth", &raw_out)?;
    let node = MatrixSqrthBackward {
        state: SavedSlot::new((
            a.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(&raw_v)?,
            SavedTensor::save(&raw_sqrt_lam)?,
        )),
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

// ============================================================================
// Tensor Closeness Verification (`assert_close`)
// ============================================================================

/// Result returned by [`assert_close`] describing pass/fail status and mismatch reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssertCloseResult {
    pub passed: bool,
    pub reason: Option<&'static str>,
}

/// Returns default `(rtol, atol)` tolerances for `dtype` matching PyTorch 2.14.1
/// (`torch.testing._comparison._DTYPE_PRECISIONS`).
pub fn default_assert_close_tolerances(dtype: DType) -> (f64, f64) {
    match dtype {
        DType::F64 | DType::Complex128 => (1e-7, 1e-7),
        DType::F32 | DType::Complex64 => (1.3e-6, 1e-5),
        DType::F16 => (1e-3, 1e-5),
        DType::BF16 => (1.6e-2, 1e-5),
        DType::F8E4M3Fn => (1e-1, 1e-2),
        DType::F8E5M2 => (1.5e-1, 1e-2),
        DType::I8
        | DType::I16
        | DType::I32
        | DType::I64
        | DType::U8
        | DType::U16
        | DType::U32
        | DType::U64
        | DType::Bool => (0.0, 0.0),
    }
}

fn decode_bytes_to_complex_f64(bytes: &[u8], dtype: DType) -> FireResult<Vec<(f64, f64)>> {
    let elem_size = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(FireError::InvalidArgument(format!(
            "assert_close: byte length {} is not a multiple of {dtype} size {elem_size}",
            bytes.len()
        )));
    }
    match dtype {
        DType::Complex64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let re = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                let im = f64::from(f32::from_le_bytes([c[4], c[5], c[6], c[7]]));
                (re, im)
            })
            .collect()),
        DType::Complex128 => Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|c| {
                let re = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let im = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
                (re, im)
            })
            .collect()),
        other => Ok(decode_bytes_to_f64(bytes, other)?
            .into_iter()
            .map(|v| (v, 0.0))
            .collect()),
    }
}

#[inline]
fn is_close_real_f64(a: f64, e: f64, rtol: f64, atol: f64, equal_nan: bool) -> bool {
    if a.is_nan() || e.is_nan() {
        return equal_nan && a.is_nan() && e.is_nan();
    }
    if a == e {
        return true;
    }
    if a.is_infinite() || e.is_infinite() {
        return false;
    }
    (a - e).abs() <= atol + rtol * e.abs()
}

#[inline]
fn is_close_complex_f64(
    (ar, ai): (f64, f64),
    (er, ei): (f64, f64),
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> bool {
    let a_nan = ar.is_nan() || ai.is_nan();
    let e_nan = er.is_nan() || ei.is_nan();
    if a_nan || e_nan {
        return equal_nan && a_nan && e_nan;
    }
    if ar == er && ai == ei {
        return true;
    }
    if ar.is_infinite() || ai.is_infinite() || er.is_infinite() || ei.is_infinite() {
        return false;
    }
    (ar - er).hypot(ai - ei) <= atol + rtol * er.hypot(ei)
}

/// Compares two tensors elementwise for closeness with exact PyTorch 2.14.1
/// (`torch.testing.assert_close`) tolerance and NaN/Inf/complex/integer semantics.
pub fn assert_close(
    actual: &Tensor,
    expected: &Tensor,
    rtol: Option<f64>,
    atol: Option<f64>,
    equal_nan: bool,
    check_dtype: bool,
) -> FireResult<AssertCloseResult> {
    let explicit_tol = match (rtol, atol) {
        (Some(r), Some(a)) => {
            if r.is_nan() || a.is_nan() || r < 0.0 || a < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "assert_close: rtol and atol must be non-negative and non-NaN, got rtol={r}, atol={a}"
                )));
            }
            Some((r, a))
        }
        (None, None) => None,
        _ => {
            return Err(FireError::InvalidArgument(
                "assert_close: both rtol and atol must be specified or omitted together".into(),
            ));
        }
    };

    if check_dtype && actual.dtype() != expected.dtype() {
        return Ok(AssertCloseResult {
            passed: false,
            reason: Some("dtype_mismatch"),
        });
    }
    if actual.shape() != expected.shape() {
        return Ok(AssertCloseResult {
            passed: false,
            reason: Some("shape_mismatch"),
        });
    }
    if actual.numel() == 0 {
        return Ok(AssertCloseResult {
            passed: true,
            reason: None,
        });
    }

    let (eff_rtol, eff_atol) = match explicit_tol {
        Some(t) => t,
        None => {
            let (ra, aa) = default_assert_close_tolerances(actual.dtype());
            let (re, ae) = default_assert_close_tolerances(expected.dtype());
            (ra.max(re), aa.max(ae))
        }
    };

    let a_dt = actual.dtype();
    let e_dt = expected.dtype();
    let a_bytes = actual.to_bytes()?;
    let e_bytes = expected.to_bytes()?;

    let all_close = if a_dt.is_complex() || e_dt.is_complex() {
        let av = decode_bytes_to_complex_f64(&a_bytes, a_dt)?;
        let ev = decode_bytes_to_complex_f64(&e_bytes, e_dt)?;
        if av.len() != ev.len() {
            return Err(FireError::BackendError(format!(
                "assert_close: decoded element count mismatch ({} vs {})",
                av.len(),
                ev.len()
            )));
        }
        av.iter()
            .zip(ev.iter())
            .all(|(&a, &e)| is_close_complex_f64(a, e, eff_rtol, eff_atol, equal_nan))
    } else if (a_dt.is_integer() || a_dt == DType::Bool)
        && (e_dt.is_integer() || e_dt == DType::Bool)
    {
        let av = decode_bytes_to_i128(&a_bytes, a_dt)?;
        let ev = decode_bytes_to_i128(&e_bytes, e_dt)?;
        if av.len() != ev.len() {
            return Err(FireError::BackendError(format!(
                "assert_close: decoded element count mismatch ({} vs {})",
                av.len(),
                ev.len()
            )));
        }
        av.iter().zip(ev.iter()).all(|(&a, &e)| {
            a == e || (a.abs_diff(e) as f64) <= eff_atol + eff_rtol * (e.unsigned_abs() as f64)
        })
    } else {
        let av = decode_bytes_to_f64(&a_bytes, a_dt)?;
        let ev = decode_bytes_to_f64(&e_bytes, e_dt)?;
        if av.len() != ev.len() {
            return Err(FireError::BackendError(format!(
                "assert_close: decoded element count mismatch ({} vs {})",
                av.len(),
                ev.len()
            )));
        }
        av.iter()
            .zip(ev.iter())
            .all(|(&a, &e)| is_close_real_f64(a, e, eff_rtol, eff_atol, equal_nan))
    };

    if all_close {
        Ok(AssertCloseResult {
            passed: true,
            reason: None,
        })
    } else {
        Ok(AssertCloseResult {
            passed: false,
            reason: Some("value_mismatch"),
        })
    }
}

// ============================================================================
// Tensor Convenience Methods
// ============================================================================

impl Tensor {
    /// Outer product of two strictly 1-D vectors (see [`ger`]).
    pub fn ger(&self, vec2: &Tensor) -> FireResult<Self> {
        ger(self, vec2)
    }

    /// Sorts elements along dimension 0 in ascending order (see [`msort`]).
    pub fn msort(&self) -> FireResult<Self> {
        msort(self)
    }

    /// Renormalizes each slice along `dim` whose `p`-norm exceeds `maxnorm` (see [`renorm`]).
    pub fn renorm(&self, p: f64, dim: isize, maxnorm: f64) -> FireResult<Self> {
        renorm(self, p, dim, maxnorm)
    }

    /// Elementwise hard shrinkage (see [`hardshrink`]).
    pub fn hardshrink(&self, lambd: f64) -> FireResult<Self> {
        hardshrink(self, lambd)
    }

    /// Hermitian / symmetric PSD matrix square root (see [`matrix_sqrth`]).
    pub fn matrix_sqrth(&self) -> FireResult<Self> {
        matrix_sqrth(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;

    #[test]
    fn hardshrink_quantizes_non_dyadic_lambd_across_dtypes() -> FireResult<()> {
        for dt in [DType::F32, DType::F16, DType::BF16, DType::F64] {
            for lambd in [0.1_f64, 0.3, 0.6] {
                let raw = Tensor::from_f64(
                    &[lambd, -lambd, lambd * 2.0, -lambd * 2.0],
                    &[4],
                    Device::Cpu,
                )?;
                let base = raw.to_dtype(dt)?;
                let base_vals = base.to_f64_vec()?;

                for create_graph in [false, true] {
                    let x = base.clone_tensor()?.with_requires_grad(true);
                    let y = hardshrink(&x, lambd)?;
                    let y_vals = y.to_f64_vec()?;
                    assert_eq!(
                        y_vals[0], 0.0,
                        "hardshrink(+lambd) must be 0 for {dt} lambd={lambd}"
                    );
                    assert_eq!(
                        y_vals[1], 0.0,
                        "hardshrink(-lambd) must be 0 for {dt} lambd={lambd}"
                    );
                    assert_eq!(y_vals[2], base_vals[2]);
                    assert_eq!(y_vals[3], base_vals[3]);

                    let loss = y.sum_dims(&[], false)?;
                    let grads = grad_ext(
                        &[loss],
                        std::slice::from_ref(&x),
                        None,
                        false,
                        create_graph,
                        false,
                    )?;
                    let gx = grads[0].as_ref().expect("hardshrink grad").to_f64_vec()?;
                    assert_eq!(
                        gx,
                        vec![0.0, 0.0, 1.0, 1.0],
                        "hardshrink grad mismatch for {dt} lambd={lambd} create_graph={create_graph}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sylvester_relative_tol_handles_tiny_and_zero_matrices() -> FireResult<()> {
        // Tiny SPD matrix in F32: A = 1e-18 * I_2 => S = sqrt(A) = 1e-9 * I_2, denom = 2e-9 < eps_f32.
        // For loss = sum(S), G = ones(2, 2), and X S + S X = G => X = 0.5 / 1e-9 * ones(2, 2) = 5e8.
        let a_tiny = Tensor::from_f32(&[1e-18, 0.0, 0.0, 1e-18], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let s_tiny = matrix_sqrth(&a_tiny)?;
        let loss_tiny = s_tiny.sum_dims(&[], false)?;
        let g_tiny = grad_ext(
            &[loss_tiny],
            std::slice::from_ref(&a_tiny),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("tiny grad");
        let gv = g_tiny.to_f32_vec()?;
        for &val in &gv {
            assert!((val - 5e8).abs() / 5e8 < 1e-5, "got {gv:?}");
        }

        // Zero matrix: s_max == 0 => denom == 0 <= 0 must still mask to 0 (no NaN/Inf).
        let a_zero = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let s_zero = matrix_sqrth(&a_zero)?;
        let g_zero = grad_ext(
            &[s_zero.sum_dims(&[], false)?],
            std::slice::from_ref(&a_zero),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("zero grad");
        assert_eq!(g_zero.to_f32_vec()?, vec![0.0, 0.0, 0.0, 0.0]);

        // Batched [2, 2, 2] combining zero matrix and tiny SPD matrix.
        let a_batch = Tensor::from_f32(
            &[0.0, 0.0, 0.0, 0.0, 1e-18, 0.0, 0.0, 1e-18],
            &[2, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let g_batch = grad_ext(
            &[matrix_sqrth(&a_batch)?.sum_dims(&[], false)?],
            std::slice::from_ref(&a_batch),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("batch grad")
            .to_f32_vec()?;
        assert_eq!(&g_batch[0..4], &[0.0, 0.0, 0.0, 0.0]);
        for &val in &g_batch[4..8] {
            assert!((val - 5e8).abs() / 5e8 < 1e-5, "got {g_batch:?}");
        }
        Ok(())
    }

    #[test]
    fn msort_rejects_complex_scalars_and_vectors() -> FireResult<()> {
        let re0 = Tensor::from_f32(&[1.0], &[], Device::Cpu)?;
        let im0 = Tensor::from_f32(&[2.0], &[], Device::Cpu)?;
        let c0 = complex(&re0, &im0)?;
        assert!(matches!(msort(&c0), Err(FireError::DTypeMismatch(_))));

        let re1 = Tensor::from_f64(&[2.0, 1.0], &[2], Device::Cpu)?;
        let im1 = Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu)?;
        let c1 = complex(&re1, &im1)?;
        assert!(matches!(msort(&c1), Err(FireError::DTypeMismatch(_))));

        // Real 0-D scalar still succeeds.
        let out0 = msort(&re0)?;
        assert_eq!(out0.dims(), &[] as &[usize]);
        assert_eq!(out0.to_f32_vec()?, vec![1.0]);
        Ok(())
    }

    #[test]
    fn renorm_allows_positive_infinity_maxnorm() -> FireResult<()> {
        let x = Tensor::from_f64(&[3.0, 4.0, -1.0, 2.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y = renorm(&x, 2.0, 0, f64::INFINITY)?;
        assert_eq!(y.to_f64_vec()?, vec![3.0, 4.0, -1.0, 2.0]);
        let g = grad_ext(
            &[y.sum_dims(&[], false)?],
            std::slice::from_ref(&x),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("renorm inf grad");
        assert_eq!(g.to_f64_vec()?, vec![1.0, 1.0, 1.0, 1.0]);

        assert!(matches!(
            renorm(&x, 2.0, 0, f64::NEG_INFINITY),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            renorm(&x, 2.0, 0, f64::NAN),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            renorm(&x, 2.0, 0, -0.5),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn assert_close_pytorch_214_parity() -> FireResult<()> {
        // 1. Default tolerance table across all 17 dtypes.
        assert_eq!(default_assert_close_tolerances(DType::F64), (1e-7, 1e-7));
        assert_eq!(
            default_assert_close_tolerances(DType::Complex128),
            (1e-7, 1e-7)
        );
        assert_eq!(default_assert_close_tolerances(DType::F32), (1.3e-6, 1e-5));
        assert_eq!(
            default_assert_close_tolerances(DType::Complex64),
            (1.3e-6, 1e-5)
        );
        assert_eq!(default_assert_close_tolerances(DType::F16), (1e-3, 1e-5));
        assert_eq!(default_assert_close_tolerances(DType::BF16), (1.6e-2, 1e-5));
        assert_eq!(
            default_assert_close_tolerances(DType::F8E4M3Fn),
            (1e-1, 1e-2)
        );
        assert_eq!(
            default_assert_close_tolerances(DType::F8E5M2),
            (1.5e-1, 1e-2)
        );
        for int_dt in [
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::U16,
            DType::U32,
            DType::U64,
            DType::Bool,
        ] {
            assert_eq!(default_assert_close_tolerances(int_dt), (0.0, 0.0));
        }

        // 2. Tolerance argument validation.
        let a = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        assert!(matches!(
            assert_close(&a, &a, Some(1e-5), None, false, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            assert_close(&a, &a, None, Some(1e-5), false, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            assert_close(&a, &a, Some(-1e-5), Some(0.0), false, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            assert_close(&a, &a, Some(0.0), Some(f64::NAN), false, true),
            Err(FireError::InvalidArgument(_))
        ));

        // 3. Mismatch reasons: dtype_mismatch, shape_mismatch, value_mismatch.
        let f32_a = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        assert_eq!(
            assert_close(&a, &f32_a, None, None, false, true)?,
            AssertCloseResult {
                passed: false,
                reason: Some("dtype_mismatch"),
            }
        );
        let a2 = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        assert_eq!(
            assert_close(&a, &a2, None, None, false, true)?,
            AssertCloseResult {
                passed: false,
                reason: Some("shape_mismatch"),
            }
        );

        // 4. F64 uses 1e-7 (NOT 1e-5), and mixed F64/F32 with check_dtype=false picks looser F32 tol.
        let f64_near = Tensor::from_f64(&[1.0 + 5e-6], &[1], Device::Cpu)?;
        assert_eq!(
            assert_close(&f64_near, &a, None, None, false, true)?,
            AssertCloseResult {
                passed: false,
                reason: Some("value_mismatch"),
            }
        );
        assert_eq!(
            assert_close(&f64_near, &f32_a, None, None, false, false)?,
            AssertCloseResult {
                passed: true,
                reason: None,
            }
        );

        // 5. Complex magnitude and complex NaN semantics under equal_nan.
        let c_nan_1 = complex(
            &Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?,
            &Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
        )?;
        let c_nan_2 = complex(
            &Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?,
            &Tensor::from_f64(&[2.0], &[1], Device::Cpu)?,
        )?;
        let c_1_nan = complex(
            &Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
            &Tensor::from_f64(&[f64::NAN], &[1], Device::Cpu)?,
        )?;
        assert!(!assert_close(&c_nan_1, &c_nan_2, None, None, false, true)?.passed);
        assert!(assert_close(&c_nan_1, &c_nan_2, None, None, true, true)?.passed);
        assert!(assert_close(&c_nan_1, &c_1_nan, None, None, true, true)?.passed);

        let c_ref = complex(
            &Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
            &Tensor::from_f64(&[1.0], &[1], Device::Cpu)?,
        )?;
        let c_off = complex(
            &Tensor::from_f64(&[1.0 + 3e-5], &[1], Device::Cpu)?,
            &Tensor::from_f64(&[1.0 + 4e-5], &[1], Device::Cpu)?,
        )?;
        assert!(assert_close(&c_off, &c_ref, Some(0.0), Some(5.01e-5), false, true)?.passed);
        assert!(!assert_close(&c_off, &c_ref, Some(0.0), Some(4.5e-5), false, true)?.passed);

        // 6. Exact 64-bit integer comparison without f64 precision loss.
        let big = 1_i64 << 62;
        let i64_a = Tensor::from_i64(&[big], &[1], Device::Cpu)?;
        let i64_b = Tensor::from_i64(&[big + 1], &[1], Device::Cpu)?;
        assert_eq!(
            assert_close(&i64_a, &i64_b, None, None, false, true)?,
            AssertCloseResult {
                passed: false,
                reason: Some("value_mismatch"),
            }
        );
        assert!(assert_close(&i64_a, &i64_a, None, None, false, true)?.passed);

        let u64_a = Tensor::from_u64(&[u64::MAX], &[1], Device::Cpu)?;
        let u64_b = Tensor::from_u64(&[u64::MAX - 1], &[1], Device::Cpu)?;
        assert_eq!(
            assert_close(&u64_a, &u64_b, None, None, false, true)?,
            AssertCloseResult {
                passed: false,
                reason: Some("value_mismatch"),
            }
        );
        assert!(assert_close(&u64_a, &u64_a, None, None, false, true)?.passed);

        // 7. Empty tensors and Inf handling.
        let empty = Tensor::zeros(&[0, 3], DType::F32, Device::Cpu)?;
        assert!(assert_close(&empty, &empty, None, None, false, true)?.passed);
        let pos_inf = Tensor::from_f64(&[f64::INFINITY], &[1], Device::Cpu)?;
        let neg_inf = Tensor::from_f64(&[f64::NEG_INFINITY], &[1], Device::Cpu)?;
        assert!(assert_close(&pos_inf, &pos_inf, None, None, false, true)?.passed);
        assert!(
            !assert_close(
                &pos_inf,
                &neg_inf,
                Some(0.0),
                Some(f64::INFINITY),
                false,
                true
            )?
            .passed
        );
        Ok(())
    }
}
