//! Numerical central-difference gradient verification matching `torch.autograd.gradcheck`.

use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{grad, is_inference_mode, no_grad, with_grad_enabled};
use crate::ops::compare::push_f64;
use crate::tensor::Tensor;

/// Tolerance and perturbation settings for [`gradcheck`] (matching PyTorch defaults).
#[derive(Debug, Clone, Copy)]
pub struct GradcheckConfig {
    pub eps: f64,
    pub atol: f64,
    pub rtol: f64,
}

impl Default for GradcheckConfig {
    fn default() -> Self {
        Self {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        }
    }
}

/// Deterministic, non-zero signed projection weight bounded away from zero (`|v_k| in [0.25, 1.25]`)
/// so multi-element outputs exercise full Jacobian-vector products without cancellation bias.
#[inline]
fn projection_weight(idx: usize) -> f64 {
    let s = ((idx as f64 + 1.0) * 0.731 + 0.19).sin();
    if s >= 0.0 {
        s + 0.25
    } else {
        s - 0.25
    }
}

fn eval_projected<F>(
    f: &F,
    inputs: &[Tensor],
    weights: &[f64],
    expected_dims: &[usize],
) -> FireResult<f64>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let out = no_grad(|| f(inputs))?;
    if out.dims() != expected_dims {
        return Err(FireError::ShapeMismatch(format!(
            "gradcheck(): perturbed output shape {:?} does not match baseline shape {:?}",
            out.dims(),
            expected_dims
        )));
    }
    let vals = out.to_f64_vec()?;
    let dot = vals.iter().zip(weights).map(|(&y, &w)| y * w).sum::<f64>();
    Ok(dot)
}

/// Verifies analytical gradients of `f(inputs)` computed by reverse-mode autograd against
/// central finite-difference numerical gradients `(f(x + eps) - f(x - eps)) / (2 * eps)`.
///
/// Every differentiable input (`requires_grad() == true`) must use `DType::F64` for double
/// precision. Non-differentiable auxiliary inputs (such as integer indices or boolean masks)
/// are passed through untouched. Checks `|analytic - numeric| <= atol + rtol * |numeric|` for
/// every element of every differentiable input.
pub fn gradcheck<F>(f: F, inputs: &[&Tensor], cfg: GradcheckConfig) -> FireResult<()>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradcheck(): eps must be finite and > 0.0, got {}",
            cfg.eps
        )));
    }
    if !cfg.atol.is_finite() || cfg.atol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradcheck(): atol must be finite and >= 0.0, got {}",
            cfg.atol
        )));
    }
    if !cfg.rtol.is_finite() || cfg.rtol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradcheck(): rtol must be finite and >= 0.0, got {}",
            cfg.rtol
        )));
    }
    if is_inference_mode() {
        return Err(FireError::InvalidArgument(
            "gradcheck(): cannot verify gradients while inference_mode is active".into(),
        ));
    }

    let mut diff_indices = Vec::new();
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.requires_grad() {
            if inp.dtype() != DType::F64 {
                return Err(FireError::DTypeMismatch(format!(
                    "gradcheck(): differentiable input {idx} must have dtype F64, got {}",
                    inp.dtype()
                )));
            }
            if inp.device() == Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "gradcheck(): cannot run numerical differentiation on Meta input {idx}"
                )));
            }
            diff_indices.push(idx);
        }
    }
    if diff_indices.is_empty() {
        return Err(FireError::InvalidArgument(
            "gradcheck(): expected at least one input with requires_grad=true".into(),
        ));
    }

    // Deep-clone inputs into independent contiguous buffers so caller storage is never mutated
    // and non-contiguous input layouts match finite-difference perturbations.
    let analytic_inputs: Vec<Tensor> = no_grad(|| -> FireResult<Vec<Tensor>> {
        inputs
            .iter()
            .map(|inp| {
                inp.clone_tensor()?
                    .with_requires_grad_checked(inp.requires_grad())
            })
            .collect()
    })?;

    let out = with_grad_enabled(true, || f(&analytic_inputs))?;
    if !out.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "gradcheck(): output must be floating-point, got {}",
            out.dtype()
        )));
    }
    if out.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "gradcheck(): cannot run numerical differentiation on Meta output".into(),
        ));
    }

    let out_dims = out.dims().to_vec();
    let out_numel = out.numel();
    let (v_vals, grad_out_tensor) = if out_numel == 0 {
        (
            Vec::new(),
            Tensor::zeros(&out_dims, out.dtype(), out.device())?,
        )
    } else if out_numel == 1 {
        (
            vec![1.0_f64],
            Tensor::ones(&out_dims, out.dtype(), out.device())?,
        )
    } else {
        let raw_v: Vec<f64> = (0..out_numel).map(projection_weight).collect();
        let g_t = if out.dtype() == DType::F64 {
            Tensor::from_f64(&raw_v, &out_dims, out.device())?
        } else {
            let dt = out.dtype();
            let mut bytes = Vec::with_capacity(out_numel * dt.byte_size());
            for &w in &raw_v {
                push_f64(&mut bytes, w, dt);
            }
            Tensor::from_bytes(&bytes, &out_dims, dt, out.device())?
        };
        let exact_v = g_t.to_f64_vec()?;
        (exact_v, g_t)
    };

    let analytic_grads: Vec<Option<Tensor>> = if out.requires_grad() {
        let diff_refs: Vec<&Tensor> = diff_indices.iter().map(|&i| &analytic_inputs[i]).collect();
        grad(&[&out], &diff_refs, Some(&[grad_out_tensor]), false, true)?
    } else {
        vec![None; diff_indices.len()]
    };

    let mut base_inputs: Vec<Tensor> = no_grad(|| -> FireResult<Vec<Tensor>> {
        inputs.iter().copied().map(Tensor::clone_tensor).collect()
    })?;

    for (slot, &inp_idx) in diff_indices.iter().enumerate() {
        let orig_inp = inputs[inp_idx];
        let orig_vals = orig_inp.to_f64_vec()?;
        let analytic_vals = match &analytic_grads[slot] {
            Some(g) => {
                if g.shape() != orig_inp.shape() {
                    return Err(FireError::InvalidArgument(format!(
                        "gradcheck(): analytical gradient shape {} for input {inp_idx} does not \
                         match input shape {}",
                        g.shape(),
                        orig_inp.shape()
                    )));
                }
                if g.dtype() != orig_inp.dtype() {
                    return Err(FireError::DTypeMismatch(format!(
                        "gradcheck(): analytical gradient dtype {} for input {inp_idx} does not \
                         match input dtype {}",
                        g.dtype(),
                        orig_inp.dtype()
                    )));
                }
                if g.device() != orig_inp.device() {
                    return Err(FireError::DeviceMismatch(format!(
                        "gradcheck(): analytical gradient device {} for input {inp_idx} does not \
                         match input device {}",
                        g.device(),
                        orig_inp.device()
                    )));
                }
                g.to_f64_vec()?
            }
            None => vec![0.0_f64; orig_vals.len()],
        };

        let mut work_vals = orig_vals.clone();
        let saved_slot = base_inputs[inp_idx].clone();

        for (elem_idx, (&orig_v, &analytic)) in orig_vals.iter().zip(&analytic_vals).enumerate() {
            work_vals[elem_idx] = orig_v + cfg.eps;
            base_inputs[inp_idx] =
                Tensor::from_f64(&work_vals, orig_inp.dims(), orig_inp.device())?;
            let j_plus = eval_projected(&f, &base_inputs, &v_vals, &out_dims)?;

            work_vals[elem_idx] = orig_v - cfg.eps;
            base_inputs[inp_idx] =
                Tensor::from_f64(&work_vals, orig_inp.dims(), orig_inp.device())?;
            let j_minus = eval_projected(&f, &base_inputs, &v_vals, &out_dims)?;

            work_vals[elem_idx] = orig_v;

            let numeric = (j_plus - j_minus) / (2.0 * cfg.eps);
            let diff = (analytic - numeric).abs();
            let tol = cfg.atol + cfg.rtol * numeric.abs();

            if !analytic.is_finite() || !numeric.is_finite() || !diff.is_finite() || diff > tol {
                return Err(FireError::InvalidArgument(format!(
                    "gradcheck failed at input {inp_idx} element {elem_idx}: \
                     analytic={analytic:.12e}, numeric={numeric:.12e}, abs_diff={diff:.12e}, \
                     tol={tol:.12e} (atol={}, rtol={}, eps={})",
                    cfg.atol, cfg.rtol, cfg.eps
                )));
            }
        }

        base_inputs[inp_idx] = saved_slot;
    }

    Ok(())
}
