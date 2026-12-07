//! Pure-Rust `F64` second-order autograd verifier (`gradgradcheck`), matching
//! `torch.autograd.gradgradcheck`.

use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::{grad_ext, is_inference_mode, no_grad, with_grad_enabled};
use crate::tensor::Tensor;

/// Tolerance and perturbation settings for [`gradgradcheck`] (matching PyTorch defaults).
#[derive(Debug, Clone, Copy)]
pub struct GradgradcheckConfig {
    pub eps: f64,
    pub atol: f64,
    pub rtol: f64,
}

impl Default for GradgradcheckConfig {
    fn default() -> Self {
        Self {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        }
    }
}

/// Deterministic, non-trivial `grad_outputs` seed in `[0.9, 1.1]` so second-order verification
/// exercises both `d(g1)/d(inputs)` and `d(g1)/d(grad_outputs)` without cancellation bias.
#[inline]
fn default_grad_output_val(out_idx: usize, elem_idx: usize) -> f64 {
    let phase = ((out_idx * 97 + elem_idx + 1) as f64) * 0.731 + 0.19;
    1.0 + 0.1 * phase.sin()
}

fn clone_leaf_tensors(src: &[Tensor]) -> FireResult<Vec<Tensor>> {
    no_grad(|| {
        src.iter()
            .map(|t| {
                t.clone_tensor()?
                    .with_requires_grad_checked(t.requires_grad())
            })
            .collect()
    })
}

fn validate_grad_matches(label: &str, grad: &Tensor, target: &Tensor) -> FireResult<()> {
    if grad.shape() != target.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "gradgradcheck(): {label} shape {} does not match expected shape {}",
            grad.shape(),
            target.shape()
        )));
    }
    if grad.dtype() != target.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "gradgradcheck(): {label} dtype {} does not match expected dtype {}",
            grad.dtype(),
            target.dtype()
        )));
    }
    if grad.device() != target.device() {
        return Err(FireError::DeviceMismatch(format!(
            "gradgradcheck(): {label} device {} does not match expected device {}",
            grad.device(),
            target.device()
        )));
    }
    Ok(())
}

struct EvalCtx<'a> {
    diff_input_indices: &'a [usize],
    active_out_indices: &'a [usize],
    expected_out_dims: &'a [Vec<usize>],
    total_rows: usize,
}

struct VerifyCtx<'a> {
    ana_jac: &'a [f64],
    total_cols: usize,
    row_meta: &'a [(usize, usize)],
    cfg: GradgradcheckConfig,
}

/// Evaluates the 1st-order gradient function `g(inps, gos)` and flattens all differentiable
/// input gradients into a contiguous `Vec<f64>` of length `ctx.total_rows`.
fn eval_g1_flat<F>(
    ctx: &EvalCtx<'_>,
    func: &F,
    cur_inputs: &[Tensor],
    cur_gos: &[Tensor],
) -> FireResult<Vec<f64>>
where
    F: Fn(&[Tensor]) -> FireResult<Vec<Tensor>>,
{
    let fresh_inputs = clone_leaf_tensors(cur_inputs)?;
    let outs = with_grad_enabled(true, || func(&fresh_inputs))?;
    if outs.len() != ctx.expected_out_dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "gradgradcheck(): perturbed func returned {} outputs, expected {}",
            outs.len(),
            ctx.expected_out_dims.len()
        )));
    }
    for (oi, (out, exp_dims)) in outs.iter().zip(ctx.expected_out_dims).enumerate() {
        if out.dims() != exp_dims.as_slice() {
            return Err(FireError::ShapeMismatch(format!(
                "gradgradcheck(): perturbed output {oi} shape {:?} does not match baseline {:?}",
                out.dims(),
                exp_dims
            )));
        }
    }

    let mut act_outs = Vec::with_capacity(ctx.active_out_indices.len());
    let mut act_gos = Vec::with_capacity(ctx.active_out_indices.len());
    for &oi in ctx.active_out_indices {
        if outs[oi].requires_grad() {
            act_outs.push(outs[oi].clone());
            act_gos.push(cur_gos[oi].clone());
        }
    }
    if act_outs.is_empty() {
        return Ok(vec![0.0_f64; ctx.total_rows]);
    }

    let diff_inps: Vec<Tensor> = ctx
        .diff_input_indices
        .iter()
        .map(|&i| fresh_inputs[i].clone())
        .collect();
    let g1_list = grad_ext(&act_outs, &diff_inps, Some(&act_gos), false, false, true)?;

    let mut flat = Vec::with_capacity(ctx.total_rows);
    for (slot, maybe_g1) in g1_list.into_iter().enumerate() {
        let orig = &fresh_inputs[ctx.diff_input_indices[slot]];
        match maybe_g1 {
            Some(g) => {
                validate_grad_matches("perturbed first-order grad", &g, orig)?;
                flat.extend_from_slice(&g.to_f64_vec()?);
            }
            None => flat.resize(flat.len() + orig.numel(), 0.0_f64),
        }
    }
    Ok(flat)
}

fn verify_jacobian_column(
    vctx: &VerifyCtx<'_>,
    var_desc: &str,
    global_col: usize,
    g_plus: &[f64],
    g_minus: &[f64],
) -> FireResult<()> {
    let inv_two_eps = 1.0 / (2.0 * vctx.cfg.eps);
    for (row, &(g1_inp_idx, g1_elem_idx)) in vctx.row_meta.iter().enumerate() {
        let numeric = (g_plus[row] - g_minus[row]) * inv_two_eps;
        let analytic = vctx.ana_jac[row * vctx.total_cols + global_col];
        let diff = (analytic - numeric).abs();
        let tol = vctx.cfg.atol + vctx.cfg.rtol * numeric.abs();

        if !analytic.is_finite() || !numeric.is_finite() || !diff.is_finite() || diff > tol {
            return Err(FireError::InvalidArgument(format!(
                "gradgradcheck failed for d(grad_input[{g1_inp_idx}][{g1_elem_idx}])/d({var_desc}): \
                 analytic={analytic:.12e}, numeric={numeric:.12e}, abs_diff={diff:.12e}, \
                 tol={tol:.12e} (atol={}, rtol={}, eps={})",
                vctx.cfg.atol, vctx.cfg.rtol, vctx.cfg.eps
            )));
        }
    }
    Ok(())
}

/// Verifies second-order analytical derivatives of `func(inputs)` computed via `grad_ext` with
/// `create_graph = true` against central finite differences of the 1st-order gradients over all
/// differentiable `inputs` and `grad_outputs` (matching `torch.autograd.gradgradcheck`).
///
/// Every differentiable input (`requires_grad() == true`) and differentiable output/grad_output
/// must have `DType::F64`. Non-differentiable auxiliary inputs are forwarded untouched.
/// When `grad_outputs` is `None`, deterministic non-trivial `F64` `grad_outputs` with
/// `requires_grad = true` are synthesized so derivatives with respect to both `inputs` and
/// `grad_outputs` are verified.
pub fn gradgradcheck<F>(
    func: F,
    inputs: &[Tensor],
    grad_outputs: Option<&[Tensor]>,
    cfg: GradgradcheckConfig,
) -> FireResult<()>
where
    F: Fn(&[Tensor]) -> FireResult<Vec<Tensor>>,
{
    if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradgradcheck(): eps must be finite and > 0.0, got {}",
            cfg.eps
        )));
    }
    if !cfg.atol.is_finite() || cfg.atol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradgradcheck(): atol must be finite and >= 0.0, got {}",
            cfg.atol
        )));
    }
    if !cfg.rtol.is_finite() || cfg.rtol < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "gradgradcheck(): rtol must be finite and >= 0.0, got {}",
            cfg.rtol
        )));
    }
    if is_inference_mode() {
        return Err(FireError::InvalidArgument(
            "gradgradcheck(): cannot verify second-order gradients while inference_mode is active"
                .into(),
        ));
    }

    let mut diff_input_indices = Vec::new();
    for (idx, inp) in inputs.iter().enumerate() {
        if inp.requires_grad() {
            if inp.dtype() != DType::F64 {
                return Err(FireError::DTypeMismatch(format!(
                    "gradgradcheck(): differentiable input {idx} must have dtype F64, got {}",
                    inp.dtype()
                )));
            }
            if inp.device() == Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "gradgradcheck(): cannot run numerical differentiation on Meta input {idx}"
                )));
            }
            diff_input_indices.push(idx);
        }
    }
    if diff_input_indices.is_empty() {
        return Err(FireError::InvalidArgument(
            "gradgradcheck(): expected at least one input with requires_grad=true".into(),
        ));
    }

    // 1. Baseline forward pass with fresh contiguous leaf clones.
    let ana_inputs = clone_leaf_tensors(inputs)?;
    let baseline_outs = with_grad_enabled(true, || func(&ana_inputs))?;
    if baseline_outs.is_empty() {
        return Err(FireError::InvalidArgument(
            "gradgradcheck(): func returned no outputs".into(),
        ));
    }

    let expected_out_dims: Vec<Vec<usize>> =
        baseline_outs.iter().map(|o| o.dims().to_vec()).collect();
    let mut active_out_indices = Vec::new();
    for (oi, out) in baseline_outs.iter().enumerate() {
        if out.requires_grad() {
            if out.dtype() != DType::F64 {
                return Err(FireError::DTypeMismatch(format!(
                    "gradgradcheck(): differentiable output {oi} must have dtype F64, got {}",
                    out.dtype()
                )));
            }
            if out.device() == Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "gradgradcheck(): cannot run numerical differentiation on Meta output {oi}"
                )));
            }
            active_out_indices.push(oi);
        }
    }

    // 2. Construct or validate `grad_outputs`.
    let ana_gos: Vec<Tensor> = match grad_outputs {
        Some(user_gos) => {
            if user_gos.len() != baseline_outs.len() {
                return Err(FireError::InvalidArgument(format!(
                    "gradgradcheck(): expected {} grad_outputs for {} outputs, got {}",
                    baseline_outs.len(),
                    baseline_outs.len(),
                    user_gos.len()
                )));
            }
            let mut cloned = Vec::with_capacity(user_gos.len());
            for (oi, (go, out)) in user_gos.iter().zip(&baseline_outs).enumerate() {
                validate_grad_matches(&format!("grad_outputs[{oi}]"), go, out)?;
                if go.requires_grad() {
                    if go.dtype() != DType::F64 {
                        return Err(FireError::DTypeMismatch(format!(
                            "gradgradcheck(): differentiable grad_output {oi} must have dtype F64, got {}",
                            go.dtype()
                        )));
                    }
                    if go.device() == Device::Meta {
                        return Err(FireError::InvalidArgument(format!(
                            "gradgradcheck(): cannot run numerical differentiation on Meta grad_output {oi}"
                        )));
                    }
                }
                cloned.push(no_grad(|| {
                    go.clone_tensor()?
                        .with_requires_grad_checked(go.requires_grad())
                })?);
            }
            cloned
        }
        None => {
            let mut synthesized = Vec::with_capacity(baseline_outs.len());
            for (oi, out) in baseline_outs.iter().enumerate() {
                if out.requires_grad() {
                    let vals: Vec<f64> = (0..out.numel())
                        .map(|elem| default_grad_output_val(oi, elem))
                        .collect();
                    let go = no_grad(|| {
                        Tensor::from_f64(&vals, out.dims(), out.device())?
                            .with_requires_grad_checked(true)
                    })?;
                    synthesized.push(go);
                } else {
                    synthesized.push(Tensor::zeros(out.dims(), out.dtype(), out.device())?);
                }
            }
            synthesized
        }
    };

    if active_out_indices.is_empty() {
        return Ok(());
    }

    let diff_go_indices: Vec<usize> = ana_gos
        .iter()
        .enumerate()
        .filter_map(|(oi, go)| go.requires_grad().then_some(oi))
        .collect();

    // Snapshot detached `grad_outputs` for numerical central-difference evaluations.
    let base_gos: Vec<Tensor> = no_grad(|| {
        ana_gos
            .iter()
            .map(Tensor::clone_tensor)
            .collect::<FireResult<Vec<_>>>()
    })?;

    // 3. First-order gradients with `create_graph = true, retain_graph = true, allow_unused = true`.
    let active_outs: Vec<Tensor> = active_out_indices
        .iter()
        .map(|&oi| baseline_outs[oi].clone())
        .collect();
    let active_gos: Vec<Tensor> = active_out_indices
        .iter()
        .map(|&oi| ana_gos[oi].clone())
        .collect();
    let diff_inps: Vec<Tensor> = diff_input_indices
        .iter()
        .map(|&idx| ana_inputs[idx].clone())
        .collect();

    let raw_g1 = grad_ext(
        &active_outs,
        &diff_inps,
        Some(&active_gos),
        true,
        true,
        true,
    )?;
    for (slot, maybe_g1) in raw_g1.iter().enumerate() {
        if let Some(g1_t) = maybe_g1 {
            let inp_idx = diff_input_indices[slot];
            validate_grad_matches(
                &format!("first-order analytical grad for input {inp_idx}"),
                g1_t,
                &inputs[inp_idx],
            )?;
        }
    }

    // 4. Build full analytical 2nd-order Jacobian `d(g1)/d([diff_inputs, diff_grad_outputs])`.
    let mut row_meta: Vec<(usize, usize)> = Vec::new();
    let mut row_starts: Vec<usize> = Vec::with_capacity(diff_input_indices.len());
    for &inp_idx in &diff_input_indices {
        row_starts.push(row_meta.len());
        for elem in 0..inputs[inp_idx].numel() {
            row_meta.push((inp_idx, elem));
        }
    }
    let total_rows = row_meta.len();

    let mut all_diff_vars: Vec<Tensor> =
        Vec::with_capacity(diff_input_indices.len() + diff_go_indices.len());
    let mut col_starts: Vec<usize> =
        Vec::with_capacity(diff_input_indices.len() + diff_go_indices.len());
    let mut total_cols = 0usize;
    for &inp_idx in &diff_input_indices {
        col_starts.push(total_cols);
        total_cols += ana_inputs[inp_idx].numel();
        all_diff_vars.push(ana_inputs[inp_idx].clone());
    }
    for &go_idx in &diff_go_indices {
        col_starts.push(total_cols);
        total_cols += ana_gos[go_idx].numel();
        all_diff_vars.push(ana_gos[go_idx].clone());
    }

    if total_rows == 0 || total_cols == 0 {
        return Ok(());
    }

    let mut ana_jac = vec![0.0_f64; total_rows * total_cols];
    for (slot, maybe_g1) in raw_g1.iter().enumerate() {
        let Some(g1_t) = maybe_g1 else {
            continue;
        };
        let g1_numel = g1_t.numel();
        if g1_numel == 0 || !g1_t.requires_grad() {
            continue;
        }
        let base_row = row_starts[slot];
        let mut seed_vals = vec![0.0_f64; g1_numel];
        for r_local in 0..g1_numel {
            seed_vals[r_local] = 1.0;
            let seed = Tensor::from_f64(&seed_vals, g1_t.dims(), g1_t.device())?;
            seed_vals[r_local] = 0.0;

            let g2_list = grad_ext(
                std::slice::from_ref(g1_t),
                &all_diff_vars,
                Some(std::slice::from_ref(&seed)),
                true,
                false,
                true,
            )?;
            let row_offset = (base_row + r_local) * total_cols;
            for (var_slot, maybe_g2) in g2_list.iter().enumerate() {
                if let Some(g2_t) = maybe_g2 {
                    validate_grad_matches(
                        &format!("second-order analytical grad for variable slot {var_slot}"),
                        g2_t,
                        &all_diff_vars[var_slot],
                    )?;
                    let g2_vals = g2_t.to_f64_vec()?;
                    let col_start = col_starts[var_slot];
                    ana_jac[row_offset + col_start..row_offset + col_start + g2_vals.len()]
                        .copy_from_slice(&g2_vals);
                }
            }
        }
    }

    // Release analytical graph buffers before running numerical perturbations.
    drop(raw_g1);
    drop(active_outs);
    drop(active_gos);
    drop(diff_inps);
    drop(all_diff_vars);
    drop(baseline_outs);
    drop(ana_inputs);
    drop(ana_gos);

    // 5. Central finite differences over all differentiable `inputs` and `grad_outputs`.
    let eval_ctx = EvalCtx {
        diff_input_indices: &diff_input_indices,
        active_out_indices: &active_out_indices,
        expected_out_dims: &expected_out_dims,
        total_rows,
    };
    let verify_ctx = VerifyCtx {
        ana_jac: &ana_jac,
        total_cols,
        row_meta: &row_meta,
        cfg,
    };

    let mut work_inputs = clone_leaf_tensors(inputs)?;
    let mut work_gos = base_gos;

    for (var_slot, &inp_idx) in diff_input_indices.iter().enumerate() {
        let orig_inp = &inputs[inp_idx];
        let orig_vals = orig_inp.to_f64_vec()?;
        let mut work_vals = orig_vals.clone();
        let saved_slot = work_inputs[inp_idx].clone();
        let col_start = col_starts[var_slot];

        for (elem_idx, &orig_v) in orig_vals.iter().enumerate() {
            work_vals[elem_idx] = orig_v + cfg.eps;
            work_inputs[inp_idx] = no_grad(|| {
                Tensor::from_f64(&work_vals, orig_inp.dims(), orig_inp.device())?
                    .with_requires_grad_checked(true)
            })?;
            let g_plus = eval_g1_flat(&eval_ctx, &func, &work_inputs, &work_gos)?;

            work_vals[elem_idx] = orig_v - cfg.eps;
            work_inputs[inp_idx] = no_grad(|| {
                Tensor::from_f64(&work_vals, orig_inp.dims(), orig_inp.device())?
                    .with_requires_grad_checked(true)
            })?;
            let g_minus = eval_g1_flat(&eval_ctx, &func, &work_inputs, &work_gos)?;

            work_vals[elem_idx] = orig_v;

            let var_desc = format!("input[{inp_idx}][{elem_idx}]");
            verify_jacobian_column(
                &verify_ctx,
                &var_desc,
                col_start + elem_idx,
                &g_plus,
                &g_minus,
            )?;
        }

        work_inputs[inp_idx] = saved_slot;
    }

    let go_var_base = diff_input_indices.len();
    for (go_pos, &go_idx) in diff_go_indices.iter().enumerate() {
        let orig_go = &work_gos[go_idx];
        let orig_dims = orig_go.dims().to_vec();
        let orig_dev = orig_go.device();
        let orig_vals = orig_go.to_f64_vec()?;
        let mut work_vals = orig_vals.clone();
        let saved_slot = orig_go.clone();
        let col_start = col_starts[go_var_base + go_pos];

        for (elem_idx, &orig_v) in orig_vals.iter().enumerate() {
            work_vals[elem_idx] = orig_v + cfg.eps;
            work_gos[go_idx] = Tensor::from_f64(&work_vals, &orig_dims, orig_dev)?;
            let g_plus = eval_g1_flat(&eval_ctx, &func, &work_inputs, &work_gos)?;

            work_vals[elem_idx] = orig_v - cfg.eps;
            work_gos[go_idx] = Tensor::from_f64(&work_vals, &orig_dims, orig_dev)?;
            let g_minus = eval_g1_flat(&eval_ctx, &func, &work_inputs, &work_gos)?;

            work_vals[elem_idx] = orig_v;

            let var_desc = format!("grad_output[{go_idx}][{elem_idx}]");
            verify_jacobian_column(
                &verify_ctx,
                &var_desc,
                col_start + elem_idx,
                &g_plus,
                &g_minus,
            )?;
        }

        work_gos[go_idx] = saved_slot;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use fire_backend::UnaryOp;
    use fire_types::{Device, FireError, FireResult};

    use super::{gradgradcheck, GradgradcheckConfig};
    use crate::autograd::no_grad;
    use crate::custom_fn::{apply_custom_function_multi, CustomBackwardCallback};
    use crate::tensor::Tensor;

    #[test]
    fn gradgradcheck_passes_for_smooth_single_and_multi_input_ops() -> FireResult<()> {
        let cfg = GradgradcheckConfig::default();

        // 1. sin(x * x)
        let x = Tensor::from_f64(&[0.4, -0.8, 1.15], &[3], Device::Cpu)?.with_requires_grad(true);
        gradgradcheck(
            |xs| Ok(vec![xs[0].mul(&xs[0])?.sin()?]),
            std::slice::from_ref(&x),
            None,
            cfg,
        )?;

        // 2. asinh(x)
        let x_asinh =
            Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
        gradgradcheck(
            |xs| Ok(vec![xs[0].unary_op(UnaryOp::Asinh, "asinh")?]),
            &[x_asinh],
            None,
            cfg,
        )?;

        // 3. Multi-input nonlinear + multi-output: [a + 1.4 * b * c, (b * c).exp()]
        let a = Tensor::from_f64(&[0.3, -0.7, 1.1], &[3], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(&[0.5, -0.4, 0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        let c = Tensor::from_f64(&[-0.2, 0.9, 0.3], &[3], Device::Cpu)?.with_requires_grad(true);
        let scale = Tensor::from_f64(&[1.4], &[1], Device::Cpu)?;
        gradgradcheck(
            |xs| {
                let prod = xs[1].mul(&xs[2])?;
                let y0 = xs[0].add(&prod.mul(&xs[3])?)?;
                let y1 = prod.exp()?;
                Ok(vec![y0, y1])
            },
            &[a, b, c, scale],
            None,
            cfg,
        )?;

        // 4. Explicit grad_outputs (both requires_grad=true and requires_grad=false)
        let go_diff =
            Tensor::from_f64(&[0.7, -1.2, 0.9], &[3], Device::Cpu)?.with_requires_grad(true);
        gradgradcheck(
            |xs| Ok(vec![xs[0].pow_scalar(3.0)?]),
            std::slice::from_ref(&x),
            Some(&[go_diff]),
            cfg,
        )?;

        let go_const = Tensor::from_f64(&[1.0, 1.0, 1.0], &[3], Device::Cpu)?;
        gradgradcheck(
            |xs| Ok(vec![xs[0].mul(&xs[0])?]),
            std::slice::from_ref(&x),
            Some(&[go_const]),
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn gradgradcheck_rejects_f32_and_broken_second_order_backward() -> FireResult<()> {
        let cfg = GradgradcheckConfig::default();

        // Non-F64 differentiable input must return DTypeMismatch.
        let x_f32 = Tensor::from_f32(&[0.5, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        assert!(matches!(
            gradgradcheck(|xs| Ok(vec![xs[0].square()?]), &[x_f32], None, cfg),
            Err(FireError::DTypeMismatch(_))
        ));

        // Detached 1st-order backward (breaks 2nd-order graph for x^3) must fail.
        let x = Tensor::from_f64(&[0.7, -1.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let err = gradgradcheck(
            |xs| {
                let raw = no_grad(|| xs[0].pow_scalar(3.0))?;
                let cb: CustomBackwardCallback = Arc::new(|saved, grad_out| {
                    let s = &saved[0];
                    // Deliberately detach s so 1st-order value is right (3*x^2) but 2nd-order wrt x is 0!
                    let three = Tensor::from_f64(&[3.0], &[1], s.device())?;
                    let gx = grad_out.mul(&s.detach().square()?.mul(&three)?)?;
                    Ok(vec![Some(gx)])
                });
                let out = apply_custom_function_multi(
                    std::slice::from_ref(&xs[0]),
                    raw,
                    std::slice::from_ref(&xs[0]),
                    cb,
                )?;
                Ok(vec![out])
            },
            &[x],
            None,
            cfg,
        );
        assert!(matches!(err, Err(FireError::InvalidArgument(_))));
        Ok(())
    }
}
