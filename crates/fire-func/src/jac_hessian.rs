//! Reverse-mode and mixed-mode functional differentiation:
//! `vjp`, `vjp_multi`, `grad`, `grad_and_value`, `jacrev`, `jacfwd`, `hessian`, and `hessian_rev`.

use fire_tensor::autograd::grad_ext;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::dual_jvp::DualTensor;

/// Constructs a standard basis tensor of `shape` with `1` at `flat_idx` and `0` elsewhere,
/// preserving exact dtype precision (`F32`, `F64`, `F16`, `BF16`, `F8*`) without triggering
/// host-fallback telemetry on accelerator devices.
pub(crate) fn basis_tensor(
    shape: &[usize],
    flat_idx: usize,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape_obj = Shape::try_new(shape)?;
    let numel = shape_obj.checked_numel()?;
    if flat_idx >= numel {
        return Err(FireError::OutOfBounds(format!(
            "basis_tensor: flat_idx {flat_idx} out of bounds for shape {shape_obj} (numel {numel})"
        )));
    }
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    let width = dtype.byte_size();
    let total_bytes = numel
        .checked_mul(width)
        .ok_or_else(|| FireError::InvalidArgument("basis_tensor: byte length overflow".into()))?;
    let mut bytes = vec![0u8; total_bytes];
    let offset = flat_idx * width;
    match dtype {
        DType::F32 => bytes[offset..offset + 4].copy_from_slice(&1.0f32.to_le_bytes()),
        DType::F64 => bytes[offset..offset + 8].copy_from_slice(&1.0f64.to_le_bytes()),
        DType::F16 => {
            bytes[offset..offset + 2].copy_from_slice(&DType::f32_to_f16_bits(1.0).to_le_bytes());
        }
        DType::BF16 => {
            bytes[offset..offset + 2].copy_from_slice(&DType::f32_to_bf16_bits(1.0).to_le_bytes());
        }
        DType::F8E4M3Fn => bytes[offset] = DType::f32_to_f8e4m3fn_bits(1.0),
        DType::F8E5M2 => bytes[offset] = DType::f32_to_f8e5m2_bits(1.0),
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "basis_tensor requires floating-point dtype, got {other}"
            )));
        }
    }
    Tensor::from_bytes(&bytes, shape, dtype, device)
}

pub(crate) fn validate_argnums(argnums: &[usize], num_inputs: usize) -> FireResult<()> {
    if num_inputs == 0 {
        return Err(FireError::InvalidArgument(
            "Expected at least one input tensor".into(),
        ));
    }
    if argnums.is_empty() {
        return Err(FireError::InvalidArgument(
            "argnums must contain at least one index".into(),
        ));
    }
    let mut seen = vec![false; num_inputs];
    for &a in argnums {
        if a >= num_inputs {
            return Err(FireError::InvalidArgument(format!(
                "argnum {a} out of bounds for {num_inputs} inputs"
            )));
        }
        if seen[a] {
            return Err(FireError::InvalidArgument(format!(
                "Duplicate argnum {a} in argnums"
            )));
        }
        seen[a] = true;
    }
    Ok(())
}

fn validate_argnum(argnum: usize, num_inputs: usize, op: &str) -> FireResult<()> {
    if num_inputs == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: expected at least one input tensor"
        )));
    }
    if argnum >= num_inputs {
        return Err(FireError::InvalidArgument(format!(
            "{op}: argnum {argnum} out of bounds for {num_inputs} inputs"
        )));
    }
    Ok(())
}

fn fill_unused_grads(grads: Vec<Option<Tensor>>, leaves: &[Tensor]) -> FireResult<Vec<Tensor>> {
    grads
        .into_iter()
        .zip(leaves)
        .map(|(maybe_g, leaf)| match maybe_g {
            Some(g) => Ok(g),
            None => leaf.zeros_like(),
        })
        .collect()
}

/// Reusable vector-Jacobian product closure returned by [`vjp`] and [`vjp_multi`].
///
/// Retains the forward autograd graph so [`VjpFn::apply`] / [`VjpFn::apply_multi`] can be
/// invoked multiple times with different cotangent vectors without mutating caller `.grad()`.
pub struct VjpFn {
    outputs: Vec<Tensor>,
    leaves: Vec<Tensor>,
}

impl VjpFn {
    /// Evaluates the vector-Jacobian product `cotangent^T @ J_f(primals)` for a single-output `vjp`.
    pub fn apply(&self, cotangent: &Tensor) -> FireResult<Vec<Tensor>> {
        if self.outputs.len() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "VjpFn::apply expects a single-output VJP, but function produced {} outputs; use apply_multi",
                self.outputs.len()
            )));
        }
        self.apply_multi(std::slice::from_ref(cotangent))
    }

    /// Evaluates the vector-Jacobian product for multi-output functions using one cotangent per output.
    pub fn apply_multi(&self, cotangents: &[Tensor]) -> FireResult<Vec<Tensor>> {
        self.apply_multi_with_graph(cotangents, false)
    }

    /// Evaluates the vector-Jacobian product with optional higher-order graph creation (`create_graph`).
    pub fn apply_multi_with_graph(
        &self,
        cotangents: &[Tensor],
        create_graph: bool,
    ) -> FireResult<Vec<Tensor>> {
        if cotangents.len() != self.outputs.len() {
            return Err(FireError::InvalidArgument(format!(
                "VjpFn: expected {} cotangents for {} outputs, got {}",
                self.outputs.len(),
                self.outputs.len(),
                cotangents.len()
            )));
        }

        let mut active_outs = Vec::with_capacity(self.outputs.len());
        let mut active_cts = Vec::with_capacity(cotangents.len());
        for (i, (out, ct)) in self.outputs.iter().zip(cotangents).enumerate() {
            if ct.shape() != out.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "VjpFn: cotangent[{i}] shape {} does not match output shape {}",
                    ct.shape(),
                    out.shape()
                )));
            }
            if ct.dtype() != out.dtype() {
                return Err(FireError::DTypeMismatch(format!(
                    "VjpFn: cotangent[{i}] dtype {} does not match output dtype {}",
                    ct.dtype(),
                    out.dtype()
                )));
            }
            if ct.device() != out.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "VjpFn: cotangent[{i}] device {} does not match output device {}",
                    ct.device(),
                    out.device()
                )));
            }
            if out.requires_grad() {
                active_outs.push(out.clone());
                active_cts.push(ct.clone());
            }
        }

        if active_outs.is_empty() {
            return self.leaves.iter().map(Tensor::zeros_like).collect();
        }

        let raw = grad_ext(
            &active_outs,
            &self.leaves,
            Some(&active_cts),
            true,
            create_graph,
            true,
        )?;
        fill_unused_grads(raw, &self.leaves)
    }
}

/// Evaluates `f(primals)` and returns `(primal_out, vjp_fn)` where `vjp_fn.apply(cotangent)`
/// computes exact reverse-mode vector-Jacobian products wrt every input in `primals`
/// without mutating caller `.grad()` slots, matching `torch.func.vjp`.
pub fn vjp<F>(f: F, primals: &[Tensor]) -> FireResult<(Tensor, VjpFn)>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    if primals.is_empty() {
        return Err(FireError::InvalidArgument(
            "vjp requires at least one primal input".into(),
        ));
    }
    let leaves: Vec<Tensor> = primals
        .iter()
        .map(|p| p.detach().with_requires_grad_checked(true))
        .collect::<FireResult<_>>()?;
    let out = f(&leaves)?;
    if !out.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "vjp requires floating-point output, got {}",
            out.dtype()
        )));
    }
    let primal_out = out.detach();
    let vjp_fn = VjpFn {
        outputs: vec![out],
        leaves,
    };
    Ok((primal_out, vjp_fn))
}

/// Multi-output variant of [`vjp`] returning `(primals_out, vjp_fn)`.
pub fn vjp_multi<F>(f: F, primals: &[Tensor]) -> FireResult<(Vec<Tensor>, VjpFn)>
where
    F: Fn(&[Tensor]) -> FireResult<Vec<Tensor>>,
{
    if primals.is_empty() {
        return Err(FireError::InvalidArgument(
            "vjp_multi requires at least one primal input".into(),
        ));
    }
    let leaves: Vec<Tensor> = primals
        .iter()
        .map(|p| p.detach().with_requires_grad_checked(true))
        .collect::<FireResult<_>>()?;
    let outputs = f(&leaves)?;
    if outputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "vjp_multi: function returned empty output list".into(),
        ));
    }
    for (i, out) in outputs.iter().enumerate() {
        if !out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "vjp_multi: output[{i}] must be floating-point, got {}",
                out.dtype()
            )));
        }
    }
    let primals_out: Vec<Tensor> = outputs.iter().map(Tensor::detach).collect();
    let vjp_fn = VjpFn { outputs, leaves };
    Ok((primals_out, vjp_fn))
}

/// Computes `(grads, value)` of scalar-valued `f` with respect to `inputs[argnums]` without
/// mutating caller `.grad()` slots, matching `torch.func.grad_and_value`.
///
/// Rejects non-scalar (`rank() != 0`) outputs with `FireError::InvalidArgument`
/// (`"grad can be implicitly created only for scalar outputs"`).
pub fn grad_and_value<F>(
    f: F,
    argnums: &[usize],
    inputs: &[Tensor],
) -> FireResult<(Vec<Tensor>, Tensor)>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    grad_and_value_with_graph(f, argnums, inputs, false)
}

/// Higher-order-capable variant of [`grad_and_value`] supporting `create_graph = true`.
pub fn grad_and_value_with_graph<F>(
    f: F,
    argnums: &[usize],
    inputs: &[Tensor],
    create_graph: bool,
) -> FireResult<(Vec<Tensor>, Tensor)>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    validate_argnums(argnums, inputs.len())?;

    let mut is_arg = vec![false; inputs.len()];
    for &a in argnums {
        is_arg[a] = true;
    }

    let mut call_inputs = Vec::with_capacity(inputs.len());
    for (i, inp) in inputs.iter().enumerate() {
        if is_arg[i] {
            if create_graph && inp.requires_grad() {
                call_inputs.push(inp.clone());
            } else {
                call_inputs.push(inp.detach().with_requires_grad_checked(true)?);
            }
        } else if create_graph {
            call_inputs.push(inp.clone());
        } else {
            call_inputs.push(inp.detach());
        }
    }

    let out = f(&call_inputs)?;
    if out.rank() != 0 {
        return Err(FireError::InvalidArgument(format!(
            "grad can be implicitly created only for scalar outputs (got shape {})",
            out.shape()
        )));
    }
    if !out.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "grad can be implicitly created only for real floating-point scalar outputs (got {})",
            out.dtype()
        )));
    }

    let target_leaves: Vec<Tensor> = argnums.iter().map(|&a| call_inputs[a].clone()).collect();
    let value_out = if create_graph {
        out.clone()
    } else {
        out.detach()
    };

    if !out.requires_grad() {
        let zeros = target_leaves
            .iter()
            .map(Tensor::zeros_like)
            .collect::<FireResult<Vec<_>>>()?;
        return Ok((zeros, value_out));
    }

    let raw = grad_ext(
        std::slice::from_ref(&out),
        &target_leaves,
        None,
        create_graph,
        create_graph,
        true,
    )?;
    let grads = fill_unused_grads(raw, &target_leaves)?;
    Ok((grads, value_out))
}

/// Computes exact reverse-mode gradients of scalar-valued `f` with respect to `inputs[argnums]`
/// without mutating caller `.grad()` slots, matching `torch.func.grad`.
pub fn grad<F>(f: F, argnums: &[usize], inputs: &[Tensor]) -> FireResult<Vec<Tensor>>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    let (grads, _val) = grad_and_value(f, argnums, inputs)?;
    Ok(grads)
}

/// Computes the exact reverse-mode Jacobian of `f` wrt `inputs[argnum]` with output shape
/// `[...out_shape, ...in_shape]`, matching `torch.func.jacrev`.
pub fn jacrev<F>(f: F, argnum: usize, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    jacrev_with_graph(f, argnum, inputs, false)
}

/// Computes the exact reverse-mode Jacobian of `f` wrt `inputs[argnum]` with optional
/// higher-order graph retention (`create_graph = true`).
pub fn jacrev_with_graph<F>(
    f: F,
    argnum: usize,
    inputs: &[Tensor],
    create_graph: bool,
) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    validate_argnum(argnum, inputs.len(), "jacrev")?;
    if !inputs[argnum].dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "jacrev: differentiated input must be floating-point, got {}",
            inputs[argnum].dtype()
        )));
    }

    let mut call_inputs = Vec::with_capacity(inputs.len());
    for (i, inp) in inputs.iter().enumerate() {
        if i == argnum {
            if create_graph && inp.requires_grad() {
                call_inputs.push(inp.clone());
            } else {
                call_inputs.push(inp.detach().with_requires_grad_checked(true)?);
            }
        } else if create_graph {
            call_inputs.push(inp.clone());
        } else {
            call_inputs.push(inp.detach());
        }
    }

    let target = call_inputs[argnum].clone();
    let out = f(&call_inputs)?;
    if !out.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "jacrev: function output must be floating-point, got {}",
            out.dtype()
        )));
    }

    reverse_jacobian_tensor(&out, &target, false, create_graph)
}

/// Computes the reverse-mode Jacobian `d(out) / d(target)` of shape `[...out.dims, ...target.dims]`.
fn reverse_jacobian_tensor(
    out: &Tensor,
    target: &Tensor,
    retain_graph: bool,
    create_graph: bool,
) -> FireResult<Tensor> {
    let out_dims = out.dims();
    let in_dims = target.dims();
    let mut jac_dims = Vec::with_capacity(out_dims.len() + in_dims.len());
    jac_dims.extend_from_slice(out_dims);
    jac_dims.extend_from_slice(in_dims);

    let out_numel = out.numel();
    let in_numel = target.numel();
    if out_numel == 0 || in_numel == 0 || !out.requires_grad() {
        return Tensor::zeros(&jac_dims, target.dtype(), target.device());
    }

    let mut rows = Vec::with_capacity(out_numel);
    for i in 0..out_numel {
        let ct = basis_tensor(out_dims, i, out.dtype(), out.device())?;
        let retain = (i + 1 < out_numel) || retain_graph || create_graph;
        let maybe_g = grad_ext(
            std::slice::from_ref(out),
            std::slice::from_ref(target),
            Some(&[ct]),
            retain,
            create_graph,
            true,
        )?
        .into_iter()
        .next()
        .flatten();
        let row = match maybe_g {
            Some(g) => g,
            None => target.zeros_like()?,
        };
        rows.push(row);
    }
    let refs: Vec<&Tensor> = rows.iter().collect();
    Tensor::stack(&refs, 0)?.reshape(&jac_dims)
}

/// Computes the exact forward-mode Jacobian of `f` wrt `inputs[argnum]` with output shape
/// `[...out_shape, ...in_shape]` using analytical [`DualTensor`] JVP propagation,
/// matching `torch.func.jacfwd`.
pub fn jacfwd<F>(f: F, argnum: usize, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[DualTensor]) -> FireResult<DualTensor>,
{
    validate_argnum(argnum, inputs.len(), "jacfwd")?;
    let x = &inputs[argnum];
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "jacfwd: differentiated input must be floating-point, got {}",
            x.dtype()
        )));
    }

    let in_dims = x.dims();
    let in_numel = x.numel();

    let mut const_duals = Vec::with_capacity(inputs.len());
    for inp in inputs {
        const_duals.push(DualTensor::constant(inp.detach())?);
    }

    if in_numel == 0 {
        let out = f(&const_duals)?;
        if !out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "jacfwd: function output must be floating-point, got {}",
                out.dtype()
            )));
        }
        let mut jac_dims = Vec::with_capacity(out.rank() + in_dims.len());
        jac_dims.extend_from_slice(out.dims());
        jac_dims.extend_from_slice(in_dims);
        return Tensor::zeros(&jac_dims, out.dtype(), out.device());
    }

    let mut cols = Vec::with_capacity(in_numel);
    let mut out_dims: Option<Vec<usize>> = None;
    for j in 0..in_numel {
        let basis = basis_tensor(in_dims, j, x.dtype(), x.device())?;
        let mut duals = const_duals.clone();
        duals[argnum] = DualTensor::new(x.detach(), basis)?;
        let out = f(&duals)?;
        if !out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "jacfwd: function output must be floating-point, got {}",
                out.dtype()
            )));
        }
        if out_dims.is_none() {
            out_dims = Some(out.dims().to_vec());
        }
        cols.push(out.into_parts().1);
    }

    let out_dims = out_dims.unwrap_or_default();
    let mut jac_dims = Vec::with_capacity(out_dims.len() + in_dims.len());
    jac_dims.extend_from_slice(&out_dims);
    jac_dims.extend_from_slice(in_dims);

    let refs: Vec<&Tensor> = cols.iter().collect();
    Tensor::stack(&refs, out_dims.len() as isize)?.reshape(&jac_dims)
}

/// Computes the exact Hessian of `f` wrt `inputs[argnum]` via forward-over-reverse AD
/// (`jacfwd` over `jacrev`), matching `torch.func.hessian`.
///
/// For scalar-valued `f` and input shape `[...in_shape]`, returns shape `[...in_shape, ...in_shape]`.
/// For tensor-valued `f` of shape `[...out_shape]`, returns `[...out_shape, ...in_shape, ...in_shape]`.
pub fn hessian<F>(f: F, argnum: usize, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[DualTensor]) -> FireResult<DualTensor>,
{
    validate_argnum(argnum, inputs.len(), "hessian")?;
    let x = &inputs[argnum];
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "hessian: differentiated input must be floating-point, got {}",
            x.dtype()
        )));
    }

    let in_dims = x.dims();
    let in_numel = x.numel();

    let mut const_duals = Vec::with_capacity(inputs.len());
    for inp in inputs {
        const_duals.push(DualTensor::constant(inp.detach())?);
    }

    if in_numel == 0 {
        let out = f(&const_duals)?;
        if !out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "hessian: function output must be floating-point, got {}",
                out.dtype()
            )));
        }
        let mut hess_dims = Vec::with_capacity(out.rank() + 2 * in_dims.len());
        hess_dims.extend_from_slice(out.dims());
        hess_dims.extend_from_slice(in_dims);
        hess_dims.extend_from_slice(in_dims);
        return Tensor::zeros(&hess_dims, out.dtype(), out.device());
    }

    let mut cols = Vec::with_capacity(in_numel);
    let mut out_dims: Option<Vec<usize>> = None;

    for j in 0..in_numel {
        let x_leaf = x.detach().with_requires_grad_checked(true)?;
        let basis = basis_tensor(in_dims, j, x.dtype(), x.device())?;
        let mut duals = const_duals.clone();
        duals[argnum] = DualTensor::new(x_leaf.clone(), basis)?;
        let dual_out = f(&duals)?;
        let (primal_out, tangent_j) = dual_out.into_parts();
        if !primal_out.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "hessian: function output must be floating-point, got {}",
                primal_out.dtype()
            )));
        }
        if out_dims.is_none() {
            out_dims = Some(primal_out.dims().to_vec());
        }

        let col = if tangent_j.rank() == 0 {
            if !tangent_j.requires_grad() {
                x_leaf.zeros_like()?
            } else {
                let maybe_g = grad_ext(
                    std::slice::from_ref(&tangent_j),
                    std::slice::from_ref(&x_leaf),
                    None,
                    false,
                    false,
                    true,
                )?
                .into_iter()
                .next()
                .flatten();
                match maybe_g {
                    Some(g) => g,
                    None => x_leaf.zeros_like()?,
                }
            }
        } else {
            reverse_jacobian_tensor(&tangent_j, &x_leaf, false, false)?
        };
        cols.push(col);
    }

    let out_dims = out_dims.unwrap_or_default();
    let stack_axis = (out_dims.len() + in_dims.len()) as isize;
    let mut hess_dims = Vec::with_capacity(out_dims.len() + 2 * in_dims.len());
    hess_dims.extend_from_slice(&out_dims);
    hess_dims.extend_from_slice(in_dims);
    hess_dims.extend_from_slice(in_dims);

    let refs: Vec<&Tensor> = cols.iter().collect();
    Tensor::stack(&refs, stack_axis)?.reshape(&hess_dims)
}

/// Computes the exact Hessian of any differentiable `Tensor` function `f` wrt `inputs[argnum]`
/// via reverse-over-reverse differentiation (`jacrev` over `grad` using `create_graph = true`),
/// matching `torch.func.hessian`.
pub fn hessian_rev<F>(f: F, argnum: usize, inputs: &[Tensor]) -> FireResult<Tensor>
where
    F: Fn(&[Tensor]) -> FireResult<Tensor>,
{
    validate_argnum(argnum, inputs.len(), "hessian_rev")?;
    let x = &inputs[argnum];
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "hessian_rev: differentiated input must be floating-point, got {}",
            x.dtype()
        )));
    }

    let x_leaf = x.detach().with_requires_grad_checked(true)?;
    let mut call_inputs = Vec::with_capacity(inputs.len());
    for (i, inp) in inputs.iter().enumerate() {
        if i == argnum {
            call_inputs.push(x_leaf.clone());
        } else {
            call_inputs.push(inp.detach());
        }
    }

    let out = f(&call_inputs)?;
    if !out.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "hessian_rev: function output must be floating-point, got {}",
            out.dtype()
        )));
    }

    let out_dims = out.dims();
    let in_dims = x_leaf.dims();
    let mut hess_dims = Vec::with_capacity(out_dims.len() + 2 * in_dims.len());
    hess_dims.extend_from_slice(out_dims);
    hess_dims.extend_from_slice(in_dims);
    hess_dims.extend_from_slice(in_dims);

    let out_numel = out.numel();
    let in_numel = x_leaf.numel();
    if out_numel == 0 || in_numel == 0 || !out.requires_grad() {
        return Tensor::zeros(&hess_dims, x_leaf.dtype(), x_leaf.device());
    }

    if out.rank() == 0 {
        let maybe_g1 = grad_ext(
            std::slice::from_ref(&out),
            std::slice::from_ref(&x_leaf),
            None,
            true,
            true,
            true,
        )?
        .into_iter()
        .next()
        .flatten();
        let Some(g1) = maybe_g1 else {
            return Tensor::zeros(&hess_dims, x_leaf.dtype(), x_leaf.device());
        };
        if !g1.requires_grad() {
            return Tensor::zeros(&hess_dims, x_leaf.dtype(), x_leaf.device());
        }
        return reverse_jacobian_tensor(&g1, &x_leaf, false, false);
    }

    let mut per_out = Vec::with_capacity(out_numel);
    let mut single_hess_dims = Vec::with_capacity(2 * in_dims.len());
    single_hess_dims.extend_from_slice(in_dims);
    single_hess_dims.extend_from_slice(in_dims);

    for o in 0..out_numel {
        let ct_o = basis_tensor(out_dims, o, out.dtype(), out.device())?;
        let maybe_g1 = grad_ext(
            std::slice::from_ref(&out),
            std::slice::from_ref(&x_leaf),
            Some(&[ct_o]),
            true,
            true,
            true,
        )?
        .into_iter()
        .next()
        .flatten();
        let h_o = match maybe_g1 {
            Some(g1) if g1.requires_grad() => {
                reverse_jacobian_tensor(&g1, &x_leaf, o + 1 < out_numel, false)?
            }
            _ => Tensor::zeros(&single_hess_dims, x_leaf.dtype(), x_leaf.device())?,
        };
        per_out.push(h_o);
    }
    let refs: Vec<&Tensor> = per_out.iter().collect();
    Tensor::stack(&refs, 0)?.reshape(&hess_dims)
}
