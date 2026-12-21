//! Parameter vector utilities, Conv/Linear-BatchNorm weight fusion, weight/spectral norm
//! removal, and `skip_init` matching `torch.nn.utils`.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::spatial_layers::{SpectralNormLinear, WeightNormLinear};

fn ensure_float(op: &str, name: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: {name} requires floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

fn cast_dtype(t: &Tensor, dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

fn validate_bn_1d_tensor(
    op: &str,
    name: &str,
    t: &Tensor,
    channels: usize,
    device: Device,
) -> FireResult<()> {
    ensure_float(op, name, t)?;
    if t.device() != device {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: {name} device ({}) differs from weight device ({device})",
            t.device()
        )));
    }
    if t.rank() != 1 || t.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {name} expected 1D shape [{channels}], got {}",
            t.shape()
        )));
    }
    Ok(())
}

/// Flattens and concatenates a non-empty slice of parameter tensors into a single 1D vector,
/// matching `torch.nn.utils.parameters_to_vector`.
///
/// Validates that `params` is non-empty and that every parameter shares the same device and dtype.
pub fn parameters_to_vector(params: &[Tensor]) -> FireResult<Tensor> {
    let Some(first) = params.first() else {
        return Err(FireError::InvalidArgument(
            "parameters_to_vector: parameter slice must not be empty".into(),
        ));
    };
    let device = first.device();
    let dtype = first.dtype();

    let mut flat_owned = Vec::with_capacity(params.len());
    for (i, p) in params.iter().enumerate() {
        if p.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "parameters_to_vector: parameter {i} on {} differs from parameter 0 on {device}",
                p.device()
            )));
        }
        if p.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "parameters_to_vector: parameter {i} dtype {} differs from parameter 0 dtype {dtype}",
                p.dtype()
            )));
        }
        flat_owned.push(p.reshape(&[p.numel()])?);
    }

    let refs: Vec<&Tensor> = flat_owned.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Copies slices of a 1D vector `vec` back into `params` in place under [`no_grad`],
/// matching `torch.nn.utils.vector_to_parameters`.
///
/// Pre-validates rank, device, dtype, and total element count before mutating any parameter.
pub fn vector_to_parameters(vec: &Tensor, params: &[Tensor]) -> FireResult<()> {
    if vec.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "vector_to_parameters: expected 1D vector, got shape {}",
            vec.shape()
        )));
    }
    let device = vec.device();
    let dtype = vec.dtype();

    let mut total_numel: usize = 0;
    for (i, p) in params.iter().enumerate() {
        if p.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "vector_to_parameters: parameter {i} on {} differs from vector on {device}",
                p.device()
            )));
        }
        if p.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "vector_to_parameters: parameter {i} dtype {} differs from vector dtype {dtype}",
                p.dtype()
            )));
        }
        if p.is_read_only() {
            return Err(FireError::InvalidArgument(format!(
                "vector_to_parameters: parameter {i} is read-only"
            )));
        }
        total_numel = total_numel.checked_add(p.numel()).ok_or_else(|| {
            FireError::InvalidArgument(
                "vector_to_parameters: total parameter count overflow".into(),
            )
        })?;
    }

    if vec.numel() != total_numel {
        return Err(FireError::ShapeMismatch(format!(
            "vector_to_parameters: vector length {} does not match total parameter count {total_numel}",
            vec.numel()
        )));
    }

    no_grad(|| -> FireResult<()> {
        let src_vec = if params.iter().any(|p| p.storage_id() == vec.storage_id()) {
            vec.clone_tensor()?
        } else {
            vec.clone()
        };
        let mut offset: usize = 0;
        for p in params {
            let n = p.numel();
            let slice = src_vec.narrow(0, offset, n)?.reshape(p.dims())?;
            p.copy_(&slice)?;
            offset += n;
        }
        Ok(())
    })
}

/// Fuses 1D, 2D, or 3D convolution (or transposed convolution) weights and optional bias with
/// BatchNorm running statistics and affine parameters, matching
/// `torch.nn.utils.fusion.fuse_conv_bn_weights`.
#[allow(clippy::too_many_arguments)]
pub fn fuse_conv_bn_weights(
    conv_w: &Tensor,
    conv_b: Option<&Tensor>,
    bn_rm: &Tensor,
    bn_rv: &Tensor,
    bn_eps: f64,
    bn_w: Option<&Tensor>,
    bn_b: Option<&Tensor>,
    transpose: bool,
) -> FireResult<(Tensor, Tensor)> {
    const OP: &str = "fuse_conv_bn_weights";
    ensure_float(OP, "conv_w", conv_w)?;
    if !(3..=5).contains(&conv_w.rank()) {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: conv_w must be 3D, 4D, or 5D, got {}",
            conv_w.shape()
        )));
    }
    if !bn_eps.is_finite() || bn_eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{OP}: bn_eps must be finite and >= 0, got {bn_eps}"
        )));
    }

    let device = conv_w.device();
    let c_out = if transpose {
        conv_w.dims()[1]
    } else {
        conv_w.dims()[0]
    };
    validate_bn_1d_tensor(OP, "bn_rm", bn_rm, c_out, device)?;
    validate_bn_1d_tensor(OP, "bn_rv", bn_rv, c_out, device)?;
    if let Some(b) = conv_b {
        validate_bn_1d_tensor(OP, "conv_b", b, c_out, device)?;
    }
    if let Some(w) = bn_w {
        validate_bn_1d_tensor(OP, "bn_w", w, c_out, device)?;
    }
    if let Some(b) = bn_b {
        validate_bn_1d_tensor(OP, "bn_b", b, c_out, device)?;
    }

    let conv_w_dtype = conv_w.dtype();
    let conv_b_dtype = conv_b.map_or(conv_w_dtype, Tensor::dtype);
    let mut acc_dtype = DType::promote(conv_w_dtype, DType::promote(bn_rm.dtype(), bn_rv.dtype()));
    if let Some(b) = conv_b {
        acc_dtype = DType::promote(acc_dtype, b.dtype());
    }
    if let Some(w) = bn_w {
        acc_dtype = DType::promote(acc_dtype, w.dtype());
    }
    if let Some(b) = bn_b {
        acc_dtype = DType::promote(acc_dtype, b.dtype());
    }

    let w_req = conv_w.requires_grad() || bn_w.is_some_and(Tensor::requires_grad);
    let b_req = conv_b.is_some_and(Tensor::requires_grad)
        || bn_b.is_some_and(Tensor::requires_grad)
        || bn_w.is_some_and(Tensor::requires_grad);

    no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let w_acc = cast_dtype(&conv_w.detach(), acc_dtype)?;
        let rm_acc = cast_dtype(&bn_rm.detach(), acc_dtype)?;
        let rv_acc = cast_dtype(&bn_rv.detach(), acc_dtype)?;
        let cb_acc = match conv_b {
            Some(b) => cast_dtype(&b.detach(), acc_dtype)?,
            None => Tensor::zeros(&[c_out], acc_dtype, device)?,
        };
        let bw_acc = match bn_w {
            Some(w) => cast_dtype(&w.detach(), acc_dtype)?,
            None => Tensor::ones(&[c_out], acc_dtype, device)?,
        };
        let bb_acc = match bn_b {
            Some(b) => cast_dtype(&b.detach(), acc_dtype)?,
            None => Tensor::zeros(&[c_out], acc_dtype, device)?,
        };

        let eps_t = Tensor::full_with_dtype(&[1], bn_eps, acc_dtype, device)?;
        let bn_var_rsqrt = rv_acc.add(&eps_t)?.rsqrt()?;
        let scale_1d = bw_acc.mul(&bn_var_rsqrt)?;

        let mut scale_shape = vec![1usize; conv_w.rank()];
        if transpose {
            scale_shape[1] = c_out;
        } else {
            scale_shape[0] = c_out;
        }

        let fused_w = cast_dtype(&w_acc.mul(&scale_1d.reshape(&scale_shape)?)?, conv_w_dtype)?;
        let fused_b = cast_dtype(
            &cb_acc
                .sub(&rm_acc)?
                .mul(&bn_var_rsqrt)?
                .mul(&bw_acc)?
                .add(&bb_acc)?,
            conv_b_dtype,
        )?;
        Ok((
            fused_w.with_requires_grad(w_req),
            fused_b.with_requires_grad(b_req),
        ))
    })
}

/// Fuses a `Linear` weight `[Out, In]` and optional bias `[Out]` with BatchNorm running statistics
/// and affine parameters, matching `torch.nn.utils.fusion.fuse_linear_bn_weights`.
pub fn fuse_linear_bn_weights(
    lin_w: &Tensor,
    lin_b: Option<&Tensor>,
    bn_rm: &Tensor,
    bn_rv: &Tensor,
    bn_eps: f64,
    bn_w: Option<&Tensor>,
    bn_b: Option<&Tensor>,
) -> FireResult<(Tensor, Tensor)> {
    const OP: &str = "fuse_linear_bn_weights";
    ensure_float(OP, "lin_w", lin_w)?;
    if lin_w.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: lin_w must be 2D [Out, In], got {}",
            lin_w.shape()
        )));
    }
    if !bn_eps.is_finite() || bn_eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{OP}: bn_eps must be finite and >= 0, got {bn_eps}"
        )));
    }

    let device = lin_w.device();
    let c_out = lin_w.dims()[0];
    validate_bn_1d_tensor(OP, "bn_rm", bn_rm, c_out, device)?;
    validate_bn_1d_tensor(OP, "bn_rv", bn_rv, c_out, device)?;
    if let Some(b) = lin_b {
        validate_bn_1d_tensor(OP, "lin_b", b, c_out, device)?;
    }
    if let Some(w) = bn_w {
        validate_bn_1d_tensor(OP, "bn_w", w, c_out, device)?;
    }
    if let Some(b) = bn_b {
        validate_bn_1d_tensor(OP, "bn_b", b, c_out, device)?;
    }

    let lin_w_dtype = lin_w.dtype();
    let lin_b_dtype = lin_b.map_or(lin_w_dtype, Tensor::dtype);
    let mut acc_dtype = DType::promote(lin_w_dtype, DType::promote(bn_rm.dtype(), bn_rv.dtype()));
    if let Some(b) = lin_b {
        acc_dtype = DType::promote(acc_dtype, b.dtype());
    }
    if let Some(w) = bn_w {
        acc_dtype = DType::promote(acc_dtype, w.dtype());
    }
    if let Some(b) = bn_b {
        acc_dtype = DType::promote(acc_dtype, b.dtype());
    }

    let w_req = lin_w.requires_grad() || bn_w.is_some_and(Tensor::requires_grad);
    let b_req = lin_b.is_some_and(Tensor::requires_grad)
        || bn_b.is_some_and(Tensor::requires_grad)
        || bn_w.is_some_and(Tensor::requires_grad);

    no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let w_acc = cast_dtype(&lin_w.detach(), acc_dtype)?;
        let rm_acc = cast_dtype(&bn_rm.detach(), acc_dtype)?;
        let rv_acc = cast_dtype(&bn_rv.detach(), acc_dtype)?;
        let lb_acc = match lin_b {
            Some(b) => cast_dtype(&b.detach(), acc_dtype)?,
            None => Tensor::zeros(&[c_out], acc_dtype, device)?,
        };
        let bw_acc = match bn_w {
            Some(w) => cast_dtype(&w.detach(), acc_dtype)?,
            None => Tensor::ones(&[c_out], acc_dtype, device)?,
        };
        let bb_acc = match bn_b {
            Some(b) => cast_dtype(&b.detach(), acc_dtype)?,
            None => Tensor::zeros(&[c_out], acc_dtype, device)?,
        };

        let eps_t = Tensor::full_with_dtype(&[1], bn_eps, acc_dtype, device)?;
        let bn_var_rsqrt = rv_acc.add(&eps_t)?.rsqrt()?;
        let bn_scale = bw_acc.mul(&bn_var_rsqrt)?.unsqueeze(1)?;

        let fused_w = cast_dtype(&w_acc.mul(&bn_scale)?, lin_w_dtype)?;
        let fused_b = cast_dtype(
            &lb_acc
                .sub(&rm_acc)?
                .mul(&bn_var_rsqrt)?
                .mul(&bw_acc)?
                .add(&bb_acc)?,
            lin_b_dtype,
        )?;
        Ok((
            fused_w.with_requires_grad(w_req),
            fused_b.with_requires_grad(b_req),
        ))
    })
}

/// Materializes a weight-normalized parameter pair `(weight_g, weight_v)` into a single weight
/// tensor `w = g * v / ||v||` along `dim`, matching `torch.nn.utils.remove_weight_norm`.
pub fn remove_weight_norm_tensor(
    weight_g: &Tensor,
    weight_v: &Tensor,
    dim: isize,
) -> FireResult<Tensor> {
    const OP: &str = "remove_weight_norm_tensor";
    ensure_float(OP, "weight_g", weight_g)?;
    ensure_float(OP, "weight_v", weight_v)?;
    if weight_g.device() != weight_v.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{OP}: weight_g on {} differs from weight_v on {}",
            weight_g.device(),
            weight_v.device()
        )));
    }
    if weight_g.dtype() != weight_v.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{OP}: weight_g dtype {} differs from weight_v dtype {}",
            weight_g.dtype(),
            weight_v.dtype()
        )));
    }
    let rank = weight_v.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "remove_weight_norm_tensor: weight_v must have rank >= 1".into(),
        ));
    }

    let keep_dim = weight_v.shape().resolve_dim(dim)?;
    let mut expected_g = vec![1usize; rank];
    expected_g[keep_dim] = weight_v.dims()[keep_dim];
    let g_aligned = if weight_g.dims() == expected_g.as_slice() {
        weight_g.detach()
    } else if weight_g.rank() == 1 && weight_g.dims()[0] == weight_v.dims()[keep_dim] {
        weight_g.detach().reshape(&expected_g)?
    } else {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: weight_g expected shape {expected_g:?} or [{}], got {}",
            weight_v.dims()[keep_dim],
            weight_g.shape()
        )));
    };

    let req = weight_g.requires_grad() || weight_v.requires_grad();
    no_grad(|| -> FireResult<Tensor> {
        let v_det = weight_v.detach();
        if v_det.numel() == 0 {
            return Ok(v_det.clone_tensor()?.with_requires_grad(req));
        }
        let norm = if rank == 1 {
            v_det.abs()?
        } else {
            let reduce_dims: Vec<isize> = (0..rank)
                .filter(|&d| d != keep_dim)
                .map(|d| d as isize)
                .collect();
            v_det.vector_norm(2.0, &reduce_dims, true)?
        };
        let eff = v_det.mul(&g_aligned.div(&norm)?)?.clone_tensor()?;
        Ok(eff.with_requires_grad(req))
    })
}

/// Removes weight normalization from a [`WeightNormLinear`] wrapper, returning a plain [`Linear`]
/// with the materialized effective weight and bias, matching `torch.nn.utils.remove_weight_norm`.
pub fn remove_weight_norm(module: &WeightNormLinear) -> FireResult<Linear> {
    module.remove_weight_norm()
}

/// Materializes a spectral-normalized weight tensor `w / sigma` where `sigma = u^T W v`
/// (guarding `|sigma| < eps` against division by zero), matching
/// `torch.nn.utils.remove_spectral_norm`.
pub fn remove_spectral_norm_tensor(
    weight: &Tensor,
    u: &Tensor,
    v: &Tensor,
    eps: f64,
) -> FireResult<Tensor> {
    const OP: &str = "remove_spectral_norm_tensor";
    ensure_float(OP, "weight", weight)?;
    ensure_float(OP, "u", u)?;
    ensure_float(OP, "v", v)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{OP}: eps must be finite and >= 0, got {eps}"
        )));
    }
    if weight.device() != u.device() || weight.device() != v.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{OP}: device mismatch weight={}, u={}, v={}",
            weight.device(),
            u.device(),
            v.device()
        )));
    }
    if weight.dtype() != u.dtype() || weight.dtype() != v.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{OP}: dtype mismatch weight={}, u={}, v={}",
            weight.dtype(),
            u.dtype(),
            v.dtype()
        )));
    }
    if weight.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: weight must have rank >= 2, got {}",
            weight.shape()
        )));
    }
    if u.rank() != 1 || v.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: u and v must be 1D, got u={} and v={}",
            u.shape(),
            v.shape()
        )));
    }

    let rows = weight.dims()[0];
    let cols = weight.dims()[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{OP}: weight column product overflow for shape {}",
                weight.shape()
            ))
        })?;
    if u.dims()[0] != rows {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: u expected [{rows}], got {}",
            u.shape()
        )));
    }
    if v.dims()[0] != cols {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: v expected [{cols}], got {}",
            v.shape()
        )));
    }

    let req = weight.requires_grad();
    no_grad(|| -> FireResult<Tensor> {
        let w_det = weight.detach();
        if w_det.numel() == 0 {
            return Ok(w_det.clone_tensor()?.with_requires_grad(req));
        }
        let w_mat = w_det.reshape(&[rows, cols])?;
        let w_v = w_mat.matmul(&v.detach())?;
        let sigma = u.detach().mul(&w_v)?.sum_dims(&[], false)?;
        let denom = if eps > 0.0 {
            let eps_t = Tensor::full_with_dtype(&[], eps, sigma.dtype(), sigma.device())?;
            let too_small = sigma.abs()?.lt_scalar(eps)?;
            Tensor::where_cond(&too_small, &eps_t, &sigma)?
        } else {
            sigma
        };
        let eff = w_det.div(&denom)?.clone_tensor()?;
        Ok(eff.with_requires_grad(req))
    })
}

/// Removes spectral normalization from a [`SpectralNormLinear`] wrapper, returning a plain
/// [`Linear`] with the materialized normalized weight `weight_orig / (u^T W v)` and bias,
/// matching `torch.nn.utils.remove_spectral_norm`.
pub fn remove_spectral_norm(module: &SpectralNormLinear) -> FireResult<Linear> {
    let w = remove_spectral_norm_tensor(
        &module.weight_orig,
        &module.u,
        &module.v,
        f64::from(module.eps),
    )?;
    let b = no_grad(|| -> FireResult<Option<Tensor>> {
        match &module.bias {
            Some(bt) => Ok(Some(
                bt.clone_tensor()?.with_requires_grad(bt.requires_grad()),
            )),
            None => Ok(None),
        }
    })?;
    Linear::from_tensors(w, b)
}

/// Constructs a module without executing random parameter initialization by passing
/// [`Device::Meta`] to `builder` under [`no_grad`], matching `torch.nn.utils.skip_init`.
///
/// The returned module holds zero-byte `Device::Meta` parameter/buffer shells with exact shapes,
/// dtypes, and `requires_grad` flags.
pub fn skip_init<M, F>(builder: F) -> FireResult<M>
where
    F: FnOnce(Device) -> FireResult<M>,
{
    no_grad(|| builder(Device::Meta))
}
