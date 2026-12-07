//! Neural network parameter utilities (`parameters_to_vector`, `vector_to_parameters`),
//! Conv/Linear-BatchNorm weight fusion (`fuse_conv_bn_weights`, `fuse_linear_bn_weights`),
//! weight/spectral norm removal, `skip_init`, and thread-safe lazy modules
//! (`LazyConvTranspose1d/2d/3d`, `LazyInstanceNorm1d/2d/3d`) matching PyTorch 2.14.1.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::{load_state_dict_into, LoadStateDictReport, Module};
use crate::spatial_layers::{
    ConvTranspose1d, ConvTranspose2d, ConvTranspose3d, InstanceNorm1d, InstanceNorm2d,
    SpectralNormLinear, WeightNormLinear,
};
use crate::vision_metric_layers::InstanceNorm3d;

// ============================================================================
// Internal Shared Helpers
// ============================================================================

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

fn missing_unexpected_report(
    expected: &[&str],
    state: &BTreeMap<String, Tensor>,
    strict: bool,
    layer_name: &str,
) -> FireResult<LoadStateDictReport> {
    let missing_keys: Vec<String> = expected
        .iter()
        .filter(|&&k| !state.contains_key(k))
        .map(|&k| k.to_string())
        .collect();
    let unexpected_keys: Vec<String> = state
        .keys()
        .filter(|k| !expected.contains(&k.as_str()))
        .cloned()
        .collect();
    if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
        return Err(FireError::InvalidArgument(format!(
            "{layer_name}::load_state_dict(strict=true) failed: missing_keys={missing_keys:?}, unexpected_keys={unexpected_keys:?}"
        )));
    }
    Ok(LoadStateDictReport {
        missing_keys,
        unexpected_keys,
    })
}

fn load_uninitialized_conv_transpose_without_weight(
    layer_name: &str,
    out_channels: usize,
    has_bias: bool,
    device: Device,
    state: &BTreeMap<String, Tensor>,
    strict: bool,
) -> FireResult<LoadStateDictReport> {
    let expected: &[&str] = if has_bias {
        &["weight", "bias"]
    } else {
        &["weight"]
    };
    let report = missing_unexpected_report(expected, state, strict, layer_name)?;
    if has_bias {
        if let Some(b) = state.get("bias") {
            if b.rank() != 1 || b.dims()[0] != out_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "{layer_name}::load_state_dict: shape mismatch for key 'bias': expected [{out_channels}], got {}",
                    b.shape()
                )));
            }
            if b.device() == Device::Meta && device != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "{layer_name}::load_state_dict: cannot copy Meta tensor for key 'bias' into materialized {device} tensor"
                )));
            }
            return Err(FireError::InvalidArgument(format!(
                "{layer_name}::load_state_dict: cannot load 'bias' into an uninitialized module without 'weight'"
            )));
        }
    }
    Ok(report)
}

fn infer_instance_norm_features(
    layer_name: &str,
    affine: bool,
    track_running_stats: bool,
    state: &BTreeMap<String, Tensor>,
) -> FireResult<Option<usize>> {
    let mut keys: Vec<&str> = Vec::with_capacity(4);
    if affine {
        keys.push("weight");
        keys.push("bias");
    }
    if track_running_stats {
        keys.push("running_mean");
        keys.push("running_var");
    }
    for key in keys {
        if let Some(t) = state.get(key) {
            if t.rank() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "{layer_name}::load_state_dict: expected 1D tensor for '{key}', got {}",
                    t.shape()
                )));
            }
            return Ok(Some(t.dims()[0]));
        }
    }
    Ok(None)
}

fn expected_instance_norm_keys(affine: bool, track_running_stats: bool) -> Vec<&'static str> {
    let mut keys = Vec::with_capacity(4);
    if affine {
        keys.push("weight");
        keys.push("bias");
    }
    if track_running_stats {
        keys.push("running_mean");
        keys.push("running_var");
    }
    keys
}

// ============================================================================
// PART 1: Parameter Vector Conversion (`torch.nn.utils.{parameters_to_vector,vector_to_parameters}`)
// ============================================================================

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

// ============================================================================
// PART 2: Conv / Linear + BatchNorm Weight Fusion (`torch.nn.utils.fusion`)
// ============================================================================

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

// ============================================================================
// PART 3: WeightNorm / SpectralNorm Removal & `skip_init`
// ============================================================================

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

// ============================================================================
// PART 4: Lazy Transposed Convolutions (`LazyConvTranspose1d/2d/3d`)
// ============================================================================

/// 1D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose1d`.
pub struct LazyConvTranspose1d {
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub groups: usize,
    pub bias: bool,
    pub dilation: usize,
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose1d>>,
}

impl LazyConvTranspose1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        bias: bool,
        dilation: usize,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0 || kernel_size == 0 || stride == 0 || groups == 0 || dilation == 0 {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose1d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose1d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        if output_padding >= stride && output_padding >= dilation {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose1d output_padding ({output_padding}) must be < stride ({stride}) or dilation ({dilation})"
            )));
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose1d> {
        let mut conv = ConvTranspose1d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose1d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose1d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose1d expects 3D [N, C_in, L] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose1d::named_parameters)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyConvTranspose1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose1d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose1d::named_parameters(self)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose1d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose1d::load_state_dict: expected 3D 'weight' [C_in, C_out/g, K], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 2D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose2d`.
pub struct LazyConvTranspose2d {
    pub out_channels: usize,
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_padding: [usize; 2],
    pub groups: usize,
    pub bias: bool,
    pub dilation: [usize; 2],
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose2d>>,
}

impl LazyConvTranspose2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        groups: usize,
        bias: bool,
        dilation: [usize; 2],
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose2d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose2d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..2 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "LazyConvTranspose2d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose2d> {
        let mut conv = ConvTranspose2d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose2d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose2d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose2d expects 4D [N, C_in, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose2d::named_parameters)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyConvTranspose2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose2d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose2d::named_parameters(self)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose2d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose2d::load_state_dict: expected 4D 'weight' [C_in, C_out/g, KH, KW], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 3D transposed convolution layer whose `in_channels` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyConvTranspose3d`.
pub struct LazyConvTranspose3d {
    pub out_channels: usize,
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
    pub groups: usize,
    pub bias: bool,
    pub dilation: [usize; 3],
    seed: u64,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<ConvTranspose3d>>,
}

impl LazyConvTranspose3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        groups: usize,
        bias: bool,
        dilation: [usize; 3],
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if out_channels == 0
            || kernel_size.contains(&0)
            || stride.contains(&0)
            || groups == 0
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "LazyConvTranspose3d out_channels, kernel_size, stride, groups, dilation must be > 0"
                    .into(),
            ));
        }
        if !out_channels.is_multiple_of(groups) {
            return Err(FireError::InvalidArgument(format!(
                "LazyConvTranspose3d out_channels ({out_channels}) must be divisible by groups ({groups})"
            )));
        }
        for i in 0..3 {
            if output_padding[i] >= stride[i] && output_padding[i] >= dilation[i] {
                return Err(FireError::InvalidArgument(format!(
                    "LazyConvTranspose3d output_padding[{i}]={} must be < stride ({}) or dilation ({})",
                    output_padding[i], stride[i], dilation[i]
                )));
            }
        }
        Ok(Self {
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            groups,
            bias,
            dilation,
            seed,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, in_channels: usize) -> FireResult<ConvTranspose3d> {
        let mut conv = ConvTranspose3d::new(
            in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.bias,
            self.dilation,
            self.seed,
            self.device,
        )?;
        Module::train(&mut conv, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut conv, None, Some(self.dtype))?;
        }
        Ok(conv)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn in_channels(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|c| c.weight.dims()[0])
    }

    /// Explicitly materializes the inner [`ConvTranspose3d`] for `in_channels`.
    pub fn materialize(&self, in_channels: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            let cur = existing.weight.dims()[0];
            if cur != in_channels {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyConvTranspose3d already materialized with in_channels={cur}, cannot re-materialize with {in_channels}"
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(in_channels)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose3d expects 5D [N, C_in, D, H, W] input, got {}",
                x.shape()
            )));
        }
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(x.dims()[1])?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyConvTranspose3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, ConvTranspose3d::named_parameters)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyConvTranspose3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            out_channels: self.out_channels,
            kernel_size: self.kernel_size,
            stride: self.stride,
            padding: self.padding,
            output_padding: self.output_padding,
            groups: self.groups,
            bias: self.bias,
            dilation: self.dilation,
            seed: self.seed,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyConvTranspose3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (in_channels, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|c| c.weight.dims()[0]), guard.is_some())
        };
        f.debug_struct("LazyConvTranspose3d")
            .field("in_channels", &in_channels)
            .field("out_channels", &self.out_channels)
            .field("kernel_size", &self.kernel_size)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyConvTranspose3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyConvTranspose3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyConvTranspose3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyConvTranspose3d::named_parameters(self)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(w) = state.get("weight") else {
            return load_uninitialized_conv_transpose_without_weight(
                "LazyConvTranspose3d",
                self.out_channels,
                self.bias,
                self.device,
                state,
                strict,
            );
        };
        if w.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "LazyConvTranspose3d::load_state_dict: expected 5D 'weight' [C_in, C_out/g, KD, KH, KW], got {}",
                w.shape()
            )));
        }
        let candidate = self.build_inner(w.dims()[0])?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::train(conv, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut conv) = *guard {
            Module::to_device_dtype(conv, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

// ============================================================================
// PART 5: Lazy Instance Normalization (`LazyInstanceNorm1d/2d/3d`)
// ============================================================================

/// 1D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm1d`.
pub struct LazyInstanceNorm1d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm1d>>,
}

impl LazyInstanceNorm1d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm1d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm1d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm1d> {
        let mut norm = InstanceNorm1d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm1d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm1d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            2 => x.dims()[0],
            3 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm1d expects 2D [C, L] or 3D [N, C, L] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm1d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm1d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm1d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm1d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm1d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm1d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm1d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm1d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm1d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm1d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 2D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm2d`.
pub struct LazyInstanceNorm2d {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm2d>>,
}

impl LazyInstanceNorm2d {
    pub fn new(
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm2d> {
        let mut norm = InstanceNorm2d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm2d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm2d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            3 => x.dims()[0],
            4 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm2d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm2d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm2d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm2d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm2d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm2d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm2d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm2d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm2d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

/// 3D Instance Normalization layer whose `num_features` is inferred lazily on the first `forward`
/// or `load_state_dict`, matching `torch.nn.LazyInstanceNorm3d`.
pub struct LazyInstanceNorm3d {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    device: Device,
    dtype: DType,
    training: bool,
    inner: Mutex<Option<InstanceNorm3d>>,
}

impl LazyInstanceNorm3d {
    pub fn new(
        eps: f64,
        momentum: f64,
        affine: bool,
        track_running_stats: bool,
        device: Device,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm3d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "LazyInstanceNorm3d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        Ok(Self {
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype: DType::F32,
            training: true,
            inner: Mutex::new(None),
        })
    }

    fn build_inner(&self, num_features: usize) -> FireResult<InstanceNorm3d> {
        let mut norm = InstanceNorm3d::new(
            num_features,
            self.eps,
            self.momentum,
            self.affine,
            self.track_running_stats,
            self.device,
        )?;
        Module::train(&mut norm, self.training);
        if self.dtype != DType::F32 {
            Module::to_device_dtype(&mut norm, None, Some(self.dtype))?;
        }
        Ok(norm)
    }

    pub fn is_initialized(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn num_features(&self) -> Option<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|n| n.num_features)
    }

    /// Explicitly materializes the inner [`InstanceNorm3d`] for `num_features`.
    pub fn materialize(&self, num_features: usize) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref existing) = *guard {
            if existing.num_features != num_features {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm3d already materialized with num_features={}, cannot re-materialize with {num_features}",
                    existing.num_features
                )));
            }
            return Ok(());
        }
        *guard = Some(self.build_inner(num_features)?);
        Ok(())
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let channels = match x.rank() {
            4 => x.dims()[0],
            5 => x.dims()[1],
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "LazyInstanceNorm3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
                    x.shape()
                )));
            }
        };
        let layer = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_inner(channels)?);
            }
            guard.as_ref().cloned().ok_or_else(|| {
                FireError::BackendError("LazyInstanceNorm3d initialization failed".into())
            })?
        };
        layer.forward(x)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::parameters)
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::named_parameters)
    }

    pub fn buffers(&self) -> Vec<Tensor> {
        self.named_buffers().into_iter().map(|(_, t)| t).collect()
    }

    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Vec::new, InstanceNorm3d::named_buffers)
    }

    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        Module::state_dict(self)
    }

    pub fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        Module::load_state_dict(self, state, strict)
    }

    pub fn to_device(&mut self, device: Device) -> FireResult<()> {
        Module::to_device_dtype(self, Some(device), None)
    }
}

impl Clone for LazyInstanceNorm3d {
    fn clone(&self) -> Self {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            eps: self.eps,
            momentum: self.momentum,
            affine: self.affine,
            track_running_stats: self.track_running_stats,
            device: self.device,
            dtype: self.dtype,
            training: self.training,
            inner: Mutex::new(inner),
        }
    }
}

impl fmt::Debug for LazyInstanceNorm3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (num_features, initialized) = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.as_ref().map(|n| n.num_features), guard.is_some())
        };
        f.debug_struct("LazyInstanceNorm3d")
            .field("num_features", &num_features)
            .field("eps", &self.eps)
            .field("momentum", &self.momentum)
            .field("initialized", &initialized)
            .finish()
    }
}

impl Module for LazyInstanceNorm3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LazyInstanceNorm3d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LazyInstanceNorm3d::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm3d::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        LazyInstanceNorm3d::named_buffers(self)
    }

    fn state_dict(&self) -> BTreeMap<String, Tensor> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(BTreeMap::new, Module::state_dict)
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref inner) = *guard {
            return load_state_dict_into(&Module::state_dict(inner), state, strict);
        }
        let Some(num_features) = infer_instance_norm_features(
            "LazyInstanceNorm3d",
            self.affine,
            self.track_running_stats,
            state,
        )?
        else {
            let expected = expected_instance_norm_keys(self.affine, self.track_running_stats);
            return missing_unexpected_report(&expected, state, strict, "LazyInstanceNorm3d");
        };
        let candidate = self.build_inner(num_features)?;
        let report = load_state_dict_into(&Module::state_dict(&candidate), state, strict)?;
        *guard = Some(candidate);
        Ok(report)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::train(norm, mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut norm) = *guard {
            Module::to_device_dtype(norm, device, dtype)?;
        }
        if let Some(d) = device {
            self.device = d;
        }
        if let Some(dt) = dtype {
            self.dtype = dt;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use fire_backend::StorageBuffer;
    use fire_tensor::{Storage, Tensor};
    use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

    use super::*;
    use crate::conv_norm::{BatchNorm2d, Conv2d};
    use crate::spatial_layers::{spectral_norm, weight_norm, BatchNorm1d};

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "idx {i}: actual={a}, expected={e}, tol={tol}"
            );
        }
    }

    #[test]
    fn parameters_vector_roundtrip_and_validation() -> FireResult<()> {
        let p0 =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let p1 = Tensor::from_f32(&[-1.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let v = parameters_to_vector(&[p0.clone(), p1.clone()])?;
        assert_eq!(v.dims(), &[6]);
        assert_close_f32(&v.to_f32_vec()?, &[1.0, 2.0, 3.0, 4.0, -1.5, 2.5], 1e-6);

        let updated = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[6], Device::Cpu)?;
        vector_to_parameters(&updated, &[p0.clone(), p1.clone()])?;
        assert_close_f32(&p0.to_f32_vec()?, &[10.0, 20.0, 30.0, 40.0], 1e-6);
        assert_close_f32(&p1.to_f32_vec()?, &[50.0, 60.0], 1e-6);

        assert!(matches!(
            parameters_to_vector(&[]),
            Err(FireError::InvalidArgument(_))
        ));
        let wrong_len = Tensor::zeros(&[5], DType::F32, Device::Cpu)?;
        assert!(matches!(
            vector_to_parameters(&wrong_len, &[p0, p1]),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn fuse_conv_bn_and_linear_bn_match_eval_composition() -> FireResult<()> {
        // Conv2d + BatchNorm2d eval parity
        let conv = Conv2d::new(
            3,
            4,
            [3, 3],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            true,
            11,
            Device::Cpu,
        )?;
        let mut bn = BatchNorm2d::new(4, 1e-5, 0.1, Device::Cpu)?;
        no_grad(|| -> FireResult<()> {
            bn.running_mean.copy_(&Tensor::from_f32(
                &[0.2, -0.3, 0.5, -0.1],
                &[4],
                Device::Cpu,
            )?)?;
            bn.running_var
                .copy_(&Tensor::from_f32(&[0.8, 1.5, 0.4, 2.0], &[4], Device::Cpu)?)?;
            bn.weight.copy_(&Tensor::from_f32(
                &[1.2, 0.7, -0.5, 1.8],
                &[4],
                Device::Cpu,
            )?)?;
            bn.bias.copy_(&Tensor::from_f32(
                &[0.1, -0.2, 0.3, -0.4],
                &[4],
                Device::Cpu,
            )?)?;
            Ok(())
        })?;
        bn.eval();

        let (fw, fb) = fuse_conv_bn_weights(
            &conv.weight,
            conv.bias.as_ref(),
            &bn.running_mean,
            &bn.running_var,
            f64::from(bn.eps),
            Some(&bn.weight),
            Some(&bn.bias),
            false,
        )?;
        let fused = Conv2d::from_weights(fw, Some(fb), [1, 1], [1, 1], [1, 1], 1)?;

        let x = Tensor::deterministic_sin(&[2, 3, 5, 5], 19.0, 0.9, Device::Cpu)?;
        let y_ref = bn.forward(&conv.forward(&x)?)?;
        let y_fused = fused.forward(&x)?;
        assert_close_f32(&y_fused.to_f32_vec()?, &y_ref.to_f32_vec()?, 1e-4);

        // ConvTranspose2d + BatchNorm2d eval parity (transpose = true)
        let ct = ConvTranspose2d::new(
            3,
            4,
            [3, 3],
            [1, 1],
            [0, 0],
            [0, 0],
            1,
            true,
            [1, 1],
            23,
            Device::Cpu,
        )?;
        let (ct_fw, ct_fb) = fuse_conv_bn_weights(
            &ct.weight,
            ct.bias.as_ref(),
            &bn.running_mean,
            &bn.running_var,
            f64::from(bn.eps),
            Some(&bn.weight),
            Some(&bn.bias),
            true,
        )?;
        let ct_fused =
            ConvTranspose2d::from_weights(ct_fw, Some(ct_fb), [1, 1], [0, 0], [0, 0], 1, [1, 1])?;
        let y_ct_ref = bn.forward(&ct.forward(&x)?)?;
        let y_ct_fused = ct_fused.forward(&x)?;
        assert_close_f32(&y_ct_fused.to_f32_vec()?, &y_ct_ref.to_f32_vec()?, 1e-4);

        // Linear + BatchNorm1d eval parity
        let lin = Linear::new(5, 4, true, 31, Device::Cpu)?;
        let mut bn1 = BatchNorm1d::new(4, 1e-5, 0.1, true, true, Device::Cpu)?;
        no_grad(|| -> FireResult<()> {
            if let Some(ref rm) = bn1.running_mean {
                rm.copy_(&bn.running_mean)?;
            }
            if let Some(ref rv) = bn1.running_var {
                rv.copy_(&bn.running_var)?;
            }
            if let Some(ref w) = bn1.weight {
                w.copy_(&bn.weight)?;
            }
            if let Some(ref b) = bn1.bias {
                b.copy_(&bn.bias)?;
            }
            Ok(())
        })?;
        bn1.eval();

        let (l_fw, l_fb) = fuse_linear_bn_weights(
            lin.weight(),
            lin.bias(),
            &bn.running_mean,
            &bn.running_var,
            f64::from(bn1.eps),
            Some(&bn.weight),
            Some(&bn.bias),
        )?;
        let lin_fused = Linear::from_tensors(l_fw, Some(l_fb))?;
        let x1 = Tensor::deterministic_sin(&[3, 5], 41.0, 0.7, Device::Cpu)?;
        let y1_ref = bn1.forward(&lin.forward(&x1)?)?;
        let y1_fused = lin_fused.forward(&x1)?;
        assert_close_f32(&y1_fused.to_f32_vec()?, &y1_ref.to_f32_vec()?, 1e-4);

        // Shape mismatch validation
        let bad_rm = Tensor::zeros(&[5], DType::F32, Device::Cpu)?;
        assert!(matches!(
            fuse_conv_bn_weights(
                &conv.weight,
                None,
                &bad_rm,
                &bn.running_var,
                1e-5,
                None,
                None,
                false
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn remove_weight_and_spectral_norm_and_skip_init() -> FireResult<()> {
        let lin = Linear::new(6, 4, true, 7, Device::Cpu)?;
        let x = Tensor::deterministic_sin(&[2, 6], 13.0, 0.8, Device::Cpu)?;

        let wn = weight_norm(&lin, 0)?;
        let wn_w = remove_weight_norm_tensor(&wn.weight_g, &wn.weight_v, 0)?;
        assert_close_f32(
            &wn_w.to_f32_vec()?,
            &wn.effective_weight()?.to_f32_vec()?,
            1e-5,
        );
        let lin_from_wn = remove_weight_norm(&wn)?;
        assert_close_f32(
            &lin_from_wn.forward(&x)?.to_f32_vec()?,
            &wn.forward(&x)?.to_f32_vec()?,
            1e-5,
        );

        let mut sn = spectral_norm(&lin, 2, 1e-12)?;
        sn.eval();
        let sn_w = remove_spectral_norm_tensor(&sn.weight_orig, &sn.u, &sn.v, 1e-12)?;
        assert_close_f32(
            &sn_w.to_f32_vec()?,
            &sn.effective_weight()?.to_f32_vec()?,
            1e-5,
        );
        let lin_from_sn = remove_spectral_norm(&sn)?;
        assert_close_f32(
            &lin_from_sn.forward(&x)?.to_f32_vec()?,
            &sn.forward(&x)?.to_f32_vec()?,
            1e-5,
        );

        let meta_lin = skip_init(|dev| Linear::new(128, 64, true, 0, dev))?;
        assert_eq!(meta_lin.weight().device(), Device::Meta);
        assert_eq!(meta_lin.weight().dims(), &[64, 128]);
        assert!(meta_lin.weight().requires_grad());
        Ok(())
    }

    #[test]
    fn lazy_conv_transpose_and_instance_norm_forward_and_state_dict() -> FireResult<()> {
        // LazyConvTranspose1d forward materialization + load_state_dict auto-materialization
        let lct1 = LazyConvTranspose1d::new(4, 3, 2, 1, 1, 1, true, 1, 5, Device::Cpu)?;
        assert!(!lct1.is_initialized());
        assert_eq!(lct1.in_channels(), None);
        let x1 = Tensor::deterministic_sin(&[2, 3, 6], 1.0, 0.5, Device::Cpu)?;
        let y1 = lct1.forward(&x1)?;
        assert!(lct1.is_initialized());
        assert_eq!(lct1.in_channels(), Some(3));
        assert_eq!(y1.dims(), &[2, 4, 12]);

        let mut lct1_loaded = LazyConvTranspose1d::new(4, 3, 2, 1, 1, 1, true, 1, 99, Device::Cpu)?;
        assert!(!lct1_loaded.is_initialized());
        lct1_loaded.load_state_dict(&lct1.state_dict(), true)?;
        assert!(lct1_loaded.is_initialized());
        assert_eq!(lct1_loaded.in_channels(), Some(3));
        assert_close_f32(
            &lct1_loaded.forward(&x1)?.to_f32_vec()?,
            &y1.to_f32_vec()?,
            1e-6,
        );

        // LazyConvTranspose2d explicit materialize + forward
        let lct2 = LazyConvTranspose2d::new(
            4,
            [3, 3],
            [2, 2],
            [1, 1],
            [1, 1],
            1,
            true,
            [1, 1],
            6,
            Device::Cpu,
        )?;
        lct2.materialize(3)?;
        assert_eq!(lct2.in_channels(), Some(3));
        let x2 = Tensor::deterministic_sin(&[1, 3, 4, 4], 2.0, 0.5, Device::Cpu)?;
        assert_eq!(lct2.forward(&x2)?.dims(), &[1, 4, 8, 8]);

        // LazyConvTranspose3d forward materialization
        let lct3 = LazyConvTranspose3d::new(
            2,
            [2, 2, 2],
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
            1,
            false,
            [1, 1, 1],
            7,
            Device::Cpu,
        )?;
        let x3 = Tensor::deterministic_sin(&[1, 3, 2, 2, 2], 3.0, 0.5, Device::Cpu)?;
        assert_eq!(lct3.forward(&x3)?.dims(), &[1, 2, 3, 3, 3]);
        assert_eq!(lct3.in_channels(), Some(3));

        // LazyInstanceNorm1d / 2d / 3d forward & load_state_dict auto-materialization
        let lin1 = LazyInstanceNorm1d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        let y_in1 = lin1.forward(&x1)?;
        assert_eq!(lin1.num_features(), Some(3));
        assert_eq!(y_in1.dims(), &[2, 3, 6]);

        let mut lin1_loaded = LazyInstanceNorm1d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        lin1_loaded.load_state_dict(&lin1.state_dict(), true)?;
        assert!(lin1_loaded.is_initialized());
        assert_eq!(lin1_loaded.num_features(), Some(3));

        let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        assert_eq!(lin2.forward(&x2)?.dims(), &[1, 3, 4, 4]);
        assert_eq!(lin2.num_features(), Some(3));

        let lin3 = LazyInstanceNorm3d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        assert_eq!(lin3.forward(&x3)?.dims(), &[1, 3, 2, 2, 2]);
        assert_eq!(lin3.num_features(), Some(3));
        assert_eq!(lin3.named_buffers().len(), 2);

        let mut lin3_loaded = LazyInstanceNorm3d::new(1e-5, 0.1, true, true, Device::Cpu)?;
        assert!(Module::state_dict(&lin3_loaded).is_empty());
        lin3_loaded.load_state_dict(&lin3.state_dict(), true)?;
        assert!(lin3_loaded.is_initialized());
        assert_eq!(lin3_loaded.num_features(), Some(3));
        let sd1 = Module::state_dict(&lin1_loaded);
        assert_eq!(sd1.len(), 4);
        assert!(sd1.contains_key("weight"));
        assert!(sd1.contains_key("bias"));
        assert!(sd1.contains_key("running_mean"));
        assert!(sd1.contains_key("running_var"));
        assert_eq!(Module::state_dict(&lin2).len(), 2);
        assert_eq!(Module::state_dict(&lin3_loaded).len(), 4);
        Ok(())
    }

    #[test]
    fn lazy_conv_transpose_rejects_bias_without_weight_under_strict_false() -> FireResult<()> {
        let mut lct1 = LazyConvTranspose1d::new(4, 3, 1, 0, 0, 1, true, 1, 1, Device::Cpu)?;
        let mut lct2 = LazyConvTranspose2d::new(
            4,
            [3, 3],
            [1, 1],
            [0, 0],
            [0, 0],
            1,
            true,
            [1, 1],
            2,
            Device::Cpu,
        )?;
        let mut lct3 = LazyConvTranspose3d::new(
            4,
            [2, 2, 2],
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
            1,
            true,
            [1, 1, 1],
            3,
            Device::Cpu,
        )?;

        let valid_bias_state = BTreeMap::from([(
            "bias".to_string(),
            Tensor::ones(&[4], DType::F32, Device::Cpu)?,
        )]);
        let bad_len_bias_state = BTreeMap::from([(
            "bias".to_string(),
            Tensor::ones(&[5], DType::F32, Device::Cpu)?,
        )]);
        let bad_rank_bias_state = BTreeMap::from([(
            "bias".to_string(),
            Tensor::ones(&[1, 4], DType::F32, Device::Cpu)?,
        )]);
        let meta_bias_state = BTreeMap::from([(
            "bias".to_string(),
            Tensor::zeros(&[4], DType::F32, Device::Meta)?,
        )]);
        let empty_state = BTreeMap::new();

        for (name, layer) in [
            ("LazyConvTranspose1d", &mut lct1 as &mut dyn Module),
            ("LazyConvTranspose2d", &mut lct2 as &mut dyn Module),
            ("LazyConvTranspose3d", &mut lct3 as &mut dyn Module),
        ] {
            match layer.load_state_dict(&valid_bias_state, false) {
                Err(FireError::InvalidArgument(msg)) => {
                    assert!(
                        msg.contains(&format!(
                            "{name}::load_state_dict: cannot load 'bias' into an uninitialized module without 'weight'"
                        )),
                        "unexpected error message: {msg}"
                    );
                }
                other => panic!("{name}: expected InvalidArgument, got {other:?}"),
            }
            assert!(matches!(
                layer.load_state_dict(&bad_len_bias_state, false),
                Err(FireError::ShapeMismatch(_))
            ));
            assert!(matches!(
                layer.load_state_dict(&bad_rank_bias_state, false),
                Err(FireError::ShapeMismatch(_))
            ));
            assert!(matches!(
                layer.load_state_dict(&meta_bias_state, false),
                Err(FireError::InvalidArgument(_))
            ));
            let report = layer.load_state_dict(&empty_state, false)?;
            assert_eq!(report.missing_keys, vec!["weight", "bias"]);
            assert!(report.unexpected_keys.is_empty());
        }

        assert!(!lct1.is_initialized());
        assert!(!lct2.is_initialized());
        assert!(!lct3.is_initialized());
        Ok(())
    }

    #[test]
    fn vector_to_parameters_rejects_read_only_and_handles_aliasing() -> FireResult<()> {
        // Aliased storage: copying reversed slices from vec sharing storage with params must not clobber source.
        let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
        let p_hi = base.narrow(0, 2, 2)?;
        let p_lo = base.narrow(0, 0, 2)?;
        vector_to_parameters(&base, &[p_hi.clone(), p_lo.clone()])?;
        assert_close_f32(&p_hi.to_f32_vec()?, &[1.0, 2.0], 1e-6);
        assert_close_f32(&p_lo.to_f32_vec()?, &[3.0, 4.0], 1e-6);

        // Read-only parameter rejected upfront without mutating earlier writable parameters.
        let writable = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu)?;
        let mut ro_bytes = Vec::with_capacity(8);
        for v in [1.0f32, 2.0] {
            ro_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ro_storage =
            Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &ro_bytes)?);
        let readonly = Tensor::from_storage_with_meta(
            ro_storage,
            Shape::new(&[2]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );
        let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?;
        assert!(matches!(
            vector_to_parameters(&src, &[writable.clone(), readonly]),
            Err(FireError::InvalidArgument(_))
        ));
        assert_close_f32(&writable.to_f32_vec()?, &[9.0, 8.0], 1e-6);
        Ok(())
    }

    #[test]
    fn fuse_weights_grad_flags_and_zero_row_spectral_norm() -> FireResult<()> {
        // conv_w / lin_w requires_grad must not leak onto fused_b when biases and bn_w do not require grad.
        let conv_w = Tensor::ones(&[4, 3, 3, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let lin_w = Tensor::ones(&[4, 5], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let bn_rm = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
        let bn_rv = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
        let bn_w_no_grad = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
        let bn_w_grad = Tensor::ones(&[4], DType::F32, Device::Cpu)?.with_requires_grad(true);

        let (fw, fb) = fuse_conv_bn_weights(
            &conv_w,
            None,
            &bn_rm,
            &bn_rv,
            1e-5,
            Some(&bn_w_no_grad),
            None,
            false,
        )?;
        assert!(fw.requires_grad());
        assert!(!fb.requires_grad());

        let (l_fw, l_fb) = fuse_linear_bn_weights(
            &lin_w,
            None,
            &bn_rm,
            &bn_rv,
            1e-5,
            Some(&bn_w_no_grad),
            None,
        )?;
        assert!(l_fw.requires_grad());
        assert!(!l_fb.requires_grad());

        let (fw_bn, fb_bn) = fuse_conv_bn_weights(
            &conv_w.detach(),
            None,
            &bn_rm,
            &bn_rv,
            1e-5,
            Some(&bn_w_grad),
            None,
            false,
        )?;
        assert!(fw_bn.requires_grad());
        assert!(fb_bn.requires_grad());

        let (l_fw_bn, l_fb_bn) = fuse_linear_bn_weights(
            &lin_w.detach(),
            None,
            &bn_rm,
            &bn_rv,
            1e-5,
            Some(&bn_w_grad),
            None,
        )?;
        assert!(l_fw_bn.requires_grad());
        assert!(l_fb_bn.requires_grad());

        // Zero-row weight [0, 4] computes cols == 4 (accepting v=[4], rejecting v=[0]).
        let zero_row_w = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu)?;
        let u_zero = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        let v_four = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
        let v_zero = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        let out = remove_spectral_norm_tensor(&zero_row_w, &u_zero, &v_four, 1e-12)?;
        assert_eq!(out.dims(), &[0, 4]);
        assert!(matches!(
            remove_spectral_norm_tensor(&zero_row_w, &u_zero, &v_zero, 1e-12),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn lazy_modules_debug_snapshot_is_consistent() -> FireResult<()> {
        let lct1 = LazyConvTranspose1d::new(4, 3, 1, 0, 0, 1, true, 1, 1, Device::Cpu)?;
        let lct2 = LazyConvTranspose2d::new(
            4,
            [3, 3],
            [1, 1],
            [0, 0],
            [0, 0],
            1,
            true,
            [1, 1],
            2,
            Device::Cpu,
        )?;
        let lct3 = LazyConvTranspose3d::new(
            4,
            [2, 2, 2],
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
            1,
            true,
            [1, 1, 1],
            3,
            Device::Cpu,
        )?;
        let lin1 = LazyInstanceNorm1d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, false, Device::Cpu)?;
        let lin3 = LazyInstanceNorm3d::new(1e-5, 0.1, true, false, Device::Cpu)?;

        for dbg in [
            format!("{lct1:?}"),
            format!("{lct2:?}"),
            format!("{lct3:?}"),
        ] {
            assert!(dbg.contains("in_channels: None") && dbg.contains("initialized: false"));
        }
        for dbg in [
            format!("{lin1:?}"),
            format!("{lin2:?}"),
            format!("{lin3:?}"),
        ] {
            assert!(dbg.contains("num_features: None") && dbg.contains("initialized: false"));
        }

        lct1.materialize(3)?;
        lct2.materialize(3)?;
        lct3.materialize(3)?;
        lin1.materialize(3)?;
        lin2.materialize(3)?;
        lin3.materialize(3)?;

        for dbg in [
            format!("{lct1:?}"),
            format!("{lct2:?}"),
            format!("{lct3:?}"),
        ] {
            assert!(dbg.contains("in_channels: Some(3)") && dbg.contains("initialized: true"));
        }
        for dbg in [
            format!("{lin1:?}"),
            format!("{lin2:?}"),
            format!("{lin3:?}"),
        ] {
            assert!(dbg.contains("num_features: Some(3)") && dbg.contains("initialized: true"));
        }
        Ok(())
    }
}
