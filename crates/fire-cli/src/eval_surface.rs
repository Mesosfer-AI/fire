#![forbid(unsafe_code)]
//! Wave 12 (`surface_gpu_compile`) HTTP/CLI parity evaluator handling all 7 `surf_*` ops
//! matching `scripts/pytorch_oracle_surface_ops.py` 1-to-1:
//! - `surf_types_init_ops`
//! - `surf_math_reduce_ops`
//! - `surf_algebra_ops`
//! - `surf_inplace_ops`
//! - `surf_nn_autograd_ops`
//! - `surf_dist_tails_ops`
//! - `surf_compile_ops`

use std::collections::BTreeMap;

use fire_backend::{BinaryOp, ReduceOp};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, ValueId};
use fire_distributions::{
    AffineTransform, AnyTransform, CatTransform, ContinuousBernoulli, CorrCholeskyTransform,
    CumulativeDistributionTransform, Distribution, ExpTransform, FisherSnedecor, GeneralizedPareto,
    IndependentTransform, InverseGamma, Kumaraswamy, LKJCholesky, LogisticNormal,
    LowRankMultivariateNormal, OneHotCategoricalStraightThrough, SigmoidTransform,
    SoftmaxTransform, StackTransform, Transform,
};
use fire_func::{grad_and_value_with_graph, hessian_rev, jacrev, jvp, vjp, DualTensor};
use fire_nn::{
    fuse_conv_bn_weights, fuse_linear_bn_weights, init_ext, parameters_to_vector,
    vector_to_parameters, LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d,
    LazyInstanceNorm1d, LazyInstanceNorm2d, LazyInstanceNorm3d,
};
use fire_tensor::autograd::grad_ext;
use fire_tensor::ops::complex_fft::{complex, imag, real};
use fire_tensor::ops::spatial_ext::{conv3d, Conv3dParams};
use fire_tensor::{detect_anomaly, gradgradcheck, no_grad, GradgradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};
use serde_json::{json, Map, Value};

use super::{
    make_tensor, opt_bool, opt_f64, opt_isize, opt_some_isize, req_field, req_isize, req_str,
};

// ============================================================================
// Shared Parsing, Canonicalization & Autograd Helpers
// ============================================================================

#[inline]
fn canon_f64_raw(v: f64) -> f64 {
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    if r.abs() < 1e-6 {
        0.0
    } else {
        r
    }
}

fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    Ok(canon_f64_raw(v))
}

fn extract_f64_values(t: &Tensor) -> FireResult<Vec<f64>> {
    match t.dtype() {
        DType::F64 => t.to_f64_vec(),
        DType::I64 => Ok(t.to_i64_vec()?.into_iter().map(|v| v as f64).collect()),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(f64::from).collect()),
        DType::Bool => Ok(t
            .to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect()),
        DType::I8 | DType::U8 => t.to_dtype(DType::F64)?.to_f64_vec(),
        _ => Ok(t.to_f32_vec()?.into_iter().map(f64::from).collect()),
    }
}

fn canon_float_vec(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = extract_f64_values(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

fn canon_complex(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = real(t)?;
    let im = imag(t)?;
    Ok((canon_float_vec(&re)?, canon_float_vec(&im)?))
}

fn to_i64_values(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        _ => t.to_dtype(DType::I64)?.to_i64_vec(),
    }
}

fn scalar_f64(t: &Tensor) -> FireResult<f64> {
    let vals = extract_f64_values(t)?;
    vals.first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Expected non-empty scalar tensor".into()))
}

fn want_backward(payload: &Value) -> FireResult<bool> {
    if payload.get("backward").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "backward", false)
    } else {
        opt_bool(payload, "grad", false)
    }
}

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

fn opt_some_f64(obj: &Value, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

fn parse_nonneg_shape(val: &Value) -> FireResult<Vec<usize>> {
    let arr = val.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("Expected non-negative integer shape, got {val}"))
    })?;
    let mut dims = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Expected non-negative integer shape, got {val}"))
        })?;
        if n < 0 {
            return Err(FireError::InvalidArgument(format!(
                "Expected non-negative integer shape, got {val}"
            )));
        }
        let d = usize::try_from(n)
            .map_err(|_| FireError::InvalidArgument("Shape dim overflows usize".into()))?;
        dims.push(d);
    }
    Ok(dims)
}

fn parse_positive_shape(val: &Value) -> FireResult<Vec<usize>> {
    let dims = parse_nonneg_shape(val)?;
    if dims.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "Expected positive integer shape, got {val}"
        )));
    }
    Ok(dims)
}

fn checked_numel(shape: &[usize]) -> FireResult<usize> {
    let mut numel: usize = 1;
    for &d in shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))?;
    }
    Ok(numel)
}

fn validate_dim(dim: isize, rank: usize) -> FireResult<usize> {
    let ndim = rank as isize;
    if dim < -ndim || dim >= ndim {
        return Err(FireError::InvalidArgument(format!(
            "dim {dim} out of range for ndim={rank}"
        )));
    }
    Ok(if dim >= 0 {
        dim as usize
    } else {
        (dim + ndim) as usize
    })
}

fn validate_insertion_dim(dim: isize, rank: usize) -> FireResult<usize> {
    let ndim = rank as isize;
    if dim < -(ndim + 1) || dim > ndim {
        return Err(FireError::InvalidArgument(format!(
            "dim {dim} out of range for insertion into ndim={rank}"
        )));
    }
    Ok(if dim >= 0 {
        dim as usize
    } else {
        (dim + ndim + 1) as usize
    })
}

fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
}

fn parse_float_item(v: &Value, label: &str) -> FireResult<f64> {
    if let Some(s) = v.as_str() {
        return match s {
            "nan" | "NaN" => Ok(f64::NAN),
            "inf" | "+inf" | "Inf" => Ok(f64::INFINITY),
            "-inf" | "-Inf" => Ok(f64::NEG_INFINITY),
            _ => s.parse::<f64>().map_err(|_| {
                FireError::InvalidArgument(format!("{label}: invalid float string '{s}'"))
            }),
        };
    }
    v.as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("{label}: expected numeric element")))
}

fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let dt_str = spec.get("dtype").and_then(Value::as_str);
    if let Some(dt @ ("complex64" | "complex128" | "c64" | "c128")) = dt_str {
        let shape = parse_nonneg_shape(req_field(spec, "shape")?)?;
        let numel = checked_numel(&shape)?;
        let re_arr = req_field(spec, "real")?.as_array().ok_or_else(|| {
            FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
        })?;
        let im_arr = req_field(spec, "imag")?.as_array().ok_or_else(|| {
            FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
        })?;
        if re_arr.len() != im_arr.len() {
            return Err(FireError::InvalidArgument(
                "Complex spec requires matching real and imag lists".into(),
            ));
        }
        if re_arr.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Complex spec expected {numel} elements, got {}",
                re_arr.len()
            )));
        }
        if matches!(dt, "complex128" | "c128") {
            let mut re_vals = Vec::with_capacity(numel);
            let mut im_vals = Vec::with_capacity(numel);
            for v in re_arr {
                re_vals.push(parse_float_item(v, "real")?);
            }
            for v in im_arr {
                im_vals.push(parse_float_item(v, "imag")?);
            }
            let rt = Tensor::from_f64(&re_vals, &shape, device)?;
            let it = Tensor::from_f64(&im_vals, &shape, device)?;
            return complex(&rt, &it);
        }
        let mut re_vals = Vec::with_capacity(numel);
        let mut im_vals = Vec::with_capacity(numel);
        for v in re_arr {
            re_vals.push(parse_float_item(v, "real")? as f32);
        }
        for v in im_arr {
            im_vals.push(parse_float_item(v, "imag")? as f32);
        }
        let rt = Tensor::from_f32(&re_vals, &shape, device)?;
        let it = Tensor::from_f32(&im_vals, &shape, device)?;
        return complex(&rt, &it);
    }

    let t = make_tensor(spec, device, false)?;
    if let Some(name) = dt_str {
        let target = match name {
            "f32" => DType::F32,
            "f64" => DType::F64,
            "i32" => DType::I32,
            "i64" => DType::I64,
            "i8" => DType::I8,
            "u8" => DType::U8,
            "bool" => DType::Bool,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "Unsupported tensor dtype '{other}'"
                )))
            }
        };
        if t.dtype() != target {
            return t.to_dtype(target);
        }
    }
    Ok(t)
}

/// Builds the deterministic weight tensor `sin((i + 1) * 0.37 + 91.0 * 1.13)` matching
/// `pytorch_oracle_surface_ops.py::_weighted_loss`.
fn weighted_loss_weights(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    if out.dtype() == DType::F64 {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin());
        }
        Tensor::from_f64(&vals, out.dims(), out.device())
    } else {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin() as f32);
        }
        let wf = Tensor::from_f32(&vals, out.dims(), out.device())?;
        if wf.dtype() == out.dtype() {
            Ok(wf)
        } else {
            wf.to_dtype(out.dtype())
        }
    }
}

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = weighted_loss_weights(out)?;
    out.mul(&w)?.sum_dims(&[], false)
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let is_c128 = out.dtype() == DType::Complex128;
    let (w_re, w_im) = if is_c128 {
        let mut re_v = Vec::with_capacity(numel);
        let mut im_v = Vec::with_capacity(numel);
        for i in 0..numel {
            let phase = (i + 1) as f64 * 0.37 + 91.0 * 1.13;
            re_v.push(phase.sin());
            im_v.push(phase.cos());
        }
        (
            Tensor::from_f64(&re_v, out.dims(), out.device())?,
            Tensor::from_f64(&im_v, out.dims(), out.device())?,
        )
    } else {
        let mut re_v = Vec::with_capacity(numel);
        let mut im_v = Vec::with_capacity(numel);
        for i in 0..numel {
            let phase = (i + 1) as f64 * 0.37 + 91.0 * 1.13;
            re_v.push(phase.sin() as f32);
            im_v.push(phase.cos() as f32);
        }
        (
            Tensor::from_f32(&re_v, out.dims(), out.device())?,
            Tensor::from_f32(&im_v, out.dims(), out.device())?,
        )
    };
    real(out)?
        .mul(&w_re)?
        .add(&imag(out)?.mul(&w_im)?)?
        .sum_dims(&[], false)
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_float_vec(&g)
}

fn require_complex_grad(t: &Tensor, name: &str) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_complex(&g)
}

fn scalar_like_val(val: f64, dtype: DType, device: Device) -> FireResult<Tensor> {
    Tensor::full_with_dtype(&[], val, dtype, device)
}

// ============================================================================
// Public Dispatcher
// ============================================================================

/// Routes all 7 Wave 12 (`surface_gpu_compile`) contract operations to their canonical handlers.
pub fn dispatch_surface_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "surf_types_init_ops" => eval_surf_types_init_ops(payload, device),
        "surf_math_reduce_ops" => eval_surf_math_reduce_ops(payload, device),
        "surf_algebra_ops" => eval_surf_algebra_ops(payload, device),
        "surf_inplace_ops" => eval_surf_inplace_ops(payload, device),
        "surf_nn_autograd_ops" => eval_surf_nn_autograd_ops(payload, device),
        "surf_dist_tails_ops" => eval_surf_dist_tails_ops(payload, device),
        "surf_compile_ops" => eval_surf_compile_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown surface op: {other}"))),
    }
}

// ============================================================================
// 1. surf_types_init_ops
// ============================================================================

fn eval_surf_types_init_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "dtype_props" => {
            let name = opt_str(payload, "dtype", "")?;
            let dt = match name {
                "f32" => DType::F32,
                "f64" => DType::F64,
                "f16" => DType::F16,
                "bf16" => DType::BF16,
                "i64" => DType::I64,
                "i32" => DType::I32,
                "i8" => DType::I8,
                "u8" => DType::U8,
                "bool" => DType::Bool,
                "c64" => DType::Complex64,
                "c128" => DType::Complex128,
                "f8e4m3" => DType::F8E4M3Fn,
                "f8e5m2" => DType::F8E5M2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown canonical dtype '{other}'"
                    )));
                }
            };
            let is_signed = !matches!(dt, DType::U8 | DType::Bool);
            Ok(json!({
                "dtype": name,
                "is_floating_point": dt.is_floating_point(),
                "is_complex": dt.is_complex(),
                "is_signed": is_signed,
                "itemsize": dt.byte_size(),
            }))
        }

        "init_fan" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            if shape.len() < 2 {
                return Err(FireError::InvalidArgument(
                    "init_fan requires shape with ndim >= 2".into(),
                ));
            }
            let nonlin = opt_str(payload, "nonlinearity", "linear")?;
            let param = opt_some_f64(payload, "param")?;
            let (fan_in, fan_out) = init_ext::calculate_fan_in_and_fan_out(&shape)?;
            let gain = init_ext::calculate_gain(nonlin, param)?;
            Ok(json!({
                "fan_in": fan_in,
                "fan_out": fan_out,
                "gain": canon_f64(gain)?,
            }))
        }

        "init_eye" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            if shape.len() != 2 {
                return Err(FireError::InvalidArgument(
                    "init_eye requires 2D shape [rows, cols]".into(),
                ));
            }
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::eye_(&t)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_dirac" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            let groups = opt_isize(payload, "groups", 1)?;
            if !(3..=5).contains(&shape.len()) {
                return Err(FireError::InvalidArgument(
                    "init_dirac requires 3D, 4D, or 5D shape".into(),
                ));
            }
            if groups <= 0 || !shape[0].is_multiple_of(groups as usize) {
                return Err(FireError::InvalidArgument(format!(
                    "init_dirac out_channels={} not divisible by groups={groups}",
                    shape[0]
                )));
            }
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::dirac_(&t, groups as usize)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_constant" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let val = req_f64(payload, "val")?;
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::constant_(&t, val)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_orthogonal_check" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            if shape.len() < 2 {
                return Err(FireError::InvalidArgument(
                    "init_orthogonal_check requires shape with ndim >= 2".into(),
                ));
            }
            let gain = opt_f64(payload, "gain", 1.0)?;
            let seed = opt_isize(payload, "seed", 42)?;
            let mut gen = Generator::new(seed as u64);
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::orthogonal_(&t, gain, Some(&mut gen))?;

            let rows = shape[0];
            let cols = t.numel() / rows;
            let mat = t.reshape(&[rows, cols])?;
            let gram = if rows <= cols {
                mat.matmul(&mat.t()?)?
            } else {
                mat.t()?.matmul(&mat)?
            };
            let k = rows.min(cols);
            let eye_k = Tensor::eye(k, None, DType::F32, device)?;
            let gain_sq = gain * gain;
            let scaled_eye = eye_k.mul(&scalar_like_val(gain_sq, DType::F32, device)?)?;
            let diff_vals = extract_f64_values(&gram.sub(&scaled_eye)?.abs()?)?;
            let mut orth_err = 0.0f64;
            for v in diff_vals {
                if v.is_nan() {
                    orth_err = f64::NAN;
                    break;
                }
                if v > orth_err {
                    orth_err = v;
                }
            }
            let frob_t = mat.square()?.sum_dims(&[], false)?.sqrt()?;
            let frob = scalar_f64(&frob_t)?;

            Ok(json!({
                "shape": t.dims(),
                "gram_shape": gram.dims(),
                "gram_values": canon_float_vec(&gram)?,
                "gain_sq": canon_f64(gain_sq)?,
                "frobenius_norm": canon_f64(frob)?,
                "orth_ok": orth_err < 1e-4,
            }))
        }

        "init_trunc_normal_stats" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            let mean = opt_f64(payload, "mean", 0.0)?;
            let std = opt_f64(payload, "std", 1.0)?;
            let a = opt_f64(payload, "a", -2.0)?;
            let b = opt_f64(payload, "b", 2.0)?;
            if std <= 0.0 || a >= b {
                return Err(FireError::InvalidArgument(
                    "trunc_normal requires std > 0 and a < b".into(),
                ));
            }
            let seed = opt_isize(payload, "seed", 7)?;
            let mut gen = Generator::new(seed as u64);
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::trunc_normal_(&t, mean, std, a, b, Some(&mut gen))?;
            let vals = extract_f64_values(&t)?;
            let all_finite = vals.iter().all(|v| v.is_finite());
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &v in &vals {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let within = all_finite && min_v >= a - 1e-6 && max_v <= b + 1e-6;
            Ok(json!({
                "shape": t.dims(),
                "numel": t.numel(),
                "within_bounds": within,
                "all_finite": all_finite,
            }))
        }

        "size_numel" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let sz = Shape::try_new(&shape)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(sz.dims()));
            obj.insert("ndim".into(), json!(sz.rank()));
            obj.insert("numel".into(), json!(sz.numel()));
            if let Some(raw_dim) = opt_some_isize(payload, "dim")? {
                let d = validate_dim(raw_dim, sz.rank())?;
                obj.insert("dim_size".into(), json!(sz.dims()[d]));
            }
            Ok(Value::Object(obj))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_types_init_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 2. surf_math_reduce_ops
// ============================================================================

fn parse_validated_dims_list(raw: &Value, rank: usize, label: &str) -> FireResult<Vec<isize>> {
    let arr = raw.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("{label} dims must be a non-empty list"))
    })?;
    if arr.is_empty() {
        return Err(FireError::InvalidArgument(format!(
            "{label} dims must be a non-empty list"
        )));
    }
    let mut dims = Vec::with_capacity(arr.len());
    for item in arr {
        let d = item
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("{label} dim must be an integer")))?;
        let d_isize = isize::try_from(d)
            .map_err(|_| FireError::InvalidArgument(format!("{label} dim out of range")))?;
        let resolved = validate_dim(d_isize, rank)?;
        dims.push(resolved as isize);
    }
    Ok(dims)
}

fn eval_surf_math_reduce_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "acosh" | "asinh" | "atanh" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let out = match fn_name {
                "acosh" => x.acosh()?,
                "asinh" => x.asinh()?,
                _ => x.atanh()?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "acosh_c64" | "asinh_c64" | "atanh_c64" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            if !x.dtype().is_complex() {
                return Err(FireError::DTypeMismatch(format!(
                    "{fn_name} requires complex tensor input"
                )));
            }
            let out = match fn_name {
                "acosh_c64" => x.acosh()?,
                "asinh_c64" => x.asinh()?,
                _ => x.atanh()?,
            };
            let (out_re, out_im) = canon_complex(&out)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("real".into(), json!(out_re));
            obj.insert("imag".into(), json!(out_im));
            if bwd {
                complex_weighted_loss(&out)?.backward()?;
                let (gr, gi) = require_complex_grad(&x, "x")?;
                obj.insert("grad_x_real".into(), json!(gr));
                obj.insert("grad_x_imag".into(), json!(gi));
            }
            Ok(Value::Object(obj))
        }

        "logsumexp" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let dims = match payload.get("dims") {
                Some(v) if !v.is_null() => parse_validated_dims_list(v, x.rank(), "logsumexp")?,
                _ => match opt_some_isize(payload, "dim")? {
                    Some(d) => vec![validate_dim(d, x.rank())? as isize],
                    None => {
                        return Err(FireError::InvalidArgument(
                            "logsumexp requires 'dims'".into(),
                        ))
                    }
                },
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = x.logsumexp(&dims, keepdim)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "amax" | "amin" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let dims = match payload.get("dims") {
                Some(v) if !v.is_null() => parse_validated_dims_list(v, x.rank(), fn_name)?,
                _ => Vec::new(),
            };
            let out = if fn_name == "amax" {
                x.amax(&dims, keepdim)?
            } else {
                x.amin(&dims, keepdim)?
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "aminmax" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (min_t, max_t) = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.aminmax(Some(resolved as isize), keepdim)?
                }
                None => x.aminmax(None, false)?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(min_t.dims()));
            obj.insert("min_values".into(), json!(canon_float_vec(&min_t)?));
            obj.insert("max_values".into(), json!(canon_float_vec(&max_t)?));
            if bwd {
                let half = scalar_like_val(0.5, min_t.dtype(), min_t.device())?;
                let loss = weighted_loss(&min_t)?.add(&weighted_loss(&max_t)?.mul(&half)?)?;
                loss.backward()?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "prod" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.prod(resolved as isize, keepdim)?
                }
                None => x.prod_all()?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "count_nonzero" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.count_nonzero(Some(resolved as isize))?
                }
                None => x.count_nonzero(None)?,
            };
            Ok(json!({
                "shape": out.dims(),
                "values": to_i64_values(&out)?,
            }))
        }

        "argwhere" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = x.argwhere()?;
            Ok(json!({
                "shape": out.dims(),
                "values": to_i64_values(&out)?,
            }))
        }

        "fliplr" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::InvalidArgument(format!(
                    "fliplr requires ndim >= 2, got ndim={}",
                    x.rank()
                )));
            }
            let out = x.fliplr()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "flipud" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 1 {
                return Err(FireError::InvalidArgument(format!(
                    "flipud requires ndim >= 1, got ndim={}",
                    x.rank()
                )));
            }
            let out = x.flipud()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "broadcast_to" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let target = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let out = x.broadcast_to(&target)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "broadcast_shapes" => {
            let arr = req_field(payload, "shapes")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument(
                    "broadcast_shapes requires non-empty list of shapes".into(),
                )
            })?;
            if arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "broadcast_shapes requires non-empty list of shapes".into(),
                ));
            }
            let mut owned = Vec::with_capacity(arr.len());
            for item in arr {
                owned.push(parse_nonneg_shape(item)?);
            }
            let refs: Vec<&[usize]> = owned.iter().map(Vec::as_slice).collect();
            let out = Tensor::broadcast_shapes(&refs)?;
            Ok(json!({ "shape": out }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_math_reduce_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 3. surf_algebra_ops
// ============================================================================

fn eval_surf_algebra_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "addcmul" | "addcdiv" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let t1 =
                make_typed_tensor(req_field(payload, "tensor1")?, device)?.with_requires_grad(bwd);
            let t2 =
                make_typed_tensor(req_field(payload, "tensor2")?, device)?.with_requires_grad(bwd);
            let val = opt_f64(payload, "value", 1.0)?;
            let out = if fn_name == "addcmul" {
                inp.addcmul(&t1, &t2, val)?
            } else {
                inp.addcdiv(&t1, &t2, val)?
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_t1".into(), json!(require_grad(&t1, "tensor1")?));
                obj.insert("grad_t2".into(), json!(require_grad(&t2, "tensor2")?));
            }
            Ok(Value::Object(obj))
        }

        "addmv" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let mat =
                make_typed_tensor(req_field(payload, "mat")?, device)?.with_requires_grad(bwd);
            let vec =
                make_typed_tensor(req_field(payload, "vec")?, device)?.with_requires_grad(bwd);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if inp.rank() != 1
                || mat.rank() != 2
                || vec.rank() != 1
                || mat.dims()[0] != inp.dims()[0]
                || mat.dims()[1] != vec.dims()[0]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible addmv shapes: input={:?}, mat={:?}, vec={:?}",
                    inp.dims(),
                    mat.dims(),
                    vec.dims()
                )));
            }
            let out = inp.addmv(&mat, &vec, beta, alpha)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_mat".into(), json!(require_grad(&mat, "mat")?));
                obj.insert("grad_vec".into(), json!(require_grad(&vec, "vec")?));
            }
            Ok(Value::Object(obj))
        }

        "addbmm" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let b1 =
                make_typed_tensor(req_field(payload, "batch1")?, device)?.with_requires_grad(bwd);
            let b2 =
                make_typed_tensor(req_field(payload, "batch2")?, device)?.with_requires_grad(bwd);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if b1.rank() != 3
                || b2.rank() != 3
                || b1.dims()[0] != b2.dims()[0]
                || b1.dims()[2] != b2.dims()[1]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible addbmm batch shapes: {:?} vs {:?}",
                    b1.dims(),
                    b2.dims()
                )));
            }
            let out = inp.addbmm(&b1, &b2, beta, alpha)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_batch1".into(), json!(require_grad(&b1, "batch1")?));
                obj.insert("grad_batch2".into(), json!(require_grad(&b2, "batch2")?));
            }
            Ok(Value::Object(obj))
        }

        "cross" | "cross_c64" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(bwd);
            let b = make_typed_tensor(req_field(payload, "b")?, device)?.with_requires_grad(bwd);
            let d = validate_dim(opt_isize(payload, "dim", -1)?, a.rank())?;
            if a.rank() != b.rank() || a.dims()[d] != 3 || b.dims()[d] != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "cross requires dimension {d} of size 3, got {:?} and {:?}",
                    a.dims(),
                    b.dims()
                )));
            }
            let out = a.linalg_cross(&b, Some(d as isize))?;
            if fn_name == "cross_c64" {
                let (re, im) = canon_complex(&out)?;
                let mut obj = Map::new();
                obj.insert("shape".into(), json!(out.dims()));
                obj.insert("real".into(), json!(re));
                obj.insert("imag".into(), json!(im));
                if bwd {
                    complex_weighted_loss(&out)?.backward()?;
                    let (gar, gai) = require_complex_grad(&a, "a")?;
                    let (gbr, gbi) = require_complex_grad(&b, "b")?;
                    obj.insert("grad_a_real".into(), json!(gar));
                    obj.insert("grad_a_imag".into(), json!(gai));
                    obj.insert("grad_b_real".into(), json!(gbr));
                    obj.insert("grad_b_imag".into(), json!(gbi));
                }
                return Ok(Value::Object(obj));
            }
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(obj))
        }

        "combinations" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let r = opt_isize(payload, "r", 2)?;
            let with_rep = opt_bool(payload, "with_replacement", false)?;
            if x.rank() != 1 || r < 0 {
                return Err(FireError::InvalidArgument(
                    "combinations requires 1D tensor and r >= 0".into(),
                ));
            }
            let out = x.combinations(r as usize, with_rep)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "gradient" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let edge_order = opt_isize(payload, "edge_order", 1)?;
            if edge_order != 1 && edge_order != 2 {
                return Err(FireError::InvalidArgument(
                    "gradient edge_order must be 1 or 2".into(),
                ));
            }
            let dims_opt: Option<Vec<isize>> = match payload.get("dim") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) => {
                    let mut ds = Vec::with_capacity(arr.len());
                    for item in arr {
                        let d = item.as_i64().ok_or_else(|| {
                            FireError::InvalidArgument("gradient dim must be integer".into())
                        })?;
                        let d_isize = isize::try_from(d).map_err(|_| {
                            FireError::InvalidArgument("gradient dim out of range".into())
                        })?;
                        ds.push(validate_dim(d_isize, x.rank())? as isize);
                    }
                    Some(ds)
                }
                Some(v) => {
                    let d = v.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("gradient dim must be integer or list".into())
                    })?;
                    let d_isize = isize::try_from(d).map_err(|_| {
                        FireError::InvalidArgument("gradient dim out of range".into())
                    })?;
                    Some(vec![validate_dim(d_isize, x.rank())? as isize])
                }
            };

            let spacing_vec: Vec<f64> = match payload.get("spacing") {
                None | Some(Value::Null) => vec![1.0],
                Some(Value::Array(arr)) => {
                    let mut sp = Vec::with_capacity(arr.len());
                    for item in arr {
                        sp.push(parse_float_item(item, "spacing")?);
                    }
                    sp
                }
                Some(v) => vec![parse_float_item(v, "spacing")?],
            };

            let outs = x.gradient(Some(&spacing_vec), dims_opt.as_deref(), edge_order as usize)?;
            let mut formatted = Vec::with_capacity(outs.len());
            for o in outs {
                formatted.push(json!({
                    "shape": o.dims(),
                    "values": canon_float_vec(&o)?,
                }));
            }
            Ok(json!({ "outputs": formatted }))
        }

        "histogramdd" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let bins_raw = req_field(payload, "bins")?;
            let bins_vec: Vec<usize> = if let Some(arr) = bins_raw.as_array() {
                let mut bs = Vec::with_capacity(arr.len());
                for item in arr {
                    let n = item.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(
                            "histogramdd bins must be positive integers".into(),
                        )
                    })?;
                    if n <= 0 {
                        return Err(FireError::InvalidArgument(
                            "histogramdd bins must be > 0".into(),
                        ));
                    }
                    bs.push(n as usize);
                }
                bs
            } else if let Some(n) = bins_raw.as_i64() {
                if n <= 0 {
                    return Err(FireError::InvalidArgument(
                        "histogramdd bins must be > 0".into(),
                    ));
                }
                let d_count = x.dims().last().copied().unwrap_or(1);
                vec![n as usize; d_count]
            } else {
                return Err(FireError::InvalidArgument(
                    "histogramdd bins must be an integer or list of integers".into(),
                ));
            };

            let density = opt_bool(payload, "density", false)?;
            let range_pairs: Option<Vec<(f64, f64)>> = match payload.get("range") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) if !arr.is_empty() => {
                    if arr[0].is_array() {
                        let mut pairs = Vec::with_capacity(arr.len());
                        for pair_val in arr {
                            let pair = pair_val.as_array().ok_or_else(|| {
                                FireError::InvalidArgument(
                                    "histogramdd range entries must be [lo, hi] pairs".into(),
                                )
                            })?;
                            if pair.len() != 2 {
                                return Err(FireError::InvalidArgument(
                                    "histogramdd range pair must have length 2".into(),
                                ));
                            }
                            pairs.push((
                                parse_float_item(&pair[0], "range.lo")?,
                                parse_float_item(&pair[1], "range.hi")?,
                            ));
                        }
                        Some(pairs)
                    } else {
                        if !arr.len().is_multiple_of(2) {
                            return Err(FireError::InvalidArgument(
                                "histogramdd flat range must have even length".into(),
                            ));
                        }
                        let mut pairs = Vec::with_capacity(arr.len() / 2);
                        for chunk in arr.chunks(2) {
                            pairs.push((
                                parse_float_item(&chunk[0], "range.lo")?,
                                parse_float_item(&chunk[1], "range.hi")?,
                            ));
                        }
                        Some(pairs)
                    }
                }
                Some(_) => None,
            };

            let (hist, bin_edges) = x.histogramdd(&bins_vec, range_pairs.as_deref(), density)?;
            let mut edges_json = Vec::with_capacity(bin_edges.len());
            for edge in bin_edges {
                edges_json.push(canon_float_vec(&edge)?);
            }
            Ok(json!({
                "shape": hist.dims(),
                "hist": canon_float_vec(&hist)?,
                "bin_edges": edges_json,
            }))
        }

        "cholesky_inverse" => {
            let u = make_typed_tensor(req_field(payload, "u")?, device)?.with_requires_grad(bwd);
            let upper = opt_bool(payload, "upper", false)?;
            if u.rank() < 2 || u.dims()[u.rank() - 1] != u.dims()[u.rank() - 2] {
                return Err(FireError::ShapeMismatch(format!(
                    "cholesky_inverse requires square matrix, got {:?}",
                    u.dims()
                )));
            }
            let out = u.cholesky_inverse(upper)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_u".into(), json!(require_grad(&u, "u")?));
            }
            Ok(Value::Object(obj))
        }

        "lu_unpack" => {
            let lu_data = make_typed_tensor(req_field(payload, "lu_data")?, device)?;
            let lu_pivots = make_typed_tensor(req_field(payload, "lu_pivots")?, device)?
                .to_dtype(DType::I32)?;
            let unpack_data = opt_bool(payload, "unpack_data", true)?;
            let unpack_pivots = opt_bool(payload, "unpack_pivots", true)?;
            let (p_opt, l_opt, u_opt) =
                Tensor::lu_unpack(&lu_data, &lu_pivots, unpack_data, unpack_pivots)?;
            // PyTorch 2.14.1 `torch.lu_unpack` returns 0-element tensors of shape `[0]` for
            // skipped outputs (`unpack_pivots=False` or `unpack_data=False`) rather than `None`.
            let p_val = match p_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            let l_val = match l_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            let u_val = match u_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            Ok(json!({
                "p": p_val,
                "l": l_val,
                "u": u_val,
            }))
        }

        "linalg_polar" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(bwd);
            if a.rank() < 2 || a.dims()[a.rank() - 2] < a.dims()[a.rank() - 1] {
                return Err(FireError::ShapeMismatch(format!(
                    "linalg_polar requires M >= N, got {:?}",
                    a.dims()
                )));
            }
            let (u, p) = a.linalg_polar()?;
            let mut obj = Map::new();
            obj.insert("u_shape".into(), json!(u.dims()));
            obj.insert("u_values".into(), json!(canon_float_vec(&u)?));
            obj.insert("p_shape".into(), json!(p.dims()));
            obj.insert("p_values".into(), json!(canon_float_vec(&p)?));
            if bwd {
                let half = scalar_like_val(0.5, u.dtype(), u.device())?;
                let loss = weighted_loss(&u)?.add(&weighted_loss(&p)?.mul(&half)?)?;
                loss.backward()?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(obj))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_algebra_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 4. surf_inplace_ops
// ============================================================================

fn eval_surf_inplace_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let subop = opt_str(payload, "subop", "")?;

    match fn_name {
        "inplace_binary" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let y_raw = req_field(payload, "y")?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if y_raw.is_object() {
                let yt = make_typed_tensor(y_raw, device)?;
                match subop {
                    "add_" => {
                        x.add_(&yt, alpha)?;
                    }
                    "sub_" => {
                        x.sub_(&yt, alpha)?;
                    }
                    "mul_" => {
                        x.mul_(&yt)?;
                    }
                    "div_" => {
                        x.div_(&yt)?;
                    }
                    "pow_" => {
                        x.pow_(&yt)?;
                    }
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown inplace_binary subop '{other}'"
                        )));
                    }
                }
            } else {
                let y_s = parse_float_item(y_raw, "y")?;
                match subop {
                    "add_" => {
                        x.add_scalar_(y_s * alpha)?;
                    }
                    "sub_" => {
                        x.sub_scalar_(y_s * alpha)?;
                    }
                    "mul_" => {
                        x.mul_scalar_(y_s)?;
                    }
                    "div_" => {
                        x.div_scalar_(y_s)?;
                    }
                    "pow_" => {
                        x.pow_scalar_(y_s)?;
                    }
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown inplace_binary subop '{other}'"
                        )));
                    }
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_clamp" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            match subop {
                "clamp_" => {
                    let lo = opt_some_f64(payload, "min")?;
                    let hi = opt_some_f64(payload, "max")?;
                    x.clamp_(lo, hi)?;
                }
                "clamp_min_" => {
                    let lo = req_f64(payload, "min")?;
                    x.clamp_min_(lo)?;
                }
                "clamp_max_" => {
                    let hi = req_f64(payload, "max")?;
                    x.clamp_max_(hi)?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_clamp subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_unary" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            match subop {
                "abs_" => {
                    x.abs_()?;
                }
                "neg_" => {
                    x.neg_()?;
                }
                "exp_" => {
                    x.exp_()?;
                }
                "log_" => {
                    x.log_()?;
                }
                "sqrt_" => {
                    x.sqrt_()?;
                }
                "rsqrt_" => {
                    x.rsqrt_()?;
                }
                "sin_" => {
                    x.sin_()?;
                }
                "cos_" => {
                    x.cos_()?;
                }
                "tanh_" => {
                    x.tanh_()?;
                }
                "sigmoid_" => {
                    x.sigmoid_()?;
                }
                "relu_" => {
                    x.relu_()?;
                }
                "silu_" => {
                    x.silu_()?;
                }
                "gelu_" => {
                    x.gelu_()?;
                }
                "floor_" => {
                    x.floor_()?;
                }
                "ceil_" => {
                    x.ceil_()?;
                }
                "round_" => {
                    x.round_()?;
                }
                "trunc_" => {
                    x.trunc_()?;
                }
                "reciprocal_" => {
                    x.reciprocal_()?;
                }
                "square_" => {
                    x.square_()?;
                }
                "erf_" => {
                    x.erf_()?;
                }
                "erfc_" => {
                    x.erfc_()?;
                }
                "expm1_" => {
                    x.expm1_()?;
                }
                "log1p_" => {
                    x.log1p_()?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_unary subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_fused" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let t1 = make_typed_tensor(req_field(payload, "t1")?, device)?;
            let t2 = make_typed_tensor(req_field(payload, "t2")?, device)?;
            let val = opt_f64(payload, "value", 1.0)?;
            match subop {
                "addcmul_" => {
                    x.addcmul_(&t1, &t2, val)?;
                }
                "addcdiv_" => {
                    x.addcdiv_(&t1, &t2, val)?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_fused subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "fill_diagonal_" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            if x.rank() < 2 {
                return Err(FireError::InvalidArgument(
                    "fill_diagonal_ requires tensor with ndim >= 2".into(),
                ));
            }
            let fill_val = req_f64(payload, "fill_value")?;
            let wrap = opt_bool(payload, "wrap", false)?;
            x.fill_diagonal_(fill_val, wrap)?;
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "index_put_" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let idx_specs = req_field(payload, "indices")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("index_put_ requires non-empty indices list".into())
            })?;
            if idx_specs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "index_put_ requires non-empty indices list".into(),
                ));
            }
            let mut idxs = Vec::with_capacity(idx_specs.len());
            for spec in idx_specs {
                idxs.push(make_typed_tensor(spec, device)?.to_dtype(DType::I64)?);
            }
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let acc = opt_bool(payload, "accumulate", false)?;
            x.index_put_(&idxs, &vals, acc)?;
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_version_check" => {
            let mode = opt_str(payload, "mode", "")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let delta = opt_f64(payload, "delta", 1.0)?;
            match mode {
                "leaf_requires_grad" => {
                    let leaf = x.clone_tensor()?.with_requires_grad(true);
                    leaf.add_scalar_(delta)?;
                    Err(FireError::BackendError(
                        "Expected leaf in-place mutation to fail".into(),
                    ))
                }
                "non_leaf" => {
                    let base = x.clone_tensor()?.with_requires_grad(true);
                    let two = scalar_like_val(2.0, base.dtype(), base.device())?;
                    let y = base.mul(&two)?;
                    let v0 = y.storage_version();
                    y.add_scalar_(delta)?;
                    let v1 = y.storage_version();
                    Ok(json!({
                        "version_bumped": v1 > v0,
                        "delta_version": v1.saturating_sub(v0),
                        "shape": y.dims(),
                        "values": canon_float_vec(&y)?,
                    }))
                }
                "no_grad" => {
                    let t = x.clone_tensor()?.with_requires_grad(true);
                    let v0 = t.storage_version();
                    no_grad(|| t.add_scalar_(delta))?;
                    let v1 = t.storage_version();
                    Ok(json!({
                        "version_bumped": v1 > v0,
                        "delta_version": v1.saturating_sub(v0),
                        "shape": t.dims(),
                        "values": canon_float_vec(&t)?,
                    }))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown inplace_version_check mode '{other}'"
                ))),
            }
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_inplace_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 5. surf_nn_autograd_ops
// ============================================================================

/// Applies evaluation-mode BatchNorm along axis 1 of `[N, C, ...]` matching `F.batch_norm(..., training=False)`.
fn eval_batch_norm_nd(
    y: &Tensor,
    bn_rm: &Tensor,
    bn_rv: &Tensor,
    bn_eps: f64,
    bn_w: Option<&Tensor>,
    bn_b: Option<&Tensor>,
) -> FireResult<Tensor> {
    let rank = y.rank();
    let c = y.dims()[1];
    let mut bcast_shape = vec![1usize; rank];
    bcast_shape[1] = c;

    let eps_t = scalar_like_val(bn_eps, y.dtype(), y.device())?;
    let inv_std = bn_rv.add(&eps_t)?.rsqrt()?;
    let rm_b = bn_rm.reshape(&bcast_shape)?;
    let inv_std_b = inv_std.reshape(&bcast_shape)?;

    let mut norm = y.sub(&rm_b)?.mul(&inv_std_b)?;
    if let Some(w) = bn_w {
        norm = norm.mul(&w.reshape(&bcast_shape)?)?;
    }
    if let Some(b) = bn_b {
        norm = norm.add(&b.reshape(&bcast_shape)?)?;
    }
    Ok(norm)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> FireResult<f64> {
    let vals = extract_f64_values(&a.sub(b)?.abs()?)?;
    let mut m = 0.0f64;
    for v in vals {
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        if v > m {
            m = v;
        }
    }
    Ok(m)
}

fn vec_poly_tensor(t: &Tensor) -> FireResult<Tensor> {
    let t0 = t.select(0, 0)?;
    let t1 = t.select(0, 1)?;
    let t2 = t.select(0, 2)?;
    let y0 = t0.mul(&t0)?.add(&t1.mul(&t2)?)?;
    let y1 = t1.sin()?.add(&t2.mul(&t2)?)?;
    let y2 = t0.mul(&t2)?.sub(&t1)?;
    Tensor::stack(&[&y0, &y1, &y2], 0)
}

fn vec_poly_dual(t: &DualTensor) -> FireResult<DualTensor> {
    let t0 = t.select(0, 0)?;
    let t1 = t.select(0, 1)?;
    let t2 = t.select(0, 2)?;
    let y0 = t0.mul(&t0)?.add(&t1.mul(&t2)?)?;
    let y1 = t1.sin()?.add(&t2.mul(&t2)?)?;
    let y2 = t0.mul(&t2)?.sub(&t1)?;
    DualTensor::stack(&[&y0, &y1, &y2], 0)
}

fn cubic_quad_tensor(t: &Tensor) -> FireResult<Tensor> {
    let Some(&n) = t.dims().first() else {
        return Err(FireError::InvalidArgument(
            "autograd_functional scalar test function requires ndim >= 1".into(),
        ));
    };
    let cube_sum = t.mul(t)?.mul(t)?.sum_dims(&[], false)?;
    if n < 2 {
        return Ok(cube_sum);
    }
    let left = t.narrow(0, 0, n - 1)?;
    let right = t.narrow(0, 1, n - 1)?;
    let half = scalar_like_val(0.5, t.dtype(), t.device())?;
    let pair_sum = left.mul(&right)?.sum_dims(&[], false)?.mul(&half)?;
    cube_sum.add(&pair_sum)
}

fn eval_surf_nn_autograd_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "params_vector_roundtrip" => {
            let arr = req_field(payload, "params")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("params_vector_roundtrip requires 'params' array".into())
            })?;
            let mut ps = Vec::with_capacity(arr.len());
            for spec in arr {
                ps.push(make_typed_tensor(spec, device)?);
            }
            let scale = opt_f64(payload, "scale", 1.0)?;
            let bias = opt_f64(payload, "bias", 0.0)?;
            let vec = parameters_to_vector(&ps)?;
            let sc = scalar_like_val(scale, vec.dtype(), vec.device())?;
            let bi = scalar_like_val(bias, vec.dtype(), vec.device())?;
            let vec_mod = vec.mul(&sc)?.add(&bi)?;
            let mut targets = Vec::with_capacity(ps.len());
            for p in &ps {
                targets.push(Tensor::zeros_like(p)?);
            }
            vector_to_parameters(&vec_mod, &targets)?;
            let mut reconstructed = Vec::with_capacity(targets.len());
            for t in &targets {
                reconstructed.push(json!({
                    "shape": t.dims(),
                    "values": canon_float_vec(t)?,
                }));
            }
            Ok(json!({
                "vector_shape": vec.dims(),
                "vector_values": canon_float_vec(&vec)?,
                "reconstructed": reconstructed,
            }))
        }

        "fuse_conv_bn" => {
            let conv_w = make_typed_tensor(req_field(payload, "conv_w")?, device)?;
            let conv_b = match payload.get("conv_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_rm = make_typed_tensor(req_field(payload, "bn_rm")?, device)?;
            let bn_rv = make_typed_tensor(req_field(payload, "bn_rv")?, device)?;
            let bn_eps = opt_f64(payload, "bn_eps", 1e-5)?;
            let bn_w = match payload.get("bn_w") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_b = match payload.get("bn_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let stride = parse_nonneg_usize(opt_isize(payload, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;

            let rank = conv_w.rank();
            if !(3..=5).contains(&rank) {
                return Err(FireError::InvalidArgument(format!(
                    "fuse_conv_bn expects 3D/4D/5D conv_w, got {rank}D"
                )));
            }
            let c_out = conv_w.dims()[0];
            let c_in = conv_w.dims()[1];
            if bn_rm.dims() != [c_out]
                || bn_rv.dims() != [c_out]
                || bn_w.as_ref().is_some_and(|t| t.dims() != [c_out])
                || bn_b.as_ref().is_some_and(|t| t.dims() != [c_out])
                || conv_b.as_ref().is_some_and(|t| t.dims() != [c_out])
                || x.rank() != rank
                || x.dims()[1] != c_in
            {
                return Err(FireError::ShapeMismatch(
                    "fuse_conv_bn channel or rank mismatch".into(),
                ));
            }

            let (fused_w, fused_b) = fuse_conv_bn_weights(
                &conv_w,
                conv_b.as_ref(),
                &bn_rm,
                &bn_rv,
                bn_eps,
                bn_w.as_ref(),
                bn_b.as_ref(),
                false,
            )?;

            let apply_conv = |w: &Tensor, b: Option<&Tensor>| -> FireResult<Tensor> {
                match rank {
                    3 => x.conv1d(w, b, stride, padding, 1, 1),
                    4 => x.conv2d(w, b, [stride, stride], [padding, padding], [1, 1], 1),
                    _ => conv3d(
                        &x,
                        w,
                        b,
                        Conv3dParams {
                            stride: [stride; 3],
                            padding: [padding; 3],
                            dilation: [1; 3],
                            groups: 1,
                        },
                    ),
                }
            };

            let out_fused = apply_conv(&fused_w, Some(&fused_b))?;
            let conv_raw = apply_conv(&conv_w, conv_b.as_ref())?;
            let out_seq = eval_batch_norm_nd(
                &conv_raw,
                &bn_rm,
                &bn_rv,
                bn_eps,
                bn_w.as_ref(),
                bn_b.as_ref(),
            )?;
            let max_diff = max_abs_diff(&out_fused, &out_seq)?;

            Ok(json!({
                "fused_w_shape": fused_w.dims(),
                "fused_w_values": canon_float_vec(&fused_w)?,
                "fused_b_values": canon_float_vec(&fused_b)?,
                "out_shape": out_fused.dims(),
                "out_values": canon_float_vec(&out_fused)?,
                "seq_match": max_diff < 1e-4,
            }))
        }

        "fuse_linear_bn" => {
            let lin_w = make_typed_tensor(req_field(payload, "lin_w")?, device)?;
            let lin_b = match payload.get("lin_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_rm = make_typed_tensor(req_field(payload, "bn_rm")?, device)?;
            let bn_rv = make_typed_tensor(req_field(payload, "bn_rv")?, device)?;
            let bn_eps = opt_f64(payload, "bn_eps", 1e-5)?;
            let bn_w = make_typed_tensor(req_field(payload, "bn_w")?, device)?;
            let bn_b = make_typed_tensor(req_field(payload, "bn_b")?, device)?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;

            if lin_w.rank() != 2
                || x.rank() != 2
                || x.dims()[1] != lin_w.dims()[1]
                || bn_rm.dims() != [lin_w.dims()[0]]
            {
                return Err(FireError::ShapeMismatch(
                    "fuse_linear_bn shape mismatch".into(),
                ));
            }
            let (fused_w, fused_b) = fuse_linear_bn_weights(
                &lin_w,
                lin_b.as_ref(),
                &bn_rm,
                &bn_rv,
                bn_eps,
                Some(&bn_w),
                Some(&bn_b),
            )?;
            let out_fused = x.matmul(&fused_w.t()?)?.add(&fused_b)?;
            let mut lin_raw = x.matmul(&lin_w.t()?)?;
            if let Some(ref lb) = lin_b {
                lin_raw = lin_raw.add(lb)?;
            }
            let out_seq =
                eval_batch_norm_nd(&lin_raw, &bn_rm, &bn_rv, bn_eps, Some(&bn_w), Some(&bn_b))?;
            let max_diff = max_abs_diff(&out_fused, &out_seq)?;

            Ok(json!({
                "fused_w_shape": fused_w.dims(),
                "fused_w_values": canon_float_vec(&fused_w)?,
                "fused_b_values": canon_float_vec(&fused_b)?,
                "out_shape": out_fused.dims(),
                "out_values": canon_float_vec(&out_fused)?,
                "seq_match": max_diff < 1e-4,
            }))
        }

        "lazy_conv_transpose" => {
            let dims = req_isize(payload, "dims")?;
            if !matches!(dims, 1..=3) {
                return Err(FireError::InvalidArgument(
                    "lazy_conv_transpose dims must be 1, 2, or 3".into(),
                ));
            }
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let w = make_typed_tensor(req_field(payload, "weight")?, device)?;
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let stride = parse_nonneg_usize(opt_isize(payload, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;
            let out_pad =
                parse_nonneg_usize(opt_isize(payload, "output_padding", 0)?, "output_padding")?;
            let expected_w_rank = (dims as usize) + 2;
            if w.rank() != expected_w_rank {
                return Err(FireError::ShapeMismatch(format!(
                    "lazy_conv_transpose weight expected {expected_w_rank}D, got {:?}",
                    w.dims()
                )));
            }
            let out_channels = w.dims()[1];
            let has_bias = b.is_some();
            let mut state = BTreeMap::new();
            state.insert("weight".to_string(), w.clone());
            if let Some(ref bt) = b {
                state.insert("bias".to_string(), bt.clone());
            }

            let (mat_in_ch, w_shape, out) = match dims {
                1 => {
                    let mut m = LazyConvTranspose1d::new(
                        out_channels,
                        w.dims()[2],
                        stride,
                        padding,
                        out_pad,
                        1,
                        has_bias,
                        1,
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose1d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose1d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
                2 => {
                    let mut m = LazyConvTranspose2d::new(
                        out_channels,
                        [w.dims()[2], w.dims()[3]],
                        [stride, stride],
                        [padding, padding],
                        [out_pad, out_pad],
                        1,
                        has_bias,
                        [1, 1],
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose2d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose2d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
                _ => {
                    let mut m = LazyConvTranspose3d::new(
                        out_channels,
                        [w.dims()[2], w.dims()[3], w.dims()[4]],
                        [stride; 3],
                        [padding; 3],
                        [out_pad; 3],
                        1,
                        has_bias,
                        [1; 3],
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose3d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose3d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
            };

            let mut obj = Map::new();
            obj.insert("materialized_in_channels".into(), json!(mat_in_ch));
            obj.insert("weight_shape".into(), json!(w_shape));
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "lazy_instance_norm" => {
            let dims = req_isize(payload, "dims")?;
            if !matches!(dims, 1..=3) {
                return Err(FireError::InvalidArgument(
                    "lazy_instance_norm dims must be 1, 2, or 3".into(),
                ));
            }
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let w = make_typed_tensor(req_field(payload, "weight")?, device)?;
            let b = make_typed_tensor(req_field(payload, "bias")?, device)?;
            let eps = opt_f64(payload, "eps", 1e-5)?;
            let mut state = BTreeMap::new();
            state.insert("weight".to_string(), w);
            state.insert("bias".to_string(), b);

            let (mat_nf, out) = match dims {
                1 => {
                    let mut m = LazyInstanceNorm1d::new(eps as f32, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm1d did not materialize".into())
                    })?;
                    (nf, out)
                }
                2 => {
                    let mut m = LazyInstanceNorm2d::new(eps as f32, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm2d did not materialize".into())
                    })?;
                    (nf, out)
                }
                _ => {
                    let mut m = LazyInstanceNorm3d::new(eps, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm3d did not materialize".into())
                    })?;
                    (nf, out)
                }
            };

            let mut obj = Map::new();
            obj.insert("materialized_num_features".into(), json!(mat_nf));
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "gradgradcheck_case" => {
            let target = req_str(payload, "target")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?
                .to_dtype(DType::F64)?
                .with_requires_grad(true);
            let val = opt_f64(payload, "value", 1.5)?;
            let inputs: Vec<Tensor> = match target {
                "asinh" | "logsumexp" | "sin_sq" => vec![x],
                "addcmul" => {
                    let t1 = make_typed_tensor(req_field(payload, "t1")?, device)?
                        .to_dtype(DType::F64)?
                        .with_requires_grad(true);
                    let t2 = make_typed_tensor(req_field(payload, "t2")?, device)?
                        .to_dtype(DType::F64)?
                        .with_requires_grad(true);
                    vec![x, t1, t2]
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown gradgradcheck target '{other}'"
                    )));
                }
            };

            let eval_target = |ins: &[Tensor]| -> FireResult<Tensor> {
                match target {
                    "asinh" => ins[0].asinh(),
                    "logsumexp" => ins[0].logsumexp(&[-1], false),
                    "addcmul" => ins[0].addcmul(&ins[1], &ins[2], val),
                    "sin_sq" => ins[0].mul(&ins[0])?.sin(),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unknown gradgradcheck target '{other}'"
                    ))),
                }
            };

            let cfg = GradgradcheckConfig {
                eps: 1e-6,
                atol: 1e-4,
                rtol: 1e-3,
            };
            let passed =
                gradgradcheck(|ins| Ok(vec![eval_target(ins)?]), &inputs, None, cfg).is_ok();

            let y = eval_target(&inputs)?;
            let y_sum = y.sum_dims(&[], false)?;
            let g1_raw = grad_ext(&[y_sum], &inputs, None, true, true, false)?;
            let mut g1_list = Vec::with_capacity(inputs.len());
            for (i, g_opt) in g1_raw.into_iter().enumerate() {
                let g = g_opt.ok_or_else(|| {
                    FireError::BackendError(format!("Missing first-order gradient for input {i}"))
                })?;
                g1_list.push(g);
            }

            let mut g2_loss: Option<Tensor> = None;
            for g in &g1_list {
                if g.requires_grad() {
                    let term = g.mul(g)?.sum_dims(&[], false)?;
                    g2_loss = match g2_loss {
                        Some(acc) => Some(acc.add(&term)?),
                        None => Some(term),
                    };
                }
            }
            let g2_list: Vec<Tensor> = match g2_loss {
                Some(loss) => {
                    let raw = grad_ext(&[loss], &inputs, None, false, false, true)?;
                    let mut out_g2 = Vec::with_capacity(inputs.len());
                    for (inp, g_opt) in inputs.iter().zip(raw) {
                        match g_opt {
                            Some(g) => out_g2.push(g),
                            None => out_g2.push(Tensor::zeros_like(inp)?),
                        }
                    }
                    out_g2
                }
                None => {
                    let mut out_g2 = Vec::with_capacity(inputs.len());
                    for inp in &inputs {
                        out_g2.push(Tensor::zeros_like(inp)?);
                    }
                    out_g2
                }
            };

            let mut first_grad = Vec::with_capacity(g1_list.len());
            for g in &g1_list {
                first_grad.push(canon_float_vec(g)?);
            }
            let mut second_grad = Vec::with_capacity(g2_list.len());
            for g in &g2_list {
                second_grad.push(canon_float_vec(g)?);
            }
            Ok(json!({
                "target": target,
                "passed": passed,
                "first_grad": first_grad,
                "second_grad": second_grad,
            }))
        }

        "autograd_functional" => {
            let subop = req_str(payload, "subop")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            match subop {
                "vjp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let (out, vjp_fn) =
                        vjp(|args| vec_poly_tensor(&args[0]), std::slice::from_ref(&x))?;
                    let deriv =
                        vjp_fn.apply(&v)?.into_iter().next().ok_or_else(|| {
                            FireError::BackendError("Missing VJP derivative".into())
                        })?;
                    Ok(json!({
                        "out_shape": out.dims(),
                        "out_values": canon_float_vec(&out)?,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                "jvp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let (out, deriv) = jvp(
                        |args| vec_poly_dual(&args[0]),
                        std::slice::from_ref(&x),
                        std::slice::from_ref(&v),
                    )?;
                    Ok(json!({
                        "out_shape": out.dims(),
                        "out_values": canon_float_vec(&out)?,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                "jacobian" => {
                    let jac = jacrev(
                        |args| vec_poly_tensor(&args[0]),
                        0,
                        std::slice::from_ref(&x),
                    )?;
                    Ok(json!({
                        "shape": jac.dims(),
                        "values": canon_float_vec(&jac)?,
                    }))
                }
                "hessian" => {
                    let hess = hessian_rev(
                        |args| cubic_quad_tensor(&args[0]),
                        0,
                        std::slice::from_ref(&x),
                    )?;
                    Ok(json!({
                        "shape": hess.dims(),
                        "values": canon_float_vec(&hess)?,
                    }))
                }
                "vhp" | "hvp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let x_leaf = x.detach().with_requires_grad_checked(true)?;
                    let (g1_vec, out) = grad_and_value_with_graph(
                        |args| cubic_quad_tensor(&args[0]),
                        &[0],
                        std::slice::from_ref(&x_leaf),
                        true,
                    )?;
                    let g1 = g1_vec.into_iter().next().ok_or_else(|| {
                        FireError::BackendError("Missing 1st-order gradient in vhp/hvp".into())
                    })?;
                    let deriv = if g1.requires_grad() {
                        let raw = grad_ext(
                            std::slice::from_ref(&g1),
                            std::slice::from_ref(&x_leaf),
                            Some(std::slice::from_ref(&v)),
                            false,
                            false,
                            true,
                        )?;
                        match raw.into_iter().next().flatten() {
                            Some(d) => d,
                            None => Tensor::zeros_like(&x_leaf)?,
                        }
                    } else {
                        Tensor::zeros_like(&x_leaf)?
                    };
                    let out_val = canon_f64(scalar_f64(&out)?)?;
                    Ok(json!({
                        "out_value": out_val,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown autograd_functional subop '{other}'"
                ))),
            }
        }

        "detect_anomaly_check" => {
            let trigger_nan = opt_bool(payload, "trigger_nan", true)?;
            let run_res = detect_anomaly(true, || -> FireResult<()> {
                if trigger_nan {
                    let x = Tensor::from_f32(&[0.0, 1.0], &[2], device)?.with_requires_grad(true);
                    x.div(&x)?.sum_dims(&[], false)?.backward()
                } else {
                    let x = Tensor::from_f32(&[1.0, 2.0], &[2], device)?.with_requires_grad(true);
                    x.mul(&x)?.sum_dims(&[], false)?.backward()
                }
            });
            Ok(json!({
                "trigger_nan": trigger_nan,
                "detected": run_res.is_err(),
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_nn_autograd_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 6. surf_dist_tails_ops
// ============================================================================

fn eval_transform_impl(tr: &dyn Transform, x: &Tensor) -> FireResult<Value> {
    let y = tr.call(x)?;
    let x_rec = tr.inv(&y)?;
    let (ladj_shape, ladj_vals) = match tr.log_abs_det_jacobian(x, &y) {
        Ok(ladj) => (json!(ladj.dims()), json!(canon_float_vec(&ladj)?)),
        Err(_) => (Value::Null, Value::Null),
    };
    Ok(json!({
        "y_shape": y.dims(),
        "y_values": canon_float_vec(&y)?,
        "x_rec_shape": x_rec.dims(),
        "x_rec_values": canon_float_vec(&x_rec)?,
        "ladj_shape": ladj_shape,
        "ladj_values": ladj_vals,
    }))
}

fn opt_dist_stat(res: FireResult<Tensor>) -> FireResult<Value> {
    let Ok(t) = res else {
        return Ok(Value::Null);
    };
    let vals = extract_f64_values(&t)?;
    if !vals.iter().all(|v| v.is_finite()) {
        return Ok(Value::Null);
    }
    let mut rounded = Vec::with_capacity(vals.len());
    for v in vals {
        rounded.push(canon_f64(v)?);
    }
    Ok(json!({
        "shape": t.dims(),
        "values": rounded,
    }))
}

fn eval_dist_impl(dist: &dyn Distribution, val: &Tensor) -> FireResult<Value> {
    let lp = dist.log_prob(val)?;
    Ok(json!({
        "log_prob": {
            "shape": lp.dims(),
            "values": canon_float_vec(&lp)?,
        },
        "mean": opt_dist_stat(dist.mean())?,
        "variance": opt_dist_stat(dist.variance())?,
        "entropy": opt_dist_stat(dist.entropy())?,
    }))
}

fn eval_surf_dist_tails_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "transform_eval" => {
            let kind = req_str(payload, "kind")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            match kind {
                "softmax" => {
                    let tr = SoftmaxTransform::new();
                    eval_transform_impl(&tr, &x)
                }
                "corr_cholesky" => {
                    let tr = CorrCholeskyTransform::new();
                    eval_transform_impl(&tr, &x)
                }
                "cat" => {
                    let lengths: Vec<usize> = match payload.get("lengths") {
                        Some(v) if !v.is_null() => parse_nonneg_shape(v)?,
                        _ => vec![2, 2],
                    };
                    let loc = scalar_like_val(1.0, x.dtype(), x.device())?;
                    let scale = scalar_like_val(2.0, x.dtype(), x.device())?;
                    let aff = AffineTransform::new(loc, scale, 0)?;
                    let tr = CatTransform::<AnyTransform>::new(
                        vec![ExpTransform::new().into(), aff.into()],
                        -1,
                        lengths,
                    )?;
                    eval_transform_impl(&tr, &x)
                }
                "stack" => {
                    let tr = StackTransform::<AnyTransform>::new(
                        vec![ExpTransform::new().into(), SigmoidTransform::new().into()],
                        -1,
                    )?;
                    eval_transform_impl(&tr, &x)
                }
                "cdf_normal" => {
                    let loc =
                        scalar_like_val(opt_f64(payload, "loc", 0.0)?, x.dtype(), x.device())?;
                    let scale =
                        scalar_like_val(opt_f64(payload, "scale", 1.0)?, x.dtype(), x.device())?;
                    let tr = CumulativeDistributionTransform::from_normal(loc, scale)?;
                    eval_transform_impl(&tr, &x)
                }
                "independent" => {
                    let reint = parse_nonneg_usize(
                        opt_isize(payload, "reinterpreted_batch_ndims", 1)?,
                        "reinterpreted_batch_ndims",
                    )?;
                    let tr = IndependentTransform::new(ExpTransform::new(), reint);
                    eval_transform_impl(&tr, &x)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown transform kind '{other}'"
                ))),
            }
        }

        "dist_eval" => {
            let kind = req_str(payload, "kind")?;
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            match kind {
                "low_rank_mvn" => {
                    let dist = LowRankMultivariateNormal::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "cov_factor")?, device)?,
                        make_typed_tensor(req_field(payload, "cov_diag")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "lkj_cholesky" => {
                    let dim = parse_nonneg_usize(req_isize(payload, "dim")?, "dim")?;
                    let conc_raw = req_field(payload, "concentration")?;
                    let conc = if conc_raw.is_object() {
                        make_typed_tensor(conc_raw, device)?
                    } else {
                        let c_val = parse_float_item(conc_raw, "concentration")?;
                        scalar_like_val(c_val, val.dtype(), val.device())?
                    };
                    let dist = LKJCholesky::new(dim, conc)?;
                    eval_dist_impl(&dist, &val)
                }
                "logistic_normal" => {
                    let dist = LogisticNormal::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "scale")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "kumaraswamy" => {
                    let dist = Kumaraswamy::new(
                        make_typed_tensor(req_field(payload, "concentration1")?, device)?,
                        make_typed_tensor(req_field(payload, "concentration0")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "inverse_gamma" => {
                    let dist = InverseGamma::new(
                        make_typed_tensor(req_field(payload, "concentration")?, device)?,
                        make_typed_tensor(req_field(payload, "rate")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "fisher_snedecor" => {
                    let dist = FisherSnedecor::new(
                        make_typed_tensor(req_field(payload, "df1")?, device)?,
                        make_typed_tensor(req_field(payload, "df2")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "generalized_pareto" => {
                    let dist = GeneralizedPareto::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "scale")?, device)?,
                        make_typed_tensor(req_field(payload, "concentration")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "continuous_bernoulli" => {
                    let dist = ContinuousBernoulli::from_probs(make_typed_tensor(
                        req_field(payload, "probs")?,
                        device,
                    )?)?;
                    eval_dist_impl(&dist, &val)
                }
                "one_hot_cat_st" => {
                    let dist = OneHotCategoricalStraightThrough::from_probs(make_typed_tensor(
                        req_field(payload, "probs")?,
                        device,
                    )?)?;
                    eval_dist_impl(&dist, &val)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown distribution kind '{other}'"
                ))),
            }
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_dist_tails_ops fn '{other}'"
        ))),
    }
}

// ============================================================================
// 7. surf_compile_ops
// ============================================================================

fn parse_usize_dims_param(params: &Value, key: &str, rank: usize) -> FireResult<Vec<usize>> {
    let arr = req_field(params, key)?.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("Compile param '{key}' must be an integer list"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let d = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Compile param '{key}' entries must be integers"))
        })?;
        let d_isize = isize::try_from(d).map_err(|_| {
            FireError::InvalidArgument(format!("Compile param '{key}' entry out of range"))
        })?;
        out.push(validate_dim(d_isize, rank)?);
    }
    Ok(out)
}

fn require_compile_inputs(graph: &str, inputs: &[Tensor], min_count: usize) -> FireResult<()> {
    if inputs.len() < min_count {
        return Err(FireError::InvalidArgument(format!(
            "Compile graph '{graph}' requires at least {min_count} inputs, got {}",
            inputs.len()
        )));
    }
    Ok(())
}

/// Emits the forward Wave 12 IR nodes for `graph` into `gb` given positional `input_ids`.
fn emit_compile_graph_body(
    gb: &mut GraphBuilder,
    graph: &str,
    inputs: &[Tensor],
    input_ids: &[ValueId],
    params: &Value,
) -> FireResult<ValueId> {
    match graph {
        "permute" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let arr = req_field(params, "dims")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("permute requires 'dims' list".into()))?;
            if arr.len() != x.rank() {
                return Err(FireError::InvalidArgument(format!(
                    "permute dims length {} != ndim {}",
                    arr.len(),
                    x.rank()
                )));
            }
            let dims = parse_usize_dims_param(params, "dims", x.rank())?;
            gb.permute(input_ids[0], dims)
        }

        "slice" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let dim = validate_dim(req_isize(params, "dim")?, x.rank())?;
            let dim_len = x.dims()[dim] as isize;
            let raw_start = req_isize(params, "start")?;
            let raw_end = req_isize(params, "end")?;
            let step = opt_isize(params, "step", 1)?;
            if step <= 0 {
                return Err(FireError::InvalidArgument("slice step must be > 0".into()));
            }
            let norm = |raw: isize| -> usize {
                let shifted = if raw < 0 { raw + dim_len } else { raw };
                shifted.clamp(0, dim_len) as usize
            };
            gb.slice(
                input_ids[0],
                dim,
                norm(raw_start),
                norm(raw_end),
                step as usize,
            )
        }

        "select" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let dim = validate_dim(req_isize(params, "dim")?, x.rank())?;
            let dim_len = x.dims()[dim] as isize;
            let raw_idx = req_isize(params, "index")?;
            let resolved = if raw_idx < 0 {
                raw_idx + dim_len
            } else {
                raw_idx
            };
            if resolved < 0 || resolved >= dim_len {
                return Err(FireError::OutOfBounds(format!(
                    "select index {raw_idx} out of bounds for dim {dim} of size {dim_len}"
                )));
            }
            gb.select(input_ids[0], dim, resolved as usize)
        }

        "unsqueeze" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_insertion_dim(req_isize(params, "dim")?, inputs[0].rank())?;
            gb.unsqueeze(input_ids[0], dim)
        }

        "squeeze" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim_opt = match opt_some_isize(params, "dim")? {
                Some(d) => Some(validate_dim(d, inputs[0].rank())?),
                None => None,
            };
            gb.squeeze(input_ids[0], dim_opt)
        }

        "cat" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_dim(opt_isize(params, "dim", 0)?, inputs[0].rank())?;
            gb.cat(input_ids.to_vec(), dim)
        }

        "stack" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_insertion_dim(opt_isize(params, "dim", 0)?, inputs[0].rank())?;
            gb.stack(input_ids.to_vec(), dim)
        }

        "log_softmax" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_dim(opt_isize(params, "dim", -1)?, inputs[0].rank())?;
            gb.log_softmax(input_ids[0], dim)
        }

        "logsumexp" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.logsumexp(input_ids[0], dims, keepdim)
        }

        "amax" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.amax(input_ids[0], dims, keepdim)
        }

        "amin" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.amin(input_ids[0], dims, keepdim)
        }

        "conv3d" => {
            require_compile_inputs(graph, inputs, 2)?;
            let bias_id = if input_ids.len() > 2 {
                Some(input_ids[2])
            } else {
                None
            };
            let stride = parse_nonneg_usize(opt_isize(params, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(params, "padding", 0)?, "padding")?;
            gb.conv3d(
                input_ids[0],
                input_ids[1],
                bias_id,
                [stride; 3],
                [padding; 3],
                [1; 3],
                1,
            )
        }

        "interpolate" => {
            require_compile_inputs(graph, inputs, 1)?;
            let size = parse_positive_shape(req_field(params, "size")?)?;
            if size.len() != 2 {
                return Err(FireError::InvalidArgument(
                    "interpolate size must be [out_h, out_w]".into(),
                ));
            }
            let mode_str = opt_str(params, "mode", "bilinear")?;
            let mode_u8: u8 = match mode_str {
                "nearest" => 0,
                "bilinear" => 1,
                "bicubic" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown interpolate mode '{other}'"
                    )));
                }
            };
            let align_corners = if mode_u8 == 0 {
                false
            } else {
                opt_bool(params, "align_corners", false)?
            };
            gb.interpolate(input_ids[0], size[0], size[1], mode_u8, align_corners)
        }

        "grid_sample" => {
            require_compile_inputs(graph, inputs, 2)?;
            let mode_u8: u8 = match opt_str(params, "mode", "bilinear")? {
                "bilinear" => 0,
                "nearest" => 1,
                "bicubic" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown grid_sample mode '{other}'"
                    )));
                }
            };
            let pad_u8: u8 = match opt_str(params, "padding_mode", "zeros")? {
                "zeros" => 0,
                "border" => 1,
                "reflection" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown grid_sample padding_mode '{other}'"
                    )));
                }
            };
            let align_corners = opt_bool(params, "align_corners", false)?;
            gb.grid_sample(input_ids[0], input_ids[1], mode_u8, pad_u8, align_corners)
        }

        "addcmul" => {
            require_compile_inputs(graph, inputs, 3)?;
            let val = opt_f64(params, "value", 1.0)?;
            gb.addcmul(input_ids[0], input_ids[1], input_ids[2], val)
        }

        // Composed multi-op Wave 12 graphs
        "comp_permute_cat_lse_addcmul" => {
            require_compile_inputs(graph, inputs, 4)?;
            let val = opt_f64(params, "value", 0.5)?;
            let a_p = gb.permute(input_ids[0], vec![0, 2, 1])?;
            let cat_ab = gb.cat(vec![a_p, input_ids[1]], 1)?;
            let lse = gb.logsumexp(cat_ab, vec![2], true)?;
            gb.addcmul(input_ids[2], lse, input_ids[3], val)
        }

        "comp_conv3d_amax" => {
            require_compile_inputs(graph, inputs, 3)?;
            let y = gb.conv3d(
                input_ids[0],
                input_ids[1],
                Some(input_ids[2]),
                [1; 3],
                [0; 3],
                [1; 3],
                1,
            )?;
            gb.amax(y, vec![2, 3], false)
        }

        "comp_interpolate_grid_sample" => {
            require_compile_inputs(graph, inputs, 2)?;
            let up = gb.interpolate(input_ids[0], 4, 4, 1, false)?;
            gb.grid_sample(up, input_ids[1], 0, 0, false)
        }

        "comp_stack_log_softmax_amin" => {
            require_compile_inputs(graph, inputs, 2)?;
            let st = gb.stack(vec![input_ids[0], input_ids[1]], 1)?;
            let st_rank = inputs[0].rank() + 1;
            let ls = gb.log_softmax(st, st_rank - 1)?;
            gb.amin(ls, vec![1], false)
        }

        "comp_slice_select_unsq_sq" => {
            require_compile_inputs(graph, inputs, 1)?;
            let sl = gb.slice(input_ids[0], 1, 1, 4, 2)?;
            let sel = gb.select(sl, 1, 0)?;
            let u = gb.unsqueeze(sel, 1)?;
            gb.squeeze(u, Some(1))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_compile_ops graph '{other}'"
        ))),
    }
}

fn eval_surf_compile_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let graph = opt_str(payload, "graph", "")?;
    let raw_inputs = payload
        .get("inputs")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FireError::InvalidArgument("surf_compile_ops requires non-empty 'inputs' list".into())
        })?;
    if raw_inputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "surf_compile_ops requires non-empty 'inputs' list".into(),
        ));
    }
    let default_params = Value::Object(Map::new());
    let params = match payload.get("params") {
        Some(v) if !v.is_null() => v,
        _ => &default_params,
    };

    let mut inputs = Vec::with_capacity(raw_inputs.len());
    for spec in raw_inputs {
        inputs.push(make_typed_tensor(spec, device)?);
    }
    let input_refs: Vec<&Tensor> = inputs.iter().collect();

    match fn_name {
        "compile_forward" => {
            let mut gb = GraphBuilder::new();
            let input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let out_id = emit_compile_graph_body(&mut gb, graph, &inputs, &input_ids, params)?;
            let ir = gb.finish(out_id)?;
            let compiled = CompiledGraph::compile(ir, device)?;
            let out = compiled.run(&input_refs)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "compile_aot_backward" => {
            // 1. Run compiled forward graph to obtain exact output shape and values.
            let mut fwd_gb = GraphBuilder::new();
            let fwd_input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| fwd_gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let fwd_out_id =
                emit_compile_graph_body(&mut fwd_gb, graph, &inputs, &fwd_input_ids, params)?;
            let fwd_ir = fwd_gb.finish(fwd_out_id)?;
            let compiled_fwd = CompiledGraph::compile(fwd_ir, device)?;
            let out = compiled_fwd.run(&input_refs)?;

            // 2. Build joint scalar-loss graph matching `_weighted_loss(out)` and execute real
            //    `compile_training_graph` AOT backward for all positional user inputs.
            let mut bwd_gb = GraphBuilder::new();
            let bwd_input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| bwd_gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let out_id =
                emit_compile_graph_body(&mut bwd_gb, graph, &inputs, &bwd_input_ids, params)?;

            let mut train_inputs = inputs.clone();
            let loss_id = if out.rank() == 0 {
                out_id
            } else {
                let w = weighted_loss_weights(&out)?;
                let w_id = bwd_gb.input(w.shape().clone(), w.dtype());
                train_inputs.push(w);
                let prod_id = bwd_gb.binary(BinaryOp::Mul, out_id, w_id)?;
                bwd_gb.reduce(ReduceOp::Sum, prod_id, Vec::new(), false)?
            };
            let loss_ir = bwd_gb.finish(loss_id)?;
            let grad_indices: Vec<usize> = (0..inputs.len()).collect();
            let trained = compile_training_graph(loss_ir, grad_indices)?;
            let train_refs: Vec<&Tensor> = train_inputs.iter().collect();
            let (loss_t, grads_opt, _report) = trained.run_step(&train_refs)?;

            let mut grads = Vec::with_capacity(inputs.len());
            for (idx, g_opt) in grads_opt.into_iter().take(inputs.len()).enumerate() {
                let g = g_opt.ok_or_else(|| {
                    FireError::BackendError(format!(
                        "compile_aot_backward missing gradient for input {idx}"
                    ))
                })?;
                grads.push(canon_float_vec(&g)?);
            }
            let loss_val = canon_f64(scalar_f64(&loss_t)?)?;
            Ok(json!({
                "loss": loss_val,
                "out_shape": out.dims(),
                "out_values": canon_float_vec(&out)?,
                "grads": grads,
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_compile_ops fn '{other}'"
        ))),
    }
}
