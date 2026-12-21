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

mod compile_graph;
mod inplace_nn_dist_compile;
mod types_math_algebra;

use fire_tensor::ops::complex_fft::complex;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::Value;

use super::{make_tensor, opt_bool, req_field};

#[inline]
fn canon_f64_raw(v: f64) -> f64 {
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    if r.abs() < 1e-6 {
        0.0
    } else {
        r
    }
}

pub(super) fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    Ok(canon_f64_raw(v))
}

pub(super) fn extract_f64_values(t: &Tensor) -> FireResult<Vec<f64>> {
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

pub(super) fn canon_float_vec(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = extract_f64_values(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

pub(super) fn scalar_f64(t: &Tensor) -> FireResult<f64> {
    let vals = extract_f64_values(t)?;
    vals.first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Expected non-empty scalar tensor".into()))
}

pub(super) fn want_backward(payload: &Value) -> FireResult<bool> {
    if payload.get("backward").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "backward", false)
    } else {
        opt_bool(payload, "grad", false)
    }
}

pub(super) fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

pub(super) fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

pub(super) fn opt_some_f64(obj: &Value, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

pub(super) fn parse_nonneg_shape(val: &Value) -> FireResult<Vec<usize>> {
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

pub(super) fn parse_positive_shape(val: &Value) -> FireResult<Vec<usize>> {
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

pub(super) fn validate_dim(dim: isize, rank: usize) -> FireResult<usize> {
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

pub(super) fn validate_insertion_dim(dim: isize, rank: usize) -> FireResult<usize> {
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

pub(super) fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
}

pub(super) fn parse_float_item(v: &Value, label: &str) -> FireResult<f64> {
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

pub(super) fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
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
pub(super) fn weighted_loss_weights(out: &Tensor) -> FireResult<Tensor> {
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

pub(super) fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = weighted_loss_weights(out)?;
    out.mul(&w)?.sum_dims(&[], false)
}

pub(super) fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

pub(super) fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_float_vec(&g)
}

pub(super) fn scalar_like_val(val: f64, dtype: DType, device: Device) -> FireResult<Tensor> {
    Tensor::full_with_dtype(&[], val, dtype, device)
}

/// Routes all 7 Wave 12 (`surface_gpu_compile`) contract operations to their canonical handlers.
pub fn dispatch_surface_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "surf_types_init_ops" => types_math_algebra::eval_surf_types_init_ops(payload, device),
        "surf_math_reduce_ops" => types_math_algebra::eval_surf_math_reduce_ops(payload, device),
        "surf_algebra_ops" => types_math_algebra::eval_surf_algebra_ops(payload, device),
        "surf_inplace_ops" => inplace_nn_dist_compile::eval_surf_inplace_ops(payload, device),
        "surf_nn_autograd_ops" => {
            inplace_nn_dist_compile::eval_surf_nn_autograd_ops(payload, device)
        }
        "surf_dist_tails_ops" => inplace_nn_dist_compile::eval_surf_dist_tails_ops(payload, device),
        "surf_compile_ops" => inplace_nn_dist_compile::eval_surf_compile_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown surface op: {other}"))),
    }
}
