#![forbid(unsafe_code)]
//! Wave 11 (`dropin_completeness`) HTTP/CLI parity evaluator handling all 7 `dropin_*` ops
//! matching `scripts/pytorch_oracle_dropin_ops.py` 1-to-1:
//! - `dropin_ergonomics_ops`
//! - `dropin_stats_math_ops`
//! - `dropin_scatter_blas_ops`
//! - `dropin_linalg_ops`
//! - `dropin_tails_ops`
//! - `dropin_nn_optim_ops`
//! - `dropin_dist_sparse_ops`

mod tails_nn_dist_sparse;
mod tensor_stats_scatter_linalg;

use fire_tensor::ops::complex_fft::{complex, imag, real};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::Value;

use super::{make_tensor, parse_shape, req_field};

#[inline]
pub(super) fn canon_f64_raw(v: f64) -> f64 {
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

pub(super) fn canon_complex(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = real(t)?;
    let im = imag(t)?;
    Ok((canon_float_vec(&re)?, canon_float_vec(&im)?))
}

pub(super) fn to_bool_values(t: &Tensor) -> FireResult<Vec<bool>> {
    if t.dtype() == DType::Bool {
        t.to_bool_vec()
    } else {
        t.to_dtype(DType::Bool)?.to_bool_vec()
    }
}

/// Seed `91.0` deterministic weighted loss matching `pytorch_oracle_dropin_ops.py::_weighted_loss`.
///
/// Crucially returns `out` unchanged for 0-D scalars to match PyTorch's `if out.ndim == 0: return out`.
pub(super) fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let numel = out.numel();
    let w = if out.dtype() == DType::F64 {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin());
        }
        Tensor::from_f64(&vals, out.dims(), out.device())?
    } else {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin() as f32);
        }
        let wf = Tensor::from_f32(&vals, out.dims(), out.device())?;
        if wf.dtype() == out.dtype() {
            wf
        } else {
            wf.to_dtype(out.dtype())?
        }
    };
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

pub(super) fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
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

fn parse_dtype(name: &str) -> FireResult<DType> {
    match name {
        "f32" => Ok(DType::F32),
        "f64" => Ok(DType::F64),
        "i32" => Ok(DType::I32),
        "i64" => Ok(DType::I64),
        "i8" => Ok(DType::I8),
        "u8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        other => Err(FireError::DTypeMismatch(format!(
            "Unsupported dtype '{other}'"
        ))),
    }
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
    v.as_f64().ok_or_else(|| {
        FireError::InvalidArgument(format!("{label}: expected number or special float string"))
    })
}

fn make_complex_tensor(spec: &Value, dt: &str, device: Device) -> FireResult<Tensor> {
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let numel = checked_numel(&shape)?;
    let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
    })?;
    let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
    })?;
    if re_arr.len() != im_arr.len() {
        return Err(FireError::InvalidArgument(
            "Complex spec requires matching real and imag lists".into(),
        ));
    }
    if re_arr.len() != numel {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {numel} complex elements, got {}",
            re_arr.len()
        )));
    }
    if dt == "complex128" {
        let mut re_vals = Vec::with_capacity(numel);
        let mut im_vals = Vec::with_capacity(numel);
        for item in re_arr {
            re_vals.push(parse_float_item(item, "complex real")?);
        }
        for item in im_arr {
            im_vals.push(parse_float_item(item, "complex imag")?);
        }
        let re_t = Tensor::from_f64(&re_vals, &shape, device)?;
        let im_t = Tensor::from_f64(&im_vals, &shape, device)?;
        complex(&re_t, &im_t)
    } else {
        let mut re_vals = Vec::with_capacity(numel);
        let mut im_vals = Vec::with_capacity(numel);
        for item in re_arr {
            re_vals.push(parse_float_item(item, "complex real")? as f32);
        }
        for item in im_arr {
            im_vals.push(parse_float_item(item, "complex imag")? as f32);
        }
        let re_t = Tensor::from_f32(&re_vals, &shape, device)?;
        let im_t = Tensor::from_f32(&im_vals, &shape, device)?;
        complex(&re_t, &im_t)
    }
}

pub(super) fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let dt_opt = match spec.get("dtype") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| FireError::DTypeMismatch("Field 'dtype' must be a string".into()))?,
        ),
    };

    if let Some(dt @ ("complex64" | "complex128")) = dt_opt {
        return make_complex_tensor(spec, dt, device);
    }

    let mut t = if let Some(arr) = spec.get("data").and_then(Value::as_array) {
        if arr.iter().any(Value::is_string) {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(parse_float_item(item, "data")? as f32);
            }
            Tensor::from_f32(&vals, &shape, device)?
        } else {
            make_tensor(spec, device, false)?
        }
    } else {
        make_tensor(spec, device, false)?
    };

    if let Some(dt_str) = dt_opt {
        let target = parse_dtype(dt_str)?;
        if t.dtype() != target {
            t = t.to_dtype(target)?;
        }
    }
    Ok(t)
}

pub(super) fn parse_signed_array(val: &Value, name: &str) -> FireResult<Vec<isize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{name}' elements must be integers"))
        })?;
        out.push(isize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Field '{name}' element {n} out of isize range"))
        })?);
    }
    Ok(out)
}

/// Dispatches all 7 Wave 11 (`dropin_completeness`) parity evaluation ops.
pub(crate) fn dispatch_dropin_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "dropin_ergonomics_ops" => {
            tensor_stats_scatter_linalg::eval_dropin_ergonomics_ops(payload, device)
        }
        "dropin_stats_math_ops" => {
            tensor_stats_scatter_linalg::eval_dropin_stats_math_ops(payload, device)
        }
        "dropin_scatter_blas_ops" => {
            tensor_stats_scatter_linalg::eval_dropin_scatter_blas_ops(payload, device)
        }
        "dropin_linalg_ops" => tensor_stats_scatter_linalg::eval_dropin_linalg_ops(payload, device),
        "dropin_tails_ops" => tails_nn_dist_sparse::eval_dropin_tails_ops(payload, device),
        "dropin_nn_optim_ops" => tails_nn_dist_sparse::eval_dropin_nn_optim_ops(payload, device),
        "dropin_dist_sparse_ops" => {
            tails_nn_dist_sparse::eval_dropin_dist_sparse_ops(payload, device)
        }
        other => Err(FireError::UnknownOp(format!("Unknown Wave 11 op: {other}"))),
    }
}
