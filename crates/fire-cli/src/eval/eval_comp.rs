//! Wave 10 (`complementary_math`) HTTP/CLI parity evaluator handling all 7 `comp_*` contract ops:
//! - `comp_special_ops`
//! - `comp_windows_ops`
//! - `comp_distance_search_grid_ops`
//! - `comp_scan_calc_ops`
//! - `comp_bitwise_layout_ops`
//! - `comp_complex_linalg_ops`
//! - `comp_masked_ops`

mod linalg_masked_gpu;
mod special_math_tensor;

use fire_tensor::ops::complex_fft::complex;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::Value;

use super::{canon_tensor, make_tensor, parse_shape, req_field};

/// Seed `91.0` deterministic weighted loss matching `pytorch_oracle_comp_ops.py::_weighted_loss`.
fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let w_f32 = Tensor::deterministic_sin(out.dims(), 91.0, 1.0, out.device())?;
    let w = if w_f32.dtype() == out.dtype() {
        w_f32
    } else {
        w_f32.to_dtype(out.dtype())?
    };
    let prod = out.mul(&w)?;
    if prod.rank() == 0 {
        Ok(prod)
    } else {
        prod.sum_dims(&[], false)
    }
}

pub(super) fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

pub(super) fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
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

pub(super) fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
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

pub(super) fn make_complex_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let numel = checked_numel(&shape)?;
    let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex tensor spec requires 'real' array".into())
    })?;
    let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex tensor spec requires 'imag' array".into())
    })?;
    if re_arr.len() != im_arr.len() {
        return Err(FireError::InvalidArgument(
            "Complex tensor spec requires matching 'real' and 'imag' lists".into(),
        ));
    }
    if re_arr.len() != numel {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {numel} complex elements, got {}",
            re_arr.len()
        )));
    }
    let is_c128 = spec.get("dtype").and_then(Value::as_str) == Some("complex128");
    if is_c128 {
        let mut re = Vec::with_capacity(numel);
        let mut im = Vec::with_capacity(numel);
        for (rv, iv) in re_arr.iter().zip(im_arr.iter()) {
            re.push(rv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'real' values must be numbers".into())
            })?);
            im.push(iv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'imag' values must be numbers".into())
            })?);
        }
        let rt = Tensor::from_f64(&re, &shape, device)?;
        let it = Tensor::from_f64(&im, &shape, device)?;
        complex(&rt, &it)
    } else {
        let mut re = Vec::with_capacity(numel);
        let mut im = Vec::with_capacity(numel);
        for (rv, iv) in re_arr.iter().zip(im_arr.iter()) {
            re.push(rv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'real' values must be numbers".into())
            })? as f32);
            im.push(iv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'imag' values must be numbers".into())
            })? as f32);
        }
        let rt = Tensor::from_f32(&re, &shape, device)?;
        let it = Tensor::from_f32(&im, &shape, device)?;
        complex(&rt, &it)
    }
}

pub(super) fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let dt_str =
        match spec.get("dtype") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_str().ok_or_else(|| {
                FireError::InvalidArgument("Field 'dtype' must be a string".into())
            })?),
        };
    if matches!(dt_str, Some("complex64" | "complex128")) {
        return make_complex_tensor(spec, device);
    }
    if dt_str == Some("f64") {
        if let Some(arr) = spec.get("data").and_then(Value::as_array) {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} f64 elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(item.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("Tensor data must contain numbers".into())
                })?);
            }
            return Tensor::from_f64(&vals, &shape, device);
        }
    }
    if dt_str == Some("i64") {
        if let Some(arr) = spec
            .get("i32_data")
            .or_else(|| spec.get("data"))
            .and_then(Value::as_array)
        {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} i64 elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("Integer tensor data must contain integers".into())
                })?);
            }
            return Tensor::from_i64(&vals, &shape, device);
        }
    }
    let t = make_tensor(spec, device, false)?;
    match dt_str {
        None => Ok(t),
        Some(name) => {
            let target = parse_dtype(name)?;
            if t.dtype() == target {
                Ok(t)
            } else {
                t.to_dtype(target)
            }
        }
    }
}

/// Dispatches all 7 Wave 10 (`complementary_math`) contract operations.
pub fn dispatch_comp_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "comp_special_ops" => special_math_tensor::eval_comp_special_ops(payload, device),
        "comp_windows_ops" => special_math_tensor::eval_comp_windows_ops(payload, device),
        "comp_distance_search_grid_ops" => {
            special_math_tensor::eval_comp_distance_search_grid_ops(payload, device)
        }
        "comp_scan_calc_ops" => special_math_tensor::eval_comp_scan_calc_ops(payload, device),
        "comp_bitwise_layout_ops" => {
            special_math_tensor::eval_comp_bitwise_layout_ops(payload, device)
        }
        "comp_complex_linalg_ops" => {
            linalg_masked_gpu::eval_comp_complex_linalg_ops(payload, device)
        }
        "comp_masked_ops" => linalg_masked_gpu::eval_comp_masked_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown Wave 10 op: {other}"))),
    }
}
