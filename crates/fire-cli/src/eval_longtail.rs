#![forbid(unsafe_code)]
//! Long-tail parity evaluation dispatcher and shared tensor/JSON helpers for all 26 `lt_*`
//! operations, executed directly on the real Fire Rust crates (`fire-types`, `fire-tensor`,
//! `fire-nn`, `fire-optim`, `fire-data`, `fire-distributed`, `fire-export`, `fire-func`,
//! `fire-backend`).

mod data_dist_gpu;
mod dtypes_storage_autograd;
mod moe_nn_ops;
mod tensor_views_inplace_ops;

use fire_tensor::ops::complex_fft::complex;
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::Value;

use data_dist_gpu::{
    eval_lt_data_samplers, eval_lt_dist_moe, eval_lt_gpu_native_ops, eval_lt_pin_memory,
    eval_lt_profiler_schedule, eval_lt_testing_assert_close,
};
use dtypes_storage_autograd::{
    eval_lt_dtype_cast, eval_lt_forward_ad, eval_lt_iinfo, eval_lt_int16_ops,
    eval_lt_post_accumulate_hook, eval_lt_retain_grad, eval_lt_safetensors_u_dtypes,
};
use moe_nn_ops::{
    eval_lt_grouped_mm, eval_lt_linear_cross_entropy, eval_lt_max_pool_with_indices,
    eval_lt_nn_longtail,
};
use tensor_views_inplace_ops::{
    eval_lt_ger, eval_lt_hardshrink, eval_lt_inplace_ext, eval_lt_kron, eval_lt_matrix_sqrth,
    eval_lt_msort, eval_lt_renorm, eval_lt_tensor_views, eval_lt_view_mutators,
};

/// Dispatches all 26 Wave 13 `lt_*` operations. Returns `None` if `op` is not a Wave 13 op.
pub fn try_eval_longtail(op: &str, payload: &Value, device: Device) -> Option<FireResult<Value>> {
    match op {
        "lt_dtype_cast" => Some(eval_lt_dtype_cast(payload, device)),
        "lt_iinfo" => Some(eval_lt_iinfo(payload)),
        "lt_int16_ops" => Some(eval_lt_int16_ops(payload, device)),
        "lt_safetensors_u_dtypes" => Some(eval_lt_safetensors_u_dtypes(payload, device)),
        "lt_kron" => Some(eval_lt_kron(payload, device)),
        "lt_ger" => Some(eval_lt_ger(payload, device)),
        "lt_msort" => Some(eval_lt_msort(payload, device)),
        "lt_renorm" => Some(eval_lt_renorm(payload, device)),
        "lt_hardshrink" => Some(eval_lt_hardshrink(payload, device)),
        "lt_matrix_sqrth" => Some(eval_lt_matrix_sqrth(payload, device)),
        "lt_retain_grad" => Some(eval_lt_retain_grad(payload, device)),
        "lt_post_accumulate_hook" => Some(eval_lt_post_accumulate_hook(payload, device)),
        "lt_tensor_views" => Some(eval_lt_tensor_views(payload, device)),
        "lt_view_mutators" => Some(eval_lt_view_mutators(payload, device)),
        "lt_inplace_ext" => Some(eval_lt_inplace_ext(payload, device)),
        "lt_grouped_mm" => Some(eval_lt_grouped_mm(payload, device)),
        "lt_linear_cross_entropy" => Some(eval_lt_linear_cross_entropy(payload, device)),
        "lt_max_pool_with_indices" => Some(eval_lt_max_pool_with_indices(payload, device)),
        "lt_nn_longtail" => Some(eval_lt_nn_longtail(payload, device)),
        "lt_data_samplers" => Some(eval_lt_data_samplers(payload)),
        "lt_dist_moe" => Some(eval_lt_dist_moe(payload, device)),
        "lt_forward_ad" => Some(eval_lt_forward_ad(payload, device)),
        "lt_profiler_schedule" => Some(eval_lt_profiler_schedule(payload)),
        "lt_testing_assert_close" => Some(eval_lt_testing_assert_close(payload, device)),
        "lt_pin_memory" => Some(eval_lt_pin_memory(payload)),
        "lt_gpu_native_ops" => Some(eval_lt_gpu_native_ops(payload, device)),
        _ => None,
    }
}

pub(super) fn canon_dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "float64",
        DType::F32 => "float32",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F8E4M3Fn => "float8_e4m3fn",
        DType::F8E5M2 => "float8_e5m2",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
        DType::I64 => "int64",
        DType::I32 => "int32",
        DType::I16 => "int16",
        DType::I8 => "int8",
        DType::U64 => "uint64",
        DType::U32 => "uint32",
        DType::U16 => "uint16",
        DType::U8 => "uint8",
        DType::Bool => "bool",
    }
}

fn parse_dtype_name(raw: &str) -> Option<DType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "float64" | "f64" | "double" => Some(DType::F64),
        "float32" | "f32" | "float" => Some(DType::F32),
        "float16" | "f16" | "half" => Some(DType::F16),
        "bfloat16" | "bf16" => Some(DType::BF16),
        "float8_e4m3fn" | "f8e4m3fn" | "f8e4m3" | "f8_e4m3" => Some(DType::F8E4M3Fn),
        "float8_e5m2" | "f8e5m2" | "f8_e5m2" => Some(DType::F8E5M2),
        "complex64" | "c64" | "cfloat" => Some(DType::Complex64),
        "complex128" | "c128" | "cdouble" => Some(DType::Complex128),
        "int64" | "i64" | "long" => Some(DType::I64),
        "int32" | "i32" | "int" => Some(DType::I32),
        "int16" | "i16" | "short" => Some(DType::I16),
        "int8" | "i8" => Some(DType::I8),
        "uint64" | "u64" => Some(DType::U64),
        "uint32" | "u32" => Some(DType::U32),
        "uint16" | "u16" => Some(DType::U16),
        "uint8" | "u8" => Some(DType::U8),
        "bool" => Some(DType::Bool),
        _ => None,
    }
}

pub(super) fn resolve_dtype_val(val: Option<&Value>, invalid_as_arg: bool) -> FireResult<DType> {
    let make_err = |msg: String| {
        if invalid_as_arg {
            FireError::InvalidArgument(msg)
        } else {
            FireError::DTypeMismatch(msg)
        }
    };
    let Some(s) = val.and_then(Value::as_str) else {
        return Err(make_err(format!(
            "Dtype name must be a string, got {val:?}"
        )));
    };
    parse_dtype_name(s).ok_or_else(|| make_err(format!("Unknown dtype '{s}'")))
}

pub(super) fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

pub(super) fn canon_tensor_f64(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = t.to_f64_vec()?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

pub(super) fn canon_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = canon_tensor_f64(&t.real()?)?;
    let im = canon_tensor_f64(&t.imag()?)?;
    Ok((re, im))
}

pub(super) fn serialize_values(t: &Tensor) -> FireResult<Vec<Value>> {
    match t.dtype() {
        DType::Bool => Ok(t.to_bool_vec()?.into_iter().map(Value::Bool).collect()),
        DType::U64 => Ok(t.to_u64_vec()?.into_iter().map(Value::from).collect()),
        DType::U32 => Ok(t
            .to_u32_vec()?
            .into_iter()
            .map(|v| Value::from(u64::from(v)))
            .collect()),
        DType::U16 => Ok(t
            .to_u16_vec()?
            .into_iter()
            .map(|v| Value::from(u64::from(v)))
            .collect()),
        DType::U8 => Ok(t
            .to_bytes()?
            .into_iter()
            .map(|v| Value::from(u64::from(v)))
            .collect()),
        DType::I64 => Ok(t.to_i64_vec()?.into_iter().map(Value::from).collect()),
        DType::I32 => Ok(t
            .to_i32_vec()?
            .into_iter()
            .map(|v| Value::from(i64::from(v)))
            .collect()),
        DType::I16 => Ok(t
            .to_i16_vec()?
            .into_iter()
            .map(|v| Value::from(i64::from(v)))
            .collect()),
        DType::I8 => Ok(t
            .to_i8_vec()?
            .into_iter()
            .map(|v| Value::from(i64::from(v)))
            .collect()),
        dt if dt.is_floating_point() => {
            Ok(canon_tensor_f64(t)?.into_iter().map(Value::from).collect())
        }
        other => Err(FireError::DTypeMismatch(format!(
            "serialize_values does not support dtype {other}"
        ))),
    }
}

pub(super) fn i128_to_json(v: i128) -> FireResult<Value> {
    if v < 0 {
        i64::try_from(v)
            .map(Value::from)
            .map_err(|_| FireError::InvalidArgument(format!("Integer {v} out of i64 range")))
    } else {
        u64::try_from(v)
            .map(Value::from)
            .map_err(|_| FireError::InvalidArgument(format!("Integer {v} out of u64 range")))
    }
}

pub(super) fn req_field<'a>(obj: &'a Value, key: &str) -> FireResult<&'a Value> {
    obj.get(key)
        .ok_or_else(|| FireError::InvalidArgument(format!("Missing required field '{key}'")))
}

pub(super) fn req_str<'a>(obj: &'a Value, key: &str) -> FireResult<&'a str> {
    req_field(obj, key)?
        .as_str()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string")))
}

pub(super) fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

pub(super) fn req_i64(obj: &Value, key: &str) -> FireResult<i64> {
    req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer")))
}

pub(super) fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

pub(super) fn req_isize(obj: &Value, key: &str) -> FireResult<isize> {
    let n = req_i64(obj, key)?;
    isize::try_from(n)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{key}' out of isize range")))
}

pub(super) fn opt_isize(obj: &Value, key: &str, default: isize) -> FireResult<isize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            isize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' out of isize range"))
            })
        }
    }
}

pub(super) fn opt_some_isize(obj: &Value, key: &str) -> FireResult<Option<isize>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            isize::try_from(n).map(Some).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' out of isize range"))
            })
        }
    }
}

pub(super) fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

pub(super) fn opt_f64(obj: &Value, key: &str, default: f64) -> FireResult<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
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

pub(super) fn opt_bool(obj: &Value, key: &str, default: bool) -> FireResult<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a boolean"))),
    }
}

pub(super) fn want_backward(payload: &Value) -> FireResult<bool> {
    if payload.get("backward").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "backward", false)
    } else {
        opt_bool(payload, "grad", false)
    }
}

pub(super) fn parse_shape(val: &Value) -> FireResult<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Shape must be an array".into()))?;
    let mut dims = Vec::with_capacity(arr.len());
    for d in arr {
        let n = d.as_u64().ok_or_else(|| {
            FireError::InvalidArgument("Shape dim must be a non-negative integer".into())
        })?;
        let sz = usize::try_from(n)
            .map_err(|_| FireError::InvalidArgument("Shape dim overflows usize".into()))?;
        dims.push(sz);
    }
    Ok(dims)
}

fn checked_numel(shape: &[usize]) -> FireResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))
    })
}

fn parse_special_float(v: &Value) -> FireResult<f64> {
    if let Some(n) = v.as_f64() {
        return Ok(n);
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "nan" => Ok(f64::NAN),
            "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
            "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
            other => Err(FireError::InvalidArgument(format!(
                "Unsupported special_data token: '{other}'"
            ))),
        };
    }
    Err(FireError::InvalidArgument(format!(
        "Unsupported special_data token: {v}"
    )))
}

fn parse_i64_or_f64_trunc(v: &Value) -> FireResult<i64> {
    if let Some(n) = v.as_i64() {
        Ok(n)
    } else if let Some(u) = v.as_u64() {
        Ok(u as i64)
    } else if let Some(f) = v.as_f64() {
        Ok(f as i64)
    } else if let Some(b) = v.as_bool() {
        Ok(i64::from(b))
    } else {
        Err(FireError::InvalidArgument(format!(
            "Expected numeric value, got {v}"
        )))
    }
}

fn parse_u64_or_f64_trunc(v: &Value) -> FireResult<u64> {
    if let Some(u) = v.as_u64() {
        Ok(u)
    } else if let Some(n) = v.as_i64() {
        Ok(n as u64)
    } else if let Some(f) = v.as_f64() {
        Ok(f as u64)
    } else if let Some(b) = v.as_bool() {
        Ok(u64::from(b))
    } else {
        Err(FireError::InvalidArgument(format!(
            "Expected numeric value, got {v}"
        )))
    }
}

pub(super) fn tensor_from_json_values(
    arr: &[Value],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let numel = checked_numel(shape)?;
    if arr.len() != numel {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {numel} values for shape {shape:?}, got {}",
            arr.len()
        )));
    }
    match dtype {
        DType::F64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected float value, got {v}"))
                })?);
            }
            Tensor::from_f64(&vals, shape, device)
        }
        DType::F32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected float value, got {v}"))
                })? as f32);
            }
            Tensor::from_f32(&vals, shape, device)
        }
        DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected float value, got {v}"))
                })? as f32);
            }
            Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
        }
        DType::I64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_i64_or_f64_trunc(v)?);
            }
            Tensor::from_i64(&vals, shape, device)
        }
        DType::I32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_i64_or_f64_trunc(v)? as i32);
            }
            Tensor::from_i32(&vals, shape, device)
        }
        DType::I16 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_i64_or_f64_trunc(v)? as i16);
            }
            Tensor::from_i16(&vals, shape, device)
        }
        DType::I8 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_i64_or_f64_trunc(v)? as i8);
            }
            Tensor::from_i8(&vals, shape, device)
        }
        DType::U64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_u64_or_f64_trunc(v)?);
            }
            Tensor::from_u64(&vals, shape, device)
        }
        DType::U32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_u64_or_f64_trunc(v)? as u32);
            }
            Tensor::from_u32(&vals, shape, device)
        }
        DType::U16 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_u64_or_f64_trunc(v)? as u16);
            }
            Tensor::from_u16(&vals, shape, device)
        }
        DType::U8 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(parse_u64_or_f64_trunc(v)? as u8);
            }
            Tensor::from_bytes(&vals, shape, DType::U8, device)
        }
        DType::Bool => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let b = if let Some(b) = v.as_bool() {
                    b
                } else if let Some(n) = v.as_i64() {
                    n != 0
                } else if let Some(u) = v.as_u64() {
                    u != 0
                } else if let Some(f) = v.as_f64() {
                    f != 0.0
                } else {
                    return Err(FireError::InvalidArgument(format!(
                        "Expected bool/numeric value, got {v}"
                    )));
                };
                vals.push(b);
            }
            Tensor::from_bool(&vals, shape, device)
        }
        DType::Complex64 | DType::Complex128 => Err(FireError::InvalidArgument(
            "Complex tensor requires 'real' and 'imag' lists".into(),
        )),
    }
}

pub(super) fn make_lt_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    make_lt_tensor_with_default(spec, device, None)
}

pub(super) fn make_lt_tensor_with_default(
    spec: &Value,
    device: Device,
    default_dtype: Option<DType>,
) -> FireResult<Tensor> {
    if !spec.is_object() {
        return Err(FireError::InvalidArgument(
            "Tensor spec must be a JSON object".into(),
        ));
    }
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let numel = checked_numel(&shape)?;

    let explicit_dt = match spec.get("dtype") {
        None | Some(Value::Null) => default_dtype,
        Some(v) => Some(resolve_dtype_val(Some(v), false)?),
    };

    if matches!(explicit_dt, Some(DType::Complex64 | DType::Complex128)) {
        let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
            FireError::InvalidArgument("Complex tensor spec requires 'real' list".into())
        })?;
        let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
            FireError::InvalidArgument("Complex tensor spec requires 'imag' list".into())
        })?;
        if re_arr.len() != numel || im_arr.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Expected {numel} complex elements, got ({}, {})",
                re_arr.len(),
                im_arr.len()
            )));
        }
        let real_dt = match explicit_dt {
            Some(DType::Complex128) => DType::F64,
            _ => DType::F32,
        };
        let re_t = tensor_from_json_values(re_arr, &shape, real_dt, device)?;
        let im_t = tensor_from_json_values(im_arr, &shape, real_dt, device)?;
        return complex(&re_t, &im_t);
    }

    if let Some(raw_val) = spec.get("special_data") {
        let raw = raw_val
            .as_array()
            .ok_or_else(|| FireError::ShapeMismatch("special_data must be an array".into()))?;
        if raw.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Expected {numel} special_data elements, got {}",
                raw.len()
            )));
        }
        let mut vals = Vec::with_capacity(numel);
        for v in raw {
            vals.push(parse_special_float(v)?);
        }
        let dt = explicit_dt.unwrap_or(DType::F32);
        return if dt == DType::F64 {
            Tensor::from_f64(&vals, &shape, device)
        } else {
            let f32s: Vec<f32> = vals.into_iter().map(|x| x as f32).collect();
            let t = Tensor::from_f32(&f32s, &shape, device)?;
            if dt == DType::F32 {
                Ok(t)
            } else {
                t.to_dtype(dt)
            }
        };
    }

    if let Some(raw_val) = spec.get("values") {
        let raw = raw_val
            .as_array()
            .ok_or_else(|| FireError::ShapeMismatch("values must be an array".into()))?;
        let dt = explicit_dt.unwrap_or(DType::F32);
        return tensor_from_json_values(raw, &shape, dt, device);
    }

    if let Some(arr) = spec.get("bool_data").and_then(Value::as_array) {
        let t = tensor_from_json_values(arr, &shape, DType::Bool, device)?;
        return match explicit_dt {
            Some(dt) if dt != DType::Bool => t.to_dtype(dt),
            _ => Ok(t),
        };
    }

    if let Some(arr) = spec.get("i32_data").and_then(Value::as_array) {
        let t = tensor_from_json_values(arr, &shape, DType::I32, device)?;
        return match explicit_dt {
            Some(dt) if dt != DType::I32 => t.to_dtype(dt),
            _ => Ok(t),
        };
    }

    if let Some(arr) = spec.get("data").and_then(Value::as_array) {
        let dt = explicit_dt.unwrap_or(DType::F32);
        return tensor_from_json_values(arr, &shape, dt, device);
    }

    let t = crate::eval::make_tensor(spec, device, false)?;
    match explicit_dt {
        Some(dt) if dt != t.dtype() => t.to_dtype(dt),
        _ => Ok(t),
    }
}

pub(super) fn make_i32_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    crate::eval::make_tensor(spec, device, true)
}

pub(super) fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let numel = out.numel();
    let mut w_vals = Vec::with_capacity(numel);
    for i in 0..numel {
        w_vals.push(((i as f64 + 1.0) * 0.37 + 91.0 * 1.13).sin());
    }
    let weight = if out.dtype() == DType::F64 {
        Tensor::from_f64(&w_vals, out.dims(), out.device())?
    } else {
        let w32: Vec<f32> = w_vals.into_iter().map(|v| v as f32).collect();
        let t = Tensor::from_f32(&w32, out.dims(), out.device())?;
        if out.dtype() == DType::F32 {
            t
        } else {
            t.to_dtype(out.dtype())?
        }
    };
    out.mul(&weight)?.sum_dims(&[], false)
}

pub(super) fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let mut w_re_f64 = Vec::with_capacity(numel);
    let mut w_im_f64 = Vec::with_capacity(numel);
    for i in 0..numel {
        let angle = (i as f64 + 1.0) * 0.37 + 91.0 * 1.13;
        w_re_f64.push(angle.sin());
        w_im_f64.push(angle.cos());
    }
    let (w_re, w_im) = if out.dtype() == DType::Complex128 {
        (
            Tensor::from_f64(&w_re_f64, out.dims(), out.device())?,
            Tensor::from_f64(&w_im_f64, out.dims(), out.device())?,
        )
    } else {
        let r32: Vec<f32> = w_re_f64.into_iter().map(|v| v as f32).collect();
        let i32_f: Vec<f32> = w_im_f64.into_iter().map(|v| v as f32).collect();
        (
            Tensor::from_f32(&r32, out.dims(), out.device())?,
            Tensor::from_f32(&i32_f, out.dims(), out.device())?,
        )
    };
    out.real()?
        .mul(&w_re)?
        .add(&out.imag()?.mul(&w_im)?)?
        .sum_dims(&[], false)
}

pub(super) fn validate_dim_signed(dim: isize, rank: usize) -> FireResult<usize> {
    let r = rank as isize;
    if rank == 0 || dim < -r || dim >= r {
        return Err(FireError::InvalidArgument(format!(
            "Dimension {dim} out of range for rank {rank}"
        )));
    }
    Ok(if dim < 0 {
        (dim + r) as usize
    } else {
        dim as usize
    })
}

pub(super) fn parse_usize_tuple<const N: usize>(
    val: Option<&Value>,
    default_elem: usize,
) -> FireResult<[usize; N]> {
    match val {
        None | Some(Value::Null) => Ok([default_elem; N]),
        Some(v) => {
            if let Some(n) = v.as_u64() {
                let sz = usize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("Tuple integer overflows usize".into())
                })?;
                return Ok([sz; N]);
            }
            if let Some(arr) = v.as_array() {
                if arr.len() == 1 {
                    let n = arr[0].as_u64().ok_or_else(|| {
                        FireError::InvalidArgument(
                            "Tuple elements must be non-negative ints".into(),
                        )
                    })?;
                    let sz = usize::try_from(n).map_err(|_| {
                        FireError::InvalidArgument("Tuple integer overflows usize".into())
                    })?;
                    return Ok([sz; N]);
                }
                if arr.len() == N {
                    let mut out = [0usize; N];
                    for (slot, item) in out.iter_mut().zip(arr.iter()) {
                        let n = item.as_u64().ok_or_else(|| {
                            FireError::InvalidArgument(
                                "Tuple elements must be non-negative ints".into(),
                            )
                        })?;
                        *slot = usize::try_from(n).map_err(|_| {
                            FireError::InvalidArgument("Tuple integer overflows usize".into())
                        })?;
                    }
                    return Ok(out);
                }
            }
            Err(FireError::InvalidArgument(format!(
                "Expected int or {N}-tuple of non-negative ints, got {v}"
            )))
        }
    }
}

pub(super) fn require_grad_tensor(t: &Tensor, name: &str) -> FireResult<Tensor> {
    t.grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing gradient for '{name}'")))
}
