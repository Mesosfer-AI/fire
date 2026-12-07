#![forbid(unsafe_code)]
//! Wave 13 (`longtail_async_moe`) parity evaluation handlers for all 26 `lt_*` operations,
//! executed directly on the real Fire Rust crates (`fire-types`, `fire-tensor`, `fire-nn`,
//! `fire-optim`, `fire-data`, `fire-distributed`, `fire-export`, `fire-func`, `fire-backend`).

use std::collections::HashSet;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_data::{DistributedSampler, WeightedRandomSampler};
use fire_distributed::{DistReduceOp, P2POp, ProcessGroup};
use fire_export::ProfilerSchedule;
use fire_func::jvp;
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_nn::{
    feature_alpha_dropout_with_gen, AdaptiveLogSoftmaxWithLoss, AffineParametrization, Linear,
    MaxUnpool1d, MaxUnpool2d, MaxUnpool3d, ParametrizedLinear, TailCluster,
};
use fire_optim::clip_grad_norm_;
use fire_tensor::ops::comp_scan_bitwise;
use fire_tensor::ops::complex_fft::complex;
use fire_tensor::ops::linalg_full::kron;
use fire_tensor::ops::spatial_ext::{
    adaptive_avg_pool2d, adaptive_max_pool2d, conv3d, conv_transpose2d, fold_col2im, unfold_im2col,
    Conv3dParams, ConvTranspose2dParams,
};
use fire_tensor::{
    assert_close, ger, grouped_mm, hardshrink, matrix_sqrth, msort, no_grad, renorm,
    scaled_grouped_mm, Tensor,
};
use fire_types::{iinfo, DType, Device, FireError, FireResult, Generator};
use serde_json::{json, Map, Value};

static SAFETENSORS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Canonical 17-dtype order matching PyTorch oracle `CANON_DTYPE_ORDER`.
const CANON_DTYPE_ORDER: [DType; 17] = [
    DType::F64,
    DType::F32,
    DType::F16,
    DType::BF16,
    DType::F8E4M3Fn,
    DType::F8E5M2,
    DType::Complex64,
    DType::Complex128,
    DType::I64,
    DType::I32,
    DType::I16,
    DType::I8,
    DType::U64,
    DType::U32,
    DType::U16,
    DType::U8,
    DType::Bool,
];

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

// ============================================================================
// Shared Parsing, Dtype & Canonical Serialization Helpers
// ============================================================================

fn canon_dtype_name(dt: DType) -> &'static str {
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

fn resolve_dtype_val(val: Option<&Value>, invalid_as_arg: bool) -> FireResult<DType> {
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

fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

fn canon_tensor_f64(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = t.to_f64_vec()?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

fn canon_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = canon_tensor_f64(&t.real()?)?;
    let im = canon_tensor_f64(&t.imag()?)?;
    Ok((re, im))
}

fn serialize_values(t: &Tensor) -> FireResult<Vec<Value>> {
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

fn i128_to_json(v: i128) -> FireResult<Value> {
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

fn req_field<'a>(obj: &'a Value, key: &str) -> FireResult<&'a Value> {
    obj.get(key)
        .ok_or_else(|| FireError::InvalidArgument(format!("Missing required field '{key}'")))
}

fn req_str<'a>(obj: &'a Value, key: &str) -> FireResult<&'a str> {
    req_field(obj, key)?
        .as_str()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string")))
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

fn req_i64(obj: &Value, key: &str) -> FireResult<i64> {
    req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer")))
}

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn req_isize(obj: &Value, key: &str) -> FireResult<isize> {
    let n = req_i64(obj, key)?;
    isize::try_from(n)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{key}' out of isize range")))
}

fn opt_isize(obj: &Value, key: &str, default: isize) -> FireResult<isize> {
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

fn opt_some_isize(obj: &Value, key: &str) -> FireResult<Option<isize>> {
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

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

fn opt_f64(obj: &Value, key: &str, default: f64) -> FireResult<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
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

fn opt_bool(obj: &Value, key: &str, default: bool) -> FireResult<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a boolean"))),
    }
}

fn want_backward(payload: &Value) -> FireResult<bool> {
    if payload.get("backward").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "backward", false)
    } else {
        opt_bool(payload, "grad", false)
    }
}

fn parse_shape(val: &Value) -> FireResult<Vec<usize>> {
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

fn tensor_from_json_values(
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

fn make_lt_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    make_lt_tensor_with_default(spec, device, None)
}

fn make_lt_tensor_with_default(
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

fn make_i32_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    crate::eval::make_tensor(spec, device, true)
}

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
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

fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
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

fn validate_dim_signed(dim: isize, rank: usize) -> FireResult<usize> {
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

fn parse_usize_tuple<const N: usize>(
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

fn require_grad_tensor(t: &Tensor, name: &str) -> FireResult<Tensor> {
    t.grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing gradient for '{name}'")))
}

// ============================================================================
// GROUP 31: Complementary Integer DTypes (1 - 4)
// ============================================================================

// 1. lt_dtype_cast
fn eval_lt_dtype_cast(payload: &Value, device: Device) -> FireResult<Value> {
    let src_dt = resolve_dtype_val(payload.get("src_dtype"), false)?;
    let use_short = opt_bool(payload, "use_short_alias", false)?;
    let dst_dt = if use_short {
        DType::I16
    } else {
        resolve_dtype_val(payload.get("dst_dtype"), false)?
    };
    let shape = parse_shape(req_field(payload, "shape")?)?;
    let values = req_field(payload, "values")?
        .as_array()
        .ok_or_else(|| FireError::ShapeMismatch("Field 'values' must be an array".into()))?;
    let t = tensor_from_json_values(values, &shape, src_dt, device)?;
    let out = if use_short {
        t.short()?
    } else {
        t.to_dtype(dst_dt)?
    };
    Ok(json!({
        "src_dtype": canon_dtype_name(src_dt),
        "dtype": canon_dtype_name(dst_dt),
        "shape": out.dims(),
        "itemsize": out.dtype().byte_size(),
        "values": serialize_values(&out)?,
    }))
}

// 2. lt_iinfo
fn eval_lt_iinfo(payload: &Value) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "iinfo")?;
    match fn_name {
        "iinfo" => {
            let dt = resolve_dtype_val(payload.get("dtype"), false)?;
            let info = iinfo(dt)?;
            Ok(json!({
                "dtype": canon_dtype_name(dt),
                "bits": u64::from(info.bits),
                "min": i128_to_json(info.min)?,
                "max": i128_to_json(info.max)?,
            }))
        }
        "dtype_props" => {
            let dt = resolve_dtype_val(payload.get("dtype"), true)?;
            Ok(json!({
                "dtype": canon_dtype_name(dt),
                "is_signed": dt.is_signed(),
                "is_floating_point": dt.is_floating_point(),
                "is_complex": dt.is_complex(),
                "itemsize": dt.byte_size(),
            }))
        }
        "all_is_signed" => {
            let dtypes: Vec<&'static str> = CANON_DTYPE_ORDER
                .iter()
                .map(|&d| canon_dtype_name(d))
                .collect();
            let signed: Vec<bool> = CANON_DTYPE_ORDER.iter().map(|d| d.is_signed()).collect();
            let sizes: Vec<usize> = CANON_DTYPE_ORDER.iter().map(|d| d.byte_size()).collect();
            Ok(json!({
                "count": dtypes.len(),
                "dtypes": dtypes,
                "is_signed": signed,
                "itemsize": sizes,
            }))
        }
        "promote_types" => {
            let da = resolve_dtype_val(payload.get("a"), false)?;
            let db = resolve_dtype_val(payload.get("b"), false)?;
            let is_extended_uint = |d: DType| matches!(d, DType::U16 | DType::U32 | DType::U64);
            let is_std_real_float =
                |d: DType| matches!(d, DType::F16 | DType::BF16 | DType::F32 | DType::F64);
            let is_fp8 = |d: DType| matches!(d, DType::F8E4M3Fn | DType::F8E5M2);
            if da != db
                && ((is_extended_uint(da) && !is_std_real_float(db))
                    || (is_extended_uint(db) && !is_std_real_float(da))
                    || is_fp8(da)
                    || is_fp8(db))
            {
                return Err(FireError::DTypeMismatch(format!(
                    "Promotion for {} and {} is not supported",
                    canon_dtype_name(da),
                    canon_dtype_name(db)
                )));
            }
            let promoted = DType::promote(da, db);
            Ok(json!({
                "a": canon_dtype_name(da),
                "b": canon_dtype_name(db),
                "promoted": canon_dtype_name(promoted),
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_iinfo fn '{other}'"
        ))),
    }
}

// 3. lt_int16_ops
fn eval_lt_int16_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let get_i16 = |key: &str| -> FireResult<Tensor> {
        let t = make_lt_tensor_with_default(req_field(payload, key)?, device, Some(DType::I16))?;
        if t.dtype() != DType::I16 {
            return Err(FireError::DTypeMismatch(format!(
                "Expected int16 tensor for '{key}', got {}",
                t.dtype()
            )));
        }
        Ok(t)
    };

    match fn_name {
        "add" | "sub" | "mul" | "maximum" | "minimum" | "bitwise_and" | "bitwise_or"
        | "bitwise_xor" | "bitwise_lshift" | "bitwise_rshift" | "gcd" | "lcm" => {
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = match fn_name {
                "add" => a.add(&b)?,
                "sub" => a.sub(&b)?,
                "mul" => a.mul(&b)?,
                "maximum" => a.maximum(&b)?,
                "minimum" => a.minimum(&b)?,
                "bitwise_and" => comp_scan_bitwise::bitwise_and(&a, &b)?,
                "bitwise_or" => comp_scan_bitwise::bitwise_or(&a, &b)?,
                "bitwise_xor" => comp_scan_bitwise::bitwise_xor(&a, &b)?,
                "bitwise_lshift" => comp_scan_bitwise::bitwise_left_shift(&a, &b)?,
                "bitwise_rshift" => comp_scan_bitwise::bitwise_right_shift(&a, &b)?,
                "gcd" => comp_scan_bitwise::gcd(&a, &b)?,
                _ => comp_scan_bitwise::lcm(&a, &b)?,
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "neg" | "abs" | "sign" | "bitwise_not" => {
            let x = get_i16("x")?;
            let out = match fn_name {
                "neg" => x.neg()?,
                "abs" => x.abs()?,
                "sign" => x.sign()?,
                _ => comp_scan_bitwise::bitwise_not(&x)?,
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "eq" | "lt" | "ge" => {
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = match fn_name {
                "eq" => a.eq_tensor(&b)?,
                "lt" => a.lt_tensor(&b)?,
                _ => a.ge_tensor(&b)?,
            };
            Ok(json!({
                "dtype": "bool",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "sum" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let x64 = x.to_dtype(DType::I64)?;
            let out = match dim {
                None => {
                    let n = x64.numel();
                    if n == 0 {
                        Tensor::zeros(&[], DType::I64, device)?
                    } else {
                        x64.reshape(&[n])?
                            .cumsum(0)?
                            .narrow(0, n - 1, 1)?
                            .reshape(&[])?
                    }
                }
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x64.rank())?;
                    let axis_len = x64.dims()[d];
                    if axis_len == 0 {
                        let mut out_dims = Vec::with_capacity(x64.rank());
                        for (i, &sz) in x64.dims().iter().enumerate() {
                            if i == d {
                                if keepdim {
                                    out_dims.push(1);
                                }
                            } else {
                                out_dims.push(sz);
                            }
                        }
                        Tensor::zeros(&out_dims, DType::I64, device)?
                    } else {
                        let last = x64
                            .cumsum(d as isize)?
                            .narrow(d as isize, axis_len - 1, 1)?;
                        if keepdim {
                            last
                        } else {
                            last.squeeze_dim(d as isize)?
                        }
                    }
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "prod" => {
            let x64 = get_i16("x")?.to_dtype(DType::I64)?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match dim {
                None => x64.prod_all()?,
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x64.rank())? as isize;
                    x64.prod(d, keepdim)?
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "max" | "min" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let Some(raw_d) = dim else {
                let out = if fn_name == "max" {
                    x.amax(&[], false)?
                } else {
                    x.amin(&[], false)?
                };
                return Ok(json!({
                    "dtype": canon_dtype_name(out.dtype()),
                    "shape": out.dims(),
                    "values": serialize_values(&out)?,
                }));
            };
            let d = validate_dim_signed(raw_d, x.rank())? as isize;
            let (vals, idxs) = if fn_name == "max" {
                let v = x.max_dim(d, keepdim)?;
                let i = x.argmax_dim(d, keepdim)?;
                (v, i)
            } else {
                x.min_dim(d, keepdim)?
            };
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "dtype": canon_dtype_name(vals.dtype()),
                "shape": vals.dims(),
                "values": serialize_values(&vals)?,
                "indices": idx_vals,
            }))
        }
        "argmax" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match dim {
                None => {
                    let flat = if x.rank() == 0 {
                        x.reshape(&[1])?
                    } else {
                        x.reshape(&[x.numel()])?
                    };
                    flat.argmax_dim(0, false)?
                        .reshape(&[])?
                        .to_dtype(DType::I64)?
                }
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x.rank())? as isize;
                    x.argmax_dim(d, keepdim)?.to_dtype(DType::I64)?
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "cumsum" | "cumprod" => {
            let x64 = get_i16("x")?.to_dtype(DType::I64)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x64.rank())? as isize;
            let out = if fn_name == "cumsum" {
                x64.cumsum(d)?
            } else {
                x64.cumprod(d)?
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "sort" => {
            let x = get_i16("x")?;
            let d = validate_dim_signed(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
            let descending = opt_bool(payload, "descending", false)?;
            let (vals, idxs) = x.sort(d, descending)?;
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "dtype": canon_dtype_name(vals.dtype()),
                "shape": vals.dims(),
                "values": serialize_values(&vals)?,
                "indices": idx_vals,
            }))
        }
        "where" => {
            let cond = make_lt_tensor(req_field(payload, "cond")?, device)?;
            if cond.dtype() != DType::Bool {
                return Err(FireError::DTypeMismatch("where cond must be bool".into()));
            }
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = Tensor::where_cond(&cond, &a, &b)?;
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "gather" => {
            let x = get_i16("x")?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            if idx.rank() != x.rank()
                || idx
                    .dims()
                    .iter()
                    .zip(x.dims())
                    .enumerate()
                    .any(|(k, (&id, &xd))| k != d && id > xd)
            {
                return Err(FireError::ShapeMismatch(
                    "gather index shape incompatible".into(),
                ));
            }
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "gather index {iv} out of bounds for size {axis_len}"
                    )));
                }
            }
            let out = x.gather(d as isize, &idx)?;
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "tril" | "triu" => {
            let x = get_i16("x")?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} requires rank >= 2"
                )));
            }
            let diag = opt_isize(payload, "diagonal", 0)?;
            let out = if fn_name == "tril" {
                x.tril(diag)?
            } else {
                x.triu(diag)?
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_int16_ops fn '{other}'"
        ))),
    }
}

// 4. lt_safetensors_u_dtypes
fn eval_lt_safetensors_u_dtypes(payload: &Value, device: Device) -> FireResult<Value> {
    let st_dtype = opt_str(payload, "dtype", "")?;
    let dt = match st_dtype {
        "I16" => DType::I16,
        "U16" => DType::U16,
        "U32" => DType::U32,
        "U64" => DType::U64,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Unsupported safetensors uint/i16 dtype '{other}'"
            )));
        }
    };
    let shape = parse_shape(req_field(payload, "shape")?)?;
    let values = req_field(payload, "values")?
        .as_array()
        .ok_or_else(|| FireError::ShapeMismatch("Field 'values' must be an array".into()))?;
    let t = tensor_from_json_values(values, &shape, dt, device)?.contiguous()?;
    let raw_bytes = t.to_bytes()?;
    let nbytes = raw_bytes.len();

    let seq = SAFETENSORS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "fire_lt_st_{}_{}.safetensors",
        std::process::id(),
        seq
    ));
    let roundtrip_res = (|| -> FireResult<Tensor> {
        save_safetensors(&tmp_path, &[("tensor", &t)])?;
        let mut loaded = load_safetensors(&tmp_path, device)?;
        loaded.remove("tensor").ok_or_else(|| {
            FireError::IoError("Safetensors roundtrip missing 'tensor' entry".into())
        })
    })();
    let _ = fs::remove_file(&tmp_path);
    let decoded = roundtrip_res?;

    let rt_vals = serialize_values(&decoded)?;
    let orig_vals = serialize_values(&t)?;
    let exact_match = rt_vals == orig_vals;
    let raw_bytes_u64: Vec<u64> = raw_bytes.into_iter().map(u64::from).collect();

    Ok(json!({
        "safetensors_dtype": decoded.dtype().safetensors_name(),
        "shape": decoded.dims(),
        "nbytes": nbytes,
        "raw_bytes": raw_bytes_u64,
        "roundtrip_values": rt_vals,
        "exact_match": exact_match,
    }))
}

// ============================================================================
// GROUP 32: Tensor.*, Autograd Hooks/RetainGrad, View Mutators, In-Place, matrix_sqrth (5 - 15)
// ============================================================================

// 5. lt_kron
fn eval_lt_kron(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let mut b = make_lt_tensor(req_field(payload, "b")?, device)?;
    if bwd {
        if !(a.dtype().is_floating_point() || a.dtype().is_complex()) {
            return Err(FireError::DTypeMismatch(
                "lt_kron backward requires float or complex tensors".into(),
            ));
        }
        a = a.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = kron(&a, &b)?;
    let canon_dt = canon_dtype_name(out.dtype());
    if out.dtype().is_complex() {
        let (re, im) = canon_complex_parts(&out)?;
        let mut res = Map::new();
        res.insert("shape".into(), json!(out.dims()));
        res.insert("dtype".into(), json!(canon_dt));
        res.insert("real".into(), json!(re));
        res.insert("imag".into(), json!(im));
        if bwd {
            complex_weighted_loss(&out)?.backward()?;
            let (gar, gai) = canon_complex_parts(&require_grad_tensor(&a, "a")?)?;
            let (gbr, gbi) = canon_complex_parts(&require_grad_tensor(&b, "b")?)?;
            res.insert("grad_a_real".into(), json!(gar));
            res.insert("grad_a_imag".into(), json!(gai));
            res.insert("grad_b_real".into(), json!(gbr));
            res.insert("grad_b_imag".into(), json!(gbi));
        }
        return Ok(Value::Object(res));
    }
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("dtype".into(), json!(canon_dt));
    res.insert("values".into(), json!(serialize_values(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_a".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&a, "a")?)?),
        );
        res.insert(
            "grad_b".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&b, "b")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 6. lt_ger
fn eval_lt_ger(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let mut b = make_lt_tensor(req_field(payload, "b")?, device)?;
    if a.rank() != 1 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "ger expects 1D tensors, got shapes {:?} and {:?}",
            a.dims(),
            b.dims()
        )));
    }
    if bwd {
        a = a.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = ger(&a, &b)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_a".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&a, "a")?)?),
        );
        res.insert(
            "grad_b".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&b, "b")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 7. lt_msort
fn eval_lt_msort(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = msort(&x)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 8. lt_renorm
fn eval_lt_renorm(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let inplace = opt_bool(payload, "inplace", false)?;
    let p = req_f64(payload, "p")?;
    let maxnorm = req_f64(payload, "maxnorm")?;
    if !p.is_finite() || p <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm requires p > 0, got {p}"
        )));
    }
    if !maxnorm.is_finite() || maxnorm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm requires maxnorm >= 0, got {maxnorm}"
        )));
    }
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())? as isize;
    if inplace {
        let t = x.detach().clone_tensor()?;
        let v0 = t.storage_version();
        t.renorm_(p, d, maxnorm)?;
        return Ok(json!({
            "shape": t.dims(),
            "values": canon_tensor_f64(&t)?,
            "version_bumped": t.storage_version() > v0,
        }));
    }
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = renorm(&x, p, d, maxnorm)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 9. lt_hardshrink
fn eval_lt_hardshrink(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let lambd = opt_f64(payload, "lambd", 0.5)?;
    if lambd.is_nan() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "hardshrink requires lambd >= 0, got {lambd}"
        )));
    }
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = hardshrink(&x, lambd)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 10. lt_matrix_sqrth
fn eval_lt_matrix_sqrth(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let rank = a.rank();
    if rank < 2 || a.dims()[rank - 2] != a.dims()[rank - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "matrix_sqrth requires square matrices [..., N, N], got {:?}",
            a.dims()
        )));
    }
    if bwd {
        a = a.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = matrix_sqrth(&a)?;
    let canon_dt = canon_dtype_name(out.dtype());
    if out.dtype().is_complex() {
        let (re, im) = canon_complex_parts(&out)?;
        let mut res = Map::new();
        res.insert("shape".into(), json!(out.dims()));
        res.insert("dtype".into(), json!(canon_dt));
        res.insert("real".into(), json!(re));
        res.insert("imag".into(), json!(im));
        if bwd {
            complex_weighted_loss(&out)?.backward()?;
            let (gar, gai) = canon_complex_parts(&require_grad_tensor(&a, "a")?)?;
            res.insert("grad_a_real".into(), json!(gar));
            res.insert("grad_a_imag".into(), json!(gai));
        }
        return Ok(Value::Object(res));
    }
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("dtype".into(), json!(canon_dt));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_a".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&a, "a")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 11. lt_retain_grad
fn eval_lt_retain_grad(payload: &Value, device: Device) -> FireResult<Value> {
    let mode = opt_str(payload, "mode", "non_leaf")?;
    let scale = opt_f64(payload, "scale", 1.5)?;
    let x_raw = make_lt_tensor(req_field(payload, "x")?, device)?;

    match mode {
        "no_grad" => {
            let x = x_raw.detach().clone_tensor()?;
            x.retain_grad()?;
            Err(FireError::InvalidArgument(
                "retain_grad unexpectedly succeeded on requires_grad=False tensor".into(),
            ))
        }
        "non_leaf" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            let h = x.mul(&s)?.sin()?;
            h.retain_grad()?;
            let loss = h.mul(&h)?.sum_dims(&[], false)?;
            loss.backward()?;
            let gh = require_grad_tensor(&h, "h")?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "retains_grad": h.retains_grad(),
                "has_grad": h.grad().is_some(),
                "grad_h": canon_tensor_f64(&gh)?,
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        "leaf" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            x.retain_grad()?;
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            let loss = x.mul(&s)?.sum_dims(&[], false)?;
            loss.backward()?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "retains_grad": x.retains_grad(),
                "has_grad": x.grad().is_some(),
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_retain_grad mode '{other}'"
        ))),
    }
}

// 12. lt_post_accumulate_hook
fn eval_lt_post_accumulate_hook(payload: &Value, device: Device) -> FireResult<Value> {
    let mode = opt_str(payload, "mode", "leaf")?;
    let scale = opt_f64(payload, "scale", 1.5)?;
    let x = make_lt_tensor(req_field(payload, "x")?, device)?
        .detach()
        .clone_tensor()?
        .with_requires_grad(true);

    if mode == "non_leaf" {
        let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
        let h = x.mul(&s)?;
        let handle = h.register_post_accumulate_grad_hook(Arc::new(|_| Ok(())))?;
        handle.remove();
        return Err(FireError::InvalidArgument(
            "post_accumulate_grad_hook unexpectedly succeeded on non-leaf".into(),
        ));
    }

    let observed: Arc<Mutex<Vec<Vec<f64>>>> = Arc::new(Mutex::new(Vec::new()));
    let obs_clone = Arc::clone(&observed);
    let handle = x.register_post_accumulate_grad_hook(Arc::new(move |t| {
        let g = require_grad_tensor(t, "hook_grad")?;
        let vals = canon_tensor_f64(&g)?;
        obs_clone
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(vals);
        Ok(())
    }))?;

    let run_res = match mode {
        "leaf" => (|| -> FireResult<()> {
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            x.mul(&s)?.square()?.sum_dims(&[], false)?.backward()
        })(),
        "leaf_two_backward" => (|| -> FireResult<()> {
            let s1 = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            x.mul(&s1)?.sum_dims(&[], false)?.backward()?;
            let s2 = Tensor::full_with_dtype(&[], scale + 0.5, x.dtype(), device)?;
            x.mul(&s2)?.sum_dims(&[], false)?.backward()
        })(),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_post_accumulate_hook mode '{other}'"
        ))),
    };
    handle.remove();
    run_res?;

    let obs_vec = observed.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let final_grad = canon_tensor_f64(&require_grad_tensor(&x, "x")?)?;
    Ok(json!({
        "mode": mode,
        "hook_calls": obs_vec.len(),
        "observed_grads": obs_vec,
        "final_grad": final_grad,
    }))
}

// 13. lt_tensor_views
fn eval_lt_tensor_views(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "unfold" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() == 0 {
                return Err(FireError::InvalidArgument(
                    "unfold cannot be applied to 0-D tensor".into(),
                ));
            }
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let size_i = req_i64(payload, "size")?;
            let step_i = req_i64(payload, "step")?;
            if size_i <= 0 || step_i <= 0 || (size_i as usize) > x.dims()[d] {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid unfold size={size_i}, step={step_i} for dim size {}",
                    x.dims()[d]
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.unfold(d as isize, size_i as usize, step_i as usize)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("strides".into(), json!(out.strides().as_slice()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "unflatten" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let raw_arr = req_field(payload, "sizes")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("unflatten sizes must be a list of ints".into())
            })?;
            if raw_arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "unflatten sizes must be non-empty".into(),
                ));
            }
            let mut sizes = Vec::with_capacity(raw_arr.len());
            let mut neg_ones = 0usize;
            let mut known: usize = 1;
            for v in raw_arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("unflatten sizes must contain ints".into())
                })?;
                if n < -1 {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid unflatten size {n}"
                    )));
                }
                if n == -1 {
                    neg_ones += 1;
                } else {
                    known = known.checked_mul(n as usize).ok_or_else(|| {
                        FireError::InvalidArgument("unflatten sizes product overflow".into())
                    })?;
                }
                let s = isize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("unflatten size overflows isize".into())
                })?;
                sizes.push(s);
            }
            if neg_ones > 1 {
                return Err(FireError::InvalidArgument(
                    "unflatten sizes can contain at most one -1".into(),
                ));
            }
            let dim_size = x.dims()[d];
            if neg_ones == 1 {
                if known == 0 || !dim_size.is_multiple_of(known) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Cannot unflatten dim size {dim_size} to {sizes:?}"
                    )));
                }
            } else if known != dim_size {
                return Err(FireError::ShapeMismatch(format!(
                    "Cannot unflatten dim size {dim_size} to {sizes:?}"
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.unflatten(d as isize, &sizes)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "sum_to_size" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.sum_to_size(&size)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "split_with_sizes" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(opt_isize(payload, "dim", 0)?, x.rank())?;
            let raw_sizes = req_field(payload, "split_sizes")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("split_sizes must be list of ints".into())
                })?;
            let mut sizes = Vec::with_capacity(raw_sizes.len());
            let mut total = 0usize;
            for v in raw_sizes {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("split_sizes must contain ints".into())
                })?;
                if n < 0 {
                    return Err(FireError::InvalidArgument(
                        "split_sizes cannot contain negative values".into(),
                    ));
                }
                let sz = usize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("split_sizes value overflows usize".into())
                })?;
                total = total
                    .checked_add(sz)
                    .ok_or_else(|| FireError::InvalidArgument("split_sizes sum overflow".into()))?;
                sizes.push(sz);
            }
            if total != x.dims()[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "split_sizes sum {total} != dim size {}",
                    x.dims()[d]
                )));
            }
            let parts = x.split_with_sizes(&sizes, d as isize)?;
            let mut shapes = Vec::with_capacity(parts.len());
            let mut values_list = Vec::with_capacity(parts.len());
            for p in &parts {
                shapes.push(p.dims().to_vec());
                values_list.push(canon_tensor_f64(p)?);
            }
            Ok(json!({
                "shapes": shapes,
                "values_list": values_list,
            }))
        }
        "narrow_copy" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let start = req_i64(payload, "start")?;
            let length = req_i64(payload, "length")?;
            if start < 0
                || length < 0
                || (start as usize)
                    .checked_add(length as usize)
                    .is_none_or(|end| end > x.dims()[d])
            {
                return Err(FireError::OutOfBounds(format!(
                    "narrow_copy range [{start}, {}) out of bounds for {}",
                    start.saturating_add(length),
                    x.dims()[d]
                )));
            }
            let out = x.narrow_copy(d as isize, start as usize, length as usize)?;
            Ok(json!({
                "shape": out.dims(),
                "is_contiguous": out.is_contiguous(),
                "values": canon_tensor_f64(&out)?,
            }))
        }
        "expand_copy" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let arr = req_field(payload, "size")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("expand_copy size must be list".into())
            })?;
            let mut sizes = Vec::with_capacity(arr.len());
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("expand_copy size must contain ints".into())
                })?;
                sizes.push(isize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("expand_copy dim overflows isize".into())
                })?);
            }
            let out = x.expand_copy(&sizes)?;
            Ok(json!({
                "shape": out.dims(),
                "is_contiguous": out.is_contiguous(),
                "values": canon_tensor_f64(&out)?,
            }))
        }
        "is_same_size" => {
            let a = make_lt_tensor(req_field(payload, "a")?, device)?;
            let b = make_lt_tensor(req_field(payload, "b")?, device)?;
            Ok(json!({ "is_same_size": a.is_same_size(&b) }))
        }
        "isreal" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let out = x.isreal()?;
            Ok(json!({
                "shape": out.dims(),
                "bool_values": out.to_bool_vec()?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_tensor_views fn '{other}'"
        ))),
    }
}

// 14. lt_view_mutators
fn apply_view_mutator(t: &mut Tensor, fn_name: &str, payload: &Value) -> FireResult<()> {
    match fn_name {
        "squeeze_" => {
            let dim = opt_some_isize(payload, "dim")?;
            if let Some(d) = dim {
                if t.rank() == 0 {
                    if !(-1..=0).contains(&d) {
                        return Err(FireError::InvalidArgument(format!(
                            "dim {d} out of range for 0-D tensor"
                        )));
                    }
                } else {
                    let _ = validate_dim_signed(d, t.rank())?;
                }
            }
            t.squeeze_(dim)
        }
        "unsqueeze_" => {
            let d = req_isize(payload, "dim")?;
            let max_ins = t.rank() as isize;
            if d < -(max_ins + 1) || d > max_ins {
                return Err(FireError::InvalidArgument(format!(
                    "Insertion dim {d} out of range for rank {}",
                    t.rank()
                )));
            }
            t.unsqueeze_(d)
        }
        "transpose_" => {
            let d0 = validate_dim_signed(req_isize(payload, "dim0")?, t.rank())? as isize;
            let d1 = validate_dim_signed(req_isize(payload, "dim1")?, t.rank())? as isize;
            t.transpose_(d0, d1)
        }
        "t_" => {
            if t.rank() > 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "t_() expects <= 2-D tensor, got {}-D",
                    t.rank()
                )));
            }
            t.t_()
        }
        "swapaxes_" => {
            let a0 = validate_dim_signed(req_isize(payload, "axis0")?, t.rank())? as isize;
            let a1 = validate_dim_signed(req_isize(payload, "axis1")?, t.rank())? as isize;
            t.swapaxes_(a0, a1)
        }
        "swapdims_" => {
            let d0 = validate_dim_signed(req_isize(payload, "dim0")?, t.rank())? as isize;
            let d1 = validate_dim_signed(req_isize(payload, "dim1")?, t.rank())? as isize;
            t.swapdims_(d0, d1)
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown view mutator '{other}'"
        ))),
    }
}

fn eval_lt_view_mutators(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let mode = opt_str(payload, "mode", "no_grad")?;
    let x_raw = make_lt_tensor(req_field(payload, "x")?, device)?;

    match mode {
        "leaf_requires_grad" => {
            let mut leaf = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            apply_view_mutator(&mut leaf, fn_name, payload)?;
            Err(FireError::InvalidArgument(format!(
                "Expected leaf requires_grad=True error for '{fn_name}'"
            )))
        }
        "non_leaf_bwd" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            let s15 = Tensor::full_with_dtype(&[], 1.5, x.dtype(), device)?;
            let s025 = Tensor::full_with_dtype(&[], 0.25, x.dtype(), device)?;
            let mut y = x.mul(&s15)?.add(&s025)?;
            let v0 = y.storage_version();
            apply_view_mutator(&mut y, fn_name, payload)?;
            let v1 = y.storage_version();
            weighted_loss(&y)?.backward()?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": y.dims(),
                "strides": y.strides().as_slice(),
                "values": canon_tensor_f64(&y)?,
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        "no_grad" => {
            let mut t = x_raw.detach().clone_tensor()?;
            let v0 = t.storage_version();
            apply_view_mutator(&mut t, fn_name, payload)?;
            let v1 = t.storage_version();
            Ok(json!({
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": t.dims(),
                "strides": t.strides().as_slice(),
                "values": canon_tensor_f64(&t)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_view_mutators mode '{other}'"
        ))),
    }
}

// 15. lt_inplace_ext (all 43 in-place tail ops)
fn eval_lt_inplace_ext(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let x = make_lt_tensor(req_field(payload, "x")?, device)?
        .detach()
        .clone_tensor()?;
    let v0 = x.storage_version();

    match fn_name {
        "tril_" | "triu_" => {
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} requires rank >= 2"
                )));
            }
            let diag = opt_isize(payload, "diagonal", 0)?;
            if fn_name == "tril_" {
                x.tril_(diag)?;
            } else {
                x.triu_(diag)?;
            }
        }
        "cumsum_" | "cumprod_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())? as isize;
            if fn_name == "cumsum_" {
                x.cumsum_(d)?;
            } else {
                x.cumprod_(d)?;
            }
        }
        "nan_to_num_" => {
            let nan_v = opt_f64(payload, "nan", 0.0)?;
            let posinf = opt_some_f64(payload, "posinf")?;
            let neginf = opt_some_f64(payload, "neginf")?;
            x.nan_to_num_(Some(nan_v), posinf, neginf)?;
        }
        "masked_scatter_" => {
            let mask = make_lt_tensor(req_field(payload, "mask")?, device)?;
            if mask.dtype() != DType::Bool {
                return Err(FireError::DTypeMismatch(
                    "masked_scatter_ requires bool mask".into(),
                ));
            }
            let source = make_lt_tensor(req_field(payload, "source")?, device)?;
            x.masked_scatter_(&mask, &source)?;
        }
        "scatter_reduce_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            let src = make_lt_tensor(req_field(payload, "src")?, device)?;
            let red = req_str(payload, "reduce")?;
            if !matches!(red, "sum" | "prod" | "mean" | "amax" | "amin") {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown scatter_reduce_ reduce='{red}'"
                )));
            }
            let inc = opt_bool(payload, "include_self", true)?;
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "scatter_reduce_ index out of bounds for size {axis_len}"
                    )));
                }
            }
            x.scatter_reduce_(d as isize, &idx, &src, red, inc)?;
        }
        "index_reduce_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            let src = make_lt_tensor(req_field(payload, "source")?, device)?;
            let red = req_str(payload, "reduce")?;
            if !matches!(red, "prod" | "mean" | "amax" | "amin") {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown index_reduce_ reduce='{red}'"
                )));
            }
            let inc = opt_bool(payload, "include_self", true)?;
            if idx.rank() != 1 {
                return Err(FireError::ShapeMismatch(
                    "index_reduce_ index must be 1D".into(),
                ));
            }
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "index_reduce_ index out of bounds for size {axis_len}"
                    )));
                }
            }
            x.index_reduce_(d as isize, &idx, &src, red, inc)?;
        }
        "bitwise_and_"
        | "bitwise_or_"
        | "bitwise_xor_"
        | "bitwise_left_shift_"
        | "bitwise_right_shift_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "bitwise_and_" => x.bitwise_and_(&y)?,
                "bitwise_or_" => x.bitwise_or_(&y)?,
                "bitwise_xor_" => x.bitwise_xor_(&y)?,
                "bitwise_left_shift_" => x.bitwise_left_shift_(&y)?,
                _ => x.bitwise_right_shift_(&y)?,
            }
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "bitwise_not_" => {
            x.bitwise_not_()?;
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "eq_" | "ne_" | "lt_" | "le_" | "gt_" | "ge_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "eq_" => x.eq_(&y)?,
                "ne_" => x.ne_(&y)?,
                "lt_" => x.lt_(&y)?,
                "le_" => x.le_(&y)?,
                "gt_" => x.gt_(&y)?,
                _ => x.ge_(&y)?,
            }
        }
        "logical_and_" | "logical_or_" | "logical_xor_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "logical_and_" => x.logical_and_(&y)?,
                "logical_or_" => x.logical_or_(&y)?,
                _ => x.logical_xor_(&y)?,
            }
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "logical_not_" => {
            x.logical_not_()?;
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "nextafter_" => {
            let orig = x.clone_tensor()?;
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            x.nextafter_(&y)?;
            let flat_new = x.to_f32_vec()?;
            let flat_old = orig.to_f32_vec()?;
            let bits: Vec<u32> = flat_new.iter().map(|v| v.to_bits()).collect();
            let delta_sign: Vec<i32> = flat_new
                .iter()
                .zip(&flat_old)
                .map(|(&n, &o)| {
                    if n > o {
                        1
                    } else if n < o {
                        -1
                    } else {
                        0
                    }
                })
                .collect();
            return Ok(json!({
                "shape": x.dims(),
                "values": canon_tensor_f64(&x)?,
                "f32_bits": bits,
                "delta_sign": delta_sign,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "atan2_" | "fmod_" | "remainder_" | "copysign_" | "hypot_" | "xlogy_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "atan2_" => x.atan2_(&y)?,
                "fmod_" => x.fmod_(&y)?,
                "remainder_" => x.remainder_(&y)?,
                "copysign_" => x.copysign_(&y)?,
                "hypot_" => x.hypot_(&y)?,
                _ => x.xlogy_(&y)?,
            }
        }
        "ldexp_" => {
            let other = make_lt_tensor(req_field(payload, "other")?, device)?;
            x.ldexp_(&other)?;
        }
        "logit_" => {
            let eps = opt_some_f64(payload, "eps")?;
            x.logit_(eps)?;
        }
        "i0_" => x.i0_()?,
        "erfinv_" => x.erfinv_()?,
        "digamma_" => x.digamma_()?,
        "lgamma_" => x.lgamma_()?,
        "polygamma_" => {
            let n = req_i64(payload, "n")?;
            if n < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "polygamma_ requires n >= 0, got {n}"
                )));
            }
            x.polygamma_(n)?;
        }
        "addmm_" => {
            let mat1 = make_lt_tensor(req_field(payload, "mat1")?, device)?;
            let mat2 = make_lt_tensor(req_field(payload, "mat2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addmm_(&mat1, &mat2, beta, alpha)?;
        }
        "baddbmm_" => {
            let b1 = make_lt_tensor(req_field(payload, "batch1")?, device)?;
            let b2 = make_lt_tensor(req_field(payload, "batch2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.baddbmm_(&b1, &b2, beta, alpha)?;
        }
        "addmv_" => {
            let mat = make_lt_tensor(req_field(payload, "mat")?, device)?;
            let vec = make_lt_tensor(req_field(payload, "vec")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addmv_(&mat, &vec, beta, alpha)?;
        }
        "addbmm_" => {
            let b1 = make_lt_tensor(req_field(payload, "batch1")?, device)?;
            let b2 = make_lt_tensor(req_field(payload, "batch2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addbmm_(&b1, &b2, beta, alpha)?;
        }
        "addr_" => {
            let v1 = make_lt_tensor(req_field(payload, "vec1")?, device)?;
            let v2 = make_lt_tensor(req_field(payload, "vec2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addr_(&v1, &v2, beta, alpha)?;
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown lt_inplace_ext fn '{other}'"
            )));
        }
    }

    Ok(json!({
        "shape": x.dims(),
        "values": canon_tensor_f64(&x)?,
        "version_bumped": x.storage_version() > v0,
    }))
}

// ============================================================================
// GROUP 33: Ecosystem Submodules (16 - 24)
// ============================================================================

// 16. lt_grouped_mm
fn eval_lt_grouped_mm(payload: &Value, device: Device) -> FireResult<Value> {
    let mode = opt_str(payload, "mode", "batched_3d")?;
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let mut b = make_lt_tensor(req_field(payload, "b")?, device)?;
    let mut bias = match payload.get("bias") {
        Some(v) if !v.is_null() => Some(make_lt_tensor(v, device)?),
        _ => None,
    };

    if bwd {
        a = a.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
        if let Some(bv) = bias {
            bias = Some(bv.detach().clone_tensor()?.with_requires_grad(true));
        }
    }

    let out = match mode {
        "batched_3d" | "scaled_batched" => {
            if a.rank() != 3
                || b.rank() != 3
                || a.dims()[0] != b.dims()[0]
                || a.dims()[2] != b.dims()[1]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible 3D grouped_mm shapes {:?} and {:?}",
                    a.dims(),
                    b.dims()
                )));
            }
            if mode == "scaled_batched" {
                let sa = make_lt_tensor(req_field(payload, "scale_a")?, device)?;
                let sb = make_lt_tensor(req_field(payload, "scale_b")?, device)?;
                scaled_grouped_mm(&a, &b, &sa, &sb, None, bias.as_ref(), None)?
            } else {
                grouped_mm(&a, &b, None, bias.as_ref(), None)?
            }
        }
        "ragged_2d" | "scaled_ragged" => {
            if a.rank() != 2 || b.rank() != 3 || a.dims()[1] != b.dims()[1] {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible ragged grouped_mm shapes {:?} and {:?}",
                    a.dims(),
                    b.dims()
                )));
            }
            let groups = b.dims()[0];
            let total_rows = a.dims()[0];
            let offs_arr = req_field(payload, "offs")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument(format!("offs must be list of {groups} ints"))
            })?;
            if offs_arr.len() != groups {
                return Err(FireError::InvalidArgument(format!(
                    "offs must be list of {groups} ints"
                )));
            }
            let mut offs_i32 = Vec::with_capacity(groups);
            let mut prev: i64 = 0;
            for v in offs_arr {
                let o = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("offs must be list of {groups} ints"))
                })?;
                if o < prev || o > total_rows as i64 {
                    return Err(FireError::InvalidArgument(format!(
                        "offs must be non-decreasing within [0, {total_rows}]"
                    )));
                }
                let o32 = i32::try_from(o)
                    .map_err(|_| FireError::InvalidArgument("offs entry overflows i32".into()))?;
                offs_i32.push(o32);
                prev = o;
            }
            if offs_i32.last().copied().unwrap_or(-1) != total_rows as i32 {
                return Err(FireError::InvalidArgument(format!(
                    "offs[-1] must equal total rows {total_rows}"
                )));
            }
            let offs_t = Tensor::from_i32(&offs_i32, &[groups], device)?;
            if mode == "scaled_ragged" {
                let sa = make_lt_tensor(req_field(payload, "scale_a")?, device)?;
                let sb = make_lt_tensor(req_field(payload, "scale_b")?, device)?;
                scaled_grouped_mm(&a, &b, &sa, &sb, Some(&offs_t), bias.as_ref(), None)?
            } else {
                grouped_mm(&a, &b, Some(&offs_t), bias.as_ref(), None)?
            }
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown lt_grouped_mm mode '{other}'"
            )));
        }
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_a".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&a, "a")?)?),
        );
        res.insert(
            "grad_b".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&b, "b")?)?),
        );
        if let Some(ref bv) = bias {
            res.insert(
                "grad_bias".into(),
                json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
            );
        }
    }
    Ok(Value::Object(res))
}

// 17. lt_linear_cross_entropy
fn eval_lt_linear_cross_entropy(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    let mut w = make_lt_tensor(req_field(payload, "weight")?, device)?;
    let targets = make_i32_tensor(req_field(payload, "targets")?, device)?;
    let mut bias = match payload.get("bias") {
        Some(v) if !v.is_null() => Some(make_lt_tensor(v, device)?),
        _ => None,
    };
    let ignore_index = opt_i64(payload, "ignore_index", -100)?;
    let label_smoothing = opt_f64(payload, "label_smoothing", 0.0)?;
    let reduction_str = opt_str(payload, "reduction", "mean")?;

    let reduction = match reduction_str {
        "mean" => ReductionMode::Mean,
        "sum" => ReductionMode::Sum,
        "none" => ReductionMode::None,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Invalid reduction '{other}'"
            )));
        }
    };
    if !label_smoothing.is_finite() || label_smoothing < 0.0 || label_smoothing >= 1.0 {
        return Err(FireError::InvalidArgument(format!(
            "Invalid label_smoothing {label_smoothing}"
        )));
    }
    if x.rank() != 2 || w.rank() != 2 || targets.rank() != 1 {
        return Err(FireError::ShapeMismatch(
            "linear_cross_entropy expects x[N,D], weight[V,D], targets[N]".into(),
        ));
    }
    if x.dims()[1] != w.dims()[1] || x.dims()[0] != targets.dims()[0] {
        return Err(FireError::ShapeMismatch(
            "linear_cross_entropy shape mismatch".into(),
        ));
    }
    let vocab = w.dims()[0];
    if let Some(ref b) = bias {
        if b.rank() != 1 || b.dims()[0] != vocab {
            return Err(FireError::ShapeMismatch(
                "linear_cross_entropy bias shape mismatch".into(),
            ));
        }
    }
    for t_val in targets.to_i32_vec()? {
        let tv = i64::from(t_val);
        if tv != ignore_index && (tv < 0 || tv >= vocab as i64) {
            return Err(FireError::OutOfBounds(format!(
                "Target index {tv} out of range [0, {vocab})"
            )));
        }
    }

    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
        w = w.detach().clone_tensor()?.with_requires_grad(true);
        if let Some(bv) = bias {
            bias = Some(bv.detach().clone_tensor()?.with_requires_grad(true));
        }
    }

    let opts = CrossEntropyOpts {
        ignore_index,
        reduction,
        label_smoothing: label_smoothing as f32,
    };
    let chunk_size = x.dims()[0].max(1);
    let out = x.fused_linear_cross_entropy(&w, bias.as_ref(), &targets, opts, chunk_size)?;

    let mut res = Map::new();
    if reduction == ReductionMode::None {
        res.insert("shape".into(), json!(out.dims()));
        res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    } else {
        let loss_val = out.item_f32()?;
        res.insert("loss".into(), json!(canon_f64(f64::from(loss_val))?));
    }
    if bwd {
        let loss = if reduction == ReductionMode::None {
            weighted_loss(&out)?
        } else {
            out
        };
        loss.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
        res.insert(
            "grad_weight".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&w, "weight")?)?),
        );
        if let Some(ref bv) = bias {
            res.insert(
                "grad_bias".into(),
                json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
            );
        }
    }
    Ok(Value::Object(res))
}

// 18. lt_max_pool_with_indices
fn eval_lt_max_pool_with_indices(payload: &Value, device: Device) -> FireResult<Value> {
    let dims = req_i64(payload, "dims")?;
    if !matches!(dims, 1..=3) {
        return Err(FireError::InvalidArgument(format!(
            "dims must be 1, 2, or 3, got {dims}"
        )));
    }
    let adaptive = opt_bool(payload, "adaptive", false)?;
    let do_unpool = opt_bool(payload, "unpool", false)?;
    let bwd = want_backward(payload)?;

    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    let expected_rank = (dims + 2) as usize;
    if x.rank() != expected_rank {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {expected_rank}D input for {dims}D pooling, got {:?}",
            x.dims()
        )));
    }
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }

    let (vals, idxs, unpooled_opt) = match dims {
        1 => {
            let (vals, idxs, ks, st, pad) = if adaptive {
                let osz = parse_usize_tuple::<1>(payload.get("output_size"), 1)?;
                let (v, i) = x.adaptive_max_pool1d(osz[0])?;
                let ks = parse_usize_tuple::<1>(payload.get("kernel_size"), 2)?;
                let st = parse_usize_tuple::<1>(payload.get("stride"), 2)?;
                let pad = parse_usize_tuple::<1>(payload.get("padding"), 0)?;
                (v, i, ks[0], st[0], pad[0])
            } else {
                let ks = parse_usize_tuple::<1>(payload.get("kernel_size"), 2)?;
                let st = if payload.get("stride").is_some_and(|v| !v.is_null()) {
                    parse_usize_tuple::<1>(payload.get("stride"), ks[0])?
                } else {
                    ks
                };
                let pad = parse_usize_tuple::<1>(payload.get("padding"), 0)?;
                let (v, i) = x.max_pool1d_with_indices(ks[0], Some(st[0]), pad[0], 1, false)?;
                (v, i, ks[0], st[0], pad[0])
            };
            let unp = if do_unpool {
                let layer = MaxUnpool1d::new(ks, Some(st), pad)?;
                Some(layer.forward(&vals, &idxs, Some(x.dims()[2]))?)
            } else {
                None
            };
            (vals, idxs, unp)
        }
        2 => {
            let (vals, idxs, ks, st, pad) = if adaptive {
                let osz = parse_usize_tuple::<2>(payload.get("output_size"), 1)?;
                let (v, i) = adaptive_max_pool2d(&x, osz)?;
                let ks = parse_usize_tuple::<2>(payload.get("kernel_size"), 2)?;
                let st = parse_usize_tuple::<2>(payload.get("stride"), 2)?;
                let pad = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
                (v, i, ks, st, pad)
            } else {
                let ks = parse_usize_tuple::<2>(payload.get("kernel_size"), 2)?;
                let st = if payload.get("stride").is_some_and(|v| !v.is_null()) {
                    parse_usize_tuple::<2>(payload.get("stride"), ks[0])?
                } else {
                    ks
                };
                let pad = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
                let (v, i) = x.max_pool2d(ks, st, pad)?;
                (v, i, ks, st, pad)
            };
            let unp = if do_unpool {
                let layer = MaxUnpool2d::new(ks, Some(st), pad)?;
                Some(layer.forward(&vals, &idxs, Some([x.dims()[2], x.dims()[3]]))?)
            } else {
                None
            };
            (vals, idxs, unp)
        }
        _ => {
            let (vals, idxs, ks, st, pad) = if adaptive {
                let osz = parse_usize_tuple::<3>(payload.get("output_size"), 1)?;
                let (v, i) = x.adaptive_max_pool3d(osz)?;
                let ks = parse_usize_tuple::<3>(payload.get("kernel_size"), 2)?;
                let st = parse_usize_tuple::<3>(payload.get("stride"), 2)?;
                let pad = parse_usize_tuple::<3>(payload.get("padding"), 0)?;
                (v, i, ks, st, pad)
            } else {
                let ks = parse_usize_tuple::<3>(payload.get("kernel_size"), 2)?;
                let st = if payload.get("stride").is_some_and(|v| !v.is_null()) {
                    parse_usize_tuple::<3>(payload.get("stride"), ks[0])?
                } else {
                    ks
                };
                let pad = parse_usize_tuple::<3>(payload.get("padding"), 0)?;
                let (v, i) = x.max_pool3d_with_indices(ks, Some(st), pad, [1, 1, 1], false)?;
                (v, i, ks, st, pad)
            };
            let unp = if do_unpool {
                let layer = MaxUnpool3d::new(ks, Some(st), pad)?;
                Some(layer.forward(&vals, &idxs, Some([x.dims()[2], x.dims()[3], x.dims()[4]]))?)
            } else {
                None
            };
            (vals, idxs, unp)
        }
    };

    let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
    let mut res = Map::new();
    res.insert("pool_shape".into(), json!(vals.dims()));
    res.insert("pool_values".into(), json!(canon_tensor_f64(&vals)?));
    res.insert("indices_shape".into(), json!(idxs.dims()));
    res.insert("indices".into(), json!(idx_vals));
    let target_for_bwd = if let Some(ref unp) = unpooled_opt {
        res.insert("unpool_shape".into(), json!(unp.dims()));
        res.insert("unpool_values".into(), json!(canon_tensor_f64(unp)?));
        unp
    } else {
        &vals
    };
    if bwd {
        weighted_loss(target_for_bwd)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

// 19. lt_nn_longtail
fn eval_lt_nn_longtail(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "adaptive_log_softmax" => {
            let in_features = usize::try_from(req_i64(payload, "in_features")?).map_err(|_| {
                FireError::InvalidArgument("in_features must be non-negative".into())
            })?;
            let n_classes = usize::try_from(req_i64(payload, "n_classes")?)
                .map_err(|_| FireError::InvalidArgument("n_classes must be non-negative".into()))?;
            let cutoffs_arr = req_field(payload, "cutoffs")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("cutoffs must be an array".into()))?;
            let mut cutoffs = Vec::with_capacity(cutoffs_arr.len());
            for c in cutoffs_arr {
                let n = c.as_u64().ok_or_else(|| {
                    FireError::InvalidArgument("cutoffs must contain non-negative ints".into())
                })?;
                cutoffs
                    .push(usize::try_from(n).map_err(|_| {
                        FireError::InvalidArgument("cutoff overflows usize".into())
                    })?);
            }
            let div_value = opt_f64(payload, "div_value", 2.0)?;
            let head_bias = opt_bool(payload, "head_bias", true)?;

            let asm = AdaptiveLogSoftmaxWithLoss::new(
                in_features,
                n_classes,
                &cutoffs,
                div_value,
                head_bias,
                0,
                device,
            )?;

            let hw = make_lt_tensor(req_field(payload, "head_weight")?, device)?;
            let hb = match payload.get("head_bias_vals") {
                Some(v) if head_bias && !v.is_null() => Some(make_lt_tensor(v, device)?),
                _ => None,
            };
            let tail_specs = req_field(payload, "tail_weights")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("tail_weights must be a list".into()))?;
            if tail_specs.len() != asm.tail().len() {
                return Err(FireError::ShapeMismatch(
                    "tail_weights length mismatch".into(),
                ));
            }
            no_grad(|| -> FireResult<()> {
                asm.head().weight().copy_(&hw)?;
                if let (Some(dst_b), Some(src_b)) = (asm.head().bias(), hb.as_ref()) {
                    dst_b.copy_(src_b)?;
                }
                for (cluster, spec_item) in asm.tail().iter().zip(tail_specs.iter()) {
                    match cluster {
                        TailCluster::Direct(lin) => {
                            let w_spec = if let Some(arr) = spec_item.as_array() {
                                arr.first().ok_or_else(|| {
                                    FireError::ShapeMismatch("Empty tail weight entry".into())
                                })?
                            } else {
                                spec_item
                            };
                            let w = make_lt_tensor(w_spec, device)?;
                            lin.weight().copy_(&w)?;
                        }
                        TailCluster::Bottleneck { proj, out } => {
                            let pair = spec_item.as_array().ok_or_else(|| {
                                FireError::InvalidArgument(
                                    "Bottleneck tail_weights entry must be a 2-element list".into(),
                                )
                            })?;
                            if pair.len() != 2 {
                                return Err(FireError::ShapeMismatch(
                                    "Bottleneck tail_weights entry must have 2 weights".into(),
                                ));
                            }
                            let w0 = make_lt_tensor(&pair[0], device)?;
                            let w1 = make_lt_tensor(&pair[1], device)?;
                            proj.weight().copy_(&w0)?;
                            out.weight().copy_(&w1)?;
                        }
                    }
                }
                Ok(())
            })?;

            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let targets_i64 =
                make_i32_tensor(req_field(payload, "targets")?, device)?.to_dtype(DType::I64)?;
            let asm_out = asm.forward(&x, &targets_i64)?;
            let lp = asm.log_prob(&x)?;
            let pred_t = asm.predict(&x)?;
            let predict: Vec<i64> = match pred_t.dtype() {
                DType::I64 => pred_t.to_i64_vec()?,
                DType::I32 => pred_t.to_i32_vec()?.into_iter().map(i64::from).collect(),
                other => {
                    return Err(FireError::DTypeMismatch(format!(
                        "Unexpected predict dtype {other}"
                    )));
                }
            };
            Ok(json!({
                "output": canon_tensor_f64(&asm_out.output)?,
                "loss": canon_f64(f64::from(asm_out.loss.item_f32()?))?,
                "log_prob_shape": lp.dims(),
                "log_prob": canon_tensor_f64(&lp)?,
                "predict": predict,
            }))
        }
        "feature_alpha_dropout" => {
            let p = opt_f64(payload, "p", 0.5)?;
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(FireError::InvalidArgument(format!(
                    "FeatureAlphaDropout p must be in [0, 1], got {p}"
                )));
            }
            let training = opt_bool(payload, "training", false)?;
            let seed = opt_i64(payload, "seed", 17)? as u64;
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let mut gen = Generator::new(seed);
            let out = feature_alpha_dropout_with_gen(&x, p, training, Some(&mut gen))?;
            if !training {
                let exact_identity = out.to_bytes()? == x.to_bytes()?;
                return Ok(json!({
                    "training": false,
                    "shape": out.dims(),
                    "values": canon_tensor_f64(&out)?,
                    "exact_identity": exact_identity,
                }));
            }
            let all_finite = out.to_f64_vec()?.iter().all(|v| v.is_finite());
            Ok(json!({
                "training": true,
                "shape": out.dims(),
                "numel": out.numel(),
                "ndim": out.rank(),
                "all_finite": all_finite,
            }))
        }
        "parametrize_linear" => {
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?;
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if w.rank() != 2 || x.rank() != 2 || x.dims()[1] != w.dims()[1] {
                return Err(FireError::ShapeMismatch(
                    "parametrize_linear shape mismatch".into(),
                ));
            }
            let scale = opt_f64(payload, "scale", 2.0)?;
            let bias = opt_f64(payload, "bias", 0.5)?;
            let leave = opt_bool(payload, "leave_parametrized", true)?;

            let mut pl =
                ParametrizedLinear::new(Linear::from_tensors(w.detach().clone_tensor()?, None)?);
            pl.register_weight_parametrization(AffineParametrization { scale, bias });
            let is_before = pl.is_parametrized();
            let eff_w = no_grad(|| pl.effective_weight())?;
            let out_before = no_grad(|| pl.forward(&x))?;

            pl.remove_weight_parametrizations(leave)?;
            let is_after = pl.is_parametrized();
            let w_after = pl.linear().weight().clone_tensor()?;
            let out_after = no_grad(|| pl.forward(&x))?;

            Ok(json!({
                "is_parametrized_before": is_before,
                "effective_weight": canon_tensor_f64(&eff_w)?,
                "out_before": canon_tensor_f64(&out_before)?,
                "is_parametrized_after": is_after,
                "weight_after": canon_tensor_f64(&w_after)?,
                "out_after": canon_tensor_f64(&out_after)?,
            }))
        }
        "grad_norm_clip" => {
            let grad_specs = req_field(payload, "grads")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("grad_norm_clip requires non-empty 'grads' list".into())
            })?;
            if grad_specs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "grad_norm_clip requires non-empty 'grads' list".into(),
                ));
            }
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let max_norm = req_f64(payload, "max_norm")?;
            let err_nonfinite = opt_bool(payload, "error_if_nonfinite", false)?;

            let mut params = Vec::with_capacity(grad_specs.len());
            for spec in grad_specs {
                let g = make_lt_tensor(spec, device)?.detach().clone_tensor()?;
                let p = Tensor::zeros_like(&g)?.with_requires_grad(true);
                p.set_grad(Some(g));
                params.push(p);
            }
            let total_norm = clip_grad_norm_(&params, max_norm, norm_type)?;
            if err_nonfinite && !total_norm.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "The total norm of order {norm_type} for gradients is non-finite"
                )));
            }
            let mut clipped_grads = Vec::with_capacity(params.len());
            for p in &params {
                let g = require_grad_tensor(p, "param_grad")?;
                clipped_grads.push(canon_tensor_f64(&g)?);
            }
            Ok(json!({
                "total_norm": canon_f64(total_norm)?,
                "clipped_grads": clipped_grads,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_nn_longtail fn '{other}'"
        ))),
    }
}

// 20. lt_data_samplers
fn eval_lt_data_samplers(payload: &Value) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "distributed" => {
            let n_i = req_i64(payload, "dataset_len")?;
            let rep_i = req_i64(payload, "num_replicas")?;
            let rank_i = req_i64(payload, "rank")?;
            let epoch_i = opt_i64(payload, "epoch", 0)?;
            let shuffle = opt_bool(payload, "shuffle", false)?;
            let drop_last = opt_bool(payload, "drop_last", false)?;
            let seed = opt_i64(payload, "seed", 0)? as u64;

            if n_i < 0 || rep_i <= 0 || rank_i < 0 || rank_i >= rep_i || epoch_i < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid DistributedSampler args: n={n_i}, rep={rep_i}, rank={rank_i}"
                )));
            }
            let n = n_i as usize;
            let num_replicas = rep_i as usize;
            let rank = rank_i as usize;
            let epoch = epoch_i as usize;

            if !shuffle {
                let mut sampler =
                    DistributedSampler::new(n, num_replicas, rank, false, seed, drop_last)?;
                sampler.set_epoch(epoch);
                let indices = sampler.sample_indices();
                return Ok(json!({
                    "length": indices.len(),
                    "indices": indices,
                }));
            }

            let mut all_e0 = Vec::with_capacity(num_replicas);
            let mut all_e1 = Vec::with_capacity(num_replicas);
            for r in 0..num_replicas {
                let mut s0 = DistributedSampler::new(n, num_replicas, r, true, seed, drop_last)?;
                s0.set_epoch(epoch);
                all_e0.push(s0.sample_indices());
                let mut s1 = DistributedSampler::new(n, num_replicas, r, true, seed, drop_last)?;
                s1.set_epoch(epoch + 1);
                all_e1.push(s1.sample_indices());
            }
            let flat_e0: Vec<usize> = all_e0.iter().flatten().copied().collect();
            let per_rank_len = all_e0.first().map_or(0, Vec::len);
            let same_rank_lens = all_e0.iter().all(|part| part.len() == per_rank_len);
            let all_in_range = flat_e0.iter().all(|&i| i < n);
            let unique_set: HashSet<usize> = flat_e0.iter().copied().collect();
            let all_indices_covered = if drop_last {
                Value::Null
            } else {
                Value::Bool(unique_set.len() == n && all_in_range)
            };
            Ok(json!({
                "per_rank_len": per_rank_len,
                "same_rank_lens": same_rank_lens,
                "total_yielded": flat_e0.len(),
                "all_in_range": all_in_range,
                "unique_count": unique_set.len(),
                "all_indices_covered": all_indices_covered,
                "epoch_changes_order": all_e0 != all_e1,
            }))
        }
        "weighted_random" => {
            let weights_arr = req_field(payload, "weights")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument(
                    "WeightedRandomSampler requires non-empty weights and num_samples > 0".into(),
                )
            })?;
            let num_samples_i = req_i64(payload, "num_samples")?;
            let replacement = opt_bool(payload, "replacement", true)?;
            let seed = opt_i64(payload, "seed", 42)? as u64;
            if weights_arr.is_empty() || num_samples_i <= 0 {
                return Err(FireError::InvalidArgument(
                    "WeightedRandomSampler requires non-empty weights and num_samples > 0".into(),
                ));
            }
            let num_samples = num_samples_i as usize;
            let mut fw = Vec::with_capacity(weights_arr.len());
            let mut pos_indices = Vec::new();
            for (idx, wv) in weights_arr.iter().enumerate() {
                let w = wv
                    .as_f64()
                    .ok_or_else(|| FireError::InvalidArgument("Weights must be numeric".into()))?;
                if !w.is_finite() || w < 0.0 {
                    return Err(FireError::InvalidArgument(
                        "Weights must be non-negative and finite".into(),
                    ));
                }
                if w > 0.0 {
                    pos_indices.push(idx);
                }
                fw.push(w);
            }
            if pos_indices.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Sum of weights must be positive".into(),
                ));
            }
            if !replacement && num_samples > pos_indices.len() {
                return Err(FireError::InvalidArgument(
                    "Cannot sample more than positive weights without replacement".into(),
                ));
            }

            let sampler = WeightedRandomSampler::new(&fw, num_samples, replacement, seed)?;
            let drawn = sampler.sample_indices()?;
            let pos_set: HashSet<usize> = pos_indices.iter().copied().collect();
            let unique_when_no_rep = if replacement {
                Value::Null
            } else {
                let uniq: HashSet<usize> = drawn.iter().copied().collect();
                Value::from(uniq.len())
            };
            let sorted_if_exhaustive = if !replacement && num_samples == pos_indices.len() {
                let mut s = drawn.clone();
                s.sort_unstable();
                json!(s)
            } else {
                Value::Null
            };
            let exact_if_single = if pos_indices.len() == 1 {
                json!(drawn)
            } else {
                Value::Null
            };

            Ok(json!({
                "length": drawn.len(),
                "all_in_range": drawn.iter().all(|&i| i < fw.len()),
                "only_positive_weights_drawn": drawn.iter().all(|i| pos_set.contains(i)),
                "unique_count_when_no_replacement": unique_when_no_rep,
                "sorted_indices_if_exhaustive": sorted_if_exhaustive,
                "exact_indices_if_single_support": exact_if_single,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_data_samplers fn '{other}'"
        ))),
    }
}

// 21. lt_dist_moe (real multi-threaded InProc ProcessGroup)
fn parse_f32_vec(val: &Value) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Expected numeric array".into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v
            .as_f64()
            .ok_or_else(|| FireError::InvalidArgument("Expected numeric element".into()))?;
        out.push(f as f32);
    }
    Ok(out)
}

fn parse_usize_matrix(
    val: &Value,
    expected_rows: usize,
    expected_cols: usize,
    label: &str,
) -> FireResult<Vec<Vec<usize>>> {
    let rows = val.as_array().ok_or_else(|| {
        FireError::ShapeMismatch(format!(
            "{label} must be {expected_rows}x{expected_cols} matrix"
        ))
    })?;
    if rows.len() != expected_rows {
        return Err(FireError::ShapeMismatch(format!(
            "{label} shape must be {expected_rows}x{expected_cols}"
        )));
    }
    let mut mat = Vec::with_capacity(expected_rows);
    for row_v in rows {
        let cols = row_v.as_array().ok_or_else(|| {
            FireError::ShapeMismatch(format!(
                "{label} shape must be {expected_rows}x{expected_cols}"
            ))
        })?;
        if cols.len() != expected_cols {
            return Err(FireError::ShapeMismatch(format!(
                "{label} shape must be {expected_rows}x{expected_cols}"
            )));
        }
        let mut r = Vec::with_capacity(expected_cols);
        for c in cols {
            let n = c.as_i64().ok_or_else(|| {
                FireError::ShapeMismatch(format!("{label} entries must be integers"))
            })?;
            if n < 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{label} entries must be non-negative"
                )));
            }
            r.push(n as usize);
        }
        mat.push(r);
    }
    Ok(mat)
}

fn run_inproc_ranks<T, F>(world_size: usize, f: F) -> FireResult<Vec<T>>
where
    T: Send,
    F: Fn(Arc<ProcessGroup>) -> FireResult<T> + Sync,
{
    let pgs = ProcessGroup::init_inproc(world_size)?;
    let f_ref = &f;
    thread::scope(|s| {
        let handles: Vec<_> = pgs
            .into_iter()
            .map(|pg| s.spawn(move || f_ref(pg)))
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            let res = h.join().map_err(|_| {
                FireError::BackendError("Distributed worker thread panicked".into())
            })?;
            out.push(res?);
        }
        Ok(out)
    })
}

fn eval_lt_dist_moe(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let ws_i = req_i64(payload, "world_size")?;
    if ws_i <= 0 {
        return Err(FireError::InvalidArgument("world_size must be > 0".into()));
    }
    let world_size = ws_i as usize;

    match fn_name {
        "all_to_all" => {
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "all_to_all expects world_size x world_size chunk lists".into(),
                ));
            }
            let mut inputs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                let row = row_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch(
                        "all_to_all expects world_size x world_size chunk lists".into(),
                    )
                })?;
                if row.len() != world_size {
                    return Err(FireError::ShapeMismatch(
                        "all_to_all expects world_size x world_size chunk lists".into(),
                    ));
                }
                let mut parsed_row = Vec::with_capacity(world_size);
                for chunk_v in row {
                    parsed_row.push(parse_f32_vec(chunk_v)?);
                }
                inputs.push(parsed_row);
            }

            let inputs_ref = &inputs;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut in_tensors = Vec::with_capacity(world_size);
                let mut out_tensors = Vec::with_capacity(world_size);
                for (peer, peer_inputs) in inputs_ref.iter().enumerate().take(world_size) {
                    let s_vec = &inputs_ref[rank][peer];
                    in_tensors.push(Tensor::from_f32(s_vec, &[s_vec.len()], device)?);
                    let r_len = peer_inputs[rank].len();
                    out_tensors.push(Tensor::zeros(&[r_len], DType::F32, device)?);
                }
                pg.all_to_all(&mut out_tensors, &in_tensors)?;
                let mut rank_out = Vec::with_capacity(world_size);
                for t in &out_tensors {
                    rank_out.push(canon_tensor_f64(t)?);
                }
                Ok(rank_out)
            })?;
            Ok(json!({ "outputs_per_rank": outputs }))
        }
        "all_to_all_single" => {
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length must equal world_size".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }

            let explicit_splits = payload.get("input_splits").is_some_and(|v| !v.is_null());
            let in_splits: Vec<Vec<usize>> = if explicit_splits {
                parse_usize_matrix(
                    req_field(payload, "input_splits")?,
                    world_size,
                    world_size,
                    "input_splits",
                )?
            } else {
                let mut eq_splits = Vec::with_capacity(world_size);
                for row in &inputs {
                    if !row.len().is_multiple_of(world_size) {
                        return Err(FireError::ShapeMismatch(
                            "Equal all_to_all_single requires length divisible by world_size"
                                .into(),
                        ));
                    }
                    eq_splits.push(vec![row.len() / world_size; world_size]);
                }
                eq_splits
            };

            for (r, row) in inputs.iter().enumerate() {
                if in_splits[r].iter().sum::<usize>() != row.len() {
                    return Err(FireError::ShapeMismatch(format!(
                        "Rank {r} input_splits sum mismatch"
                    )));
                }
            }

            let out_splits: Vec<Vec<usize>> =
                if let Some(os_v) = payload.get("output_splits").filter(|v| !v.is_null()) {
                    let parsed = parse_usize_matrix(os_v, world_size, world_size, "output_splits")?;
                    for dst in 0..world_size {
                        for src in 0..world_size {
                            if parsed[dst][src] != in_splits[src][dst] {
                                return Err(FireError::ShapeMismatch(
                                    "output_splits incompatible with input_splits".into(),
                                ));
                            }
                        }
                    }
                    parsed
                } else {
                    (0..world_size)
                        .map(|dst| (0..world_size).map(|src| in_splits[src][dst]).collect())
                        .collect()
                };

            let inputs_ref = &inputs;
            let in_splits_ref = &in_splits;
            let out_splits_ref = &out_splits;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let in_t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                let out_len: usize = out_splits_ref[rank].iter().sum();
                let mut out_t = Tensor::zeros(&[out_len], DType::F32, device)?;
                let (o_opt, i_opt) = if explicit_splits {
                    (
                        Some(out_splits_ref[rank].as_slice()),
                        Some(in_splits_ref[rank].as_slice()),
                    )
                } else {
                    (None, None)
                };
                pg.all_to_all_single(&mut out_t, &in_t, o_opt, i_opt)?;
                canon_tensor_f64(&out_t)
            })?;
            let output_lengths: Vec<usize> = outputs.iter().map(Vec::len).collect();
            Ok(json!({
                "outputs_per_rank": outputs,
                "output_lengths": output_lengths,
            }))
        }
        "gather" => {
            let dst_i = req_i64(payload, "dst")?;
            if dst_i < 0 || dst_i >= world_size as i64 {
                return Err(FireError::InvalidArgument(format!(
                    "gather dst={dst_i} out of range [0, {world_size})"
                )));
            }
            let dst = dst_i as usize;
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }
            let inputs_ref = &inputs;
            let per_rank = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let in_t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                if rank == dst {
                    let mut glist = Vec::with_capacity(world_size);
                    for peer_in in inputs_ref.iter().take(world_size) {
                        glist.push(Tensor::zeros(&[peer_in.len()], DType::F32, device)?);
                    }
                    pg.gather(&in_t, Some(&mut glist), dst)?;
                    let mut gathered = Vec::with_capacity(world_size);
                    for t in &glist {
                        gathered.push(canon_tensor_f64(t)?);
                    }
                    Ok(Some(gathered))
                } else {
                    pg.gather(&in_t, None, dst)?;
                    Ok(None)
                }
            })?;
            let gathered =
                per_rank.into_iter().nth(dst).flatten().ok_or_else(|| {
                    FireError::BackendError("Missing gathered result on dst".into())
                })?;
            Ok(json!({
                "dst": dst,
                "gathered": gathered,
            }))
        }
        "scatter" => {
            let src_i = req_i64(payload, "src")?;
            if src_i < 0 || src_i >= world_size as i64 {
                return Err(FireError::InvalidArgument(format!(
                    "scatter src={src_i} out of range [0, {world_size})"
                )));
            }
            let src = src_i as usize;
            let slist_arr = req_field(payload, "scatter_list")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("scatter_list must be an array".into()))?;
            if slist_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "scatter_list length mismatch".into(),
                ));
            }
            let mut slist = Vec::with_capacity(world_size);
            for row_v in slist_arr {
                slist.push(parse_f32_vec(row_v)?);
            }
            let slist_ref = &slist;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut out_t = Tensor::zeros(&[slist_ref[rank].len()], DType::F32, device)?;
                if rank == src {
                    let mut src_tensors = Vec::with_capacity(world_size);
                    for row in slist_ref {
                        src_tensors.push(Tensor::from_f32(row, &[row.len()], device)?);
                    }
                    pg.scatter(&mut out_t, Some(&src_tensors), src)?;
                } else {
                    pg.scatter(&mut out_t, None, src)?;
                }
                canon_tensor_f64(&out_t)
            })?;
            Ok(json!({ "outputs_per_rank": outputs }))
        }
        "new_group_all_reduce" => {
            let grp_arr = req_field(payload, "group_ranks")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("group_ranks must be a list".into()))?;
            let mut group_ranks = Vec::with_capacity(grp_arr.len());
            let mut seen = HashSet::with_capacity(grp_arr.len());
            for v in grp_arr {
                let r_i = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("group_ranks must contain ints".into())
                })?;
                if r_i < 0 || r_i >= world_size as i64 || !seen.insert(r_i as usize) {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid group_ranks for world_size={world_size}"
                    )));
                }
                group_ranks.push(r_i as usize);
            }
            if group_ranks.is_empty() {
                return Err(FireError::InvalidArgument(
                    "group_ranks must be non-empty".into(),
                ));
            }
            let inputs_arr = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::ShapeMismatch("inputs_per_rank must be an array".into())
                })?;
            if inputs_arr.len() != world_size {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut inputs = Vec::with_capacity(world_size);
            for row_v in inputs_arr {
                inputs.push(parse_f32_vec(row_v)?);
            }
            let first_len = inputs[group_ranks[0]].len();
            if group_ranks.iter().any(|&r| inputs[r].len() != first_len) {
                return Err(FireError::ShapeMismatch(
                    "Group tensors must have identical shapes".into(),
                ));
            }
            let rop_str = opt_str(payload, "reduce_op", "sum")?;
            let dist_op = match rop_str {
                "sum" => DistReduceOp::Sum,
                "avg" => DistReduceOp::Avg,
                "max" => DistReduceOp::Max,
                "min" => DistReduceOp::Min,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown reduce_op '{other}'"
                    )));
                }
            };

            let inputs_ref = &inputs;
            let group_ref = &group_ranks;
            let outputs = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let t = Tensor::from_f32(&inputs_ref[rank], &[inputs_ref[rank].len()], device)?;
                if let Some(sub_pg) = pg.new_group(group_ref)? {
                    fire_distributed::all_reduce(&sub_pg, &t, dist_op, false)?.wait()?;
                }
                canon_tensor_f64(&t)
            })?;
            Ok(json!({
                "group_ranks": group_ranks,
                "outputs_per_rank": outputs,
            }))
        }
        "batch_isend_irecv" => {
            let ops_arr = match payload.get("ops") {
                None | Some(Value::Null) => Vec::new(),
                Some(v) => v
                    .as_array()
                    .ok_or_else(|| {
                        FireError::InvalidArgument("batch_isend_irecv ops must be a list".into())
                    })?
                    .clone(),
            };
            let mut parsed_ops: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(ops_arr.len());
            for op_spec in &ops_arr {
                let src_i = req_i64(op_spec, "src")?;
                let dst_i = req_i64(op_spec, "dst")?;
                if src_i < 0
                    || src_i >= world_size as i64
                    || dst_i < 0
                    || dst_i >= world_size as i64
                    || src_i == dst_i
                {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid p2p op src={src_i}, dst={dst_i} for world_size={world_size}"
                    )));
                }
                let data = parse_f32_vec(req_field(op_spec, "payload")?)?;
                parsed_ops.push((src_i as usize, dst_i as usize, data));
            }

            let ops_ref = &parsed_ops;
            let received = run_inproc_ranks(world_size, move |pg| {
                let rank = pg.rank();
                let mut p2p_ops = Vec::new();
                let mut recv_bufs = Vec::new();
                for (tag_idx, (src, dst, data)) in ops_ref.iter().enumerate() {
                    let tag = tag_idx as u32;
                    if *src == rank {
                        let send_t = Tensor::from_f32(data, &[data.len()], device)?;
                        p2p_ops.push(P2POp::isend(send_t, *dst).with_tag(tag));
                    } else if *dst == rank {
                        let recv_t = Tensor::zeros(&[data.len()], DType::F32, device)?;
                        p2p_ops.push(P2POp::irecv(recv_t.clone(), *src).with_tag(tag));
                        recv_bufs.push(recv_t);
                    }
                }
                let handles = pg.batch_isend_irecv(&p2p_ops)?;
                for h in handles {
                    h.wait()?;
                }
                let mut rank_recvs = Vec::with_capacity(recv_bufs.len());
                for buf in &recv_bufs {
                    rank_recvs.push(canon_tensor_f64(buf)?);
                }
                Ok(rank_recvs)
            })?;
            Ok(json!({ "received_per_rank": received }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_dist_moe fn '{other}'"
        ))),
    }
}

// 22. lt_forward_ad
fn eval_lt_forward_ad(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let primal = make_lt_tensor(req_field(payload, "primal")?, device)?;
    let tangent = make_lt_tensor(req_field(payload, "tangent")?, device)?;
    if primal.dims() != tangent.dims() {
        return Err(FireError::ShapeMismatch(format!(
            "primal {:?} != tangent {:?}",
            primal.dims(),
            tangent.dims()
        )));
    }

    let (p_out, t_out) = match fn_name {
        "linear" => {
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?;
            let wt = match payload.get("weight_tangent") {
                Some(v) if !v.is_null() => make_lt_tensor(v, device)?,
                _ => Tensor::zeros_like(&w)?,
            };
            let b_opt = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(make_lt_tensor(v, device)?),
                _ => None,
            };
            let mut primals = vec![primal, w];
            let mut tangents = vec![tangent, wt];
            if let Some(b) = b_opt {
                let bt = Tensor::zeros_like(&b)?;
                primals.push(b);
                tangents.push(bt);
            }
            jvp(
                |duals| duals[0].linear(&duals[1], duals.get(2)),
                &primals,
                &tangents,
            )?
        }
        "quadratic" => jvp(
            |d| {
                d[0].mul(&d[0])?
                    .add(&d[0].mul_scalar(2.5)?)?
                    .add_scalar(-1.0)
            },
            &[primal],
            &[tangent],
        )?,
        "sin_exp" => jvp(
            |d| d[0].sin()?.add(&d[0].mul_scalar(0.5)?.exp()?),
            &[primal],
            &[tangent],
        )?,
        "matmul" => {
            let op = make_lt_tensor(req_field(payload, "other_primal")?, device)?;
            let ot = make_lt_tensor(req_field(payload, "other_tangent")?, device)?;
            if op.dims() != ot.dims() {
                return Err(FireError::ShapeMismatch(
                    "other_primal and other_tangent shape mismatch".into(),
                ));
            }
            jvp(|d| d[0].matmul(&d[1]), &[primal, op], &[tangent, ot])?
        }
        "silu_chain" => jvp(
            |d| {
                d[0].mul_scalar(1.2)?
                    .add_scalar(-0.3)?
                    .silu()?
                    .sum_dim(-1, false)
            },
            &[primal],
            &[tangent],
        )?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown lt_forward_ad fn '{other}'"
            )));
        }
    };

    Ok(json!({
        "shape": p_out.dims(),
        "primal": canon_tensor_f64(&p_out)?,
        "tangent": canon_tensor_f64(&t_out)?,
    }))
}

// 23. lt_profiler_schedule
fn eval_lt_profiler_schedule(payload: &Value) -> FireResult<Value> {
    let wait_i = req_i64(payload, "wait")?;
    let warmup_i = req_i64(payload, "warmup")?;
    let active_i = req_i64(payload, "active")?;
    let repeat_i = opt_i64(payload, "repeat", 0)?;
    let skip_first_i = opt_i64(payload, "skip_first", 0)?;
    let num_steps_i = opt_i64(payload, "num_steps", 16)?;

    if wait_i < 0
        || warmup_i < 0
        || active_i <= 0
        || repeat_i < 0
        || skip_first_i < 0
        || num_steps_i <= 0
    {
        return Err(FireError::InvalidArgument(
            "Invalid profiler schedule parameters".into(),
        ));
    }

    let sched = ProfilerSchedule::new(
        wait_i as usize,
        warmup_i as usize,
        active_i as usize,
        repeat_i as usize,
        skip_first_i as usize,
    )?;
    let num_steps = num_steps_i as usize;
    let actions: Vec<&'static str> = (0..num_steps)
        .map(|step| sched.action(step).name())
        .collect();

    Ok(json!({
        "steps": num_steps,
        "actions": actions,
    }))
}

// 24. lt_testing_assert_close
fn eval_lt_testing_assert_close(payload: &Value, device: Device) -> FireResult<Value> {
    let actual = make_lt_tensor(req_field(payload, "actual")?, device)?;
    let expected = make_lt_tensor(req_field(payload, "expected")?, device)?;
    let rtol_opt = opt_some_f64(payload, "rtol")?;
    let atol_opt = opt_some_f64(payload, "atol")?;
    let equal_nan = opt_bool(payload, "equal_nan", false)?;
    let check_dtype = opt_bool(payload, "check_dtype", true)?;

    let res = assert_close(
        &actual,
        &expected,
        rtol_opt,
        atol_opt,
        equal_nan,
        check_dtype,
    )?;
    match res.reason {
        None => Ok(json!({ "passed": res.passed, "reason": Value::Null })),
        Some(reason) => Ok(json!({ "passed": res.passed, "reason": reason })),
    }
}

// ============================================================================
// GROUP 34: Async GPU Runtime & Discrete-GPU Native Ops (25 - 26)
// ============================================================================

// 25. lt_pin_memory
fn eval_lt_pin_memory(payload: &Value) -> FireResult<Value> {
    let x = make_lt_tensor(req_field(payload, "x")?, Device::Cpu)?.contiguous()?;
    let orig_pinned = x.is_pinned();
    let pinned = x.pin_memory()?;
    let pinned_flag = pinned.is_pinned();
    let data_eq = pinned.to_bytes()? == x.to_bytes()?;
    Ok(json!({
        "dtype": canon_dtype_name(pinned.dtype()),
        "shape": pinned.dims(),
        "orig_is_pinned": orig_pinned,
        "pinned_is_pinned": pinned_flag,
        "data_equal": data_eq,
        "values": serialize_values(&pinned)?,
    }))
}

// 26. lt_gpu_native_ops
fn eval_lt_gpu_native_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "conv3d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(
                    make_lt_tensor(v, device)?
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true),
                ),
                _ => None,
            };
            if x.rank() != 5 || w.rank() != 5 {
                return Err(FireError::ShapeMismatch(
                    "conv3d_backward requires 5D x and weight".into(),
                ));
            }
            let stride = parse_usize_tuple::<3>(payload.get("stride"), 1)?;
            let padding = parse_usize_tuple::<3>(payload.get("padding"), 0)?;
            let dilation = parse_usize_tuple::<3>(payload.get("dilation"), 1)?;
            let groups = usize::try_from(opt_i64(payload, "groups", 1)?)
                .map_err(|_| FireError::InvalidArgument("groups must be positive".into()))?;
            let params = Conv3dParams {
                stride,
                padding,
                dilation,
                groups,
            };
            let out = conv3d(&x, &w, b.as_ref(), params)?;
            weighted_loss(&out)?.backward()?;
            let mut res = Map::new();
            res.insert("out_shape".into(), json!(out.dims()));
            res.insert("out_values".into(), json!(canon_tensor_f64(&out)?));
            res.insert(
                "grad_x".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
            );
            res.insert(
                "grad_weight".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&w, "weight")?)?),
            );
            if let Some(ref bv) = b {
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "conv_transpose2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(
                    make_lt_tensor(v, device)?
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true),
                ),
                _ => None,
            };
            if x.rank() != 4 || w.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "conv_transpose2d_backward requires 4D x and weight".into(),
                ));
            }
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let output_padding = parse_usize_tuple::<2>(payload.get("output_padding"), 0)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let groups = usize::try_from(opt_i64(payload, "groups", 1)?)
                .map_err(|_| FireError::InvalidArgument("groups must be positive".into()))?;
            let params = ConvTranspose2dParams {
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            };
            let out = conv_transpose2d(&x, &w, b.as_ref(), params)?;
            weighted_loss(&out)?.backward()?;
            let mut res = Map::new();
            res.insert("out_shape".into(), json!(out.dims()));
            res.insert("out_values".into(), json!(canon_tensor_f64(&out)?));
            res.insert(
                "grad_x".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
            );
            res.insert(
                "grad_weight".into(),
                json!(canon_tensor_f64(&require_grad_tensor(&w, "weight")?)?),
            );
            if let Some(ref bv) = b {
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(bv, "bias")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "unfold_2d" => {
            let bwd = want_backward(payload)?;
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "unfold_2d expects 4D [N, C, H, W] tensor".into(),
                ));
            }
            let ks = parse_usize_tuple::<2>(Some(req_field(payload, "kernel_size")?), 2)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = unfold_im2col(&x, ks, dilation, padding, stride)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "fold_2d" => {
            let bwd = want_backward(payload)?;
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 3 {
                return Err(FireError::ShapeMismatch(
                    "fold_2d expects 3D [N, C*kH*kW, L] tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 4)?;
            let ks = parse_usize_tuple::<2>(Some(req_field(payload, "kernel_size")?), 2)?;
            let dilation = parse_usize_tuple::<2>(payload.get("dilation"), 1)?;
            let padding = parse_usize_tuple::<2>(payload.get("padding"), 0)?;
            let stride = parse_usize_tuple::<2>(payload.get("stride"), 1)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = fold_col2im(&x, osize, ks, dilation, padding, stride)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "adaptive_avg_pool2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "adaptive_avg_pool2d_backward expects 4D tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 1)?;
            let out = adaptive_avg_pool2d(&x, osize)?;
            weighted_loss(&out)?.backward()?;
            Ok(json!({
                "out_shape": out.dims(),
                "out_values": canon_tensor_f64(&out)?,
                "grad_x": canon_tensor_f64(&require_grad_tensor(&x, "x")?)?,
            }))
        }
        "adaptive_max_pool2d_backward" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?
                .detach()
                .clone_tensor()?
                .with_requires_grad(true);
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "adaptive_max_pool2d_backward expects 4D tensor".into(),
                ));
            }
            let osize = parse_usize_tuple::<2>(Some(req_field(payload, "output_size")?), 1)?;
            let (out, idxs) = adaptive_max_pool2d(&x, osize)?;
            weighted_loss(&out)?.backward()?;
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "out_shape": out.dims(),
                "out_values": canon_tensor_f64(&out)?,
                "indices": idx_vals,
                "grad_x": canon_tensor_f64(&require_grad_tensor(&x, "x")?)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_gpu_native_ops fn '{other}'"
        ))),
    }
}
