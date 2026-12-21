#![forbid(unsafe_code)]
//! Wave 14 (`attention_sparse_compiler`, Groups 35–38) parity evaluation handlers for all
//! 15 `w14_*` operations executed directly on real Fire Rust crates (`fire-types`, `fire-tensor`,
//! `fire-sparse`, `fire-compile`, `fire-distributed`, `fire-distributions`, `fire-nn`,
//! `fire-backend`).

mod compiler_onnx_gpu;
mod layout_attn_sobol;
mod pool_dist_sparse;
mod store_collectives_pp_fsdp2;
#[cfg(test)]
mod tests;

use fire_tensor::ops::complex_fft::complex;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::Value;

use super::{make_tensor, opt_bool, req_field};

/// Dispatches all 15 Wave 14 (`w14_*`) contract operations.
pub(super) fn dispatch_wave14_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "w14_flex_attention" => layout_attn_sobol::eval_w14_flex_attention(payload, device),
        "w14_sobol" => layout_attn_sobol::eval_w14_sobol(payload, device),
        "w14_memory_format" => layout_attn_sobol::eval_w14_memory_format(payload, device),
        "w14_storage_mut" => layout_attn_sobol::eval_w14_storage_mut(payload, device),
        "w14_conv_tbc" => pool_dist_sparse::eval_w14_conv_tbc(payload, device),
        "w14_fractional_max_pool" => {
            pool_dist_sparse::eval_w14_fractional_max_pool(payload, device)
        }
        "w14_rrelu_threshold" => pool_dist_sparse::eval_w14_rrelu_threshold(payload, device),
        "w14_sparse_bsr" => pool_dist_sparse::eval_w14_sparse_bsr(payload, device),
        "w14_sparse_bsc" => pool_dist_sparse::eval_w14_sparse_bsc(payload, device),
        "w14_sampled_addmm" => pool_dist_sparse::eval_w14_sampled_addmm(payload, device),
        "w14_semi_structured_2_4" => {
            pool_dist_sparse::eval_w14_semi_structured_2_4(payload, device)
        }
        "w14_copy_ops" => layout_attn_sobol::eval_w14_copy_ops(payload, device),
        "w14_cross_aliases" => pool_dist_sparse::eval_w14_cross_aliases(payload, device),
        "w14_compile_op" => compiler_onnx_gpu::eval_w14_compile_op(payload, device),
        "w14_dist_collectives_pp" => {
            store_collectives_pp_fsdp2::eval_w14_dist_collectives_pp(payload, device)
        }
        other => Err(FireError::UnknownOp(format!("Unknown Wave 14 op: {other}"))),
    }
}

pub(super) fn resolve_dtype(val: Option<&Value>) -> FireResult<DType> {
    let Some(s) = val.and_then(Value::as_str) else {
        return Err(FireError::DTypeMismatch(format!(
            "Dtype name must be a string, got {val:?}"
        )));
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "float64" | "f64" | "double" => Ok(DType::F64),
        "float32" | "f32" | "float" => Ok(DType::F32),
        "float16" | "f16" | "half" => Ok(DType::F16),
        "bfloat16" | "bf16" => Ok(DType::BF16),
        "float8_e4m3fn" | "f8e4m3fn" | "f8e4m3" => Ok(DType::F8E4M3Fn),
        "float8_e5m2" | "f8e5m2" => Ok(DType::F8E5M2),
        "complex64" | "c64" => Ok(DType::Complex64),
        "complex128" | "c128" => Ok(DType::Complex128),
        "int64" | "i64" | "long" => Ok(DType::I64),
        "int32" | "i32" | "int" => Ok(DType::I32),
        "int16" | "i16" | "short" => Ok(DType::I16),
        "int8" | "i8" => Ok(DType::I8),
        "uint64" | "u64" => Ok(DType::U64),
        "uint32" | "u32" => Ok(DType::U32),
        "uint16" | "u16" => Ok(DType::U16),
        "uint8" | "u8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        _ => Err(FireError::DTypeMismatch(format!("Unknown dtype '{s}'"))),
    }
}

#[inline]
pub(super) fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

pub(super) fn extract_f64_vec(t: &Tensor) -> FireResult<Vec<f64>> {
    match t.dtype() {
        DType::F64 => t.to_f64_vec(),
        DType::I64 => Ok(t.to_i64_vec()?.into_iter().map(|v| v as f64).collect()),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(f64::from).collect()),
        DType::Bool => Ok(t
            .to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect()),
        DType::I8 | DType::I16 | DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            t.to_dtype(DType::F64)?.to_f64_vec()
        }
        _ => Ok(t.to_f32_vec()?.into_iter().map(f64::from).collect()),
    }
}

pub(super) fn canon_tensor(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = extract_f64_vec(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

pub(super) fn to_i64_vec(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        _ => t.to_dtype(DType::I64)?.to_i64_vec(),
    }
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

pub(super) fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

pub(super) fn want_grads(payload: &Value) -> FireResult<bool> {
    if payload.get("return_grads").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "return_grads", false)
    } else {
        opt_bool(payload, "backward", false)
    }
}

pub(super) fn validate_dim(dim: isize, ndim: usize) -> FireResult<usize> {
    let rank = ndim as isize;
    let resolved = if dim < 0 { dim + rank } else { dim };
    if resolved < 0 || resolved >= rank {
        return Err(FireError::InvalidArgument(format!(
            "Dimension {dim} out of range for ndim={ndim}"
        )));
    }
    Ok(resolved as usize)
}

pub(super) fn check_nonneg_ints(val: Option<&Value>, name: &str) -> FireResult<Vec<usize>> {
    let arr = val.and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument(format!("{name} must be a list of non-negative ints"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if item.is_boolean() {
            return Err(FireError::InvalidArgument(format!(
                "{name} must contain non-negative ints, got bool"
            )));
        }
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("{name} must contain non-negative ints"))
        })?;
        if n < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{name} must contain non-negative ints, got {n}"
            )));
        }
        let u = usize::try_from(n)
            .map_err(|_| FireError::InvalidArgument(format!("{name} dim overflows usize")))?;
        out.push(u);
    }
    Ok(out)
}

pub(super) fn parse_i64_list(val: &Value, name: &str) -> FireResult<Vec<i64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("{name} must be an integer array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("{name} elements must be integers"))
        })?;
        out.push(n);
    }
    Ok(out)
}

fn checked_numel(shape: &[usize]) -> FireResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))
    })
}

pub(super) fn make_w14_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    if !spec.is_object() {
        return Err(FireError::InvalidArgument(
            "Tensor spec must be a JSON object".into(),
        ));
    }
    let dt_val = spec.get("dtype").filter(|v| !v.is_null());
    if let Some(dv) = dt_val {
        let dt = resolve_dtype(Some(dv))?;
        if dt.is_complex() {
            let shape = check_nonneg_ints(spec.get("shape"), "shape")?;
            let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
                FireError::InvalidArgument("Complex spec requires 'real' array".into())
            })?;
            let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
                FireError::InvalidArgument("Complex spec requires 'imag' array".into())
            })?;
            if re_arr.len() != im_arr.len() {
                return Err(FireError::InvalidArgument(
                    "Complex spec requires matching real and imag lists".into(),
                ));
            }
            let numel = checked_numel(&shape)?;
            if re_arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} complex elements, got {}",
                    re_arr.len()
                )));
            }
            let re_vals: Vec<f64> = re_arr
                .iter()
                .map(|v| {
                    v.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("Complex real data must contain numbers".into())
                    })
                })
                .collect::<FireResult<_>>()?;
            let im_vals: Vec<f64> = im_arr
                .iter()
                .map(|v| {
                    v.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("Complex imag data must contain numbers".into())
                    })
                })
                .collect::<FireResult<_>>()?;
            return if dt == DType::Complex128 {
                let re_t = Tensor::from_f64(&re_vals, &shape, device)?;
                let im_t = Tensor::from_f64(&im_vals, &shape, device)?;
                complex(&re_t, &im_t)
            } else {
                let re32: Vec<f32> = re_vals.iter().map(|&v| v as f32).collect();
                let im32: Vec<f32> = im_vals.iter().map(|&v| v as f32).collect();
                let re_t = Tensor::from_f32(&re32, &shape, device)?;
                let im_t = Tensor::from_f32(&im32, &shape, device)?;
                complex(&re_t, &im_t)
            };
        }

        if let Some(vals_arr) = spec.get("values").and_then(Value::as_array) {
            let shape = check_nonneg_ints(spec.get("shape"), "shape")?;
            let numel = checked_numel(&shape)?;
            if vals_arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} elements, got {}",
                    vals_arr.len()
                )));
            }
            return tensor_from_json_values(vals_arr, &shape, dt, device);
        }
    }

    let mut t = make_tensor(spec, device, false)?;
    if let Some(dv) = dt_val {
        let dt = resolve_dtype(Some(dv))?;
        if t.dtype() != dt {
            t = t.to_dtype(dt)?;
        }
    }
    Ok(t)
}

fn tensor_from_json_values(
    arr: &[Value],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let numel = arr.len();
    match dtype {
        DType::Bool => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let b = if let Some(b) = v.as_bool() {
                    b
                } else if let Some(n) = v.as_i64() {
                    n != 0
                } else if let Some(f) = v.as_f64() {
                    f != 0.0
                } else {
                    return Err(FireError::InvalidArgument(format!(
                        "Expected bool value, got {v}"
                    )));
                };
                vals.push(b);
            }
            Tensor::from_bool(&vals, shape, device)
        }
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
        DType::I64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected integer value, got {v}"))
                })?;
                vals.push(n);
            }
            Tensor::from_i64(&vals, shape, device)
        }
        DType::I32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected integer value, got {v}"))
                })?;
                vals.push(i32::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!("Value {n} out of i32 range"))
                })?);
            }
            Tensor::from_i32(&vals, shape, device)
        }
        _ => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected numeric value, got {v}"))
                })?);
            }
            let base = Tensor::from_f64(&vals, shape, device)?;
            base.to_dtype(dtype)
        }
    }
}

/// Shared Wave 14 weighted-loss weights (`sin((i + 1) * 0.37 + 91.0 * 1.13)`), matching
/// `pytorch_oracle_wave14_ops._weighted_loss`.
pub(super) fn weighted_loss_weights(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
        vals.push((((i + 1) as f64) * 0.37 + 91.0 * 1.13).sin());
    }
    let dt = out.dtype();
    let dev = out.device();
    if dt == DType::F64 {
        Tensor::from_f64(&vals, out.dims(), dev)
    } else {
        let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32s, out.dims(), dev)?;
        if dt == DType::F32 {
            Ok(t)
        } else {
            t.to_dtype(dt)
        }
    }
}

pub(super) fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = no_grad(|| weighted_loss_weights(out))?;
    out.mul(&w)?.sum_dims(&[], false)
}

pub(super) fn require_grad(t: &Tensor, name: &str) -> FireResult<Tensor> {
    t.grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))
}
