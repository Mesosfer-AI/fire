//! Parity evaluation handlers for Wave 8 Medium-Priority & Domain Subsystems (`med_*` ops).
//!
//! Implements all 11 Wave 8 PyTorch 2.14.1 contract operations:
//! - `med_losses_ops`
//! - `med_activations_pad_ops`
//! - `med_spatial_vision_ops`
//! - `med_rnn_transformer_ops`
//! - `med_optim_sched_ops`
//! - `med_linalg_ops`
//! - `med_compile_aot_ops`
//! - `med_distributions_ops`
//! - `med_complex_fft_ops`
//! - `med_sparse_nested_ops`
//! - `med_profiler_export_onnx_ops`

mod dist_fft_sparse_export;
mod nn_spatial_rnn;
mod optim_linalg_compile;

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};
use serde_json::Value;

use super::{canon_tensor, make_tensor, req_field};

pub(super) fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    out.mul(&w)?.sum_dims(&[], false)
}

pub(super) fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

pub(super) fn weighted_or_scalar_backward(out: &Tensor) -> FireResult<()> {
    if out.rank() == 0 {
        out.backward()
    } else {
        weighted_backward(out)
    }
}

pub(super) fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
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

pub(super) fn req_usize(obj: &Value, key: &str) -> FireResult<usize> {
    let n = req_i64(obj, key)?;
    usize::try_from(n).map_err(|_| {
        FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
    })
}

pub(super) fn opt_usize(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
            })
        }
    }
}

pub(super) fn parse_usize_vec(val: &Value, key: &str) -> FireResult<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
        })?;
        out.push(usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!(
                "Field '{key}' elements must be non-negative, got {n}"
            ))
        })?);
    }
    Ok(out)
}

pub(super) fn opt_tensor(
    payload: &Value,
    key: &str,
    device: Device,
    require_i32: bool,
) -> FireResult<Option<Tensor>> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(spec) => Ok(Some(make_tensor(spec, device, require_i32)?)),
    }
}

pub(super) fn parse_tensor_list(
    payload: &Value,
    key: &str,
    device: Device,
    require_i32: bool,
) -> FireResult<Vec<Tensor>> {
    let arr = req_field(payload, key)?
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for spec in arr {
        out.push(make_tensor(spec, device, require_i32)?);
    }
    Ok(out)
}

/// Dispatches all 11 Wave 8 Medium-Priority & Domain Subsystems contract operations.
pub fn dispatch_med_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "med_losses_ops" => nn_spatial_rnn::eval_losses_ops(payload, device),
        "med_activations_pad_ops" => nn_spatial_rnn::eval_activations_pad_ops(payload, device),
        "med_spatial_vision_ops" => nn_spatial_rnn::eval_spatial_vision_ops(payload, device),
        "med_rnn_transformer_ops" => nn_spatial_rnn::eval_rnn_transformer_ops(payload, device),
        "med_optim_sched_ops" => optim_linalg_compile::eval_optim_sched_ops(payload, device),
        "med_linalg_ops" => optim_linalg_compile::eval_linalg_ops(payload, device),
        "med_compile_aot_ops" => optim_linalg_compile::eval_compile_aot_ops(payload, device),
        "med_distributions_ops" => dist_fft_sparse_export::eval_distributions_ops(payload, device),
        "med_complex_fft_ops" => dist_fft_sparse_export::eval_complex_fft_ops(payload, device),
        "med_sparse_nested_ops" => dist_fft_sparse_export::eval_sparse_nested_ops(payload, device),
        "med_profiler_export_onnx_ops" => {
            dist_fft_sparse_export::eval_profiler_export_onnx_ops(payload, device)
        }
        other => Err(FireError::UnknownOp(format!("Unknown Wave 8 op: {other}"))),
    }
}
