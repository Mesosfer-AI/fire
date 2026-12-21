//! Wave 7 High-Priority parity evaluation handlers (`eval_hp.rs`) for `fire-cli`.
//!
//! Implements all 6 High-Priority PyTorch 2.14.1 contract operations:
//! - `hp_scan_transform_einsum_ops`
//! - `hp_math_set_ops`
//! - `hp_adv_indexing_ops`
//! - `hp_autograd_higher_hooks_ops`
//! - `hp_fp8_dlpack_meta_ops`
//! - `hp_foreach_dist_ops`

mod indexing_fp8_autograd;
mod math_scan_einsum;

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};
use serde_json::Value;

use super::{canon_tensor, make_tensor, req_field};

pub(super) fn weighted_backward(out: &Tensor) -> FireResult<()> {
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    let loss = out.mul(&w)?.sum_dims(&[], false)?;
    loss.backward()
}

pub(super) fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
}

pub(super) fn opt_usize(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            if n < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Field '{key}' must be non-negative, got {n}"
                )));
            }
            usize::try_from(n)
                .map_err(|_| FireError::InvalidArgument(format!("Field '{key}' overflows usize")))
        }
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

pub(super) fn parse_special_f32(v: &Value) -> FireResult<f32> {
    if let Some(s) = v.as_str() {
        return match s {
            "nan" => Ok(f32::NAN),
            "inf" => Ok(f32::INFINITY),
            "-inf" => Ok(f32::NEG_INFINITY),
            other => Err(FireError::InvalidArgument(format!(
                "Invalid special float literal '{other}'"
            ))),
        };
    }
    v.as_f64()
        .map(|f| f as f32)
        .ok_or_else(|| FireError::InvalidArgument("Expected float or special literal".into()))
}

/// Dispatches all 6 Wave 7 High-Priority contract operations.
pub fn dispatch_hp_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "hp_scan_transform_einsum_ops" => {
            math_scan_einsum::eval_scan_transform_einsum_ops(payload, device)
        }
        "hp_math_set_ops" => math_scan_einsum::eval_math_set_ops(payload, device),
        "hp_adv_indexing_ops" => indexing_fp8_autograd::eval_adv_indexing_ops(payload, device),
        "hp_autograd_higher_hooks_ops" => {
            indexing_fp8_autograd::eval_autograd_higher_hooks_ops(payload, device)
        }
        "hp_fp8_dlpack_meta_ops" => {
            indexing_fp8_autograd::eval_fp8_dlpack_meta_ops(payload, device)
        }
        "hp_foreach_dist_ops" => indexing_fp8_autograd::eval_foreach_dist_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown HP op: {other}"))),
    }
}
