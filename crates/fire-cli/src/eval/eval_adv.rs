//! Wave 9 (`advanced_research`) HTTP parity evaluator handling all 8 `adv_*` contract ops:
//! - `adv_func_transforms_ops`
//! - `adv_quant_lora_ops`
//! - `adv_fake_quant_ptq_ops`
//! - `adv_fsdp_zero3_ops`
//! - `adv_dtensor_tp_sp_ops`
//! - `adv_pipeline_ckpt_ops`
//! - `adv_grid_sample_ops`
//! - `adv_vision_metric_rnn_ops`

mod dist_parallel;
mod func_quant_vision;

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};
use serde_json::Value;

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    out.mul(&w)?.sum_dims(&[], false)
}

pub(super) fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

pub(super) fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

pub(super) fn parse_pos_usize(val: isize, name: &str) -> FireResult<usize> {
    if val <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be > 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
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

pub(crate) fn dispatch_adv_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "adv_func_transforms_ops" => func_quant_vision::eval_func_transforms_ops(payload, device),
        "adv_quant_lora_ops" => func_quant_vision::eval_quant_lora_ops(payload, device),
        "adv_fake_quant_ptq_ops" => func_quant_vision::eval_fake_quant_ptq_ops(payload, device),
        "adv_fsdp_zero3_ops" => dist_parallel::eval_fsdp_zero3_ops(payload, device),
        "adv_dtensor_tp_sp_ops" => dist_parallel::eval_dtensor_tp_sp_ops(payload, device),
        "adv_pipeline_ckpt_ops" => dist_parallel::eval_pipeline_ckpt_ops(payload, device),
        "adv_grid_sample_ops" => func_quant_vision::eval_grid_sample_ops(payload, device),
        "adv_vision_metric_rnn_ops" => {
            func_quant_vision::eval_vision_metric_rnn_ops(payload, device)
        }
        _ => Err(FireError::UnknownOp(format!("Unknown Wave 9 op: {op}"))),
    }
}
