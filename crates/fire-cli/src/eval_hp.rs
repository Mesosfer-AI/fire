//! Wave 7 High-Priority parity evaluation handlers (`eval_hp.rs`) for `fire-cli`.
//!
//! Implements all 6 High-Priority PyTorch 2.14.1 contract operations:
//! - `hp_scan_transform_einsum_ops`
//! - `hp_math_set_ops`
//! - `hp_adv_indexing_ops`
//! - `hp_autograd_higher_hooks_ops`
//! - `hp_fp8_dlpack_meta_ops`
//! - `hp_foreach_dist_ops`

use std::sync::Arc;

use fire_distributed::{
    all_gather_into_tensor, all_reduce, broadcast, reduce_scatter_tensor, DistReduceOp,
    DistributedDataParallel, DistributedMuonAdamW, ProcessGroup,
};
use fire_nn::fp8_linear::Float8Linear;
use fire_nn::module::{call_with_hooks, ModuleHooks};
use fire_nn::{Linear, Module};
use fire_optim::{AdamW, AdamWConfig, AdjustLrFn, MuonConfig};
use fire_tensor::autograd::grad_ext;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::ops::foreach::{
    foreach_abs, foreach_add_list, foreach_add_list_, foreach_add_scalar, foreach_add_scalar_,
    foreach_clamp_max_, foreach_clamp_min_, foreach_div_list, foreach_div_list_,
    foreach_lerp_scalar, foreach_mul_list, foreach_mul_list_, foreach_mul_scalar,
    foreach_mul_scalar_, foreach_neg, foreach_norm, foreach_reciprocal, foreach_sqrt,
    foreach_sub_list, foreach_sub_list_,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{finfo, iinfo, DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f32, opt_f64, opt_isize, parse_shape,
    parse_signed_shape, req_field, req_isize, req_str,
};

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    let loss = out.mul(&w)?.sum_dims(&[], false)?;
    loss.backward()
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
}

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

fn opt_usize(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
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

fn parse_usize_array(val: &Value, key: &str) -> FireResult<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
        })?;
        if n < 0 {
            return Err(FireError::InvalidArgument(format!(
                "Field '{key}' elements must be non-negative, got {n}"
            )));
        }
        out.push(usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Field '{key}' element overflows usize"))
        })?);
    }
    Ok(out)
}

fn parse_tensor_list(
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

fn parse_nested_tensor_lists(
    payload: &Value,
    key: &str,
    device: Device,
) -> FireResult<Vec<Vec<Tensor>>> {
    let outer = req_field(payload, key)?
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(outer.len());
    for inner_val in outer {
        let inner = inner_val.as_array().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be arrays"))
        })?;
        let mut row = Vec::with_capacity(inner.len());
        for spec in inner {
            row.push(make_tensor(spec, device, false)?);
        }
        out.push(row);
    }
    Ok(out)
}

fn parse_special_f32(v: &Value) -> FireResult<f32> {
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

fn tensor_to_i64_vec(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer tensor (I32/I64), got {other}"
        ))),
    }
}

fn parse_fp8_dtype(name: &str) -> FireResult<DType> {
    match name {
        "f8e4m3fn" => Ok(DType::F8E4M3Fn),
        "f8e5m2" => Ok(DType::F8E5M2),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported FP8 dtype: {other}"
        ))),
    }
}

fn parse_hp_dtype(name: &str) -> FireResult<DType> {
    match name {
        "f32" => Ok(DType::F32),
        "f64" => Ok(DType::F64),
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        "f8e4m3fn" => Ok(DType::F8E4M3Fn),
        "f8e5m2" => Ok(DType::F8E5M2),
        "i32" => Ok(DType::I32),
        "i64" => Ok(DType::I64),
        "i8" => Ok(DType::I8),
        "u8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dtype: {other}"
        ))),
    }
}

fn parse_reduce_op(name: &str) -> FireResult<DistReduceOp> {
    match name {
        "sum" => Ok(DistReduceOp::Sum),
        "avg" => Ok(DistReduceOp::Avg),
        "min" => Ok(DistReduceOp::Min),
        "max" => Ok(DistReduceOp::Max),
        "product" => Ok(DistReduceOp::Product),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown reduce_op '{other}'"
        ))),
    }
}

/// Minimal 2-layer MLP (`silu(linear(x, w1, b1)) -> linear(h, w2)`) used for `dist_ddp_step`.
struct TwoLayerMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, None)?,
        })
    }
}

impl Module for TwoLayerMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.silu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut params = self.fc1.parameters();
        params.extend(self.fc2.parameters());
        params
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(3);
        for (name, t) in self.fc1.named_parameters() {
            params.push((format!("fc1.{name}"), t));
        }
        for (name, t) in self.fc2.named_parameters() {
            params.push((format!("fc2.{name}"), t));
        }
        params
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.fc1.to_device_dtype(device, dtype)?;
        self.fc2.to_device_dtype(device, dtype)
    }
}

/// Dispatches all 6 Wave 7 High-Priority contract operations.
pub fn dispatch_hp_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "hp_scan_transform_einsum_ops" => eval_scan_transform_einsum_ops(payload, device),
        "hp_math_set_ops" => eval_math_set_ops(payload, device),
        "hp_adv_indexing_ops" => eval_adv_indexing_ops(payload, device),
        "hp_autograd_higher_hooks_ops" => eval_autograd_higher_hooks_ops(payload, device),
        "hp_fp8_dlpack_meta_ops" => eval_fp8_dlpack_meta_ops(payload, device),
        "hp_foreach_dist_ops" => eval_foreach_dist_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown HP op: {other}"))),
    }
}

fn eval_scan_transform_einsum_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match fn_name {
        "cumsum" | "cumprod" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let out = if fn_name == "cumsum" {
                x.cumsum(dim)?
            } else {
                x.cumprod(dim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "roll" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let shifts = parse_signed_shape(req_field(payload, "shifts")?)?;
            let dims = match payload.get("dims") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_signed_shape(v)?),
            };
            let out = x.roll(&shifts, dims.as_deref())?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "flip" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dims = parse_signed_shape(req_field(payload, "dims")?)?;
            let out = x.flip(&dims)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "repeat" | "tile" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let key = if fn_name == "repeat" {
                "repeats"
            } else {
                "reps"
            };
            let reps = parse_usize_array(req_field(payload, key)?, key)?;
            let out = if fn_name == "repeat" {
                x.repeat(&reps)?
            } else {
                x.tile(&reps)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "unbind" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dim = opt_isize(payload, "dim", 0)?;
            let slices = x.unbind(dim)?;
            let shapes: Vec<Vec<usize>> = slices.iter().map(|s| s.dims().to_vec()).collect();
            let mut slice_vals = Vec::with_capacity(slices.len());
            for s in &slices {
                slice_vals.push(canon_tensor(s)?);
            }
            Ok(json!({
                "count": slices.len(),
                "shapes": shapes,
                "slices": slice_vals,
            }))
        }
        "movedim" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let src = parse_signed_shape(req_field(payload, "source")?)?;
            let dst = parse_signed_shape(req_field(payload, "destination")?)?;
            let out = x.movedim(&src, &dst)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("strides".into(), json!(out.strides().as_slice()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "diag" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let diagonal = opt_isize(payload, "diagonal", 0)?;
            let out = x.diag(diagonal)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "diagonal" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let offset = opt_isize(payload, "offset", 0)?;
            let dim1 = opt_isize(payload, "dim1", 0)?;
            let dim2 = opt_isize(payload, "dim2", 1)?;
            let out = x.diagonal(offset, dim1, dim2)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("strides".into(), json!(out.strides().as_slice()));
            res.insert("storage_offset".into(), json!(out.storage_offset()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "trace" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let out = x.trace()?;
            let mut res = Map::new();
            res.insert("value".into(), json!(canon_f32(out.item_f32()?)));
            if do_bwd {
                out.backward()?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "einsum" => {
            let eq = req_str(payload, "equation")?;
            let raw_ops = parse_tensor_list(payload, "operands", device, false)?;
            let ops: Vec<Tensor> = raw_ops
                .into_iter()
                .map(|t| t.with_requires_grad(do_bwd))
                .collect();
            let op_refs: Vec<&Tensor> = ops.iter().collect();
            let out = Tensor::einsum(eq, &op_refs)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                let mut grads = Vec::with_capacity(ops.len());
                for (i, op) in ops.iter().enumerate() {
                    grads.push(require_grad(op, &format!("operands[{i}]"))?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_scan_transform_einsum_ops fn '{other}'"
        ))),
    }
}

fn eval_math_set_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match fn_name {
        "asin" | "acos" | "atan" | "sinh" | "cosh" | "erf" | "erfc" | "expm1" | "log1p"
        | "floor" | "ceil" | "round" | "trunc" | "sign" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let out = match fn_name {
                "asin" => x.asin()?,
                "acos" => x.acos()?,
                "atan" => x.atan()?,
                "sinh" => x.sinh()?,
                "cosh" => x.cosh()?,
                "erf" => x.erf()?,
                "erfc" => x.erfc()?,
                "expm1" => x.expm1()?,
                "log1p" => x.log1p()?,
                "floor" => x.floor()?,
                "ceil" => x.ceil()?,
                "round" => x.round()?,
                "trunc" => x.trunc()?,
                "sign" => x.sign()?,
                _ => unreachable!(),
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "atan2" => {
            let y =
                make_tensor(req_field(payload, "y")?, device, false)?.with_requires_grad(do_bwd);
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let out = y.atan2(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_y".into(), json!(require_grad(&y, "y")?));
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "fmod" | "remainder" => {
            let a =
                make_tensor(req_field(payload, "a")?, device, false)?.with_requires_grad(do_bwd);
            let b = make_tensor(req_field(payload, "b")?, device, false)?;
            let out = if fn_name == "fmod" {
                a.fmod(&b)?
            } else {
                a.remainder(&b)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(res))
        }
        "lerp" => {
            let start = make_tensor(req_field(payload, "start")?, device, false)?
                .with_requires_grad(do_bwd);
            let end =
                make_tensor(req_field(payload, "end")?, device, false)?.with_requires_grad(do_bwd);
            let w_raw = req_field(payload, "weight")?;
            if w_raw.is_object() {
                let w = make_tensor(w_raw, device, false)?.with_requires_grad(do_bwd);
                let out = start.lerp_tensor(&end, &w)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("values".into(), json!(canon_tensor(&out)?));
                if do_bwd {
                    weighted_backward(&out)?;
                    res.insert("grad_start".into(), json!(require_grad(&start, "start")?));
                    res.insert("grad_end".into(), json!(require_grad(&end, "end")?));
                    res.insert("grad_weight".into(), json!(require_grad(&w, "weight")?));
                }
                Ok(Value::Object(res))
            } else {
                let wf = w_raw.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("lerp weight must be a float or tensor spec".into())
                })?;
                let out = start.lerp_scalar(&end, wf)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("values".into(), json!(canon_tensor(&out)?));
                if do_bwd {
                    weighted_backward(&out)?;
                    res.insert("grad_start".into(), json!(require_grad(&start, "start")?));
                    res.insert("grad_end".into(), json!(require_grad(&end, "end")?));
                }
                Ok(Value::Object(res))
            }
        }
        "nan_to_num" => {
            let shape = parse_shape(req_field(payload, "shape")?)?;
            let raw_arr = req_field(payload, "x_special")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("x_special must be an array".into()))?;
            let mut raw_vals = Vec::with_capacity(raw_arr.len());
            for item in raw_arr {
                raw_vals.push(parse_special_f32(item)?);
            }
            let x = Tensor::from_f32(&raw_vals, &shape, device)?;
            let nan_v = opt_f64(payload, "nan", 0.0)?;
            let posinf_v = opt_f64(payload, "posinf", 1e4)?;
            let neginf_v = opt_f64(payload, "neginf", -1e4)?;
            let out = x.nan_to_num(nan_v, posinf_v, neginf_v)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "one_hot" => {
            let idx = make_tensor(req_field(payload, "indices")?, device, true)?;
            let num_classes = opt_isize(payload, "num_classes", -1)?;
            let out = idx.one_hot(num_classes)?;
            Ok(json!({
                "shape": out.dims(),
                "values": tensor_to_i64_vec(&out)?,
            }))
        }
        "nonzero" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let out = x.nonzero()?;
            Ok(json!({
                "shape": out.dims(),
                "indices": tensor_to_i64_vec(&out)?,
            }))
        }
        "unique" => {
            let x_spec = req_field(payload, "x")?;
            let is_int = x_spec.get("i32_data").is_some();
            let x = make_tensor(x_spec, device, is_int)?;
            let sorted = opt_bool(payload, "sorted", true)?;
            let ret_inv = opt_bool(payload, "return_inverse", true)?;
            let ret_cnt = opt_bool(payload, "return_counts", true)?;
            let (vals, inv_opt, cnt_opt) = x.unique(sorted, ret_inv, ret_cnt)?;
            let mut res = Map::new();
            if is_int {
                res.insert("values".into(), json!(tensor_to_i64_vec(&vals)?));
            } else {
                res.insert("values".into(), json!(canon_tensor(&vals)?));
            }
            if let Some(inv) = inv_opt {
                res.insert("inverse".into(), json!(tensor_to_i64_vec(&inv)?));
            }
            if let Some(cnt) = cnt_opt {
                res.insert("counts".into(), json!(tensor_to_i64_vec(&cnt)?));
            }
            Ok(Value::Object(res))
        }
        "bincount" => {
            let x = make_tensor(req_field(payload, "x")?, device, true)?;
            let minlength = opt_usize(payload, "minlength", 0)?;
            if let Some(w_spec) = payload.get("weights").filter(|v| !v.is_null()) {
                let w = make_tensor(w_spec, device, false)?;
                let out = x.bincount(Some(&w), minlength)?;
                let out_f32 = out.to_dtype(DType::F32)?;
                Ok(json!({
                    "shape": out.dims(),
                    "values": canon_tensor(&out_f32)?,
                }))
            } else {
                let out = x.bincount(None, minlength)?;
                Ok(json!({
                    "shape": out.dims(),
                    "values": tensor_to_i64_vec(&out)?,
                }))
            }
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_math_set_ops fn '{other}'"
        ))),
    }
}

fn eval_adv_indexing_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match fn_name {
        "scatter" | "scatter_add" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            let src =
                make_tensor(req_field(payload, "src")?, device, false)?.with_requires_grad(do_bwd);
            let out = if fn_name == "scatter" {
                x.scatter(dim, &index, &src)?
            } else {
                x.scatter_add(dim, &index, &src)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_src".into(), json!(require_grad(&src, "src")?));
            }
            Ok(Value::Object(res))
        }
        "scatter_scalar" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            let value = req_f64(payload, "value")?;
            let out = x.scatter_scalar(dim, &index, value)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "take_along_dim" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let indices = make_tensor(req_field(payload, "indices")?, device, true)?;
            let dim = req_isize(payload, "dim")?;
            let out = x.take_along_dim(&indices, dim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "index_add" | "index_copy" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            let source = make_tensor(req_field(payload, "source")?, device, false)?
                .with_requires_grad(do_bwd);
            let out = if fn_name == "index_add" {
                let alpha = opt_f64(payload, "alpha", 1.0)?;
                x.index_add(dim, &index, &source, alpha)?
            } else {
                x.index_copy(dim, &index, &source)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert(
                    "grad_source".into(),
                    json!(require_grad(&source, "source")?),
                );
            }
            Ok(Value::Object(res))
        }
        "index_fill" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            let value = req_f64(payload, "value")?;
            let out = x.index_fill(dim, &index, value)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "adv_index" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let indices = parse_tensor_list(payload, "indices", device, true)?;
            let out = x.adv_index(&indices)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "adv_index_put" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let indices = parse_tensor_list(payload, "indices", device, true)?;
            let values = make_tensor(req_field(payload, "values")?, device, false)?
                .with_requires_grad(do_bwd);
            let accumulate = opt_bool(payload, "accumulate", false)?;
            let out = x.adv_index_put(&indices, &values, accumulate)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert(
                    "grad_values".into(),
                    json!(require_grad(&values, "values")?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_adv_indexing_ops fn '{other}'"
        ))),
    }
}

fn eval_autograd_higher_hooks_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "grad_create_graph" => {
            let expr = req_str(payload, "expr")?;
            let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
            let y = match expr {
                "cubic" => x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?,
                "sin_sq" => {
                    let s = x.sin()?;
                    s.mul(&s)?.sum_dims(&[], false)?
                }
                "quadratic_mm" => {
                    let w = make_tensor(req_field(payload, "w")?, device, false)?;
                    let proj = x.matmul(&w)?;
                    proj.mul(&proj)?.sum_dims(&[], false)?
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown grad_create_graph expr '{other}'"
                    )));
                }
            };
            let g1 = grad_ext(
                std::slice::from_ref(&y),
                std::slice::from_ref(&x),
                None,
                true,
                true,
                false,
            )?
            .into_iter()
            .next()
            .flatten()
            .ok_or_else(|| FireError::BackendError("Missing 1st-order gradient".into()))?;
            let wg = Tensor::deterministic_sin(g1.dims(), 77.0, 1.0, g1.device())?;
            let g2_loss = g1.mul(&wg)?.sum_dims(&[], false)?;
            let g2 = grad_ext(&[g2_loss], &[x], None, false, false, false)?
                .into_iter()
                .next()
                .flatten()
                .ok_or_else(|| FireError::BackendError("Missing 2nd-order gradient".into()))?;
            Ok(json!({
                "y": canon_f32(y.item_f32()?),
                "grad1": canon_tensor(&g1)?,
                "grad2": canon_tensor(&g2)?,
            }))
        }
        "tensor_hook" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
            let scale = opt_f32(payload, "scale", 1.5)?;
            let hook_scale = opt_f32(payload, "hook_scale", 2.0)?;
            let remove_second = opt_bool(payload, "remove_second", true)?;

            let h1 = x.register_hook(move |g| {
                let s = Tensor::full(&[1], hook_scale, g.device())?;
                Ok(Some(g.mul(&s)?))
            })?;
            let h2 = x.register_hook(|g| {
                let add = Tensor::full(&[1], 10.0, g.device())?;
                Ok(Some(g.add(&add)?))
            })?;
            if remove_second {
                h2.remove();
            }
            let scale_t = Tensor::full(&[1], scale, device)?;
            let loss = x.mul(&x)?.mul(&scale_t)?.sum_dims(&[], false)?;
            let bwd_res = loss.backward();
            h1.remove();
            if !remove_second {
                h2.remove();
            }
            bwd_res?;
            Ok(json!({ "grad_x": require_grad(&x, "x")? }))
        }
        "custom_function" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
            let scale = opt_f32(payload, "scale", 1.5)?;
            let bias = opt_f32(payload, "bias", 0.25)?;
            let raw_out = no_grad(|| -> FireResult<Tensor> {
                let s = Tensor::full(&[1], scale, x.device())?;
                let b = Tensor::full(&[1], bias, x.device())?;
                x.mul(&x)?.mul(&s)?.add(&b)
            })?;
            let out = apply_custom_function(
                std::slice::from_ref(&x),
                raw_out,
                std::slice::from_ref(&x),
                move |saved, grad_out| {
                    let factor = Tensor::full(&[1], 2.0 * scale, grad_out.device())?;
                    let dx = grad_out.mul(&saved[0].mul(&factor)?)?;
                    Ok(vec![Some(dx)])
                },
            )?;
            weighted_backward(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": require_grad(&x, "x")?,
            }))
        }
        "module_hooks" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
            let w =
                make_tensor(req_field(payload, "weight")?, device, false)?.with_requires_grad(true);
            let b =
                make_tensor(req_field(payload, "bias")?, device, false)?.with_requires_grad(true);
            let pre_scale = opt_f32(payload, "pre_scale", 1.0)?;
            let post_add = opt_f32(payload, "post_add", 0.0)?;
            let bwd_scale = opt_f32(payload, "bwd_scale", 1.0)?;

            let lin = Linear::from_tensors(w, Some(b))?;
            let hooks = ModuleHooks::new();
            let _h_pre = hooks.register_forward_pre_hook(move |inp| {
                let s = Tensor::full(&[1], pre_scale, inp.device())?;
                Ok(Some(inp.mul(&s)?))
            });
            let _h_fwd = hooks.register_forward_hook(move |_inp, out| {
                let a = Tensor::full(&[1], post_add, out.device())?;
                Ok(Some(out.add(&a)?))
            });
            let _h_bwd = hooks.register_full_backward_hook(move |grad_in| {
                let s = Tensor::full(&[1], bwd_scale, grad_in.device())?;
                Ok(Some(grad_in.mul(&s)?))
            });

            let out = call_with_hooks(&lin, &hooks, &x)?;
            weighted_backward(&out)?;
            let bias_t = lin
                .bias()
                .ok_or_else(|| FireError::BackendError("Missing Linear bias".into()))?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": require_grad(&x, "x")?,
                "grad_w": require_grad(lin.weight(), "weight")?,
                "grad_b": require_grad(bias_t, "bias")?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_autograd_higher_hooks_ops fn '{other}'"
        ))),
    }
}

fn eval_fp8_dlpack_meta_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "fp8_roundtrip" => {
            let dt = parse_fp8_dtype(req_str(payload, "dtype")?)?;
            let vals_arr = req_field(payload, "values")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("values must be an array".into()))?;
            let mut raw_vals = Vec::with_capacity(vals_arr.len());
            for v in vals_arr {
                raw_vals.push(parse_special_f32(v)?);
            }
            let t = Tensor::from_f32(&raw_vals, &[raw_vals.len()], device)?;
            let t_fp8 = t.to_dtype(dt)?;
            let raw_bytes: Vec<u8> = t_fp8.to_bytes()?;
            let back = t_fp8.to_dtype(DType::F32)?.to_f32_vec()?;
            let mut decoded = Vec::with_capacity(back.len());
            for v in back {
                if v.is_nan() {
                    decoded.push(json!("nan"));
                } else if v.is_infinite() {
                    decoded.push(json!(if v.is_sign_positive() { "inf" } else { "-inf" }));
                } else {
                    decoded.push(json!(canon_f32(v)));
                }
            }
            Ok(json!({
                "bytes": raw_bytes,
                "decoded": decoded,
            }))
        }
        "scaled_mm" => {
            let a_f32 = make_tensor(req_field(payload, "a")?, device, false)?;
            let b_f32 = make_tensor(req_field(payload, "b")?, device, false)?;
            let a_dt = parse_fp8_dtype(
                payload
                    .get("a_dtype")
                    .and_then(Value::as_str)
                    .unwrap_or("f8e4m3fn"),
            )?;
            let b_dt = parse_fp8_dtype(
                payload
                    .get("b_dtype")
                    .and_then(Value::as_str)
                    .unwrap_or("f8e4m3fn"),
            )?;
            let out_dt = parse_hp_dtype(
                payload
                    .get("out_dtype")
                    .and_then(Value::as_str)
                    .unwrap_or("f32"),
            )?;
            let a_fp8 = a_f32.to_dtype(a_dt)?;
            let b_fp8 = b_f32
                .to_dtype(b_dt)?
                .transpose(0, 1)?
                .contiguous()?
                .transpose(0, 1)?;
            let scale_a = opt_f32(payload, "scale_a", 1.0)?;
            let scale_b = opt_f32(payload, "scale_b", 1.0)?;
            let use_fast_accum = opt_bool(payload, "use_fast_accum", false)?;
            let bias = match payload.get("bias").filter(|v| !v.is_null()) {
                Some(spec) => Some(make_tensor(spec, device, false)?.to_dtype(out_dt)?),
                None => None,
            };
            let out = Tensor::scaled_mm(
                &a_fp8,
                &b_fp8,
                scale_a,
                scale_b,
                bias.as_ref(),
                out_dt,
                use_fast_accum,
            )?;
            let out_f32 = if out.dtype() == DType::F32 {
                out.clone()
            } else {
                out.to_dtype(DType::F32)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out_f32)?,
            }))
        }
        "float8_linear" => {
            let do_bwd = opt_bool(payload, "backward", true)?;
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b = match payload.get("bias").filter(|v| !v.is_null()) {
                Some(spec) => Some(make_tensor(spec, device, false)?.with_requires_grad(do_bwd)),
                None => None,
            };
            let layer = Float8Linear::from_tensors(w.clone(), b.clone())?;
            let out = layer.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                if let Some(ref bias_t) = b {
                    res.insert("grad_b".into(), json!(require_grad(bias_t, "bias")?));
                }
            }
            Ok(Value::Object(res))
        }
        "finfo_iinfo" => {
            let dt = parse_hp_dtype(req_str(payload, "dtype")?)?;
            if dt.is_floating_point() {
                let fi = finfo(dt)?;
                Ok(json!({
                    "kind": "finfo",
                    "bits": fi.bits,
                    "eps": fi.eps,
                    "max": fi.max,
                    "min": fi.min,
                    "tiny": fi.tiny,
                    "smallest_normal": fi.smallest_normal,
                    "resolution": fi.resolution,
                }))
            } else {
                let ii = iinfo(dt)?;
                let min_i64 = i64::try_from(ii.min).map_err(|_| {
                    FireError::InvalidArgument(format!("iinfo min {} overflows i64", ii.min))
                })?;
                let max_i64 = i64::try_from(ii.max).map_err(|_| {
                    FireError::InvalidArgument(format!("iinfo max {} overflows i64", ii.max))
                })?;
                Ok(json!({
                    "kind": "iinfo",
                    "bits": ii.bits,
                    "min": min_i64,
                    "max": max_i64,
                }))
            }
        }
        "empty_like" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dt_name_opt = payload.get("dtype").and_then(Value::as_str);
            let target_dt = match dt_name_opt {
                Some(s) => Some(parse_hp_dtype(s)?),
                None => None,
            };
            let out = x.empty_like(target_dt, None)?;
            Ok(json!({
                "shape": out.dims(),
                "strides": out.strides().as_slice(),
                "dtype": dt_name_opt.unwrap_or("f32"),
                "numel": out.numel(),
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_fp8_dlpack_meta_ops fn '{other}'"
        ))),
    }
}

fn eval_foreach_dist_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "foreach_scalar" => {
            let subop = req_str(payload, "subop")?;
            let ts = parse_tensor_list(payload, "tensors", device, false)?;
            let scalar = req_f64(payload, "scalar")?;
            let inplace = opt_bool(payload, "inplace", false)?;
            let out: Vec<Tensor> = match (subop, inplace) {
                ("add", false) => foreach_add_scalar(&ts, scalar)?,
                ("add", true) => {
                    foreach_add_scalar_(&ts, scalar)?;
                    ts
                }
                ("mul", false) => foreach_mul_scalar(&ts, scalar)?,
                ("mul", true) => {
                    foreach_mul_scalar_(&ts, scalar)?;
                    ts
                }
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach_scalar op '{subop}'"
                    )));
                }
            };
            let mut outputs = Vec::with_capacity(out.len());
            for t in &out {
                outputs.push(canon_tensor(t)?);
            }
            Ok(json!({ "outputs": outputs }))
        }
        "foreach_list" => {
            let subop = req_str(payload, "subop")?;
            let a = parse_tensor_list(payload, "a", device, false)?;
            let b = parse_tensor_list(payload, "b", device, false)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let inplace = opt_bool(payload, "inplace", false)?;
            let out: Vec<Tensor> = match (subop, inplace) {
                ("add", false) => foreach_add_list(&a, &b, alpha)?,
                ("add", true) => {
                    foreach_add_list_(&a, &b, alpha)?;
                    a
                }
                ("sub", false) => foreach_sub_list(&a, &b, alpha)?,
                ("sub", true) => {
                    foreach_sub_list_(&a, &b, alpha)?;
                    a
                }
                ("mul", false) => foreach_mul_list(&a, &b)?,
                ("mul", true) => {
                    foreach_mul_list_(&a, &b)?;
                    a
                }
                ("div", false) => foreach_div_list(&a, &b)?,
                ("div", true) => {
                    foreach_div_list_(&a, &b)?;
                    a
                }
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach_list op '{subop}'"
                    )));
                }
            };
            let mut outputs = Vec::with_capacity(out.len());
            for t in &out {
                outputs.push(canon_tensor(t)?);
            }
            Ok(json!({ "outputs": outputs }))
        }
        "foreach_lerp" => {
            let start = parse_tensor_list(payload, "start", device, false)?;
            let end = parse_tensor_list(payload, "end", device, false)?;
            let weight = req_f64(payload, "weight")?;
            let out = foreach_lerp_scalar(&start, &end, weight)?;
            let mut outputs = Vec::with_capacity(out.len());
            for t in &out {
                outputs.push(canon_tensor(t)?);
            }
            Ok(json!({ "outputs": outputs }))
        }
        "foreach_unary" => {
            let subop = req_str(payload, "subop")?;
            let ts = parse_tensor_list(payload, "tensors", device, false)?;
            let out: Vec<Tensor> = match subop {
                "neg" => foreach_neg(&ts)?,
                "abs" => foreach_abs(&ts)?,
                "sqrt" => foreach_sqrt(&ts)?,
                "reciprocal" => foreach_reciprocal(&ts)?,
                "clamp_min" => {
                    let bound = req_f64(payload, "bound")?;
                    foreach_clamp_min_(&ts, bound)?;
                    ts
                }
                "clamp_max" => {
                    let bound = req_f64(payload, "bound")?;
                    foreach_clamp_max_(&ts, bound)?;
                    ts
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach_unary op '{other}'"
                    )));
                }
            };
            let mut outputs = Vec::with_capacity(out.len());
            for t in &out {
                outputs.push(canon_tensor(t)?);
            }
            Ok(json!({ "outputs": outputs }))
        }
        "foreach_norm" => {
            let ts = parse_tensor_list(payload, "tensors", device, false)?;
            let ord_val = match payload.get("ord") {
                None | Some(Value::Null) => 2.0,
                Some(v) if v.as_str() == Some("inf") => f64::INFINITY,
                Some(v) if v.as_str() == Some("-inf") => f64::NEG_INFINITY,
                Some(v) => v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("foreach_norm ord must be float or 'inf'".into())
                })?,
            };
            let norms = foreach_norm(&ts, ord_val)?;
            let mut out = Vec::with_capacity(norms.len());
            for n in &norms {
                out.push(canon_f32(n.item_f32()?));
            }
            Ok(json!({ "norms": out }))
        }
        "dist_collective" => eval_dist_collective(payload, device),
        "dist_ddp_step" => eval_dist_ddp_step(payload, device),
        "dist_sharded_muon_adamw" => eval_dist_sharded_muon_adamw(payload, device),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown hp_foreach_dist_ops fn '{other}'"
        ))),
    }
}

fn eval_dist_collective(payload: &Value, device: Device) -> FireResult<Value> {
    let collective = req_str(payload, "collective")?;
    let backend = payload
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("inproc");
    let ranks = parse_tensor_list(payload, "ranks", device, false)?;
    let ws = ranks.len();
    if ws == 0 {
        return Err(FireError::InvalidArgument(
            "dist_collective requires >= 1 rank".into(),
        ));
    }

    let reduce_op = match collective {
        "all_reduce" => {
            let name = payload
                .get("reduce_op")
                .and_then(Value::as_str)
                .unwrap_or("sum");
            Some(parse_reduce_op(name)?)
        }
        "reduce_scatter" => {
            let name = payload
                .get("reduce_op")
                .and_then(Value::as_str)
                .unwrap_or("sum");
            let op = parse_reduce_op(name)?;
            if !matches!(op, DistReduceOp::Sum | DistReduceOp::Avg) {
                return Err(FireError::InvalidArgument(format!(
                    "Unsupported reduce_scatter op '{name}'"
                )));
            }
            Some(op)
        }
        "broadcast" | "all_gather" => None,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown collective '{other}'"
            )));
        }
    };

    let src_rank: usize = if collective == "broadcast" {
        let raw = opt_isize(payload, "src_rank", 0)?;
        if raw < 0 || (raw as usize) >= ws {
            return Err(FireError::OutOfBounds(format!(
                "broadcast src_rank {raw} out of bounds for world_size {ws}"
            )));
        }
        raw as usize
    } else {
        0
    };

    if collective == "reduce_scatter" {
        for t in &ranks {
            if t.rank() == 0 || !t.dims()[0].is_multiple_of(ws) {
                return Err(FireError::ShapeMismatch(format!(
                    "reduce_scatter dim 0 must be divisible by world_size ({ws}), got {}",
                    t.shape()
                )));
            }
        }
    }

    let groups: Vec<Arc<ProcessGroup>> = match backend {
        "inproc" => ProcessGroup::init_inproc(ws)?,
        "tcp" => ProcessGroup::init_tcp_ephemeral(ws)?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown distributed backend '{other}'"
            )));
        }
    };

    let rank_results: Vec<FireResult<Vec<f64>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ws);
        for (pg, tensor) in groups.into_iter().zip(ranks) {
            handles.push(scope.spawn(move || -> FireResult<Vec<f64>> {
                match collective {
                    "all_reduce" => {
                        let op = reduce_op.expect("validated all_reduce op");
                        all_reduce(&pg, &tensor, op, false)?.wait()?;
                        canon_tensor(&tensor)
                    }
                    "broadcast" => {
                        broadcast(&pg, &tensor, src_rank, false)?.wait()?;
                        canon_tensor(&tensor)
                    }
                    "all_gather" => {
                        let out_dims: Vec<usize> = if tensor.rank() == 0 {
                            vec![ws]
                        } else {
                            let mut d = tensor.dims().to_vec();
                            d[0] *= ws;
                            d
                        };
                        let out = Tensor::zeros(&out_dims, tensor.dtype(), tensor.device())?;
                        all_gather_into_tensor(&pg, &out, &tensor, false)?.wait()?;
                        canon_tensor(&out)
                    }
                    "reduce_scatter" => {
                        let op = reduce_op.expect("validated reduce_scatter op");
                        let mut out_dims = tensor.dims().to_vec();
                        out_dims[0] /= ws;
                        let out = Tensor::zeros(&out_dims, tensor.dtype(), tensor.device())?;
                        reduce_scatter_tensor(&pg, &out, &tensor, op, false)?.wait()?;
                        canon_tensor(&out)
                    }
                    _ => unreachable!(),
                }
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| {
                    FireError::BackendError("Distributed worker thread panicked".into())
                })?
            })
            .collect()
    });

    let mut rank_outputs = Vec::with_capacity(ws);
    for r in rank_results {
        rank_outputs.push(r?);
    }
    Ok(json!({ "rank_outputs": rank_outputs }))
}

fn eval_dist_ddp_step(payload: &Value, device: Device) -> FireResult<Value> {
    let w1_base = make_tensor(req_field(payload, "w1")?, device, false)?;
    let b1_base = make_tensor(req_field(payload, "b1")?, device, false)?;
    let w2_base = make_tensor(req_field(payload, "w2")?, device, false)?;
    let inputs = parse_tensor_list(payload, "inputs", device, false)?;
    let targets = parse_tensor_list(payload, "targets", device, true)?;
    let lr = opt_f32(payload, "lr", 0.05)?;

    if inputs.len() != targets.len() || inputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "dist_ddp_step requires matching non-empty inputs/targets".into(),
        ));
    }
    let ws = inputs.len();
    if payload.get("world_size").is_some_and(|v| !v.is_null()) {
        let req_ws = opt_usize(payload, "world_size", ws)?;
        if req_ws != ws {
            return Err(FireError::InvalidArgument(format!(
                "dist_ddp_step world_size ({req_ws}) does not match inputs length ({ws})"
            )));
        }
    }
    let groups = ProcessGroup::init_inproc(ws)?;

    let mut per_rank_data = Vec::with_capacity(ws);
    for ((pg, x_r), t_r) in groups.into_iter().zip(inputs).zip(targets) {
        let w1 = no_grad(|| w1_base.clone_tensor())?.with_requires_grad(true);
        let b1 = no_grad(|| b1_base.clone_tensor())?.with_requires_grad(true);
        let w2 = no_grad(|| w2_base.clone_tensor())?.with_requires_grad(true);
        per_rank_data.push((pg, w1, b1, w2, x_r, t_r));
    }

    type DdpWeights = (Vec<f64>, Vec<f64>, Vec<f64>);
    let results: Vec<FireResult<DdpWeights>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ws);
        for (pg, w1, b1, w2, x_r, t_r) in per_rank_data {
            handles.push(scope.spawn(move || {
                let mlp = TwoLayerMlp::new(w1, b1, w2)?;
                let ddp = DistributedDataParallel::new(mlp, pg)?;
                let logits = ddp.forward(&x_r)?;
                let loss = logits.cross_entropy(&t_r)?;
                loss.backward()?;
                ddp.sync_gradients()?;
                let mut opt = AdamW::new(
                    ddp.parameters(),
                    AdamWConfig {
                        lr,
                        beta1: 0.9,
                        beta2: 0.999,
                        eps: 1e-8,
                        weight_decay: 0.01,
                    },
                );
                opt.step()?;
                let w1_out = canon_tensor(ddp.module().fc1.weight())?;
                let b1_out = canon_tensor(
                    ddp.module()
                        .fc1
                        .bias()
                        .ok_or_else(|| FireError::BackendError("Missing fc1 bias".into()))?,
                )?;
                let w2_out = canon_tensor(ddp.module().fc2.weight())?;
                Ok((w1_out, b1_out, w2_out))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| FireError::BackendError("DDP worker thread panicked".into()))?
            })
            .collect()
    });

    let mut first: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
    for res in results {
        let val = res?;
        if first.is_none() {
            first = Some(val);
        }
    }
    let (w1, b1, w2) = first.ok_or_else(|| FireError::BackendError("Missing DDP result".into()))?;
    Ok(json!({
        "w1": w1,
        "b1": b1,
        "w2": w2,
    }))
}

fn eval_dist_sharded_muon_adamw(payload: &Value, device: Device) -> FireResult<Value> {
    let ws = opt_usize(payload, "world_size", 2)?;
    if ws == 0 {
        return Err(FireError::InvalidArgument(
            "dist_sharded_muon_adamw requires world_size >= 1".into(),
        ));
    }
    let muon_base = parse_tensor_list(payload, "muon_params", device, false)?;
    let adam_base = parse_tensor_list(payload, "adam_params", device, false)?;
    let muon_grads = parse_nested_tensor_lists(payload, "muon_grads_per_rank", device)?;
    let adam_grads = parse_nested_tensor_lists(payload, "adam_grads_per_rank", device)?;
    if muon_grads.len() != ws || adam_grads.len() != ws {
        return Err(FireError::InvalidArgument(
            "grad lists must match world_size".into(),
        ));
    }
    let muon_lr = opt_f64(payload, "muon_lr", 0.02)?;
    let adam_lr = opt_f32(payload, "adam_lr", 0.01)?;
    let steps = opt_usize(payload, "steps", 2)?;
    if steps == 0 {
        return Err(FireError::InvalidArgument(
            "dist_sharded_muon_adamw requires steps >= 1".into(),
        ));
    }

    let muon_cfg = MuonConfig {
        lr: muon_lr,
        weight_decay: 0.01,
        momentum: 0.95,
        nesterov: true,
        eps: 1e-7,
        ns_steps: 5,
        adjust_lr_fn: AdjustLrFn::Original,
        ..MuonConfig::default()
    };
    let adam_cfg = AdamWConfig {
        lr: adam_lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let groups = ProcessGroup::init_inproc(ws)?;
    let mut per_rank_data = Vec::with_capacity(ws);
    for ((pg, m_gs), a_gs) in groups.into_iter().zip(muon_grads).zip(adam_grads) {
        if m_gs.len() != muon_base.len() || a_gs.len() != adam_base.len() {
            return Err(FireError::InvalidArgument(
                "Per-rank gradient count must match parameter count".into(),
            ));
        }
        let mut m_ps = Vec::with_capacity(muon_base.len());
        for p in &muon_base {
            m_ps.push(no_grad(|| p.clone_tensor())?.with_requires_grad(true));
        }
        let mut a_ps = Vec::with_capacity(adam_base.len());
        for p in &adam_base {
            a_ps.push(no_grad(|| p.clone_tensor())?.with_requires_grad(true));
        }
        per_rank_data.push((pg, m_ps, a_ps, m_gs, a_gs));
    }

    type ShardedParamPair = (Vec<Vec<f64>>, Vec<Vec<f64>>);
    let results: Vec<FireResult<ShardedParamPair>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ws);
        for (pg, m_ps, a_ps, m_gs, a_gs) in per_rank_data {
            handles.push(scope.spawn(move || {
                let mut opt =
                    DistributedMuonAdamW::new(pg, m_ps.clone(), a_ps.clone(), muon_cfg, adam_cfg)?;
                for _ in 0..steps {
                    for (p, g) in m_ps.iter().zip(m_gs.iter()) {
                        p.set_grad(Some(no_grad(|| g.clone_tensor())?));
                    }
                    for (p, g) in a_ps.iter().zip(a_gs.iter()) {
                        p.set_grad(Some(no_grad(|| g.clone_tensor())?));
                    }
                    opt.step()?;
                }
                let mut m_out = Vec::with_capacity(m_ps.len());
                for p in &m_ps {
                    m_out.push(canon_tensor(p)?);
                }
                let mut a_out = Vec::with_capacity(a_ps.len());
                for p in &a_ps {
                    a_out.push(canon_tensor(p)?);
                }
                Ok((m_out, a_out))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().map_err(|_| {
                    FireError::BackendError("DistributedMuonAdamW worker thread panicked".into())
                })?
            })
            .collect()
    });

    let mut first: Option<ShardedParamPair> = None;
    for res in results {
        let val = res?;
        if first.is_none() {
            first = Some(val);
        }
    }
    let (muon_params, adam_params) = first
        .ok_or_else(|| FireError::BackendError("Missing DistributedMuonAdamW result".into()))?;
    Ok(json!({
        "muon_params": muon_params,
        "adam_params": adam_params,
    }))
}
