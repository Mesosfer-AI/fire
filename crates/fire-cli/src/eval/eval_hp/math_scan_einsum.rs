//! Wave 7 scan/transform/einsum and math/set handlers.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, parse_shape,
    parse_signed_shape, req_field, req_isize, req_str,
};
use super::{opt_usize, parse_special_f32, parse_tensor_list, require_grad, weighted_backward};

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

fn tensor_to_i64_vec(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer tensor (I32/I64), got {other}"
        ))),
    }
}

pub(super) fn eval_scan_transform_einsum_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

pub(super) fn eval_math_set_ops(payload: &Value, device: Device) -> FireResult<Value> {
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
