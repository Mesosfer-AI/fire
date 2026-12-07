//! Parity evaluation engine implementing all 22 contract operations on the real Fire runtime.

#[path = "eval_adv.rs"]
mod eval_adv;
#[path = "eval_comp.rs"]
mod eval_comp;
#[path = "eval_dropin.rs"]
mod eval_dropin;
#[path = "eval_full.rs"]
mod eval_full;
#[path = "eval_hp.rs"]
mod eval_hp;
#[path = "eval_med.rs"]
mod eval_med;
#[path = "eval_surface.rs"]
mod eval_surface;
#[path = "eval_wave14.rs"]
mod eval_wave14;

use std::time::{SystemTime, UNIX_EPOCH};

use fire_backend::{execution_stats, igpu_is_available, BinaryOp, UnaryOp};
use fire_compile::{CompiledGraph, GraphBuilder};
use fire_optim::{AdamW, AdamWConfig};
use fire_tensor::{checkpoint::checkpoint, CompareOp, Tensor};
use fire_types::{Device, FireError, FireResult};
use serde_json::{json, Value};

/// Formats the current wall-clock UTC time as an ISO-8601 timestamp without external crates.
pub fn utc_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs();
    let micros = dur.subsec_micros();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    // Howard Hinnant's civil-from-days algorithm (UTC Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{micros:06}+00:00")
}

/// Canonical IEEE round-half-to-even normalization matching `pytorch_oracle_driver.py`.
pub fn canon_f32(v: f32) -> f64 {
    let r = (v as f64 * 1000.0).round_ties_even() / 1000.0;
    if r.abs() < 1e-6 {
        0.0
    } else {
        r
    }
}

fn canon_tensor(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = t.to_f32_vec()?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if !v.is_finite() {
            return Err(FireError::BackendError(format!(
                "Non-finite output float encountered: {v}"
            )));
        }
        out.push(canon_f32(v));
    }
    Ok(out)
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

fn req_isize(obj: &Value, key: &str) -> FireResult<isize> {
    let v = req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer")))?;
    isize::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{key}' out of isize range")))
}

fn opt_f32(obj: &Value, key: &str, default: f32) -> FireResult<f32> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

fn opt_f64(obj: &Value, key: &str, default: f64) -> FireResult<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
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
            let val = isize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' out of isize range"))
            })?;
            Ok(Some(val))
        }
    }
}

fn parse_signed_shape(val: &Value) -> FireResult<Vec<isize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument("Shape must be an array".into()))?;
    let mut dims = Vec::with_capacity(arr.len());
    for d in arr {
        let n = d
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument("Shape dim must be an integer".into()))?;
        let sz = isize::try_from(n)
            .map_err(|_| FireError::InvalidArgument("Shape dim overflows isize".into()))?;
        dims.push(sz);
    }
    Ok(dims)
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

pub(crate) fn make_tensor(spec: &Value, device: Device, require_i32: bool) -> FireResult<Tensor> {
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let mut numel: usize = 1;
    for &d in &shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))?;
    }
    if let Some(arr) = spec.get("bool_data").and_then(Value::as_array) {
        if arr.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Expected {numel} bool elements, got {}",
                arr.len()
            )));
        }
        let mut vals = Vec::with_capacity(numel);
        for item in arr {
            let b = item.as_bool().ok_or_else(|| {
                FireError::InvalidArgument("bool_data must contain booleans".into())
            })?;
            vals.push(b);
        }
        return Tensor::from_bool(&vals, &shape, device);
    }
    if let Some(arr) = spec.get("i32_data").and_then(Value::as_array) {
        if arr.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Expected {numel} i32 elements, got {}",
                arr.len()
            )));
        }
        let mut vals = Vec::with_capacity(numel);
        for item in arr {
            let n = item.as_i64().ok_or_else(|| {
                FireError::InvalidArgument("i32_data must contain integers".into())
            })?;
            vals.push(i32::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("i32_data element {n} out of i32 range"))
            })?);
        }
        return Tensor::from_i32(&vals, &shape, device);
    }
    if let Some(arr) = spec.get("data").and_then(Value::as_array) {
        if arr.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Expected {numel} elements, got {}",
                arr.len()
            )));
        }
        if require_i32 {
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                let n = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("Integer tensor data must contain integers".into())
                })?;
                vals.push(i32::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!("Integer element {n} out of i32 range"))
                })?);
            }
            return Tensor::from_i32(&vals, &shape, device);
        }
        let mut vals = Vec::with_capacity(numel);
        for item in arr {
            let x = item.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Tensor data must contain numbers".into())
            })?;
            vals.push(x as f32);
        }
        return Tensor::from_f32(&vals, &shape, device);
    }
    match spec.get("gen").and_then(Value::as_str) {
        Some("sin") => {
            let seed = spec.get("seed").and_then(Value::as_f64).unwrap_or(0.0);
            let scale = spec.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
            let mut vals = Vec::with_capacity(numel);
            for i in 0..numel {
                vals.push((((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale) as f32);
            }
            Tensor::from_f32(&vals, &shape, device)
        }
        Some("mod") => {
            let seed = spec.get("seed").and_then(Value::as_i64).unwrap_or(0);
            let m = spec.get("mod").and_then(Value::as_i64).unwrap_or(1);
            if m <= 0 {
                return Err(FireError::InvalidArgument("mod must be > 0".into()));
            }
            let mut vals = Vec::with_capacity(numel);
            for i in 0..numel {
                vals.push((i as i64 * 7 + seed * 13).rem_euclid(m) as i32);
            }
            Tensor::from_i32(&vals, &shape, device)
        }
        _ => Err(FireError::InvalidArgument("Unsupported tensor spec".into())),
    }
}

fn eval_view_meta(payload: &Value, device: Device) -> FireResult<Value> {
    let mut t = make_tensor(req_field(payload, "x")?, device, false)?;
    if let Some(steps) = payload.get("views").and_then(Value::as_array) {
        for step in steps {
            match req_str(step, "kind")? {
                "transpose" => {
                    t = t.transpose(req_isize(step, "dim0")?, req_isize(step, "dim1")?)?;
                }
                "narrow" => {
                    let dim = req_isize(step, "dim")?;
                    let start = req_field(step, "start")?.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("narrow start must be int".into())
                    })?;
                    let length = req_field(step, "length")?.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("narrow length must be int".into())
                    })?;
                    if start < 0 || length < 0 {
                        return Err(FireError::OutOfBounds("narrow range out of bounds".into()));
                    }
                    t = t.narrow(dim, start as usize, length as usize)?;
                }
                "expand" => {
                    let target = parse_shape(req_field(step, "shape")?)?;
                    t = t.expand(&target)?;
                }
                "reshape" => {
                    let target = parse_shape(req_field(step, "shape")?)?;
                    t = t.reshape(&target)?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown view kind: {other}"
                    )))
                }
            }
        }
    }
    Ok(json!({
        "shape": t.dims(),
        "strides": t.strides().as_slice(),
        "storage_offset": t.storage_offset(),
        "is_contiguous": t.is_contiguous(),
        "numel": t.numel(),
        "storage_numel": t.storage_numel(),
        "values": canon_tensor(&t)?,
    }))
}

fn eval_elementwise(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let a = make_tensor(req_field(payload, "a")?, device, false)?;
    let out = match name {
        "silu" => a.silu()?,
        "gelu" => a.gelu()?,
        "relu" => a.relu()?,
        "exp" => a.exp()?,
        "log" => a.log()?,
        "tanh" => a.tanh()?,
        "sigmoid" => a.sigmoid()?,
        "neg" => a.neg()?,
        "abs" => a.abs()?,
        "sqrt" => a.sqrt()?,
        "rsqrt" => a.rsqrt()?,
        "add" | "sub" | "mul" | "div" => {
            let b = make_tensor(req_field(payload, "b")?, device, false)?;
            match name {
                "add" => a.add(&b)?,
                "sub" => a.sub(&b)?,
                "mul" => a.mul(&b)?,
                _ => a.div(&b)?,
            }
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown elementwise fn '{other}'"
            )))
        }
    };
    Ok(json!({ "shape": out.dims(), "values": canon_tensor(&out)? }))
}

fn eval_reduce(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let x = make_tensor(req_field(payload, "x")?, device, false)?;
    let dim = req_isize(payload, "dim")?;
    let keepdim = opt_bool(payload, "keepdim", false)?;
    if name == "argmax" {
        let idx = x.argmax_dim(dim, keepdim)?;
        return Ok(json!({ "shape": idx.dims(), "indices": idx.to_i32_vec()? }));
    }
    let out = match name {
        "sum" => x.sum_dim(dim, keepdim)?,
        "mean" => x.mean_dim(dim, keepdim)?,
        "var" => x.var_dim(dim, keepdim)?,
        "max" => x.max_dim(dim, keepdim)?,
        "softmax" => x.softmax(dim)?,
        "log_softmax" => x.log_softmax(dim)?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown reduce fn '{other}'"
            )))
        }
    };
    Ok(json!({ "shape": out.dims(), "values": canon_tensor(&out)? }))
}

fn eval_autograd_mlp(payload: &Value, device: Device) -> FireResult<Value> {
    let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
    let w1 = make_tensor(req_field(payload, "w1")?, device, false)?.with_requires_grad(true);
    let b1 = make_tensor(req_field(payload, "b1")?, device, false)?.with_requires_grad(true);
    let norm_w =
        make_tensor(req_field(payload, "norm_w")?, device, false)?.with_requires_grad(true);
    let w2 = make_tensor(req_field(payload, "w2")?, device, false)?.with_requires_grad(true);
    let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
    let eps = opt_f32(payload, "eps", 1e-5)?;
    let use_ckpt = opt_bool(payload, "checkpoint", false)?;

    let h3 = if use_ckpt {
        checkpoint(
            move |ins| {
                let h1 = ins[0].matmul(&ins[1].transpose(0, 1)?)?.add(&ins[2])?;
                let h2 = h1.silu()?;
                h2.rms_norm(&ins[3], eps)
            },
            &[x.clone(), w1.clone(), b1.clone(), norm_w.clone()],
        )?
    } else {
        let h1 = x.matmul(&w1.transpose(0, 1)?)?.add(&b1)?;
        let h2 = h1.silu()?;
        h2.rms_norm(&norm_w, eps)?
    };
    let logits = h3.matmul(&w2.transpose(0, 1)?)?;
    let loss = logits.cross_entropy(&targets)?;
    loss.backward()?;

    let grad_of = |t: &Tensor, label: &str| -> FireResult<Tensor> {
        t.grad().ok_or_else(|| {
            FireError::BackendError(format!("Missing backward gradient for {label}"))
        })
    };
    let loss_val = loss.item_f32()?;
    if !loss_val.is_finite() {
        return Err(FireError::BackendError("Non-finite MLP loss".into()));
    }
    Ok(json!({
        "loss": canon_f32(loss_val),
        "grad_x": canon_tensor(&grad_of(&x, "x")?)?,
        "grad_w1": canon_tensor(&grad_of(&w1, "w1")?)?,
        "grad_b1": canon_tensor(&grad_of(&b1, "b1")?)?,
        "grad_norm_w": canon_tensor(&grad_of(&norm_w, "norm_w")?)?,
        "grad_w2": canon_tensor(&grad_of(&w2, "w2")?)?,
    }))
}

fn eval_adamw_step(payload: &Value, device: Device) -> FireResult<Value> {
    let param = make_tensor(req_field(payload, "param")?, device, false)?.with_requires_grad(true);
    let grad = make_tensor(req_field(payload, "grad")?, device, false)?;
    let cfg = AdamWConfig {
        lr: opt_f32(payload, "lr", 1e-2)?,
        beta1: opt_f32(payload, "beta1", 0.9)?,
        beta2: opt_f32(payload, "beta2", 0.999)?,
        eps: opt_f32(payload, "eps", 1e-8)?,
        weight_decay: opt_f32(payload, "weight_decay", 0.01)?,
    };
    let steps = payload.get("steps").and_then(Value::as_i64).unwrap_or(1);
    if steps < 1 {
        return Err(FireError::InvalidArgument("steps must be >= 1".into()));
    }
    let mut opt = AdamW::new(vec![param.clone()], cfg);
    for _ in 0..steps {
        opt.zero_grad();
        param.set_grad(Some(grad.contiguous()?));
        opt.step()?;
    }
    Ok(json!({ "shape": param.dims(), "param": canon_tensor(&param)? }))
}

fn eval_compiled_fused_chain(payload: &Value, device: Device) -> FireResult<(Value, f64)> {
    let x = make_tensor(req_field(payload, "x")?, device, false)?;
    let scale = make_tensor(req_field(payload, "scale")?, device, false)?;
    let bias = make_tensor(req_field(payload, "bias")?, device, false)?;
    let residual = make_tensor(req_field(payload, "residual")?, device, false)?;
    let norm_w = make_tensor(req_field(payload, "norm_w")?, device, false)?;
    let eps = opt_f32(payload, "eps", 1e-5)?;

    let mut gb = GraphBuilder::new();
    let vx = gb.input(x.shape().clone(), x.dtype());
    let vs = gb.input(scale.shape().clone(), scale.dtype());
    let vb = gb.input(bias.shape().clone(), bias.dtype());
    let vr = gb.input(residual.shape().clone(), residual.dtype());
    let vw = gb.input(norm_w.shape().clone(), norm_w.dtype());
    let mul = gb.binary(BinaryOp::Mul, vx, vs)?;
    let add_b = gb.binary(BinaryOp::Add, mul, vb)?;
    let act = gb.unary(UnaryOp::Silu, add_b);
    let add_r = gb.binary(BinaryOp::Add, act, vr)?;
    let out_id = gb.rms_norm(add_r, vw, eps)?;
    let ir = gb.finish(out_id)?;

    let compiled = CompiledGraph::compile(ir, device)?;
    let compile_ms = compiled.report().compile_phase_ms;
    let out = compiled.run(&[&x, &scale, &bias, &residual, &norm_w])?;
    Ok((
        json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
        compile_ms,
    ))
}

fn eval_shape_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    if name == "chunk" {
        let x = make_tensor(req_field(payload, "x")?, device, false)?;
        let chunks = req_isize(payload, "chunks")?;
        if chunks <= 0 {
            return Err(FireError::InvalidArgument(
                "chunk expects chunks > 0".into(),
            ));
        }
        let dim = opt_isize(payload, "dim", 0)?;
        let parts = x.chunk(chunks as usize, dim)?;
        let shapes: Vec<Vec<usize>> = parts.iter().map(|p| p.dims().to_vec()).collect();
        let mut values_list = Vec::with_capacity(parts.len());
        for p in &parts {
            values_list.push(canon_tensor(p)?);
        }
        return Ok(json!({ "shapes": shapes, "values_list": values_list }));
    }
    let out = match name {
        "reshape_signed" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let shape = parse_signed_shape(req_field(payload, "shape")?)?;
            x.reshape_signed(&shape)?
        }
        "unsqueeze" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            x.unsqueeze(req_isize(payload, "dim")?)?
        }
        "squeeze" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            match opt_some_isize(payload, "dim")? {
                Some(d) => x.squeeze_dim(d)?,
                None => x.squeeze()?,
            }
        }
        "flatten" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let start_dim = opt_isize(payload, "start_dim", 0)?;
            let end_dim = opt_isize(payload, "end_dim", -1)?;
            x.flatten(start_dim, end_dim)?
        }
        "select" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            x.select(req_isize(payload, "dim")?, req_isize(payload, "index")?)?
        }
        "slice" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dim = req_isize(payload, "dim")?;
            let start = opt_some_isize(payload, "start")?;
            let end = opt_some_isize(payload, "end")?;
            let step = opt_isize(payload, "step", 1)?;
            if step < 0 {
                return Err(FireError::InvalidArgument(
                    "slice step must be positive".into(),
                ));
            }
            x.slice(dim, start, end, step as usize)?
        }
        "cat" | "stack" => {
            let arr = req_field(payload, "tensors")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'tensors' must be an array".into())
            })?;
            let mut owned = Vec::with_capacity(arr.len());
            for item in arr {
                owned.push(make_tensor(item, device, false)?);
            }
            let refs: Vec<&Tensor> = owned.iter().collect();
            let dim = opt_isize(payload, "dim", 0)?;
            if name == "cat" {
                Tensor::cat(&refs, dim)?
            } else {
                Tensor::stack(&refs, dim)?
            }
        }
        "repeat_interleave" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let repeats = req_isize(payload, "repeats")?;
            if repeats < 0 {
                return Err(FireError::InvalidArgument(
                    "repeat_interleave repeats must be >= 0".into(),
                ));
            }
            let dim = opt_isize(payload, "dim", 0)?;
            x.repeat_interleave(repeats as usize, dim)?
        }
        "triu" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            x.triu(opt_isize(payload, "diagonal", 0)?)?
        }
        "tril" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            x.tril(opt_isize(payload, "diagonal", 0)?)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown shape_ops fn '{other}'"
            )))
        }
    };
    Ok(json!({ "shape": out.dims(), "values": canon_tensor(&out)? }))
}

fn run_weighted_backward(
    out: &Tensor,
    x: &Tensor,
    src: Option<&Tensor>,
) -> FireResult<(Vec<f64>, Option<Vec<f64>>)> {
    let weight = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    let loss = out.mul(&weight)?.flatten(0, -1)?.sum_dim(0, false)?;
    loss.backward()?;
    let gx = x
        .grad()
        .ok_or_else(|| FireError::BackendError("Missing backward gradient for x".into()))?;
    let grad_src = match src {
        Some(s) => {
            let gs = s.grad().ok_or_else(|| {
                FireError::BackendError("Missing backward gradient for src".into())
            })?;
            Some(canon_tensor(&gs)?)
        }
        None => None,
    };
    Ok((canon_tensor(&gx)?, grad_src))
}

fn eval_indexing_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let do_backward = opt_bool(payload, "backward", false)?;
    let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_backward);

    let (out, indices_opt, src_opt) = match name {
        "where" => {
            let cond = make_tensor(req_field(payload, "cond")?, device, false)?;
            let y = make_tensor(req_field(payload, "y")?, device, false)?;
            (Tensor::where_cond(&cond, &x, &y)?, None, None)
        }
        "masked_fill" => {
            let mask = make_tensor(req_field(payload, "mask")?, device, false)?;
            let value = opt_f64(payload, "value", 0.0)?;
            (x.masked_fill(&mask, value)?, None, None)
        }
        "index_select" => {
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            (x.index_select(dim, &index)?, None, None)
        }
        "gather" => {
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            (x.gather(dim, &index)?, None, None)
        }
        "scatter_add" => {
            let dim = req_isize(payload, "dim")?;
            let index = make_tensor(req_field(payload, "index")?, device, true)?;
            let src = make_tensor(req_field(payload, "src")?, device, false)?
                .with_requires_grad(do_backward);
            let out = x.scatter_add(dim, &index, &src)?;
            (out, None, Some(src))
        }
        "topk" => {
            let k = req_isize(payload, "k")?;
            if k < 0 {
                return Err(FireError::OutOfBounds(format!("topk k ({k}) must be >= 0")));
            }
            let dim = opt_isize(payload, "dim", -1)?;
            let largest = opt_bool(payload, "largest", true)?;
            let sorted = opt_bool(payload, "sorted", true)?;
            let (vals, idxs) = x.topk(k as usize, dim, largest, sorted)?;
            (vals, Some(idxs.to_i32_vec()?), None)
        }
        "sort" => {
            let dim = opt_isize(payload, "dim", -1)?;
            let descending = opt_bool(payload, "descending", false)?;
            let (vals, idxs) = x.sort(dim, descending)?;
            (vals, Some(idxs.to_i32_vec()?), None)
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown indexing_ops fn '{other}'"
            )))
        }
    };

    let mut obj = serde_json::Map::new();
    obj.insert("shape".into(), json!(out.dims()));
    obj.insert("values".into(), json!(canon_tensor(&out)?));
    if let Some(idxs) = indices_opt {
        obj.insert("indices".into(), json!(idxs));
    }
    if do_backward {
        let (grad_x, grad_src) = run_weighted_backward(&out, &x, src_opt.as_ref())?;
        obj.insert("grad_x".into(), json!(grad_x));
        if let Some(gs) = grad_src {
            obj.insert("grad_src".into(), json!(gs));
        }
    }
    Ok(Value::Object(obj))
}

fn eval_compare_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let out = match name {
        "any_dim" | "all_dim" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dim = req_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            if name == "any_dim" {
                x.any_dim(dim, keepdim)?
            } else {
                x.all_dim(dim, keepdim)?
            }
        }
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
            let a = make_tensor(req_field(payload, "a")?, device, false)?;
            if let Some(b_spec) = payload.get("b") {
                let b = make_tensor(b_spec, device, false)?;
                let op = match name {
                    "eq" => CompareOp::Eq,
                    "ne" => CompareOp::Ne,
                    "lt" => CompareOp::Lt,
                    "le" => CompareOp::Le,
                    "gt" => CompareOp::Gt,
                    _ => CompareOp::Ge,
                };
                a.compare(op, &b)?
            } else if let Some(sv) = payload.get("scalar") {
                let val = sv.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("Field 'scalar' must be a number".into())
                })?;
                match name {
                    "eq" => a.eq_scalar(val)?,
                    "ne" => a.ne_scalar(val)?,
                    "lt" => a.lt_scalar(val)?,
                    "le" => a.le_scalar(val)?,
                    "gt" => a.gt_scalar(val)?,
                    _ => a.ge_scalar(val)?,
                }
            } else {
                return Err(FireError::InvalidArgument(
                    "compare_ops requires either 'b' or 'scalar'".into(),
                ));
            }
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown compare_ops fn '{other}'"
            )))
        }
    };
    Ok(json!({
        "shape": out.dims(),
        "bool_values": out.to_bool_vec()?,
    }))
}

fn run_op(op: &str, payload: &Value, device: Device) -> FireResult<(Value, f64)> {
    match op {
        "view_meta" => Ok((eval_view_meta(payload, device)?, 0.0)),
        "elementwise" => Ok((eval_elementwise(payload, device)?, 0.0)),
        "reduce" => Ok((eval_reduce(payload, device)?, 0.0)),
        "matmul" => {
            let a = make_tensor(req_field(payload, "a")?, device, false)?;
            let b = make_tensor(req_field(payload, "b")?, device, false)?;
            let out = a.matmul(&b)?;
            Ok((
                json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
                0.0,
            ))
        }
        "rms_norm" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let out = x.rms_norm(&w, opt_f32(payload, "eps", 1e-5)?)?;
            Ok((
                json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
                0.0,
            ))
        }
        "layer_norm" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let b = make_tensor(req_field(payload, "bias")?, device, false)?;
            let out = x.layer_norm(&w, &b, opt_f32(payload, "eps", 1e-5)?)?;
            Ok((
                json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
                0.0,
            ))
        }
        "cross_entropy" => {
            let logits = make_tensor(req_field(payload, "logits")?, device, false)?;
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
            let loss = logits.cross_entropy(&targets)?.item_f32()?;
            Ok((json!({ "loss": canon_f32(loss) }), 0.0))
        }
        "sdpa" => {
            let q = make_tensor(req_field(payload, "q")?, device, false)?;
            let k = make_tensor(req_field(payload, "k")?, device, false)?;
            let v = make_tensor(req_field(payload, "v")?, device, false)?;
            let out = q.sdpa(&k, &v, opt_bool(payload, "is_causal", false)?)?;
            Ok((
                json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
                0.0,
            ))
        }
        "embedding" => {
            let weight = make_tensor(req_field(payload, "weight")?, device, false)?;
            let indices = make_tensor(req_field(payload, "indices")?, device, true)?;
            let out = weight.embedding(&indices)?;
            Ok((
                json!({ "shape": out.dims(), "values": canon_tensor(&out)? }),
                0.0,
            ))
        }
        "autograd_mlp" => Ok((eval_autograd_mlp(payload, device)?, 0.0)),
        "adamw_step" => Ok((eval_adamw_step(payload, device)?, 0.0)),
        "compiled_fused_chain" => eval_compiled_fused_chain(payload, device),
        "shape_ops" => Ok((eval_shape_ops(payload, device)?, 0.0)),
        "indexing_ops" => Ok((eval_indexing_ops(payload, device)?, 0.0)),
        "compare_ops" => Ok((eval_compare_ops(payload, device)?, 0.0)),
        "math_linalg_ops" => Ok((eval_full::eval_math_linalg_ops(payload, device)?, 0.0)),
        "conv_pool_ops" => Ok((eval_full::eval_conv_pool_ops(payload, device)?, 0.0)),
        "loss_norm_bwd_ops" => Ok((eval_full::eval_loss_norm_bwd_ops(payload, device)?, 0.0)),
        "sdpa_gqa_bwd_ops" => Ok((eval_full::eval_sdpa_gqa_bwd_ops(payload, device)?, 0.0)),
        "nn_llm_block_ops" => Ok((eval_full::eval_nn_llm_block_ops(payload, device)?, 0.0)),
        "optim_groups_muon_ops" => {
            Ok((eval_full::eval_optim_groups_muon_ops(payload, device)?, 0.0))
        }
        "amp_compile_data_ops" => eval_full::eval_amp_compile_data_ops(payload, device),
        "hp_scan_transform_einsum_ops"
        | "hp_math_set_ops"
        | "hp_adv_indexing_ops"
        | "hp_autograd_higher_hooks_ops"
        | "hp_fp8_dlpack_meta_ops"
        | "hp_foreach_dist_ops" => Ok((eval_hp::dispatch_hp_op(op, payload, device)?, 0.0)),
        "med_losses_ops"
        | "med_activations_pad_ops"
        | "med_spatial_vision_ops"
        | "med_rnn_transformer_ops"
        | "med_optim_sched_ops"
        | "med_linalg_ops"
        | "med_compile_aot_ops"
        | "med_distributions_ops"
        | "med_complex_fft_ops"
        | "med_sparse_nested_ops"
        | "med_profiler_export_onnx_ops" => {
            Ok((eval_med::dispatch_med_op(op, payload, device)?, 0.0))
        }
        "adv_func_transforms_ops"
        | "adv_quant_lora_ops"
        | "adv_fake_quant_ptq_ops"
        | "adv_fsdp_zero3_ops"
        | "adv_dtensor_tp_sp_ops"
        | "adv_pipeline_ckpt_ops"
        | "adv_grid_sample_ops"
        | "adv_vision_metric_rnn_ops" => Ok((eval_adv::dispatch_adv_op(op, payload, device)?, 0.0)),
        "comp_special_ops"
        | "comp_windows_ops"
        | "comp_distance_search_grid_ops"
        | "comp_scan_calc_ops"
        | "comp_bitwise_layout_ops"
        | "comp_complex_linalg_ops"
        | "comp_masked_ops" => Ok((eval_comp::dispatch_comp_op(op, payload, device)?, 0.0)),
        "dropin_ergonomics_ops"
        | "dropin_stats_math_ops"
        | "dropin_scatter_blas_ops"
        | "dropin_linalg_ops"
        | "dropin_tails_ops"
        | "dropin_nn_optim_ops"
        | "dropin_dist_sparse_ops" => {
            Ok((eval_dropin::dispatch_dropin_op(op, payload, device)?, 0.0))
        }
        "surf_types_init_ops"
        | "surf_math_reduce_ops"
        | "surf_algebra_ops"
        | "surf_inplace_ops"
        | "surf_nn_autograd_ops"
        | "surf_dist_tails_ops"
        | "surf_compile_ops" => Ok((eval_surface::dispatch_surface_op(op, payload, device)?, 0.0)),
        "w14_flex_attention"
        | "w14_sobol"
        | "w14_memory_format"
        | "w14_storage_mut"
        | "w14_conv_tbc"
        | "w14_fractional_max_pool"
        | "w14_rrelu_threshold"
        | "w14_sparse_bsr"
        | "w14_sparse_bsc"
        | "w14_sampled_addmm"
        | "w14_semi_structured_2_4"
        | "w14_copy_ops"
        | "w14_cross_aliases"
        | "w14_compile_op"
        | "w14_dist_collectives_pp" => {
            Ok((eval_wave14::dispatch_wave14_op(op, payload, device)?, 0.0))
        }
        other => match crate::eval_longtail::try_eval_longtail(other, payload, device) {
            Some(res) => Ok((res?, 0.0)),
            None => Err(FireError::UnknownOp(format!("Unknown op: {other}"))),
        },
    }
}

/// Builds a canonical contract error JSON envelope.
pub fn error_envelope(code: &str, message: &str) -> Value {
    json!({
        "ok": false,
        "error": { "code": code },
        "backend_meta": { "engine": "fire", "message": message },
        "timestamp": utc_now(),
    })
}

/// Dispatches a JSON `CasePayload` and returns `(http_status, response_json)`.
pub fn dispatch_payload(payload: &Value) -> (u16, Value) {
    let op = payload.get("op").and_then(Value::as_str).unwrap_or("");
    let device_str = payload
        .get("device")
        .and_then(Value::as_str)
        .unwrap_or("cpu");
    let mut device = match Device::parse(device_str) {
        Ok(d) => d,
        Err(err) => return (400, error_envelope(err.error_code(), &err.to_string())),
    };
    if device == Device::Igpu
        && !igpu_is_available()
        && std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1")
    {
        device = Device::Cpu;
    }

    let before = execution_stats();
    match run_op(op, payload, device) {
        Ok((result, compile_ms)) => {
            let after = execution_stats();
            let body = json!({
                "ok": true,
                "op": op,
                "result": result,
                "backend_meta": {
                    "engine": "fire",
                    "device": device.as_str(),
                    "cpu_ops": after.cpu_ops.saturating_sub(before.cpu_ops),
                    "igpu_ops": after.igpu_ops.saturating_sub(before.igpu_ops),
                    "cpu_fallback_ops": after.cpu_fallback_ops.saturating_sub(before.cpu_fallback_ops),
                    "compile_ms": compile_ms,
                },
                "timestamp": utc_now(),
            });
            (200, body)
        }
        Err(err) => (400, error_envelope(err.error_code(), &err.to_string())),
    }
}
