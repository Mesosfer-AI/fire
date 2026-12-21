//! Wave 9 functional transforms, quantization/LoRA, grid sample, and vision/RNN handlers.

use fire_backend::{GridSampleMode, GridSamplePaddingMode, LossReduction};
use fire_func::{
    grad, grad_and_value, hessian, jacfwd, jacrev, jvp, stack_module_state, vjp,
    vmap_functional_call, vmap_grad, DualTensor,
};
use fire_nn::{
    l1_unstructured, ln_structured, pack_padded_sequence, pad_packed_sequence, pad_sequence,
    rnn_forward_packed, DoRALinear, Int4Linear, Linear, LoRABase, LoRALinear, MinMaxObserver,
    Nf4Linear, RNNNonlinearity, RNN,
};
use fire_tensor::{no_grad, Tensor};
use fire_types::{Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f32, opt_f64, opt_isize, opt_some_isize,
    parse_shape, req_field, req_isize, req_str,
};
use super::{opt_str, parse_nonneg_usize, parse_pos_usize, weighted_backward};

fn weighted_or_scalar_backward(out: &Tensor) -> FireResult<()> {
    if out.rank() == 0 {
        out.backward()
    } else {
        weighted_backward(out)
    }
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

fn opt_tensor(obj: &Value, key: &str, device: Device) -> FireResult<Option<Tensor>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(spec) => Ok(Some(make_tensor(spec, device, false)?)),
    }
}

fn parse_tuple_n<const N: usize>(
    val: Option<&Value>,
    default: [usize; N],
) -> FireResult<[usize; N]> {
    let Some(v) = val else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    if let Some(n) = v.as_i64() {
        let u = usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Expected non-negative integer, got {n}"))
        })?;
        return Ok([u; N]);
    }
    if let Some(arr) = v.as_array() {
        if arr.len() != N {
            return Err(FireError::InvalidArgument(format!(
                "Expected array of length {N}, got {}",
                arr.len()
            )));
        }
        let mut out = [0usize; N];
        for (slot, item) in out.iter_mut().zip(arr) {
            let n = item.as_i64().ok_or_else(|| {
                FireError::InvalidArgument("Tuple element must be an integer".into())
            })?;
            *slot = usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Expected non-negative integer, got {n}"))
            })?;
        }
        return Ok(out);
    }
    Err(FireError::InvalidArgument(format!(
        "Expected integer or {N}-element integer array"
    )))
}

fn parse_reduction(name: &str) -> FireResult<LossReduction> {
    match name {
        "none" => Ok(LossReduction::None),
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown reduction: {other}"
        ))),
    }
}

fn parse_grid_mode(name: &str) -> FireResult<GridSampleMode> {
    match name {
        "bilinear" => Ok(GridSampleMode::Bilinear),
        "nearest" => Ok(GridSampleMode::Nearest),
        "bicubic" => Ok(GridSampleMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown grid_sample mode: {other}"
        ))),
    }
}

fn parse_grid_padding_mode(name: &str) -> FireResult<GridSamplePaddingMode> {
    match name {
        "zeros" => Ok(GridSamplePaddingMode::Zeros),
        "border" => Ok(GridSamplePaddingMode::Border),
        "reflection" => Ok(GridSamplePaddingMode::Reflection),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown grid_sample padding_mode: {other}"
        ))),
    }
}

pub(super) fn eval_func_transforms_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    match fn_name {
        "jvp" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let v = make_tensor(req_field(payload, "v")?, device, false)?;
            let expr = opt_str(payload, "expr", "poly_sin")?;
            let (primal, tangent) = match expr {
                "poly_sin" => jvp(
                    |args| {
                        let t = &args[0];
                        let t3 = t.mul(t)?.mul(t)?;
                        t.sin()?
                            .add(&t3.mul_scalar(0.5)?)?
                            .sub(&t.mul_scalar(0.25)?)
                    },
                    std::slice::from_ref(&x),
                    std::slice::from_ref(&v),
                )?,
                "mlp_silu" => {
                    let w = make_tensor(req_field(payload, "w")?, device, false)?;
                    let b = make_tensor(req_field(payload, "b")?, device, false)?;
                    let w_c = DualTensor::constant(w)?;
                    let b_c = DualTensor::constant(b)?;
                    jvp(
                        |args| args[0].linear(&w_c, Some(&b_c))?.silu(),
                        std::slice::from_ref(&x),
                        std::slice::from_ref(&v),
                    )?
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown jvp expr: {other}"
                    )));
                }
            };
            Ok(json!({
                "primal": canon_tensor(&primal)?,
                "tangent": canon_tensor(&tangent)?,
            }))
        }
        "vjp" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w = make_tensor(req_field(payload, "w")?, device, false)?;
            let b = make_tensor(req_field(payload, "b")?, device, false)?;
            let cotangent = make_tensor(req_field(payload, "cotangent")?, device, false)?;
            let (primal, vjp_fn) = vjp(
                |args| args[0].matmul(&args[1].t()?)?.add(&b)?.tanh(),
                &[x, w],
            )?;
            let grads = vjp_fn.apply(&cotangent)?;
            Ok(json!({
                "primal": canon_tensor(&primal)?,
                "vjp_x": canon_tensor(&grads[0])?,
                "vjp_w": canon_tensor(&grads[1])?,
            }))
        }
        "grad_and_value" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w = make_tensor(req_field(payload, "w")?, device, false)?;
            let (grads, val) = grad_and_value(
                |args| {
                    let h = args[0].matmul(&w.t()?)?.silu()?;
                    h.mul(&h)?.sum_dims(&[], false)
                },
                &[0],
                &[x],
            )?;
            Ok(json!({
                "value": canon_f32(val.item_f32()?),
                "grad_x": canon_tensor(&grads[0])?,
            }))
        }
        "grad_non_scalar_err" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let two = Tensor::full(&[1], 2.0, device)?;
            let _ = grad(|args| args[0].mul(&two), &[0], &[x])?;
            Err(FireError::InvalidArgument(
                "grad requires scalar output".into(),
            ))
        }
        "vmap_per_sample_grad" => {
            let xs = make_tensor(req_field(payload, "xs")?, device, false)?;
            let ys = make_tensor(req_field(payload, "ys")?, device, false)?;
            let w = make_tensor(req_field(payload, "w")?, device, false)?;
            let b = make_tensor(req_field(payload, "b")?, device, false)?;
            let grads = vmap_grad(
                |args| {
                    let pred = args[2].matmul(&args[0].t()?)?.add(&args[1])?;
                    pred.sub(&args[3])?.square()?.mean_dims(&[], false)
                },
                &[0, 1],
                &[None, None, Some(0), Some(0)],
                0,
                &[w, b, xs, ys],
            )?;
            Ok(json!({
                "grad_w_shape": grads[0].dims(),
                "grad_w": canon_tensor(&grads[0])?,
                "grad_b": canon_tensor(&grads[1])?,
            }))
        }
        "jacrev_jacfwd_hessian" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w = make_tensor(req_field(payload, "w")?, device, false)?;
            if w.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "jacrev_jacfwd_hessian expects 2D weight [m, n], got {}",
                    w.shape()
                )));
            }
            let m = w.dims()[0];
            if x.rank() == 0 || x.dims()[0] < m {
                return Err(FireError::ShapeMismatch(format!(
                    "jacrev_jacfwd_hessian expects rank >= 1 x with dim0 >= {m}, got {}",
                    x.shape()
                )));
            }
            let jr = jacrev(
                |args| {
                    let t = &args[0];
                    let wt = &args[1];
                    let half = Tensor::full_with_dtype(&[1], 0.5, t.dtype(), t.device())?;
                    wt.matmul(t)?
                        .tanh()?
                        .add(&t.narrow(0, 0, m)?.square()?.mul(&half)?)
                },
                0,
                &[x.clone(), w.clone()],
            )?;
            let jf = jacfwd(
                |args| {
                    let t = &args[0];
                    let wt = &args[1];
                    wt.matmul(t)?
                        .tanh()?
                        .add(&t.narrow(0, 0, m)?.square()?.mul_scalar(0.5)?)
                },
                0,
                &[x.clone(), w],
            )?;
            let h = hessian(
                |args| {
                    let t = &args[0];
                    t.sin()?.mul(&t.mul(t)?)?.sum_all()
                },
                0,
                std::slice::from_ref(&x),
            )?;
            Ok(json!({
                "jacrev": canon_tensor(&jr)?,
                "jacfwd": canon_tensor(&jf)?,
                "hessian": canon_tensor(&h)?,
            }))
        }
        "functional_call_ensemble" => {
            let xs = make_tensor(req_field(payload, "xs")?, device, false)?;
            let weights = make_tensor(req_field(payload, "weights")?, device, false)?;
            let biases = make_tensor(req_field(payload, "biases")?, device, false)?;
            if weights.rank() != 3 || biases.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected 3D weights and 2D biases, got {} and {}",
                    weights.shape(),
                    biases.shape()
                )));
            }
            let k = weights.dims()[0];
            if k == 0 {
                return Err(FireError::InvalidArgument(
                    "functional_call_ensemble requires K >= 1".into(),
                ));
            }
            if biases.dims()[0] != k {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected biases leading dim {k} matching weights, got {}",
                    biases.shape()
                )));
            }
            let mut models = Vec::with_capacity(k);
            for idx in 0..k {
                let w_i = weights.select(0, idx as isize)?.clone_tensor()?;
                let b_i = biases.select(0, idx as isize)?.clone_tensor()?;
                models.push(Linear::from_tensors(w_i, Some(b_i))?);
            }
            let first_model = models.first().ok_or_else(|| {
                FireError::InvalidArgument("functional_call_ensemble requires K >= 1".into())
            })?;
            let base_w_before = first_model.weight().to_f32_vec()?;
            let model_refs: Vec<&Linear> = models.iter().collect();
            let (params, buffers) = stack_module_state(&model_refs)?;
            let ens_out = vmap_functional_call(first_model, &params, &buffers, &xs, None, 0)?;
            let untouched = first_model.weight().to_f32_vec()? == base_w_before;
            Ok(json!({
                "shape": ens_out.dims(),
                "values": canon_tensor(&ens_out)?,
                "base_untouched": untouched,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_func_transforms_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_quant_lora_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "int4_linear" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let bias = opt_tensor(payload, "bias", device)?;
            let group_size = parse_pos_usize(opt_isize(payload, "group_size", 4)?, "group_size")?;
            let symmetric = opt_bool(payload, "symmetric", true)?;
            let layer =
                Int4Linear::quantize_from_tensors(&w, bias.as_ref(), group_size, symmetric)?;
            let out = layer.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            res.insert("weight_bytes".into(), json!(layer.weight_bytes()));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "nf4_linear" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let bias = opt_tensor(payload, "bias", device)?;
            let block_size = parse_pos_usize(opt_isize(payload, "block_size", 4)?, "block_size")?;
            let double_quant = opt_bool(payload, "double_quant", false)?;
            let dq_block_raw = opt_isize(payload, "dq_block_size", 4)?;
            let dq_block_size = if double_quant {
                parse_pos_usize(dq_block_raw, "dq_block_size")?
            } else {
                parse_nonneg_usize(dq_block_raw.max(1), "dq_block_size")?
            };
            let layer = Nf4Linear::quantize_from_tensors(
                &w,
                bias.as_ref(),
                block_size,
                double_quant,
                dq_block_size,
            )?;
            let out = layer.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            res.insert("weight_bytes".into(), json!(layer.weight_bytes()));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "lora_linear" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let bias = opt_tensor(payload, "bias", device)?;
            let lora_a = make_tensor(req_field(payload, "lora_a")?, device, false)?
                .with_requires_grad(backward);
            let lora_b = make_tensor(req_field(payload, "lora_b")?, device, false)?
                .with_requires_grad(backward);
            let alpha = opt_f32(payload, "alpha", 2.0)?;
            let base_kind = opt_str(payload, "base_kind", "fp32")?;
            let base = match base_kind {
                "fp32" => LoRABase::Fp(Linear::from_tensors(w, bias)?),
                "int4" => {
                    let gs = parse_pos_usize(opt_isize(payload, "group_size", 4)?, "group_size")?;
                    LoRABase::Int4(Int4Linear::quantize_from_tensors(
                        &w,
                        bias.as_ref(),
                        gs,
                        true,
                    )?)
                }
                "nf4" => {
                    let bs = parse_pos_usize(opt_isize(payload, "block_size", 4)?, "block_size")?;
                    let dq = opt_bool(payload, "double_quant", false)?;
                    LoRABase::Nf4(Nf4Linear::quantize_from_tensors(
                        &w,
                        bias.as_ref(),
                        bs,
                        dq,
                        4,
                    )?)
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown base_kind: {other}"
                    )));
                }
            };
            let mut lora =
                LoRALinear::from_tensors(base, lora_a.clone(), lora_b.clone(), alpha, 0.0)?;
            let out = lora.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            // Run backward BEFORE `lora.merge()`, which mutates FP base weights in place.
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_a".into(), json!(require_grad(&lora_a, "lora_a")?));
                res.insert("grad_b".into(), json!(require_grad(&lora_b, "lora_b")?));
            }
            if opt_bool(payload, "merge_check", false)? && base_kind == "fp32" {
                let unmerged = out.detach();
                lora.merge()?;
                let merged_out = lora.forward(&x.detach())?;
                let max_diff = unmerged
                    .sub(&merged_out)?
                    .abs()?
                    .to_f32_vec()?
                    .into_iter()
                    .fold(0.0f32, f32::max);
                res.insert("merged_diff".into(), json!(canon_f32(max_diff)));
            }
            Ok(Value::Object(res))
        }
        "dora_linear" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let bias = opt_tensor(payload, "bias", device)?;
            let lora_a = make_tensor(req_field(payload, "lora_a")?, device, false)?
                .with_requires_grad(backward);
            let lora_b = make_tensor(req_field(payload, "lora_b")?, device, false)?
                .with_requires_grad(backward);
            let mag = make_tensor(req_field(payload, "magnitude")?, device, false)?
                .with_requires_grad(backward);
            let alpha = opt_f32(payload, "alpha", 2.0)?;
            let dora = DoRALinear::from_tensors(
                w,
                bias,
                lora_a.clone(),
                lora_b.clone(),
                mag.clone(),
                alpha,
            )?;
            let out = dora.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_a".into(), json!(require_grad(&lora_a, "lora_a")?));
                res.insert("grad_b".into(), json!(require_grad(&lora_b, "lora_b")?));
                res.insert("grad_m".into(), json!(require_grad(&mag, "magnitude")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_quant_lora_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_fake_quant_ptq_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "fake_quant_per_tensor" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let scale = req_f64(payload, "scale")?;
            let zp = req_isize(payload, "zero_point")? as i32;
            let qmin = req_isize(payload, "quant_min")? as i32;
            let qmax = req_isize(payload, "quant_max")? as i32;
            let out = x.fake_quantize_per_tensor_affine(scale, zp, qmin, qmax)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "fake_quant_per_channel" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let scale = make_tensor(req_field(payload, "scale")?, device, false)?;
            let zp = make_tensor(req_field(payload, "zero_point")?, device, true)?;
            let axis = req_isize(payload, "axis")?;
            let qmin = req_isize(payload, "quant_min")? as i32;
            let qmax = req_isize(payload, "quant_max")? as i32;
            let out = x.fake_quantize_per_channel_affine(&scale, &zp, axis, qmin, qmax)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "minmax_observer_ptq" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let symmetric = opt_bool(payload, "symmetric", false)?;
            let qmin = opt_isize(payload, "quant_min", if symmetric { -128 } else { 0 })? as i32;
            let qmax = opt_isize(payload, "quant_max", if symmetric { 127 } else { 255 })? as i32;
            let mut obs = MinMaxObserver::new(qmin, qmax, symmetric, 1e-7)?;
            obs.observe(&x)?;
            let (scale, zp) = obs.calculate_qparams()?;
            let out = x.fake_quantize_per_tensor_affine(scale, zp, qmin, qmax)?;
            Ok(json!({
                "scale": canon_f32(scale as f32),
                "zero_point": zp,
                "values": canon_tensor(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_fake_quant_ptq_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_grid_sample_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "affine_grid" => {
            let theta = make_tensor(req_field(payload, "theta")?, device, false)?
                .with_requires_grad(backward);
            let size = parse_shape(req_field(payload, "size")?)?;
            let ac = opt_bool(payload, "align_corners", false)?;
            let out = theta.affine_grid(&size, ac)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_theta".into(), json!(require_grad(&theta, "theta")?));
            }
            Ok(Value::Object(res))
        }
        "grid_sample" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let grid = make_tensor(req_field(payload, "grid")?, device, false)?
                .with_requires_grad(backward);
            let mode = parse_grid_mode(opt_str(payload, "mode", "bilinear")?)?;
            let pad_mode = parse_grid_padding_mode(opt_str(payload, "padding_mode", "zeros")?)?;
            let ac = opt_bool(payload, "align_corners", false)?;
            let out = inp.grid_sample(&grid, mode, pad_mode, ac)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                res.insert("grad_grid".into(), json!(require_grad(&grid, "grid")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_grid_sample_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_vision_metric_rnn_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;
    let reduction = parse_reduction(opt_str(payload, "reduction", "mean")?)?;

    match fn_name {
        "cosine_similarity" => {
            let x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.with_requires_grad(backward);
            let x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.with_requires_grad(backward);
            let dim = opt_isize(payload, "dim", 1)?;
            let eps = opt_f64(payload, "eps", 1e-8)?;
            let out = x1.cosine_similarity(&x2, dim, eps)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x1".into(), json!(require_grad(&x1, "x1")?));
                res.insert("grad_x2".into(), json!(require_grad(&x2, "x2")?));
            }
            Ok(Value::Object(res))
        }
        "pairwise_distance" => {
            let x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.with_requires_grad(backward);
            let x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.with_requires_grad(backward);
            let p = opt_f64(payload, "p", 2.0)?;
            let eps = opt_f64(payload, "eps", 1e-6)?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = x1.pairwise_distance(&x2, p, eps, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x1".into(), json!(require_grad(&x1, "x1")?));
                res.insert("grad_x2".into(), json!(require_grad(&x2, "x2")?));
            }
            Ok(Value::Object(res))
        }
        "triplet_margin_loss" => {
            let a = make_tensor(req_field(payload, "anchor")?, device, false)?
                .with_requires_grad(backward);
            let p_t = make_tensor(req_field(payload, "positive")?, device, false)?
                .with_requires_grad(backward);
            let n_t = make_tensor(req_field(payload, "negative")?, device, false)?
                .with_requires_grad(backward);
            let out = a.triplet_margin_loss(
                &p_t,
                &n_t,
                opt_f64(payload, "margin", 1.0)?,
                opt_f64(payload, "p", 2.0)?,
                opt_f64(payload, "eps", 1e-6)?,
                opt_bool(payload, "swap", false)?,
                reduction,
            )?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_anchor".into(), json!(require_grad(&a, "anchor")?));
                res.insert(
                    "grad_positive".into(),
                    json!(require_grad(&p_t, "positive")?),
                );
                res.insert(
                    "grad_negative".into(),
                    json!(require_grad(&n_t, "negative")?),
                );
            }
            Ok(Value::Object(res))
        }
        "margin_ranking_loss" => {
            let x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.with_requires_grad(backward);
            let x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.with_requires_grad(backward);
            let y = make_tensor(req_field(payload, "y")?, device, false)?;
            let out =
                x1.margin_ranking_loss(&x2, &y, opt_f64(payload, "margin", 0.0)?, reduction)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_x1".into(), json!(require_grad(&x1, "x1")?));
                res.insert("grad_x2".into(), json!(require_grad(&x2, "x2")?));
            }
            Ok(Value::Object(res))
        }
        "hinge_embedding_loss" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;
            let out =
                inp.hinge_embedding_loss(&tgt, opt_f64(payload, "margin", 1.0)?, reduction)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
            }
            Ok(Value::Object(res))
        }
        "poisson_nll_loss" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;
            let out = inp.poisson_nll_loss(
                &tgt,
                opt_bool(payload, "log_input", true)?,
                opt_bool(payload, "full", false)?,
                opt_f64(payload, "eps", 1e-8)?,
                reduction,
            )?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
            }
            Ok(Value::Object(res))
        }
        "gaussian_nll_loss" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;
            let var = make_tensor(req_field(payload, "var")?, device, false)?
                .with_requires_grad(backward);
            let out = inp.gaussian_nll_loss(
                &tgt,
                &var,
                opt_bool(payload, "full", false)?,
                opt_f64(payload, "eps", 1e-6)?,
                reduction,
            )?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                res.insert("grad_var".into(), json!(require_grad(&var, "var")?));
            }
            Ok(Value::Object(res))
        }
        "max_pool1d"
        | "avg_pool1d"
        | "adaptive_avg_pool1d"
        | "adaptive_max_pool1d"
        | "max_pool3d"
        | "avg_pool3d"
        | "adaptive_avg_pool3d"
        | "adaptive_max_pool3d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let out = match fn_name {
                "max_pool1d" => {
                    let k = parse_pos_usize(req_isize(payload, "kernel_size")?, "kernel_size")?;
                    let s = parse_pos_usize(opt_isize(payload, "stride", k as isize)?, "stride")?;
                    let p = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;
                    x.max_pool1d(k, Some(s), p, 1, false)?
                }
                "avg_pool1d" => {
                    let k = parse_pos_usize(req_isize(payload, "kernel_size")?, "kernel_size")?;
                    let s = parse_pos_usize(opt_isize(payload, "stride", k as isize)?, "stride")?;
                    let p = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;
                    let cip = opt_bool(payload, "count_include_pad", true)?;
                    x.avg_pool1d(k, Some(s), p, false, cip)?
                }
                "adaptive_avg_pool1d" => {
                    let os = parse_pos_usize(req_isize(payload, "output_size")?, "output_size")?;
                    x.adaptive_avg_pool1d(os)?
                }
                "adaptive_max_pool1d" => {
                    let os = parse_pos_usize(req_isize(payload, "output_size")?, "output_size")?;
                    x.adaptive_max_pool1d(os)?.0
                }
                "max_pool3d" => {
                    let k3 =
                        parse_tuple_n::<3>(Some(req_field(payload, "kernel_size")?), [2, 2, 2])?;
                    let s3 = parse_tuple_n::<3>(payload.get("stride"), k3)?;
                    let p3 = parse_tuple_n::<3>(payload.get("padding"), [0, 0, 0])?;
                    x.max_pool3d(k3, Some(s3), p3, [1, 1, 1], false)?
                }
                "avg_pool3d" => {
                    let k3 =
                        parse_tuple_n::<3>(Some(req_field(payload, "kernel_size")?), [2, 2, 2])?;
                    let s3 = parse_tuple_n::<3>(payload.get("stride"), k3)?;
                    let p3 = parse_tuple_n::<3>(payload.get("padding"), [0, 0, 0])?;
                    let cip = opt_bool(payload, "count_include_pad", true)?;
                    x.avg_pool3d(k3, Some(s3), p3, false, cip)?
                }
                "adaptive_avg_pool3d" => {
                    let os =
                        parse_tuple_n::<3>(Some(req_field(payload, "output_size")?), [1, 1, 1])?;
                    x.adaptive_avg_pool3d(os)?
                }
                "adaptive_max_pool3d" => {
                    let os =
                        parse_tuple_n::<3>(Some(req_field(payload, "output_size")?), [1, 1, 1])?;
                    x.adaptive_max_pool3d(os)?.0
                }
                _ => unreachable!(),
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "max_unpool2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let k2 = parse_tuple_n::<2>(Some(req_field(payload, "kernel_size")?), [2, 2])?;
            let s2 = parse_tuple_n::<2>(payload.get("stride"), k2)?;
            let p2 = parse_tuple_n::<2>(payload.get("padding"), [0, 0])?;
            if x.rank() < 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "max_unpool2d expects rank 3 or 4 input, got {}",
                    x.shape()
                )));
            }
            let (pooled, indices) = x.max_pool2d(k2, s2, p2)?;
            let out_hw = [x.dims()[x.rank() - 2], x.dims()[x.rank() - 1]];
            let out = pooled.max_unpool2d(&indices, k2, Some(s2), p2, Some(out_hw))?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "batch_norm3d" | "instance_norm3d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(backward);
            let b = make_tensor(req_field(payload, "bias")?, device, false)?
                .with_requires_grad(backward);
            let rm =
                make_tensor(req_field(payload, "running_mean")?, device, false)?.clone_tensor()?;
            let rv =
                make_tensor(req_field(payload, "running_var")?, device, false)?.clone_tensor()?;
            let training = opt_bool(payload, "training", true)?;
            let mom = opt_f64(payload, "momentum", 0.1)?;
            let eps = opt_f64(payload, "eps", 1e-5)?;
            let out = if fn_name == "batch_norm3d" {
                x.batch_norm3d(Some(&rm), Some(&rv), Some(&w), Some(&b), training, mom, eps)?
            } else {
                x.instance_norm3d(Some(&rm), Some(&rv), Some(&w), Some(&b), training, mom, eps)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                res.insert("grad_b".into(), json!(require_grad(&b, "bias")?));
            }
            Ok(Value::Object(res))
        }
        "local_response_norm" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let size = parse_pos_usize(opt_isize(payload, "size", 3)?, "size")?;
            let alpha = opt_f64(payload, "alpha", 1e-4)?;
            let beta = opt_f64(payload, "beta", 0.75)?;
            let k = opt_f64(payload, "k", 1.0)?;
            let out = x.local_response_norm(size, alpha, beta, k)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "channel_shuffle" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let groups = parse_pos_usize(req_isize(payload, "groups")?, "groups")?;
            if x.rank() < 3 {
                return Err(FireError::InvalidArgument(
                    "channel_shuffle requires rank >= 3 input".into(),
                ));
            }
            let out = x.channel_shuffle(groups)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "bilinear" => {
            let x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.with_requires_grad(backward);
            let x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(backward);
            let b = opt_tensor(payload, "bias", device)?.map(|t| t.with_requires_grad(backward));
            let out = x1.bilinear(&x2, &w, b.as_ref())?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x1".into(), json!(require_grad(&x1, "x1")?));
                res.insert("grad_x2".into(), json!(require_grad(&x2, "x2")?));
                res.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
            }
            Ok(Value::Object(res))
        }
        "pack_pad_rnn" => {
            let seqs_arr = req_field(payload, "seqs")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'seqs' must be an array".into())
            })?;
            let seqs: Vec<Tensor> = seqs_arr
                .iter()
                .map(|s| make_tensor(s, device, false))
                .collect::<FireResult<_>>()?;
            if seqs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Field 'seqs' must be non-empty".into(),
                ));
            }
            let mut lengths = Vec::with_capacity(seqs.len());
            for (idx, s) in seqs.iter().enumerate() {
                if s.rank() < 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "pack_pad_rnn seqs[{idx}] requires rank >= 1, got {}",
                        s.shape()
                    )));
                }
                lengths.push(s.dims()[0]);
            }
            let pad_val = opt_f64(payload, "padding_value", 0.0)?;
            let enforce_sorted = opt_bool(payload, "enforce_sorted", false)?;

            let padded = pad_sequence(&seqs, true, pad_val)?;
            let packed = pack_padded_sequence(&padded, &lengths, true, enforce_sorted)?;

            let w_ih = make_tensor(req_field(payload, "w_ih")?, device, false)?;
            let w_hh = make_tensor(req_field(payload, "w_hh")?, device, false)?;
            let b_ih = make_tensor(req_field(payload, "b_ih")?, device, false)?;
            let b_hh = make_tensor(req_field(payload, "b_hh")?, device, false)?;
            if w_ih.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "pack_pad_rnn expects 2D w_ih [hidden_size, input_size], got {}",
                    w_ih.shape()
                )));
            }
            let h_size = w_ih.dims()[0];
            let d_in = w_ih.dims()[1];

            let rnn = RNN::new(
                d_in,
                h_size,
                1,
                RNNNonlinearity::Tanh,
                true,
                true,
                0.0,
                false,
                0,
                device,
            )?;
            no_grad(|| -> FireResult<()> {
                rnn.fwd_cells[0].weight_ih.copy_(&w_ih)?;
                rnn.fwd_cells[0].weight_hh.copy_(&w_hh)?;
                if let Some(ref b) = rnn.fwd_cells[0].bias_ih {
                    b.copy_(&b_ih)?;
                }
                if let Some(ref b) = rnn.fwd_cells[0].bias_hh {
                    b.copy_(&b_hh)?;
                }
                Ok(())
            })?;

            let (packed_out, _) = rnn_forward_packed(&rnn, &packed, None)?;
            let (unpacked, out_lens) = pad_packed_sequence(&packed_out, true, pad_val, None)?;
            Ok(json!({
                "batch_sizes": packed.batch_sizes,
                "padded_out": canon_tensor(&unpacked)?,
                "lengths": out_lens,
            }))
        }
        "prune_l1" => {
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let amount = req_f64(payload, "amount")?;
            let (pruned, state) = if let Some(dim) = opt_some_isize(payload, "dim")? {
                let n = opt_f64(payload, "n", 2.0)?;
                ln_structured(&w, amount, n, dim)?
            } else {
                l1_unstructured(&w, amount)?
            };
            let mask_sum = state.mask.sum_dims(&[], false)?.item_f32()?.round() as i64;
            Ok(json!({
                "pruned_weight": canon_tensor(&pruned)?,
                "mask_sum": mask_sum,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown adv_vision_metric_rnn_ops fn: {other}"
        ))),
    }
}
