//! Wave 14 compiler IR graph emission and compiled forward/AOT backward handlers.

use fire_backend::{BinaryOp, ReduceOp};
use fire_compile::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, ValueId};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, req_field, req_isize};
use super::{
    canon_f64, canon_tensor, check_nonneg_ints, extract_f64_vec, make_w14_tensor, opt_i64, opt_str,
    parse_i64_list, req_f64, req_i64, to_i64_vec, validate_dim, want_grads, weighted_loss_weights,
};

fn parse_conv_param_1d(params: &Value, key: &str, default: usize) -> FireResult<usize> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            if let Some(n) = v.as_i64() {
                if n < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "{key} must be non-negative, got {n}"
                    )));
                }
                return Ok(n as usize);
            }
            if let Some(arr) = v.as_array() {
                if arr.len() == 1 {
                    let n = arr[0].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(format!("{key} must contain integer"))
                    })?;
                    if n < 0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{key} must be non-negative, got {n}"
                        )));
                    }
                    return Ok(n as usize);
                }
            }
            Err(FireError::InvalidArgument(format!(
                "{key} must be a non-negative integer or 1-element list"
            )))
        }
    }
}

fn parse_conv_param_2d(params: &Value, key: &str, default: [usize; 2]) -> FireResult<[usize; 2]> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            if let Some(n) = v.as_i64() {
                if n < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "{key} must be non-negative, got {n}"
                    )));
                }
                return Ok([n as usize, n as usize]);
            }
            if let Some(arr) = v.as_array() {
                if arr.len() == 2 {
                    let a = arr[0].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(format!("{key} must contain integers"))
                    })?;
                    let b = arr[1].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(format!("{key} must contain integers"))
                    })?;
                    if a < 0 || b < 0 {
                        return Err(FireError::InvalidArgument(format!(
                            "{key} must be non-negative"
                        )));
                    }
                    return Ok([a as usize, b as usize]);
                }
            }
            Err(FireError::InvalidArgument(format!(
                "{key} must be a non-negative int or 2-element list"
            )))
        }
    }
}

fn parse_conv_param_3d(params: &Value, key: &str, default: [usize; 3]) -> FireResult<[usize; 3]> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            if let Some(n) = v.as_i64() {
                if n < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "{key} must be non-negative, got {n}"
                    )));
                }
                return Ok([n as usize, n as usize, n as usize]);
            }
            if let Some(arr) = v.as_array() {
                if arr.len() == 3 {
                    let mut out = [0usize; 3];
                    for (slot, item) in out.iter_mut().zip(arr.iter()) {
                        let n = item.as_i64().ok_or_else(|| {
                            FireError::InvalidArgument(format!("{key} must contain integers"))
                        })?;
                        if n < 0 {
                            return Err(FireError::InvalidArgument(format!(
                                "{key} must be non-negative"
                            )));
                        }
                        *slot = n as usize;
                    }
                    return Ok(out);
                }
            }
            Err(FireError::InvalidArgument(format!(
                "{key} must be a non-negative int or 3-element list"
            )))
        }
    }
}

fn build_rope_cos_sin(
    x: &Tensor,
    theta: f64,
    offset: isize,
    device: Device,
) -> FireResult<(Tensor, Tensor)> {
    if x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "rope expects 4D [B, H, T, D], got {}",
            x.shape()
        )));
    }
    let head_dim = x.dims()[3];
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "rope requires positive even head_dim, got {head_dim}"
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "rope requires finite theta > 0, got {theta}"
        )));
    }
    if offset < 0 {
        return Err(FireError::InvalidArgument(format!(
            "rope offset must be >= 0, got {offset}"
        )));
    }
    let half = head_dim / 2;
    let t_len = x.dims()[2];
    let mut inv_freq = Vec::with_capacity(half);
    for k in 0..half {
        inv_freq.push(1.0 / theta.powf((2.0 * (k as f64)) / (head_dim as f64)));
    }
    let mut cos_vals = Vec::with_capacity(t_len * half);
    let mut sin_vals = Vec::with_capacity(t_len * half);
    for pos in 0..t_len {
        let p = (offset as usize + pos) as f64;
        for &freq in &inv_freq {
            let angle = (p as f32) * (freq as f32);
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }
    let shape = [1usize, 1, t_len, half];
    let mut cos_t = Tensor::from_f32(&cos_vals, &shape, device)?;
    let mut sin_t = Tensor::from_f32(&sin_vals, &shape, device)?;
    if x.dtype() != DType::F32 {
        cos_t = cos_t.to_dtype(x.dtype())?;
        sin_t = sin_t.to_dtype(x.dtype())?;
    }
    Ok((cos_t, sin_t))
}

fn emit_w14_compile_graph(
    gb: &mut GraphBuilder,
    ir_op: &str,
    user_inputs: &[Tensor],
    user_ids: &[ValueId],
    extra_inputs: &mut Vec<Tensor>,
    params: &Value,
    device: Device,
) -> FireResult<ValueId> {
    let req_in = |idx: usize| -> FireResult<ValueId> {
        user_ids.get(idx).copied().ok_or_else(|| {
            FireError::InvalidArgument(format!("w14_compile_op '{ir_op}' missing input {idx}"))
        })
    };

    match ir_op {
        "grouped_mm" => {
            let mode = opt_str(params, "mode", "batched_3d")?;
            let a = req_in(0)?;
            let b = req_in(1)?;
            let bias = user_ids.get(2).copied();
            match mode {
                "batched_3d" => gb.grouped_mm(a, b, None, bias),
                "ragged_2d" => {
                    let offs_raw = parse_i64_list(req_field(params, "offs")?, "offs")?;
                    let offs_i32: Vec<i32> = offs_raw
                        .into_iter()
                        .map(|v| {
                            i32::try_from(v).map_err(|_| {
                                FireError::InvalidArgument("offs element overflows i32".into())
                            })
                        })
                        .collect::<FireResult<_>>()?;
                    let offs_t = Tensor::from_i32(&offs_i32, &[offs_i32.len()], device)?;
                    let offs_id = gb.input(offs_t.shape().clone(), offs_t.dtype());
                    extra_inputs.push(offs_t);
                    gb.grouped_mm(a, b, Some(offs_id), bias)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown grouped_mm mode '{other}'"
                ))),
            }
        }
        "scaled_grouped_mm" => {
            let mode = opt_str(params, "mode", "batched_3d")?;
            let a = req_in(0)?;
            let b = req_in(1)?;
            let sa = req_in(2)?;
            let sb = req_in(3)?;
            let bias = user_ids.get(4).copied();
            match mode {
                "batched_3d" => gb.scaled_grouped_mm(a, b, sa, sb, None, bias),
                "ragged_2d" => {
                    let offs_raw = parse_i64_list(req_field(params, "offs")?, "offs")?;
                    let offs_i32: Vec<i32> = offs_raw
                        .into_iter()
                        .map(|v| {
                            i32::try_from(v).map_err(|_| {
                                FireError::InvalidArgument("offs element overflows i32".into())
                            })
                        })
                        .collect::<FireResult<_>>()?;
                    let offs_t = Tensor::from_i32(&offs_i32, &[offs_i32.len()], device)?;
                    let offs_id = gb.input(offs_t.shape().clone(), offs_t.dtype());
                    extra_inputs.push(offs_t);
                    gb.scaled_grouped_mm(a, b, sa, sb, Some(offs_id), bias)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown scaled_grouped_mm mode '{other}'"
                ))),
            }
        }
        "rope" => {
            let x_id = req_in(0)?;
            let theta = opt_f64(params, "theta", 10000.0)?;
            let offset = opt_isize(params, "offset", 0)?;
            let (cos_t, sin_t) = build_rope_cos_sin(&user_inputs[0], theta, offset, device)?;
            let cos_id = gb.input(cos_t.shape().clone(), cos_t.dtype());
            let sin_id = gb.input(sin_t.shape().clone(), sin_t.dtype());
            extra_inputs.push(cos_t);
            extra_inputs.push(sin_t);
            gb.rope(x_id, cos_id, sin_id)
        }
        "linear_cross_entropy" => {
            let hidden = req_in(0)?;
            let weight = req_in(1)?;
            let targets = req_in(2)?;
            let bias = user_ids.get(3).copied();
            let ignore_index = Some(opt_i64(params, "ignore_index", -100)?);
            let label_smoothing = opt_f64(params, "label_smoothing", 0.0)?;
            let reduction = opt_str(params, "reduction", "mean")?;
            if reduction != "mean" {
                return Err(FireError::InvalidArgument(format!(
                    "linear_cross_entropy IR supports reduction='mean', got '{reduction}'"
                )));
            }
            gb.linear_cross_entropy(hidden, weight, bias, targets, ignore_index, label_smoothing)
        }
        "flex_attention" => {
            let q = req_in(0)?;
            let k = req_in(1)?;
            let v = req_in(2)?;
            let sm = opt_str(params, "score_mod", "noop")?;
            let (code, param, window) = match sm {
                "noop" => (FLEX_SCORE_MOD_NOOP, 0.0, 0usize),
                "causal" => (FLEX_SCORE_MOD_CAUSAL, 0.0, 0usize),
                "sliding_window" => {
                    let ws = opt_i64(params, "window_size", 2)?;
                    if ws <= 0 {
                        return Err(FireError::InvalidArgument(format!(
                            "window_size must be > 0, got {ws}"
                        )));
                    }
                    (FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, ws as usize)
                }
                "alibi" => (FLEX_SCORE_MOD_ALIBI, 0.0, 0usize),
                "softcap" => {
                    let cap = opt_f64(params, "softcap", 5.0)?;
                    if !cap.is_finite() || cap <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "softcap must be finite and > 0, got {cap}"
                        )));
                    }
                    (FLEX_SCORE_MOD_SOFTCAP, cap, 0usize)
                }
                "softcap_causal" => {
                    let cap = opt_f64(params, "softcap", 5.0)?;
                    if !cap.is_finite() || cap <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "softcap must be finite and > 0, got {cap}"
                        )));
                    }
                    (FLEX_SCORE_MOD_SOFTCAP_CAUSAL, cap, 0usize)
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unsupported compile flex_attention score_mod '{other}'"
                    )));
                }
            };
            let enable_gqa = user_inputs[0].dims().get(1) != user_inputs[1].dims().get(1);
            gb.flex_attention(q, k, v, code, param, window, enable_gqa)
        }
        "conv_transpose1d" => {
            let x = req_in(0)?;
            let w = req_in(1)?;
            let b = user_ids.get(2).copied();
            let stride = parse_conv_param_1d(params, "stride", 1)?;
            let padding = parse_conv_param_1d(params, "padding", 0)?;
            let output_padding = parse_conv_param_1d(params, "output_padding", 0)?;
            let dilation = parse_conv_param_1d(params, "dilation", 1)?;
            let groups = opt_i64(params, "groups", 1)?;
            if groups <= 0 {
                return Err(FireError::InvalidArgument("groups must be > 0".into()));
            }
            gb.conv_transpose1d(
                x,
                w,
                b,
                stride,
                padding,
                output_padding,
                dilation,
                groups as usize,
            )
        }
        "conv_transpose2d" => {
            let x = req_in(0)?;
            let w = req_in(1)?;
            let b = user_ids.get(2).copied();
            let stride = parse_conv_param_2d(params, "stride", [1, 1])?;
            let padding = parse_conv_param_2d(params, "padding", [0, 0])?;
            let output_padding = parse_conv_param_2d(params, "output_padding", [0, 0])?;
            let dilation = parse_conv_param_2d(params, "dilation", [1, 1])?;
            let groups = opt_i64(params, "groups", 1)?;
            if groups <= 0 {
                return Err(FireError::InvalidArgument("groups must be > 0".into()));
            }
            gb.conv_transpose2d(
                x,
                w,
                b,
                stride,
                padding,
                output_padding,
                dilation,
                groups as usize,
            )
        }
        "conv_transpose3d" => {
            let x = req_in(0)?;
            let w = req_in(1)?;
            let b = user_ids.get(2).copied();
            let stride = parse_conv_param_3d(params, "stride", [1, 1, 1])?;
            let padding = parse_conv_param_3d(params, "padding", [0, 0, 0])?;
            let output_padding = parse_conv_param_3d(params, "output_padding", [0, 0, 0])?;
            let dilation = parse_conv_param_3d(params, "dilation", [1, 1, 1])?;
            let groups = opt_i64(params, "groups", 1)?;
            if groups <= 0 {
                return Err(FireError::InvalidArgument("groups must be > 0".into()));
            }
            gb.conv_transpose3d(
                x,
                w,
                b,
                stride,
                padding,
                output_padding,
                dilation,
                groups as usize,
            )
        }
        "instance_norm" => {
            let x = req_in(0)?;
            let w = user_ids.get(1).copied();
            let b = user_ids.get(2).copied();
            let eps = opt_f64(params, "eps", 1e-5)? as f32;
            gb.instance_norm(x, w, b, eps)
        }
        "adaptive_max_pool2d" => {
            let x = req_in(0)?;
            let osize = check_nonneg_ints(params.get("output_size"), "output_size")?;
            if osize.len() != 2 {
                return Err(FireError::InvalidArgument(
                    "adaptive_max_pool2d output_size must have 2 elements".into(),
                ));
            }
            gb.adaptive_max_pool2d(x, [osize[0], osize[1]])
        }
        "affine_grid" => {
            let theta = req_in(0)?;
            let size = check_nonneg_ints(params.get("size"), "size")?;
            let align_corners = opt_bool(params, "align_corners", false)?;
            gb.affine_grid(theta, size, align_corners)
        }
        "cdist" => {
            let x1 = req_in(0)?;
            let x2 = req_in(1)?;
            let p = opt_f64(params, "p", 2.0)?;
            gb.cdist(x1, x2, p)
        }
        "kron" => {
            let a = req_in(0)?;
            let b = req_in(1)?;
            gb.kron(a, b)
        }
        "unfold" => {
            let x = req_in(0)?;
            let dim = validate_dim(req_isize(params, "dim")?, user_inputs[0].rank())?;
            let size = req_i64(params, "size")?;
            let step = req_i64(params, "step")?;
            if size < 0 || step <= 0 {
                return Err(FireError::InvalidArgument(
                    "unfold requires size >= 0 and step > 0".into(),
                ));
            }
            gb.unfold(x, dim, size as usize, step as usize)
        }
        "cumsum" => {
            let x = req_in(0)?;
            let dim = validate_dim(req_isize(params, "dim")?, user_inputs[0].rank())?;
            gb.cumsum(x, dim)
        }
        "topk" => {
            let x = req_in(0)?;
            let k = req_i64(params, "k")?;
            if k < 0 {
                return Err(FireError::InvalidArgument("topk k must be >= 0".into()));
            }
            let dim = validate_dim(opt_isize(params, "dim", -1)?, user_inputs[0].rank())?;
            let largest = opt_bool(params, "largest", true)?;
            gb.topk(x, k as usize, dim, largest)
        }
        "scatter_add" => {
            let x = req_in(0)?;
            let idx = req_in(1)?;
            let src = req_in(2)?;
            let dim = validate_dim(req_isize(params, "dim")?, user_inputs[0].rank())?;
            let dim_size = user_inputs[0].dims()[dim] as i64;
            let idx_vals = to_i64_vec(&user_inputs[1])?;
            if idx_vals.iter().any(|&v| v < 0 || v >= dim_size) {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_add index out of bounds for dim {dim} of size {dim_size}"
                )));
            }
            gb.scatter_add(x, dim, idx, src)
        }
        "triu" => {
            let x = req_in(0)?;
            let diag = opt_isize(params, "diagonal", 0)?;
            gb.triu(x, diag)
        }
        "tril" => {
            let x = req_in(0)?;
            let diag = opt_isize(params, "diagonal", 0)?;
            gb.tril(x, diag)
        }
        "masked_fill" => {
            let x = req_in(0)?;
            let mask = req_in(1)?;
            let value = req_f64(params, "value")?;
            gb.masked_fill(x, mask, value)
        }
        "roll" => {
            let x = req_in(0)?;
            let shifts_raw = parse_i64_list(req_field(params, "shifts")?, "shifts")?;
            let dims_raw = parse_i64_list(req_field(params, "dims")?, "dims")?;
            let shifts: Vec<isize> = shifts_raw.into_iter().map(|s| s as isize).collect();
            let mut dims = Vec::with_capacity(dims_raw.len());
            for d in dims_raw {
                dims.push(validate_dim(d as isize, user_inputs[0].rank())?);
            }
            gb.roll(x, shifts, dims)
        }
        "flip" => {
            let x = req_in(0)?;
            let dims_raw = parse_i64_list(req_field(params, "dims")?, "dims")?;
            let mut dims = Vec::with_capacity(dims_raw.len());
            for d in dims_raw {
                dims.push(validate_dim(d as isize, user_inputs[0].rank())?);
            }
            gb.flip(x, dims)
        }
        "repeat_interleave" => {
            let x = req_in(0)?;
            let repeats = req_i64(params, "repeats")?;
            if repeats < 0 {
                return Err(FireError::InvalidArgument(
                    "repeat_interleave repeats must be >= 0".into(),
                ));
            }
            match params.get("dim") {
                Some(v) if !v.is_null() => {
                    let d = v.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("repeat_interleave dim must be int".into())
                    })?;
                    let dim = validate_dim(d as isize, user_inputs[0].rank())?;
                    gb.repeat_interleave(x, repeats as usize, dim)
                }
                _ => {
                    let flat = gb.reshape(x, vec![user_inputs[0].numel() as isize])?;
                    gb.repeat_interleave(flat, repeats as usize, 0)
                }
            }
        }
        "addcdiv" => {
            let x = req_in(0)?;
            let t1 = req_in(1)?;
            let t2 = req_in(2)?;
            let value = opt_f64(params, "value", 1.0)?;
            gb.addcdiv(x, t1, t2, value)
        }
        "comp_rope_flex_attn" => {
            let q = req_in(0)?;
            let k = req_in(1)?;
            let v = req_in(2)?;
            let theta = opt_f64(params, "theta", 10000.0)?;
            let (cos_q, sin_q) = build_rope_cos_sin(&user_inputs[0], theta, 0, device)?;
            let (cos_k, sin_k) = build_rope_cos_sin(&user_inputs[1], theta, 0, device)?;
            let cq_id = gb.input(cos_q.shape().clone(), cos_q.dtype());
            let sq_id = gb.input(sin_q.shape().clone(), sin_q.dtype());
            let ck_id = gb.input(cos_k.shape().clone(), cos_k.dtype());
            let sk_id = gb.input(sin_k.shape().clone(), sin_k.dtype());
            extra_inputs.push(cos_q);
            extra_inputs.push(sin_q);
            extra_inputs.push(cos_k);
            extra_inputs.push(sin_k);
            let q_r = gb.rope(q, cq_id, sq_id)?;
            let k_r = gb.rope(k, ck_id, sk_id)?;
            let enable_gqa = user_inputs[0].dims().get(1) != user_inputs[1].dims().get(1);
            gb.flex_attention(
                q_r,
                k_r,
                v,
                FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
                5.0,
                0,
                enable_gqa,
            )
        }
        "comp_unfold_cumsum_addcdiv" => {
            let x = req_in(0)?;
            let t1 = req_in(1)?;
            let t2 = req_in(2)?;
            let value = opt_f64(params, "value", 0.5)?;
            let u = gb.unfold(x, 1, 2, 1)?;
            let last_dim = user_inputs[0].rank(); // unfold appends trailing window dim
            let cs = gb.cumsum(u, last_dim)?;
            gb.addcdiv(cs, t1, t2, value)
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_compile_op ir_op '{other}'"
        ))),
    }
}

/// 14. `w14_compile_op`
pub(super) fn eval_w14_compile_op(payload: &Value, device: Device) -> FireResult<Value> {
    let ir_op = opt_str(payload, "ir_op", "")?;
    let raw_inputs = payload
        .get("inputs")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FireError::InvalidArgument("w14_compile_op requires non-empty 'inputs' list".into())
        })?;
    if raw_inputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "w14_compile_op requires non-empty 'inputs' list".into(),
        ));
    }
    let default_params = Value::Object(Map::new());
    let params = match payload.get("params") {
        Some(v) if !v.is_null() => v,
        _ => &default_params,
    };
    let bwd = want_grads(payload)?;

    let mut user_inputs = Vec::with_capacity(raw_inputs.len());
    let mut grad_input_indices = Vec::new();
    for (idx, spec) in raw_inputs.iter().enumerate() {
        let t = make_w14_tensor(spec, device)?;
        if t.dtype().is_floating_point() {
            grad_input_indices.push(idx);
        }
        user_inputs.push(t);
    }

    // 1. Compile and execute forward graph via real `fire_compile::CompiledGraph`.
    let mut fwd_gb = GraphBuilder::new();
    let fwd_user_ids: Vec<ValueId> = user_inputs
        .iter()
        .map(|t| fwd_gb.input(t.shape().clone(), t.dtype()))
        .collect();
    let mut fwd_extra = Vec::new();
    let fwd_out_id = emit_w14_compile_graph(
        &mut fwd_gb,
        ir_op,
        &user_inputs,
        &fwd_user_ids,
        &mut fwd_extra,
        params,
        device,
    )?;
    let fwd_ir = fwd_gb.finish(fwd_out_id)?;
    let compiled_fwd = CompiledGraph::compile(fwd_ir, device)?;
    let mut fwd_all: Vec<&Tensor> = user_inputs.iter().collect();
    fwd_all.extend(fwd_extra.iter());
    let out = compiled_fwd.run(&fwd_all)?;

    // Auxiliary integer indices required by the contract for `adaptive_max_pool2d` and `topk`.
    let indices_opt: Option<Vec<i64>> = match ir_op {
        "adaptive_max_pool2d" => {
            let osize = check_nonneg_ints(params.get("output_size"), "output_size")?;
            let (_, idx) = user_inputs[0].adaptive_max_pool2d([osize[0], osize[1]])?;
            Some(to_i64_vec(&idx)?)
        }
        "topk" => {
            let k = req_i64(params, "k")? as usize;
            let dim = validate_dim(opt_isize(params, "dim", -1)?, user_inputs[0].rank())? as isize;
            let largest = opt_bool(params, "largest", true)?;
            let sorted = opt_bool(params, "sorted", true)?;
            let (_, idx) = user_inputs[0].topk(k, dim, largest, sorted)?;
            Some(to_i64_vec(&idx)?)
        }
        _ => None,
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if let Some(indices) = indices_opt {
        res.insert("indices".into(), json!(indices));
    }

    if !bwd {
        return Ok(Value::Object(res));
    }

    // 2. Build joint scalar-loss graph matching `_weighted_loss(out)` and execute real AOT backward.
    let mut bwd_gb = GraphBuilder::new();
    let bwd_user_ids: Vec<ValueId> = user_inputs
        .iter()
        .map(|t| bwd_gb.input(t.shape().clone(), t.dtype()))
        .collect();
    let mut bwd_extra = Vec::new();
    let out_id = emit_w14_compile_graph(
        &mut bwd_gb,
        ir_op,
        &user_inputs,
        &bwd_user_ids,
        &mut bwd_extra,
        params,
        device,
    )?;

    let mut train_inputs: Vec<Tensor> = user_inputs.clone();
    train_inputs.extend(bwd_extra);
    let loss_id = if out.rank() == 0 {
        out_id
    } else {
        let w = weighted_loss_weights(&out)?;
        let w_id = bwd_gb.input(w.shape().clone(), w.dtype());
        train_inputs.push(w);
        let prod_id = bwd_gb.binary(BinaryOp::Mul, out_id, w_id)?;
        bwd_gb.reduce(ReduceOp::Sum, prod_id, Vec::new(), false)?
    };
    let loss_ir = bwd_gb.finish(loss_id)?;
    let trained = compile_training_graph(loss_ir, grad_input_indices.clone())?;
    let train_refs: Vec<&Tensor> = train_inputs.iter().collect();
    let (loss_t, grads_opt, _report) = trained.run_step(&train_refs)?;

    let loss_scalar = extract_f64_vec(&loss_t)?
        .first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Missing compiled loss scalar".into()))?;
    res.insert("loss".into(), json!(canon_f64(loss_scalar)?));

    let mut grads = Vec::with_capacity(grad_input_indices.len());
    for idx in grad_input_indices {
        let g = grads_opt.get(idx).and_then(Option::as_ref).ok_or_else(|| {
            FireError::BackendError(format!(
                "w14_compile_op '{ir_op}' missing AOT gradient for input {idx}"
            ))
        })?;
        grads.push(canon_tensor(g)?);
    }
    res.insert("grads".into(), json!(grads));
    Ok(Value::Object(res))
}
