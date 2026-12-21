//! MoE grouped matmul, fused linear cross-entropy, max pooling with indices, and NN parity
//! handlers (`lt_grouped_mm`, `lt_linear_cross_entropy`, `lt_max_pool_with_indices`,
//! `lt_nn_longtail`).

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_nn::{
    feature_alpha_dropout_with_gen, AdaptiveLogSoftmaxWithLoss, AffineParametrization, Linear,
    MaxUnpool1d, MaxUnpool2d, MaxUnpool3d, ParametrizedLinear, TailCluster,
};
use fire_optim::clip_grad_norm_;
use fire_tensor::ops::spatial_ext::adaptive_max_pool2d;
use fire_tensor::{grouped_mm, no_grad, scaled_grouped_mm, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};
use serde_json::{json, Map, Value};

use super::{
    canon_f64, canon_tensor_f64, make_i32_tensor, make_lt_tensor, opt_bool, opt_f64, opt_i64,
    opt_str, parse_usize_tuple, req_f64, req_field, req_i64, require_grad_tensor, want_backward,
    weighted_loss,
};

pub(super) fn eval_lt_grouped_mm(payload: &Value, device: Device) -> FireResult<Value> {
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

pub(super) fn eval_lt_linear_cross_entropy(payload: &Value, device: Device) -> FireResult<Value> {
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

pub(super) fn eval_lt_max_pool_with_indices(payload: &Value, device: Device) -> FireResult<Value> {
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

pub(super) fn eval_lt_nn_longtail(payload: &Value, device: Device) -> FireResult<Value> {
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
