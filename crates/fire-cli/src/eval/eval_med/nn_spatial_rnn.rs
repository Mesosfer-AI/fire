//! Wave 8 loss, activation/padding, spatial/vision, and RNN/transformer handlers.

use fire_nn::{
    Linear, Module, MultiheadAttention, RNNNonlinearity, SpectralNormLinear, TransformerActivation,
    TransformerEncoderLayer, WeightNormLinear, GRU, LSTM, RNN,
};
use fire_tensor::ops::activations::PadMode;
use fire_tensor::ops::losses_ext::{
    binary_cross_entropy, binary_cross_entropy_with_logits, cosine_embedding_loss, ctc_loss,
    huber_loss, kl_div, l1_loss, mse_loss, nll_loss, smooth_l1_loss, LossReduction,
};
use fire_tensor::ops::spatial_ext::{
    embedding_bag, Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams,
    ConvTranspose3dParams, EmbeddingBagMode, InterpolateMode,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, parse_signed_shape,
    req_field, req_str,
};
use super::{
    opt_str, opt_tensor, opt_usize, parse_usize_vec, req_i64, req_usize, require_grad,
    weighted_backward, weighted_or_scalar_backward,
};

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn opt_some_bool(obj: &Value, key: &str) -> FireResult<Option<bool>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a boolean"))),
    }
}

fn parse_tuple_1(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) if v.is_i64() || v.is_u64() => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative"))
            })
        }
        Some(v) => {
            let vec = parse_usize_vec(v, key)?;
            if vec.len() != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "Field '{key}' expected 1 element, got {}",
                    vec.len()
                )));
            }
            Ok(vec[0])
        }
    }
}

fn parse_tuple_2(obj: &Value, key: &str, default: usize) -> FireResult<[usize; 2]> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok([default, default]),
        Some(v) if v.is_i64() || v.is_u64() => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            let u = usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative"))
            })?;
            Ok([u, u])
        }
        Some(v) => {
            let vec = parse_usize_vec(v, key)?;
            if vec.len() != 2 {
                return Err(FireError::InvalidArgument(format!(
                    "Field '{key}' expected 2 elements, got {}",
                    vec.len()
                )));
            }
            Ok([vec[0], vec[1]])
        }
    }
}

fn parse_tuple_3(obj: &Value, key: &str, default: usize) -> FireResult<[usize; 3]> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok([default, default, default]),
        Some(v) if v.is_i64() || v.is_u64() => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            let u = usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative"))
            })?;
            Ok([u, u, u])
        }
        Some(v) => {
            let vec = parse_usize_vec(v, key)?;
            if vec.len() != 3 {
                return Err(FireError::InvalidArgument(format!(
                    "Field '{key}' expected 3 elements, got {}",
                    vec.len()
                )));
            }
            Ok([vec[0], vec[1], vec[2]])
        }
    }
}

fn parse_loss_reduction(name: &str) -> FireResult<LossReduction> {
    match name {
        "none" => Ok(LossReduction::None),
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "batchmean" => Ok(LossReduction::BatchMean),
        other => Err(FireError::InvalidArgument(format!(
            "Invalid reduction: {other}"
        ))),
    }
}

pub(super) fn eval_losses_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let red_str = opt_str(payload, "reduction", "mean")?;
    let reduction = parse_loss_reduction(red_str)?;
    let backward = opt_bool(payload, "backward", true)?;
    if fn_name != "kl_div" && reduction == LossReduction::BatchMean {
        return Err(FireError::InvalidArgument(
            "batchmean only valid for kl_div".into(),
        ));
    }

    match fn_name {
        "mse" | "l1" | "smooth_l1" | "huber" | "bce_with_logits" | "bce" | "kl_div" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;
            if inp.dims() != tgt.dims() {
                return Err(FireError::ShapeMismatch(format!(
                    "input {:?} != target {:?}",
                    inp.dims(),
                    tgt.dims()
                )));
            }
            let out = match fn_name {
                "mse" => mse_loss(&inp, &tgt, reduction)?,
                "l1" => l1_loss(&inp, &tgt, reduction)?,
                "smooth_l1" => {
                    let beta = opt_f64(payload, "beta", 1.0)?;
                    smooth_l1_loss(&inp, &tgt, beta, reduction)?
                }
                "huber" => {
                    let delta = opt_f64(payload, "delta", 1.0)?;
                    huber_loss(&inp, &tgt, delta, reduction)?
                }
                "bce_with_logits" => {
                    let w = opt_tensor(payload, "weight", device, false)?;
                    let pw = opt_tensor(payload, "pos_weight", device, false)?;
                    binary_cross_entropy_with_logits(
                        &inp,
                        &tgt,
                        w.as_ref(),
                        pw.as_ref(),
                        reduction,
                    )?
                }
                "bce" => {
                    let w = opt_tensor(payload, "weight", device, false)?;
                    binary_cross_entropy(&inp, &tgt, w.as_ref(), reduction)?
                }
                "kl_div" => {
                    let log_target = opt_bool(payload, "log_target", false)?;
                    kl_div(&inp, &tgt, reduction, log_target)?
                }
                _ => unreachable!(),
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
            }
            Ok(Value::Object(res))
        }
        "nll" => {
            let inp = make_tensor(req_field(payload, "input")?, device, false)?
                .with_requires_grad(backward);
            let tgt = make_tensor(req_field(payload, "target")?, device, true)?;
            let w = opt_tensor(payload, "weight", device, false)?;
            let ignore_index = opt_i64(payload, "ignore_index", -100)?;
            let out = nll_loss(&inp, &tgt, w.as_ref(), ignore_index, reduction)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
            }
            Ok(Value::Object(res))
        }
        "cosine_embedding" => {
            let x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.with_requires_grad(backward);
            let x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.with_requires_grad(backward);
            let y = make_tensor(req_field(payload, "y")?, device, false)?;
            let margin = opt_f64(payload, "margin", 0.0)?;
            let out = cosine_embedding_loss(&x1, &x2, &y, margin, reduction)?;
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
        "ctc" => {
            let raw_lp = make_tensor(req_field(payload, "log_probs")?, device, false)?;
            let log_probs = raw_lp
                .log_softmax(-1)?
                .detach()
                .with_requires_grad(backward);
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
            let in_lens = parse_usize_vec(req_field(payload, "input_lengths")?, "input_lengths")?;
            let tgt_lens =
                parse_usize_vec(req_field(payload, "target_lengths")?, "target_lengths")?;
            let blank_i64 = opt_i64(payload, "blank", 0)?;
            let num_classes = log_probs
                .dims()
                .last()
                .copied()
                .ok_or_else(|| FireError::ShapeMismatch("ctc log_probs cannot be 0D".into()))?;
            if blank_i64 < 0 || (blank_i64 as usize) >= num_classes {
                return Err(FireError::InvalidArgument(format!(
                    "blank {blank_i64} out of range"
                )));
            }
            let zero_inf = opt_bool(payload, "zero_infinity", false)?;
            let out = ctc_loss(
                &log_probs,
                &targets,
                &in_lens,
                &tgt_lens,
                blank_i64 as usize,
                reduction,
                zero_inf,
            )?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_or_scalar_backward(&out)?;
                res.insert(
                    "grad_log_probs".into(),
                    json!(require_grad(&log_probs, "log_probs")?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_losses_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_activations_pad_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;
    let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);

    if fn_name == "prelu" {
        let w =
            make_tensor(req_field(payload, "weight")?, device, false)?.with_requires_grad(backward);
        let out = x.prelu(&w)?;
        let mut res = Map::new();
        res.insert("shape".into(), json!(out.dims()));
        res.insert("values".into(), json!(canon_tensor(&out)?));
        if backward {
            weighted_backward(&out)?;
            res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            res.insert("grad_weight".into(), json!(require_grad(&w, "weight")?));
        }
        return Ok(Value::Object(res));
    }

    let out = match fn_name {
        "leaky_relu" => x.leaky_relu(opt_f64(payload, "negative_slope", 0.01)?)?,
        "elu" => x.elu(opt_f64(payload, "alpha", 1.0)?)?,
        "selu" => x.selu()?,
        "celu" => {
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if alpha == 0.0 {
                return Err(FireError::InvalidArgument(
                    "celu alpha must be non-zero".into(),
                ));
            }
            x.celu(alpha)?
        }
        "mish" => x.mish()?,
        "hardswish" => x.hardswish()?,
        "hardsigmoid" => x.hardsigmoid()?,
        "hardtanh" => {
            let lo = opt_f64(payload, "min_val", -1.0)?;
            let hi = opt_f64(payload, "max_val", 1.0)?;
            x.hardtanh(lo, hi)?
        }
        "softplus" => {
            let beta = opt_f64(payload, "beta", 1.0)?;
            let threshold = opt_f64(payload, "threshold", 20.0)?;
            x.softplus(beta, threshold)?
        }
        "softsign" => x.softsign()?,
        "logsigmoid" => x.logsigmoid()?,
        "glu" => {
            let dim = opt_isize(payload, "dim", -1)?;
            x.glu(dim)?
        }
        "pad_mode" => {
            let pad = parse_signed_shape(req_field(payload, "pad")?)?;
            let mode = match opt_str(payload, "mode", "constant")? {
                "constant" => PadMode::Constant,
                "reflect" => PadMode::Reflect,
                "replicate" => PadMode::Replicate,
                "circular" => PadMode::Circular,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown pad mode: {other}"
                    )))
                }
            };
            let val = opt_f64(payload, "value", 0.0)?;
            x.pad_with_mode(&pad, mode, val).map_err(|e| match e {
                FireError::InvalidArgument(_) => e,
                other => FireError::InvalidArgument(other.to_string()),
            })?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown med_activations_pad_ops fn: {other}"
            )))
        }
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

pub(super) fn eval_spatial_vision_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "conv3d" | "conv_transpose1d" | "conv_transpose2d" | "conv_transpose3d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(backward);
            let b =
                opt_tensor(payload, "bias", device, false)?.map(|t| t.with_requires_grad(backward));
            let groups = opt_usize(payload, "groups", 1)?;

            let out = match fn_name {
                "conv3d" => x.conv3d(
                    &w,
                    b.as_ref(),
                    Conv3dParams {
                        stride: parse_tuple_3(payload, "stride", 1)?,
                        padding: parse_tuple_3(payload, "padding", 0)?,
                        dilation: parse_tuple_3(payload, "dilation", 1)?,
                        groups,
                    },
                )?,
                "conv_transpose1d" => x.conv_transpose1d(
                    &w,
                    b.as_ref(),
                    ConvTranspose1dParams {
                        stride: parse_tuple_1(payload, "stride", 1)?,
                        padding: parse_tuple_1(payload, "padding", 0)?,
                        output_padding: parse_tuple_1(payload, "output_padding", 0)?,
                        dilation: parse_tuple_1(payload, "dilation", 1)?,
                        groups,
                    },
                )?,
                "conv_transpose2d" => x.conv_transpose2d(
                    &w,
                    b.as_ref(),
                    ConvTranspose2dParams {
                        stride: parse_tuple_2(payload, "stride", 1)?,
                        padding: parse_tuple_2(payload, "padding", 0)?,
                        output_padding: parse_tuple_2(payload, "output_padding", 0)?,
                        dilation: parse_tuple_2(payload, "dilation", 1)?,
                        groups,
                    },
                )?,
                "conv_transpose3d" => x.conv_transpose3d(
                    &w,
                    b.as_ref(),
                    ConvTranspose3dParams {
                        stride: parse_tuple_3(payload, "stride", 1)?,
                        padding: parse_tuple_3(payload, "padding", 0)?,
                        output_padding: parse_tuple_3(payload, "output_padding", 0)?,
                        dilation: parse_tuple_3(payload, "dilation", 1)?,
                        groups,
                    },
                )?,
                _ => unreachable!(),
            };

            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                if let Some(ref bt) = b {
                    res.insert("grad_b".into(), json!(require_grad(bt, "bias")?));
                }
            }
            Ok(Value::Object(res))
        }
        "adaptive_avg_pool2d" | "adaptive_max_pool2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let osize = parse_tuple_2(payload, "output_size", 1)?;
            let out = if fn_name == "adaptive_avg_pool2d" {
                x.adaptive_avg_pool2d(osize)?
            } else {
                x.adaptive_max_pool2d(osize)?.0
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
        "interpolate" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let size = parse_usize_vec(req_field(payload, "size")?, "size")?;
            let mode = match opt_str(payload, "mode", "nearest")? {
                "nearest" => InterpolateMode::Nearest,
                "linear" => InterpolateMode::Linear,
                "bilinear" => InterpolateMode::Bilinear,
                "bicubic" => InterpolateMode::Bicubic,
                "trilinear" => InterpolateMode::Trilinear,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown interpolate mode: {other}"
                    )))
                }
            };
            let align_corners = opt_some_bool(payload, "align_corners")?;
            let out = x.interpolate(Some(&size), None, mode, align_corners)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "unfold" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let ks = parse_tuple_2(payload, "kernel_size", 1)?;
            let st = parse_tuple_2(payload, "stride", 1)?;
            let pd = parse_tuple_2(payload, "padding", 0)?;
            let dl = parse_tuple_2(payload, "dilation", 1)?;
            let out = x.unfold_im2col(ks, dl, pd, st)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "fold" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let osize = parse_tuple_2(payload, "output_size", 1)?;
            let ks = parse_tuple_2(payload, "kernel_size", 1)?;
            let st = parse_tuple_2(payload, "stride", 1)?;
            let pd = parse_tuple_2(payload, "padding", 0)?;
            let dl = parse_tuple_2(payload, "dilation", 1)?;
            let out = x.fold_col2im(osize, ks, dl, pd, st)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "pixel_shuffle" | "pixel_unshuffle" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let factor_i = req_i64(payload, "factor")?;
            if factor_i <= 0 {
                return Err(FireError::InvalidArgument("factor must be > 0".into()));
            }
            let factor = factor_i as usize;
            let out = if fn_name == "pixel_shuffle" {
                x.pixel_shuffle(factor)
            } else {
                x.pixel_unshuffle(factor)
            }
            .map_err(|e| match e {
                FireError::InvalidArgument(_) => e,
                other => FireError::InvalidArgument(other.to_string()),
            })?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "batch_norm1d" | "instance_norm2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = opt_tensor(payload, "weight", device, false)?
                .map(|t| t.with_requires_grad(backward));
            let b =
                opt_tensor(payload, "bias", device, false)?.map(|t| t.with_requires_grad(backward));
            let rm = opt_tensor(payload, "running_mean", device, false)?;
            let rv = opt_tensor(payload, "running_var", device, false)?;
            let training = opt_bool(payload, "training", true)?;
            let momentum = opt_f64(payload, "momentum", 0.1)?;
            let eps = opt_f64(payload, "eps", 1e-5)?;
            let out = if fn_name == "batch_norm1d" {
                x.batch_norm1d(
                    rm.as_ref(),
                    rv.as_ref(),
                    w.as_ref(),
                    b.as_ref(),
                    training,
                    momentum,
                    eps,
                )?
            } else {
                x.instance_norm(
                    rm.as_ref(),
                    rv.as_ref(),
                    w.as_ref(),
                    b.as_ref(),
                    training,
                    momentum,
                    eps,
                )?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                if let Some(ref wt) = w {
                    res.insert("grad_w".into(), json!(require_grad(wt, "weight")?));
                }
                if let Some(ref bt) = b {
                    res.insert("grad_b".into(), json!(require_grad(bt, "bias")?));
                }
            }
            Ok(Value::Object(res))
        }
        "embedding_bag" => {
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(backward);
            let idx = make_tensor(req_field(payload, "indices")?, device, true)?;
            let offsets = make_tensor(req_field(payload, "offsets")?, device, true)?;
            let mode = match opt_str(payload, "mode", "mean")? {
                "sum" => EmbeddingBagMode::Sum,
                "mean" => EmbeddingBagMode::Mean,
                "max" => EmbeddingBagMode::Max,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown embedding_bag mode: {other}"
                    )))
                }
            };
            let psw = opt_tensor(payload, "per_sample_weights", device, false)?;
            let out = embedding_bag(&w, &idx, Some(&offsets), mode, psw.as_ref(), None)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_spatial_vision_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_rnn_transformer_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "rnn" | "lstm" | "gru" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            if x.rank() != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} expects 3D input, got {}",
                    x.shape()
                )));
            }
            let input_size = x.dims()[2];
            let hidden_size = req_usize(payload, "hidden_size")?;
            let batch_first = opt_bool(payload, "batch_first", false)?;
            let bidirectional = opt_bool(payload, "bidirectional", false)?;

            let w_ih = make_tensor(req_field(payload, "weight_ih_l0")?, device, false)?
                .with_requires_grad(backward);
            let w_hh = make_tensor(req_field(payload, "weight_hh_l0")?, device, false)?
                .with_requires_grad(backward);
            let b_ih = make_tensor(req_field(payload, "bias_ih_l0")?, device, false)?
                .with_requires_grad(backward);
            let b_hh = make_tensor(req_field(payload, "bias_hh_l0")?, device, false)?
                .with_requires_grad(backward);

            let rev_params = if bidirectional {
                Some((
                    make_tensor(req_field(payload, "weight_ih_l0_reverse")?, device, false)?
                        .with_requires_grad(backward),
                    make_tensor(req_field(payload, "weight_hh_l0_reverse")?, device, false)?
                        .with_requires_grad(backward),
                    make_tensor(req_field(payload, "bias_ih_l0_reverse")?, device, false)?
                        .with_requires_grad(backward),
                    make_tensor(req_field(payload, "bias_hh_l0_reverse")?, device, false)?
                        .with_requires_grad(backward),
                ))
            } else {
                None
            };

            let mut res = Map::new();
            let (out, w_ih_ref) = match fn_name {
                "rnn" => {
                    let mut m = RNN::new(
                        input_size,
                        hidden_size,
                        1,
                        RNNNonlinearity::Tanh,
                        true,
                        batch_first,
                        0.0,
                        bidirectional,
                        0,
                        device,
                    )?;
                    m.fwd_cells[0].weight_ih = w_ih;
                    m.fwd_cells[0].weight_hh = w_hh;
                    m.fwd_cells[0].bias_ih = Some(b_ih);
                    m.fwd_cells[0].bias_hh = Some(b_hh);
                    if let Some((rih, rhh, rbih, rbhh)) = rev_params {
                        m.rev_cells[0].weight_ih = rih;
                        m.rev_cells[0].weight_hh = rhh;
                        m.rev_cells[0].bias_ih = Some(rbih);
                        m.rev_cells[0].bias_hh = Some(rbhh);
                    }
                    let (out, hn) = m.forward_seq(&x, None)?;
                    res.insert("shape".into(), json!(out.dims()));
                    res.insert("values".into(), json!(canon_tensor(&out)?));
                    res.insert("h_n".into(), json!(canon_tensor(&hn)?));
                    (out, m.fwd_cells[0].weight_ih.clone())
                }
                "lstm" => {
                    let mut m = LSTM::new(
                        input_size,
                        hidden_size,
                        1,
                        true,
                        batch_first,
                        0.0,
                        bidirectional,
                        0,
                        device,
                    )?;
                    m.fwd_cells[0].weight_ih = w_ih;
                    m.fwd_cells[0].weight_hh = w_hh;
                    m.fwd_cells[0].bias_ih = Some(b_ih);
                    m.fwd_cells[0].bias_hh = Some(b_hh);
                    if let Some((rih, rhh, rbih, rbhh)) = rev_params {
                        m.rev_cells[0].weight_ih = rih;
                        m.rev_cells[0].weight_hh = rhh;
                        m.rev_cells[0].bias_ih = Some(rbih);
                        m.rev_cells[0].bias_hh = Some(rbhh);
                    }
                    let (out, (hn, cn)) = m.forward_seq(&x, None)?;
                    res.insert("shape".into(), json!(out.dims()));
                    res.insert("values".into(), json!(canon_tensor(&out)?));
                    res.insert("h_n".into(), json!(canon_tensor(&hn)?));
                    res.insert("c_n".into(), json!(canon_tensor(&cn)?));
                    (out, m.fwd_cells[0].weight_ih.clone())
                }
                "gru" => {
                    let mut m = GRU::new(
                        input_size,
                        hidden_size,
                        1,
                        true,
                        batch_first,
                        0.0,
                        bidirectional,
                        0,
                        device,
                    )?;
                    m.fwd_cells[0].weight_ih = w_ih;
                    m.fwd_cells[0].weight_hh = w_hh;
                    m.fwd_cells[0].bias_ih = Some(b_ih);
                    m.fwd_cells[0].bias_hh = Some(b_hh);
                    if let Some((rih, rhh, rbih, rbhh)) = rev_params {
                        m.rev_cells[0].weight_ih = rih;
                        m.rev_cells[0].weight_hh = rhh;
                        m.rev_cells[0].bias_ih = Some(rbih);
                        m.rev_cells[0].bias_hh = Some(rbhh);
                    }
                    let (out, hn) = m.forward_seq(&x, None)?;
                    res.insert("shape".into(), json!(out.dims()));
                    res.insert("values".into(), json!(canon_tensor(&out)?));
                    res.insert("h_n".into(), json!(canon_tensor(&hn)?));
                    (out, m.fwd_cells[0].weight_ih.clone())
                }
                _ => unreachable!(),
            };

            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert(
                    "grad_w_ih".into(),
                    json!(require_grad(&w_ih_ref, "weight_ih_l0")?),
                );
            }
            Ok(Value::Object(res))
        }
        "mha" => {
            let q =
                make_tensor(req_field(payload, "q")?, device, false)?.with_requires_grad(backward);
            let k =
                make_tensor(req_field(payload, "k")?, device, false)?.with_requires_grad(backward);
            let v =
                make_tensor(req_field(payload, "v")?, device, false)?.with_requires_grad(backward);
            let num_heads = req_usize(payload, "num_heads")?;
            let is_causal = opt_bool(payload, "is_causal", false)?;

            let wq = make_tensor(req_field(payload, "w_q")?, device, false)?;
            let wk = make_tensor(req_field(payload, "w_k")?, device, false)?;
            let wv = make_tensor(req_field(payload, "w_v")?, device, false)?;
            let wo = make_tensor(req_field(payload, "w_o")?, device, false)?;
            let bq = make_tensor(req_field(payload, "b_q")?, device, false)?;
            let bk = make_tensor(req_field(payload, "b_k")?, device, false)?;
            let bv = make_tensor(req_field(payload, "b_v")?, device, false)?;
            let bo = make_tensor(req_field(payload, "b_o")?, device, false)?;

            let in_proj_w = Tensor::cat(&[&wq, &wk, &wv], 0)?;
            let in_proj_b = Tensor::cat(&[&bq, &bk, &bv], 0)?;
            let out_proj = Linear::from_tensors(wo, Some(bo))?;
            let mha = MultiheadAttention::from_parts(
                in_proj_w,
                Some(in_proj_b),
                out_proj,
                num_heads,
                0.0,
                true,
                0,
            )?;
            let (out, _) = mha.forward_qkv(&q, &k, &v, None, None, false, is_causal)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_q".into(), json!(require_grad(&q, "q")?));
                res.insert("grad_k".into(), json!(require_grad(&k, "k")?));
                res.insert("grad_v".into(), json!(require_grad(&v, "v")?));
            }
            Ok(Value::Object(res))
        }
        "transformer_encoder_layer" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let num_heads = req_usize(payload, "num_heads")?;
            let d_model = x
                .dims()
                .last()
                .copied()
                .ok_or_else(|| FireError::ShapeMismatch("transformer x cannot be 0D".into()))?;
            let ffn_dim = req_usize(payload, "ffn_dim")?;
            let mut layer = TransformerEncoderLayer::new(
                d_model,
                num_heads,
                ffn_dim,
                0.0,
                TransformerActivation::Relu,
                1e-5,
                true,
                false,
                0,
                device,
            )?;
            layer.train(false);
            layer.self_attn.in_proj_weight =
                make_tensor(req_field(payload, "in_proj_weight")?, device, false)?;
            layer.self_attn.in_proj_bias = Some(make_tensor(
                req_field(payload, "in_proj_bias")?,
                device,
                false,
            )?);
            layer.self_attn.out_proj = Linear::from_tensors(
                make_tensor(req_field(payload, "out_proj_weight")?, device, false)?,
                Some(make_tensor(
                    req_field(payload, "out_proj_bias")?,
                    device,
                    false,
                )?),
            )?;
            layer.linear1 = Linear::from_tensors(
                make_tensor(req_field(payload, "linear1_weight")?, device, false)?,
                Some(make_tensor(
                    req_field(payload, "linear1_bias")?,
                    device,
                    false,
                )?),
            )?;
            layer.linear2 = Linear::from_tensors(
                make_tensor(req_field(payload, "linear2_weight")?, device, false)?,
                Some(make_tensor(
                    req_field(payload, "linear2_bias")?,
                    device,
                    false,
                )?),
            )?;
            let out = layer.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "weight_norm" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?;
            let b = opt_tensor(payload, "bias", device, false)?;
            let lin = Linear::from_tensors(w, b)?;
            let wn = WeightNormLinear::from_linear(&lin, 0)?;
            let out = wn.forward(&x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "spectral_norm" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(backward);
            let u = make_tensor(req_field(payload, "u")?, device, false)?;
            let n_iter = opt_usize(payload, "n_power_iterations", 1)?;
            let in_f = w.dims().get(1).copied().ok_or_else(|| {
                FireError::ShapeMismatch("spectral_norm weight must be 2D".into())
            })?;
            let lin = Linear::from_tensors(w, None)?;
            let mut sn = SpectralNormLinear::from_linear(&lin, n_iter, 1e-12)?;
            sn.set_u_v(u, Tensor::zeros(&[in_f], DType::F32, device)?)?;
            let out = sn.forward(&x)?;
            let sigma_val = sn.sigma()?.item_f32()?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            res.insert("sigma".into(), json!(canon_f32(sigma_val)));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert(
                    "grad_w".into(),
                    json!(require_grad(&sn.weight_orig, "weight")?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_rnn_transformer_ops fn: {other}"
        ))),
    }
}
