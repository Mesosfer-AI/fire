//! Extended Waves 2-6 parity evaluation handlers for `fire-cli` (`full` contract).

use std::collections::HashSet;
use std::time::Instant;

use fire_backend::{CrossEntropyOpts, ReductionMode, SdpaOpts};
use fire_compile::{compile_training_graph, trace_fn};
use fire_data::TokenBatchLoader;
use fire_nn::conv_norm::{batch_norm2d_fn, group_norm_fn};
use fire_nn::rope_kv::apply_rotary_emb;
use fire_nn::{
    CausalSelfAttention, Embedding, GPTConfig, KVCache, Linear, RotaryEmbedding, TransformerBlock,
    GPT, MLP,
};
use fire_optim::{clip_grad_norm_, AdamW, AdjustLrFn, Muon, MuonConfig, ParamGroup, Sgd};
use fire_tensor::{GradScaler, GradScalerConfig, Tensor};
use fire_types::{Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f32, opt_f64, req_field, req_isize, req_str,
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

fn opt_some_f64(obj: &Value, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

fn opt_some_usize(obj: &Value, key: &str) -> FireResult<Option<usize>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            if n < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Field '{key}' must be non-negative, got {n}"
                )));
            }
            Ok(Some(n as usize))
        }
    }
}

fn opt_usize(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
    Ok(opt_some_usize(obj, key)?.unwrap_or(default))
}

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn parse_pair_isize(obj: &Value, key: &str, default: [isize; 2]) -> FireResult<[isize; 2]> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            if let Some(n) = v.as_i64() {
                let sz = isize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!("Field '{key}' out of range"))
                })?;
                return Ok([sz, sz]);
            }
            if let Some(arr) = v.as_array() {
                if arr.len() == 2 {
                    let a = arr[0].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(format!("Field '{key}' must contain integers"))
                    })?;
                    let b = arr[1].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(format!("Field '{key}' must contain integers"))
                    })?;
                    return Ok([a as isize, b as isize]);
                }
            }
            Err(FireError::InvalidArgument(format!(
                "Field '{key}' must be an int or 2-element int list"
            )))
        }
    }
}

fn parse_opt_dims(obj: &Value, key: &str, rank: usize) -> FireResult<Option<Vec<isize>>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an array of ints"))
            })?;
            let mut dims = Vec::with_capacity(arr.len());
            let mut seen = HashSet::with_capacity(arr.len());
            for item in arr {
                let raw = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
                })? as isize;
                let resolved = if raw < 0 { (rank as isize) + raw } else { raw };
                if resolved < 0 || (resolved as usize) >= rank {
                    return Err(FireError::InvalidArgument(format!(
                        "Dimension {raw} out of range for rank {rank}"
                    )));
                }
                if !seen.insert(resolved as usize) {
                    return Err(FireError::InvalidArgument(format!(
                        "Duplicate dim {raw} in '{key}'"
                    )));
                }
                dims.push(raw);
            }
            Ok(Some(dims))
        }
    }
}

fn parse_ord(obj: &Value, key: &str, default: f64) -> FireResult<f64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => match s.as_str() {
            "inf" | "Inf" | "INF" => Ok(f64::INFINITY),
            "-inf" | "-Inf" | "-INF" => Ok(f64::NEG_INFINITY),
            other => Err(FireError::InvalidArgument(format!(
                "Invalid {key} string '{other}'"
            ))),
        },
        Some(v) => v.as_f64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' must be number or 'inf'"))
        }),
    }
}

// ---------------------------------------------------------------------------
// 2.1 math_linalg_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_math_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match name {
        "sin" | "cos" | "square" | "reciprocal" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let out = match name {
                "sin" => x.sin()?,
                "cos" => x.cos()?,
                "square" => x.square()?,
                _ => x.reciprocal()?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "clamp" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let lo = opt_some_f64(payload, "min")?;
            let hi = opt_some_f64(payload, "max")?;
            if lo.is_none() && hi.is_none() {
                return Err(FireError::InvalidArgument(
                    "clamp requires at least one of min or max".into(),
                ));
            }
            let out = x.clamp(lo, hi)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "nd_matmul" => {
            let a =
                make_tensor(req_field(payload, "a")?, device, false)?.with_requires_grad(do_bwd);
            let b =
                make_tensor(req_field(payload, "b")?, device, false)?.with_requires_grad(do_bwd);
            let out = a.matmul(&b)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(obj))
        }
        "addmm" => {
            let bias =
                make_tensor(req_field(payload, "bias")?, device, false)?.with_requires_grad(do_bwd);
            let mat1 =
                make_tensor(req_field(payload, "mat1")?, device, false)?.with_requires_grad(do_bwd);
            let mat2 =
                make_tensor(req_field(payload, "mat2")?, device, false)?.with_requires_grad(do_bwd);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let out = bias.addmm(&mat1, &mat2, beta, alpha)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_bias".into(), json!(require_grad(&bias, "bias")?));
                obj.insert("grad_mat1".into(), json!(require_grad(&mat1, "mat1")?));
                obj.insert("grad_mat2".into(), json!(require_grad(&mat2, "mat2")?));
            }
            Ok(Value::Object(obj))
        }
        "outer" => {
            let a =
                make_tensor(req_field(payload, "a")?, device, false)?.with_requires_grad(do_bwd);
            let b =
                make_tensor(req_field(payload, "b")?, device, false)?.with_requires_grad(do_bwd);
            if a.rank() != 1 || b.rank() != 1 {
                return Err(FireError::ShapeMismatch(
                    "outer expects two 1D vectors".into(),
                ));
            }
            let out = a.outer(&b)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(obj))
        }
        "reduce_dims" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let reduce_kind = payload
                .get("reduce")
                .and_then(Value::as_str)
                .unwrap_or("sum");
            let dims = parse_opt_dims(payload, "dims", x.rank())?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let ds = dims.as_deref().unwrap_or(&[]);
            let mut out = match reduce_kind {
                "sum" => x.sum_dims(ds, keepdim)?,
                "mean" => x.mean_dims(ds, keepdim)?,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown reduce kind '{other}'"
                    )))
                }
            };
            if dims.is_none() && keepdim && out.rank() == 0 && x.rank() > 0 {
                out = out.reshape(&vec![1; x.rank()])?;
            }
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "var_ext" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dims = parse_opt_dims(payload, "dims", x.rank())?;
            let correction = opt_usize(payload, "correction", 1)?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let ds = dims.as_deref().unwrap_or(&[]);
            let out = x.var_ext(ds, correction, keepdim)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "vector_norm" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let ord = parse_ord(payload, "ord", 2.0)?;
            let dims = parse_opt_dims(payload, "dims", x.rank())?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let ds = dims.as_deref().unwrap_or(&[]);
            let out = x.vector_norm(ord, ds, keepdim)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "min_dim" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let dim = req_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (vals, idxs) = x.min_dim(dim, keepdim)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(vals.dims()));
            obj.insert("values".into(), json!(canon_tensor(&vals)?));
            obj.insert("indices".into(), json!(idxs.to_i32_vec()?));
            if do_bwd {
                weighted_backward(&vals)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown math_linalg_ops fn '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 2.2 conv_pool_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_conv_pool_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match name {
        "conv1d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b = match payload.get("bias") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.with_requires_grad(do_bwd)),
            };
            let stride = opt_i64(payload, "stride", 1)?;
            let padding = opt_i64(payload, "padding", 0)?;
            let dilation = opt_i64(payload, "dilation", 1)?;
            let groups = opt_i64(payload, "groups", 1)?;
            if stride < 1 || dilation < 1 || groups < 1 || padding < 0 {
                return Err(FireError::InvalidArgument(
                    "Invalid conv1d hyperparameters".into(),
                ));
            }
            let (s, p, d, g) = (
                stride as usize,
                padding as usize,
                dilation as usize,
                groups as usize,
            );
            if x.rank() != 3
                || w.rank() != 3
                || x.dims()[1] != w.dims()[1] * g
                || !w.dims()[0].is_multiple_of(g)
            {
                return Err(FireError::ShapeMismatch(
                    "conv1d shape/groups mismatch".into(),
                ));
            }
            let out = x.conv1d(&w, b.as_ref(), s, p, d, g)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                if let Some(ref bt) = b {
                    obj.insert("grad_b".into(), json!(require_grad(bt, "bias")?));
                }
            }
            Ok(Value::Object(obj))
        }
        "conv2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b = match payload.get("bias") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.with_requires_grad(do_bwd)),
            };
            let stride = parse_pair_isize(payload, "stride", [1, 1])?;
            let padding = parse_pair_isize(payload, "padding", [0, 0])?;
            let dilation = parse_pair_isize(payload, "dilation", [1, 1])?;
            let groups = opt_i64(payload, "groups", 1)?;
            if stride[0] < 1
                || stride[1] < 1
                || dilation[0] < 1
                || dilation[1] < 1
                || groups < 1
                || padding[0] < 0
                || padding[1] < 0
            {
                return Err(FireError::InvalidArgument(
                    "Invalid conv2d hyperparameters".into(),
                ));
            }
            let g = groups as usize;
            if x.rank() != 4
                || w.rank() != 4
                || x.dims()[1] != w.dims()[1] * g
                || !w.dims()[0].is_multiple_of(g)
            {
                return Err(FireError::ShapeMismatch(
                    "conv2d shape/groups mismatch".into(),
                ));
            }
            let out = x.conv2d(
                &w,
                b.as_ref(),
                [stride[0] as usize, stride[1] as usize],
                [padding[0] as usize, padding[1] as usize],
                [dilation[0] as usize, dilation[1] as usize],
                g,
            )?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                if let Some(ref bt) = b {
                    obj.insert("grad_b".into(), json!(require_grad(bt, "bias")?));
                }
            }
            Ok(Value::Object(obj))
        }
        "max_pool2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let ks = parse_pair_isize(payload, "kernel_size", [2, 2])?;
            let stride = parse_pair_isize(payload, "stride", ks)?;
            let padding = parse_pair_isize(payload, "padding", [0, 0])?;
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "max_pool2d expects 4D [N, C, H, W]".into(),
                ));
            }
            if ks[0] < 1
                || ks[1] < 1
                || stride[0] < 1
                || stride[1] < 1
                || padding[0] < 0
                || padding[1] < 0
            {
                return Err(FireError::InvalidArgument(
                    "Invalid max_pool2d parameters".into(),
                ));
            }
            let (out, _idxs) = x.max_pool2d(
                [ks[0] as usize, ks[1] as usize],
                [stride[0] as usize, stride[1] as usize],
                [padding[0] as usize, padding[1] as usize],
            )?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "avg_pool2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let ks = parse_pair_isize(payload, "kernel_size", [2, 2])?;
            let stride = parse_pair_isize(payload, "stride", ks)?;
            let padding = parse_pair_isize(payload, "padding", [0, 0])?;
            let count_include_pad = opt_bool(payload, "count_include_pad", true)?;
            if x.rank() != 4 {
                return Err(FireError::ShapeMismatch(
                    "avg_pool2d expects 4D [N, C, H, W]".into(),
                ));
            }
            if ks[0] < 1
                || ks[1] < 1
                || stride[0] < 1
                || stride[1] < 1
                || padding[0] < 0
                || padding[1] < 0
            {
                return Err(FireError::InvalidArgument(
                    "Invalid avg_pool2d parameters".into(),
                ));
            }
            let out = x.avg_pool2d(
                [ks[0] as usize, ks[1] as usize],
                [stride[0] as usize, stride[1] as usize],
                [padding[0] as usize, padding[1] as usize],
                count_include_pad,
            )?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "pad" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let arr = req_field(payload, "pad")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("pad must be an array".into()))?;
            if !arr.len().is_multiple_of(2) || arr.len() / 2 > x.rank() {
                return Err(FireError::InvalidArgument(
                    "pad must be an even-length list <= 2*ndim".into(),
                ));
            }
            let mut pad_vals = Vec::with_capacity(arr.len());
            for item in arr {
                let v = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("pad entries must be integers".into())
                })?;
                pad_vals.push(v as isize);
            }
            let val = opt_f64(payload, "value", 0.0)?;
            let out = x.pad(&pad_vals, val)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown conv_pool_ops fn '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 2.3 loss_norm_bwd_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_loss_norm_bwd_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match name {
        "cross_entropy_ext" => {
            let logits = make_tensor(req_field(payload, "logits")?, device, false)?
                .with_requires_grad(do_bwd);
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
            let ignore_index = opt_i64(payload, "ignore_index", -100)?;
            let red_str = payload
                .get("reduction")
                .and_then(Value::as_str)
                .unwrap_or("mean");
            let reduction = match red_str {
                "none" => ReductionMode::None,
                "mean" => ReductionMode::Mean,
                "sum" => ReductionMode::Sum,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid reduction '{other}'"
                    )))
                }
            };
            let label_smoothing = opt_f32(payload, "label_smoothing", 0.0)?;
            if !(0.0..=1.0).contains(&label_smoothing) {
                return Err(FireError::InvalidArgument(
                    "label_smoothing must be in [0.0, 1.0]".into(),
                ));
            }
            if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
                return Err(FireError::ShapeMismatch(
                    "cross_entropy_ext expects logits [N, V] and targets [N]".into(),
                ));
            }
            let opts = CrossEntropyOpts {
                ignore_index,
                reduction,
                label_smoothing,
            };
            let loss = logits.cross_entropy_ext(&targets, opts)?;
            let mut obj = Map::new();
            if reduction == ReductionMode::None {
                obj.insert("shape".into(), json!(loss.dims()));
                obj.insert("values".into(), json!(canon_tensor(&loss)?));
                if do_bwd {
                    weighted_backward(&loss)?;
                    obj.insert(
                        "grad_logits".into(),
                        json!(require_grad(&logits, "logits")?),
                    );
                }
            } else {
                obj.insert("loss".into(), json!(canon_f32(loss.item_f32()?)));
                if do_bwd {
                    loss.backward()?;
                    obj.insert(
                        "grad_logits".into(),
                        json!(require_grad(&logits, "logits")?),
                    );
                }
            }
            Ok(Value::Object(obj))
        }
        "fused_linear_ce" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b = match payload.get("bias") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.with_requires_grad(do_bwd)),
            };
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
            let ignore_index = opt_i64(payload, "ignore_index", -100)?;
            let label_smoothing = opt_f32(payload, "label_smoothing", 0.0)?;
            let chunk_size = opt_usize(payload, "chunk_size", 4)?;
            let opts = CrossEntropyOpts {
                ignore_index,
                reduction: ReductionMode::Mean,
                label_smoothing,
            };
            let loss = x.fused_linear_cross_entropy(&w, b.as_ref(), &targets, opts, chunk_size)?;
            let mut obj = Map::new();
            obj.insert("loss".into(), json!(canon_f32(loss.item_f32()?)));
            if do_bwd {
                loss.backward()?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                if let Some(ref bt) = b {
                    obj.insert("grad_b".into(), json!(require_grad(bt, "bias")?));
                }
            }
            Ok(Value::Object(obj))
        }
        "rms_norm_opt" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = match payload.get("weight") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.with_requires_grad(do_bwd)),
            };
            let eps = opt_f32(payload, "eps", 1e-5)?;
            let out = x.rms_norm_opt(w.as_ref(), eps)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                if let Some(ref wt) = w {
                    obj.insert("grad_w".into(), json!(require_grad(wt, "weight")?));
                }
            }
            Ok(Value::Object(obj))
        }
        "layer_norm_bwd" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(true);
            let w =
                make_tensor(req_field(payload, "weight")?, device, false)?.with_requires_grad(true);
            let b =
                make_tensor(req_field(payload, "bias")?, device, false)?.with_requires_grad(true);
            let eps = opt_f32(payload, "eps", 1e-5)?;
            let out = x.layer_norm(&w, &b, eps)?;
            weighted_backward(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": require_grad(&x, "x")?,
                "grad_w": require_grad(&w, "weight")?,
                "grad_b": require_grad(&b, "bias")?,
            }))
        }
        "embedding_bwd" => {
            let w =
                make_tensor(req_field(payload, "weight")?, device, false)?.with_requires_grad(true);
            let indices = make_tensor(req_field(payload, "indices")?, device, true)?;
            let out = w.embedding(&indices)?;
            weighted_backward(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_w": require_grad(&w, "weight")?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown loss_norm_bwd_ops fn '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 2.4 sdpa_gqa_bwd_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_sdpa_gqa_bwd_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let do_bwd = opt_bool(payload, "backward", false)?;
    let q = make_tensor(req_field(payload, "q")?, device, false)?.with_requires_grad(do_bwd);
    let k = make_tensor(req_field(payload, "k")?, device, false)?.with_requires_grad(do_bwd);
    let v = make_tensor(req_field(payload, "v")?, device, false)?.with_requires_grad(do_bwd);
    let is_causal = opt_bool(payload, "is_causal", false)?;
    let enable_gqa = opt_bool(payload, "enable_gqa", false)?;
    let window_size = match payload.get("window_size") {
        None | Some(Value::Null) => None,
        Some(val) => {
            let n = val.as_i64().ok_or_else(|| {
                FireError::InvalidArgument("window_size must be an integer".into())
            })?;
            if n < 1 {
                return Err(FireError::InvalidArgument(format!(
                    "window_size must be >= 1, got {n}"
                )));
            }
            Some(n as usize)
        }
    };
    let scale = opt_some_f64(payload, "scale")?.map(|s| s as f32);

    let opts = SdpaOpts {
        is_causal,
        enable_gqa,
        window_size,
        scale,
    };
    let out = q.sdpa_ext(&k, &v, opts)?;
    let mut obj = Map::new();
    obj.insert("shape".into(), json!(out.dims()));
    obj.insert("values".into(), json!(canon_tensor(&out)?));
    if do_bwd {
        weighted_backward(&out)?;
        obj.insert("grad_q".into(), json!(require_grad(&q, "q")?));
        obj.insert("grad_k".into(), json!(require_grad(&k, "k")?));
        obj.insert("grad_v".into(), json!(require_grad(&v, "v")?));
    }
    Ok(Value::Object(obj))
}

// ---------------------------------------------------------------------------
// 2.5 nn_llm_block_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_nn_llm_block_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;
    let do_bwd = opt_bool(payload, "backward", false)?;

    match name {
        "rope" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let theta = opt_f32(payload, "theta", 10000.0)?;
            let offset = opt_usize(payload, "offset", 0)?;
            let out = apply_rotary_emb(&x, theta, offset)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }
        "kv_cache_decode" => {
            let qp = make_tensor(req_field(payload, "q_prefill")?, device, false)?;
            let kp = make_tensor(req_field(payload, "k_prefill")?, device, false)?;
            let vp = make_tensor(req_field(payload, "v_prefill")?, device, false)?;
            let qs = make_tensor(req_field(payload, "q_step")?, device, false)?;
            let ks = make_tensor(req_field(payload, "k_step")?, device, false)?;
            let vs = make_tensor(req_field(payload, "v_step")?, device, false)?;
            let max_seq_len = opt_usize(payload, "max_seq_len", 16)?;
            let enable_gqa = opt_bool(payload, "enable_gqa", false)?;
            let mut cache = KVCache::new(
                1,
                kp.dims()[0],
                kp.dims()[1],
                max_seq_len,
                kp.dims()[3],
                kp.dtype(),
                device,
            )?;
            let (k_pre, v_pre) = cache.update_and_advance(0, &kp, &vp)?;
            let prefill_out = qp.sdpa_ext(
                &k_pre,
                &v_pre,
                SdpaOpts {
                    is_causal: true,
                    enable_gqa,
                    window_size: None,
                    scale: None,
                },
            )?;
            let (k_all, v_all) = cache.update_and_advance(0, &ks, &vs)?;
            let step_out = qs.sdpa_ext(
                &k_all,
                &v_all,
                SdpaOpts {
                    is_causal: false,
                    enable_gqa,
                    window_size: None,
                    scale: None,
                },
            )?;
            Ok(json!({
                "prefill_values": canon_tensor(&prefill_out)?,
                "step_values": canon_tensor(&step_out)?,
                "cache_len": cache.seq_len(),
            }))
        }
        "swiglu_mlp" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let wg = make_tensor(req_field(payload, "w_gate")?, device, false)?
                .with_requires_grad(do_bwd);
            let wu =
                make_tensor(req_field(payload, "w_up")?, device, false)?.with_requires_grad(do_bwd);
            let wd = make_tensor(req_field(payload, "w_down")?, device, false)?
                .with_requires_grad(do_bwd);
            let mlp = MLP::from_swiglu_weights(wg.clone(), wu.clone(), wd.clone())?;
            let out = mlp.forward(&x)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w_gate".into(), json!(require_grad(&wg, "w_gate")?));
                obj.insert("grad_w_up".into(), json!(require_grad(&wu, "w_up")?));
                obj.insert("grad_w_down".into(), json!(require_grad(&wd, "w_down")?));
            }
            Ok(Value::Object(obj))
        }
        "batch_norm2d" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b =
                make_tensor(req_field(payload, "bias")?, device, false)?.with_requires_grad(do_bwd);
            let rm = make_tensor(req_field(payload, "running_mean")?, device, false)?;
            let rv = make_tensor(req_field(payload, "running_var")?, device, false)?;
            let training = opt_bool(payload, "training", true)?;
            let momentum = opt_f32(payload, "momentum", 0.1)?;
            let eps = opt_f32(payload, "eps", 1e-5)?;
            let out = batch_norm2d_fn(&x, &rm, &rv, Some(&w), Some(&b), training, momentum, eps)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            obj.insert("running_mean".into(), json!(canon_tensor(&rm)?));
            obj.insert("running_var".into(), json!(canon_tensor(&rv)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "bias")?));
            }
            Ok(Value::Object(obj))
        }
        "group_norm" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(do_bwd);
            let num_groups = opt_usize(payload, "num_groups", 1)?;
            let w = make_tensor(req_field(payload, "weight")?, device, false)?
                .with_requires_grad(do_bwd);
            let b =
                make_tensor(req_field(payload, "bias")?, device, false)?.with_requires_grad(do_bwd);
            let eps = opt_f32(payload, "eps", 1e-5)?;
            let out = group_norm_fn(&x, num_groups, Some(&w), Some(&b), eps)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_tensor(&out)?));
            if do_bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                obj.insert("grad_w".into(), json!(require_grad(&w, "weight")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "bias")?));
            }
            Ok(Value::Object(obj))
        }
        "gpt_step" => {
            let tokens = make_tensor(req_field(payload, "tokens")?, device, true)?;
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;
            let wte =
                make_tensor(req_field(payload, "wte")?, device, false)?.with_requires_grad(true);
            let wq =
                make_tensor(req_field(payload, "wq")?, device, false)?.with_requires_grad(true);
            let wk =
                make_tensor(req_field(payload, "wk")?, device, false)?.with_requires_grad(true);
            let wv =
                make_tensor(req_field(payload, "wv")?, device, false)?.with_requires_grad(true);
            let wo =
                make_tensor(req_field(payload, "wo")?, device, false)?.with_requires_grad(true);
            let wg =
                make_tensor(req_field(payload, "w_gate")?, device, false)?.with_requires_grad(true);
            let wu =
                make_tensor(req_field(payload, "w_up")?, device, false)?.with_requires_grad(true);
            let wd =
                make_tensor(req_field(payload, "w_down")?, device, false)?.with_requires_grad(true);
            let lm_head = make_tensor(req_field(payload, "lm_head")?, device, false)?
                .with_requires_grad(true);
            let n_head = opt_usize(payload, "n_head", 1)?;
            let n_kv_head = opt_usize(payload, "n_kv_head", n_head)?;
            let theta = opt_f32(payload, "theta", 10000.0)?;
            let eps = opt_f32(payload, "eps", 1e-5)?;

            let vocab_size = wte.dims()[0];
            let n_embd = wte.dims()[1];
            let seq_len = tokens.dims()[1].max(1);
            let cfg = GPTConfig {
                vocab_size,
                max_seq_len: seq_len,
                n_layer: 1,
                n_head,
                n_kv_head,
                n_embd,
                mlp_hidden: wg.dims()[0],
                rope_theta: theta,
                rms_eps: eps,
                qk_norm: true,
                window_size: None,
            };
            let attn = CausalSelfAttention::from_qkv_weights(
                wq, wk, wv, wo, n_head, n_kv_head, true, None, eps,
            )?;
            let mlp = MLP::from_swiglu_weights(wg, wu, wd)?;
            let block = TransformerBlock::from_parts(attn, mlp, eps)?;
            let rope = RotaryEmbedding::new(cfg.head_dim(), seq_len, theta, device)?;
            let gpt = GPT::from_parts(
                cfg,
                Embedding::from_weight(wte.clone())?,
                vec![block],
                Linear::from_tensors(lm_head.clone(), None)?,
                rope,
            )?;
            let (_logits, loss) = gpt.forward_loss(&tokens, &targets)?;
            loss.backward()?;
            Ok(json!({
                "loss": canon_f32(loss.item_f32()?),
                "grad_wte": require_grad(&wte, "wte")?,
                "grad_lm_head": require_grad(&lm_head, "lm_head")?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown nn_llm_block_ops fn '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 2.6 optim_groups_muon_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_optim_groups_muon_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let name = req_str(payload, "fn")?;

    match name {
        "adamw_groups" => {
            let p0 =
                make_tensor(req_field(payload, "p0")?, device, false)?.with_requires_grad(true);
            let g0 = make_tensor(req_field(payload, "g0")?, device, false)?;
            let p1 =
                make_tensor(req_field(payload, "p1")?, device, false)?.with_requires_grad(true);
            let g1 = make_tensor(req_field(payload, "g1")?, device, false)?;
            let lr0 = opt_f64(payload, "lr0", 1e-2)?;
            let wd0 = opt_f64(payload, "wd0", 0.01)?;
            let lr1 = opt_f64(payload, "lr1", 1e-2)?;
            let wd1 = opt_f64(payload, "wd1", 0.0)?;
            let b1 = opt_f64(payload, "beta1", 0.9)?;
            let b2 = opt_f64(payload, "beta2", 0.999)?;
            let eps = opt_f64(payload, "eps", 1e-8)?;
            let steps = opt_i64(payload, "steps", 1)?;
            if steps < 1 {
                return Err(FireError::InvalidArgument("steps must be >= 1".into()));
            }
            let groups = vec![
                ParamGroup::new(vec![p0.clone()], lr0)
                    .with_weight_decay(wd0)
                    .with_betas(b1, b2)
                    .with_eps(eps),
                ParamGroup::new(vec![p1.clone()], lr1)
                    .with_weight_decay(wd1)
                    .with_betas(b1, b2)
                    .with_eps(eps),
            ];
            let mut opt = AdamW::from_groups(groups)?;
            for _ in 0..steps {
                opt.zero_grad();
                p0.set_grad(Some(g0.contiguous()?));
                p1.set_grad(Some(g1.contiguous()?));
                opt.step()?;
            }
            Ok(json!({
                "param0": canon_tensor(&p0)?,
                "param1": canon_tensor(&p1)?,
            }))
        }
        "sgd_nesterov" => {
            let p =
                make_tensor(req_field(payload, "param")?, device, false)?.with_requires_grad(true);
            let g = make_tensor(req_field(payload, "grad")?, device, false)?;
            let lr = opt_f32(payload, "lr", 0.05)?;
            let momentum = opt_f32(payload, "momentum", 0.9)?;
            let wd = opt_f32(payload, "weight_decay", 0.01)?;
            let nesterov = opt_bool(payload, "nesterov", true)?;
            let steps = opt_i64(payload, "steps", 1)?;
            if steps < 1 {
                return Err(FireError::InvalidArgument("steps must be >= 1".into()));
            }
            let mut opt = Sgd::new_with_nesterov(vec![p.clone()], lr, momentum, wd, nesterov)?;
            for _ in 0..steps {
                opt.zero_grad();
                p.set_grad(Some(g.contiguous()?));
                opt.step()?;
            }
            Ok(json!({ "shape": p.dims(), "param": canon_tensor(&p)? }))
        }
        "muon_step" => {
            let p =
                make_tensor(req_field(payload, "param")?, device, false)?.with_requires_grad(true);
            let g = make_tensor(req_field(payload, "grad")?, device, false)?;
            if p.rank() != 2 || g.shape() != p.shape() {
                return Err(FireError::ShapeMismatch(
                    "Muon requires matching 2D param and grad".into(),
                ));
            }
            let lr = opt_f64(payload, "lr", 0.02)?;
            let wd = opt_f64(payload, "weight_decay", 0.1)?;
            let momentum = opt_f64(payload, "momentum", 0.95)?;
            let nesterov = opt_bool(payload, "nesterov", true)?;
            let ns_steps = opt_i64(payload, "ns_steps", 5)?;
            let eps = opt_f64(payload, "eps", 1e-7)?;
            let steps = opt_i64(payload, "steps", 1)?;
            if steps < 1 || !(1..100).contains(&ns_steps) {
                return Err(FireError::InvalidArgument(
                    "Invalid Muon steps or ns_steps".into(),
                ));
            }
            let adjust_lr_fn = match payload
                .get("adjust_lr_fn")
                .and_then(Value::as_str)
                .unwrap_or("original")
            {
                "original" => AdjustLrFn::Original,
                "match_rms_adamw" => AdjustLrFn::MatchRmsAdamW,
                "spectral_unclamped" => AdjustLrFn::SpectralUnclamped,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown Muon adjust_lr_fn '{other}'"
                    )))
                }
            };
            let cfg = MuonConfig {
                lr,
                weight_decay: wd,
                momentum,
                nesterov,
                eps,
                ns_steps: ns_steps as usize,
                adjust_lr_fn,
                ..MuonConfig::default()
            };
            let mut opt = Muon::new(vec![p.clone()], cfg)?;
            for _ in 0..steps {
                opt.zero_grad();
                p.set_grad(Some(g.contiguous()?));
                opt.step()?;
            }
            Ok(json!({ "shape": p.dims(), "param": canon_tensor(&p)? }))
        }
        "clip_grad_norm" => {
            let raw_grads = req_field(payload, "grads")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("grads must be a list".into()))?;
            if raw_grads.is_empty() {
                return Err(FireError::InvalidArgument(
                    "clip_grad_norm requires non-empty grads list".into(),
                ));
            }
            let max_norm = opt_f64(payload, "max_norm", 1.0)?;
            let norm_type = parse_ord(payload, "norm_type", 2.0)?;
            let mut params = Vec::with_capacity(raw_grads.len());
            for spec in raw_grads {
                let g = make_tensor(spec, device, false)?;
                let p = Tensor::zeros_like(&g)?.with_requires_grad(true);
                p.set_grad(Some(g.contiguous()?));
                params.push(p);
            }
            let total = clip_grad_norm_(&params, max_norm, norm_type)?;
            let mut out_grads = Vec::with_capacity(params.len());
            for p in &params {
                out_grads.push(require_grad(p, "clipped_grad")?);
            }
            Ok(json!({
                "total_norm": canon_f32(total as f32),
                "grads": out_grads,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown optim_groups_muon_ops fn '{other}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 2.7 amp_compile_data_ops
// ---------------------------------------------------------------------------

pub(super) fn eval_amp_compile_data_ops(
    payload: &Value,
    device: Device,
) -> FireResult<(Value, f64)> {
    let name = req_str(payload, "fn")?;

    match name {
        "grad_scaler_step" => {
            let p =
                make_tensor(req_field(payload, "param")?, device, false)?.with_requires_grad(true);
            let g = make_tensor(req_field(payload, "grad")?, device, false)?;
            let lr = opt_f32(payload, "lr", 0.1)?;
            let init_scale = opt_f64(payload, "init_scale", 65536.0)?;
            let growth_factor = opt_f64(payload, "growth_factor", 2.0)?;
            let backoff_factor = opt_f64(payload, "backoff_factor", 0.5)?;
            let growth_interval = opt_i64(payload, "growth_interval", 2)?;
            let inject_inf = match payload.get("inject_inf_step") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("inject_inf_step must be an integer".into())
                })?),
            };
            let steps = opt_i64(payload, "steps", 1)?;
            if steps < 1 || growth_interval < 1 {
                return Err(FireError::InvalidArgument(
                    "steps and growth_interval must be >= 1".into(),
                ));
            }
            let mut opt = Sgd::new(vec![p.clone()], lr, 0.0, 0.0);
            let mut scaler = GradScaler::new(GradScalerConfig {
                init_scale,
                growth_factor,
                backoff_factor,
                growth_interval: growth_interval as usize,
                enabled: true,
            })?;
            let mut skipped = 0usize;
            for step_idx in 0..steps {
                opt.zero_grad();
                let loss = p.mul(&g)?.sum_dims(&[], false)?;
                scaler.scale(&loss)?.backward()?;
                if inject_inf == Some(step_idx) {
                    p.set_grad(Some(Tensor::full(g.dims(), f32::INFINITY, device)?));
                }
                let stepped = scaler.step_with(std::slice::from_ref(&p), || opt.step())?;
                scaler.update();
                if !stepped {
                    skipped += 1;
                }
            }
            Ok((
                json!({
                    "scale": canon_f32(scaler.get_scale() as f32),
                    "skipped_steps": skipped,
                    "param": canon_tensor(&p)?,
                }),
                0.0,
            ))
        }
        "compiled_joint_bwd" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
            let b1 = make_tensor(req_field(payload, "b1")?, device, false)?;
            let w2 = make_tensor(req_field(payload, "w2")?, device, false)?;
            let targets = make_tensor(req_field(payload, "targets")?, device, true)?;

            let compile_start = Instant::now();
            let ir = trace_fn(&[&x, &w1, &b1, &w2, &targets], |ins| {
                let h = ins[0].matmul(&ins[1].t()?)?.add(&ins[2])?.silu()?;
                let logits = h.matmul(&ins[3].t()?)?;
                let loss = logits.cross_entropy(&ins[4])?;
                Ok(vec![loss])
            })?;
            let compiled = compile_training_graph(ir, vec![0, 1, 2, 3])?;
            let compile_ms = compile_start.elapsed().as_secs_f64() * 1000.0;

            let (loss, grads, _report) = compiled.run_step(&[&x, &w1, &b1, &w2, &targets])?;
            let grad_at = |idx: usize, label: &str| -> FireResult<Vec<f64>> {
                let g = grads.get(idx).and_then(Option::as_ref).ok_or_else(|| {
                    FireError::BackendError(format!("Missing compiled gradient for {label}"))
                })?;
                canon_tensor(g)
            };
            Ok((
                json!({
                    "loss": canon_f32(loss.item_f32()?),
                    "grad_x": grad_at(0, "x")?,
                    "grad_w1": grad_at(1, "w1")?,
                    "grad_b1": grad_at(2, "b1")?,
                    "grad_w2": grad_at(3, "w2")?,
                }),
                compile_ms,
            ))
        }
        "token_batcher" => {
            let raw_tokens = req_field(payload, "tokens")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("tokens must be an integer array".into())
            })?;
            let mut tokens = Vec::with_capacity(raw_tokens.len());
            for item in raw_tokens {
                let n = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("tokens must be an integer array".into())
                })?;
                tokens.push(i32::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!("token {n} out of i32 range"))
                })?);
            }
            let bsz = opt_i64(payload, "batch_size", 1)?;
            let seq = opt_i64(payload, "seq_len", 1)?;
            let drop_last = opt_bool(payload, "drop_last", true)?;
            if bsz < 1 || seq < 1 {
                return Err(FireError::InvalidArgument(
                    "batch_size and seq_len must be >= 1".into(),
                ));
            }
            let mut loader = TokenBatchLoader::from_tokens(
                tokens,
                bsz as usize,
                seq as usize,
                drop_last,
                false,
                0,
                device,
            )?;
            let batches = loader.collect_all_batches()?;
            let mut inputs_out = Vec::with_capacity(batches.len());
            let mut targets_out = Vec::with_capacity(batches.len());
            for (bx, by) in batches {
                inputs_out.push(bx.to_i32_vec()?);
                targets_out.push(by.to_i32_vec()?);
            }
            Ok((
                json!({
                    "num_batches": inputs_out.len(),
                    "inputs": inputs_out,
                    "targets": targets_out,
                }),
                0.0,
            ))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown amp_compile_data_ops fn '{other}'"
        ))),
    }
}
