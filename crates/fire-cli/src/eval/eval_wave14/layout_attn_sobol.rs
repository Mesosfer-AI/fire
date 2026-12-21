//! Wave 14 FlexAttention, Sobol, memory format, storage mutation, and copy handlers.

use fire_tensor::ops::flex_attn::{create_block_mask, flex_attention, FlexScoreMod, SobolEngine};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, MemoryFormat, Shape};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, req_field, req_isize};
use super::{
    canon_tensor, check_nonneg_ints, make_w14_tensor, opt_i64, opt_str, parse_i64_list, req_i64,
    require_grad, resolve_dtype, validate_dim, want_grads, weighted_loss,
};

fn opt_some_f64(obj: &Value, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

fn check_storage_bounds(
    storage_numel: usize,
    size: &[usize],
    stride: &[usize],
    offset: isize,
) -> FireResult<usize> {
    if size.len() != stride.len() {
        return Err(FireError::InvalidArgument(format!(
            "size len {} != stride len {}",
            size.len(),
            stride.len()
        )));
    }
    if offset < 0 {
        return Err(FireError::InvalidArgument(
            "storage_offset must be non-negative".into(),
        ));
    }
    let off = offset as usize;
    if size.contains(&0) {
        if off > storage_numel {
            return Err(FireError::OutOfBounds(format!(
                "storage_offset {off} > storage_numel {storage_numel}"
            )));
        }
        return Ok(off);
    }
    let mut max_idx = off;
    for (&s, &st) in size.iter().zip(stride.iter()) {
        let span = s
            .saturating_sub(1)
            .checked_mul(st)
            .ok_or_else(|| FireError::OutOfBounds("strided index overflow".into()))?;
        max_idx = max_idx
            .checked_add(span)
            .ok_or_else(|| FireError::OutOfBounds("strided index overflow".into()))?;
    }
    if max_idx >= storage_numel {
        return Err(FireError::OutOfBounds(format!(
            "strided access max index {max_idx} >= storage_numel {storage_numel}"
        )));
    }
    Ok(off)
}

/// 1. `w14_flex_attention`
pub(super) fn eval_w14_flex_attention(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_grads(payload)?;
    let mut q = make_w14_tensor(req_field(payload, "q")?, device)?;
    let mut k = make_w14_tensor(req_field(payload, "k")?, device)?;
    let mut v = make_w14_tensor(req_field(payload, "v")?, device)?;
    let mut bias = match payload.get("bias") {
        Some(bv) if !bv.is_null() => Some(make_w14_tensor(bv, device)?),
        _ => None,
    };

    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(FireError::ShapeMismatch(
            "flex_attention expects 4D q, k, v tensors [B, H, T, D]".into(),
        ));
    }
    let (b_sz, hq, tq, d_k) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (kb, hkv, tk, kd) = (k.dims()[0], k.dims()[1], k.dims()[2], k.dims()[3]);
    let (vb, vhkv, vtk) = (v.dims()[0], v.dims()[1], v.dims()[2]);
    if kb != b_sz || vb != b_sz || hkv != vhkv || tk != vtk || kd != d_k {
        return Err(FireError::ShapeMismatch(format!(
            "Incompatible flex_attention shapes q={}, k={}, v={}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if hkv == 0 || !hq.is_multiple_of(hkv) {
        return Err(FireError::ShapeMismatch(format!(
            "Hq={hq} must be divisible by Hkv={hkv}"
        )));
    }
    if let Some(Value::Bool(false)) = payload.get("enable_gqa") {
        if hq != hkv {
            return Err(FireError::InvalidArgument(format!(
                "Hq={hq} != Hkv={hkv} requires enable_gqa=True"
            )));
        }
    }
    let enable_gqa = hq != hkv;

    let score_mod_name = opt_str(payload, "score_mod", "noop")?;
    let mask_mod_name = opt_str(payload, "mask_mod", "none")?;
    if !matches!(
        score_mod_name,
        "noop"
            | "causal"
            | "sliding_window"
            | "alibi"
            | "softcap"
            | "softcap_causal"
            | "document_mask"
            | "bias_tensor"
    ) {
        return Err(FireError::InvalidArgument(format!(
            "Unknown flex_attention score_mod '{score_mod_name}'"
        )));
    }
    if !matches!(
        mask_mod_name,
        "none" | "causal" | "sliding_window" | "document_mask" | "strict_lower" | "block_sparse"
    ) {
        return Err(FireError::InvalidArgument(format!(
            "Unknown flex_attention mask_mod '{mask_mod_name}'"
        )));
    }

    let scale_opt = opt_some_f64(payload, "scale")?;
    let scale_val = match scale_opt {
        Some(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "scale must be finite and > 0, got {s}"
                )));
            }
            Some(s as f32)
        }
        None => None,
    };

    let softcap_val = if matches!(score_mod_name, "softcap" | "softcap_causal") {
        let cap = opt_f64(payload, "softcap", 5.0)?;
        if !cap.is_finite() || cap <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "softcap must be finite and > 0, got {cap}"
            )));
        }
        Some(cap as f32)
    } else {
        None
    };

    let window_size = if score_mod_name == "sliding_window" || mask_mod_name == "sliding_window" {
        let ws = opt_i64(payload, "window_size", 2)?;
        if ws <= 0 {
            return Err(FireError::InvalidArgument(format!(
                "window_size must be > 0, got {ws}"
            )));
        }
        Some(ws as usize)
    } else {
        None
    };

    let alibi_slopes = if score_mod_name == "alibi" {
        match payload.get("alibi_slopes") {
            Some(v) if !v.is_null() => {
                let arr = v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch(format!("alibi_slopes must have length Hq={hq}"))
                })?;
                if arr.len() != hq {
                    return Err(FireError::ShapeMismatch(format!(
                        "alibi_slopes must have length Hq={hq}"
                    )));
                }
                let mut vals = Vec::with_capacity(hq);
                for item in arr {
                    vals.push(item.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("alibi_slopes must contain numbers".into())
                    })? as f32);
                }
                Some(Tensor::from_f32(&vals, &[hq], device)?)
            }
            _ => None,
        }
    } else {
        None
    };

    let causal_doc = opt_bool(payload, "causal_doc", false)?;
    let doc_ids_rows: Option<Vec<Vec<i64>>> =
        if score_mod_name == "document_mask" || mask_mod_name == "document_mask" {
            let arr = payload
                .get("doc_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    FireError::InvalidArgument("document_mask requires non-empty doc_ids".into())
                })?;
            if arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "document_mask requires non-empty doc_ids".into(),
                ));
            }
            let rows: Vec<Vec<i64>> = if arr[0].is_array() {
                let mut r = Vec::with_capacity(arr.len());
                for row_v in arr {
                    r.push(parse_i64_list(row_v, "doc_ids")?);
                }
                r
            } else {
                let single = parse_i64_list(
                    payload
                        .get("doc_ids")
                        .ok_or_else(|| FireError::InvalidArgument("missing doc_ids".into()))?,
                    "doc_ids",
                )?;
                vec![single; b_sz]
            };
            if rows.len() != b_sz || rows.iter().any(|r| r.len() != tq) || tq != tk {
                return Err(FireError::ShapeMismatch(format!(
                    "doc_ids shape must match [B={b_sz}, T={tq}] with Tq==Tk"
                )));
            }
            Some(rows)
        } else {
            None
        };

    if score_mod_name == "bias_tensor" {
        let Some(ref b_t) = bias else {
            return Err(FireError::InvalidArgument(
                "bias_tensor score_mod requires 'bias' tensor".into(),
            ));
        };
        let target = Shape::new(&[b_sz, hq, tq, tk]);
        let bc = Shape::broadcast(b_t.shape(), &target)?;
        if bc != target {
            return Err(FireError::ShapeMismatch(format!(
                "bias shape {} not broadcastable to {target}",
                b_t.shape()
            )));
        }
    }

    let block_size_i = opt_i64(payload, "block_size", 2)?;
    if block_size_i <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "block_size must be > 0, got {block_size_i}"
        )));
    }
    let block_size = block_size_i as usize;

    let eff_mask = if mask_mod_name != "none" {
        mask_mod_name
    } else {
        match score_mod_name {
            "causal" | "softcap_causal" => "causal",
            "sliding_window" => "sliding_window",
            "document_mask" => "document_mask",
            _ => "none",
        }
    };

    if bwd {
        q = q.detach().clone_tensor()?.with_requires_grad(true);
        k = k.detach().clone_tensor()?.with_requires_grad(true);
        v = v.detach().clone_tensor()?.with_requires_grad(true);
        if let Some(b_t) = bias.take() {
            bias = Some(b_t.detach().clone_tensor()?.with_requires_grad(true));
        }
    }

    let block_mask_opt = match eff_mask {
        "none" => None,
        "causal" => Some(create_block_mask(
            |_b, _h, qi, kj| qi >= kj,
            1,
            1,
            tq,
            tk,
            (block_size, block_size),
            device,
        )?),
        "sliding_window" => {
            let ws = window_size.unwrap_or(2);
            Some(create_block_mask(
                |_b, _h, qi, kj| qi >= kj && (qi - kj) < ws,
                1,
                1,
                tq,
                tk,
                (block_size, block_size),
                device,
            )?)
        }
        "document_mask" => {
            let rows = doc_ids_rows
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing doc_ids".into()))?;
            Some(create_block_mask(
                |bi, _h, qi, kj| {
                    let same_doc = rows[bi][qi] == rows[bi][kj];
                    if causal_doc {
                        same_doc && qi >= kj
                    } else {
                        same_doc
                    }
                },
                b_sz,
                1,
                tq,
                tk,
                (block_size, block_size),
                device,
            )?)
        }
        "strict_lower" => Some(create_block_mask(
            |_b, _h, qi, kj| qi > kj,
            1,
            1,
            tq,
            tk,
            (block_size, block_size),
            device,
        )?),
        "block_sparse" => Some(create_block_mask(
            |_b, _h, qi, kj| (qi / block_size) == (kj / block_size),
            1,
            1,
            tq,
            tk,
            (block_size, block_size),
            device,
        )?),
        _ => None,
    };

    let score_mod = match score_mod_name {
        "softcap" | "softcap_causal" => FlexScoreMod::Softcap {
            cap: softcap_val.unwrap_or(5.0),
        },
        "alibi" => FlexScoreMod::Alibi {
            slopes: alibi_slopes,
        },
        "bias_tensor" => FlexScoreMod::BiasTensor {
            bias: bias
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument("missing bias".into()))?
                .clone(),
        },
        _ => FlexScoreMod::Noop,
    };

    let out = flex_attention(
        &q,
        &k,
        &v,
        Some(&score_mod),
        block_mask_opt.as_ref(),
        scale_val,
        enable_gqa,
    )?;

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));

    if opt_bool(payload, "report_block_stats", false)? {
        if let Some(ref bm) = block_mask_opt {
            // Match PyTorch `BlockMask.kv_num_blocks.sum()`: count partial blocks (blocks with
            // at least one active cell and at least one masked/out-of-bounds cell inside the
            // `block_size x block_size` tile; fully-active blocks go to `full_kv_num_blocks`).
            let dense_mask = bm.to_dense()?.to_bool_vec()?;
            let bm_dims = bm.block_mask().dims();
            let (bm_b, bm_h, q_blocks, kv_blocks) =
                (bm_dims[0], bm_dims[1], bm_dims[2], bm_dims[3]);
            let mut partial_blocks = 0usize;
            for bi in 0..bm_b {
                for hi in 0..bm_h {
                    let bh_off = (bi * bm_h + hi) * tq * tk;
                    for qb in 0..q_blocks {
                        let q0 = qb * block_size;
                        for kvb in 0..kv_blocks {
                            let k0 = kvb * block_size;
                            let mut any_true = false;
                            let mut all_true = true;
                            for dq in 0..block_size {
                                let qi = q0 + dq;
                                for dk in 0..block_size {
                                    let kj = k0 + dk;
                                    let active =
                                        qi < tq && kj < tk && dense_mask[bh_off + qi * tk + kj];
                                    any_true |= active;
                                    all_true &= active;
                                }
                            }
                            if any_true && !all_true {
                                partial_blocks += 1;
                            }
                        }
                    }
                }
            }
            let total = bm.block_mask().numel();
            res.insert("num_active_blocks".into(), json!(partial_blocks));
            res.insert("total_blocks".into(), json!(total));
        }
    }

    if bwd {
        let loss = weighted_loss(&out)?;
        loss.backward()?;
        res.insert("dq".into(), json!(canon_tensor(&require_grad(&q, "q")?)?));
        res.insert("dk".into(), json!(canon_tensor(&require_grad(&k, "k")?)?));
        res.insert("dv".into(), json!(canon_tensor(&require_grad(&v, "v")?)?));
        if let Some(ref b_t) = bias {
            if let Some(gb) = b_t.grad() {
                res.insert("dbias".into(), json!(canon_tensor(&gb)?));
            }
        }
    }

    Ok(Value::Object(res))
}

/// 2. `w14_sobol`
pub(super) fn eval_w14_sobol(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "draw")?;
    let dim_i = req_i64(payload, "dimension")?;
    if !(1..=21201).contains(&dim_i) {
        return Err(FireError::InvalidArgument(format!(
            "SobolEngine dimension must be in [1, 21201], got {dim_i}"
        )));
    }
    let dim = dim_i as usize;
    let dt_val = payload
        .get("dtype")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| Value::String("float32".into()));
    let dt = resolve_dtype(Some(&dt_val))?;
    if !matches!(dt, DType::F32 | DType::F64) {
        return Err(FireError::DTypeMismatch(format!(
            "SobolEngine supports float32/float64, got {dt}"
        )));
    }

    let mut eng = SobolEngine::new(dim, false, None)?;
    match fn_name {
        "draw" => {
            let n = req_i64(payload, "n")?;
            if n < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "SobolEngine draw n must be >= 0, got {n}"
                )));
            }
            let out = eng.draw(n as usize, dt, device)?;
            Ok(json!({
                "shape": out.dims(),
                "num_generated": eng.num_generated(),
                "values": canon_tensor(&out)?,
            }))
        }
        "draw_base2" => {
            let m = req_i64(payload, "m")?;
            if !(0..=16).contains(&m) {
                return Err(FireError::InvalidArgument(format!(
                    "SobolEngine draw_base2 m must be in [0, 16], got {m}"
                )));
            }
            let pre = opt_i64(payload, "pre_draw", 0)?;
            if pre > 0 {
                let _ = eng.draw(pre as usize, dt, device)?;
            }
            let out = eng.draw_base2(m as usize, dt, device)?;
            Ok(json!({
                "shape": out.dims(),
                "num_generated": eng.num_generated(),
                "values": canon_tensor(&out)?,
            }))
        }
        "fast_forward_draw" => {
            let ff = req_i64(payload, "fast_forward")?;
            let n = req_i64(payload, "n")?;
            if ff < 0 || n < 0 {
                return Err(FireError::InvalidArgument(
                    "fast_forward and n must be >= 0".into(),
                ));
            }
            eng.fast_forward(ff as usize)?;
            let out = eng.draw(n as usize, dt, device)?;
            Ok(json!({
                "shape": out.dims(),
                "num_generated": eng.num_generated(),
                "values": canon_tensor(&out)?,
            }))
        }
        "reset_draw" => {
            let pre = opt_i64(payload, "pre_draw", 4)?;
            let n = req_i64(payload, "n")?;
            if pre < 0 || n < 0 {
                return Err(FireError::InvalidArgument(
                    "pre_draw and n must be >= 0".into(),
                ));
            }
            let _ = eng.draw(pre as usize, dt, device)?;
            eng.reset();
            let out = eng.draw(n as usize, dt, device)?;
            let fresh = SobolEngine::new(dim, false, None)?.draw(n as usize, dt, device)?;
            let matches_fresh = out.to_f64_vec()? == fresh.to_f64_vec()?;
            Ok(json!({
                "shape": out.dims(),
                "num_generated": eng.num_generated(),
                "matches_fresh": matches_fresh,
                "values": canon_tensor(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_sobol fn '{other}'"
        ))),
    }
}

fn parse_w14_memory_format(name: &str) -> FireResult<MemoryFormat> {
    match name {
        "contiguous_format" => Ok(MemoryFormat::Contiguous),
        "channels_last" => Ok(MemoryFormat::ChannelsLast),
        "channels_last_3d" => Ok(MemoryFormat::ChannelsLast3d),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown memory_format '{other}'"
        ))),
    }
}

/// 3. `w14_memory_format`
pub(super) fn eval_w14_memory_format(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "to_format")?;
    let fmt_name = opt_str(payload, "format", "contiguous_format")?;
    let fmt = parse_w14_memory_format(fmt_name)?;
    let x = make_w14_tensor(req_field(payload, "x")?, device)?;

    if fmt == MemoryFormat::ChannelsLast && x.rank() != 4 {
        return Err(FireError::InvalidArgument(format!(
            "channels_last requires 4D tensor, got {}D",
            x.rank()
        )));
    }
    if fmt == MemoryFormat::ChannelsLast3d && x.rank() != 5 {
        return Err(FireError::InvalidArgument(format!(
            "channels_last_3d requires 5D tensor, got {}D",
            x.rank()
        )));
    }

    match fn_name {
        "to_format" => {
            let y = x.to_memory_format(fmt)?;
            let is_cl: Value = if y.rank() == 4 {
                Value::Bool(y.is_contiguous_format(MemoryFormat::ChannelsLast))
            } else {
                Value::Null
            };
            let is_cl3d: Value = if y.rank() == 5 {
                Value::Bool(y.is_contiguous_format(MemoryFormat::ChannelsLast3d))
            } else {
                Value::Null
            };
            Ok(json!({
                "shape": y.dims(),
                "strides": y.strides().as_slice(),
                "is_contiguous_default": y.is_contiguous_format(MemoryFormat::Contiguous),
                "is_contiguous_channels_last": is_cl,
                "is_contiguous_channels_last_3d": is_cl3d,
                "values": canon_tensor(&y)?,
            }))
        }
        "is_contiguous_check" => {
            let src_name = opt_str(payload, "src_format", fmt_name)?;
            let src_fmt = parse_w14_memory_format(src_name)?;
            if src_fmt == MemoryFormat::ChannelsLast && x.rank() != 4 {
                return Err(FireError::InvalidArgument(
                    "channels_last requires 4D tensor".into(),
                ));
            }
            if src_fmt == MemoryFormat::ChannelsLast3d && x.rank() != 5 {
                return Err(FireError::InvalidArgument(
                    "channels_last_3d requires 5D tensor".into(),
                ));
            }
            let y = x.to_memory_format(src_fmt)?;
            Ok(json!({
                "shape": y.dims(),
                "strides": y.strides().as_slice(),
                "is_contiguous_target": y.is_contiguous_format(fmt),
                "is_contiguous_default": y.is_contiguous_format(MemoryFormat::Contiguous),
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_memory_format fn '{other}'"
        ))),
    }
}

/// 4. `w14_storage_mut`
pub(super) fn eval_w14_storage_mut(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "empty_strided" => {
            let shape = check_nonneg_ints(payload.get("shape"), "shape")?;
            let strides = check_nonneg_ints(payload.get("strides"), "strides")?;
            if shape.len() != strides.len() {
                return Err(FireError::InvalidArgument(
                    "empty_strided shape and strides length mismatch".into(),
                ));
            }
            let t = Tensor::empty_strided(&shape, &strides, DType::F32, device)?;
            let fill = make_w14_tensor(req_field(payload, "fill")?, device)?;
            if fill.dims() != shape.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "fill shape {:?} != {shape:?}",
                    fill.dims()
                )));
            }
            t.copy_(&fill)?;
            Ok(json!({
                "shape": t.dims(),
                "strides": t.strides().as_slice(),
                "is_contiguous": t.is_contiguous(),
                "values": canon_tensor(&t)?,
            }))
        }
        "empty_permuted" => {
            let shape = check_nonneg_ints(payload.get("shape"), "shape")?;
            let layout = check_nonneg_ints(payload.get("physical_layout"), "physical_layout")?;
            let mut sorted = layout.clone();
            sorted.sort_unstable();
            let expected: Vec<usize> = (0..shape.len()).collect();
            if sorted != expected {
                return Err(FireError::InvalidArgument(format!(
                    "physical_layout must be a permutation of 0..{}, got {layout:?}",
                    shape.len()
                )));
            }
            let t = Tensor::empty_permuted(&shape, &layout, DType::F32, device)?;
            let fill = make_w14_tensor(req_field(payload, "fill")?, device)?;
            if fill.dims() != shape.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "fill shape {:?} != {shape:?}",
                    fill.dims()
                )));
            }
            t.copy_(&fill)?;
            Ok(json!({
                "shape": t.dims(),
                "strides": t.strides().as_slice(),
                "is_contiguous": t.is_contiguous(),
                "values": canon_tensor(&t)?,
            }))
        }
        "as_strided_" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let stride = check_nonneg_ints(payload.get("stride"), "stride")?;
            let offset = opt_isize(payload, "storage_offset", 0)?;
            let off = check_storage_bounds(x.storage_numel(), &size, &stride, offset)?;
            x.as_strided_(&size, &stride, Some(off))?;
            Ok(json!({
                "shape": x.dims(),
                "strides": x.strides().as_slice(),
                "storage_offset": x.storage_offset(),
                "values": canon_tensor(&x)?,
            }))
        }
        "as_strided_scatter" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let mut src = make_w14_tensor(req_field(payload, "src")?, device)?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let stride = check_nonneg_ints(payload.get("stride"), "stride")?;
            let offset = opt_isize(payload, "storage_offset", 0)?;
            if src.dims() != size.as_slice() {
                return Err(FireError::ShapeMismatch(format!(
                    "src shape {:?} != size {size:?}",
                    src.dims()
                )));
            }
            let off = check_storage_bounds(x.storage_numel(), &size, &stride, offset)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
                src = src.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.as_strided_scatter(&src, &size, &stride, Some(off))?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
                res.insert(
                    "grad_src".into(),
                    json!(canon_tensor(&require_grad(&src, "src")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "resize_" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let old_numel = x.numel();
            let new_shape = check_nonneg_ints(payload.get("new_shape"), "new_shape")?;
            x.resize_(&new_shape, None)?;
            let new_numel = x.numel();
            let prefix_len = old_numel.min(new_numel);
            let prefix = x.reshape(&[new_numel])?.narrow(0, 0, prefix_len)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(x.dims()));
            res.insert("old_numel".into(), json!(old_numel));
            res.insert("numel".into(), json!(new_numel));
            res.insert("preserved_prefix".into(), json!(canon_tensor(&prefix)?));
            if new_numel <= old_numel {
                res.insert("values".into(), json!(canon_tensor(&x)?));
            }
            Ok(Value::Object(res))
        }
        "set_" => {
            let src = make_w14_tensor(req_field(payload, "src")?, device)?.contiguous()?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let stride = check_nonneg_ints(payload.get("stride"), "stride")?;
            let offset = opt_isize(payload, "storage_offset", 0)?;
            let off = check_storage_bounds(src.storage_numel(), &size, &stride, offset)?;
            let mut dst = Tensor::zeros(&[0], src.dtype(), device)?;
            dst.set_storage_(&src, off, &size, Some(&stride))?;
            Ok(json!({
                "shape": dst.dims(),
                "strides": dst.strides().as_slice(),
                "storage_offset": dst.storage_offset(),
                "values": canon_tensor(&dst)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_storage_mut fn '{other}'"
        ))),
    }
}

/// 12. `w14_copy_ops`
pub(super) fn eval_w14_copy_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;
    let x_orig = make_w14_tensor(req_field(payload, "x")?, device)?;
    let x_snap = x_orig.to_f64_vec()?;
    let x = x_orig.detach().clone_tensor()?.with_requires_grad(bwd);
    let x_ptr = x.untyped_storage_info().data_ptr;

    if fn_name == "unbind_copy" {
        let dim = validate_dim(opt_isize(payload, "dim", 0)?, x.rank())? as isize;
        let parts = x.unbind(dim)?;
        let mut copies = Vec::with_capacity(parts.len());
        for p in parts {
            copies.push(p.clone_tensor()?);
        }
        let indep = copies
            .iter()
            .all(|o| o.untyped_storage_info().data_ptr != x_ptr);
        let mut outs = Vec::with_capacity(copies.len());
        for o in &copies {
            outs.push(json!({ "shape": o.dims(), "values": canon_tensor(o)? }));
        }
        return Ok(json!({
            "outputs": outs,
            "independent_copy": indep,
        }));
    }

    if fn_name == "split_copy" {
        let dim = validate_dim(opt_isize(payload, "dim", 0)?, x.rank())? as isize;
        let sp = req_field(payload, "split_size")?;
        let parts = if let Some(arr) = sp.as_array() {
            let mut sizes = Vec::with_capacity(arr.len());
            for item in arr {
                let n = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("split_size elements must be integers".into())
                })?;
                if n < 0 {
                    return Err(FireError::InvalidArgument(
                        "split_size elements must be non-negative".into(),
                    ));
                }
                sizes.push(n as usize);
            }
            x.split_with_sizes(&sizes, dim)
                .map_err(|e| FireError::InvalidArgument(e.to_string()))?
        } else {
            let sz = sp.as_i64().ok_or_else(|| {
                FireError::InvalidArgument("split_size must be an integer or list".into())
            })?;
            if sz <= 0 {
                return Err(FireError::InvalidArgument(
                    "split_size must be positive".into(),
                ));
            }
            x.split(sz as usize, dim)
                .map_err(|e| FireError::InvalidArgument(e.to_string()))?
        };
        let mut copies = Vec::with_capacity(parts.len());
        for p in parts {
            copies.push(p.clone_tensor()?);
        }
        let indep = copies
            .iter()
            .all(|o| o.untyped_storage_info().data_ptr != x_ptr);
        let mut outs = Vec::with_capacity(copies.len());
        for o in &copies {
            outs.push(json!({ "shape": o.dims(), "values": canon_tensor(o)? }));
        }
        return Ok(json!({
            "outputs": outs,
            "independent_copy": indep,
        }));
    }

    let out = match fn_name {
        "view_copy" => {
            let shape_i64 = parse_i64_list(req_field(payload, "shape")?, "shape")?;
            let shape_signed: Vec<isize> = shape_i64.into_iter().map(|d| d as isize).collect();
            x.reshape_signed(&shape_signed)
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?
                .clone_tensor()?
        }
        "permute_copy" => {
            let raw_dims = parse_i64_list(req_field(payload, "dims")?, "dims")?;
            if raw_dims.len() != x.rank() {
                return Err(FireError::InvalidArgument(format!(
                    "permute_copy dims len {} != ndim {}",
                    raw_dims.len(),
                    x.rank()
                )));
            }
            let mut resolved = Vec::with_capacity(raw_dims.len());
            for d in raw_dims {
                resolved.push(validate_dim(d as isize, x.rank())?);
            }
            x.permute(&resolved)?.clone_tensor()?
        }
        "transpose_copy" => {
            let d0 = validate_dim(req_isize(payload, "dim0")?, x.rank())? as isize;
            let d1 = validate_dim(req_isize(payload, "dim1")?, x.rank())? as isize;
            x.transpose(d0, d1)?.clone_tensor()?
        }
        "squeeze_copy" => match payload.get("dim") {
            Some(v) if !v.is_null() => {
                let d_raw = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("squeeze_copy dim must be an integer".into())
                })?;
                let d = validate_dim(d_raw as isize, x.rank())? as isize;
                x.squeeze_dim(d)?.clone_tensor()?
            }
            _ => x.squeeze()?.clone_tensor()?,
        },
        "unsqueeze_copy" => {
            let dim = req_isize(payload, "dim")?;
            let rank = x.rank() as isize;
            if dim < -(rank + 1) || dim > rank {
                return Err(FireError::InvalidArgument(format!(
                    "unsqueeze_copy dim {dim} out of range for ndim={rank}"
                )));
            }
            x.unsqueeze(dim)?.clone_tensor()?
        }
        "slice_copy" => {
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())?;
            let start = opt_isize(payload, "start", 0)?;
            let end = opt_isize(payload, "end", x.dims()[dim] as isize)?;
            let step = opt_isize(payload, "step", 1)?;
            if step <= 0 {
                return Err(FireError::InvalidArgument(
                    "slice_copy step must be > 0".into(),
                ));
            }
            x.slice(dim as isize, Some(start), Some(end), step as usize)?
                .clone_tensor()?
        }
        "select_copy" => {
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())?;
            let idx = req_isize(payload, "index")?;
            let sz = x.dims()[dim] as isize;
            if idx < -sz || idx >= sz {
                return Err(FireError::OutOfBounds(format!(
                    "select_copy index {idx} out of range for size {sz}"
                )));
            }
            x.select(dim as isize, idx)?.clone_tensor()?
        }
        "diagonal_copy" => {
            let offset = opt_isize(payload, "offset", 0)?;
            let d1 = validate_dim(opt_isize(payload, "dim1", 0)?, x.rank())? as isize;
            let d2 = validate_dim(opt_isize(payload, "dim2", 1)?, x.rank())? as isize;
            if d1 == d2 {
                return Err(FireError::InvalidArgument(
                    "diagonal_copy dim1 and dim2 must differ".into(),
                ));
            }
            x.diagonal(offset, d1, d2)?.clone_tensor()?
        }
        "as_strided_copy" => {
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let stride = check_nonneg_ints(payload.get("stride"), "stride")?;
            let offset = opt_isize(payload, "storage_offset", 0)?;
            let off = check_storage_bounds(x.storage_numel(), &size, &stride, offset)?;
            x.as_strided(&size, &stride, Some(off))?.clone_tensor()?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown w14_copy_ops fn '{other}'"
            )));
        }
    };

    let indep = out.untyped_storage_info().data_ptr != x_ptr && x.to_f64_vec()? == x_snap;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    res.insert("independent_copy".into(), json!(indep));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor(&require_grad(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}
