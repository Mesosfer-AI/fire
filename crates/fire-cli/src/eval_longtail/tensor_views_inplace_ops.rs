//! Tensor math, view construction, view mutator, and in-place parity handlers
//! (`lt_kron`, `lt_ger`, `lt_msort`, `lt_renorm`, `lt_hardshrink`, `lt_matrix_sqrth`,
//! `lt_tensor_views`, `lt_view_mutators`, `lt_inplace_ext`).

use fire_tensor::ops::linalg_full::kron;
use fire_tensor::{ger, hardshrink, matrix_sqrth, msort, renorm, Tensor};
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::{
    canon_complex_parts, canon_dtype_name, canon_tensor_f64, complex_weighted_loss,
    make_i32_tensor, make_lt_tensor, opt_bool, opt_f64, opt_isize, opt_some_f64, opt_some_isize,
    opt_str, parse_shape, req_f64, req_field, req_i64, req_isize, req_str, require_grad_tensor,
    serialize_values, validate_dim_signed, want_backward, weighted_loss,
};

pub(super) fn eval_lt_kron(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let mut b = make_lt_tensor(req_field(payload, "b")?, device)?;
    if bwd {
        if !(a.dtype().is_floating_point() || a.dtype().is_complex()) {
            return Err(FireError::DTypeMismatch(
                "lt_kron backward requires float or complex tensors".into(),
            ));
        }
        a = a.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = kron(&a, &b)?;
    let canon_dt = canon_dtype_name(out.dtype());
    if out.dtype().is_complex() {
        let (re, im) = canon_complex_parts(&out)?;
        let mut res = Map::new();
        res.insert("shape".into(), json!(out.dims()));
        res.insert("dtype".into(), json!(canon_dt));
        res.insert("real".into(), json!(re));
        res.insert("imag".into(), json!(im));
        if bwd {
            complex_weighted_loss(&out)?.backward()?;
            let (gar, gai) = canon_complex_parts(&require_grad_tensor(&a, "a")?)?;
            let (gbr, gbi) = canon_complex_parts(&require_grad_tensor(&b, "b")?)?;
            res.insert("grad_a_real".into(), json!(gar));
            res.insert("grad_a_imag".into(), json!(gai));
            res.insert("grad_b_real".into(), json!(gbr));
            res.insert("grad_b_imag".into(), json!(gbi));
        }
        return Ok(Value::Object(res));
    }
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("dtype".into(), json!(canon_dt));
    res.insert("values".into(), json!(serialize_values(&out)?));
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
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_ger(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let mut b = make_lt_tensor(req_field(payload, "b")?, device)?;
    if a.rank() != 1 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "ger expects 1D tensors, got shapes {:?} and {:?}",
            a.dims(),
            b.dims()
        )));
    }
    if bwd {
        a = a.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = ger(&a, &b)?;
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
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_msort(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = msort(&x)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_renorm(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let inplace = opt_bool(payload, "inplace", false)?;
    let p = req_f64(payload, "p")?;
    let maxnorm = req_f64(payload, "maxnorm")?;
    if !p.is_finite() || p <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm requires p > 0, got {p}"
        )));
    }
    if !maxnorm.is_finite() || maxnorm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "renorm requires maxnorm >= 0, got {maxnorm}"
        )));
    }
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())? as isize;
    if inplace {
        let t = x.detach().clone_tensor()?;
        let v0 = t.storage_version();
        t.renorm_(p, d, maxnorm)?;
        return Ok(json!({
            "shape": t.dims(),
            "values": canon_tensor_f64(&t)?,
            "version_bumped": t.storage_version() > v0,
        }));
    }
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = renorm(&x, p, d, maxnorm)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_hardshrink(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let lambd = opt_f64(payload, "lambd", 0.5)?;
    if lambd.is_nan() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "hardshrink requires lambd >= 0, got {lambd}"
        )));
    }
    let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = hardshrink(&x, lambd)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_matrix_sqrth(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_backward(payload)?;
    let mut a = make_lt_tensor(req_field(payload, "a")?, device)?;
    let rank = a.rank();
    if rank < 2 || a.dims()[rank - 2] != a.dims()[rank - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "matrix_sqrth requires square matrices [..., N, N], got {:?}",
            a.dims()
        )));
    }
    if bwd {
        a = a.detach().clone_tensor()?.with_requires_grad(true);
    }
    let out = matrix_sqrth(&a)?;
    let canon_dt = canon_dtype_name(out.dtype());
    if out.dtype().is_complex() {
        let (re, im) = canon_complex_parts(&out)?;
        let mut res = Map::new();
        res.insert("shape".into(), json!(out.dims()));
        res.insert("dtype".into(), json!(canon_dt));
        res.insert("real".into(), json!(re));
        res.insert("imag".into(), json!(im));
        if bwd {
            complex_weighted_loss(&out)?.backward()?;
            let (gar, gai) = canon_complex_parts(&require_grad_tensor(&a, "a")?)?;
            res.insert("grad_a_real".into(), json!(gar));
            res.insert("grad_a_imag".into(), json!(gai));
        }
        return Ok(Value::Object(res));
    }
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("dtype".into(), json!(canon_dt));
    res.insert("values".into(), json!(canon_tensor_f64(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_a".into(),
            json!(canon_tensor_f64(&require_grad_tensor(&a, "a")?)?),
        );
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_lt_tensor_views(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "unfold" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            if x.rank() == 0 {
                return Err(FireError::InvalidArgument(
                    "unfold cannot be applied to 0-D tensor".into(),
                ));
            }
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let size_i = req_i64(payload, "size")?;
            let step_i = req_i64(payload, "step")?;
            if size_i <= 0 || step_i <= 0 || (size_i as usize) > x.dims()[d] {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid unfold size={size_i}, step={step_i} for dim size {}",
                    x.dims()[d]
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.unfold(d as isize, size_i as usize, step_i as usize)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("strides".into(), json!(out.strides().as_slice()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "unflatten" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let raw_arr = req_field(payload, "sizes")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("unflatten sizes must be a list of ints".into())
            })?;
            if raw_arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "unflatten sizes must be non-empty".into(),
                ));
            }
            let mut sizes = Vec::with_capacity(raw_arr.len());
            let mut neg_ones = 0usize;
            let mut known: usize = 1;
            for v in raw_arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("unflatten sizes must contain ints".into())
                })?;
                if n < -1 {
                    return Err(FireError::InvalidArgument(format!(
                        "Invalid unflatten size {n}"
                    )));
                }
                if n == -1 {
                    neg_ones += 1;
                } else {
                    known = known.checked_mul(n as usize).ok_or_else(|| {
                        FireError::InvalidArgument("unflatten sizes product overflow".into())
                    })?;
                }
                let s = isize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("unflatten size overflows isize".into())
                })?;
                sizes.push(s);
            }
            if neg_ones > 1 {
                return Err(FireError::InvalidArgument(
                    "unflatten sizes can contain at most one -1".into(),
                ));
            }
            let dim_size = x.dims()[d];
            if neg_ones == 1 {
                if known == 0 || !dim_size.is_multiple_of(known) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Cannot unflatten dim size {dim_size} to {sizes:?}"
                    )));
                }
            } else if known != dim_size {
                return Err(FireError::ShapeMismatch(format!(
                    "Cannot unflatten dim size {dim_size} to {sizes:?}"
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.unflatten(d as isize, &sizes)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "sum_to_size" => {
            let mut x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = x.sum_to_size(&size)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor_f64(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor_f64(&require_grad_tensor(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "split_with_sizes" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(opt_isize(payload, "dim", 0)?, x.rank())?;
            let raw_sizes = req_field(payload, "split_sizes")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("split_sizes must be list of ints".into())
                })?;
            let mut sizes = Vec::with_capacity(raw_sizes.len());
            let mut total = 0usize;
            for v in raw_sizes {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("split_sizes must contain ints".into())
                })?;
                if n < 0 {
                    return Err(FireError::InvalidArgument(
                        "split_sizes cannot contain negative values".into(),
                    ));
                }
                let sz = usize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("split_sizes value overflows usize".into())
                })?;
                total = total
                    .checked_add(sz)
                    .ok_or_else(|| FireError::InvalidArgument("split_sizes sum overflow".into()))?;
                sizes.push(sz);
            }
            if total != x.dims()[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "split_sizes sum {total} != dim size {}",
                    x.dims()[d]
                )));
            }
            let parts = x.split_with_sizes(&sizes, d as isize)?;
            let mut shapes = Vec::with_capacity(parts.len());
            let mut values_list = Vec::with_capacity(parts.len());
            for p in &parts {
                shapes.push(p.dims().to_vec());
                values_list.push(canon_tensor_f64(p)?);
            }
            Ok(json!({
                "shapes": shapes,
                "values_list": values_list,
            }))
        }
        "narrow_copy" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let start = req_i64(payload, "start")?;
            let length = req_i64(payload, "length")?;
            if start < 0
                || length < 0
                || (start as usize)
                    .checked_add(length as usize)
                    .is_none_or(|end| end > x.dims()[d])
            {
                return Err(FireError::OutOfBounds(format!(
                    "narrow_copy range [{start}, {}) out of bounds for {}",
                    start.saturating_add(length),
                    x.dims()[d]
                )));
            }
            let out = x.narrow_copy(d as isize, start as usize, length as usize)?;
            Ok(json!({
                "shape": out.dims(),
                "is_contiguous": out.is_contiguous(),
                "values": canon_tensor_f64(&out)?,
            }))
        }
        "expand_copy" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let arr = req_field(payload, "size")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("expand_copy size must be list".into())
            })?;
            let mut sizes = Vec::with_capacity(arr.len());
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("expand_copy size must contain ints".into())
                })?;
                sizes.push(isize::try_from(n).map_err(|_| {
                    FireError::InvalidArgument("expand_copy dim overflows isize".into())
                })?);
            }
            let out = x.expand_copy(&sizes)?;
            Ok(json!({
                "shape": out.dims(),
                "is_contiguous": out.is_contiguous(),
                "values": canon_tensor_f64(&out)?,
            }))
        }
        "is_same_size" => {
            let a = make_lt_tensor(req_field(payload, "a")?, device)?;
            let b = make_lt_tensor(req_field(payload, "b")?, device)?;
            Ok(json!({ "is_same_size": a.is_same_size(&b) }))
        }
        "isreal" => {
            let x = make_lt_tensor(req_field(payload, "x")?, device)?;
            let out = x.isreal()?;
            Ok(json!({
                "shape": out.dims(),
                "bool_values": out.to_bool_vec()?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_tensor_views fn '{other}'"
        ))),
    }
}

fn apply_view_mutator(t: &mut Tensor, fn_name: &str, payload: &Value) -> FireResult<()> {
    match fn_name {
        "squeeze_" => {
            let dim = opt_some_isize(payload, "dim")?;
            if let Some(d) = dim {
                if t.rank() == 0 {
                    if !(-1..=0).contains(&d) {
                        return Err(FireError::InvalidArgument(format!(
                            "dim {d} out of range for 0-D tensor"
                        )));
                    }
                } else {
                    let _ = validate_dim_signed(d, t.rank())?;
                }
            }
            t.squeeze_(dim)
        }
        "unsqueeze_" => {
            let d = req_isize(payload, "dim")?;
            let max_ins = t.rank() as isize;
            if d < -(max_ins + 1) || d > max_ins {
                return Err(FireError::InvalidArgument(format!(
                    "Insertion dim {d} out of range for rank {}",
                    t.rank()
                )));
            }
            t.unsqueeze_(d)
        }
        "transpose_" => {
            let d0 = validate_dim_signed(req_isize(payload, "dim0")?, t.rank())? as isize;
            let d1 = validate_dim_signed(req_isize(payload, "dim1")?, t.rank())? as isize;
            t.transpose_(d0, d1)
        }
        "t_" => {
            if t.rank() > 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "t_() expects <= 2-D tensor, got {}-D",
                    t.rank()
                )));
            }
            t.t_()
        }
        "swapaxes_" => {
            let a0 = validate_dim_signed(req_isize(payload, "axis0")?, t.rank())? as isize;
            let a1 = validate_dim_signed(req_isize(payload, "axis1")?, t.rank())? as isize;
            t.swapaxes_(a0, a1)
        }
        "swapdims_" => {
            let d0 = validate_dim_signed(req_isize(payload, "dim0")?, t.rank())? as isize;
            let d1 = validate_dim_signed(req_isize(payload, "dim1")?, t.rank())? as isize;
            t.swapdims_(d0, d1)
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown view mutator '{other}'"
        ))),
    }
}

pub(super) fn eval_lt_view_mutators(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let mode = opt_str(payload, "mode", "no_grad")?;
    let x_raw = make_lt_tensor(req_field(payload, "x")?, device)?;

    match mode {
        "leaf_requires_grad" => {
            let mut leaf = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            apply_view_mutator(&mut leaf, fn_name, payload)?;
            Err(FireError::InvalidArgument(format!(
                "Expected leaf requires_grad=True error for '{fn_name}'"
            )))
        }
        "non_leaf_bwd" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            let s15 = Tensor::full_with_dtype(&[], 1.5, x.dtype(), device)?;
            let s025 = Tensor::full_with_dtype(&[], 0.25, x.dtype(), device)?;
            let mut y = x.mul(&s15)?.add(&s025)?;
            let v0 = y.storage_version();
            apply_view_mutator(&mut y, fn_name, payload)?;
            let v1 = y.storage_version();
            weighted_loss(&y)?.backward()?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": y.dims(),
                "strides": y.strides().as_slice(),
                "values": canon_tensor_f64(&y)?,
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        "no_grad" => {
            let mut t = x_raw.detach().clone_tensor()?;
            let v0 = t.storage_version();
            apply_view_mutator(&mut t, fn_name, payload)?;
            let v1 = t.storage_version();
            Ok(json!({
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": t.dims(),
                "strides": t.strides().as_slice(),
                "values": canon_tensor_f64(&t)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_view_mutators mode '{other}'"
        ))),
    }
}

// Handles all 43 in-place tail operations.
pub(super) fn eval_lt_inplace_ext(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let x = make_lt_tensor(req_field(payload, "x")?, device)?
        .detach()
        .clone_tensor()?;
    let v0 = x.storage_version();

    match fn_name {
        "tril_" | "triu_" => {
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} requires rank >= 2"
                )));
            }
            let diag = opt_isize(payload, "diagonal", 0)?;
            if fn_name == "tril_" {
                x.tril_(diag)?;
            } else {
                x.triu_(diag)?;
            }
        }
        "cumsum_" | "cumprod_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())? as isize;
            if fn_name == "cumsum_" {
                x.cumsum_(d)?;
            } else {
                x.cumprod_(d)?;
            }
        }
        "nan_to_num_" => {
            let nan_v = opt_f64(payload, "nan", 0.0)?;
            let posinf = opt_some_f64(payload, "posinf")?;
            let neginf = opt_some_f64(payload, "neginf")?;
            x.nan_to_num_(Some(nan_v), posinf, neginf)?;
        }
        "masked_scatter_" => {
            let mask = make_lt_tensor(req_field(payload, "mask")?, device)?;
            if mask.dtype() != DType::Bool {
                return Err(FireError::DTypeMismatch(
                    "masked_scatter_ requires bool mask".into(),
                ));
            }
            let source = make_lt_tensor(req_field(payload, "source")?, device)?;
            x.masked_scatter_(&mask, &source)?;
        }
        "scatter_reduce_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            let src = make_lt_tensor(req_field(payload, "src")?, device)?;
            let red = req_str(payload, "reduce")?;
            if !matches!(red, "sum" | "prod" | "mean" | "amax" | "amin") {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown scatter_reduce_ reduce='{red}'"
                )));
            }
            let inc = opt_bool(payload, "include_self", true)?;
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "scatter_reduce_ index out of bounds for size {axis_len}"
                    )));
                }
            }
            x.scatter_reduce_(d as isize, &idx, &src, red, inc)?;
        }
        "index_reduce_" => {
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            let src = make_lt_tensor(req_field(payload, "source")?, device)?;
            let red = req_str(payload, "reduce")?;
            if !matches!(red, "prod" | "mean" | "amax" | "amin") {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown index_reduce_ reduce='{red}'"
                )));
            }
            let inc = opt_bool(payload, "include_self", true)?;
            if idx.rank() != 1 {
                return Err(FireError::ShapeMismatch(
                    "index_reduce_ index must be 1D".into(),
                ));
            }
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "index_reduce_ index out of bounds for size {axis_len}"
                    )));
                }
            }
            x.index_reduce_(d as isize, &idx, &src, red, inc)?;
        }
        "bitwise_and_"
        | "bitwise_or_"
        | "bitwise_xor_"
        | "bitwise_left_shift_"
        | "bitwise_right_shift_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "bitwise_and_" => x.bitwise_and_(&y)?,
                "bitwise_or_" => x.bitwise_or_(&y)?,
                "bitwise_xor_" => x.bitwise_xor_(&y)?,
                "bitwise_left_shift_" => x.bitwise_left_shift_(&y)?,
                _ => x.bitwise_right_shift_(&y)?,
            }
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "bitwise_not_" => {
            x.bitwise_not_()?;
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "eq_" | "ne_" | "lt_" | "le_" | "gt_" | "ge_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "eq_" => x.eq_(&y)?,
                "ne_" => x.ne_(&y)?,
                "lt_" => x.lt_(&y)?,
                "le_" => x.le_(&y)?,
                "gt_" => x.gt_(&y)?,
                _ => x.ge_(&y)?,
            }
        }
        "logical_and_" | "logical_or_" | "logical_xor_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "logical_and_" => x.logical_and_(&y)?,
                "logical_or_" => x.logical_or_(&y)?,
                _ => x.logical_xor_(&y)?,
            }
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "logical_not_" => {
            x.logical_not_()?;
            return Ok(json!({
                "shape": x.dims(),
                "dtype": canon_dtype_name(x.dtype()),
                "values": serialize_values(&x)?,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "nextafter_" => {
            let orig = x.clone_tensor()?;
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            x.nextafter_(&y)?;
            let flat_new = x.to_f32_vec()?;
            let flat_old = orig.to_f32_vec()?;
            let bits: Vec<u32> = flat_new.iter().map(|v| v.to_bits()).collect();
            let delta_sign: Vec<i32> = flat_new
                .iter()
                .zip(&flat_old)
                .map(|(&n, &o)| {
                    if n > o {
                        1
                    } else if n < o {
                        -1
                    } else {
                        0
                    }
                })
                .collect();
            return Ok(json!({
                "shape": x.dims(),
                "values": canon_tensor_f64(&x)?,
                "f32_bits": bits,
                "delta_sign": delta_sign,
                "version_bumped": x.storage_version() > v0,
            }));
        }
        "atan2_" | "fmod_" | "remainder_" | "copysign_" | "hypot_" | "xlogy_" => {
            let y = make_lt_tensor(req_field(payload, "y")?, device)?;
            match fn_name {
                "atan2_" => x.atan2_(&y)?,
                "fmod_" => x.fmod_(&y)?,
                "remainder_" => x.remainder_(&y)?,
                "copysign_" => x.copysign_(&y)?,
                "hypot_" => x.hypot_(&y)?,
                _ => x.xlogy_(&y)?,
            }
        }
        "ldexp_" => {
            let other = make_lt_tensor(req_field(payload, "other")?, device)?;
            x.ldexp_(&other)?;
        }
        "logit_" => {
            let eps = opt_some_f64(payload, "eps")?;
            x.logit_(eps)?;
        }
        "i0_" => x.i0_()?,
        "erfinv_" => x.erfinv_()?,
        "digamma_" => x.digamma_()?,
        "lgamma_" => x.lgamma_()?,
        "polygamma_" => {
            let n = req_i64(payload, "n")?;
            if n < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "polygamma_ requires n >= 0, got {n}"
                )));
            }
            x.polygamma_(n)?;
        }
        "addmm_" => {
            let mat1 = make_lt_tensor(req_field(payload, "mat1")?, device)?;
            let mat2 = make_lt_tensor(req_field(payload, "mat2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addmm_(&mat1, &mat2, beta, alpha)?;
        }
        "baddbmm_" => {
            let b1 = make_lt_tensor(req_field(payload, "batch1")?, device)?;
            let b2 = make_lt_tensor(req_field(payload, "batch2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.baddbmm_(&b1, &b2, beta, alpha)?;
        }
        "addmv_" => {
            let mat = make_lt_tensor(req_field(payload, "mat")?, device)?;
            let vec = make_lt_tensor(req_field(payload, "vec")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addmv_(&mat, &vec, beta, alpha)?;
        }
        "addbmm_" => {
            let b1 = make_lt_tensor(req_field(payload, "batch1")?, device)?;
            let b2 = make_lt_tensor(req_field(payload, "batch2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addbmm_(&b1, &b2, beta, alpha)?;
        }
        "addr_" => {
            let v1 = make_lt_tensor(req_field(payload, "vec1")?, device)?;
            let v2 = make_lt_tensor(req_field(payload, "vec2")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            x.addr_(&v1, &v2, beta, alpha)?;
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown lt_inplace_ext fn '{other}'"
            )));
        }
    }

    Ok(json!({
        "shape": x.dims(),
        "values": canon_tensor_f64(&x)?,
        "version_bumped": x.storage_version() > v0,
    }))
}
