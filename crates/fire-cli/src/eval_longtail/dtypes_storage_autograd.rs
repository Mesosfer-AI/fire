//! Extended dtype, integer op, safetensors serialization, and autograd parity handlers
//! (`lt_dtype_cast`, `lt_iinfo`, `lt_int16_ops`, `lt_safetensors_u_dtypes`, `lt_retain_grad`,
//! `lt_post_accumulate_hook`, `lt_forward_ad`).

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use fire_func::jvp;
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_tensor::ops::comp_scan_bitwise;
use fire_tensor::Tensor;
use fire_types::{iinfo, DType, Device, FireError, FireResult};
use serde_json::{json, Value};

use super::{
    canon_dtype_name, canon_tensor_f64, i128_to_json, make_i32_tensor, make_lt_tensor,
    make_lt_tensor_with_default, opt_bool, opt_f64, opt_isize, opt_some_isize, opt_str,
    parse_shape, req_field, req_isize, require_grad_tensor, resolve_dtype_val, serialize_values,
    tensor_from_json_values, validate_dim_signed,
};

static SAFETENSORS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Canonical 17-dtype order matching PyTorch oracle `CANON_DTYPE_ORDER`.
const CANON_DTYPE_ORDER: [DType; 17] = [
    DType::F64,
    DType::F32,
    DType::F16,
    DType::BF16,
    DType::F8E4M3Fn,
    DType::F8E5M2,
    DType::Complex64,
    DType::Complex128,
    DType::I64,
    DType::I32,
    DType::I16,
    DType::I8,
    DType::U64,
    DType::U32,
    DType::U16,
    DType::U8,
    DType::Bool,
];

pub(super) fn eval_lt_dtype_cast(payload: &Value, device: Device) -> FireResult<Value> {
    let src_dt = resolve_dtype_val(payload.get("src_dtype"), false)?;
    let use_short = opt_bool(payload, "use_short_alias", false)?;
    let dst_dt = if use_short {
        DType::I16
    } else {
        resolve_dtype_val(payload.get("dst_dtype"), false)?
    };
    let shape = parse_shape(req_field(payload, "shape")?)?;
    let values = req_field(payload, "values")?
        .as_array()
        .ok_or_else(|| FireError::ShapeMismatch("Field 'values' must be an array".into()))?;
    let t = tensor_from_json_values(values, &shape, src_dt, device)?;
    let out = if use_short {
        t.short()?
    } else {
        t.to_dtype(dst_dt)?
    };
    Ok(json!({
        "src_dtype": canon_dtype_name(src_dt),
        "dtype": canon_dtype_name(dst_dt),
        "shape": out.dims(),
        "itemsize": out.dtype().byte_size(),
        "values": serialize_values(&out)?,
    }))
}

pub(super) fn eval_lt_iinfo(payload: &Value) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "iinfo")?;
    match fn_name {
        "iinfo" => {
            let dt = resolve_dtype_val(payload.get("dtype"), false)?;
            let info = iinfo(dt)?;
            Ok(json!({
                "dtype": canon_dtype_name(dt),
                "bits": u64::from(info.bits),
                "min": i128_to_json(info.min)?,
                "max": i128_to_json(info.max)?,
            }))
        }
        "dtype_props" => {
            let dt = resolve_dtype_val(payload.get("dtype"), true)?;
            Ok(json!({
                "dtype": canon_dtype_name(dt),
                "is_signed": dt.is_signed(),
                "is_floating_point": dt.is_floating_point(),
                "is_complex": dt.is_complex(),
                "itemsize": dt.byte_size(),
            }))
        }
        "all_is_signed" => {
            let dtypes: Vec<&'static str> = CANON_DTYPE_ORDER
                .iter()
                .map(|&d| canon_dtype_name(d))
                .collect();
            let signed: Vec<bool> = CANON_DTYPE_ORDER.iter().map(|d| d.is_signed()).collect();
            let sizes: Vec<usize> = CANON_DTYPE_ORDER.iter().map(|d| d.byte_size()).collect();
            Ok(json!({
                "count": dtypes.len(),
                "dtypes": dtypes,
                "is_signed": signed,
                "itemsize": sizes,
            }))
        }
        "promote_types" => {
            let da = resolve_dtype_val(payload.get("a"), false)?;
            let db = resolve_dtype_val(payload.get("b"), false)?;
            let is_extended_uint = |d: DType| matches!(d, DType::U16 | DType::U32 | DType::U64);
            let is_std_real_float =
                |d: DType| matches!(d, DType::F16 | DType::BF16 | DType::F32 | DType::F64);
            let is_fp8 = |d: DType| matches!(d, DType::F8E4M3Fn | DType::F8E5M2);
            if da != db
                && ((is_extended_uint(da) && !is_std_real_float(db))
                    || (is_extended_uint(db) && !is_std_real_float(da))
                    || is_fp8(da)
                    || is_fp8(db))
            {
                return Err(FireError::DTypeMismatch(format!(
                    "Promotion for {} and {} is not supported",
                    canon_dtype_name(da),
                    canon_dtype_name(db)
                )));
            }
            let promoted = DType::promote(da, db);
            Ok(json!({
                "a": canon_dtype_name(da),
                "b": canon_dtype_name(db),
                "promoted": canon_dtype_name(promoted),
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_iinfo fn '{other}'"
        ))),
    }
}

pub(super) fn eval_lt_int16_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let get_i16 = |key: &str| -> FireResult<Tensor> {
        let t = make_lt_tensor_with_default(req_field(payload, key)?, device, Some(DType::I16))?;
        if t.dtype() != DType::I16 {
            return Err(FireError::DTypeMismatch(format!(
                "Expected int16 tensor for '{key}', got {}",
                t.dtype()
            )));
        }
        Ok(t)
    };

    match fn_name {
        "add" | "sub" | "mul" | "maximum" | "minimum" | "bitwise_and" | "bitwise_or"
        | "bitwise_xor" | "bitwise_lshift" | "bitwise_rshift" | "gcd" | "lcm" => {
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = match fn_name {
                "add" => a.add(&b)?,
                "sub" => a.sub(&b)?,
                "mul" => a.mul(&b)?,
                "maximum" => a.maximum(&b)?,
                "minimum" => a.minimum(&b)?,
                "bitwise_and" => comp_scan_bitwise::bitwise_and(&a, &b)?,
                "bitwise_or" => comp_scan_bitwise::bitwise_or(&a, &b)?,
                "bitwise_xor" => comp_scan_bitwise::bitwise_xor(&a, &b)?,
                "bitwise_lshift" => comp_scan_bitwise::bitwise_left_shift(&a, &b)?,
                "bitwise_rshift" => comp_scan_bitwise::bitwise_right_shift(&a, &b)?,
                "gcd" => comp_scan_bitwise::gcd(&a, &b)?,
                _ => comp_scan_bitwise::lcm(&a, &b)?,
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "neg" | "abs" | "sign" | "bitwise_not" => {
            let x = get_i16("x")?;
            let out = match fn_name {
                "neg" => x.neg()?,
                "abs" => x.abs()?,
                "sign" => x.sign()?,
                _ => comp_scan_bitwise::bitwise_not(&x)?,
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "eq" | "lt" | "ge" => {
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = match fn_name {
                "eq" => a.eq_tensor(&b)?,
                "lt" => a.lt_tensor(&b)?,
                _ => a.ge_tensor(&b)?,
            };
            Ok(json!({
                "dtype": "bool",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "sum" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let x64 = x.to_dtype(DType::I64)?;
            let out = match dim {
                None => {
                    let n = x64.numel();
                    if n == 0 {
                        Tensor::zeros(&[], DType::I64, device)?
                    } else {
                        x64.reshape(&[n])?
                            .cumsum(0)?
                            .narrow(0, n - 1, 1)?
                            .reshape(&[])?
                    }
                }
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x64.rank())?;
                    let axis_len = x64.dims()[d];
                    if axis_len == 0 {
                        let mut out_dims = Vec::with_capacity(x64.rank());
                        for (i, &sz) in x64.dims().iter().enumerate() {
                            if i == d {
                                if keepdim {
                                    out_dims.push(1);
                                }
                            } else {
                                out_dims.push(sz);
                            }
                        }
                        Tensor::zeros(&out_dims, DType::I64, device)?
                    } else {
                        let last = x64
                            .cumsum(d as isize)?
                            .narrow(d as isize, axis_len - 1, 1)?;
                        if keepdim {
                            last
                        } else {
                            last.squeeze_dim(d as isize)?
                        }
                    }
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "prod" => {
            let x64 = get_i16("x")?.to_dtype(DType::I64)?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match dim {
                None => x64.prod_all()?,
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x64.rank())? as isize;
                    x64.prod(d, keepdim)?
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "max" | "min" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let Some(raw_d) = dim else {
                let out = if fn_name == "max" {
                    x.amax(&[], false)?
                } else {
                    x.amin(&[], false)?
                };
                return Ok(json!({
                    "dtype": canon_dtype_name(out.dtype()),
                    "shape": out.dims(),
                    "values": serialize_values(&out)?,
                }));
            };
            let d = validate_dim_signed(raw_d, x.rank())? as isize;
            let (vals, idxs) = if fn_name == "max" {
                let v = x.max_dim(d, keepdim)?;
                let i = x.argmax_dim(d, keepdim)?;
                (v, i)
            } else {
                x.min_dim(d, keepdim)?
            };
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "dtype": canon_dtype_name(vals.dtype()),
                "shape": vals.dims(),
                "values": serialize_values(&vals)?,
                "indices": idx_vals,
            }))
        }
        "argmax" => {
            let x = get_i16("x")?;
            let dim = opt_some_isize(payload, "dim")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match dim {
                None => {
                    let flat = if x.rank() == 0 {
                        x.reshape(&[1])?
                    } else {
                        x.reshape(&[x.numel()])?
                    };
                    flat.argmax_dim(0, false)?
                        .reshape(&[])?
                        .to_dtype(DType::I64)?
                }
                Some(raw_d) => {
                    let d = validate_dim_signed(raw_d, x.rank())? as isize;
                    x.argmax_dim(d, keepdim)?.to_dtype(DType::I64)?
                }
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "cumsum" | "cumprod" => {
            let x64 = get_i16("x")?.to_dtype(DType::I64)?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x64.rank())? as isize;
            let out = if fn_name == "cumsum" {
                x64.cumsum(d)?
            } else {
                x64.cumprod(d)?
            };
            Ok(json!({
                "dtype": "int64",
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "sort" => {
            let x = get_i16("x")?;
            let d = validate_dim_signed(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
            let descending = opt_bool(payload, "descending", false)?;
            let (vals, idxs) = x.sort(d, descending)?;
            let idx_vals: Vec<i64> = idxs.to_i32_vec()?.into_iter().map(i64::from).collect();
            Ok(json!({
                "dtype": canon_dtype_name(vals.dtype()),
                "shape": vals.dims(),
                "values": serialize_values(&vals)?,
                "indices": idx_vals,
            }))
        }
        "where" => {
            let cond = make_lt_tensor(req_field(payload, "cond")?, device)?;
            if cond.dtype() != DType::Bool {
                return Err(FireError::DTypeMismatch("where cond must be bool".into()));
            }
            let a = get_i16("a")?;
            let b = get_i16("b")?;
            let out = Tensor::where_cond(&cond, &a, &b)?;
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "gather" => {
            let x = get_i16("x")?;
            let d = validate_dim_signed(req_isize(payload, "dim")?, x.rank())?;
            let idx = make_i32_tensor(req_field(payload, "index")?, device)?;
            if idx.rank() != x.rank()
                || idx
                    .dims()
                    .iter()
                    .zip(x.dims())
                    .enumerate()
                    .any(|(k, (&id, &xd))| k != d && id > xd)
            {
                return Err(FireError::ShapeMismatch(
                    "gather index shape incompatible".into(),
                ));
            }
            let axis_len = x.dims()[d] as i64;
            for v in idx.to_i32_vec()? {
                let iv = i64::from(v);
                if iv < 0 || iv >= axis_len {
                    return Err(FireError::OutOfBounds(format!(
                        "gather index {iv} out of bounds for size {axis_len}"
                    )));
                }
            }
            let out = x.gather(d as isize, &idx)?;
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        "tril" | "triu" => {
            let x = get_i16("x")?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} requires rank >= 2"
                )));
            }
            let diag = opt_isize(payload, "diagonal", 0)?;
            let out = if fn_name == "tril" {
                x.tril(diag)?
            } else {
                x.triu(diag)?
            };
            Ok(json!({
                "dtype": canon_dtype_name(out.dtype()),
                "shape": out.dims(),
                "values": serialize_values(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_int16_ops fn '{other}'"
        ))),
    }
}

pub(super) fn eval_lt_safetensors_u_dtypes(payload: &Value, device: Device) -> FireResult<Value> {
    let st_dtype = opt_str(payload, "dtype", "")?;
    let dt = match st_dtype {
        "I16" => DType::I16,
        "U16" => DType::U16,
        "U32" => DType::U32,
        "U64" => DType::U64,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Unsupported safetensors uint/i16 dtype '{other}'"
            )));
        }
    };
    let shape = parse_shape(req_field(payload, "shape")?)?;
    let values = req_field(payload, "values")?
        .as_array()
        .ok_or_else(|| FireError::ShapeMismatch("Field 'values' must be an array".into()))?;
    let t = tensor_from_json_values(values, &shape, dt, device)?.contiguous()?;
    let raw_bytes = t.to_bytes()?;
    let nbytes = raw_bytes.len();

    let seq = SAFETENSORS_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "fire_lt_st_{}_{}.safetensors",
        std::process::id(),
        seq
    ));
    let roundtrip_res = (|| -> FireResult<Tensor> {
        save_safetensors(&tmp_path, &[("tensor", &t)])?;
        let mut loaded = load_safetensors(&tmp_path, device)?;
        loaded.remove("tensor").ok_or_else(|| {
            FireError::IoError("Safetensors roundtrip missing 'tensor' entry".into())
        })
    })();
    let _ = fs::remove_file(&tmp_path);
    let decoded = roundtrip_res?;

    let rt_vals = serialize_values(&decoded)?;
    let orig_vals = serialize_values(&t)?;
    let exact_match = rt_vals == orig_vals;
    let raw_bytes_u64: Vec<u64> = raw_bytes.into_iter().map(u64::from).collect();

    Ok(json!({
        "safetensors_dtype": decoded.dtype().safetensors_name(),
        "shape": decoded.dims(),
        "nbytes": nbytes,
        "raw_bytes": raw_bytes_u64,
        "roundtrip_values": rt_vals,
        "exact_match": exact_match,
    }))
}

pub(super) fn eval_lt_retain_grad(payload: &Value, device: Device) -> FireResult<Value> {
    let mode = opt_str(payload, "mode", "non_leaf")?;
    let scale = opt_f64(payload, "scale", 1.5)?;
    let x_raw = make_lt_tensor(req_field(payload, "x")?, device)?;

    match mode {
        "no_grad" => {
            let x = x_raw.detach().clone_tensor()?;
            x.retain_grad()?;
            Err(FireError::InvalidArgument(
                "retain_grad unexpectedly succeeded on requires_grad=False tensor".into(),
            ))
        }
        "non_leaf" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            let h = x.mul(&s)?.sin()?;
            h.retain_grad()?;
            let loss = h.mul(&h)?.sum_dims(&[], false)?;
            loss.backward()?;
            let gh = require_grad_tensor(&h, "h")?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "retains_grad": h.retains_grad(),
                "has_grad": h.grad().is_some(),
                "grad_h": canon_tensor_f64(&gh)?,
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        "leaf" => {
            let x = x_raw.detach().clone_tensor()?.with_requires_grad(true);
            x.retain_grad()?;
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            let loss = x.mul(&s)?.sum_dims(&[], false)?;
            loss.backward()?;
            let gx = require_grad_tensor(&x, "x")?;
            Ok(json!({
                "mode": mode,
                "retains_grad": x.retains_grad(),
                "has_grad": x.grad().is_some(),
                "grad_x": canon_tensor_f64(&gx)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_retain_grad mode '{other}'"
        ))),
    }
}

pub(super) fn eval_lt_post_accumulate_hook(payload: &Value, device: Device) -> FireResult<Value> {
    let mode = opt_str(payload, "mode", "leaf")?;
    let scale = opt_f64(payload, "scale", 1.5)?;
    let x = make_lt_tensor(req_field(payload, "x")?, device)?
        .detach()
        .clone_tensor()?
        .with_requires_grad(true);

    if mode == "non_leaf" {
        let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
        let h = x.mul(&s)?;
        let handle = h.register_post_accumulate_grad_hook(Arc::new(|_| Ok(())))?;
        handle.remove();
        return Err(FireError::InvalidArgument(
            "post_accumulate_grad_hook unexpectedly succeeded on non-leaf".into(),
        ));
    }

    let observed: Arc<Mutex<Vec<Vec<f64>>>> = Arc::new(Mutex::new(Vec::new()));
    let obs_clone = Arc::clone(&observed);
    let handle = x.register_post_accumulate_grad_hook(Arc::new(move |t| {
        let g = require_grad_tensor(t, "hook_grad")?;
        let vals = canon_tensor_f64(&g)?;
        obs_clone
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(vals);
        Ok(())
    }))?;

    let run_res = match mode {
        "leaf" => (|| -> FireResult<()> {
            let s = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            x.mul(&s)?.square()?.sum_dims(&[], false)?.backward()
        })(),
        "leaf_two_backward" => (|| -> FireResult<()> {
            let s1 = Tensor::full_with_dtype(&[], scale, x.dtype(), device)?;
            x.mul(&s1)?.sum_dims(&[], false)?.backward()?;
            let s2 = Tensor::full_with_dtype(&[], scale + 0.5, x.dtype(), device)?;
            x.mul(&s2)?.sum_dims(&[], false)?.backward()
        })(),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown lt_post_accumulate_hook mode '{other}'"
        ))),
    };
    handle.remove();
    run_res?;

    let obs_vec = observed.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let final_grad = canon_tensor_f64(&require_grad_tensor(&x, "x")?)?;
    Ok(json!({
        "mode": mode,
        "hook_calls": obs_vec.len(),
        "observed_grads": obs_vec,
        "final_grad": final_grad,
    }))
}

pub(super) fn eval_lt_forward_ad(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let primal = make_lt_tensor(req_field(payload, "primal")?, device)?;
    let tangent = make_lt_tensor(req_field(payload, "tangent")?, device)?;
    if primal.dims() != tangent.dims() {
        return Err(FireError::ShapeMismatch(format!(
            "primal {:?} != tangent {:?}",
            primal.dims(),
            tangent.dims()
        )));
    }

    let (p_out, t_out) = match fn_name {
        "linear" => {
            let w = make_lt_tensor(req_field(payload, "weight")?, device)?;
            let wt = match payload.get("weight_tangent") {
                Some(v) if !v.is_null() => make_lt_tensor(v, device)?,
                _ => Tensor::zeros_like(&w)?,
            };
            let b_opt = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(make_lt_tensor(v, device)?),
                _ => None,
            };
            let mut primals = vec![primal, w];
            let mut tangents = vec![tangent, wt];
            if let Some(b) = b_opt {
                let bt = Tensor::zeros_like(&b)?;
                primals.push(b);
                tangents.push(bt);
            }
            jvp(
                |duals| duals[0].linear(&duals[1], duals.get(2)),
                &primals,
                &tangents,
            )?
        }
        "quadratic" => jvp(
            |d| {
                d[0].mul(&d[0])?
                    .add(&d[0].mul_scalar(2.5)?)?
                    .add_scalar(-1.0)
            },
            &[primal],
            &[tangent],
        )?,
        "sin_exp" => jvp(
            |d| d[0].sin()?.add(&d[0].mul_scalar(0.5)?.exp()?),
            &[primal],
            &[tangent],
        )?,
        "matmul" => {
            let op = make_lt_tensor(req_field(payload, "other_primal")?, device)?;
            let ot = make_lt_tensor(req_field(payload, "other_tangent")?, device)?;
            if op.dims() != ot.dims() {
                return Err(FireError::ShapeMismatch(
                    "other_primal and other_tangent shape mismatch".into(),
                ));
            }
            jvp(|d| d[0].matmul(&d[1]), &[primal, op], &[tangent, ot])?
        }
        "silu_chain" => jvp(
            |d| {
                d[0].mul_scalar(1.2)?
                    .add_scalar(-0.3)?
                    .silu()?
                    .sum_dim(-1, false)
            },
            &[primal],
            &[tangent],
        )?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown lt_forward_ad fn '{other}'"
            )));
        }
    };

    Ok(json!({
        "shape": p_out.dims(),
        "primal": canon_tensor_f64(&p_out)?,
        "tangent": canon_tensor_f64(&t_out)?,
    }))
}
