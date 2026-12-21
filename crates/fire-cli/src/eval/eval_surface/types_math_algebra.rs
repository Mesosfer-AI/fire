//! Wave 12 type/init, math/reduction, and linear algebra surface handlers.

use fire_nn::init_ext;
use fire_tensor::ops::complex_fft::{imag, real};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, opt_some_isize, req_field};
use super::{
    canon_f64, canon_float_vec, extract_f64_values, make_typed_tensor, opt_some_f64, opt_str,
    parse_float_item, parse_nonneg_shape, parse_positive_shape, req_f64, require_grad, scalar_f64,
    scalar_like_val, validate_dim, want_backward, weighted_backward, weighted_loss,
};

fn canon_complex(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = real(t)?;
    let im = imag(t)?;
    Ok((canon_float_vec(&re)?, canon_float_vec(&im)?))
}

fn to_i64_values(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        _ => t.to_dtype(DType::I64)?.to_i64_vec(),
    }
}

fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let is_c128 = out.dtype() == DType::Complex128;
    let (w_re, w_im) = if is_c128 {
        let mut re_v = Vec::with_capacity(numel);
        let mut im_v = Vec::with_capacity(numel);
        for i in 0..numel {
            let phase = (i + 1) as f64 * 0.37 + 91.0 * 1.13;
            re_v.push(phase.sin());
            im_v.push(phase.cos());
        }
        (
            Tensor::from_f64(&re_v, out.dims(), out.device())?,
            Tensor::from_f64(&im_v, out.dims(), out.device())?,
        )
    } else {
        let mut re_v = Vec::with_capacity(numel);
        let mut im_v = Vec::with_capacity(numel);
        for i in 0..numel {
            let phase = (i + 1) as f64 * 0.37 + 91.0 * 1.13;
            re_v.push(phase.sin() as f32);
            im_v.push(phase.cos() as f32);
        }
        (
            Tensor::from_f32(&re_v, out.dims(), out.device())?,
            Tensor::from_f32(&im_v, out.dims(), out.device())?,
        )
    };
    real(out)?
        .mul(&w_re)?
        .add(&imag(out)?.mul(&w_im)?)?
        .sum_dims(&[], false)
}

fn require_complex_grad(t: &Tensor, name: &str) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_complex(&g)
}

pub(super) fn eval_surf_types_init_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "dtype_props" => {
            let name = opt_str(payload, "dtype", "")?;
            let dt = match name {
                "f32" => DType::F32,
                "f64" => DType::F64,
                "f16" => DType::F16,
                "bf16" => DType::BF16,
                "i64" => DType::I64,
                "i32" => DType::I32,
                "i8" => DType::I8,
                "u8" => DType::U8,
                "bool" => DType::Bool,
                "c64" => DType::Complex64,
                "c128" => DType::Complex128,
                "f8e4m3" => DType::F8E4M3Fn,
                "f8e5m2" => DType::F8E5M2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown canonical dtype '{other}'"
                    )));
                }
            };
            let is_signed = !matches!(dt, DType::U8 | DType::Bool);
            Ok(json!({
                "dtype": name,
                "is_floating_point": dt.is_floating_point(),
                "is_complex": dt.is_complex(),
                "is_signed": is_signed,
                "itemsize": dt.byte_size(),
            }))
        }

        "init_fan" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            if shape.len() < 2 {
                return Err(FireError::InvalidArgument(
                    "init_fan requires shape with ndim >= 2".into(),
                ));
            }
            let nonlin = opt_str(payload, "nonlinearity", "linear")?;
            let param = opt_some_f64(payload, "param")?;
            let (fan_in, fan_out) = init_ext::calculate_fan_in_and_fan_out(&shape)?;
            let gain = init_ext::calculate_gain(nonlin, param)?;
            Ok(json!({
                "fan_in": fan_in,
                "fan_out": fan_out,
                "gain": canon_f64(gain)?,
            }))
        }

        "init_eye" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            if shape.len() != 2 {
                return Err(FireError::InvalidArgument(
                    "init_eye requires 2D shape [rows, cols]".into(),
                ));
            }
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::eye_(&t)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_dirac" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            let groups = opt_isize(payload, "groups", 1)?;
            if !(3..=5).contains(&shape.len()) {
                return Err(FireError::InvalidArgument(
                    "init_dirac requires 3D, 4D, or 5D shape".into(),
                ));
            }
            if groups <= 0 || !shape[0].is_multiple_of(groups as usize) {
                return Err(FireError::InvalidArgument(format!(
                    "init_dirac out_channels={} not divisible by groups={groups}",
                    shape[0]
                )));
            }
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::dirac_(&t, groups as usize)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_constant" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let val = req_f64(payload, "val")?;
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::constant_(&t, val)?;
            Ok(json!({
                "shape": t.dims(),
                "values": canon_float_vec(&t)?,
            }))
        }

        "init_orthogonal_check" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            if shape.len() < 2 {
                return Err(FireError::InvalidArgument(
                    "init_orthogonal_check requires shape with ndim >= 2".into(),
                ));
            }
            let gain = opt_f64(payload, "gain", 1.0)?;
            let seed = opt_isize(payload, "seed", 42)?;
            let mut gen = Generator::new(seed as u64);
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::orthogonal_(&t, gain, Some(&mut gen))?;

            let rows = shape[0];
            let cols = t.numel() / rows;
            let mat = t.reshape(&[rows, cols])?;
            let gram = if rows <= cols {
                mat.matmul(&mat.t()?)?
            } else {
                mat.t()?.matmul(&mat)?
            };
            let k = rows.min(cols);
            let eye_k = Tensor::eye(k, None, DType::F32, device)?;
            let gain_sq = gain * gain;
            let scaled_eye = eye_k.mul(&scalar_like_val(gain_sq, DType::F32, device)?)?;
            let diff_vals = extract_f64_values(&gram.sub(&scaled_eye)?.abs()?)?;
            let mut orth_err = 0.0f64;
            for v in diff_vals {
                if v.is_nan() {
                    orth_err = f64::NAN;
                    break;
                }
                if v > orth_err {
                    orth_err = v;
                }
            }
            let frob_t = mat.square()?.sum_dims(&[], false)?.sqrt()?;
            let frob = scalar_f64(&frob_t)?;

            Ok(json!({
                "shape": t.dims(),
                "gram_shape": gram.dims(),
                "gram_values": canon_float_vec(&gram)?,
                "gain_sq": canon_f64(gain_sq)?,
                "frobenius_norm": canon_f64(frob)?,
                "orth_ok": orth_err < 1e-4,
            }))
        }

        "init_trunc_normal_stats" => {
            let shape = parse_positive_shape(req_field(payload, "shape")?)?;
            let mean = opt_f64(payload, "mean", 0.0)?;
            let std = opt_f64(payload, "std", 1.0)?;
            let a = opt_f64(payload, "a", -2.0)?;
            let b = opt_f64(payload, "b", 2.0)?;
            if std <= 0.0 || a >= b {
                return Err(FireError::InvalidArgument(
                    "trunc_normal requires std > 0 and a < b".into(),
                ));
            }
            let seed = opt_isize(payload, "seed", 7)?;
            let mut gen = Generator::new(seed as u64);
            let t = Tensor::zeros(&shape, DType::F32, device)?;
            init_ext::trunc_normal_(&t, mean, std, a, b, Some(&mut gen))?;
            let vals = extract_f64_values(&t)?;
            let all_finite = vals.iter().all(|v| v.is_finite());
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &v in &vals {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let within = all_finite && min_v >= a - 1e-6 && max_v <= b + 1e-6;
            Ok(json!({
                "shape": t.dims(),
                "numel": t.numel(),
                "within_bounds": within,
                "all_finite": all_finite,
            }))
        }

        "size_numel" => {
            let shape = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let sz = Shape::try_new(&shape)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(sz.dims()));
            obj.insert("ndim".into(), json!(sz.rank()));
            obj.insert("numel".into(), json!(sz.numel()));
            if let Some(raw_dim) = opt_some_isize(payload, "dim")? {
                let d = validate_dim(raw_dim, sz.rank())?;
                obj.insert("dim_size".into(), json!(sz.dims()[d]));
            }
            Ok(Value::Object(obj))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_types_init_ops fn '{other}'"
        ))),
    }
}

fn parse_validated_dims_list(raw: &Value, rank: usize, label: &str) -> FireResult<Vec<isize>> {
    let arr = raw.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("{label} dims must be a non-empty list"))
    })?;
    if arr.is_empty() {
        return Err(FireError::InvalidArgument(format!(
            "{label} dims must be a non-empty list"
        )));
    }
    let mut dims = Vec::with_capacity(arr.len());
    for item in arr {
        let d = item
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("{label} dim must be an integer")))?;
        let d_isize = isize::try_from(d)
            .map_err(|_| FireError::InvalidArgument(format!("{label} dim out of range")))?;
        let resolved = validate_dim(d_isize, rank)?;
        dims.push(resolved as isize);
    }
    Ok(dims)
}

pub(super) fn eval_surf_math_reduce_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "acosh" | "asinh" | "atanh" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let out = match fn_name {
                "acosh" => x.acosh()?,
                "asinh" => x.asinh()?,
                _ => x.atanh()?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "acosh_c64" | "asinh_c64" | "atanh_c64" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            if !x.dtype().is_complex() {
                return Err(FireError::DTypeMismatch(format!(
                    "{fn_name} requires complex tensor input"
                )));
            }
            let out = match fn_name {
                "acosh_c64" => x.acosh()?,
                "asinh_c64" => x.asinh()?,
                _ => x.atanh()?,
            };
            let (out_re, out_im) = canon_complex(&out)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("real".into(), json!(out_re));
            obj.insert("imag".into(), json!(out_im));
            if bwd {
                complex_weighted_loss(&out)?.backward()?;
                let (gr, gi) = require_complex_grad(&x, "x")?;
                obj.insert("grad_x_real".into(), json!(gr));
                obj.insert("grad_x_imag".into(), json!(gi));
            }
            Ok(Value::Object(obj))
        }

        "logsumexp" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let dims = match payload.get("dims") {
                Some(v) if !v.is_null() => parse_validated_dims_list(v, x.rank(), "logsumexp")?,
                _ => match opt_some_isize(payload, "dim")? {
                    Some(d) => vec![validate_dim(d, x.rank())? as isize],
                    None => {
                        return Err(FireError::InvalidArgument(
                            "logsumexp requires 'dims'".into(),
                        ))
                    }
                },
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = x.logsumexp(&dims, keepdim)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "amax" | "amin" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let dims = match payload.get("dims") {
                Some(v) if !v.is_null() => parse_validated_dims_list(v, x.rank(), fn_name)?,
                _ => Vec::new(),
            };
            let out = if fn_name == "amax" {
                x.amax(&dims, keepdim)?
            } else {
                x.amin(&dims, keepdim)?
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "aminmax" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (min_t, max_t) = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.aminmax(Some(resolved as isize), keepdim)?
                }
                None => x.aminmax(None, false)?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(min_t.dims()));
            obj.insert("min_values".into(), json!(canon_float_vec(&min_t)?));
            obj.insert("max_values".into(), json!(canon_float_vec(&max_t)?));
            if bwd {
                let half = scalar_like_val(0.5, min_t.dtype(), min_t.device())?;
                let loss = weighted_loss(&min_t)?.add(&weighted_loss(&max_t)?.mul(&half)?)?;
                loss.backward()?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "prod" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.prod(resolved as isize, keepdim)?
                }
                None => x.prod_all()?,
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "count_nonzero" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match opt_some_isize(payload, "dim")? {
                Some(d) => {
                    let resolved = validate_dim(d, x.rank())?;
                    x.count_nonzero(Some(resolved as isize))?
                }
                None => x.count_nonzero(None)?,
            };
            Ok(json!({
                "shape": out.dims(),
                "values": to_i64_values(&out)?,
            }))
        }

        "argwhere" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = x.argwhere()?;
            Ok(json!({
                "shape": out.dims(),
                "values": to_i64_values(&out)?,
            }))
        }

        "fliplr" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::InvalidArgument(format!(
                    "fliplr requires ndim >= 2, got ndim={}",
                    x.rank()
                )));
            }
            let out = x.fliplr()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "flipud" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 1 {
                return Err(FireError::InvalidArgument(format!(
                    "flipud requires ndim >= 1, got ndim={}",
                    x.rank()
                )));
            }
            let out = x.flipud()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "broadcast_to" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let target = parse_nonneg_shape(req_field(payload, "shape")?)?;
            let out = x.broadcast_to(&target)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "broadcast_shapes" => {
            let arr = req_field(payload, "shapes")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument(
                    "broadcast_shapes requires non-empty list of shapes".into(),
                )
            })?;
            if arr.is_empty() {
                return Err(FireError::InvalidArgument(
                    "broadcast_shapes requires non-empty list of shapes".into(),
                ));
            }
            let mut owned = Vec::with_capacity(arr.len());
            for item in arr {
                owned.push(parse_nonneg_shape(item)?);
            }
            let refs: Vec<&[usize]> = owned.iter().map(Vec::as_slice).collect();
            let out = Tensor::broadcast_shapes(&refs)?;
            Ok(json!({ "shape": out }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_math_reduce_ops fn '{other}'"
        ))),
    }
}

pub(super) fn eval_surf_algebra_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "addcmul" | "addcdiv" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let t1 =
                make_typed_tensor(req_field(payload, "tensor1")?, device)?.with_requires_grad(bwd);
            let t2 =
                make_typed_tensor(req_field(payload, "tensor2")?, device)?.with_requires_grad(bwd);
            let val = opt_f64(payload, "value", 1.0)?;
            let out = if fn_name == "addcmul" {
                inp.addcmul(&t1, &t2, val)?
            } else {
                inp.addcdiv(&t1, &t2, val)?
            };
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_t1".into(), json!(require_grad(&t1, "tensor1")?));
                obj.insert("grad_t2".into(), json!(require_grad(&t2, "tensor2")?));
            }
            Ok(Value::Object(obj))
        }

        "addmv" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let mat =
                make_typed_tensor(req_field(payload, "mat")?, device)?.with_requires_grad(bwd);
            let vec =
                make_typed_tensor(req_field(payload, "vec")?, device)?.with_requires_grad(bwd);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if inp.rank() != 1
                || mat.rank() != 2
                || vec.rank() != 1
                || mat.dims()[0] != inp.dims()[0]
                || mat.dims()[1] != vec.dims()[0]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible addmv shapes: input={:?}, mat={:?}, vec={:?}",
                    inp.dims(),
                    mat.dims(),
                    vec.dims()
                )));
            }
            let out = inp.addmv(&mat, &vec, beta, alpha)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_mat".into(), json!(require_grad(&mat, "mat")?));
                obj.insert("grad_vec".into(), json!(require_grad(&vec, "vec")?));
            }
            Ok(Value::Object(obj))
        }

        "addbmm" => {
            let inp =
                make_typed_tensor(req_field(payload, "input")?, device)?.with_requires_grad(bwd);
            let b1 =
                make_typed_tensor(req_field(payload, "batch1")?, device)?.with_requires_grad(bwd);
            let b2 =
                make_typed_tensor(req_field(payload, "batch2")?, device)?.with_requires_grad(bwd);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if b1.rank() != 3
                || b2.rank() != 3
                || b1.dims()[0] != b2.dims()[0]
                || b1.dims()[2] != b2.dims()[1]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "Incompatible addbmm batch shapes: {:?} vs {:?}",
                    b1.dims(),
                    b2.dims()
                )));
            }
            let out = inp.addbmm(&b1, &b2, beta, alpha)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                obj.insert("grad_batch1".into(), json!(require_grad(&b1, "batch1")?));
                obj.insert("grad_batch2".into(), json!(require_grad(&b2, "batch2")?));
            }
            Ok(Value::Object(obj))
        }

        "cross" | "cross_c64" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(bwd);
            let b = make_typed_tensor(req_field(payload, "b")?, device)?.with_requires_grad(bwd);
            let d = validate_dim(opt_isize(payload, "dim", -1)?, a.rank())?;
            if a.rank() != b.rank() || a.dims()[d] != 3 || b.dims()[d] != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "cross requires dimension {d} of size 3, got {:?} and {:?}",
                    a.dims(),
                    b.dims()
                )));
            }
            let out = a.linalg_cross(&b, Some(d as isize))?;
            if fn_name == "cross_c64" {
                let (re, im) = canon_complex(&out)?;
                let mut obj = Map::new();
                obj.insert("shape".into(), json!(out.dims()));
                obj.insert("real".into(), json!(re));
                obj.insert("imag".into(), json!(im));
                if bwd {
                    complex_weighted_loss(&out)?.backward()?;
                    let (gar, gai) = require_complex_grad(&a, "a")?;
                    let (gbr, gbi) = require_complex_grad(&b, "b")?;
                    obj.insert("grad_a_real".into(), json!(gar));
                    obj.insert("grad_a_imag".into(), json!(gai));
                    obj.insert("grad_b_real".into(), json!(gbr));
                    obj.insert("grad_b_imag".into(), json!(gbi));
                }
                return Ok(Value::Object(obj));
            }
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                obj.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(obj))
        }

        "combinations" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let r = opt_isize(payload, "r", 2)?;
            let with_rep = opt_bool(payload, "with_replacement", false)?;
            if x.rank() != 1 || r < 0 {
                return Err(FireError::InvalidArgument(
                    "combinations requires 1D tensor and r >= 0".into(),
                ));
            }
            let out = x.combinations(r as usize, with_rep)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "gradient" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let edge_order = opt_isize(payload, "edge_order", 1)?;
            if edge_order != 1 && edge_order != 2 {
                return Err(FireError::InvalidArgument(
                    "gradient edge_order must be 1 or 2".into(),
                ));
            }
            let dims_opt: Option<Vec<isize>> = match payload.get("dim") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) => {
                    let mut ds = Vec::with_capacity(arr.len());
                    for item in arr {
                        let d = item.as_i64().ok_or_else(|| {
                            FireError::InvalidArgument("gradient dim must be integer".into())
                        })?;
                        let d_isize = isize::try_from(d).map_err(|_| {
                            FireError::InvalidArgument("gradient dim out of range".into())
                        })?;
                        ds.push(validate_dim(d_isize, x.rank())? as isize);
                    }
                    Some(ds)
                }
                Some(v) => {
                    let d = v.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("gradient dim must be integer or list".into())
                    })?;
                    let d_isize = isize::try_from(d).map_err(|_| {
                        FireError::InvalidArgument("gradient dim out of range".into())
                    })?;
                    Some(vec![validate_dim(d_isize, x.rank())? as isize])
                }
            };

            let spacing_vec: Vec<f64> = match payload.get("spacing") {
                None | Some(Value::Null) => vec![1.0],
                Some(Value::Array(arr)) => {
                    let mut sp = Vec::with_capacity(arr.len());
                    for item in arr {
                        sp.push(parse_float_item(item, "spacing")?);
                    }
                    sp
                }
                Some(v) => vec![parse_float_item(v, "spacing")?],
            };

            let outs = x.gradient(Some(&spacing_vec), dims_opt.as_deref(), edge_order as usize)?;
            let mut formatted = Vec::with_capacity(outs.len());
            for o in outs {
                formatted.push(json!({
                    "shape": o.dims(),
                    "values": canon_float_vec(&o)?,
                }));
            }
            Ok(json!({ "outputs": formatted }))
        }

        "histogramdd" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let bins_raw = req_field(payload, "bins")?;
            let bins_vec: Vec<usize> = if let Some(arr) = bins_raw.as_array() {
                let mut bs = Vec::with_capacity(arr.len());
                for item in arr {
                    let n = item.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument(
                            "histogramdd bins must be positive integers".into(),
                        )
                    })?;
                    if n <= 0 {
                        return Err(FireError::InvalidArgument(
                            "histogramdd bins must be > 0".into(),
                        ));
                    }
                    bs.push(n as usize);
                }
                bs
            } else if let Some(n) = bins_raw.as_i64() {
                if n <= 0 {
                    return Err(FireError::InvalidArgument(
                        "histogramdd bins must be > 0".into(),
                    ));
                }
                let d_count = x.dims().last().copied().unwrap_or(1);
                vec![n as usize; d_count]
            } else {
                return Err(FireError::InvalidArgument(
                    "histogramdd bins must be an integer or list of integers".into(),
                ));
            };

            let density = opt_bool(payload, "density", false)?;
            let range_pairs: Option<Vec<(f64, f64)>> = match payload.get("range") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) if !arr.is_empty() => {
                    if arr[0].is_array() {
                        let mut pairs = Vec::with_capacity(arr.len());
                        for pair_val in arr {
                            let pair = pair_val.as_array().ok_or_else(|| {
                                FireError::InvalidArgument(
                                    "histogramdd range entries must be [lo, hi] pairs".into(),
                                )
                            })?;
                            if pair.len() != 2 {
                                return Err(FireError::InvalidArgument(
                                    "histogramdd range pair must have length 2".into(),
                                ));
                            }
                            pairs.push((
                                parse_float_item(&pair[0], "range.lo")?,
                                parse_float_item(&pair[1], "range.hi")?,
                            ));
                        }
                        Some(pairs)
                    } else {
                        if !arr.len().is_multiple_of(2) {
                            return Err(FireError::InvalidArgument(
                                "histogramdd flat range must have even length".into(),
                            ));
                        }
                        let mut pairs = Vec::with_capacity(arr.len() / 2);
                        for chunk in arr.chunks(2) {
                            pairs.push((
                                parse_float_item(&chunk[0], "range.lo")?,
                                parse_float_item(&chunk[1], "range.hi")?,
                            ));
                        }
                        Some(pairs)
                    }
                }
                Some(_) => None,
            };

            let (hist, bin_edges) = x.histogramdd(&bins_vec, range_pairs.as_deref(), density)?;
            let mut edges_json = Vec::with_capacity(bin_edges.len());
            for edge in bin_edges {
                edges_json.push(canon_float_vec(&edge)?);
            }
            Ok(json!({
                "shape": hist.dims(),
                "hist": canon_float_vec(&hist)?,
                "bin_edges": edges_json,
            }))
        }

        "cholesky_inverse" => {
            let u = make_typed_tensor(req_field(payload, "u")?, device)?.with_requires_grad(bwd);
            let upper = opt_bool(payload, "upper", false)?;
            if u.rank() < 2 || u.dims()[u.rank() - 1] != u.dims()[u.rank() - 2] {
                return Err(FireError::ShapeMismatch(format!(
                    "cholesky_inverse requires square matrix, got {:?}",
                    u.dims()
                )));
            }
            let out = u.cholesky_inverse(upper)?;
            let mut obj = Map::new();
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_u".into(), json!(require_grad(&u, "u")?));
            }
            Ok(Value::Object(obj))
        }

        "lu_unpack" => {
            let lu_data = make_typed_tensor(req_field(payload, "lu_data")?, device)?;
            let lu_pivots = make_typed_tensor(req_field(payload, "lu_pivots")?, device)?
                .to_dtype(DType::I32)?;
            let unpack_data = opt_bool(payload, "unpack_data", true)?;
            let unpack_pivots = opt_bool(payload, "unpack_pivots", true)?;
            let (p_opt, l_opt, u_opt) =
                Tensor::lu_unpack(&lu_data, &lu_pivots, unpack_data, unpack_pivots)?;
            // PyTorch 2.14.1 `torch.lu_unpack` returns 0-element tensors of shape `[0]` for
            // skipped outputs (`unpack_pivots=False` or `unpack_data=False`) rather than `None`.
            let p_val = match p_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            let l_val = match l_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            let u_val = match u_opt {
                Some(t) => json!({ "shape": t.dims(), "values": canon_float_vec(&t)? }),
                None => json!({ "shape": [0], "values": [] }),
            };
            Ok(json!({
                "p": p_val,
                "l": l_val,
                "u": u_val,
            }))
        }

        "linalg_polar" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(bwd);
            if a.rank() < 2 || a.dims()[a.rank() - 2] < a.dims()[a.rank() - 1] {
                return Err(FireError::ShapeMismatch(format!(
                    "linalg_polar requires M >= N, got {:?}",
                    a.dims()
                )));
            }
            let (u, p) = a.linalg_polar()?;
            let mut obj = Map::new();
            obj.insert("u_shape".into(), json!(u.dims()));
            obj.insert("u_values".into(), json!(canon_float_vec(&u)?));
            obj.insert("p_shape".into(), json!(p.dims()));
            obj.insert("p_values".into(), json!(canon_float_vec(&p)?));
            if bwd {
                let half = scalar_like_val(0.5, u.dtype(), u.device())?;
                let loss = weighted_loss(&u)?.add(&weighted_loss(&p)?.mul(&half)?)?;
                loss.backward()?;
                obj.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(obj))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_algebra_ops fn '{other}'"
        ))),
    }
}
