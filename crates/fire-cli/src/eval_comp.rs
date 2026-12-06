//! Wave 10 (`complementary_math`) HTTP/CLI parity evaluator handling all 7 `comp_*` contract ops:
//! - `comp_special_ops`
//! - `comp_windows_ops`
//! - `comp_distance_search_grid_ops`
//! - `comp_scan_calc_ops`
//! - `comp_bitwise_layout_ops`
//! - `comp_complex_linalg_ops`
//! - `comp_masked_ops`

use fire_tensor::masked::{
    masked_amax, masked_amin, masked_cumprod, masked_cumsum, masked_log_softmax, masked_logsumexp,
    masked_mean, masked_norm, masked_normalize, masked_prod, masked_softmax, masked_softmin,
    masked_std, masked_sum, masked_tensor, masked_var,
};
use fire_tensor::ops::comp_scan_bitwise::{
    bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift, bitwise_xor,
    broadcast_tensors, column_stack, copysign, cummax, cummin, cumulative_trapezoid, diff, dstack,
    frexp, gcd, heaviside, hstack, hypot, lcm, ldexp, logcumsumexp, nextafter, rot90, tensor_split,
    trapezoid, vstack, TensorSplitSpec,
};
use fire_tensor::ops::comp_search_grid::{
    block_diag, bucketize, cartesian_prod, cdist, histc, histogram, isin, meshgrid, searchsorted,
    tensordot, vander, HistogramBins, MeshgridIndexing, TensordotDims,
};
use fire_tensor::ops::complex_fft::{complex, imag, real};
use fire_tensor::ops::linalg_complex::{eig, eigvals};
use fire_tensor::ops::linalg_full::{MatrixNormOrd, QrMode};
use fire_tensor::ops::special_windows::{
    bessel_j0, bessel_j1, bessel_y0, bessel_y1, chebyshev_polynomial_t, chebyshev_polynomial_u,
    entr, erfcx, exp2, expit, gammainc, gammaincc, hermite_polynomial_h, hermite_polynomial_he, i0,
    i0e, i1, i1e, kaiser_window, laguerre_polynomial_l, legendre_polynomial_p, log_ndtr, logit,
    multigammaln, ndtr, polygamma, signal_window_cosine, signal_window_exponential,
    signal_window_gaussian, signal_window_kaiser, sinc, xlog1py, xlogy, zeta,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Value};

use super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, opt_some_isize,
    parse_shape, req_field, req_isize, req_str,
};

// ============================================================================
// Shared Parsing, Canonicalization & Autograd Helpers
// ============================================================================

/// Seed `91.0` deterministic weighted loss matching `pytorch_oracle_comp_ops.py::_weighted_loss`.
fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let w_f32 = Tensor::deterministic_sin(out.dims(), 91.0, 1.0, out.device())?;
    let w = if w_f32.dtype() == out.dtype() {
        w_f32
    } else {
        w_f32.to_dtype(out.dtype())?
    };
    let prod = out.mul(&w)?;
    if prod.rank() == 0 {
        Ok(prod)
    } else {
        prod.sum_dims(&[], false)
    }
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
}

fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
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

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn validate_dim(dim: isize, rank: usize) -> FireResult<usize> {
    let ndim = rank as isize;
    if dim < -ndim || dim >= ndim {
        return Err(FireError::InvalidArgument(format!(
            "dim {dim} out of range for ndim={rank}"
        )));
    }
    Ok(if dim >= 0 {
        dim as usize
    } else {
        (dim + ndim) as usize
    })
}

fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
}

fn parse_dtype(name: &str) -> FireResult<DType> {
    match name {
        "f32" => Ok(DType::F32),
        "f64" => Ok(DType::F64),
        "i32" => Ok(DType::I32),
        "i64" => Ok(DType::I64),
        "i8" => Ok(DType::I8),
        "u8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        other => Err(FireError::DTypeMismatch(format!(
            "Unsupported dtype '{other}'"
        ))),
    }
}

fn checked_numel(shape: &[usize]) -> FireResult<usize> {
    let mut numel: usize = 1;
    for &d in shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))?;
    }
    Ok(numel)
}

fn make_complex_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let numel = checked_numel(&shape)?;
    let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex tensor spec requires 'real' array".into())
    })?;
    let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex tensor spec requires 'imag' array".into())
    })?;
    if re_arr.len() != im_arr.len() {
        return Err(FireError::InvalidArgument(
            "Complex tensor spec requires matching 'real' and 'imag' lists".into(),
        ));
    }
    if re_arr.len() != numel {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {numel} complex elements, got {}",
            re_arr.len()
        )));
    }
    let is_c128 = spec.get("dtype").and_then(Value::as_str) == Some("complex128");
    if is_c128 {
        let mut re = Vec::with_capacity(numel);
        let mut im = Vec::with_capacity(numel);
        for (rv, iv) in re_arr.iter().zip(im_arr.iter()) {
            re.push(rv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'real' values must be numbers".into())
            })?);
            im.push(iv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'imag' values must be numbers".into())
            })?);
        }
        let rt = Tensor::from_f64(&re, &shape, device)?;
        let it = Tensor::from_f64(&im, &shape, device)?;
        complex(&rt, &it)
    } else {
        let mut re = Vec::with_capacity(numel);
        let mut im = Vec::with_capacity(numel);
        for (rv, iv) in re_arr.iter().zip(im_arr.iter()) {
            re.push(rv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'real' values must be numbers".into())
            })? as f32);
            im.push(iv.as_f64().ok_or_else(|| {
                FireError::InvalidArgument("Complex 'imag' values must be numbers".into())
            })? as f32);
        }
        let rt = Tensor::from_f32(&re, &shape, device)?;
        let it = Tensor::from_f32(&im, &shape, device)?;
        complex(&rt, &it)
    }
}

fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let dt_str =
        match spec.get("dtype") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_str().ok_or_else(|| {
                FireError::InvalidArgument("Field 'dtype' must be a string".into())
            })?),
        };
    if matches!(dt_str, Some("complex64" | "complex128")) {
        return make_complex_tensor(spec, device);
    }
    if dt_str == Some("f64") {
        if let Some(arr) = spec.get("data").and_then(Value::as_array) {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} f64 elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(item.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("Tensor data must contain numbers".into())
                })?);
            }
            return Tensor::from_f64(&vals, &shape, device);
        }
    }
    if dt_str == Some("i64") {
        if let Some(arr) = spec
            .get("i32_data")
            .or_else(|| spec.get("data"))
            .and_then(Value::as_array)
        {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} i64 elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument("Integer tensor data must contain integers".into())
                })?);
            }
            return Tensor::from_i64(&vals, &shape, device);
        }
    }
    let t = make_tensor(spec, device, false)?;
    match dt_str {
        None => Ok(t),
        Some(name) => {
            let target = parse_dtype(name)?;
            if t.dtype() == target {
                Ok(t)
            } else {
                t.to_dtype(target)
            }
        }
    }
}

fn tensor_to_i64_vec(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => t.to_i64_vec(),
        DType::I8 => Ok(t.to_i8_vec()?.into_iter().map(i64::from).collect()),
        DType::U8 => Ok(t.to_bytes()?.into_iter().map(i64::from).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer tensor for int_values, got {other}"
        ))),
    }
}

fn canon_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re_raw = real(t)?.to_f64_vec()?;
    let im_raw = imag(t)?.to_f64_vec()?;
    let mut re = Vec::with_capacity(re_raw.len());
    let mut im = Vec::with_capacity(im_raw.len());
    for v in re_raw {
        re.push(canon_f64(v)?);
    }
    for v in im_raw {
        im.push(canon_f64(v)?);
    }
    Ok((re, im))
}

fn canon_complex_json(t: &Tensor) -> FireResult<Value> {
    let (re, im) = canon_complex_parts(t)?;
    Ok(json!({ "real": re, "imag": im }))
}

fn round4_key(v: f64) -> f64 {
    let r = (v * 10_000.0).round_ties_even() / 10_000.0;
    if r.abs() < 1e-9 {
        0.0
    } else {
        r
    }
}

fn sorted_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re_raw = real(t)?.to_f64_vec()?;
    let im_raw = imag(t)?.to_f64_vec()?;
    let mut pairs: Vec<(f64, f64)> = re_raw.into_iter().zip(im_raw).collect();
    pairs.sort_by(|a, b| {
        round4_key(a.0)
            .total_cmp(&round4_key(b.0))
            .then_with(|| round4_key(a.1).total_cmp(&round4_key(b.1)))
    });
    let mut re = Vec::with_capacity(pairs.len());
    let mut im = Vec::with_capacity(pairs.len());
    for (r, i) in pairs {
        re.push(canon_f64(r)?);
        im.push(canon_f64(i)?);
    }
    Ok((re, im))
}

fn real_to_complex(t: &Tensor) -> FireResult<Tensor> {
    if t.dtype().is_complex() {
        return Ok(t.clone());
    }
    let zeros = Tensor::zeros(t.dims(), t.dtype(), t.device())?;
    complex(t, &zeros)
}

fn complex_eye(n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
    let real_dt = dtype.real_dtype();
    let re = Tensor::ones(&[n], real_dt, device)?.diag(0)?;
    let im = Tensor::zeros(&[n, n], real_dt, device)?;
    complex(&re, &im)
}

fn complex_max_abs(t: &Tensor) -> FireResult<f64> {
    if t.numel() == 0 {
        return Ok(0.0);
    }
    let vals = t.abs()?.to_f64_vec()?;
    let mut max_v = 0.0_f64;
    for v in vals {
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        if v > max_v {
            max_v = v;
        }
    }
    Ok(max_v)
}

fn parse_tensor_list_f32(
    payload: &Value,
    key: &str,
    device: Device,
    need_grad: bool,
) -> FireResult<Vec<Tensor>> {
    let arr = req_field(payload, key)?.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("Field '{key}' must be an array of tensors"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for spec in arr {
        let mut t = make_tensor(spec, device, false)?.to_dtype(DType::F32)?;
        if need_grad {
            t = t.detach().with_requires_grad(true);
        }
        out.push(t);
    }
    Ok(out)
}

// ============================================================================
// Top-Level Wave 10 Dispatcher
// ============================================================================

/// Dispatches all 7 Wave 10 (`complementary_math`) contract operations.
pub fn dispatch_comp_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "comp_special_ops" => eval_comp_special_ops(payload, device),
        "comp_windows_ops" => eval_comp_windows_ops(payload, device),
        "comp_distance_search_grid_ops" => eval_comp_distance_search_grid_ops(payload, device),
        "comp_scan_calc_ops" => eval_comp_scan_calc_ops(payload, device),
        "comp_bitwise_layout_ops" => eval_comp_bitwise_layout_ops(payload, device),
        "comp_complex_linalg_ops" => eval_comp_complex_linalg_ops(payload, device),
        "comp_masked_ops" => eval_comp_masked_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown Wave 10 op: {other}"))),
    }
}

// ============================================================================
// 1. comp_special_ops
// ============================================================================

fn eval_comp_special_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "entr" | "expit" | "exp2" | "erfcx" | "ndtr" | "log_ndtr" | "sinc" | "i0" | "i0e"
        | "i1" | "i1e" | "bessel_j0" | "bessel_j1" | "bessel_y0" | "bessel_y1" => {
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = match fn_name {
                "entr" => entr(&x)?,
                "expit" => expit(&x)?,
                "exp2" => exp2(&x)?,
                "erfcx" => erfcx(&x)?,
                "ndtr" => ndtr(&x)?,
                "log_ndtr" => log_ndtr(&x)?,
                "sinc" => sinc(&x)?,
                "i0" => i0(&x)?,
                "i0e" => i0e(&x)?,
                "i1" => i1(&x)?,
                "i1e" => i1e(&x)?,
                "bessel_j0" => bessel_j0(&x)?,
                "bessel_j1" => bessel_j1(&x)?,
                "bessel_y0" => bessel_y0(&x)?,
                _ => bessel_y1(&x)?,
            };
            if opt_bool(payload, "check_nonfinite", false)? {
                let flat = out.to_f32_vec()?;
                let is_neg_inf: Vec<bool> =
                    flat.iter().map(|v| v.is_infinite() && *v < 0.0).collect();
                let is_nan: Vec<bool> = flat.iter().map(|v| v.is_nan()).collect();
                let finite_values: Vec<f64> = flat
                    .iter()
                    .map(|&v| if v.is_finite() { canon_f32(v) } else { 0.0 })
                    .collect();
                return Ok(json!({
                    "shape": out.dims(),
                    "is_neg_inf": is_neg_inf,
                    "is_nan": is_nan,
                    "finite_values": finite_values,
                }));
            }
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "logit" => {
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            let eps = opt_some_f64(payload, "eps")?;
            if let Some(e) = eps {
                if !e.is_finite() || !(0.0..=0.5).contains(&e) {
                    return Err(FireError::InvalidArgument(
                        "logit eps must be in [0, 0.5]".into(),
                    ));
                }
            }
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = logit(&x, eps)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "polygamma" => {
            let n_raw = req_isize(payload, "n")?;
            if n_raw < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "polygamma order n must be >= 0, got {n_raw}"
                )));
            }
            let n = usize::try_from(n_raw).map_err(|_| {
                FireError::InvalidArgument(format!("polygamma order n out of range: {n_raw}"))
            })?;
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = polygamma(n, &x)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "multigammaln" => {
            let p_raw = req_isize(payload, "p")?;
            if p_raw < 1 {
                return Err(FireError::InvalidArgument(format!(
                    "multigammaln p must be >= 1, got {p_raw}"
                )));
            }
            let p = usize::try_from(p_raw).map_err(|_| {
                FireError::InvalidArgument(format!("multigammaln p out of range: {p_raw}"))
            })?;
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = multigammaln(&x, p)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "xlogy" | "xlog1py" => {
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            let mut y =
                make_typed_tensor(req_field(payload, "y")?, device)?.to_dtype(DType::F32)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
                y = y.detach().with_requires_grad(true);
            }
            let out = if fn_name == "xlogy" {
                xlogy(&x, &y)?
            } else {
                xlog1py(&x, &y)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_y".into(), json!(require_grad(&y, "y")?));
            }
            Ok(Value::Object(res))
        }
        "gammainc" | "gammaincc" => {
            let mut a =
                make_typed_tensor(req_field(payload, "a")?, device)?.to_dtype(DType::F32)?;
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            if opt_bool(payload, "grad_a", false)? {
                a = a.detach().with_requires_grad(true);
            }
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = if fn_name == "gammainc" {
                gammainc(&a, &x)?
            } else {
                gammaincc(&a, &x)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "zeta" => {
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            let mut q =
                make_typed_tensor(req_field(payload, "q")?, device)?.to_dtype(DType::F32)?;
            let grad_q = opt_bool(payload, "grad_q", false)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            if grad_q {
                q = q.detach().with_requires_grad(true);
            }
            let out = zeta(&x, &q)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if grad_q {
                weighted_backward(&out)?;
                res.insert("grad_q".into(), json!(require_grad(&q, "q")?));
            }
            Ok(Value::Object(res))
        }
        "chebyshev_t" | "chebyshev_u" | "hermite_h" | "hermite_he" | "laguerre_l"
        | "legendre_p" => {
            let mut x =
                make_typed_tensor(req_field(payload, "x")?, device)?.to_dtype(DType::F32)?;
            let n = make_typed_tensor(req_field(payload, "n")?, device)?.to_dtype(DType::I64)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = match fn_name {
                "chebyshev_t" => chebyshev_polynomial_t(&x, &n)?,
                "chebyshev_u" => chebyshev_polynomial_u(&x, &n)?,
                "hermite_h" => hermite_polynomial_h(&x, &n)?,
                "hermite_he" => hermite_polynomial_he(&x, &n)?,
                "laguerre_l" => laguerre_polynomial_l(&x, &n)?,
                _ => legendre_polynomial_p(&x, &n)?,
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_special_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 2. comp_windows_ops
// ============================================================================

fn eval_comp_windows_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let m_raw = req_isize(payload, "m")?;
    if m_raw < 0 {
        return Err(FireError::InvalidArgument(format!(
            "window length must be >= 0, got {m_raw}"
        )));
    }
    let m = usize::try_from(m_raw)
        .map_err(|_| FireError::InvalidArgument(format!("window length out of range: {m_raw}")))?;
    let sym = opt_bool(payload, "sym", true)?;

    let out = match fn_name {
        "kaiser" => {
            let beta = opt_f64(payload, "beta", 12.0)?;
            signal_window_kaiser(m, beta, sym, DType::F32, device)?
        }
        "kaiser_window" => {
            let periodic = opt_bool(payload, "periodic", true)?;
            let beta = opt_f64(payload, "beta", 12.0)?;
            kaiser_window(m, periodic, beta, DType::F32, device)?
        }
        "gaussian" => {
            let std = opt_f64(payload, "std", 1.0)?;
            signal_window_gaussian(m, std, sym, DType::F32, device)?
        }
        "cosine" => signal_window_cosine(m, sym, DType::F32, device)?,
        "exponential" => {
            let tau = opt_f64(payload, "tau", 1.0)?;
            let center = opt_some_f64(payload, "center")?;
            signal_window_exponential(m, center, tau, sym, DType::F32, device)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown comp_windows_ops fn: {other}"
            )));
        }
    };

    Ok(json!({
        "shape": out.dims(),
        "values": canon_tensor(&out)?,
    }))
}

// ============================================================================
// 3. comp_distance_search_grid_ops
// ============================================================================

fn parse_p_norm(payload: &Value, key: &str, default: f64) -> FireResult<f64> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) if s == "inf" => Ok(f64::INFINITY),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number"))),
    }
}

fn parse_tensordot_dims(val: &Value) -> FireResult<TensordotDims> {
    if let Some(n) = val.as_i64() {
        if n < 0 {
            return Err(FireError::InvalidArgument(format!(
                "tensordot dims count must be >= 0, got {n}"
            )));
        }
        let u = usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("tensordot dims count out of range: {n}"))
        })?;
        return Ok(TensordotDims::Count(u));
    }
    let arr = val.as_array().ok_or_else(|| {
        FireError::InvalidArgument("tensordot dims must be an int or pair of int arrays".into())
    })?;
    if arr.len() != 2 {
        return Err(FireError::InvalidArgument(
            "tensordot dims pair must have length 2".into(),
        ));
    }
    let parse_axes = |item: &Value| -> FireResult<Vec<isize>> {
        let xs = item
            .as_array()
            .ok_or_else(|| FireError::InvalidArgument("tensordot axes must be an array".into()))?;
        let mut out = Vec::with_capacity(xs.len());
        for d in xs {
            let n = d.as_i64().ok_or_else(|| {
                FireError::InvalidArgument("tensordot axis must be an integer".into())
            })?;
            out.push(isize::try_from(n).map_err(|_| {
                FireError::InvalidArgument("tensordot axis out of isize range".into())
            })?);
        }
        Ok(out)
    };
    Ok(TensordotDims::Axes(
        parse_axes(&arr[0])?,
        parse_axes(&arr[1])?,
    ))
}

fn eval_comp_distance_search_grid_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "cdist" => {
            let p = parse_p_norm(payload, "p", 2.0)?;
            if p.is_nan() || p < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "cdist p must be >= 0, got {p}"
                )));
            }
            let mut x1 =
                make_tensor(req_field(payload, "x1")?, device, false)?.to_dtype(DType::F32)?;
            let mut x2 =
                make_tensor(req_field(payload, "x2")?, device, false)?.to_dtype(DType::F32)?;
            if x1.rank() < 2
                || x2.rank() < 2
                || x1.dims()[x1.rank() - 1] != x2.dims()[x2.rank() - 1]
            {
                return Err(FireError::ShapeMismatch(
                    "cdist requires rank >= 2 and matching last dim".into(),
                ));
            }
            if need_grad {
                x1 = x1.detach().with_requires_grad(true);
                x2 = x2.detach().with_requires_grad(true);
            }
            let out = cdist(&x1, &x2, p)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x1".into(), json!(require_grad(&x1, "x1")?));
                res.insert("grad_x2".into(), json!(require_grad(&x2, "x2")?));
            }
            Ok(Value::Object(res))
        }
        "tensordot" => {
            let mut a =
                make_tensor(req_field(payload, "a")?, device, false)?.to_dtype(DType::F32)?;
            let mut b =
                make_tensor(req_field(payload, "b")?, device, false)?.to_dtype(DType::F32)?;
            if need_grad {
                a = a.detach().with_requires_grad(true);
                b = b.detach().with_requires_grad(true);
            }
            let dims = parse_tensordot_dims(req_field(payload, "dims")?)?;
            let out = tensordot(&a, &b, dims)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "einsum_opt" => {
            let eq = req_str(payload, "equation")?;
            let ops = parse_tensor_list_f32(payload, "operands", device, need_grad)?;
            let refs: Vec<&Tensor> = ops.iter().collect();
            let out = Tensor::einsum(eq, &refs)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                let mut grads = Vec::with_capacity(ops.len());
                for (idx, t) in ops.iter().enumerate() {
                    grads.push(require_grad(t, &format!("operands[{idx}]"))?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        "searchsorted" | "bucketize" => {
            let seq = make_tensor(req_field(payload, "boundaries")?, device, false)?
                .to_dtype(DType::F32)?;
            let vals =
                make_tensor(req_field(payload, "values")?, device, false)?.to_dtype(DType::F32)?;
            let right = opt_bool(payload, "right", false)?;
            let out_int32 = opt_bool(payload, "out_int32", false)?;
            let out = if fn_name == "bucketize" {
                bucketize(&vals, &seq, out_int32, right)?
            } else {
                searchsorted(&seq, &vals, out_int32, right)?
            };
            Ok(json!({
                "shape": out.dims(),
                "dtype": if out_int32 { "i32" } else { "i64" },
                "int_values": tensor_to_i64_vec(&out)?,
            }))
        }
        "histc" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let bins_raw = opt_isize(payload, "bins", 100)?;
            if bins_raw <= 0 {
                return Err(FireError::InvalidArgument(format!(
                    "histc bins must be > 0, got {bins_raw}"
                )));
            }
            let bins = usize::try_from(bins_raw).map_err(|_| {
                FireError::InvalidArgument(format!("histc bins out of range: {bins_raw}"))
            })?;
            let lo = opt_f64(payload, "min", 0.0)?;
            let hi = opt_f64(payload, "max", 0.0)?;
            let out = histc(&x, bins, lo, hi)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "histogram" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let density = opt_bool(payload, "density", false)?;
            let weight = match payload.get("weight") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.to_dtype(DType::F32)?),
            };
            let bins_spec = req_field(payload, "bins")?;
            let (hist, edges) = if let Some(b_raw) = bins_spec.as_i64() {
                if b_raw <= 0 {
                    return Err(FireError::InvalidArgument(
                        "histogram bins must be > 0".into(),
                    ));
                }
                let b = usize::try_from(b_raw).map_err(|_| {
                    FireError::InvalidArgument(format!("histogram bins out of range: {b_raw}"))
                })?;
                let range = match payload.get("range") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let arr = v.as_array().ok_or_else(|| {
                            FireError::InvalidArgument(
                                "histogram range must be a 2-element array".into(),
                            )
                        })?;
                        if arr.len() != 2 {
                            return Err(FireError::InvalidArgument(
                                "histogram range must have length 2".into(),
                            ));
                        }
                        let lo = arr[0].as_f64().ok_or_else(|| {
                            FireError::InvalidArgument("histogram range[0] must be a number".into())
                        })?;
                        let hi = arr[1].as_f64().ok_or_else(|| {
                            FireError::InvalidArgument("histogram range[1] must be a number".into())
                        })?;
                        Some((lo, hi))
                    }
                };
                histogram(&x, HistogramBins::Count(b), range, weight.as_ref(), density)?
            } else {
                let edges_in = make_tensor(bins_spec, device, false)?.to_dtype(DType::F32)?;
                histogram(
                    &x,
                    HistogramBins::Edges(&edges_in),
                    None,
                    weight.as_ref(),
                    density,
                )?
            };
            Ok(json!({
                "hist_shape": hist.dims(),
                "hist": canon_tensor(&hist)?,
                "edges": canon_tensor(&edges)?,
            }))
        }
        "isin" => {
            let elems = make_typed_tensor(req_field(payload, "elements")?, device)?;
            let test_elems = make_typed_tensor(req_field(payload, "test_elements")?, device)?;
            let assume_unique = opt_bool(payload, "assume_unique", false)?;
            let invert = opt_bool(payload, "invert", false)?;
            let out = isin(&elems, &test_elems, assume_unique, invert)?;
            Ok(json!({
                "shape": out.dims(),
                "bool_values": out.to_bool_vec()?,
            }))
        }
        "meshgrid" => {
            let ts = parse_tensor_list_f32(payload, "tensors", device, false)?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            let indexing = match opt_str(payload, "indexing", "ij")? {
                "ij" => MeshgridIndexing::Ij,
                "xy" => MeshgridIndexing::Xy,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "meshgrid indexing must be 'ij' or 'xy', got {other}"
                    )));
                }
            };
            let outs = meshgrid(&refs, indexing)?;
            let shapes: Vec<&[usize]> = outs.iter().map(Tensor::dims).collect();
            let mut values = Vec::with_capacity(outs.len());
            for t in &outs {
                values.push(canon_tensor(t)?);
            }
            Ok(json!({
                "shapes": shapes,
                "values": values,
            }))
        }
        "cartesian_prod" => {
            let ts = parse_tensor_list_f32(payload, "tensors", device, false)?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            let out = cartesian_prod(&refs)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "block_diag" => {
            let ts = parse_tensor_list_f32(payload, "tensors", device, need_grad)?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            let out = block_diag(&refs)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                let mut grads = Vec::with_capacity(ts.len());
                for (idx, t) in ts.iter().enumerate() {
                    grads.push(require_grad(t, &format!("tensors[{idx}]"))?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        "vander" => {
            let mut x =
                make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let n_val = match opt_some_isize(payload, "n")? {
                None => None,
                Some(n_raw) => Some(parse_nonneg_usize(n_raw, "n")?),
            };
            let increasing = opt_bool(payload, "increasing", false)?;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = vander(&x, n_val, increasing)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_distance_search_grid_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 4. comp_scan_calc_ops
// ============================================================================

fn eval_comp_scan_calc_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "cummax" | "cummin" => {
            let mut x =
                make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let (vals, idxs) = if fn_name == "cummax" {
                cummax(&x, dim)?
            } else {
                cummin(&x, dim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(vals.dims()));
            res.insert("values".into(), json!(canon_tensor(&vals)?));
            res.insert("indices".into(), json!(tensor_to_i64_vec(&idxs)?));
            if need_grad {
                weighted_backward(&vals)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "logcumsumexp" => {
            let mut x =
                make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = logcumsumexp(&x, dim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "diff" => {
            let mut x =
                make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let n_raw = opt_isize(payload, "n", 1)?;
            if n_raw < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "diff n must be >= 0, got {n_raw}"
                )));
            }
            let n = usize::try_from(n_raw)
                .map_err(|_| FireError::InvalidArgument(format!("diff n out of range: {n_raw}")))?;
            let dim = validate_dim(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
            let prepend = match payload.get("prepend") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.to_dtype(DType::F32)?),
            };
            let append = match payload.get("append") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.to_dtype(DType::F32)?),
            };
            if need_grad {
                x = x.detach().with_requires_grad(true);
            }
            let out = diff(&x, n, dim, prepend.as_ref(), append.as_ref())?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "trapezoid" | "cumulative_trapezoid" => {
            let mut y =
                make_tensor(req_field(payload, "y")?, device, false)?.to_dtype(DType::F32)?;
            let dim = validate_dim(opt_isize(payload, "dim", -1)?, y.rank())? as isize;
            let mut x = match payload.get("x") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_tensor(spec, device, false)?.to_dtype(DType::F32)?),
            };
            let dx = opt_f64(payload, "dx", 1.0)?;
            if need_grad {
                y = y.detach().with_requires_grad(true);
                x = x.map(|t| t.detach().with_requires_grad(true));
            }
            let out = if fn_name == "trapezoid" {
                trapezoid(&y, x.as_ref(), dx, dim)?
            } else {
                cumulative_trapezoid(&y, x.as_ref(), dx, dim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_y".into(), json!(require_grad(&y, "y")?));
                if let Some(xt) = &x {
                    if let Some(gx) = xt.grad() {
                        res.insert("grad_x".into(), json!(canon_tensor(&gx)?));
                    }
                }
            }
            Ok(Value::Object(res))
        }
        "hypot" | "copysign" | "nextafter" | "heaviside" => {
            let mut a =
                make_tensor(req_field(payload, "a")?, device, false)?.to_dtype(DType::F32)?;
            let mut b =
                make_tensor(req_field(payload, "b")?, device, false)?.to_dtype(DType::F32)?;
            if need_grad {
                a = a.detach().with_requires_grad(true);
                b = b.detach().with_requires_grad(true);
            }
            let out = match fn_name {
                "hypot" => hypot(&a, &b)?,
                "copysign" => copysign(&a, &b)?,
                "nextafter" => nextafter(&a, &b)?,
                _ => heaviside(&a, &b)?,
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "frexp" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let (mant, exp) = frexp(&x)?;
            Ok(json!({
                "shape": mant.dims(),
                "mantissa": canon_tensor(&mant)?,
                "exponent": tensor_to_i64_vec(&exp)?,
            }))
        }
        "ldexp" => {
            let mut a =
                make_tensor(req_field(payload, "a")?, device, false)?.to_dtype(DType::F32)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?.to_dtype(DType::I32)?;
            if need_grad {
                a = a.detach().with_requires_grad(true);
            }
            let out = ldexp(&a, &b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_scan_calc_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 5. comp_bitwise_layout_ops
// ============================================================================

fn eval_comp_bitwise_layout_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "gcd"
        | "lcm"
        | "bitwise_and"
        | "bitwise_or"
        | "bitwise_xor"
        | "bitwise_left_shift"
        | "bitwise_right_shift" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let out = match fn_name {
                "gcd" => gcd(&a, &b)?,
                "lcm" => lcm(&a, &b)?,
                "bitwise_and" => bitwise_and(&a, &b)?,
                "bitwise_or" => bitwise_or(&a, &b)?,
                "bitwise_xor" => bitwise_xor(&a, &b)?,
                "bitwise_left_shift" => bitwise_left_shift(&a, &b)?,
                _ => bitwise_right_shift(&a, &b)?,
            };
            if out.dtype() == DType::Bool {
                Ok(json!({
                    "shape": out.dims(),
                    "bool_values": out.to_bool_vec()?,
                }))
            } else {
                Ok(json!({
                    "shape": out.dims(),
                    "int_values": tensor_to_i64_vec(&out)?,
                }))
            }
        }
        "bitwise_not" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let out = bitwise_not(&a)?;
            if out.dtype() == DType::Bool {
                Ok(json!({
                    "shape": out.dims(),
                    "bool_values": out.to_bool_vec()?,
                }))
            } else {
                Ok(json!({
                    "shape": out.dims(),
                    "int_values": tensor_to_i64_vec(&out)?,
                }))
            }
        }
        "hstack" | "vstack" | "dstack" | "column_stack" => {
            let ts = parse_tensor_list_f32(payload, "tensors", device, false)?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            let out = match fn_name {
                "hstack" => hstack(&refs)?,
                "vstack" => vstack(&refs)?,
                "dstack" => dstack(&refs)?,
                _ => column_stack(&refs)?,
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "tensor_split" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let dim = validate_dim(opt_isize(payload, "dim", 0)?, x.rank())? as isize;
            let spec = req_field(payload, "indices_or_sections")?;
            let outs = if let Some(sec_raw) = spec.as_i64() {
                if sec_raw <= 0 {
                    return Err(FireError::InvalidArgument(
                        "tensor_split sections must be > 0".into(),
                    ));
                }
                let sec = usize::try_from(sec_raw).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "tensor_split sections out of range: {sec_raw}"
                    ))
                })?;
                tensor_split(&x, TensorSplitSpec::Sections(sec), dim)?
            } else if let Some(arr) = spec.as_array() {
                let mut indices = Vec::with_capacity(arr.len());
                for item in arr {
                    let v = item.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("tensor_split index must be an integer".into())
                    })?;
                    indices.push(isize::try_from(v).map_err(|_| {
                        FireError::InvalidArgument("tensor_split index out of isize range".into())
                    })?);
                }
                tensor_split(&x, TensorSplitSpec::Indices(&indices), dim)?
            } else {
                return Err(FireError::InvalidArgument(
                    "tensor_split indices_or_sections must be an int or int array".into(),
                ));
            };
            let shapes: Vec<&[usize]> = outs.iter().map(Tensor::dims).collect();
            let mut values = Vec::with_capacity(outs.len());
            for t in &outs {
                values.push(canon_tensor(t)?);
            }
            Ok(json!({
                "shapes": shapes,
                "values": values,
            }))
        }
        "rot90" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
            let k = opt_i64(payload, "k", 1)?;
            let dims: [isize; 2] = match payload.get("dims") {
                None | Some(Value::Null) => [0, 1],
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| {
                        FireError::InvalidArgument("rot90 dims must be an array".into())
                    })?;
                    if arr.len() != 2 {
                        return Err(FireError::InvalidArgument(
                            "rot90 requires two distinct dims".into(),
                        ));
                    }
                    let d0 = arr[0].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("rot90 dims[0] must be an integer".into())
                    })?;
                    let d1 = arr[1].as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("rot90 dims[1] must be an integer".into())
                    })?;
                    [
                        isize::try_from(d0).map_err(|_| {
                            FireError::InvalidArgument("rot90 dims[0] out of range".into())
                        })?,
                        isize::try_from(d1).map_err(|_| {
                            FireError::InvalidArgument("rot90 dims[1] out of range".into())
                        })?,
                    ]
                }
            };
            let r0 = validate_dim(dims[0], x.rank())?;
            let r1 = validate_dim(dims[1], x.rank())?;
            if r0 == r1 {
                return Err(FireError::InvalidArgument(
                    "rot90 requires two distinct dims".into(),
                ));
            }
            let out = rot90(&x, k, dims)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "broadcast_tensors" => {
            let ts = parse_tensor_list_f32(payload, "tensors", device, false)?;
            let refs: Vec<&Tensor> = ts.iter().collect();
            let outs = broadcast_tensors(&refs)?;
            let shapes: Vec<&[usize]> = outs.iter().map(Tensor::dims).collect();
            let mut values = Vec::with_capacity(outs.len());
            for t in &outs {
                values.push(canon_tensor(t)?);
            }
            Ok(json!({
                "shapes": shapes,
                "values": values,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_bitwise_layout_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 6. comp_complex_linalg_ops
// ============================================================================

fn eval_comp_complex_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "eig" | "eigvals" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            if a.rank() < 2 || a.dims()[a.rank() - 1] != a.dims()[a.rank() - 2] {
                return Err(FireError::ShapeMismatch(
                    "eig requires square matrix with rank >= 2".into(),
                ));
            }
            if fn_name == "eigvals" {
                let w = eigvals(&a)?;
                let (re, im) = sorted_complex_parts(&w)?;
                return Ok(json!({
                    "shape": w.dims(),
                    "real": re,
                    "imag": im,
                }));
            }
            let (w, v) = eig(&a)?;
            let a_c = real_to_complex(&a)?;
            let lhs = a_c.matmul(&v)?;
            let rhs = v.mul(&w.unsqueeze(-2)?)?;
            let residual = if a.numel() > 0 {
                complex_max_abs(&lhs.sub(&rhs)?)?
            } else {
                0.0
            };
            let (re, im) = sorted_complex_parts(&w)?;
            Ok(json!({
                "w_shape": w.dims(),
                "v_shape": v.dims(),
                "eigvals": {
                    "real": re,
                    "imag": im,
                },
                "residual_ok": residual < 1e-3,
            }))
        }
        "complex_matmul" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let b = make_complex_tensor(req_field(payload, "b")?, device)?;
            let out = a.matmul(&b)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_cholesky" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let upper = opt_bool(payload, "upper", false)?;
            let out = a.cholesky(upper)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_solve" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let b = make_complex_tensor(req_field(payload, "b")?, device)?;
            let out = a.solve(&b)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_inv" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let out = a.inv()?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_det_slogdet" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let d = a.det()?;
            let (sign, logabs) = a.slogdet()?;
            Ok(json!({
                "det": canon_complex_json(&d)?,
                "sign": canon_complex_json(&sign)?,
                "logabsdet": canon_tensor(&logabs)?,
            }))
        }
        "complex_qr" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (q, r) = a.qr(QrMode::Reduced)?;
            let rec_err = complex_max_abs(&q.matmul(&r)?.sub(&a)?)?;
            let qh_q = q.conj()?.transpose(-2, -1)?.matmul(&q)?;
            let k = q.dims()[q.rank() - 1];
            let eye = complex_eye(k, q.dtype(), device)?.expand(qh_q.dims())?;
            let ortho_err = complex_max_abs(&qh_q.sub(&eye)?)?;
            Ok(json!({
                "q_shape": q.dims(),
                "r_shape": r.dims(),
                "recon_ok": rec_err < 1e-3,
                "unitary_ok": ortho_err < 1e-3,
            }))
        }
        "complex_svd" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (u, s, vh) = a.svd(false)?;
            let s_c = real_to_complex(&s)?;
            let rec = u.mul(&s_c.unsqueeze(-2)?)?.matmul(&vh)?;
            let rec_err = complex_max_abs(&rec.sub(&a)?)?;
            Ok(json!({
                "u_shape": u.dims(),
                "s_shape": s.dims(),
                "vh_shape": vh.dims(),
                "singular_values": canon_tensor(&s)?,
                "recon_ok": rec_err < 1e-3,
            }))
        }
        "complex_eigh" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (w, v) = a.eigh('L')?;
            let w_c = real_to_complex(&w)?;
            let lhs = a.matmul(&v)?;
            let rhs = v.mul(&w_c.unsqueeze(-2)?)?;
            let rec_err = complex_max_abs(&lhs.sub(&rhs)?)?;
            Ok(json!({
                "w_shape": w.dims(),
                "v_shape": v.dims(),
                "eigenvalues": canon_tensor(&w)?,
                "recon_ok": rec_err < 1e-3,
            }))
        }
        "complex_pinv_norm" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let pinv = a.pinv(None, None, None)?;
            let fnorm = a.matrix_norm(MatrixNormOrd::Fro, (-2, -1), false)?;
            let cond_val = a.cond(None)?;
            Ok(json!({
                "pinv": canon_complex_json(&pinv)?,
                "fro_norm": canon_tensor(&fnorm)?,
                "cond": canon_tensor(&cond_val)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_complex_linalg_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 7. comp_masked_ops
// ============================================================================

fn eval_comp_masked_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let mut x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
    let mask = make_tensor(req_field(payload, "mask")?, device, false)?.to_dtype(DType::Bool)?;
    if x.shape() != mask.shape() {
        let _ = Shape::broadcast(x.shape(), mask.shape())?;
    }
    let dim = validate_dim(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
    let keepdim = opt_bool(payload, "keepdim", false)?;
    let need_grad = opt_bool(payload, "grad", false)?;
    if need_grad {
        x = x.detach().with_requires_grad(true);
    }

    if fn_name == "masked_tensor_add_sum" {
        let y = make_tensor(req_field(payload, "y")?, device, false)?.to_dtype(DType::F32)?;
        let mask2 =
            make_tensor(req_field(payload, "mask2")?, device, false)?.to_dtype(DType::Bool)?;
        let mt1 = masked_tensor(x, mask)?;
        let mt2 = masked_tensor(y, mask2)?;
        let out_mt = mt1.add(&mt2)?.sum(&[dim], false)?;
        return Ok(json!({
            "shape": out_mt.data().dims(),
            "data": canon_tensor(out_mt.data())?,
            "mask": out_mt.mask().to_bool_vec()?,
        }));
    }

    let out = match fn_name {
        "sum" => masked_sum(&x, &[dim], keepdim, Some(&mask))?,
        "prod" => masked_prod(&x, &[dim], keepdim, Some(&mask))?,
        "mean" => masked_mean(&x, &[dim], keepdim, Some(&mask))?,
        "amax" => masked_amax(&x, &[dim], keepdim, Some(&mask))?,
        "amin" => masked_amin(&x, &[dim], keepdim, Some(&mask))?,
        "logsumexp" => masked_logsumexp(&x, &[dim], keepdim, Some(&mask))?,
        "var" => {
            let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
            masked_var(&x, &[dim], corr, keepdim, Some(&mask))?
        }
        "std" => {
            let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
            masked_std(&x, &[dim], corr, keepdim, Some(&mask))?
        }
        "norm" => {
            let ord_v = opt_f64(payload, "ord", 2.0)?;
            masked_norm(&x, ord_v, &[dim], keepdim, Some(&mask))?
        }
        "softmax" => masked_softmax(&x, dim, Some(&mask))?,
        "log_softmax" => masked_log_softmax(&x, dim, Some(&mask))?,
        "softmin" => masked_softmin(&x, dim, Some(&mask))?,
        "normalize" => {
            let ord_v = opt_f64(payload, "ord", 2.0)?;
            masked_normalize(&x, ord_v, dim, 1e-12, Some(&mask))?
        }
        "cumsum" => masked_cumsum(&x, dim, Some(&mask))?,
        "cumprod" => masked_cumprod(&x, dim, Some(&mask))?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown comp_masked_ops fn: {other}"
            )));
        }
    };

    if opt_bool(payload, "check_nonfinite", false)? {
        let flat = out.to_f32_vec()?;
        let is_nan: Vec<bool> = flat.iter().map(|v| v.is_nan()).collect();
        let is_neg_inf: Vec<bool> = flat.iter().map(|v| v.is_infinite() && *v < 0.0).collect();
        let is_pos_inf: Vec<bool> = flat.iter().map(|v| v.is_infinite() && *v > 0.0).collect();
        let finite_values: Vec<f64> = flat
            .iter()
            .map(|&v| if v.is_finite() { canon_f32(v) } else { 0.0 })
            .collect();
        return Ok(json!({
            "shape": out.dims(),
            "is_nan": is_nan,
            "is_neg_inf": is_neg_inf,
            "is_pos_inf": is_pos_inf,
            "finite_values": finite_values,
        }));
    }

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if need_grad {
        weighted_backward(&out)?;
        res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
    }
    Ok(Value::Object(res))
}
