#![forbid(unsafe_code)]
//! Wave 11 (`dropin_completeness`) HTTP/CLI parity evaluator handling all 7 `dropin_*` ops
//! matching `scripts/pytorch_oracle_dropin_ops.py` 1-to-1:
//! - `dropin_ergonomics_ops`
//! - `dropin_stats_math_ops`
//! - `dropin_scatter_blas_ops`
//! - `dropin_linalg_ops`
//! - `dropin_tails_ops`
//! - `dropin_nn_optim_ops`
//! - `dropin_dist_sparse_ops`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use fire_backend::{QuantileInterp, ReductionMode, ScatterReduceMode, SegmentReduceMode};
use fire_distributions::{
    AffineTransform, AnyTransform, Binomial, Cauchy, Chi2, Distribution, ExpTransform, Geometric,
    HalfCauchy, HalfNormal, Independent, LogNormal, MixtureSameFamily, NegativeBinomial, Normal,
    Pareto, Poisson, StudentT, TransformedDistribution, VonMises, Weibull,
};
use fire_nn::{load_checkpoint, save_checkpoint, CheckpointValue};
use fire_optim::{
    ASGDConfig, Adamax, AdamaxConfig, AnyScheduler, ChainedScheduler, ConstantLR,
    CosineAnnealingWarmRestarts, CyclicLR, ExponentialLR, LinearLR, MultiplicativeLR, Rprop,
    RpropConfig, SequentialLR, ASGD,
};
use fire_sparse::{
    sparse_softmax, spdiags, spsolve, SparseCooTensor, SparseCscTensor, SparseCsrTensor,
};
use fire_tensor::masked::MaskedTensor;
use fire_tensor::ops::complex_fft::{complex, imag, real, FftNorm};
use fire_tensor::ops::dropin_factories_pred::{eye, logspace, tril_indices, triu_indices};
use fire_tensor::ops::linalg_dropin::{
    cholesky_solve, geqrf, linalg_cholesky_ex, linalg_householder_product, linalg_ldl_factor,
    linalg_ldl_solve, linalg_matrix_exp, linalg_matrix_power, linalg_matrix_rank, linalg_multi_dot,
    linalg_norm, linalg_solve_ex, linalg_tensorinv, linalg_tensorsolve, linalg_vecdot, svd_lowrank,
};
use fire_tensor::ops::special_fft_masked_dropin::{
    airy_ai, chebyshev_polynomial_v, chebyshev_polynomial_w, hfft2, hfftn, ihfft2, ihfftn,
    masked_logaddexp, masked_median, modified_bessel_i0, modified_bessel_i1, modified_bessel_k0,
    modified_bessel_k1, scaled_modified_bessel_k0, scaled_modified_bessel_k1,
    shifted_chebyshev_polynomial_t, shifted_chebyshev_polynomial_u, shifted_chebyshev_polynomial_v,
    shifted_chebyshev_polynomial_w, signal_window_general_cosine, signal_window_general_hamming,
    signal_window_nuttall, spherical_bessel_j0,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Number, Value};

use super::{
    make_tensor, opt_bool, opt_f64, opt_isize, opt_some_isize, parse_shape, req_field, req_isize,
    req_str,
};

static CKPT_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup guard ensuring temporary checkpoint files are always removed.
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

// ============================================================================
// Shared Parsing, Canonicalization & Autograd Helpers
// ============================================================================

#[inline]
fn canon_f64_raw(v: f64) -> f64 {
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    if r.abs() < 1e-6 {
        0.0
    } else {
        r
    }
}

fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    Ok(canon_f64_raw(v))
}

fn extract_f64_values(t: &Tensor) -> FireResult<Vec<f64>> {
    match t.dtype() {
        DType::F64 => t.to_f64_vec(),
        DType::I64 => Ok(t.to_i64_vec()?.into_iter().map(|v| v as f64).collect()),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(f64::from).collect()),
        DType::Bool => Ok(t
            .to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect()),
        _ => Ok(t.to_f32_vec()?.into_iter().map(f64::from).collect()),
    }
}

fn canon_float_vec(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = extract_f64_values(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

fn canon_nonfinite(t: &Tensor) -> FireResult<Vec<Value>> {
    if t.dtype() == DType::Bool {
        return Ok(t.to_bool_vec()?.into_iter().map(Value::Bool).collect());
    }
    let vals = extract_f64_values(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if v.is_nan() {
            out.push(Value::String("nan".to_string()));
        } else if v.is_infinite() {
            out.push(Value::String(
                if v.is_sign_positive() { "inf" } else { "-inf" }.to_string(),
            ));
        } else {
            let rounded = canon_f64_raw(v);
            let num = Number::from_f64(rounded).ok_or_else(|| {
                FireError::BackendError(format!("Failed to encode JSON float {rounded}"))
            })?;
            out.push(Value::Number(num));
        }
    }
    Ok(out)
}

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

fn to_bool_values(t: &Tensor) -> FireResult<Vec<bool>> {
    if t.dtype() == DType::Bool {
        t.to_bool_vec()
    } else {
        t.to_dtype(DType::Bool)?.to_bool_vec()
    }
}

fn scalar_i64(t: &Tensor) -> FireResult<i64> {
    let vals = to_i64_values(t)?;
    vals.first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Expected non-empty scalar integer tensor".into()))
}

fn max_abs_canon(t: &Tensor) -> FireResult<f64> {
    let vals = extract_f64_values(t)?;
    let mut max_v = 0.0f64;
    for v in vals {
        let a = v.abs();
        if a.is_nan() {
            return Err(FireError::BackendError(
                "Non-finite NaN encountered in residual norm".into(),
            ));
        }
        if a > max_v {
            max_v = a;
        }
    }
    canon_f64(max_v)
}

/// Seed `91.0` deterministic weighted loss matching `pytorch_oracle_dropin_ops.py::_weighted_loss`.
///
/// Crucially returns `out` unchanged for 0-D scalars to match PyTorch's `if out.ndim == 0: return out`.
fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let numel = out.numel();
    let w = if out.dtype() == DType::F64 {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin());
        }
        Tensor::from_f64(&vals, out.dims(), out.device())?
    } else {
        let mut vals = Vec::with_capacity(numel);
        for i in 0..numel {
            vals.push(((i + 1) as f64 * 0.37 + 91.0 * 1.13).sin() as f32);
        }
        let wf = Tensor::from_f32(&vals, out.dims(), out.device())?;
        if wf.dtype() == out.dtype() {
            wf
        } else {
            wf.to_dtype(out.dtype())?
        }
    };
    out.mul(&w)?.sum_dims(&[], false)
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_float_vec(&g)
}

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

fn req_i64(obj: &Value, key: &str) -> FireResult<i64> {
    req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer")))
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

fn parse_nonneg_usize(val: isize, name: &str) -> FireResult<usize> {
    if val < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' must be >= 0, got {val}"
        )));
    }
    usize::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of usize range")))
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

fn parse_float_item(v: &Value, label: &str) -> FireResult<f64> {
    if let Some(s) = v.as_str() {
        return match s {
            "nan" | "NaN" => Ok(f64::NAN),
            "inf" | "+inf" | "Inf" => Ok(f64::INFINITY),
            "-inf" | "-Inf" => Ok(f64::NEG_INFINITY),
            _ => s.parse::<f64>().map_err(|_| {
                FireError::InvalidArgument(format!("{label}: invalid float string '{s}'"))
            }),
        };
    }
    v.as_f64().ok_or_else(|| {
        FireError::InvalidArgument(format!("{label}: expected number or special float string"))
    })
}

fn make_complex_tensor(spec: &Value, dt: &str, device: Device) -> FireResult<Tensor> {
    let shape = parse_shape(req_field(spec, "shape")?)?;
    let numel = checked_numel(&shape)?;
    let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
    })?;
    let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument("Complex spec requires matching real and imag lists".into())
    })?;
    if re_arr.len() != im_arr.len() {
        return Err(FireError::InvalidArgument(
            "Complex spec requires matching real and imag lists".into(),
        ));
    }
    if re_arr.len() != numel {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {numel} complex elements, got {}",
            re_arr.len()
        )));
    }
    if dt == "complex128" {
        let mut re_vals = Vec::with_capacity(numel);
        let mut im_vals = Vec::with_capacity(numel);
        for item in re_arr {
            re_vals.push(parse_float_item(item, "complex real")?);
        }
        for item in im_arr {
            im_vals.push(parse_float_item(item, "complex imag")?);
        }
        let re_t = Tensor::from_f64(&re_vals, &shape, device)?;
        let im_t = Tensor::from_f64(&im_vals, &shape, device)?;
        complex(&re_t, &im_t)
    } else {
        let mut re_vals = Vec::with_capacity(numel);
        let mut im_vals = Vec::with_capacity(numel);
        for item in re_arr {
            re_vals.push(parse_float_item(item, "complex real")? as f32);
        }
        for item in im_arr {
            im_vals.push(parse_float_item(item, "complex imag")? as f32);
        }
        let re_t = Tensor::from_f32(&re_vals, &shape, device)?;
        let im_t = Tensor::from_f32(&im_vals, &shape, device)?;
        complex(&re_t, &im_t)
    }
}

fn make_typed_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    let dt_opt = match spec.get("dtype") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| FireError::DTypeMismatch("Field 'dtype' must be a string".into()))?,
        ),
    };

    if let Some(dt @ ("complex64" | "complex128")) = dt_opt {
        return make_complex_tensor(spec, dt, device);
    }

    let mut t = if let Some(arr) = spec.get("data").and_then(Value::as_array) {
        if arr.iter().any(Value::is_string) {
            let shape = parse_shape(req_field(spec, "shape")?)?;
            let numel = checked_numel(&shape)?;
            if arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} elements, got {}",
                    arr.len()
                )));
            }
            let mut vals = Vec::with_capacity(numel);
            for item in arr {
                vals.push(parse_float_item(item, "data")? as f32);
            }
            Tensor::from_f32(&vals, &shape, device)?
        } else {
            make_tensor(spec, device, false)?
        }
    } else {
        make_tensor(spec, device, false)?
    };

    if let Some(dt_str) = dt_opt {
        let target = parse_dtype(dt_str)?;
        if t.dtype() != target {
            t = t.to_dtype(target)?;
        }
    }
    Ok(t)
}

fn parse_signed_array(val: &Value, name: &str) -> FireResult<Vec<isize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{name}' elements must be integers"))
        })?;
        out.push(isize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Field '{name}' element {n} out of isize range"))
        })?);
    }
    Ok(out)
}

fn parse_opt_validated_dims(
    payload: &Value,
    key: &str,
    rank: usize,
) -> FireResult<Option<Vec<isize>>> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut dims = Vec::with_capacity(arr.len());
            for item in arr {
                let d_raw = item.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
                })?;
                let d_isize = isize::try_from(d_raw).map_err(|_| {
                    FireError::InvalidArgument(format!("Field '{key}' element out of range"))
                })?;
                let resolved = validate_dim(d_isize, rank)?;
                dims.push(resolved as isize);
            }
            Ok(Some(dims))
        }
        Some(_) => Err(FireError::InvalidArgument(format!(
            "Field '{key}' must be an array of integers"
        ))),
    }
}

fn parse_usize_fixed<const N: usize>(val: &Value, name: &str) -> FireResult<[usize; N]> {
    if let Some(n) = val.as_i64() {
        let u = parse_nonneg_usize(
            isize::try_from(n)
                .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of range")))?,
            name,
        )?;
        return Ok([u; N]);
    }
    let arr = val.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "Field '{name}' must be a non-negative integer or {N}-element array"
        ))
    })?;
    if arr.len() != N {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' expected {N} elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0usize; N];
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{name}' elements must be integers"))
        })?;
        *slot = parse_nonneg_usize(
            isize::try_from(n)
                .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of range")))?,
            name,
        )?;
    }
    Ok(out)
}

fn parse_opt_usize_fixed<const N: usize>(
    payload: &Value,
    key: &str,
) -> FireResult<Option<[usize; N]>> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(parse_usize_fixed::<N>(v, key)?)),
    }
}

fn parse_quantile_interp(name: &str) -> FireResult<QuantileInterp> {
    match name {
        "linear" => Ok(QuantileInterp::Linear),
        "lower" => Ok(QuantileInterp::Lower),
        "higher" => Ok(QuantileInterp::Higher),
        "midpoint" => Ok(QuantileInterp::Midpoint),
        "nearest" => Ok(QuantileInterp::Nearest),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported quantile interpolation '{other}'"
        ))),
    }
}

fn parse_scatter_reduce_mode(name: &str) -> FireResult<ScatterReduceMode> {
    match name {
        "sum" => Ok(ScatterReduceMode::Sum),
        "prod" => Ok(ScatterReduceMode::Prod),
        "mean" => Ok(ScatterReduceMode::Mean),
        "amax" => Ok(ScatterReduceMode::Amax),
        "amin" => Ok(ScatterReduceMode::Amin),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported scatter_reduce mode: {other}"
        ))),
    }
}

fn parse_segment_reduce_mode(name: &str) -> FireResult<SegmentReduceMode> {
    match name {
        "sum" => Ok(SegmentReduceMode::Sum),
        "prod" => Ok(SegmentReduceMode::Prod),
        "mean" => Ok(SegmentReduceMode::Mean),
        "max" => Ok(SegmentReduceMode::Max),
        "min" => Ok(SegmentReduceMode::Min),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported segment_reduce mode: {other}"
        ))),
    }
}

fn parse_fft_norm(name: &str) -> FireResult<FftNorm> {
    match name {
        "backward" => Ok(FftNorm::Backward),
        "forward" => Ok(FftNorm::Forward),
        "ortho" => Ok(FftNorm::Ortho),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported FFT norm '{other}'"
        ))),
    }
}

fn parse_reduction_mode(name: &str) -> FireResult<ReductionMode> {
    match name {
        "none" => Ok(ReductionMode::None),
        "mean" => Ok(ReductionMode::Mean),
        "sum" => Ok(ReductionMode::Sum),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported reduction mode '{other}'"
        ))),
    }
}

fn parse_scalar_or_tensor(val: &Value, like_dtype: DType, device: Device) -> FireResult<Tensor> {
    if val.is_object() {
        return make_typed_tensor(val, device);
    }
    let num = val.as_f64().ok_or_else(|| {
        FireError::InvalidArgument("Expected scalar number or tensor spec".into())
    })?;
    Tensor::full_with_dtype(&[], num, like_dtype, device)
}

// ============================================================================
// Op 1: dropin_ergonomics_ops
// ============================================================================

fn eval_dropin_ergonomics_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "eye" => {
            let n = req_isize(payload, "n")?;
            let m = opt_some_isize(payload, "m")?.unwrap_or(n);
            if n < 0 || m < 0 {
                return Err(FireError::InvalidArgument(
                    "eye dimensions must be non-negative".into(),
                ));
            }
            let out = eye(n as usize, Some(m as usize), DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "logspace" => {
            let steps = req_isize(payload, "steps")?;
            if steps < 0 {
                return Err(FireError::InvalidArgument(
                    "logspace steps must be non-negative".into(),
                ));
            }
            let start = req_f64(payload, "start")?;
            let end = req_f64(payload, "end")?;
            let base = opt_f64(payload, "base", 10.0)?;
            let out = logspace(start, end, steps as usize, base, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "tril_indices" | "triu_indices" => {
            let row = req_isize(payload, "row")?;
            let col = req_isize(payload, "col")?;
            let offset = opt_isize(payload, "offset", 0)?;
            if row < 0 || col < 0 {
                return Err(FireError::InvalidArgument(
                    "row and col must be non-negative".into(),
                ));
            }
            let out = if fn_name == "tril_indices" {
                tril_indices(row as usize, col as usize, offset, DType::I64, device)?
            } else {
                triu_indices(row as usize, col as usize, offset, DType::I64, device)?
            };
            Ok(json!({ "shape": out.dims(), "values": to_i64_values(&out)? }))
        }
        "diag_embed" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let offset = opt_isize(payload, "offset", 0)?;
            let dim1 = opt_isize(payload, "dim1", -2)?;
            let dim2 = opt_isize(payload, "dim2", -1)?;
            let out = x.diag_embed(offset, dim1, dim2)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "diagflat" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let offset = opt_isize(payload, "offset", 0)?;
            let out = x.diagflat(offset)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "unravel_index" => {
            let idx =
                make_typed_tensor(req_field(payload, "indices")?, device)?.to_dtype(DType::I64)?;
            let raw_shape =
                parse_signed_array(req_field(payload, "target_shape")?, "target_shape")?;
            let mut shape = Vec::with_capacity(raw_shape.len());
            for d in raw_shape {
                if d <= 0 {
                    return Err(FireError::InvalidArgument(
                        "target_shape dimensions must be > 0".into(),
                    ));
                }
                shape.push(d as usize);
            }
            let coords = idx.unravel_index(&shape)?;
            let coord_shape = coords
                .first()
                .map(|c| c.dims().to_vec())
                .unwrap_or_default();
            let mut coords_json = Vec::with_capacity(coords.len());
            for c in &coords {
                coords_json.push(to_i64_values(c)?);
            }
            Ok(json!({ "coords": coords_json, "shape": coord_shape }))
        }
        "allclose" | "isclose" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let rtol = opt_f64(payload, "rtol", 1e-5)?;
            let atol = opt_f64(payload, "atol", 1e-8)?;
            let eq_nan = opt_bool(payload, "equal_nan", false)?;
            if fn_name == "allclose" {
                let res = a.allclose(&b, rtol, atol, eq_nan)?;
                Ok(json!({ "result": res }))
            } else {
                let out = a.isclose(&b, rtol, atol, eq_nan)?;
                Ok(json!({ "shape": out.dims(), "values": to_bool_values(&out)? }))
            }
        }
        "equal" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            Ok(json!({ "result": a.tensor_equal(&b)? }))
        }
        "isfinite" | "isposinf" | "isneginf" | "signbit" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match fn_name {
                "isfinite" => x.isfinite()?,
                "isposinf" => x.isposinf()?,
                "isneginf" => x.isneginf()?,
                _ => x.signbit()?,
            };
            Ok(json!({ "shape": out.dims(), "values": to_bool_values(&out)? }))
        }
        "sgn" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = x.sgn()?;
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                Ok(json!({ "shape": out.dims(), "real": re, "imag": im }))
            } else {
                Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
            }
        }
        "logical_xor" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let out = a.logical_xor(&b)?;
            Ok(json!({ "shape": out.dims(), "values": to_bool_values(&out)? }))
        }
        "checkpoint_roundtrip" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let meta = opt_str(payload, "meta", "wave11")?;

            let seq = CKPT_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "fire_eval_dropin_ckpt_{}_{}.safetensors",
                std::process::id(),
                seq
            ));
            let guard = TempFileGuard(tmp_path);

            let mut bundle = BTreeMap::new();
            bundle.insert(
                "meta".to_string(),
                CheckpointValue::String(meta.to_string()),
            );
            bundle.insert("a".to_string(), CheckpointValue::Tensor(a));
            bundle.insert("b".to_string(), CheckpointValue::Tensor(b));
            save_checkpoint(&guard.0, &CheckpointValue::Map(bundle))?;

            let loaded = load_checkpoint(&guard.0, Some(device))?;
            let mut map = match loaded {
                CheckpointValue::Map(m) => m,
                _ => {
                    return Err(FireError::BackendError(
                        "checkpoint_roundtrip: expected Map root after load".into(),
                    ))
                }
            };
            let loaded_meta = match map.remove("meta") {
                Some(CheckpointValue::String(s)) => s,
                _ => {
                    return Err(FireError::BackendError(
                        "checkpoint_roundtrip: missing String 'meta' after load".into(),
                    ))
                }
            };
            let loaded_a = match map.remove("a") {
                Some(CheckpointValue::Tensor(t)) => t,
                _ => {
                    return Err(FireError::BackendError(
                        "checkpoint_roundtrip: missing Tensor 'a' after load".into(),
                    ))
                }
            };
            let loaded_b = match map.remove("b") {
                Some(CheckpointValue::Tensor(t)) => t,
                _ => {
                    return Err(FireError::BackendError(
                        "checkpoint_roundtrip: missing Tensor 'b' after load".into(),
                    ))
                }
            };

            let sum_a: f64 = extract_f64_values(&loaded_a)?.into_iter().sum();
            let sum_b: f64 = extract_f64_values(&loaded_b)?.into_iter().sum();
            Ok(json!({
                "meta": loaded_meta,
                "a": canon_float_vec(&loaded_a)?,
                "b": canon_float_vec(&loaded_b)?,
                "sum": canon_f64(sum_a + sum_b)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_ergonomics_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Op 2: dropin_stats_math_ops
// ============================================================================

fn eval_dropin_stats_math_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "median" | "nanmedian" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            if matches!(payload.get("dim"), None | Some(Value::Null)) {
                let out = if fn_name == "median" {
                    x.median()?
                } else {
                    x.nanmedian()?
                };
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("values".into(), Value::Array(canon_nonfinite(&out)?));
                if need_grad {
                    out.backward()?;
                    res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                }
                return Ok(Value::Object(res));
            }
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (vals, idx) = if fn_name == "median" {
                x.median_dim(dim, keepdim)?
            } else {
                x.nanmedian_dim(dim, keepdim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(vals.dims()));
            res.insert("values".into(), Value::Array(canon_nonfinite(&vals)?));
            res.insert("indices".into(), json!(to_i64_values(&idx)?));
            if need_grad {
                weighted_backward(&vals)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "quantile" | "nanquantile" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let q_raw = req_field(payload, "q")?;
            let (q_vals, is_scalar_q) = if let Some(arr) = q_raw.as_array() {
                let mut qs = Vec::with_capacity(arr.len());
                for item in arr {
                    let qv = item.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("quantile 'q' array must contain numbers".into())
                    })?;
                    qs.push(qv);
                }
                (qs, false)
            } else if let Some(qv) = q_raw.as_f64() {
                (vec![qv], true)
            } else {
                return Err(FireError::InvalidArgument(
                    "quantile 'q' must be a float or list of floats".into(),
                ));
            };
            for &qv in &q_vals {
                if !qv.is_finite() || !(0.0..=1.0).contains(&qv) {
                    return Err(FireError::InvalidArgument("q must be in [0, 1]".into()));
                }
            }
            let dim = match opt_some_isize(payload, "dim")? {
                Some(d) => Some(validate_dim(d, x.rank())? as isize),
                None => None,
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let interp = parse_quantile_interp(opt_str(payload, "interpolation", "linear")?)?;
            let out = if fn_name == "quantile" {
                x.quantile(&q_vals, is_scalar_q, dim, keepdim, interp)?
            } else {
                x.nanquantile(&q_vals, is_scalar_q, dim, keepdim, interp)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), Value::Array(canon_nonfinite(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "mode" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let dim = validate_dim(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (vals, idx) = x.mode(dim, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(vals.dims()));
            res.insert("values".into(), json!(canon_float_vec(&vals)?));
            res.insert("indices".into(), json!(to_i64_values(&idx)?));
            if need_grad {
                weighted_backward(&vals)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "kthvalue" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let dim_u = validate_dim(opt_isize(payload, "dim", -1)?, x.rank())?;
            let k_raw = req_isize(payload, "k")?;
            let dim_size = x.dims()[dim_u];
            if k_raw < 1 || (k_raw as usize) > dim_size {
                return Err(FireError::InvalidArgument(format!(
                    "k={k_raw} out of range for dim size {dim_size}"
                )));
            }
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (vals, idx) = x.kthvalue(k_raw as usize, dim_u as isize, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(vals.dims()));
            res.insert("values".into(), json!(canon_float_vec(&vals)?));
            res.insert("indices".into(), json!(to_i64_values(&idx)?));
            if need_grad {
                weighted_backward(&vals)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "nansum" | "nanmean" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let dims = parse_opt_validated_dims(payload, "dims", x.rank())?;
            let keepdim = if dims.is_some() {
                opt_bool(payload, "keepdim", false)?
            } else {
                false
            };
            let out = if fn_name == "nansum" {
                x.nansum(dims.as_deref(), keepdim)?
            } else {
                x.nanmean(dims.as_deref(), keepdim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), Value::Array(canon_nonfinite(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "cov" | "corrcoef" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let out = if fn_name == "cov" {
                let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
                x.cov(corr, None, None)?
            } else {
                x.corrcoef()?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "std_mean" | "var_mean" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let dims = parse_opt_validated_dims(payload, "dims", x.rank())?;
            let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let (s, m) = if fn_name == "std_mean" {
                x.std_mean(dims.as_deref(), corr, keepdim)?
            } else {
                x.var_mean(dims.as_deref(), corr, keepdim)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(s.dims()));
            res.insert("stat".into(), json!(canon_float_vec(&s)?));
            res.insert("mean".into(), json!(canon_float_vec(&m)?));
            if need_grad {
                weighted_loss(&s)?.add(&weighted_loss(&m)?)?.backward()?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "log2" | "log10" | "deg2rad" | "rad2deg" | "frac" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let out = match fn_name {
                "log2" => x.log2()?,
                "log10" => x.log10()?,
                "deg2rad" => x.deg2rad()?,
                "rad2deg" => x.rad2deg()?,
                _ => x.frac()?,
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "logaddexp" | "logaddexp2" | "fmax" | "fmin" | "float_power" => {
            let a =
                make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(need_grad);
            let b =
                make_typed_tensor(req_field(payload, "b")?, device)?.with_requires_grad(need_grad);
            let out = match fn_name {
                "logaddexp" => a.logaddexp(&b)?,
                "logaddexp2" => a.logaddexp2(&b)?,
                "fmax" => a.fmax(&b)?,
                "fmin" => a.fmin(&b)?,
                _ => a.float_power(&b)?,
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), Value::Array(canon_nonfinite(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "hsplit" | "vsplit" | "dsplit" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let sec = req_field(payload, "sections")?;
            let parts = if sec.is_array() {
                let raw = parse_signed_array(sec, "sections")?;
                let mut indices = Vec::with_capacity(raw.len());
                for v in raw {
                    indices.push(parse_nonneg_usize(v, "sections")?);
                }
                match fn_name {
                    "hsplit" => x.hsplit_indices(&indices)?,
                    "vsplit" => x.vsplit_indices(&indices)?,
                    _ => x.dsplit_indices(&indices)?,
                }
            } else {
                let n_raw = sec.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(
                        "Field 'sections' must be an integer or list of integers".into(),
                    )
                })?;
                let n = parse_nonneg_usize(
                    isize::try_from(n_raw).map_err(|_| {
                        FireError::InvalidArgument("Field 'sections' out of range".into())
                    })?,
                    "sections",
                )?;
                match fn_name {
                    "hsplit" => x.hsplit_sections(n)?,
                    "vsplit" => x.vsplit_sections(n)?,
                    _ => x.dsplit_sections(n)?,
                }
            };
            let shapes: Vec<Vec<usize>> = parts.iter().map(|p| p.dims().to_vec()).collect();
            let mut values = Vec::with_capacity(parts.len());
            for p in &parts {
                values.push(canon_float_vec(p)?);
            }
            Ok(json!({ "shapes": shapes, "parts": values }))
        }
        "atleast_1d" | "atleast_2d" | "atleast_3d" | "ravel" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match fn_name {
                "atleast_1d" => x.atleast_1d()?,
                "atleast_2d" => x.atleast_2d()?,
                "atleast_3d" => x.atleast_3d()?,
                _ => x.ravel()?,
            };
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "as_strided" => {
            let x =
                make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
            let raw_size = parse_signed_array(req_field(payload, "size")?, "size")?;
            let raw_stride = parse_signed_array(req_field(payload, "stride")?, "stride")?;
            let off_raw = opt_isize(payload, "storage_offset", 0)?;
            if raw_size.iter().any(|&s| s < 0) || raw_stride.iter().any(|&s| s < 0) || off_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "as_strided size/stride/offset must be non-negative".into(),
                ));
            }
            let size: Vec<usize> = raw_size.into_iter().map(|s| s as usize).collect();
            let stride: Vec<usize> = raw_stride.into_iter().map(|s| s as usize).collect();
            let off = off_raw as usize;
            let out = x.as_strided(&size, &stride, Some(off))?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_stats_math_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Op 3: dropin_scatter_blas_ops
// ============================================================================

fn eval_dropin_scatter_blas_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "scatter_reduce" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let idx =
                make_typed_tensor(req_field(payload, "index")?, device)?.to_dtype(DType::I64)?;
            let src = make_typed_tensor(req_field(payload, "src")?, device)?
                .with_requires_grad(need_grad);
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let mode = parse_scatter_reduce_mode(req_str(payload, "reduce")?)?;
            let inc = opt_bool(payload, "include_self", true)?;
            let out = x.scatter_reduce(dim, &idx, &src, mode, inc)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_src".into(), json!(require_grad(&src, "src")?));
            }
            Ok(Value::Object(res))
        }
        "index_reduce" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let idx =
                make_typed_tensor(req_field(payload, "index")?, device)?.to_dtype(DType::I64)?;
            let src = make_typed_tensor(req_field(payload, "source")?, device)?
                .with_requires_grad(need_grad);
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let mode = parse_scatter_reduce_mode(req_str(payload, "reduce")?)?;
            let inc = opt_bool(payload, "include_self", true)?;
            let out = x.index_reduce(dim, &idx, &src, mode, inc)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_source".into(), json!(require_grad(&src, "source")?));
            }
            Ok(Value::Object(res))
        }
        "segment_reduce" => {
            let data = make_typed_tensor(req_field(payload, "data")?, device)?
                .with_requires_grad(need_grad);
            let mode = parse_segment_reduce_mode(req_str(payload, "reduce")?)?;
            let lengths = match payload.get("lengths") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_typed_tensor(spec, device)?.to_dtype(DType::I64)?),
            };
            let offsets = match payload.get("offsets") {
                None | Some(Value::Null) => None,
                Some(spec) => Some(make_typed_tensor(spec, device)?.to_dtype(DType::I64)?),
            };
            let axis = validate_dim(opt_isize(payload, "axis", 0)?, data.rank())? as isize;
            let initial = opt_some_f64(payload, "initial")?;
            let out =
                data.segment_reduce(mode, lengths.as_ref(), offsets.as_ref(), axis, initial)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), Value::Array(canon_nonfinite(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_data".into(), json!(require_grad(&data, "data")?));
            }
            Ok(Value::Object(res))
        }
        "take" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let idx =
                make_typed_tensor(req_field(payload, "index")?, device)?.to_dtype(DType::I64)?;
            let out = x.take(&idx)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
            }
            Ok(Value::Object(res))
        }
        "put" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let idx =
                make_typed_tensor(req_field(payload, "index")?, device)?.to_dtype(DType::I64)?;
            let src = make_typed_tensor(req_field(payload, "source")?, device)?
                .with_requires_grad(need_grad);
            let acc = opt_bool(payload, "accumulate", false)?;
            let out = x.put(&idx, &src, acc)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_source".into(), json!(require_grad(&src, "source")?));
            }
            Ok(Value::Object(res))
        }
        "masked_scatter" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let mask =
                make_typed_tensor(req_field(payload, "mask")?, device)?.to_dtype(DType::Bool)?;
            let src = make_typed_tensor(req_field(payload, "source")?, device)?
                .with_requires_grad(need_grad);
            let out = x.masked_scatter(&mask, &src)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_source".into(), json!(require_grad(&src, "source")?));
            }
            Ok(Value::Object(res))
        }
        "unique_consecutive" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?;
            let dim = match opt_some_isize(payload, "dim")? {
                Some(d) => Some(validate_dim(d, x.rank())? as isize),
                None => None,
            };
            let (vals, inv_opt, cnts_opt) = x.unique_consecutive(true, true, dim)?;
            let inv = inv_opt.ok_or_else(|| {
                FireError::BackendError("unique_consecutive: missing inverse tensor".into())
            })?;
            let cnts = cnts_opt.ok_or_else(|| {
                FireError::BackendError("unique_consecutive: missing counts tensor".into())
            })?;
            Ok(json!({
                "shape": vals.dims(),
                "values": canon_float_vec(&vals)?,
                "inverse": to_i64_values(&inv)?,
                "counts": to_i64_values(&cnts)?,
            }))
        }
        "select_scatter" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let src = make_typed_tensor(req_field(payload, "src")?, device)?
                .with_requires_grad(need_grad);
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let index = req_isize(payload, "index")?;
            let out = x.select_scatter(&src, dim, index)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_src".into(), json!(require_grad(&src, "src")?));
            }
            Ok(Value::Object(res))
        }
        "slice_scatter" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let src = make_typed_tensor(req_field(payload, "src")?, device)?
                .with_requires_grad(need_grad);
            let dim = validate_dim(opt_isize(payload, "dim", 0)?, x.rank())? as isize;
            let start = opt_some_isize(payload, "start")?;
            let end = opt_some_isize(payload, "end")?;
            let step = parse_nonneg_usize(opt_isize(payload, "step", 1)?, "step")?;
            let out = x.slice_scatter(&src, dim, start, end, step)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_src".into(), json!(require_grad(&src, "src")?));
            }
            Ok(Value::Object(res))
        }
        "diagonal_scatter" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let src = make_typed_tensor(req_field(payload, "src")?, device)?
                .with_requires_grad(need_grad);
            let offset = opt_isize(payload, "offset", 0)?;
            let dim1 = opt_isize(payload, "dim1", 0)?;
            let dim2 = opt_isize(payload, "dim2", 1)?;
            let out = x.diagonal_scatter(&src, offset, dim1, dim2)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
                res.insert("grad_src".into(), json!(require_grad(&src, "src")?));
            }
            Ok(Value::Object(res))
        }
        "bmm" | "mm" | "mv" | "dot" | "vdot" | "inner" => {
            let mut a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let mut b = make_typed_tensor(req_field(payload, "b")?, device)?;
            if fn_name == "bmm"
                && (a.rank() != 3
                    || b.rank() != 3
                    || a.dims()[0] != b.dims()[0]
                    || a.dims()[2] != b.dims()[1])
            {
                return Err(FireError::ShapeMismatch(
                    "bmm requires 3D [B,M,K] and [B,K,N]".into(),
                ));
            }
            if fn_name == "mm" && (a.rank() != 2 || b.rank() != 2 || a.dims()[1] != b.dims()[0]) {
                return Err(FireError::ShapeMismatch(
                    "mm requires 2D [M,K] and [K,N]".into(),
                ));
            }
            if fn_name == "mv" && (a.rank() != 2 || b.rank() != 1 || a.dims()[1] != b.dims()[0]) {
                return Err(FireError::ShapeMismatch(
                    "mv requires 2D [M,K] and 1D [K]".into(),
                ));
            }
            if matches!(fn_name, "dot" | "vdot")
                && (a.rank() != 1 || b.rank() != 1 || a.dims()[0] != b.dims()[0])
            {
                return Err(FireError::ShapeMismatch(format!(
                    "{fn_name} requires equal-length 1D tensors"
                )));
            }
            let track = need_grad && !a.dtype().is_complex();
            if track {
                a = a.with_requires_grad(true);
                b = b.with_requires_grad(true);
            }
            let out = match fn_name {
                "bmm" => a.bmm(&b)?,
                "mm" => a.mm(&b)?,
                "mv" => a.mv(&b)?,
                "dot" => a.dot(&b)?,
                "vdot" => a.vdot(&b)?,
                _ => a.inner(&b)?,
            };
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                return Ok(json!({ "shape": out.dims(), "real": re, "imag": im }));
            }
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if track {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "baddbmm" => {
            let inp = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let b1 = make_typed_tensor(req_field(payload, "batch1")?, device)?
                .with_requires_grad(need_grad);
            let b2 = make_typed_tensor(req_field(payload, "batch2")?, device)?
                .with_requires_grad(need_grad);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let out = inp.baddbmm(&b1, &b2, beta, alpha)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                res.insert("grad_b1".into(), json!(require_grad(&b1, "batch1")?));
                res.insert("grad_b2".into(), json!(require_grad(&b2, "batch2")?));
            }
            Ok(Value::Object(res))
        }
        "addr" => {
            let inp = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let v1 = make_typed_tensor(req_field(payload, "vec1")?, device)?
                .with_requires_grad(need_grad);
            let v2 = make_typed_tensor(req_field(payload, "vec2")?, device)?
                .with_requires_grad(need_grad);
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let out = inp.addr(&v1, &v2, beta, alpha)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&inp, "input")?));
                res.insert("grad_v1".into(), json!(require_grad(&v1, "vec1")?));
                res.insert("grad_v2".into(), json!(require_grad(&v2, "vec2")?));
            }
            Ok(Value::Object(res))
        }
        "pdist" => {
            let x = make_typed_tensor(req_field(payload, "input")?, device)?
                .with_requires_grad(need_grad);
            let p = opt_f64(payload, "p", 2.0)?;
            if p < 0.0 {
                return Err(FireError::InvalidArgument("pdist p must be >= 0".into()));
            }
            let out = x.pdist(p)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_input".into(), json!(require_grad(&x, "input")?));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_scatter_blas_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Op 4: dropin_linalg_ops
// ============================================================================

fn eval_dropin_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "matrix_exp" => {
            let a =
                make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(need_grad);
            let out = linalg_matrix_exp(&a)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(res))
        }
        "matrix_power" => {
            let a =
                make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(need_grad);
            let n = req_i64(payload, "n")?;
            let out = linalg_matrix_power(&a, n)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                res.insert("grad_a".into(), json!(require_grad(&a, "a")?));
            }
            Ok(Value::Object(res))
        }
        "matrix_rank" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let herm = opt_bool(payload, "hermitian", false)?;
            let atol = opt_some_f64(payload, "atol")?;
            let rtol = opt_some_f64(payload, "rtol")?;
            let out = linalg_matrix_rank(&a, atol, rtol, herm)?;
            Ok(json!({ "shape": out.dims(), "values": to_i64_values(&out)? }))
        }
        "multi_dot" => {
            let arr = req_field(payload, "tensors")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'tensors' must be an array".into())
            })?;
            let mut mats = Vec::with_capacity(arr.len());
            for spec in arr {
                mats.push(make_typed_tensor(spec, device)?.with_requires_grad(need_grad));
            }
            let refs: Vec<&Tensor> = mats.iter().collect();
            let out = linalg_multi_dot(&refs)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if need_grad {
                weighted_backward(&out)?;
                let mut grads = Vec::with_capacity(mats.len());
                for (i, m) in mats.iter().enumerate() {
                    grads.push(require_grad(m, &format!("tensors[{i}]"))?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        "vecdot" => {
            let mut x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let mut y = make_typed_tensor(req_field(payload, "y")?, device)?;
            let dim = opt_isize(payload, "dim", -1)?;
            let track = need_grad && !x.dtype().is_complex();
            if track {
                x = x.with_requires_grad(true);
                y = y.with_requires_grad(true);
            }
            let out = linalg_vecdot(&x, &y, dim)?;
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                return Ok(json!({ "shape": out.dims(), "real": re, "imag": im }));
            }
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_float_vec(&out)?));
            if track {
                weighted_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                res.insert("grad_y".into(), json!(require_grad(&y, "y")?));
            }
            Ok(Value::Object(res))
        }
        "linalg_norm" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let ord_str: Option<String> = match payload.get("ord") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(Value::Number(n)) => Some(n.to_string()),
                Some(_) => {
                    return Err(FireError::InvalidArgument(
                        "Field 'ord' must be a string, number, or null".into(),
                    ))
                }
            };
            let dims_opt: Option<Vec<isize>> = match payload.get("dim") {
                None | Some(Value::Null) => None,
                Some(Value::Array(_)) => {
                    Some(parse_signed_array(req_field(payload, "dim")?, "dim")?)
                }
                Some(Value::Number(n)) => {
                    let d = n.as_i64().ok_or_else(|| {
                        FireError::InvalidArgument("Field 'dim' must be an integer".into())
                    })?;
                    let d_isize = isize::try_from(d).map_err(|_| {
                        FireError::InvalidArgument("Field 'dim' out of isize range".into())
                    })?;
                    Some(vec![d_isize])
                }
                Some(_) => {
                    return Err(FireError::InvalidArgument(
                        "Field 'dim' must be an integer, array of integers, or null".into(),
                    ))
                }
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = linalg_norm(&a, ord_str.as_deref(), dims_opt.as_deref(), keepdim)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "geqrf_householder" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let (h, tau) = geqrf(&a)?;
            let q = linalg_householder_product(&h, &tau)?;
            let q_cols = q.dims().last().copied().ok_or_else(|| {
                FireError::ShapeMismatch("geqrf_householder: expected matrix Q".into())
            })?;
            let qtq = q.transpose(-2, -1)?.matmul(&q)?;
            let eye_k = eye(q_cols, Some(q_cols), q.dtype(), q.device())?;
            let qtq_err = max_abs_canon(&qtq.sub(&eye_k)?)?;
            let r = h.narrow(0, 0, q_cols)?.triu(0)?;
            let rec = q.matmul(&r)?;
            let rec_err = max_abs_canon(&rec.sub(&a)?)?;
            Ok(json!({
                "q_shape": q.dims(),
                "qtq_err": qtq_err,
                "rec_err": rec_err,
            }))
        }
        "ldl_factor_solve" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let herm = opt_bool(payload, "hermitian", false)?;
            let (ld, pivots) = linalg_ldl_factor(&a, herm)?;
            let x = linalg_ldl_solve(&ld, &pivots, &b, herm)?;
            let res_err = max_abs_canon(&a.matmul(&x)?.sub(&b)?)?;
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
                "res_err": res_err,
            }))
        }
        "cholesky_ex_solve" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let (l, info_t) = linalg_cholesky_ex(&a, false)?;
            let info = scalar_i64(&info_t)?;
            if info != 0 {
                return Ok(json!({ "info": info }));
            }
            let x = cholesky_solve(&b, &l, false)?;
            Ok(json!({ "info": 0, "shape": x.dims(), "values": canon_float_vec(&x)? }))
        }
        "solve_ex" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let (x, info_t) = linalg_solve_ex(&a, &b, true)?;
            let info = scalar_i64(&info_t)?;
            let values = if info == 0 {
                canon_float_vec(&x)?
            } else {
                Vec::new()
            };
            Ok(json!({ "info": info, "shape": x.dims(), "values": values }))
        }
        "tensorsolve" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let dims = match payload.get("dims") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_signed_array(v, "dims")?),
            };
            let x = linalg_tensorsolve(&a, &b, dims.as_deref())?;
            Ok(json!({ "shape": x.dims(), "values": canon_float_vec(&x)? }))
        }
        "tensorinv" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let ind = parse_nonneg_usize(opt_isize(payload, "ind", 2)?, "ind")?;
            let x = linalg_tensorinv(&a, ind)?;
            Ok(json!({ "shape": x.dims(), "values": canon_float_vec(&x)? }))
        }
        "svd_lowrank" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let q = parse_nonneg_usize(opt_isize(payload, "q", 2)?, "q")?;
            let (u, s, v) = svd_lowrank(&a, Some(q), 4, None)?;
            let s_diag = s.diag(0)?;
            let rec = u.matmul(&s_diag)?.matmul(&v.transpose(-2, -1)?)?;
            let rec_err = max_abs_canon(&rec.sub(&a)?)?;
            Ok(json!({ "s": canon_float_vec(&s)?, "rec_err": rec_err }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_linalg_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Op 5: dropin_tails_ops
// ============================================================================

fn eval_dropin_tails_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "modified_bessel_i0"
        | "modified_bessel_i1"
        | "modified_bessel_k0"
        | "modified_bessel_k1"
        | "scaled_modified_bessel_k0"
        | "scaled_modified_bessel_k1"
        | "spherical_bessel_j0"
        | "airy_ai" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match fn_name {
                "modified_bessel_i0" => modified_bessel_i0(&x)?,
                "modified_bessel_i1" => modified_bessel_i1(&x)?,
                "modified_bessel_k0" => modified_bessel_k0(&x)?,
                "modified_bessel_k1" => modified_bessel_k1(&x)?,
                "scaled_modified_bessel_k0" => scaled_modified_bessel_k0(&x)?,
                "scaled_modified_bessel_k1" => scaled_modified_bessel_k1(&x)?,
                "spherical_bessel_j0" => spherical_bessel_j0(&x)?,
                _ => airy_ai(&x)?,
            };
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "chebyshev_v"
        | "chebyshev_w"
        | "shifted_chebyshev_t"
        | "shifted_chebyshev_u"
        | "shifted_chebyshev_v"
        | "shifted_chebyshev_w" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let n = make_typed_tensor(req_field(payload, "n")?, device)?.to_dtype(DType::I64)?;
            let out = match fn_name {
                "chebyshev_v" => chebyshev_polynomial_v(&x, &n)?,
                "chebyshev_w" => chebyshev_polynomial_w(&x, &n)?,
                "shifted_chebyshev_t" => shifted_chebyshev_polynomial_t(&x, &n)?,
                "shifted_chebyshev_u" => shifted_chebyshev_polynomial_u(&x, &n)?,
                "shifted_chebyshev_v" => shifted_chebyshev_polynomial_v(&x, &n)?,
                _ => shifted_chebyshev_polynomial_w(&x, &n)?,
            };
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "nuttall" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let sym = opt_bool(payload, "sym", true)?;
            let out = signal_window_nuttall(m_raw as usize, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "general_cosine" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let a_arr = req_field(payload, "a")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'a' must be a list of numbers".into())
            })?;
            let mut a_vals = Vec::with_capacity(a_arr.len());
            for item in a_arr {
                a_vals.push(item.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("Field 'a' elements must be numbers".into())
                })?);
            }
            let sym = opt_bool(payload, "sym", true)?;
            let out =
                signal_window_general_cosine(m_raw as usize, &a_vals, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "general_hamming" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let alpha = opt_f64(payload, "alpha", 0.54)?;
            let sym = opt_bool(payload, "sym", true)?;
            let out =
                signal_window_general_hamming(m_raw as usize, alpha, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "hfft2" | "ihfft2" | "hfftn" | "ihfftn" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let norm = parse_fft_norm(opt_str(payload, "norm", "backward")?)?;
            let s_vec = match payload.get("s") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_shape(v)?),
            };
            let out = match fn_name {
                "hfft2" | "ihfft2" => {
                    let s2 = match s_vec {
                        None => None,
                        Some(ref v) if v.len() == 2 => Some([v[0], v[1]]),
                        Some(ref v) => {
                            return Err(FireError::InvalidArgument(format!(
                                "{fn_name}: 's' must have 2 elements, got {}",
                                v.len()
                            )))
                        }
                    };
                    if fn_name == "hfft2" {
                        hfft2(&x, s2, None, norm)?
                    } else {
                        ihfft2(&x, s2, None, norm)?
                    }
                }
                "hfftn" => hfftn(&x, s_vec.as_deref(), None, norm)?,
                _ => ihfftn(&x, s_vec.as_deref(), None, norm)?,
            };
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                Ok(json!({ "shape": out.dims(), "real": re, "imag": im }))
            } else {
                Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
            }
        }
        "masked_median" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let m =
                make_typed_tensor(req_field(payload, "mask")?, device)?.to_dtype(DType::Bool)?;
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let mt = masked_median(&x, &m, Some(dim), keepdim)?;
            let zeros = Tensor::zeros_like(mt.data())?;
            let safe_vals = Tensor::where_cond(mt.mask(), mt.data(), &zeros)?;
            Ok(json!({
                "shape": mt.data().dims(),
                "values": canon_float_vec(&safe_vals)?,
                "mask": to_bool_values(mt.mask())?,
            }))
        }
        "masked_logaddexp" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let ma =
                make_typed_tensor(req_field(payload, "mask_a")?, device)?.to_dtype(DType::Bool)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let mb =
                make_typed_tensor(req_field(payload, "mask_b")?, device)?.to_dtype(DType::Bool)?;
            let mta = MaskedTensor::new(a, ma)?;
            let mtb = MaskedTensor::new(b, mb)?;
            let mt = masked_logaddexp(&mta, &mtb)?;
            let zeros = Tensor::zeros_like(mt.data())?;
            let safe_vals = Tensor::where_cond(mt.mask(), mt.data(), &zeros)?;
            Ok(json!({
                "shape": mt.data().dims(),
                "values": canon_float_vec(&safe_vals)?,
                "mask": to_bool_values(mt.mask())?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_tails_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Op 6: dropin_nn_optim_ops
// ============================================================================

fn eval_dropin_nn_optim_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = if matches!(fn_name, "adamax_step" | "asgd_step" | "rprop_step") {
        false
    } else {
        opt_bool(payload, "grad", false)?
    };

    match fn_name {
        "adamax_step" | "asgd_step" | "rprop_step" => {
            let p0 =
                make_typed_tensor(req_field(payload, "param")?, device)?.with_requires_grad(true);
            let g0 = make_typed_tensor(req_field(payload, "grad")?, device)?.contiguous()?;
            let steps = parse_nonneg_usize(opt_isize(payload, "steps", 3)?, "steps")?;
            let lr = opt_f64(payload, "lr", 0.05)?;
            let weight_decay = opt_f64(payload, "weight_decay", 0.0)?;
            match fn_name {
                "adamax_step" => {
                    let mut opt = Adamax::new(
                        vec![p0.clone()],
                        AdamaxConfig {
                            lr,
                            betas: (0.9, 0.999),
                            eps: 1e-8,
                            weight_decay,
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
                "asgd_step" => {
                    let mut opt = ASGD::new(
                        vec![p0.clone()],
                        ASGDConfig {
                            lr,
                            lambd: 1e-4,
                            alpha: 0.75,
                            t0: 1.0,
                            weight_decay,
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
                _ => {
                    let mut opt = Rprop::new(
                        vec![p0.clone()],
                        RpropConfig {
                            lr,
                            etas: (0.5, 1.2),
                            step_sizes: (1e-6, 50.0),
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
            }
            return Ok(json!({ "shape": p0.dims(), "values": canon_float_vec(&p0)? }));
        }
        "constant_lr"
        | "multiplicative_lr"
        | "cosine_warm_restarts"
        | "cyclic_lr"
        | "sequential_lr"
        | "chained_scheduler" => {
            let lr = opt_f64(payload, "lr", 0.1)?;
            let n_steps = parse_nonneg_usize(opt_isize(payload, "steps", 6)?, "steps")?;
            let mut lrs = Vec::with_capacity(n_steps + 1);
            match fn_name {
                "constant_lr" => {
                    let factor = opt_f64(payload, "factor", 0.5)?;
                    let total_iters =
                        parse_nonneg_usize(opt_isize(payload, "total_iters", 3)?, "total_iters")?;
                    let mut sched = ConstantLR::new(lr, factor, total_iters)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "multiplicative_lr" => {
                    let fac = opt_f64(payload, "factor", 0.8)?;
                    let mut sched = MultiplicativeLR::new(lr, move |_| fac)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "cosine_warm_restarts" => {
                    let t_0 = parse_nonneg_usize(opt_isize(payload, "t_0", 3)?, "t_0")?;
                    let t_mult = parse_nonneg_usize(opt_isize(payload, "t_mult", 1)?, "t_mult")?;
                    let eta_min = opt_f64(payload, "eta_min", 0.001)?;
                    let mut sched = CosineAnnealingWarmRestarts::new(lr, t_0, t_mult, eta_min)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "cyclic_lr" => {
                    let mut sched = CyclicLR::new(0.01, 0.1, 2, None, "triangular", 1.0)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "sequential_lr" => {
                    let s1 = AnyScheduler::Linear(LinearLR::new(lr, 0.2, 1.0, 3));
                    let s2 = AnyScheduler::Constant(ConstantLR::new(lr, 0.5, 3)?);
                    let mut sched = SequentialLR::new(vec![s1, s2], vec![3])?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                _ => {
                    let s1 = AnyScheduler::Constant(ConstantLR::new(lr, 0.5, 3)?);
                    let s2 = AnyScheduler::Exponential(ExponentialLR::new(lr, 0.9));
                    let mut sched = ChainedScheduler::new(vec![s1, s2])?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
            }
            return Ok(json!({ "lrs": lrs }));
        }
        _ => {}
    }

    let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
    let out = match fn_name {
        "relu6" => fire_nn::relu6(&x)?,
        "hardshrink" => fire_nn::hardshrink(&x, opt_f64(payload, "lambd", 0.5)?)?,
        "softshrink" => fire_nn::softshrink(&x, opt_f64(payload, "lambd", 0.5)?)?,
        "tanhshrink" => fire_nn::tanhshrink(&x)?,
        "threshold" => {
            let th = req_f64(payload, "threshold")?;
            let val = req_f64(payload, "value")?;
            fire_nn::threshold(&x, th, val)?
        }
        "softmin" => fire_nn::softmin(&x, opt_isize(payload, "dim", -1)?)?,
        "normalize_lp" => fire_nn::normalize_lp(
            &x,
            opt_f64(payload, "p", 2.0)?,
            opt_isize(payload, "dim", 1)?,
            opt_f64(payload, "eps", 1e-12)?,
        )?,
        "lp_pool1d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let [k] = parse_usize_fixed::<1>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<1>(payload, "stride")?.map(|[v]| v);
            fire_nn::lp_pool1d(&x, norm_type, k, s, false)?
        }
        "lp_pool2d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let k = parse_usize_fixed::<2>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<2>(payload, "stride")?;
            fire_nn::lp_pool2d(&x, norm_type, k, s, false)?
        }
        "lp_pool3d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let k = parse_usize_fixed::<3>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<3>(payload, "stride")?;
            fire_nn::lp_pool3d(&x, norm_type, k, s, false)?
        }
        "pad3d_modes" => {
            let pad_vec = parse_signed_array(req_field(payload, "pad")?, "pad")?;
            if pad_vec.len() != 6 {
                return Err(FireError::InvalidArgument(format!(
                    "pad3d_modes requires 6 padding values, got {}",
                    pad_vec.len()
                )));
            }
            let pad = [
                pad_vec[0], pad_vec[1], pad_vec[2], pad_vec[3], pad_vec[4], pad_vec[5],
            ];
            let mode = opt_str(payload, "mode", "constant")?;
            let value = opt_f64(payload, "value", 0.0)?;
            fire_nn::pad3d_mode(&x, pad, mode, value)?
        }
        "max_unpool1d" => {
            let k = parse_nonneg_usize(req_isize(payload, "kernel_size")?, "kernel_size")?;
            let (pooled, idx) = x.max_pool1d_with_indices(k, None, 0, 1, false)?;
            let out_len = x.dims().last().copied().ok_or_else(|| {
                FireError::ShapeMismatch("max_unpool1d: input cannot be 0-D".into())
            })?;
            fire_nn::max_unpool1d(&pooled, &idx, k, None, 0, Some(out_len))?
        }
        "soft_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::soft_margin_loss(&x, &y, red)?
        }
        "multi_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?.to_dtype(DType::I64)?;
            let p = parse_nonneg_usize(opt_isize(payload, "p", 1)?, "p")?;
            let margin = opt_f64(payload, "margin", 1.0)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multi_margin_loss(&x, &y, p, margin, None, red)?
        }
        "multilabel_soft_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multilabel_soft_margin_loss(&x, &y, None, red)?
        }
        "multilabel_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?.to_dtype(DType::I64)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multilabel_margin_loss(&x, &y, red)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown dropin_nn_optim_ops fn: {other}"
            )))
        }
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_float_vec(&out)?));
    if need_grad {
        weighted_backward(&out)?;
        res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
    }
    Ok(Value::Object(res))
}

// ============================================================================
// Op 7: dropin_dist_sparse_ops
// ============================================================================

fn eval_dropin_dist_sparse_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "transformed_dist" => {
            let loc = make_typed_tensor(req_field(payload, "loc")?, device)?
                .with_requires_grad(need_grad);
            let scale = make_typed_tensor(req_field(payload, "scale")?, device)?
                .with_requires_grad(need_grad);
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            let base = Normal::new(loc.clone(), scale.clone())?;
            let aff_loc = Tensor::full_with_dtype(&[], 1.0, loc.dtype(), device)?;
            let aff_scale = Tensor::full_with_dtype(&[], 2.0, loc.dtype(), device)?;
            let td = TransformedDistribution::new(
                base,
                vec![
                    AnyTransform::Affine(AffineTransform::new(aff_loc, aff_scale, 0)?),
                    AnyTransform::Exp(ExpTransform),
                ],
            )?;
            let lp = td.log_prob(&val)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(lp.dims()));
            res.insert("values".into(), json!(canon_float_vec(&lp)?));
            if need_grad {
                weighted_backward(&lp)?;
                res.insert("grad_loc".into(), json!(require_grad(&loc, "loc")?));
                res.insert("grad_scale".into(), json!(require_grad(&scale, "scale")?));
            }
            Ok(Value::Object(res))
        }
        "dist_log_prob" => {
            let kind = req_str(payload, "kind")?;
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            let lp = match kind {
                "student_t" => {
                    let df = make_typed_tensor(req_field(payload, "df")?, device)?;
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    StudentT::new(df, loc, scale)?.log_prob(&val)?
                }
                "log_normal" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    LogNormal::new(loc, scale)?.log_prob(&val)?
                }
                "cauchy" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    Cauchy::new(loc, scale)?.log_prob(&val)?
                }
                "half_normal" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    HalfNormal::new(scale)?.log_prob(&val)?
                }
                "half_cauchy" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    HalfCauchy::new(scale)?.log_prob(&val)?
                }
                "pareto" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    let alpha = make_typed_tensor(req_field(payload, "alpha")?, device)?;
                    Pareto::new(scale, alpha)?.log_prob(&val)?
                }
                "weibull" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    let conc = make_typed_tensor(req_field(payload, "concentration")?, device)?;
                    Weibull::new(scale, conc)?.log_prob(&val)?
                }
                "chi2" => {
                    let df = make_typed_tensor(req_field(payload, "df")?, device)?;
                    Chi2::new(df)?.log_prob(&val)?
                }
                "poisson" => {
                    let rate = make_typed_tensor(req_field(payload, "rate")?, device)?;
                    Poisson::new(rate)?.log_prob(&val)?
                }
                "geometric" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    Geometric::from_probs(probs)?.log_prob(&val)?
                }
                "binomial" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    let tc = parse_scalar_or_tensor(
                        req_field(payload, "total_count")?,
                        probs.dtype(),
                        device,
                    )?;
                    Binomial::from_probs(tc, probs)?.log_prob(&val)?
                }
                "negative_binomial" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    let tc = parse_scalar_or_tensor(
                        req_field(payload, "total_count")?,
                        probs.dtype(),
                        device,
                    )?;
                    NegativeBinomial::from_probs(tc, probs)?.log_prob(&val)?
                }
                "von_mises" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let conc = make_typed_tensor(req_field(payload, "concentration")?, device)?;
                    VonMises::new(loc, conc)?.log_prob(&val)?
                }
                "independent_normal" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    Independent::new(Normal::new(loc, scale)?, 1)?.log_prob(&val)?
                }
                "mixture_normal" => {
                    let mix_probs = make_typed_tensor(req_field(payload, "mix_probs")?, device)?;
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    MixtureSameFamily::from_probs(mix_probs, Normal::new(loc, scale)?)?
                        .log_prob(&val)?
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown distribution kind: {other}"
                    )))
                }
            };
            Ok(json!({ "shape": lp.dims(), "values": canon_float_vec(&lp)? }))
        }
        "csc_to_dense" => {
            let ccol = make_typed_tensor(req_field(payload, "ccol_indices")?, device)?
                .to_dtype(DType::I64)?;
            let row = make_typed_tensor(req_field(payload, "row_indices")?, device)?
                .to_dtype(DType::I64)?;
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            let csc = SparseCscTensor::new(ccol, row, vals, Shape::try_new(&size)?)?;
            let dense = csc.to_dense()?;
            Ok(json!({ "shape": dense.dims(), "values": canon_float_vec(&dense)? }))
        }
        "spdiags" => {
            let diags = make_typed_tensor(req_field(payload, "diagonals")?, device)?;
            let offs =
                make_typed_tensor(req_field(payload, "offsets")?, device)?.to_dtype(DType::I64)?;
            let shape = parse_shape(req_field(payload, "target_shape")?)?;
            let sp = spdiags(&diags, &offs, &shape)?;
            let dense = sp.to_dense()?;
            Ok(json!({ "shape": dense.dims(), "values": canon_float_vec(&dense)? }))
        }
        "spsolve" => {
            let a_dense =
                make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(need_grad);
            let b =
                make_typed_tensor(req_field(payload, "b")?, device)?.with_requires_grad(need_grad);
            let a_csr = SparseCsrTensor::from_dense(&a_dense)?;
            let x = spsolve(&a_csr, &b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(x.dims()));
            res.insert("values".into(), json!(canon_float_vec(&x)?));
            if need_grad {
                weighted_backward(&x)?;
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "sparse_softmax" => {
            let idx =
                make_typed_tensor(req_field(payload, "indices")?, device)?.to_dtype(DType::I64)?;
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            let dim = opt_isize(payload, "dim", 1)?;
            let coo = SparseCooTensor::new(idx, vals, Shape::try_new(&size)?)?.coalesce()?;
            let out = sparse_softmax(&coo, dim)?.to_dense()?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_dist_sparse_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// Public Dispatcher Entry Point
// ============================================================================

/// Dispatches all 7 Wave 11 (`dropin_completeness`) parity evaluation ops.
pub(crate) fn dispatch_dropin_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "dropin_ergonomics_ops" => eval_dropin_ergonomics_ops(payload, device),
        "dropin_stats_math_ops" => eval_dropin_stats_math_ops(payload, device),
        "dropin_scatter_blas_ops" => eval_dropin_scatter_blas_ops(payload, device),
        "dropin_linalg_ops" => eval_dropin_linalg_ops(payload, device),
        "dropin_tails_ops" => eval_dropin_tails_ops(payload, device),
        "dropin_nn_optim_ops" => eval_dropin_nn_optim_ops(payload, device),
        "dropin_dist_sparse_ops" => eval_dropin_dist_sparse_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown Wave 11 op: {other}"))),
    }
}
