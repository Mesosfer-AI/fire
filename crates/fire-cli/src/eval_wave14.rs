#![forbid(unsafe_code)]
//! Wave 14 (`attention_sparse_compiler`, Groups 35–38) parity evaluation handlers for all
//! 15 `w14_*` operations executed directly on real Fire Rust crates (`fire-types`, `fire-tensor`,
//! `fire-sparse`, `fire-compile`, `fire-distributed`, `fire-distributions`, `fire-nn`,
//! `fire-backend`).

use std::sync::Arc;
use std::thread;

use fire_backend::{BinaryOp, LossReduction, ReduceOp};
use fire_compile::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, ValueId};
use fire_distributed::{
    all_reduce, all_reduce_coalesced, distribute_tensor, fully_shard, new_subgroups, reduce,
    reduce_scatter_list, DeviceMesh, DistReduceOp, Fsdp2Config, InterleavedStage, Placement,
    ProcessGroup, ScheduleInterleaved1F1B, ScheduleInterleavedZeroBubble,
};
use fire_distributions::{gumbel_softmax, Constraint};
use fire_nn::{Linear, Module};
use fire_sparse::{
    bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, semi_structured_mm, SparseBscTensor, SparseBsrTensor,
    SparseCsrTensor, SparseSemiStructuredTensor,
};
use fire_tensor::ops::complex_fft::{complex, imag, real};
use fire_tensor::ops::flex_attn::{
    conv_tbc, create_block_mask, flex_attention, fractional_max_pool2d_with_indices,
    fractional_max_pool3d_with_indices, rrelu, threshold, FlexScoreMod, SobolEngine,
};
use fire_tensor::ops::linalg_dropin::linalg_multi_dot;
use fire_tensor::ops::linalg_full::{matrix_norm, MatrixNormOrd};
use fire_tensor::ops::losses_ext::mse_loss;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator, MemoryFormat, Shape};
use serde_json::{json, Map, Value};

use super::{make_tensor, opt_bool, opt_f64, opt_isize, req_field, req_isize, req_str};

/// Dispatches all 15 Wave 14 (`w14_*`) contract operations.
pub(super) fn dispatch_wave14_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "w14_flex_attention" => eval_w14_flex_attention(payload, device),
        "w14_sobol" => eval_w14_sobol(payload, device),
        "w14_memory_format" => eval_w14_memory_format(payload, device),
        "w14_storage_mut" => eval_w14_storage_mut(payload, device),
        "w14_conv_tbc" => eval_w14_conv_tbc(payload, device),
        "w14_fractional_max_pool" => eval_w14_fractional_max_pool(payload, device),
        "w14_rrelu_threshold" => eval_w14_rrelu_threshold(payload, device),
        "w14_sparse_bsr" => eval_w14_sparse_bsr(payload, device),
        "w14_sparse_bsc" => eval_w14_sparse_bsc(payload, device),
        "w14_sampled_addmm" => eval_w14_sampled_addmm(payload, device),
        "w14_semi_structured_2_4" => eval_w14_semi_structured_2_4(payload, device),
        "w14_copy_ops" => eval_w14_copy_ops(payload, device),
        "w14_cross_aliases" => eval_w14_cross_aliases(payload, device),
        "w14_compile_op" => eval_w14_compile_op(payload, device),
        "w14_dist_collectives_pp" => eval_w14_dist_collectives_pp(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown Wave 14 op: {other}"))),
    }
}

// ============================================================================
// Shared Parsing, Dtype, Canonicalization & Autograd Helpers
// ============================================================================

fn canon_dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "float64",
        DType::F32 => "float32",
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F8E4M3Fn => "float8_e4m3fn",
        DType::F8E5M2 => "float8_e5m2",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
        DType::I64 => "int64",
        DType::I32 => "int32",
        DType::I16 => "int16",
        DType::I8 => "int8",
        DType::U64 => "uint64",
        DType::U32 => "uint32",
        DType::U16 => "uint16",
        DType::U8 => "uint8",
        DType::Bool => "bool",
    }
}

fn resolve_dtype(val: Option<&Value>) -> FireResult<DType> {
    let Some(s) = val.and_then(Value::as_str) else {
        return Err(FireError::DTypeMismatch(format!(
            "Dtype name must be a string, got {val:?}"
        )));
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "float64" | "f64" | "double" => Ok(DType::F64),
        "float32" | "f32" | "float" => Ok(DType::F32),
        "float16" | "f16" | "half" => Ok(DType::F16),
        "bfloat16" | "bf16" => Ok(DType::BF16),
        "float8_e4m3fn" | "f8e4m3fn" | "f8e4m3" => Ok(DType::F8E4M3Fn),
        "float8_e5m2" | "f8e5m2" => Ok(DType::F8E5M2),
        "complex64" | "c64" => Ok(DType::Complex64),
        "complex128" | "c128" => Ok(DType::Complex128),
        "int64" | "i64" | "long" => Ok(DType::I64),
        "int32" | "i32" | "int" => Ok(DType::I32),
        "int16" | "i16" | "short" => Ok(DType::I16),
        "int8" | "i8" => Ok(DType::I8),
        "uint64" | "u64" => Ok(DType::U64),
        "uint32" | "u32" => Ok(DType::U32),
        "uint16" | "u16" => Ok(DType::U16),
        "uint8" | "u8" => Ok(DType::U8),
        "bool" => Ok(DType::Bool),
        _ => Err(FireError::DTypeMismatch(format!("Unknown dtype '{s}'"))),
    }
}

#[inline]
fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

fn extract_f64_vec(t: &Tensor) -> FireResult<Vec<f64>> {
    match t.dtype() {
        DType::F64 => t.to_f64_vec(),
        DType::I64 => Ok(t.to_i64_vec()?.into_iter().map(|v| v as f64).collect()),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(f64::from).collect()),
        DType::Bool => Ok(t
            .to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect()),
        DType::I8 | DType::I16 | DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            t.to_dtype(DType::F64)?.to_f64_vec()
        }
        _ => Ok(t.to_f32_vec()?.into_iter().map(f64::from).collect()),
    }
}

fn canon_tensor(t: &Tensor) -> FireResult<Vec<f64>> {
    let vals = extract_f64_vec(t)?;
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        out.push(canon_f64(v)?);
    }
    Ok(out)
}

fn canon_complex(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re = real(t)?;
    let im = imag(t)?;
    Ok((canon_tensor(&re)?, canon_tensor(&im)?))
}

fn to_i64_vec(t: &Tensor) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_i64_vec(),
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        _ => t.to_dtype(DType::I64)?.to_i64_vec(),
    }
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
}

fn req_i64(obj: &Value, key: &str) -> FireResult<i64> {
    req_field(obj, key)?
        .as_i64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer")))
}

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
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

fn want_grads(payload: &Value) -> FireResult<bool> {
    if payload.get("return_grads").is_some_and(|v| !v.is_null()) {
        opt_bool(payload, "return_grads", false)
    } else {
        opt_bool(payload, "backward", false)
    }
}

fn validate_dim(dim: isize, ndim: usize) -> FireResult<usize> {
    let rank = ndim as isize;
    let resolved = if dim < 0 { dim + rank } else { dim };
    if resolved < 0 || resolved >= rank {
        return Err(FireError::InvalidArgument(format!(
            "Dimension {dim} out of range for ndim={ndim}"
        )));
    }
    Ok(resolved as usize)
}

fn check_nonneg_ints(val: Option<&Value>, name: &str) -> FireResult<Vec<usize>> {
    let arr = val.and_then(Value::as_array).ok_or_else(|| {
        FireError::InvalidArgument(format!("{name} must be a list of non-negative ints"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if item.is_boolean() {
            return Err(FireError::InvalidArgument(format!(
                "{name} must contain non-negative ints, got bool"
            )));
        }
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("{name} must contain non-negative ints"))
        })?;
        if n < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{name} must contain non-negative ints, got {n}"
            )));
        }
        let u = usize::try_from(n)
            .map_err(|_| FireError::InvalidArgument(format!("{name} dim overflows usize")))?;
        out.push(u);
    }
    Ok(out)
}

fn parse_i64_list(val: &Value, name: &str) -> FireResult<Vec<i64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("{name} must be an integer array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("{name} elements must be integers"))
        })?;
        out.push(n);
    }
    Ok(out)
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

fn checked_numel(shape: &[usize]) -> FireResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument("Tensor numel overflow".into()))
    })
}

fn make_w14_tensor(spec: &Value, device: Device) -> FireResult<Tensor> {
    if !spec.is_object() {
        return Err(FireError::InvalidArgument(
            "Tensor spec must be a JSON object".into(),
        ));
    }
    let dt_val = spec.get("dtype").filter(|v| !v.is_null());
    if let Some(dv) = dt_val {
        let dt = resolve_dtype(Some(dv))?;
        if dt.is_complex() {
            let shape = check_nonneg_ints(spec.get("shape"), "shape")?;
            let re_arr = spec.get("real").and_then(Value::as_array).ok_or_else(|| {
                FireError::InvalidArgument("Complex spec requires 'real' array".into())
            })?;
            let im_arr = spec.get("imag").and_then(Value::as_array).ok_or_else(|| {
                FireError::InvalidArgument("Complex spec requires 'imag' array".into())
            })?;
            if re_arr.len() != im_arr.len() {
                return Err(FireError::InvalidArgument(
                    "Complex spec requires matching real and imag lists".into(),
                ));
            }
            let numel = checked_numel(&shape)?;
            if re_arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} complex elements, got {}",
                    re_arr.len()
                )));
            }
            let re_vals: Vec<f64> = re_arr
                .iter()
                .map(|v| {
                    v.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("Complex real data must contain numbers".into())
                    })
                })
                .collect::<FireResult<_>>()?;
            let im_vals: Vec<f64> = im_arr
                .iter()
                .map(|v| {
                    v.as_f64().ok_or_else(|| {
                        FireError::InvalidArgument("Complex imag data must contain numbers".into())
                    })
                })
                .collect::<FireResult<_>>()?;
            return if dt == DType::Complex128 {
                let re_t = Tensor::from_f64(&re_vals, &shape, device)?;
                let im_t = Tensor::from_f64(&im_vals, &shape, device)?;
                complex(&re_t, &im_t)
            } else {
                let re32: Vec<f32> = re_vals.iter().map(|&v| v as f32).collect();
                let im32: Vec<f32> = im_vals.iter().map(|&v| v as f32).collect();
                let re_t = Tensor::from_f32(&re32, &shape, device)?;
                let im_t = Tensor::from_f32(&im32, &shape, device)?;
                complex(&re_t, &im_t)
            };
        }

        if let Some(vals_arr) = spec.get("values").and_then(Value::as_array) {
            let shape = check_nonneg_ints(spec.get("shape"), "shape")?;
            let numel = checked_numel(&shape)?;
            if vals_arr.len() != numel {
                return Err(FireError::ShapeMismatch(format!(
                    "Expected {numel} elements, got {}",
                    vals_arr.len()
                )));
            }
            return tensor_from_json_values(vals_arr, &shape, dt, device);
        }
    }

    let mut t = make_tensor(spec, device, false)?;
    if let Some(dv) = dt_val {
        let dt = resolve_dtype(Some(dv))?;
        if t.dtype() != dt {
            t = t.to_dtype(dt)?;
        }
    }
    Ok(t)
}

fn tensor_from_json_values(
    arr: &[Value],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let numel = arr.len();
    match dtype {
        DType::Bool => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let b = if let Some(b) = v.as_bool() {
                    b
                } else if let Some(n) = v.as_i64() {
                    n != 0
                } else if let Some(f) = v.as_f64() {
                    f != 0.0
                } else {
                    return Err(FireError::InvalidArgument(format!(
                        "Expected bool value, got {v}"
                    )));
                };
                vals.push(b);
            }
            Tensor::from_bool(&vals, shape, device)
        }
        DType::F64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected float value, got {v}"))
                })?);
            }
            Tensor::from_f64(&vals, shape, device)
        }
        DType::F32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected float value, got {v}"))
                })? as f32);
            }
            Tensor::from_f32(&vals, shape, device)
        }
        DType::I64 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected integer value, got {v}"))
                })?;
                vals.push(n);
            }
            Tensor::from_i64(&vals, shape, device)
        }
        DType::I32 => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                let n = v.as_i64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected integer value, got {v}"))
                })?;
                vals.push(i32::try_from(n).map_err(|_| {
                    FireError::InvalidArgument(format!("Value {n} out of i32 range"))
                })?);
            }
            Tensor::from_i32(&vals, shape, device)
        }
        _ => {
            let mut vals = Vec::with_capacity(numel);
            for v in arr {
                vals.push(v.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument(format!("Expected numeric value, got {v}"))
                })?);
            }
            let base = Tensor::from_f64(&vals, shape, device)?;
            base.to_dtype(dtype)
        }
    }
}

/// Shared Wave 14 weighted-loss weights (`sin((i + 1) * 0.37 + 91.0 * 1.13)`), matching
/// `pytorch_oracle_wave14_ops._weighted_loss`.
fn weighted_loss_weights(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
        vals.push((((i + 1) as f64) * 0.37 + 91.0 * 1.13).sin());
    }
    let dt = out.dtype();
    let dev = out.device();
    if dt == DType::F64 {
        Tensor::from_f64(&vals, out.dims(), dev)
    } else {
        let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32s, out.dims(), dev)?;
        if dt == DType::F32 {
            Ok(t)
        } else {
            t.to_dtype(dt)
        }
    }
}

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    if out.rank() == 0 {
        return Ok(out.clone());
    }
    let w = no_grad(|| weighted_loss_weights(out))?;
    out.mul(&w)?.sum_dims(&[], false)
}

fn complex_weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let numel = out.numel();
    let r_dt = if out.dtype() == DType::Complex128 {
        DType::F64
    } else {
        DType::F32
    };
    let mut re_v = Vec::with_capacity(numel);
    let mut im_v = Vec::with_capacity(numel);
    for i in 0..numel {
        let angle = ((i + 1) as f64) * 0.37 + 91.0 * 1.13;
        re_v.push(angle.sin());
        im_v.push(angle.cos());
    }
    let (w_re, w_im) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        if r_dt == DType::F64 {
            Ok((
                Tensor::from_f64(&re_v, out.dims(), out.device())?,
                Tensor::from_f64(&im_v, out.dims(), out.device())?,
            ))
        } else {
            let re32: Vec<f32> = re_v.iter().map(|&v| v as f32).collect();
            let im32: Vec<f32> = im_v.iter().map(|&v| v as f32).collect();
            Ok((
                Tensor::from_f32(&re32, out.dims(), out.device())?,
                Tensor::from_f32(&im32, out.dims(), out.device())?,
            ))
        }
    })?;
    let r = real(out)?.mul(&w_re)?;
    let im = imag(out)?.mul(&w_im)?;
    r.add(&im)?.sum_dims(&[], false)
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Tensor> {
    t.grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))
}

fn spawn_rank_threads<T, F>(groups: Vec<Arc<ProcessGroup>>, f: F) -> FireResult<Vec<T>>
where
    T: Send + 'static,
    F: Fn(Arc<ProcessGroup>) -> FireResult<T> + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let handles: Vec<_> = groups
        .into_iter()
        .map(|pg| {
            let f = Arc::clone(&f);
            thread::spawn(move || f(pg))
        })
        .collect();
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        let res = h
            .join()
            .map_err(|_| FireError::BackendError("Distributed worker thread panicked".into()))?;
        out.push(res?);
    }
    Ok(out)
}

fn parse_reduce_op(raw: &str) -> FireResult<DistReduceOp> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(DistReduceOp::Sum),
        "avg" => Ok(DistReduceOp::Avg),
        "min" => Ok(DistReduceOp::Min),
        "max" => Ok(DistReduceOp::Max),
        "product" | "prod" => Ok(DistReduceOp::Product),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown reduce_op '{raw}'"
        ))),
    }
}

// ============================================================================
// Group 35: FlexAttention, Sobol, MemoryFormat, StorageMut, ConvTBC, FMP, RReLU/Threshold
// ============================================================================

/// 1. `w14_flex_attention`
fn eval_w14_flex_attention(payload: &Value, device: Device) -> FireResult<Value> {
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
fn eval_w14_sobol(payload: &Value, device: Device) -> FireResult<Value> {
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
fn eval_w14_memory_format(payload: &Value, device: Device) -> FireResult<Value> {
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
fn eval_w14_storage_mut(payload: &Value, device: Device) -> FireResult<Value> {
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

/// 5. `w14_conv_tbc`
fn eval_w14_conv_tbc(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_grads(payload)?;
    let mut inp = make_w14_tensor(req_field(payload, "input")?, device)?;
    let mut w = make_w14_tensor(req_field(payload, "weight")?, device)?;
    let mut b = make_w14_tensor(req_field(payload, "bias")?, device)?;
    let pad_i = opt_i64(payload, "pad", 0)?;
    if pad_i < 0 {
        return Err(FireError::InvalidArgument(format!(
            "conv_tbc pad must be >= 0, got {pad_i}"
        )));
    }
    let pad = pad_i as usize;
    if inp.rank() != 3 || w.rank() != 3 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(
            "conv_tbc expects input[T,B,Cin], weight[K,Cin,Cout], bias[Cout]".into(),
        ));
    }
    if inp.dims()[2] != w.dims()[1] || w.dims()[2] != b.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc channel mismatch: input={}, weight={}, bias={}",
            inp.shape(),
            w.shape(),
            b.shape()
        )));
    }
    if inp.dims()[0] + 2 * pad < w.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc padded time {} < kernel {}",
            inp.dims()[0] + 2 * pad,
            w.dims()[0]
        )));
    }

    if bwd {
        inp = inp.detach().clone_tensor()?.with_requires_grad(true);
        w = w.detach().clone_tensor()?.with_requires_grad(true);
        b = b.detach().clone_tensor()?.with_requires_grad(true);
    }

    let out = conv_tbc(&inp, &w, &b, pad)?;
    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_input".into(),
            json!(canon_tensor(&require_grad(&inp, "input")?)?),
        );
        res.insert(
            "grad_weight".into(),
            json!(canon_tensor(&require_grad(&w, "weight")?)?),
        );
        res.insert(
            "grad_bias".into(),
            json!(canon_tensor(&require_grad(&b, "bias")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 6. `w14_fractional_max_pool`
fn eval_w14_fractional_max_pool(payload: &Value, device: Device) -> FireResult<Value> {
    let dims_i = req_i64(payload, "dims")?;
    if dims_i != 2 && dims_i != 3 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool dims must be 2 or 3, got {dims_i}"
        )));
    }
    let dims = dims_i as usize;
    let bwd = want_grads(payload)?;
    let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
    if x.rank() != dims + 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Expected {}D input, got {}",
            dims + 2,
            x.shape()
        )));
    }
    let ks = parse_i64_list(req_field(payload, "kernel_size")?, "kernel_size")?;
    let osize = parse_i64_list(req_field(payload, "output_size")?, "output_size")?;
    if ks.len() != dims
        || osize.len() != dims
        || ks.iter().any(|&v| v <= 0)
        || osize.iter().any(|&v| v <= 0)
    {
        return Err(FireError::InvalidArgument(format!(
            "Invalid kernel_size={ks:?} or output_size={osize:?}"
        )));
    }
    for i in 0..dims {
        let req_len = (osize[i] as usize) + (ks[i] as usize) - 1;
        if req_len > x.dims()[2 + i] {
            return Err(FireError::InvalidArgument(format!(
                "output_size[{i}]+kernel_size[{i}]-1={req_len} exceeds input dim {}",
                x.dims()[2 + i]
            )));
        }
    }
    let rs = make_w14_tensor(req_field(payload, "random_samples")?, device)?;
    let exp_rs = [x.dims()[0], x.dims()[1], dims];
    if rs.dims() != exp_rs {
        return Err(FireError::ShapeMismatch(format!(
            "random_samples shape {:?} != {exp_rs:?}",
            rs.dims()
        )));
    }
    let rs_vals = extract_f64_vec(&rs)?;
    if rs_vals.iter().any(|&v| !(0.0..1.0).contains(&v)) {
        return Err(FireError::InvalidArgument(
            "random_samples values must be in [0, 1)".into(),
        ));
    }

    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }

    let (out, idx) = if dims == 2 {
        fractional_max_pool2d_with_indices(
            &x,
            [ks[0] as usize, ks[1] as usize],
            [osize[0] as usize, osize[1] as usize],
            Some(&rs),
            None,
        )?
    } else {
        fractional_max_pool3d_with_indices(
            &x,
            [ks[0] as usize, ks[1] as usize, ks[2] as usize],
            [osize[0] as usize, osize[1] as usize, osize[2] as usize],
            Some(&rs),
            None,
        )?
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    res.insert("indices_shape".into(), json!(idx.dims()));
    res.insert("indices".into(), json!(to_i64_vec(&idx)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor(&require_grad(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 7. `w14_rrelu_threshold`
fn eval_w14_rrelu_threshold(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;
    let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
    if bwd {
        x = x.detach().clone_tensor()?.with_requires_grad(true);
    }

    let out = match fn_name {
        "threshold" => {
            let thresh = req_f64(payload, "threshold")?;
            let val = req_f64(payload, "value")?;
            threshold(&x, thresh, val)?
        }
        "rrelu" => {
            let lower = opt_f64(payload, "lower", 0.125)?;
            let upper = opt_f64(payload, "upper", 1.0 / 3.0)?;
            if lower > upper {
                return Err(FireError::InvalidArgument(format!(
                    "rrelu requires lower <= upper, got lower={lower}, upper={upper}"
                )));
            }
            rrelu(&x, lower, upper, false, None)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown w14_rrelu_threshold fn '{other}'"
            )));
        }
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if bwd {
        weighted_loss(&out)?.backward()?;
        res.insert(
            "grad_x".into(),
            json!(canon_tensor(&require_grad(&x, "x")?)?),
        );
    }
    Ok(Value::Object(res))
}

// ============================================================================
// Group 36: Sparse BSR/BSC, SampledAddmm, 2:4 Semi-Structured, Copy Ops & Aliases
// ============================================================================

fn parse_pos_blocksize(payload: &Value, ctx: &str) -> FireResult<(usize, usize)> {
    let bs = parse_i64_list(req_field(payload, "blocksize")?, "blocksize")?;
    if bs.len() != 2 || bs[0] <= 0 || bs[1] <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "{ctx} requires positive 2-element blocksize"
        )));
    }
    Ok((bs[0] as usize, bs[1] as usize))
}

/// 8. `w14_sparse_bsr`
fn eval_w14_sparse_bsr(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "to_sparse_bsr" => {
            let dense = make_w14_tensor(req_field(payload, "dense")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "to_sparse_bsr")?;
            if dense.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "to_sparse_bsr requires 2D dense tensor".into(),
                ));
            }
            if !dense.dims()[0].is_multiple_of(br) || !dense.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "Shape {:?} not divisible by blocksize [{br}, {bc}]",
                    dense.dims()
                )));
            }
            let bsr = SparseBsrTensor::from_dense(&dense, (br, bc))?;
            Ok(json!({
                "shape": bsr.shape().dims(),
                "blocksize": [br, bc],
                "crow_indices": to_i64_vec(bsr.crow_indices())?,
                "col_indices": to_i64_vec(bsr.col_indices())?,
                "values_shape": bsr.values().dims(),
                "values": canon_tensor(bsr.values())?,
                "dense_values": canon_tensor(&bsr.to_dense()?)?,
            }))
        }
        "to_dense" => {
            let crow_v = parse_i64_list(req_field(payload, "crow_indices")?, "crow_indices")?;
            let col_v = parse_i64_list(req_field(payload, "col_indices")?, "col_indices")?;
            let crow = Tensor::from_i64(&crow_v, &[crow_v.len()], device)?;
            let col = Tensor::from_i64(&col_v, &[col_v.len()], device)?;
            let vals = make_w14_tensor(req_field(payload, "values")?, device)?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let bsr = SparseBsrTensor::new(crow, col, vals, Shape::try_new(&size)?)
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            let dense = bsr
                .to_dense()
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            Ok(json!({
                "shape": dense.dims(),
                "values": canon_tensor(&dense)?,
            }))
        }
        "bsr_mm" | "bsr_addmm" => {
            let dense_a = make_w14_tensor(req_field(payload, "dense_a")?, device)?;
            let mut dense_b = make_w14_tensor(req_field(payload, "dense_b")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, fn_name)?;
            if dense_a.rank() != 2 || dense_b.rank() != 2 {
                return Err(FireError::InvalidArgument(format!(
                    "{fn_name} requires 2D matrices"
                )));
            }
            if !dense_a.dims()[0].is_multiple_of(br) || !dense_a.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "dense_a {:?} not divisible by blocksize [{br}, {bc}]",
                    dense_a.dims()
                )));
            }
            if dense_a.dims()[1] != dense_b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "matmul shape mismatch {:?} @ {:?}",
                    dense_a.dims(),
                    dense_b.dims()
                )));
            }

            let bsr_raw = SparseBsrTensor::from_dense(&dense_a, (br, bc))?;
            let nnz_b = bsr_raw.nnz_blocks();
            let bsr_vals = if bwd {
                bsr_raw
                    .values()
                    .detach()
                    .clone_tensor()?
                    .with_requires_grad(true)
            } else {
                bsr_raw.values().clone()
            };
            let bsr = SparseBsrTensor::new(
                bsr_raw.crow_indices().clone(),
                bsr_raw.col_indices().clone(),
                bsr_vals.clone(),
                bsr_raw.shape().clone(),
            )?;
            if bwd {
                dense_b = dense_b.detach().clone_tensor()?.with_requires_grad(true);
            }

            if fn_name == "bsr_mm" {
                let out = bsr_mm(&bsr, &dense_b)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("nnz_blocks".into(), json!(nnz_b));
                res.insert("values".into(), json!(canon_tensor(&out)?));
                if bwd {
                    weighted_loss(&out)?.backward()?;
                    res.insert(
                        "grad_bsr_values".into(),
                        json!(canon_tensor(&require_grad(&bsr_vals, "bsr_values")?)?),
                    );
                    res.insert(
                        "grad_b".into(),
                        json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                    );
                }
                return Ok(Value::Object(res));
            }

            let mut bias = make_w14_tensor(req_field(payload, "bias")?, device)?;
            let beta = opt_f64(payload, "beta", 1.0)?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            let exp_bias = [dense_a.dims()[0], dense_b.dims()[1]];
            if bias.dims() != exp_bias {
                return Err(FireError::ShapeMismatch(format!(
                    "bias shape {:?} != {exp_bias:?}",
                    bias.dims()
                )));
            }
            if bwd {
                bias = bias.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = bsr_addmm(&bias, &bsr, &dense_b, beta, alpha)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("nnz_blocks".into(), json!(nnz_b));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_bias".into(),
                    json!(canon_tensor(&require_grad(&bias, "bias")?)?),
                );
                res.insert(
                    "grad_bsr_values".into(),
                    json!(canon_tensor(&require_grad(&bsr_vals, "bsr_values")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_sparse_bsr fn '{other}'"
        ))),
    }
}

/// 9. `w14_sparse_bsc`
fn eval_w14_sparse_bsc(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "to_sparse_bsc" => {
            let dense = make_w14_tensor(req_field(payload, "dense")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "to_sparse_bsc")?;
            if dense.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "to_sparse_bsc requires 2D dense tensor".into(),
                ));
            }
            if !dense.dims()[0].is_multiple_of(br) || !dense.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "Shape {:?} not divisible by blocksize [{br}, {bc}]",
                    dense.dims()
                )));
            }
            let bsc = SparseBscTensor::from_dense(&dense, (br, bc))?;
            Ok(json!({
                "shape": bsc.shape().dims(),
                "blocksize": [br, bc],
                "ccol_indices": to_i64_vec(bsc.ccol_indices())?,
                "row_indices": to_i64_vec(bsc.row_indices())?,
                "values_shape": bsc.values().dims(),
                "values": canon_tensor(bsc.values())?,
                "dense_values": canon_tensor(&bsc.to_dense()?)?,
            }))
        }
        "to_dense" => {
            let ccol_v = parse_i64_list(req_field(payload, "ccol_indices")?, "ccol_indices")?;
            let row_v = parse_i64_list(req_field(payload, "row_indices")?, "row_indices")?;
            let ccol = Tensor::from_i64(&ccol_v, &[ccol_v.len()], device)?;
            let row = Tensor::from_i64(&row_v, &[row_v.len()], device)?;
            let vals = make_w14_tensor(req_field(payload, "values")?, device)?;
            let size = check_nonneg_ints(payload.get("size"), "size")?;
            let bsc = SparseBscTensor::new(ccol, row, vals, Shape::try_new(&size)?)
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            let dense = bsc
                .to_dense()
                .map_err(|e| FireError::ShapeMismatch(e.to_string()))?;
            Ok(json!({
                "shape": dense.dims(),
                "values": canon_tensor(&dense)?,
            }))
        }
        "bsc_mm" => {
            let dense_a = make_w14_tensor(req_field(payload, "dense_a")?, device)?;
            let mut dense_b = make_w14_tensor(req_field(payload, "dense_b")?, device)?;
            let (br, bc) = parse_pos_blocksize(payload, "bsc_mm")?;
            if dense_a.rank() != 2 || dense_b.rank() != 2 {
                return Err(FireError::InvalidArgument(
                    "bsc_mm requires 2D matrices".into(),
                ));
            }
            if !dense_a.dims()[0].is_multiple_of(br) || !dense_a.dims()[1].is_multiple_of(bc) {
                return Err(FireError::ShapeMismatch(format!(
                    "dense_a {:?} not divisible by blocksize [{br}, {bc}]",
                    dense_a.dims()
                )));
            }
            if dense_a.dims()[1] != dense_b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "matmul shape mismatch {:?} @ {:?}",
                    dense_a.dims(),
                    dense_b.dims()
                )));
            }

            let bsc_raw = SparseBscTensor::from_dense(&dense_a, (br, bc))?;
            let nnz_b = bsc_raw.nnz_blocks();
            let bsc_vals = if bwd {
                bsc_raw
                    .values()
                    .detach()
                    .clone_tensor()?
                    .with_requires_grad(true)
            } else {
                bsc_raw.values().clone()
            };
            let bsc = SparseBscTensor::new(
                bsc_raw.ccol_indices().clone(),
                bsc_raw.row_indices().clone(),
                bsc_vals.clone(),
                bsc_raw.shape().clone(),
            )?;
            if bwd {
                dense_b = dense_b.detach().clone_tensor()?.with_requires_grad(true);
            }

            let out = bsc_mm(&bsc, &dense_b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("nnz_blocks".into(), json!(nnz_b));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_bsc_values".into(),
                    json!(canon_tensor(&require_grad(&bsc_vals, "bsc_values")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&dense_b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_sparse_bsc fn '{other}'"
        ))),
    }
}

/// 10. `w14_sampled_addmm`
fn eval_w14_sampled_addmm(payload: &Value, device: Device) -> FireResult<Value> {
    let bwd = want_grads(payload)?;
    let mut mat1 = make_w14_tensor(req_field(payload, "mat1")?, device)?;
    let mut mat2 = make_w14_tensor(req_field(payload, "mat2")?, device)?;
    let beta = opt_f64(payload, "beta", 1.0)?;
    let alpha = opt_f64(payload, "alpha", 1.0)?;

    let (crow, col, mut csr_vals, size) = if let Some(cd_spec) = payload.get("csr_dense") {
        let csr_dense = make_w14_tensor(cd_spec, device)?;
        if csr_dense.rank() != 2 {
            return Err(FireError::ShapeMismatch("csr_dense must be 2D".into()));
        }
        let csr_raw = SparseCsrTensor::from_dense(&csr_dense)?;
        (
            csr_raw.crow_indices().clone(),
            csr_raw.col_indices().clone(),
            csr_raw.values().detach().clone_tensor()?,
            csr_raw.shape().clone(),
        )
    } else {
        let crow_v = parse_i64_list(req_field(payload, "crow_indices")?, "crow_indices")?;
        let col_v = parse_i64_list(req_field(payload, "col_indices")?, "col_indices")?;
        let crow = Tensor::from_i64(&crow_v, &[crow_v.len()], device)?;
        let col = Tensor::from_i64(&col_v, &[col_v.len()], device)?;
        let vals = make_w14_tensor(req_field(payload, "csr_values")?, device)?
            .detach()
            .clone_tensor()?;
        let sz = check_nonneg_ints(payload.get("size"), "size")?;
        (crow, col, vals, Shape::try_new(&sz)?)
    };

    if mat1.rank() != 2 || mat2.rank() != 2 || size.rank() != 2 {
        return Err(FireError::ShapeMismatch(
            "sampled_addmm requires 2D csr, mat1, mat2".into(),
        ));
    }
    if mat1.dims()[0] != size.dims()[0]
        || mat2.dims()[1] != size.dims()[1]
        || mat1.dims()[1] != mat2.dims()[0]
    {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm shape mismatch: csr={size}, mat1={}, mat2={}",
            mat1.shape(),
            mat2.shape()
        )));
    }

    if bwd {
        csr_vals = csr_vals.with_requires_grad(true);
        mat1 = mat1.detach().clone_tensor()?.with_requires_grad(true);
        mat2 = mat2.detach().clone_tensor()?.with_requires_grad(true);
    }

    let csr = SparseCsrTensor::new(crow, col, csr_vals.clone(), size)?;
    let out = sampled_addmm(&csr, &mat1, &mat2, beta, alpha)?;

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.shape().dims()));
    res.insert(
        "crow_indices".into(),
        json!(to_i64_vec(out.crow_indices())?),
    );
    res.insert("col_indices".into(), json!(to_i64_vec(out.col_indices())?));
    res.insert("values".into(), json!(canon_tensor(out.values())?));
    res.insert(
        "dense_values".into(),
        json!(canon_tensor(&out.to_dense()?)?),
    );

    if bwd {
        weighted_loss(out.values())?.backward()?;
        res.insert(
            "grad_csr_values".into(),
            json!(canon_tensor(&require_grad(&csr_vals, "csr_values")?)?),
        );
        res.insert(
            "grad_mat1".into(),
            json!(canon_tensor(&require_grad(&mat1, "mat1")?)?),
        );
        res.insert(
            "grad_mat2".into(),
            json!(canon_tensor(&require_grad(&mat2, "mat2")?)?),
        );
    }
    Ok(Value::Object(res))
}

/// 11. `w14_semi_structured_2_4`
fn eval_w14_semi_structured_2_4(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "prune_to_dense" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() != 2 || x.dims()[1] == 0 || !x.dims()[1].is_multiple_of(4) {
                return Err(FireError::ShapeMismatch(format!(
                    "2:4 semi-structured expects 2D [M, K] with K > 0 and K % 4 == 0, got {}",
                    x.shape()
                )));
            }
            let ss = SparseSemiStructuredTensor::from_dense(&x, true)?;
            let pruned = ss.to_dense()?;
            let comp = ss.compressed_values();
            let meta_bytes = ss.metadata().to_bytes()?;
            let all_2 = meta_bytes
                .iter()
                .all(|&b| (b & 0b11) < ((b >> 2) & 0b11) && (b >> 4) == 0);
            Ok(json!({
                "shape": pruned.dims(),
                "values": canon_tensor(&pruned)?,
                "compressed_shape": comp.dims(),
                "compressed_values": canon_tensor(comp)?,
                "nnz_per_group_all_2": all_2,
            }))
        }
        "mm" => {
            let mut a = make_w14_tensor(req_field(payload, "a")?, device)?;
            let mut b = make_w14_tensor(req_field(payload, "b")?, device)?;
            if a.rank() != 2 || a.dims()[1] == 0 || !a.dims()[1].is_multiple_of(4) {
                return Err(FireError::ShapeMismatch(format!(
                    "2:4 semi-structured expects 2D [M, K] with K > 0 and K % 4 == 0, got {}",
                    a.shape()
                )));
            }
            if b.rank() != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "semi_structured mm expects 2D b, got {}",
                    b.shape()
                )));
            }
            if a.dims()[1] != b.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "mm shape mismatch {} @ {}",
                    a.shape(),
                    b.shape()
                )));
            }
            if bwd {
                a = a.detach().clone_tensor()?.with_requires_grad(true);
                b = b.detach().clone_tensor()?.with_requires_grad(true);
            }
            let ss = SparseSemiStructuredTensor::from_dense(&a, true)?;
            let out = semi_structured_mm(&ss, &b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_a".into(),
                    json!(canon_tensor(&require_grad(&a, "a")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_semi_structured_2_4 fn '{other}'"
        ))),
    }
}

/// 12. `w14_copy_ops`
fn eval_w14_copy_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

/// Exact PyTorch `torch.can_cast(from, to)` category lattice:
/// complex cannot narrow to non-complex; float cannot narrow to int/bool; non-bool cannot narrow to bool.
const fn torch_can_cast(from: DType, to: DType) -> bool {
    if from.is_complex() && !to.is_complex() {
        return false;
    }
    if from.is_floating_point() && !to.is_floating_point() && !to.is_complex() {
        return false;
    }
    if !matches!(from, DType::Bool) && matches!(to, DType::Bool) {
        return false;
    }
    true
}

/// Exact PyTorch `torch.result_type(tensor_dtype, python_scalar)` promotion rule.
fn result_type_with_scalar(dt: DType, scalar: &Value) -> FireResult<DType> {
    if scalar.is_boolean() {
        Ok(dt)
    } else if scalar.is_i64() || scalar.is_u64() {
        if dt == DType::Bool {
            Ok(DType::I64)
        } else {
            Ok(dt)
        }
    } else if scalar.is_f64() {
        if dt.is_floating_point() || dt.is_complex() {
            Ok(dt)
        } else {
            Ok(DType::F32)
        }
    } else {
        Err(FireError::InvalidArgument(format!(
            "Unsupported scalar_b value: {scalar}"
        )))
    }
}

fn tril_flat_indices(n: usize, diag: isize) -> Vec<i64> {
    let mut indices = Vec::new();
    for i in 0..n {
        let i_s = i as isize;
        for j in 0..n {
            if (j as isize) <= i_s + diag {
                indices.push((i * n + j) as i64);
            }
        }
    }
    indices
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

fn solve_tril_matrix_dim(vec_len: usize, diag: isize) -> FireResult<usize> {
    if diag <= 0 {
        let disc = 8u128
            .checked_mul(vec_len as u128)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                FireError::InvalidArgument("vec_to_tril_matrix length overflow".into())
            })?;
        let s = isqrt_u128(disc);
        if s * s != disc || !(s - 1).is_multiple_of(2) {
            return Err(FireError::InvalidArgument(format!(
                "vec_to_tril_matrix: length {vec_len} is not a valid triangular length for diag={diag}"
            )));
        }
        let k = ((s - 1) / 2) as usize;
        let offset = (-diag) as usize;
        Ok(k + offset)
    } else {
        // Positive diag: find unique n >= 1 with count(j <= i + diag) == vec_len.
        let mut n = 1usize;
        loop {
            let count = tril_flat_indices(n, diag).len();
            if count == vec_len {
                return Ok(n);
            }
            if count > vec_len {
                return Err(FireError::InvalidArgument(format!(
                    "vec_to_tril_matrix: length {vec_len} is not a valid triangular length for diag={diag}"
                )));
            }
            n += 1;
        }
    }
}

/// 13. `w14_cross_aliases`
fn eval_w14_cross_aliases(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_grads(payload)?;

    match fn_name {
        "can_cast" => {
            let dt_from = resolve_dtype(payload.get("from_dtype"))?;
            let dt_to = resolve_dtype(payload.get("to_dtype"))?;
            Ok(json!({
                "from_dtype": canon_dtype_name(dt_from),
                "to_dtype": canon_dtype_name(dt_to),
                "can_cast": torch_can_cast(dt_from, dt_to),
            }))
        }
        "result_type" => {
            let dt_a = resolve_dtype(payload.get("dtype_a"))?;
            let rt = if let Some(sb) = payload.get("scalar_b") {
                result_type_with_scalar(dt_a, sb)?
            } else {
                let dt_b = resolve_dtype(payload.get("dtype_b"))?;
                DType::promote(dt_a, dt_b)
            };
            Ok(json!({ "result_dtype": canon_dtype_name(rt) }))
        }
        "scalar_tensor" => {
            let val = req_field(payload, "value")?;
            let dt_val = payload
                .get("dtype")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| Value::String("float32".into()));
            let dt = resolve_dtype(Some(&dt_val))?;
            let out = if dt == DType::Bool {
                let b = if let Some(bv) = val.as_bool() {
                    bv
                } else if let Some(iv) = val.as_i64() {
                    iv != 0
                } else if let Some(fv) = val.as_f64() {
                    fv != 0.0
                } else {
                    return Err(FireError::InvalidArgument(
                        "scalar_tensor value must be bool or number".into(),
                    ));
                };
                Tensor::from_bool(&[b], &[], device)?
            } else {
                let f = if let Some(fv) = val.as_f64() {
                    fv
                } else if let Some(bv) = val.as_bool() {
                    if bv {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    return Err(FireError::InvalidArgument(
                        "scalar_tensor value must be numeric".into(),
                    ));
                };
                Tensor::full_with_dtype(&[], f, dt, device)?
            };
            let vals: Vec<Value> = if dt == DType::Bool {
                vec![Value::Bool(out.to_bool_vec()?[0])]
            } else if !dt.is_floating_point() && !dt.is_complex() {
                vec![Value::from(to_i64_vec(&out)?[0])]
            } else {
                vec![Value::from(canon_f64(extract_f64_vec(&out)?[0])?)]
            };
            Ok(json!({
                "shape": out.dims(),
                "ndim": out.rank(),
                "dtype": canon_dtype_name(dt),
                "values": vals,
            }))
        }
        "frobenius_norm" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let dims: Vec<isize> = match payload.get("dim") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i64_list(v, "dim")?;
                    let mut ds = Vec::with_capacity(raw.len());
                    for d in raw {
                        ds.push(validate_dim(d as isize, x.rank())? as isize);
                    }
                    ds
                }
                _ => (0..x.rank()).map(|d| d as isize).collect(),
            };
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let out = x.vector_norm(2.0, &dims, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "nuclear_norm" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "nuclear_norm requires ndim >= 2, got {}",
                    x.rank()
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let dims = match payload.get("dim") {
                Some(v) if !v.is_null() => {
                    let raw = parse_i64_list(v, "dim")?;
                    if raw.len() != 2 {
                        return Err(FireError::InvalidArgument(
                            "nuclear_norm dim must have length 2".into(),
                        ));
                    }
                    let d0 = validate_dim(raw[0] as isize, x.rank())? as isize;
                    let d1 = validate_dim(raw[1] as isize, x.rank())? as isize;
                    (d0, d1)
                }
                _ => (-2isize, -1isize),
            };
            let out = matrix_norm(&x, MatrixNormOrd::Nuc, dims, keepdim)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "chain_matmul" => {
            let raw_mats = payload
                .get("matrices")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    FireError::InvalidArgument(
                        "chain_matmul requires non-empty matrices list".into(),
                    )
                })?;
            if raw_mats.is_empty() {
                return Err(FireError::InvalidArgument(
                    "chain_matmul requires non-empty matrices list".into(),
                ));
            }
            let mut mats = Vec::with_capacity(raw_mats.len());
            for m_spec in raw_mats {
                let mut m = make_w14_tensor(m_spec, device)?;
                if bwd {
                    m = m.detach().clone_tensor()?.with_requires_grad(true);
                }
                mats.push(m);
            }
            let out = if mats.len() == 1 {
                mats[0].clone()
            } else {
                let refs: Vec<&Tensor> = mats.iter().collect();
                linalg_multi_dot(&refs)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                let mut grads = Vec::with_capacity(mats.len());
                for (i, m) in mats.iter().enumerate() {
                    grads.push(canon_tensor(&require_grad(m, &format!("matrices[{i}]"))?)?);
                }
                res.insert("grads".into(), json!(grads));
            }
            Ok(Value::Object(res))
        }
        "dist" => {
            let mut a = make_w14_tensor(req_field(payload, "a")?, device)?;
            let mut b = make_w14_tensor(req_field(payload, "b")?, device)?;
            let p = opt_f64(payload, "p", 2.0)?;
            if bwd {
                a = a.detach().clone_tensor()?.with_requires_grad(true);
                b = b.detach().clone_tensor()?.with_requires_grad(true);
            }
            let diff = a.sub(&b)?;
            let out = diff.vector_norm(p, &[], false)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                out.backward()?;
                res.insert(
                    "grad_a".into(),
                    json!(canon_tensor(&require_grad(&a, "a")?)?),
                );
                res.insert(
                    "grad_b".into(),
                    json!(canon_tensor(&require_grad(&b, "b")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "adjoint" => {
            let mut x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "adjoint requires ndim >= 2, got {}",
                    x.rank()
                )));
            }
            if bwd {
                x = x.detach().clone_tensor()?.with_requires_grad(true);
            }
            let out = if x.dtype().is_complex() {
                x.conj()?.transpose(-2, -1)?
            } else {
                x.transpose(-2, -1)?
            };
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("dtype".into(), json!(canon_dtype_name(out.dtype())));
                res.insert("real".into(), json!(re));
                res.insert("imag".into(), json!(im));
                if bwd {
                    complex_weighted_loss(&out)?.backward()?;
                    let gx = require_grad(&x, "x")?;
                    let (gre, gim) = canon_complex(&gx)?;
                    res.insert("grad_x_real".into(), json!(gre));
                    res.insert("grad_x_imag".into(), json!(gim));
                }
                return Ok(Value::Object(res));
            }
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if bwd {
                weighted_loss(&out)?.backward()?;
                res.insert(
                    "grad_x".into(),
                    json!(canon_tensor(&require_grad(&x, "x")?)?),
                );
            }
            Ok(Value::Object(res))
        }
        "conj_physical" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            if x.dtype().is_complex() {
                let out = x.conj()?.clone_tensor()?;
                let (re, im) = canon_complex(&out)?;
                return Ok(json!({
                    "shape": out.dims(),
                    "dtype": canon_dtype_name(out.dtype()),
                    "real": re,
                    "imag": im,
                }));
            }
            let out = x.clone_tensor()?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "gumbel_softmax" => {
            let logits = make_w14_tensor(req_field(payload, "logits")?, device)?;
            let tau = opt_f64(payload, "tau", 1.0)?;
            let hard = opt_bool(payload, "hard", true)?;
            let dim = validate_dim(opt_isize(payload, "dim", -1)?, logits.rank())? as isize;
            if !tau.is_finite() || tau <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "gumbel_softmax requires tau > 0, got {tau}"
                )));
            }
            let seed = opt_i64(payload, "seed", 0)? as u64;
            let mut rng = Generator::new(seed);
            let out = gumbel_softmax(&logits, tau, hard, dim, &mut rng)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "tril_matrix_to_vec" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let rank = x.rank();
            if rank < 2 || x.dims()[rank - 1] != x.dims()[rank - 2] {
                return Err(FireError::ShapeMismatch(format!(
                    "tril_matrix_to_vec requires square [..., N, N], got {}",
                    x.shape()
                )));
            }
            let diag = opt_isize(payload, "diag", 0)?;
            let n = x.dims()[rank - 1];
            let batch = &x.dims()[..rank - 2];
            let idx_1d = tril_flat_indices(n, diag);
            let m = idx_1d.len();
            let mut out_dims = Vec::with_capacity(batch.len() + 1);
            out_dims.extend_from_slice(batch);
            out_dims.push(m);
            let out = if m == 0 || x.numel() == 0 {
                Tensor::zeros(&out_dims, x.dtype(), device)?
            } else {
                let mut flat_dims = Vec::with_capacity(batch.len() + 1);
                flat_dims.extend_from_slice(batch);
                flat_dims.push(n * n);
                let flat = x.reshape(&flat_dims)?;
                let mut idx_view = vec![1usize; batch.len()];
                idx_view.push(m);
                let idx_exp = Tensor::from_i64(&idx_1d, &idx_view, device)?.expand(&out_dims)?;
                flat.gather(-1, &idx_exp)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "vec_to_tril_matrix" => {
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let rank = x.rank();
            if rank < 1 {
                return Err(FireError::ShapeMismatch(
                    "vec_to_tril_matrix requires ndim >= 1".into(),
                ));
            }
            let diag = opt_isize(payload, "diag", 0)?;
            let vec_len = x.dims()[rank - 1];
            let n = solve_tril_matrix_dim(vec_len, diag)?;
            let batch = &x.dims()[..rank - 1];
            let mut mat_dims = Vec::with_capacity(batch.len() + 2);
            mat_dims.extend_from_slice(batch);
            mat_dims.extend_from_slice(&[n, n]);
            let idx_1d = tril_flat_indices(n, diag);
            let out = if idx_1d.is_empty() || x.numel() == 0 {
                Tensor::zeros(&mat_dims, x.dtype(), device)?
            } else {
                let mut idx_view = vec![1usize; batch.len()];
                idx_view.push(vec_len);
                let idx_exp = Tensor::from_i64(&idx_1d, &idx_view, device)?.expand(x.dims())?;
                let mut flat_dims = Vec::with_capacity(batch.len() + 1);
                flat_dims.extend_from_slice(batch);
                flat_dims.push(n * n);
                Tensor::zeros(&flat_dims, x.dtype(), device)?
                    .scatter_add(-1, &idx_exp, &x)?
                    .reshape(&mat_dims)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_cross_aliases fn '{other}'"
        ))),
    }
}

// ============================================================================
// Group 37: `w14_compile_op` (24 New Wave 14 IrOps + 2 Composed Graphs)
// ============================================================================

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
fn eval_w14_compile_op(payload: &Value, device: Device) -> FireResult<Value> {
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

// ============================================================================
// Group 38: Distributed Collectives, Interleaved PP, FSDP2, DTensor & Constraints
// ============================================================================

struct StageLinear {
    lin: Linear,
    with_relu: bool,
}

impl StageLinear {
    fn new(w: Tensor, b: Tensor, with_relu: bool) -> FireResult<Self> {
        Ok(Self {
            lin: Linear::from_tensors(w, Some(b))?,
            with_relu,
        })
    }
}

impl Module for StageLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let y = self.lin.forward(x)?;
        if self.with_relu {
            y.relu()
        } else {
            Ok(y)
        }
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.lin.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.lin.named_parameters()
    }
}

struct TwoLayerReluMlp {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerReluMlp {
    fn new(w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> FireResult<Self> {
        Ok(Self {
            fc1: Linear::from_tensors(w1, Some(b1))?,
            fc2: Linear::from_tensors(w2, Some(b2))?,
        })
    }
}

impl Module for TwoLayerReluMlp {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        self.fc2.forward(&h)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(4);
        out.push(("w1".into(), self.fc1.weight().clone()));
        if let Some(b1) = self.fc1.bias() {
            out.push(("b1".into(), b1.clone()));
        }
        out.push(("w2".into(), self.fc2.weight().clone()));
        if let Some(b2) = self.fc2.bias() {
            out.push(("b2".into(), b2.clone()));
        }
        out
    }
}

fn parse_f32_row(val: &Value, name: &str) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("{name} must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(
            item.as_f64()
                .ok_or_else(|| FireError::InvalidArgument(format!("{name} must contain numbers")))?
                as f32,
        );
    }
    Ok(out)
}

/// 15. `w14_dist_collectives_pp`
fn eval_w14_dist_collectives_pp(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "reduce" => {
            let ws_i = req_i64(payload, "world_size")?;
            let dst_i = req_i64(payload, "dst")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 || dst_i < 0 || dst_i >= ws_i {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid world_size={ws_i} or dst={dst_i}"
                )));
            }
            let ws = ws_i as usize;
            let dst = dst_i as usize;
            let raw_rows = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("inputs_per_rank must be an array".into())
                })?;
            if raw_rows.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut rows = Vec::with_capacity(ws);
            for row_v in raw_rows {
                rows.push(parse_f32_row(row_v, "inputs_per_rank")?);
            }
            if rows.iter().any(|r| r.len() != rows[0].len()) {
                return Err(FireError::ShapeMismatch(
                    "All rank tensors must have identical shapes".into(),
                ));
            }

            let rows_arc = Arc::new(rows);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let data = &rows_arc[r];
                let t = Tensor::from_f32(data, &[data.len()], device)?;
                let _ = reduce(&pg, &t, dst, rop, false)?;
                canon_tensor(&t)
            })?;
            Ok(json!({
                "dst": dst,
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "dst_output": outputs[dst],
                "outputs_per_rank": outputs,
            }))
        }

        "all_reduce_coalesced" => {
            let ws_i = req_i64(payload, "world_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let raw_per_rank = req_field(payload, "tensors_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("tensors_per_rank must be an array".into())
                })?;
            if raw_per_rank.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "tensors_per_rank must have world_size non-empty lists".into(),
                ));
            }
            let mut per_rank: Vec<Vec<Vec<f32>>> = Vec::with_capacity(ws);
            for rank_v in raw_per_rank {
                let arr = rank_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch("tensors_per_rank entries must be lists".into())
                })?;
                let mut rank_ts = Vec::with_capacity(arr.len());
                for tv in arr {
                    rank_ts.push(parse_f32_row(tv, "tensors_per_rank")?);
                }
                per_rank.push(rank_ts);
            }
            let num_t = per_rank[0].len();
            if num_t == 0 || per_rank.iter().any(|r| r.len() != num_t) {
                return Err(FireError::ShapeMismatch(
                    "All ranks must provide the same non-empty number of tensors".into(),
                ));
            }
            for idx in 0..num_t {
                let len0 = per_rank[0][idx].len();
                if per_rank.iter().any(|r| r[idx].len() != len0) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Tensor {idx} shape mismatch across ranks"
                    )));
                }
            }

            let per_rank_arc = Arc::new(per_rank);
            let groups = ProcessGroup::init_inproc(ws)?;
            let rank_outs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let mut ts = Vec::with_capacity(num_t);
                for data in &per_rank_arc[r] {
                    ts.push(Tensor::from_f32(data, &[data.len()], device)?);
                }
                let _ = all_reduce_coalesced(&pg, &ts, rop, false)?;
                let mut out_vecs = Vec::with_capacity(num_t);
                for t in &ts {
                    out_vecs.push(canon_tensor(t)?);
                }
                Ok(out_vecs)
            })?;
            Ok(json!({
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "num_tensors": num_t,
                "reduced_tensors": rank_outs[0],
            }))
        }

        "reduce_scatter" => {
            let ws_i = req_i64(payload, "world_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let raw_lists = req_field(payload, "input_lists_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("input_lists_per_rank must be an array".into())
                })?;
            if raw_lists.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "input_lists_per_rank must be world_size x world_size".into(),
                ));
            }
            let mut lists: Vec<Vec<Vec<f32>>> = Vec::with_capacity(ws);
            for row_v in raw_lists {
                let arr = row_v.as_array().ok_or_else(|| {
                    FireError::ShapeMismatch(
                        "input_lists_per_rank must be world_size x world_size".into(),
                    )
                })?;
                if arr.len() != ws {
                    return Err(FireError::ShapeMismatch(
                        "input_lists_per_rank must be world_size x world_size".into(),
                    ));
                }
                let mut row = Vec::with_capacity(ws);
                for chunk_v in arr {
                    row.push(parse_f32_row(chunk_v, "input_lists_per_rank")?);
                }
                lists.push(row);
            }
            for dst in 0..ws {
                let len0 = lists[0][dst].len();
                if lists.iter().any(|r| r[dst].len() != len0) {
                    return Err(FireError::ShapeMismatch(format!(
                        "Chunk {dst} shape mismatch across ranks"
                    )));
                }
            }

            let lists_arc = Arc::new(lists);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let mut input_list = Vec::with_capacity(ws);
                for chunk in &lists_arc[r] {
                    input_list.push(Tensor::from_f32(chunk, &[chunk.len()], device)?);
                }
                let out_len = lists_arc[r][r].len();
                let output = Tensor::zeros(&[out_len], DType::F32, device)?;
                let _ = reduce_scatter_list(&pg, &output, &input_list, rop, false)?;
                canon_tensor(&output)
            })?;
            Ok(json!({
                "reduce_op": rop_raw.to_ascii_lowercase(),
                "outputs_per_rank": outputs,
            }))
        }

        "new_subgroups" => {
            let ws_i = req_i64(payload, "world_size")?;
            let gs_i = req_i64(payload, "group_size")?;
            let rop_raw = opt_str(payload, "reduce_op", "sum")?;
            let rop = parse_reduce_op(rop_raw)?;
            if ws_i <= 0 || gs_i <= 0 || ws_i % gs_i != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "world_size={ws_i} must be positive and divisible by group_size={gs_i}"
                )));
            }
            let ws = ws_i as usize;
            let gs = gs_i as usize;
            let raw_rows = req_field(payload, "inputs_per_rank")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("inputs_per_rank must be an array".into())
                })?;
            if raw_rows.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "inputs_per_rank length mismatch".into(),
                ));
            }
            let mut rows = Vec::with_capacity(ws);
            for row_v in raw_rows {
                rows.push(parse_f32_row(row_v, "inputs_per_rank")?);
            }
            let subgroups: Vec<Vec<usize>> = (0..ws)
                .step_by(gs)
                .map(|start| (start..start + gs).collect())
                .collect();
            for sg in &subgroups {
                let len0 = rows[sg[0]].len();
                if sg.iter().any(|&r| rows[r].len() != len0) {
                    return Err(FireError::ShapeMismatch(
                        "Subgroup tensor shape mismatch".into(),
                    ));
                }
            }

            let rows_arc = Arc::new(rows);
            let groups = ProcessGroup::init_inproc(ws)?;
            let outputs = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let sub_pg = Arc::new(new_subgroups(&pg, gs)?);
                let data = &rows_arc[r];
                let t = Tensor::from_f32(data, &[data.len()], device)?;
                let _ = all_reduce(&sub_pg, &t, rop, false)?;
                canon_tensor(&t)
            })?;
            Ok(json!({
                "subgroups": subgroups,
                "outputs_per_rank": outputs,
            }))
        }

        "pipeline_interleaved_1f1b" | "pipeline_interleaved_zero_bubble" => {
            let num_ranks = opt_i64(payload, "num_ranks", 2)?;
            let stages_per_rank = opt_i64(payload, "stages_per_rank", 2)?;
            let num_mb_i = req_i64(payload, "num_microbatches")?;
            if num_ranks <= 0 || stages_per_rank <= 0 {
                return Err(FireError::InvalidArgument(
                    "num_ranks and stages_per_rank must be positive".into(),
                ));
            }
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let y = make_w14_tensor(req_field(payload, "y")?, device)?;
            if num_mb_i <= 0 || x.rank() < 2 || !x.dims()[0].is_multiple_of(num_mb_i as usize) {
                return Err(FireError::InvalidArgument(format!(
                    "Batch {} must be divisible by num_microbatches={num_mb_i}",
                    x.dims().first().copied().unwrap_or(0)
                )));
            }
            let num_mb = num_mb_i as usize;
            let ws_arr = req_field(payload, "weights")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("weights must be an array".into()))?;
            let bs_arr = req_field(payload, "biases")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("biases must be an array".into()))?;
            let total_stages = (num_ranks as usize) * (stages_per_rank as usize);
            if ws_arr.len() != 4 || bs_arr.len() != 4 || total_stages != 4 {
                return Err(FireError::ShapeMismatch(
                    "Interleaved 4-stage pipeline requires 4 weights and 4 biases".into(),
                ));
            }
            let weights: Vec<Tensor> = ws_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            if weights.iter().any(|w| w.rank() != 2) {
                return Err(FireError::ShapeMismatch(
                    "Pipeline weights must be 2D".into(),
                ));
            }
            let biases: Vec<Tensor> = bs_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;

            let mb_size = x.dims()[0] / num_mb;
            let act_dtype = x.dtype();
            let mut x_mbs = Vec::with_capacity(num_mb);
            let mut y_mbs = Vec::with_capacity(num_mb);
            for i in 0..num_mb {
                x_mbs.push(x.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
                y_mbs.push(y.narrow(0, i * mb_size, mb_size)?.clone_tensor()?);
            }

            let use_zb = fn_name == "pipeline_interleaved_zero_bubble";
            let p_ranks = num_ranks as usize;
            let v_stages = stages_per_rank as usize;
            let groups = ProcessGroup::init_inproc(p_ranks)?;
            let weights_arc = Arc::new(weights);
            let biases_arc = Arc::new(biases);
            let x_mbs_arc = Arc::new(x_mbs);
            let y_mbs_arc = Arc::new(y_mbs);

            type RankPpResult = (Option<f32>, Option<Tensor>, Vec<(usize, Tensor, Tensor)>);

            let rank_results: Vec<RankPpResult> = spawn_rank_threads(groups, move |pg| {
                let rank = pg.rank();
                let mut mods = Vec::with_capacity(v_stages);
                let mut in_dims = Vec::with_capacity(v_stages);
                for v in 0..v_stages {
                    let g = rank + v * p_ranks;
                    let w = weights_arc[g]
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true);
                    let b = biases_arc[g]
                        .detach()
                        .clone_tensor()?
                        .with_requires_grad(true);
                    in_dims.push(vec![mb_size, w.dims()[1]]);
                    mods.push(StageLinear::new(w, b, g + 1 < total_stages)?);
                }
                let istage = InterleavedStage::new(mods, pg)?;
                let shape_refs: Vec<&[usize]> = in_dims.iter().map(Vec::as_slice).collect();
                let inp_arg = istage.has_first_stage().then_some(x_mbs_arc.as_slice());
                let tgt_arg = istage.has_last_stage().then_some(y_mbs_arc.as_slice());
                let loss_fn =
                    |pred: &Tensor, tgt: &Tensor| mse_loss(pred, tgt, LossReduction::Mean);

                let step_out = if use_zb {
                    ScheduleInterleavedZeroBubble::new(num_mb)?
                        .step(
                            &istage,
                            inp_arg,
                            tgt_arg,
                            &shape_refs,
                            act_dtype,
                            device,
                            loss_fn,
                        )?
                        .into_step_output()
                } else {
                    ScheduleInterleaved1F1B::new(num_mb)?.step(
                        &istage,
                        inp_arg,
                        tgt_arg,
                        &shape_refs,
                        act_dtype,
                        device,
                        loss_fn,
                    )?
                };

                let pred_opt = if istage.has_last_stage() {
                    let refs: Vec<&Tensor> = step_out.microbatch_outputs.iter().collect();
                    Some(Tensor::cat(&refs, 0)?)
                } else {
                    None
                };

                let mut stage_grads = Vec::with_capacity(v_stages);
                for (v, st) in istage.stages().iter().enumerate() {
                    let g_idx = istage.stage_indices()[v];
                    let gw = st.module().lin.weight().grad().ok_or_else(|| {
                        FireError::BackendError(format!("Missing pipeline grad_w[{g_idx}]"))
                    })?;
                    let gb = st
                        .module()
                        .lin
                        .bias()
                        .and_then(Tensor::grad)
                        .ok_or_else(|| {
                            FireError::BackendError(format!("Missing pipeline grad_b[{g_idx}]"))
                        })?;
                    stage_grads.push((g_idx, gw, gb));
                }
                Ok((step_out.loss, pred_opt, stage_grads))
            })?;

            let mut loss_val: Option<f32> = None;
            let mut pred_t: Option<Tensor> = None;
            let mut gw_slots: Vec<Option<Tensor>> = vec![None; total_stages];
            let mut gb_slots: Vec<Option<Tensor>> = vec![None; total_stages];
            for (l_opt, p_opt, s_grads) in rank_results {
                if l_opt.is_some() {
                    loss_val = l_opt;
                }
                if p_opt.is_some() {
                    pred_t = p_opt;
                }
                for (g_idx, gw, gb) in s_grads {
                    gw_slots[g_idx] = Some(gw);
                    gb_slots[g_idx] = Some(gb);
                }
            }

            let loss =
                loss_val.ok_or_else(|| FireError::BackendError("Missing pipeline loss".into()))?;
            let pred =
                pred_t.ok_or_else(|| FireError::BackendError("Missing pipeline pred".into()))?;
            let mut grad_weights = Vec::with_capacity(total_stages);
            let mut grad_biases = Vec::with_capacity(total_stages);
            for i in 0..total_stages {
                let gw = gw_slots[i]
                    .as_ref()
                    .ok_or_else(|| FireError::BackendError(format!("Missing grad_weights[{i}]")))?;
                let gb = gb_slots[i]
                    .as_ref()
                    .ok_or_else(|| FireError::BackendError(format!("Missing grad_biases[{i}]")))?;
                grad_weights.push(canon_tensor(gw)?);
                grad_biases.push(canon_tensor(gb)?);
            }

            Ok(json!({
                "schedule": fn_name,
                "num_stages": total_stages,
                "num_microbatches": num_mb,
                "loss": canon_f64(f64::from(loss))?,
                "pred": canon_tensor(&pred)?,
                "grad_weights": grad_weights,
                "grad_biases": grad_biases,
            }))
        }

        "fsdp2_grad_avg" => {
            let ws_i = req_i64(payload, "world_size")?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let x_arr = req_field(payload, "x_ranks")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("x_ranks must be an array".into()))?;
            let y_arr = req_field(payload, "y_ranks")?
                .as_array()
                .ok_or_else(|| FireError::ShapeMismatch("y_ranks must be an array".into()))?;
            if x_arr.len() != ws || y_arr.len() != ws {
                return Err(FireError::ShapeMismatch(
                    "x_ranks and y_ranks must have length world_size".into(),
                ));
            }
            let xs: Vec<Tensor> = x_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            let ys: Vec<Tensor> = y_arr
                .iter()
                .map(|s| make_w14_tensor(s, device))
                .collect::<FireResult<_>>()?;
            let w1 = make_w14_tensor(req_field(payload, "w1")?, device)?;
            let b1 = make_w14_tensor(req_field(payload, "b1")?, device)?;
            let w2 = make_w14_tensor(req_field(payload, "w2")?, device)?;
            let b2 = make_w14_tensor(req_field(payload, "b2")?, device)?;
            if w1.rank() < 1
                || w2.rank() < 1
                || !w1.dims()[0].is_multiple_of(ws)
                || !w2.dims()[0].is_multiple_of(ws)
            {
                return Err(FireError::ShapeMismatch(
                    "FSDP2 dim-0 sharded weights must have dim 0 divisible by world_size".into(),
                ));
            }
            let lr = opt_f64(payload, "lr", 0.0)?;

            let groups = ProcessGroup::init_inproc(ws)?;
            let xs_arc = Arc::new(xs);
            let ys_arc = Arc::new(ys);
            let w1_arc = Arc::new(w1);
            let b1_arc = Arc::new(b1);
            let w2_arc = Arc::new(w2);
            let b2_arc = Arc::new(b2);

            let rank_results = spawn_rank_threads(groups, move |pg| {
                let r = pg.rank();
                let model = TwoLayerReluMlp::new(
                    w1_arc.detach().clone_tensor()?.with_requires_grad(true),
                    b1_arc.detach().clone_tensor()?.with_requires_grad(true),
                    w2_arc.detach().clone_tensor()?.with_requires_grad(true),
                    b2_arc.detach().clone_tensor()?.with_requires_grad(true),
                )?;
                let fsdp2 = fully_shard(model, pg, Fsdp2Config::default())?;
                fsdp2.zero_grad();
                let pred = fsdp2.forward(&xs_arc[r])?;
                let local_loss = mse_loss(&pred, &ys_arc[r], LossReduction::Mean)?;
                let local_loss_val = local_loss.item_f32()?;
                local_loss.backward()?;
                fsdp2.post_backward_reduce_scatter()?;

                let loss_t = Tensor::from_f32(&[local_loss_val], &[1], Device::Cpu)?;
                let _ = all_reduce(fsdp2.pg(), &loss_t, DistReduceOp::Avg, false)?;
                let avg_loss = loss_t.to_f32_vec()?[0];

                let full_grads = fsdp2.full_grad_dict()?;
                let gw1 = full_grads
                    .get("w1")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_w1".into()))?
                    .clone();
                let gb1 = full_grads
                    .get("b1")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_b1".into()))?
                    .clone();
                let gw2 = full_grads
                    .get("w2")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_w2".into()))?
                    .clone();
                let gb2 = full_grads
                    .get("b2")
                    .and_then(Option::as_ref)
                    .ok_or_else(|| FireError::BackendError("Missing FSDP2 grad_b2".into()))?
                    .clone();

                let (upd_w1, upd_w2) = if lr > 0.0 {
                    fsdp2.step_sgd(lr as f32, 0.0)?;
                    let state = fsdp2.full_state_dict()?;
                    (
                        Some(
                            state
                                .get("w1")
                                .ok_or_else(|| {
                                    FireError::BackendError("Missing FSDP2 updated_w1".into())
                                })?
                                .clone(),
                        ),
                        Some(
                            state
                                .get("w2")
                                .ok_or_else(|| {
                                    FireError::BackendError("Missing FSDP2 updated_w2".into())
                                })?
                                .clone(),
                        ),
                    )
                } else {
                    (None, None)
                };

                Ok((avg_loss, gw1, gb1, gw2, gb2, upd_w1, upd_w2))
            })?;

            let (avg_loss, ref gw1, ref gb1, ref gw2, ref gb2, ref upd_w1, ref upd_w2) =
                rank_results[0];
            let w1_shards: Vec<Vec<f64>> = gw1
                .chunk(ws, 0)?
                .iter()
                .map(canon_tensor)
                .collect::<FireResult<_>>()?;
            let w2_shards: Vec<Vec<f64>> = gw2
                .chunk(ws, 0)?
                .iter()
                .map(canon_tensor)
                .collect::<FireResult<_>>()?;

            let mut res = Map::new();
            res.insert("loss".into(), json!(canon_f64(f64::from(avg_loss))?));
            res.insert("grad_w1".into(), json!(canon_tensor(gw1)?));
            res.insert("grad_b1".into(), json!(canon_tensor(gb1)?));
            res.insert("grad_w2".into(), json!(canon_tensor(gw2)?));
            res.insert("grad_b2".into(), json!(canon_tensor(gb2)?));
            res.insert("w1_grad_shards".into(), json!(w1_shards));
            res.insert("w2_grad_shards".into(), json!(w2_shards));
            if let (Some(u1), Some(u2)) = (upd_w1, upd_w2) {
                res.insert("updated_w1".into(), json!(canon_tensor(u1)?));
                res.insert("updated_w2".into(), json!(canon_tensor(u2)?));
            }
            Ok(Value::Object(res))
        }

        "dtensor_distribute" => {
            let ws_i = req_i64(payload, "world_size")?;
            if ws_i <= 0 {
                return Err(FireError::InvalidArgument("world_size must be > 0".into()));
            }
            let ws = ws_i as usize;
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let placement_str = req_str(payload, "placement")?;
            let placement = match placement_str {
                "replicate" => Placement::Replicate,
                "shard" => {
                    let sdim = validate_dim(opt_isize(payload, "shard_dim", 0)?, x.rank())?;
                    if !x.dims()[sdim].is_multiple_of(ws) {
                        return Err(FireError::ShapeMismatch(format!(
                            "Dim {sdim} size {} not divisible by world_size={ws}",
                            x.dims()[sdim]
                        )));
                    }
                    Placement::Shard(sdim)
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown placement '{other}'"
                    )));
                }
            };

            let red_placement: Option<Placement> = match payload.get("redistribute_to") {
                Some(v) if !v.is_null() => {
                    let rstr = v.as_str().ok_or_else(|| {
                        FireError::InvalidArgument("redistribute_to must be a string".into())
                    })?;
                    match rstr {
                        "replicate" => Some(Placement::Replicate),
                        "shard" => {
                            let rdim =
                                validate_dim(opt_isize(payload, "redistribute_dim", 0)?, x.rank())?;
                            if !x.dims()[rdim].is_multiple_of(ws) {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Redistribute dim {rdim} not divisible by world_size={ws}"
                                )));
                            }
                            Some(Placement::Shard(rdim))
                        }
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown redistribute_to '{other}'"
                            )));
                        }
                    }
                }
                _ => None,
            };

            let full_shape = x.dims().to_vec();
            let x_arc = Arc::new(x);
            let groups = ProcessGroup::init_inproc(ws)?;
            let rank_results = spawn_rank_threads(groups, move |pg| {
                let mesh = DeviceMesh::new_1d(pg);
                let dt = distribute_tensor(&x_arc, &mesh, &[placement])?;
                let local_shape = dt.to_local().dims().to_vec();
                let local_vals = canon_tensor(dt.to_local())?;
                let full_vals = canon_tensor(&dt.full_tensor()?)?;
                let red_vals = match red_placement {
                    Some(rp) => {
                        let rdt = dt.redistribute(&[rp])?;
                        Some(canon_tensor(rdt.to_local())?)
                    }
                    None => None,
                };
                Ok((local_shape, local_vals, full_vals, red_vals))
            })?;

            let local_shapes: Vec<Vec<usize>> = rank_results.iter().map(|r| r.0.clone()).collect();
            let local_shards: Vec<Vec<f64>> = rank_results.iter().map(|r| r.1.clone()).collect();
            let reconstructed = rank_results[0].2.clone();

            let mut res = Map::new();
            res.insert("full_shape".into(), json!(full_shape));
            res.insert("local_shapes".into(), json!(local_shapes));
            res.insert("local_shards".into(), json!(local_shards));
            res.insert("reconstructed".into(), json!(reconstructed));
            if red_placement.is_some() {
                let red_shards: Vec<Vec<f64>> =
                    rank_results.iter().filter_map(|r| r.3.clone()).collect();
                res.insert("redistributed_shards".into(), json!(red_shards));
            }
            Ok(Value::Object(res))
        }

        "constraint_check" => {
            let cname = req_str(payload, "constraint")?;
            let x = make_w14_tensor(req_field(payload, "x")?, device)?;
            let out = eval_constraint_check(cname, &x, payload)?;
            let vals = out.to_bool_vec()?;
            let all_valid = vals.iter().all(|&b| b);
            Ok(json!({
                "constraint": cname,
                "shape": out.dims(),
                "values": vals,
                "all_valid": all_valid,
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown w14_dist_collectives_pp fn '{other}'"
        ))),
    }
}

fn eval_constraint_check(cname: &str, x: &Tensor, payload: &Value) -> FireResult<Tensor> {
    match cname {
        "lower_triangular" => {
            let rank = x.rank();
            if rank < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "lower_triangular requires rank >= 2, got {}",
                    x.shape()
                )));
            }
            let batch = &x.dims()[..rank - 2];
            if x.dims()[rank - 2] != x.dims()[rank - 1] {
                return Tensor::zeros(batch, DType::Bool, x.device());
            }
            x.tril(0)?
                .eq_tensor(x)?
                .all_dim(-1, false)?
                .all_dim(-1, false)
        }
        "symmetric" => check_symmetric_tensor(x),
        "positive_semidefinite" => {
            let sym = check_symmetric_tensor(x)?;
            let rank = x.rank();
            if x.dims()[rank - 2] != x.dims()[rank - 1] {
                return Ok(sym);
            }
            let eigvals = x.eigvalsh('L')?;
            let psd = eigvals.ge_scalar(0.0)?.all_dim(-1, false)?;
            sym.logical_and(&psd)
        }
        "nonnegative" => Constraint::GreaterThanEq(0.0).check(x),
        "positive_integer" => {
            let is_int = x.floor()?.eq_tensor(x)?;
            let ge_one = x.ge_scalar(1.0)?;
            let finite = x.isinf()?.logical_not()?;
            is_int.logical_and(&ge_one)?.logical_and(&finite)
        }
        "multinomial" => {
            let ub = req_i64(payload, "upper_bound")?;
            if ub < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "multinomial upper_bound must be >= 0, got {ub}"
                )));
            }
            let nonneg_int = Constraint::NonNegativeInteger
                .check(x)?
                .all_dim(-1, false)?;
            let sum_eq = x.sum_dim(-1, false)?.eq_scalar(ub as f64)?;
            nonneg_int.logical_and(&sum_eq)
        }
        "one_hot" => {
            let is_bool = Constraint::Boolean.check(x)?.all_dim(-1, false)?;
            let sum_one = x.sum_dim(-1, false)?.eq_scalar(1.0)?;
            is_bool.logical_and(&sum_one)
        }
        "half_open_interval" => {
            let lo = req_f64(payload, "lower_bound")?;
            let hi = req_f64(payload, "upper_bound")?;
            if lo >= hi {
                return Err(FireError::InvalidArgument(format!(
                    "half_open_interval requires lower_bound < upper_bound, got [{lo}, {hi})"
                )));
            }
            Constraint::GreaterThanEq(lo)
                .check(x)?
                .logical_and(&Constraint::LessThan(hi).check(x)?)
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown constraint '{other}'"
        ))),
    }
}

fn check_symmetric_tensor(x: &Tensor) -> FireResult<Tensor> {
    let rank = x.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "symmetric constraint requires rank >= 2, got {}",
            x.shape()
        )));
    }
    let batch = &x.dims()[..rank - 2];
    if x.dims()[rank - 2] != x.dims()[rank - 1] {
        return Tensor::zeros(batch, DType::Bool, x.device());
    }
    let xt = x.transpose(-2, -1)?;
    let diff = x.sub(&xt)?.abs()?;
    let rtol = Tensor::full_with_dtype(&[], 1e-5, x.dtype(), x.device())?;
    let atol = Tensor::full_with_dtype(&[], 1e-6, x.dtype(), x.device())?;
    let tol = xt.abs()?.mul(&rtol)?.add(&atol)?;
    diff.le_tensor(&tol)?.all_dim(-1, false)?.all_dim(-1, false)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use serde_json::Value;

    use crate::eval::dispatch_payload;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir")
            .parent()
            .expect("workspace root")
            .to_path_buf()
    }

    fn percent_decode(input: &str) -> String {
        let bytes = input.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'+' => {
                    out.push(b' ');
                    i += 1;
                }
                b'%' if i + 2 < bytes.len() => {
                    let hi = (bytes[i + 1] as char).to_digit(16).expect("hex hi") as u8;
                    let lo = (bytes[i + 2] as char).to_digit(16).expect("hex lo") as u8;
                    out.push((hi << 4) | lo);
                    i += 3;
                }
                b => {
                    out.push(b);
                    i += 1;
                }
            }
        }
        String::from_utf8(out).expect("utf8")
    }

    #[test]
    fn wave14_all_200_synthetic_and_18_real_traffic_cases_dispatch() {
        let root = workspace_root();
        let synth_path = root.join(".migration/attention_sparse_compiler/synthetic-cases.jsonl");
        let rt_path = root.join(".migration/attention_sparse_compiler/real-traffic-cases.jsonl");

        let synth_raw = fs::read_to_string(&synth_path).expect("read synthetic-cases.jsonl");
        let mut ok_count = 0usize;
        let mut err_count = 0usize;
        for (line_no, line) in synth_raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let entry: Value = serde_json::from_str(line).expect("parse synthetic line");
            let id = entry["id"].as_str().expect("id");
            let body = &entry["body"];
            let (status, resp) = dispatch_payload(body);
            let expect_err = id.contains("_err_");
            if expect_err {
                assert_eq!(
                    status,
                    400,
                    "line {} ({id}): expected HTTP 400, got {status}: {resp}",
                    line_no + 1
                );
                assert_eq!(resp["ok"], Value::Bool(false), "{id}: {resp}");
                err_count += 1;
            } else {
                assert_eq!(
                    status,
                    200,
                    "line {} ({id}): expected HTTP 200, got {status}: {resp}",
                    line_no + 1
                );
                assert_eq!(resp["ok"], Value::Bool(true), "{id}: {resp}");
                ok_count += 1;
            }
        }
        assert_eq!(ok_count, 173, "expected 173 synthetic 200 cases");
        assert_eq!(err_count, 27, "expected 27 synthetic 400 cases");

        let rt_raw = fs::read_to_string(&rt_path).expect("read real-traffic-cases.jsonl");
        let mut rt_count = 0usize;
        for (line_no, line) in rt_raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let entry: Value = serde_json::from_str(line).expect("parse rt line");
            let id = entry["id"].as_str().expect("id");
            let path = entry["path"].as_str().expect("path");
            let encoded = path.split_once("case=").expect("case= query param").1;
            let decoded = percent_decode(encoded);
            let payload: Value = serde_json::from_str(&decoded).expect("parse GET case JSON");
            let (status, resp) = dispatch_payload(&payload);
            assert_eq!(
                status,
                200,
                "rt line {} ({id}): expected HTTP 200, got {status}: {resp}",
                line_no + 1
            );
            assert_eq!(resp["ok"], Value::Bool(true), "{id}: {resp}");
            rt_count += 1;
        }
        assert_eq!(rt_count, 18, "expected 18 real-traffic GET cases");
    }
}
