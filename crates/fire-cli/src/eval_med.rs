//! Parity evaluation handlers for Wave 8 Medium-Priority & Domain Subsystems (`med_*` ops).
//!
//! Implements all 11 Wave 8 PyTorch 2.14.1 contract operations:
//! - `med_losses_ops`
//! - `med_activations_pad_ops`
//! - `med_spatial_vision_ops`
//! - `med_rnn_transformer_ops`
//! - `med_optim_sched_ops`
//! - `med_linalg_ops`
//! - `med_compile_aot_ops`
//! - `med_distributions_ops`
//! - `med_complex_fft_ops`
//! - `med_sparse_nested_ops`
//! - `med_profiler_export_onnx_ops`

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, IrPadMode, SymDim};
use fire_distributions::{
    gumbel_softmax_with_noise, kl_divergence, AnyDistribution, Bernoulli, Beta, Categorical,
    Dirichlet, Distribution, Exponential, Gamma, Gumbel, Laplace, MultivariateNormal, Normal,
    Uniform,
};
use fire_export::{
    export_onnx_bytes, inspect_onnx_bytes, record_function, DimConstraint, ExportedProgram,
    ProfileSession, ProfilerConfig, TensorSpec, DEFAULT_ONNX_OPSET,
};
use fire_nn::{
    Linear, Module, MultiheadAttention, RNNNonlinearity, SpectralNormLinear, TransformerActivation,
    TransformerEncoderLayer, WeightNormLinear, GRU, LSTM, RNN,
};
use fire_optim::{
    clip_grad_value_, Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig,
    Adam, AdamConfig, AnnealStrategy, AveragedModel, ExponentialLR, LambdaLR, LbfgsConfig,
    LineSearchFn, MultiStepLR, NAdam, NAdamConfig, OneCycleConfig, OneCycleLR, PlateauConfig,
    PlateauMode, PolynomialLR, RAdam, RAdamConfig, RMSprop, RMSpropConfig, ReduceLROnPlateau,
    LBFGS,
};
use fire_sparse::{
    sparse_mm_csr, varlen_sdpa_seqs_with_layout, NestedTensor, SparseCooTensor, SparseCsrTensor,
    VarlenAttentionLayout,
};
use fire_tensor::ops::activations::PadMode;
use fire_tensor::ops::complex_fft::{
    blackman_window, complex, complex_add, complex_div, complex_mul, complex_sub, fft, fft2,
    fftfreq, fftshift, hamming_window, hann_window, ifft, ifftshift, irfft, irfft2, istft, rfft,
    rfft2, rfftfreq, stft, FftNorm, StftPadMode,
};
use fire_tensor::ops::linalg_full::{MatrixNormOrd, QrMode};
use fire_tensor::ops::losses_ext::{
    binary_cross_entropy, binary_cross_entropy_with_logits, cosine_embedding_loss, ctc_loss,
    huber_loss, kl_div, l1_loss, mse_loss, nll_loss, smooth_l1_loss, LossReduction,
};
use fire_tensor::ops::spatial_ext::{
    embedding_bag, Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams,
    ConvTranspose3dParams, EmbeddingBagMode, InterpolateMode,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Value};

use super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, parse_shape,
    parse_signed_shape, req_field, req_str,
};

// ============================================================================
// Shared Parsing & Autograd Helpers
// ============================================================================

fn weighted_loss(out: &Tensor) -> FireResult<Tensor> {
    let w = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, out.device())?;
    out.mul(&w)?.sum_dims(&[], false)
}

fn weighted_backward(out: &Tensor) -> FireResult<()> {
    weighted_loss(out)?.backward()
}

fn weighted_or_scalar_backward(out: &Tensor) -> FireResult<()> {
    if out.rank() == 0 {
        out.backward()
    } else {
        weighted_backward(out)
    }
}

fn weighted_complex_backward(out: &Tensor) -> FireResult<()> {
    let numel = out.numel();
    let mut wr = Vec::with_capacity(numel);
    let mut wi = Vec::with_capacity(numel);
    for i in 0..numel {
        wr.push(((i + 1) as f64 * 0.37 + 77.0 * 1.13).sin() as f32);
        wi.push(((i + 1) as f64 * 0.29 + 31.0 * 0.71).cos() as f32);
    }
    let w_re = Tensor::from_f32(&wr, out.dims(), out.device())?;
    let w_im = Tensor::from_f32(&wi, out.dims(), out.device())?;
    let loss = out
        .real()?
        .mul(&w_re)?
        .add(&out.imag()?.mul(&w_im)?)?
        .sum_dims(&[], false)?;
    loss.backward()
}

fn require_grad(t: &Tensor, name: &str) -> FireResult<Vec<f64>> {
    let g = t
        .grad()
        .ok_or_else(|| FireError::BackendError(format!("Missing backward gradient for {name}")))?;
    canon_tensor(&g)
}

fn opt_str<'a>(obj: &'a Value, key: &str, default: &'a str) -> FireResult<&'a str> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a string"))),
    }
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

fn opt_i64(obj: &Value, key: &str, default: i64) -> FireResult<i64> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an integer"))),
    }
}

fn req_usize(obj: &Value, key: &str) -> FireResult<usize> {
    let n = req_i64(obj, key)?;
    usize::try_from(n).map_err(|_| {
        FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
    })
}

fn opt_usize(obj: &Value, key: &str, default: usize) -> FireResult<usize> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
            })
        }
    }
}

fn opt_some_usize(obj: &Value, key: &str) -> FireResult<Option<usize>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            let u = usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
            })?;
            Ok(Some(u))
        }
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

fn parse_usize_vec(val: &Value, key: &str) -> FireResult<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
        })?;
        out.push(usize::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!(
                "Field '{key}' elements must be non-negative, got {n}"
            ))
        })?);
    }
    Ok(out)
}

fn parse_i32_vec(val: &Value, key: &str) -> FireResult<Vec<i32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
        })?;
        out.push(i32::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Field '{key}' element {n} overflows i32"))
        })?);
    }
    Ok(out)
}

fn parse_f32_vec(val: &Value, key: &str) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be numbers"))
        })?;
        out.push(f as f32);
    }
    Ok(out)
}

fn parse_f64_vec(val: &Value, key: &str) -> FireResult<Vec<f64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be numbers"))
        })?;
        out.push(f);
    }
    Ok(out)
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

fn opt_tensor(
    payload: &Value,
    key: &str,
    device: Device,
    require_i32: bool,
) -> FireResult<Option<Tensor>> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(spec) => Ok(Some(make_tensor(spec, device, require_i32)?)),
    }
}

fn parse_tensor_list(
    payload: &Value,
    key: &str,
    device: Device,
    require_i32: bool,
) -> FireResult<Vec<Tensor>> {
    let arr = req_field(payload, key)?
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for spec in arr {
        out.push(make_tensor(spec, device, require_i32)?);
    }
    Ok(out)
}

fn parse_betas(payload: &Value) -> FireResult<(f64, f64)> {
    match payload.get("betas") {
        None | Some(Value::Null) => Ok((0.9, 0.999)),
        Some(v) => {
            let arr = parse_f64_vec(v, "betas")?;
            if arr.len() != 2 {
                return Err(FireError::InvalidArgument(format!(
                    "Field 'betas' expected 2 floats, got {}",
                    arr.len()
                )));
            }
            Ok((arr[0], arr[1]))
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

fn diag_embed_last(v: &Tensor) -> FireResult<Tensor> {
    if v.rank() == 1 {
        return v.diag(0);
    }
    let k = v.dims()[v.rank() - 1];
    let idx = Tensor::arange_i64(0, k as i64, 1, DType::I32, v.device())?;
    let mask = idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)?;
    let one = Tensor::ones(&[1, 1], v.dtype(), v.device())?;
    let zero = Tensor::zeros(&[1, 1], v.dtype(), v.device())?;
    let eye = Tensor::where_cond(&mask, &one, &zero)?;
    v.unsqueeze(-1)?.mul(&eye)
}

// ============================================================================
// Top-Level Dispatcher
// ============================================================================

/// Dispatches all 11 Wave 8 Medium-Priority & Domain Subsystems contract operations.
pub fn dispatch_med_op(op: &str, payload: &Value, device: Device) -> FireResult<Value> {
    match op {
        "med_losses_ops" => eval_losses_ops(payload, device),
        "med_activations_pad_ops" => eval_activations_pad_ops(payload, device),
        "med_spatial_vision_ops" => eval_spatial_vision_ops(payload, device),
        "med_rnn_transformer_ops" => eval_rnn_transformer_ops(payload, device),
        "med_optim_sched_ops" => eval_optim_sched_ops(payload, device),
        "med_linalg_ops" => eval_linalg_ops(payload, device),
        "med_compile_aot_ops" => eval_compile_aot_ops(payload, device),
        "med_distributions_ops" => eval_distributions_ops(payload, device),
        "med_complex_fft_ops" => eval_complex_fft_ops(payload, device),
        "med_sparse_nested_ops" => eval_sparse_nested_ops(payload, device),
        "med_profiler_export_onnx_ops" => eval_profiler_export_onnx_ops(payload, device),
        other => Err(FireError::UnknownOp(format!("Unknown Wave 8 op: {other}"))),
    }
}

// ============================================================================
// 1. med_losses_ops
// ============================================================================

fn eval_losses_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

// ============================================================================
// 2. med_activations_pad_ops
// ============================================================================

fn eval_activations_pad_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

// ============================================================================
// 3. med_spatial_vision_ops
// ============================================================================

fn eval_spatial_vision_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

// ============================================================================
// 4. med_rnn_transformer_ops
// ============================================================================

fn eval_rnn_transformer_ops(payload: &Value, device: Device) -> FireResult<Value> {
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

// ============================================================================
// 5. med_optim_sched_ops
// ============================================================================

fn eval_optim_sched_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "adam" | "rmsprop" | "adagrad" | "adadelta" | "nadam" | "radam" | "adafactor" => {
            let params: Vec<Tensor> = parse_tensor_list(payload, "params", device, false)?
                .into_iter()
                .map(|p| p.with_requires_grad(true))
                .collect();
            let grad_steps_val = req_field(payload, "grads_per_step")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("Field 'grads_per_step' must be an array".into())
                })?;
            let mut grad_steps: Vec<Vec<Tensor>> = Vec::with_capacity(grad_steps_val.len());
            for step_val in grad_steps_val {
                let arr = step_val.as_array().ok_or_else(|| {
                    FireError::InvalidArgument("grads_per_step entries must be arrays".into())
                })?;
                let mut row = Vec::with_capacity(arr.len());
                for gspec in arr {
                    row.push(make_tensor(gspec, device, false)?);
                }
                grad_steps.push(row);
            }

            let lr = opt_f64(payload, "lr", 1e-2)?;
            let eps = opt_f64(payload, "eps", 1e-8)?;
            let wd = opt_f64(payload, "weight_decay", 0.0)?;

            macro_rules! run_steps {
                ($opt:expr) => {
                    for step_grads in &grad_steps {
                        for (p, g) in params.iter().zip(step_grads.iter()) {
                            p.set_grad(Some(g.contiguous()?));
                        }
                        $opt.step()?;
                    }
                };
            }

            match fn_name {
                "adam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = AdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        amsgrad: opt_bool(payload, "amsgrad", false)?,
                        maximize: false,
                    };
                    let mut opt = Adam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "rmsprop" => {
                    let cfg = RMSpropConfig {
                        lr,
                        alpha: opt_f64(payload, "alpha", 0.99)?,
                        eps,
                        weight_decay: wd,
                        momentum: opt_f64(payload, "momentum", 0.0)?,
                        centered: opt_bool(payload, "centered", false)?,
                    };
                    let mut opt = RMSprop::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adagrad" => {
                    let cfg = AdagradConfig {
                        lr,
                        lr_decay: opt_f64(payload, "lr_decay", 0.0)?,
                        weight_decay: wd,
                        initial_accumulator_value: opt_f64(
                            payload,
                            "initial_accumulator_value",
                            0.0,
                        )?,
                        eps,
                    };
                    let mut opt = Adagrad::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adadelta" => {
                    let cfg = AdadeltaConfig {
                        lr,
                        rho: opt_f64(payload, "rho", 0.9)?,
                        eps,
                        weight_decay: wd,
                    };
                    let mut opt = Adadelta::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "nadam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = NAdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        momentum_decay: opt_f64(payload, "momentum_decay", 0.004)?,
                        decoupled_weight_decay: opt_bool(payload, "decoupled_weight_decay", false)?,
                    };
                    let mut opt = NAdam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "radam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = RAdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        decoupled_weight_decay: opt_bool(payload, "decoupled_weight_decay", false)?,
                    };
                    let mut opt = RAdam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adafactor" => {
                    let cfg = AdafactorConfig {
                        lr,
                        beta2_decay: opt_f64(payload, "beta2_decay", -0.8)?,
                        eps: (
                            opt_f64(payload, "eps1", 1e-30)?,
                            opt_f64(payload, "eps2", 1e-3)?,
                        ),
                        d: opt_f64(payload, "d", 1.0)?,
                        weight_decay: wd,
                    };
                    let mut opt = Adafactor::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                _ => unreachable!(),
            }

            let mut out_params = Vec::with_capacity(params.len());
            for p in &params {
                out_params.push(canon_tensor(p)?);
            }
            Ok(json!({ "params": out_params }))
        }
        "lbfgs" => {
            let x = make_tensor(req_field(payload, "x0")?, device, false)?.with_requires_grad(true);
            let a_mat = make_tensor(req_field(payload, "a")?, device, false)?;
            let b_vec = make_tensor(req_field(payload, "b")?, device, false)?;
            let ls_fn = match payload.get("line_search_fn") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_str() {
                    Some("strong_wolfe") => Some(LineSearchFn::StrongWolfe),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown LBFGS line_search_fn: {other:?}"
                        )))
                    }
                },
            };
            let cfg = LbfgsConfig {
                lr: opt_f64(payload, "lr", 1.0)?,
                max_iter: opt_usize(payload, "max_iter", 10)?,
                history_size: opt_usize(payload, "history_size", 10)?,
                line_search_fn: ls_fn,
                ..LbfgsConfig::default()
            };
            let mut opt = LBFGS::new(vec![x.clone()], cfg)?;
            let half = Tensor::full(&[], 0.5, device)?;
            let x_cl = x.clone();
            let a_cl = a_mat.clone();
            let b_cl = b_vec.clone();
            let half_cl = half.clone();
            let _ = opt.step(move || {
                x_cl.zero_grad();
                let ax = a_cl.matmul(&x_cl)?;
                let quad = x_cl.mul(&ax)?.sum_dims(&[], false)?.mul(&half_cl)?;
                let lin = b_cl.mul(&x_cl)?.sum_dims(&[], false)?;
                let loss = quad.sub(&lin)?;
                loss.backward()?;
                Ok(loss)
            })?;
            let final_loss = x
                .mul(&a_mat.matmul(&x)?)?
                .sum_dims(&[], false)?
                .mul(&half)?
                .sub(&b_vec.mul(&x)?.sum_dims(&[], false)?)?
                .item_f32()?;
            Ok(json!({
                "x": canon_tensor(&x)?,
                "loss": canon_f32(final_loss),
            }))
        }
        "ema" => {
            let steps = parse_tensor_list(payload, "param_steps", device, false)?;
            if steps.is_empty() {
                return Err(FireError::InvalidArgument(
                    "ema requires non-empty param_steps".into(),
                ));
            }
            let decay = opt_f64(payload, "decay", 0.9)?;
            let mut avg = AveragedModel::ema(&[steps[0].clone()], decay)?;
            for s in &steps {
                avg.update_parameters(std::slice::from_ref(s))?;
            }
            Ok(json!({ "averaged": canon_tensor(&avg.averaged_parameters()[0])? }))
        }
        "scheduler" => {
            let sched_name = req_str(payload, "sched")?;
            let base_lr = opt_f64(payload, "base_lr", 0.1)?;
            let steps = opt_usize(payload, "steps", 10)?;
            let mut lrs = Vec::with_capacity(steps);

            match sched_name {
                "onecycle" => {
                    let strategy = match opt_str(payload, "anneal_strategy", "cos")? {
                        "cos" => AnnealStrategy::Cos,
                        "linear" => AnnealStrategy::Linear,
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown anneal_strategy: {other}"
                            )))
                        }
                    };
                    let mut sch = OneCycleLR::new(OneCycleConfig {
                        max_lr: opt_f64(payload, "max_lr", 0.1)?,
                        total_steps: steps,
                        pct_start: opt_f64(payload, "pct_start", 0.3)?,
                        anneal_strategy: strategy,
                        div_factor: opt_f64(payload, "div_factor", 25.0)?,
                        final_div_factor: opt_f64(payload, "final_div_factor", 1e4)?,
                        three_phase: false,
                    })?;
                    for i in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        if i + 1 < steps {
                            let _ = sch.step();
                        }
                    }
                }
                "plateau" => {
                    let mode = match opt_str(payload, "mode", "min")? {
                        "min" => PlateauMode::Min,
                        "max" => PlateauMode::Max,
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown plateau mode: {other}"
                            )))
                        }
                    };
                    let mut sch = ReduceLROnPlateau::new(
                        base_lr,
                        PlateauConfig {
                            mode,
                            factor: opt_f64(payload, "factor", 0.5)?,
                            patience: opt_usize(payload, "patience", 2)?,
                            threshold: opt_f64(payload, "threshold", 1e-4)?,
                            cooldown: opt_usize(payload, "cooldown", 0)?,
                            min_lr: opt_f64(payload, "min_lr", 0.0)?,
                            ..PlateauConfig::default()
                        },
                    )?;
                    let metrics = parse_f64_vec(req_field(payload, "metrics")?, "metrics")?;
                    for m in metrics {
                        let lr_now = sch.step(m);
                        lrs.push(canon_f32(lr_now as f32));
                    }
                }
                "exponential" => {
                    let mut sch = ExponentialLR::new(base_lr, opt_f64(payload, "gamma", 0.9)?);
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "polynomial" => {
                    let mut sch = PolynomialLR::new(
                        base_lr,
                        opt_usize(payload, "total_iters", steps)?,
                        opt_f64(payload, "power", 1.0)?,
                    );
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "multistep" => {
                    let milestones =
                        parse_usize_vec(req_field(payload, "milestones")?, "milestones")?;
                    let mut sch =
                        MultiStepLR::new(base_lr, milestones, opt_f64(payload, "gamma", 0.1)?);
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "lambda" => {
                    let decay = opt_f64(payload, "decay", 0.95)?;
                    let mut sch = LambdaLR::new(base_lr, move |ep| decay.powi(ep as i32));
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown scheduler: {other}"
                    )))
                }
            }
            Ok(json!({ "lrs": lrs }))
        }
        "clip_grad_value" => {
            let cv = req_f64(payload, "clip_value")?;
            if cv < 0.0 {
                return Err(FireError::InvalidArgument("clip_value must be >= 0".into()));
            }
            let grad_specs = req_field(payload, "grads")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'grads' must be an array".into())
            })?;
            let mut params = Vec::with_capacity(grad_specs.len());
            for gspec in grad_specs {
                let g = make_tensor(gspec, device, false)?;
                let p = Tensor::zeros(g.dims(), g.dtype(), device)?.with_requires_grad(true);
                p.set_grad(Some(g));
                params.push(p);
            }
            clip_grad_value_(&params, cv)?;
            let mut out_grads = Vec::with_capacity(params.len());
            for p in &params {
                out_grads.push(require_grad(p, "grad")?);
            }
            Ok(json!({ "grads": out_grads }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_optim_sched_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 6. med_linalg_ops
// ============================================================================

fn parse_matrix_norm_ord(val: Option<&Value>) -> FireResult<MatrixNormOrd> {
    match val {
        None | Some(Value::Null) => Ok(MatrixNormOrd::Fro),
        Some(v) => {
            if let Some(s) = v.as_str() {
                return match s {
                    "fro" => Ok(MatrixNormOrd::Fro),
                    "nuc" => Ok(MatrixNormOrd::Nuc),
                    "inf" => Ok(MatrixNormOrd::Inf),
                    "-inf" => Ok(MatrixNormOrd::NegInf),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unknown matrix_norm ord: {other}"
                    ))),
                };
            }
            if let Some(n) = v.as_i64() {
                return match n {
                    1 => Ok(MatrixNormOrd::One),
                    -1 => Ok(MatrixNormOrd::NegOne),
                    2 => Ok(MatrixNormOrd::Two),
                    -2 => Ok(MatrixNormOrd::NegTwo),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unsupported integer matrix_norm ord: {other}"
                    ))),
                };
            }
            Err(FireError::InvalidArgument(
                "matrix_norm ord must be string or integer".into(),
            ))
        }
    }
}

fn eval_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    let res: FireResult<Value> =
        match fn_name {
            "qr" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let mode_str = opt_str(payload, "mode", "reduced")?;
                let mode = match mode_str {
                    "reduced" => QrMode::Reduced,
                    "complete" => QrMode::Complete,
                    "r" => QrMode::R,
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown qr mode: {other}"
                        )))
                    }
                };
                let (q, r) = a.qr(mode)?;
                let mut out = Map::new();
                out.insert("q_shape".into(), json!(q.dims()));
                out.insert("r_shape".into(), json!(r.dims()));
                if mode == QrMode::R {
                    out.insert("r".into(), json!(canon_tensor(&r)?));
                } else {
                    let n = a.dims()[a.rank() - 1];
                    let recon = if mode == QrMode::Reduced {
                        q.matmul(&r)?
                    } else {
                        q.narrow(-1, 0, n)?.matmul(&r.narrow(-2, 0, n)?)?
                    };
                    let qtq = q.transpose(-2, -1)?.matmul(&q)?;
                    out.insert("recon".into(), json!(canon_tensor(&recon)?));
                    out.insert("qtq".into(), json!(canon_tensor(&qtq)?));
                    if backward && mode == QrMode::Reduced {
                        let r_cols = r.dims()[r.rank() - 1];
                        let w_vals: Vec<f32> = (1..=(r_cols * r_cols)).map(|v| v as f32).collect();
                        let w = Tensor::from_f32(&w_vals, &[r_cols, r_cols], device)?;
                        let rtr = r.transpose(-2, -1)?.matmul(&r)?;
                        let loss = rtr.mul(&w)?.sum_dims(&[], false)?;
                        loss.backward()?;
                        out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    }
                }
                Ok(Value::Object(out))
            })(),
            "svd" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let full_m = opt_bool(payload, "full_matrices", false)?;
                let (u, s, vh) = a.svd(full_m)?;
                let k = s.dims()[s.rank() - 1];
                let recon = u
                    .narrow(-1, 0, k)?
                    .matmul(&diag_embed_last(&s)?)?
                    .matmul(&vh.narrow(-2, 0, k)?)?;
                let utu = u.transpose(-2, -1)?.matmul(&u)?;
                let mut out = Map::new();
                out.insert("u_shape".into(), json!(u.dims()));
                out.insert("vh_shape".into(), json!(vh.dims()));
                out.insert("s".into(), json!(canon_tensor(&s)?));
                out.insert("recon".into(), json!(canon_tensor(&recon)?));
                out.insert("utu".into(), json!(canon_tensor(&utu)?));
                if backward {
                    weighted_backward(&s)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "svdvals" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let s = a.svdvals()?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(s.dims()));
                out.insert("values".into(), json!(canon_tensor(&s)?));
                if backward {
                    weighted_backward(&s)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "cholesky" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let upper = opt_bool(payload, "upper", false)?;
                let chol = a.cholesky(upper)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(chol.dims()));
                out.insert("values".into(), json!(canon_tensor(&chol)?));
                if backward {
                    weighted_backward(&chol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "lu" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let (p, l_mat, u_mat) = a.lu()?;
                let recon = p.matmul(&l_mat)?.matmul(&u_mat)?;
                Ok(json!({
                    "p_shape": p.dims(),
                    "l_shape": l_mat.dims(),
                    "u_shape": u_mat.dims(),
                    "recon": canon_tensor(&recon)?,
                }))
            })(),
            "solve" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let sol = a.solve(&b)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(sol.dims()));
                out.insert("values".into(), json!(canon_tensor(&sol)?));
                if backward {
                    weighted_backward(&sol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "solve_triangular" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let upper = opt_bool(payload, "upper", false)?;
                let left = opt_bool(payload, "left", true)?;
                let unitri = opt_bool(payload, "unitriangular", false)?;
                let sol = a.solve_triangular(&b, upper, left, unitri)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(sol.dims()));
                out.insert("values".into(), json!(canon_tensor(&sol)?));
                if backward {
                    weighted_backward(&sol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "inv" | "pinv" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let res_t = if fn_name == "inv" {
                    a.inv()?
                } else {
                    let rcond = opt_f64(payload, "rcond", 1e-5)?;
                    a.pinv(Some(rcond), None, None)?
                };
                let mut out = Map::new();
                out.insert("shape".into(), json!(res_t.dims()));
                out.insert("values".into(), json!(canon_tensor(&res_t)?));
                if backward {
                    weighted_backward(&res_t)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "eigh" | "eigvalsh" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let uplo_s = opt_str(payload, "uplo", "L")?;
                let uplo = uplo_s
                    .chars()
                    .next()
                    .ok_or_else(|| FireError::InvalidArgument("Empty uplo".into()))?;
                let mut out = Map::new();
                let w = if fn_name == "eigh" {
                    let (w, v) = a.eigh(uplo)?;
                    let recon = v
                        .matmul(&diag_embed_last(&w)?)?
                        .matmul(&v.transpose(-2, -1)?)?;
                    let vtv = v.transpose(-2, -1)?.matmul(&v)?;
                    out.insert("eigenvalues".into(), json!(canon_tensor(&w)?));
                    out.insert("recon".into(), json!(canon_tensor(&recon)?));
                    out.insert("vtv".into(), json!(canon_tensor(&vtv)?));
                    w
                } else {
                    let w = a.eigvalsh(uplo)?;
                    out.insert("eigenvalues".into(), json!(canon_tensor(&w)?));
                    w
                };
                if backward {
                    weighted_backward(&w)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "det" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let d = a.det()?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(d.dims()));
                out.insert("values".into(), json!(canon_tensor(&d)?));
                if backward {
                    weighted_or_scalar_backward(&d)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "slogdet" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let (sign, lad) = a.slogdet()?;
                let mut out = Map::new();
                out.insert("sign".into(), json!(canon_tensor(&sign)?));
                out.insert("logabsdet".into(), json!(canon_tensor(&lad)?));
                if backward {
                    weighted_or_scalar_backward(&lad)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "matrix_norm" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let ord = parse_matrix_norm_ord(payload.get("ord"))?;
                let keepdim = opt_bool(payload, "keepdim", false)?;
                let n = a.matrix_norm(ord, (-2, -1), keepdim)?;
                Ok(json!({
                    "shape": n.dims(),
                    "values": canon_tensor(&n)?,
                }))
            })(),
            "cond" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let ord = match payload.get("ord") {
                    None | Some(Value::Null) => None,
                    other => Some(parse_matrix_norm_ord(other)?),
                };
                let c = a.cond(ord)?;
                Ok(json!({
                    "shape": c.dims(),
                    "values": canon_tensor(&c)?,
                }))
            })(),
            "lstsq" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let b = make_tensor(req_field(payload, "b")?, device, false)?;
                let r = a.lstsq(&b, None)?;
                let rank_val =
                    r.rank.to_i64_vec()?.first().copied().ok_or_else(|| {
                        FireError::BackendError("lstsq returned empty rank".into())
                    })?;
                Ok(json!({
                    "solution_shape": r.solution.dims(),
                    "solution": canon_tensor(&r.solution)?,
                    "rank": rank_val,
                    "singular_values": canon_tensor(&r.singular_values)?,
                }))
            })(),
            "kron" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let k = a.kron(&b)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(k.dims()));
                out.insert("values".into(), json!(canon_tensor(&k)?));
                if backward {
                    weighted_backward(&k)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "cross" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let dim = opt_isize(payload, "dim", -1)?;
                let c = a.cross(&b, dim)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(c.dims()));
                out.insert("values".into(), json!(canon_tensor(&c)?));
                if backward {
                    weighted_backward(&c)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            other => Err(FireError::InvalidArgument(format!(
                "Unknown med_linalg_ops fn: {other}"
            ))),
        };

    res.map_err(|e| match e {
        FireError::InvalidArgument(_) => e,
        other => FireError::InvalidArgument(other.to_string()),
    })
}

// ============================================================================
// 7. med_compile_aot_ops
// ============================================================================

fn eval_compile_aot_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "conv_bn_pool_train" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let cw = make_tensor(req_field(payload, "conv_w")?, device, false)?;
            let cb = make_tensor(req_field(payload, "conv_b")?, device, false)?;
            let bw = make_tensor(req_field(payload, "bn_w")?, device, false)?;
            let bb = make_tensor(req_field(payload, "bn_b")?, device, false)?;
            let bm = make_tensor(req_field(payload, "bn_mean")?, device, false)?;
            let bv = make_tensor(req_field(payload, "bn_var")?, device, false)?;
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;

            let mut gb = GraphBuilder::new();
            let vx = gb.input(x.shape().clone(), x.dtype());
            let vcw = gb.input(cw.shape().clone(), cw.dtype());
            let vcb = gb.input(cb.shape().clone(), cb.dtype());
            let vbw = gb.input(bw.shape().clone(), bw.dtype());
            let vbb = gb.input(bb.shape().clone(), bb.dtype());
            let vbm = gb.input(bm.shape().clone(), bm.dtype());
            let vbv = gb.input(bv.shape().clone(), bv.dtype());
            let vtgt = gb.input(tgt.shape().clone(), tgt.dtype());

            let h1 = gb.conv2d(vx, vcw, Some(vcb), [1, 1], [1, 1], [1, 1], 1)?;
            let h2 = gb.batch_norm2d(
                h1,
                Some(vbw),
                Some(vbb),
                Some(vbm),
                Some(vbv),
                false,
                0.1,
                1e-5,
            )?;
            let h3 = gb.leaky_relu(h2, 0.1)?;
            let h4 = gb.max_pool2d(h3, [2, 2], [2, 2], [0, 0])?;
            let h5 = gb.clamp(h4, Some(-2.0), Some(2.0))?;
            let vloss = gb.mse_loss(h5, vtgt)?;
            let ir = gb.finish(vloss)?;

            let compiled = compile_training_graph(ir, vec![0, 1, 2])?;
            let (loss, grads, _) = compiled.run_step(&[&x, &cw, &cb, &bw, &bb, &bm, &bv, &tgt])?;

            let gx = grads[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_x".into()))?;
            let gw = grads[1]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_w".into()))?;
            let gb_t = grads[2]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_b".into()))?;

            Ok(json!({
                "loss": canon_f32(loss.item_f32()?),
                "grad_x": canon_tensor(gx)?,
                "grad_w": canon_tensor(gw)?,
                "grad_b": canon_tensor(gb_t)?,
            }))
        }
        "where_gather_pad" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let other = make_tensor(req_field(payload, "other")?, device, false)?;
            let cond = make_tensor(req_field(payload, "cond")?, device, false)?;
            let indices = make_tensor(req_field(payload, "indices")?, device, true)?;
            let pad = parse_signed_shape(req_field(payload, "pad")?)?;

            // Forward compiled graph
            let mut gb_fwd = GraphBuilder::new();
            let vx = gb_fwd.input(x.shape().clone(), x.dtype());
            let vcond = gb_fwd.input(cond.shape().clone(), cond.dtype());
            let vother = gb_fwd.input(other.shape().clone(), other.dtype());
            let vidx = gb_fwd.input(indices.shape().clone(), indices.dtype());
            let vp = gb_fwd.pad(vx, pad.clone(), IrPadMode::Reflect, 0.0)?;
            let vw = gb_fwd.where_cond(vcond, vp, vother)?;
            let vg = gb_fwd.index_select(vw, 1, vidx)?;
            let vout = gb_fwd.softplus(vg, 1.0, 20.0)?;
            let fwd_ir = gb_fwd.finish(vout)?;

            let compiled_fwd = CompiledGraph::compile(fwd_ir, device)?;
            let out = compiled_fwd.run(&[&x, &cond, &other, &indices])?;

            // Joint AOT training graph with weighted scalar loss for grad_x
            let w_loss = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, device)?;
            let mut gb_bwd = GraphBuilder::new();
            let bx = gb_bwd.input(x.shape().clone(), x.dtype());
            let bcond = gb_bwd.input(cond.shape().clone(), cond.dtype());
            let bother = gb_bwd.input(other.shape().clone(), other.dtype());
            let bidx = gb_bwd.input(indices.shape().clone(), indices.dtype());
            let bw_in = gb_bwd.input(w_loss.shape().clone(), w_loss.dtype());
            let bp = gb_bwd.pad(bx, pad, IrPadMode::Reflect, 0.0)?;
            let bw = gb_bwd.where_cond(bcond, bp, bother)?;
            let bg = gb_bwd.index_select(bw, 1, bidx)?;
            let bout = gb_bwd.softplus(bg, 1.0, 20.0)?;
            let bmul = gb_bwd.binary(BinaryOp::Mul, bout, bw_in)?;
            let bloss = gb_bwd.reduce(ReduceOp::Sum, bmul, vec![], false)?;
            let bwd_ir = gb_bwd.finish(bloss)?;

            let compiled_train = compile_training_graph(bwd_ir, vec![0])?;
            let (_, grads, _) = compiled_train.run_step(&[&x, &cond, &other, &indices, &w_loss])?;
            let gx = grads[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_x".into()))?;

            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": canon_tensor(gx)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_compile_aot_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 8. med_distributions_ops
// ============================================================================

fn build_distribution(
    dist_name: &str,
    p: &Value,
    device: Device,
    req_grad: bool,
) -> FireResult<(AnyDistribution, Vec<Tensor>)> {
    let mut plist = Vec::new();
    match dist_name {
        "categorical" => {
            if let Some(logits_spec) = p.get("logits") {
                let t = make_tensor(logits_spec, device, false)?.with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Categorical(Categorical::from_logits(t)?),
                    plist,
                ))
            } else {
                let t = make_tensor(req_field(p, "probs")?, device, false)?
                    .with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Categorical(Categorical::from_probs(t)?),
                    plist,
                ))
            }
        }
        "bernoulli" => {
            if let Some(logits_spec) = p.get("logits") {
                let t = make_tensor(logits_spec, device, false)?.with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Bernoulli(Bernoulli::from_logits(t)?),
                    plist,
                ))
            } else {
                let t = make_tensor(req_field(p, "probs")?, device, false)?
                    .with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((AnyDistribution::Bernoulli(Bernoulli::from_probs(t)?), plist))
            }
        }
        "normal" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Normal(Normal::new(loc, scale)?), plist))
        }
        "uniform" => {
            let low =
                make_tensor(req_field(p, "low")?, device, false)?.with_requires_grad(req_grad);
            let high =
                make_tensor(req_field(p, "high")?, device, false)?.with_requires_grad(req_grad);
            plist.push(low.clone());
            plist.push(high.clone());
            Ok((AnyDistribution::Uniform(Uniform::new(low, high)?), plist))
        }
        "exponential" => {
            let rate =
                make_tensor(req_field(p, "rate")?, device, false)?.with_requires_grad(req_grad);
            plist.push(rate.clone());
            Ok((AnyDistribution::Exponential(Exponential::new(rate)?), plist))
        }
        "laplace" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Laplace(Laplace::new(loc, scale)?), plist))
        }
        "gumbel" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Gumbel(Gumbel::new(loc, scale)?), plist))
        }
        "gamma" => {
            let c = make_tensor(req_field(p, "concentration")?, device, false)?
                .with_requires_grad(req_grad);
            let r = make_tensor(req_field(p, "rate")?, device, false)?.with_requires_grad(req_grad);
            plist.push(c.clone());
            plist.push(r.clone());
            Ok((AnyDistribution::Gamma(Gamma::new(c, r)?), plist))
        }
        "beta" => {
            let c1 = make_tensor(req_field(p, "concentration1")?, device, false)?
                .with_requires_grad(req_grad);
            let c0 = make_tensor(req_field(p, "concentration0")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(c1.clone());
            plist.push(c0.clone());
            Ok((AnyDistribution::Beta(Beta::new(c1, c0)?), plist))
        }
        "dirichlet" => {
            let c = make_tensor(req_field(p, "concentration")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(c.clone());
            Ok((AnyDistribution::Dirichlet(Dirichlet::new(c)?), plist))
        }
        "multivariate_normal" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let cov = make_tensor(req_field(p, "covariance_matrix")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(cov.clone());
            Ok((
                AnyDistribution::MultivariateNormal(MultivariateNormal::from_covariance_matrix(
                    loc, cov,
                )?),
                plist,
            ))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown distribution: {other}"
        ))),
    }
}

fn dist_cdf(d: &AnyDistribution, val: &Tensor) -> FireResult<Tensor> {
    match d {
        AnyDistribution::Normal(x) => x.cdf(val),
        AnyDistribution::Uniform(x) => x.cdf(val),
        AnyDistribution::Exponential(x) => x.cdf(val),
        AnyDistribution::Laplace(x) => x.cdf(val),
        AnyDistribution::Gumbel(x) => x.cdf(val),
        other => Err(FireError::InvalidArgument(format!(
            "{} does not implement cdf",
            other.type_name()
        ))),
    }
}

fn dist_icdf(d: &AnyDistribution, val: &Tensor) -> FireResult<Tensor> {
    match d {
        AnyDistribution::Normal(x) => x.icdf(val),
        AnyDistribution::Uniform(x) => x.icdf(val),
        AnyDistribution::Exponential(x) => x.icdf(val),
        AnyDistribution::Laplace(x) => x.icdf(val),
        AnyDistribution::Gumbel(x) => x.icdf(val),
        other => Err(FireError::InvalidArgument(format!(
            "{} does not implement icdf",
            other.type_name()
        ))),
    }
}

fn eval_distributions_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "stats_logprob")?;

    if fn_name == "gumbel_softmax" {
        let logits =
            make_tensor(req_field(payload, "logits")?, device, false)?.with_requires_grad(true);
        let gumbels = make_tensor(req_field(payload, "gumbels")?, device, false)?;
        let tau = opt_f64(payload, "tau", 1.0)?;
        let hard = opt_bool(payload, "hard", false)?;
        let dim = opt_isize(payload, "dim", -1)?;
        let out = gumbel_softmax_with_noise(&logits, &gumbels, tau, hard, dim)?;
        weighted_backward(&out)?;
        return Ok(json!({
            "shape": out.dims(),
            "values": canon_tensor(&out)?,
            "grad_logits": require_grad(&logits, "logits")?,
        }));
    }

    let dist_name = req_str(payload, "dist")?;

    if fn_name == "kl" {
        let (p_dist, _) = build_distribution(dist_name, req_field(payload, "p")?, device, false)?;
        let (q_dist, _) = build_distribution(dist_name, req_field(payload, "q")?, device, false)?;
        let out = kl_divergence(&p_dist, &q_dist)?;
        return Ok(json!({
            "shape": out.dims(),
            "values": canon_tensor(&out)?,
        }));
    }

    if fn_name == "stats_logprob" {
        let backward = opt_bool(payload, "backward", false)?;
        let (dist_obj, plist) =
            build_distribution(dist_name, req_field(payload, "params")?, device, backward)?;
        let val = make_tensor(
            req_field(payload, "value")?,
            device,
            dist_name == "categorical",
        )?;
        let (lp, ent, mean_opt, var_opt) = match &dist_obj {
            AnyDistribution::Categorical(d) => (d.log_prob(&val)?, d.entropy()?, None, None),
            AnyDistribution::Bernoulli(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Normal(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Uniform(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Exponential(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Laplace(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Gumbel(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Gamma(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Beta(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Dirichlet(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::MultivariateNormal(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
        };

        let mut res = Map::new();
        res.insert("log_prob".into(), json!(canon_tensor(&lp)?));
        res.insert("entropy".into(), json!(canon_tensor(&ent)?));
        if let Some(m) = mean_opt {
            res.insert("mean".into(), json!(canon_tensor(&m)?));
        }
        if let Some(v) = var_opt {
            res.insert("variance".into(), json!(canon_tensor(&v)?));
        }
        if let Some(cdf_at) = opt_tensor(payload, "cdf_at", device, false)? {
            res.insert(
                "cdf".into(),
                json!(canon_tensor(&dist_cdf(&dist_obj, &cdf_at)?)?),
            );
        }
        if let Some(icdf_at) = opt_tensor(payload, "icdf_at", device, false)? {
            res.insert(
                "icdf".into(),
                json!(canon_tensor(&dist_icdf(&dist_obj, &icdf_at)?)?),
            );
        }
        if backward {
            weighted_or_scalar_backward(&lp)?;
            let mut grads = Vec::with_capacity(plist.len());
            for (i, p) in plist.iter().enumerate() {
                grads.push(require_grad(p, &format!("param[{i}]"))?);
            }
            res.insert("grad_params".into(), json!(grads));
        }
        return Ok(Value::Object(res));
    }

    Err(FireError::InvalidArgument(format!(
        "Unknown med_distributions_ops fn: {fn_name}"
    )))
}

// ============================================================================
// 9. med_complex_fft_ops
// ============================================================================

fn parse_fft_norm(name: &str) -> FireResult<FftNorm> {
    match name {
        "backward" => Ok(FftNorm::Backward),
        "ortho" => Ok(FftNorm::Ortho),
        "forward" => Ok(FftNorm::Forward),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown fft norm: {other}"
        ))),
    }
}

fn eval_complex_fft_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;
    let norm = parse_fft_norm(opt_str(payload, "norm", "backward")?)?;

    match fn_name {
        "complex_arith" => {
            let a_re = make_tensor(req_field(payload, "a_re")?, device, false)?
                .with_requires_grad(backward);
            let a_im = make_tensor(req_field(payload, "a_im")?, device, false)?
                .with_requires_grad(backward);
            let a = complex(&a_re, &a_im)?;
            let subop = req_str(payload, "subop")?;
            match subop {
                "add" | "sub" | "mul" | "div" => {
                    let b_re = make_tensor(req_field(payload, "b_re")?, device, false)?;
                    let b_im = make_tensor(req_field(payload, "b_im")?, device, false)?;
                    let b = complex(&b_re, &b_im)?;
                    let out = match subop {
                        "add" => complex_add(&a, &b)?,
                        "sub" => complex_sub(&a, &b)?,
                        "mul" => complex_mul(&a, &b)?,
                        "div" => complex_div(&a, &b)?,
                        _ => unreachable!(),
                    };
                    let mut res = Map::new();
                    res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                    res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                    if backward {
                        weighted_complex_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                "conj" => {
                    let out = a.conj()?;
                    let mut res = Map::new();
                    res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                    res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                    if backward {
                        weighted_complex_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                "abs" | "angle" => {
                    let out = if subop == "abs" {
                        a.complex_abs()?
                    } else {
                        a.angle()?
                    };
                    let mut res = Map::new();
                    res.insert("values".into(), json!(canon_tensor(&out)?));
                    if backward {
                        weighted_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown complex_arith subop: {other}"
                ))),
            }
        }
        "fft" | "ifft" => {
            let re =
                make_tensor(req_field(payload, "re")?, device, false)?.with_requires_grad(backward);
            let im =
                make_tensor(req_field(payload, "im")?, device, false)?.with_requires_grad(backward);
            let x = complex(&re, &im)?;
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = if fn_name == "fft" {
                fft(&x, n, dim, norm)?
            } else {
                ifft(&x, n, dim, norm)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
            res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
            if backward {
                weighted_complex_backward(&out)?;
                res.insert("grad_re".into(), json!(require_grad(&re, "re")?));
                res.insert("grad_im".into(), json!(require_grad(&im, "im")?));
            }
            Ok(Value::Object(res))
        }
        "rfft" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = rfft(&x, n, dim, norm)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
            res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
            if backward {
                weighted_complex_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "irfft" => {
            let re =
                make_tensor(req_field(payload, "re")?, device, false)?.with_requires_grad(backward);
            let im =
                make_tensor(req_field(payload, "im")?, device, false)?.with_requires_grad(backward);
            let x = complex(&re, &im)?;
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = irfft(&x, n, dim, norm)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_re".into(), json!(require_grad(&re, "re")?));
                res.insert("grad_im".into(), json!(require_grad(&im, "im")?));
            }
            Ok(Value::Object(res))
        }
        "fft2" | "rfft2" | "irfft2" => {
            let s = match payload.get("s") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let vec = parse_usize_vec(v, "s")?;
                    if vec.len() != 2 {
                        return Err(FireError::InvalidArgument(format!(
                            "Field 's' expected 2 elements, got {}",
                            vec.len()
                        )));
                    }
                    Some([vec[0], vec[1]])
                }
            };
            if fn_name == "fft2" {
                let x = complex(
                    &make_tensor(req_field(payload, "re")?, device, false)?,
                    &make_tensor(req_field(payload, "im")?, device, false)?,
                )?;
                let out = fft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "re": canon_tensor(&out.real()?)?,
                    "im": canon_tensor(&out.imag()?)?,
                }))
            } else if fn_name == "rfft2" {
                let x = make_tensor(req_field(payload, "x")?, device, false)?;
                let out = rfft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "re": canon_tensor(&out.real()?)?,
                    "im": canon_tensor(&out.imag()?)?,
                }))
            } else {
                let x = complex(
                    &make_tensor(req_field(payload, "re")?, device, false)?,
                    &make_tensor(req_field(payload, "im")?, device, false)?,
                )?;
                let out = irfft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "values": canon_tensor(&out)?,
                }))
            }
        }
        "fftshift" | "ifftshift" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dims = match payload.get("dims") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_signed_shape(v)?),
            };
            let out = if fn_name == "fftshift" {
                fftshift(&x, dims.as_deref())?
            } else {
                ifftshift(&x, dims.as_deref())?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "fftfreq" | "rfftfreq" => {
            let n_i64 = req_i64(payload, "n")?;
            if n_i64 <= 0 {
                return Err(FireError::InvalidArgument("n must be > 0".into()));
            }
            let d = opt_f64(payload, "d", 1.0)?;
            let out = if fn_name == "fftfreq" {
                fftfreq(n_i64 as usize, d, DType::F32, device)?
            } else {
                rfftfreq(n_i64 as usize, d, DType::F32, device)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "stft" | "istft" => {
            let n_fft = req_usize(payload, "n_fft")?;
            let hop = req_usize(payload, "hop_length")?;
            let win_len = opt_usize(payload, "win_length", n_fft)?;
            let window = match opt_str(payload, "window", "hann")? {
                "hann" => hann_window(win_len, true, DType::F32, device)?,
                "hamming" => hamming_window(win_len, true, 0.54, 0.46, DType::F32, device)?,
                "blackman" => blackman_window(win_len, true, DType::F32, device)?,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown stft window: {other}"
                    )))
                }
            };
            let center = opt_bool(payload, "center", true)?;
            let normalized = opt_bool(payload, "normalized", false)?;
            if fn_name == "stft" {
                let x = make_tensor(req_field(payload, "x")?, device, false)?
                    .with_requires_grad(backward);
                let out = stft(
                    &x,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    StftPadMode::Reflect,
                    normalized,
                    None,
                    true,
                )?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                if backward {
                    weighted_complex_backward(&out)?;
                    res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                }
                Ok(Value::Object(res))
            } else {
                let x_sig = make_tensor(req_field(payload, "x")?, device, false)?;
                let sig_len = x_sig
                    .dims()
                    .last()
                    .copied()
                    .ok_or_else(|| FireError::ShapeMismatch("istft x cannot be 0D".into()))?;
                let spec = stft(
                    &x_sig,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    StftPadMode::Reflect,
                    normalized,
                    None,
                    true,
                )?;
                let rec = istft(
                    &spec,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    normalized,
                    None,
                    Some(sig_len),
                )?;
                Ok(json!({
                    "shape": rec.dims(),
                    "values": canon_tensor(&rec)?,
                }))
            }
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_complex_fft_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 10. med_sparse_nested_ops
// ============================================================================

fn eval_sparse_nested_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "sparse_coo_coalesce_dense" => {
            let rows = parse_i32_vec(req_field(payload, "rows")?, "rows")?;
            let cols = parse_i32_vec(req_field(payload, "cols")?, "cols")?;
            let vals = parse_f32_vec(req_field(payload, "values")?, "values")?;
            let shape_dims = parse_shape(req_field(payload, "shape")?)?;
            if rows.len() != cols.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "rows len ({}) != cols len ({})",
                    rows.len(),
                    cols.len()
                )));
            }
            let nnz = rows.len();
            let mut idx_flat = Vec::with_capacity(nnz * 2);
            idx_flat.extend_from_slice(&rows);
            idx_flat.extend_from_slice(&cols);
            let indices = Tensor::from_i32(&idx_flat, &[2, nnz], device)?;
            let values = Tensor::from_f32(&vals, &[vals.len()], device)?;
            let sp =
                SparseCooTensor::new(indices, values, Shape::try_new(&shape_dims)?)?.coalesce()?;
            let out_rows = sp.indices().select(0, 0)?.to_i32_vec()?;
            let out_cols = sp.indices().select(0, 1)?.to_i32_vec()?;
            let dense = sp.to_dense()?;
            Ok(json!({
                "nnz": sp.nnz(),
                "rows": out_rows,
                "cols": out_cols,
                "values": canon_tensor(sp.values())?,
                "dense": canon_tensor(&dense)?,
            }))
        }
        "sparse_csr_spmm" => {
            let crow = parse_i32_vec(req_field(payload, "crow")?, "crow")?;
            let col = parse_i32_vec(req_field(payload, "col")?, "col")?;
            let vals = parse_f32_vec(req_field(payload, "values")?, "values")?;
            let shape_dims = parse_shape(req_field(payload, "shape")?)?;
            let crow_t = Tensor::from_i32(&crow, &[crow.len()], device)?;
            let col_t = Tensor::from_i32(&col, &[col.len()], device)?;
            let vals_t =
                Tensor::from_f32(&vals, &[vals.len()], device)?.with_requires_grad(backward);
            let dense_b = make_tensor(req_field(payload, "dense_b")?, device, false)?
                .with_requires_grad(backward);
            let sp =
                SparseCsrTensor::new(crow_t, col_t, vals_t.clone(), Shape::try_new(&shape_dims)?)?;
            let out = sparse_mm_csr(&sp, &dense_b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert(
                    "grad_values".into(),
                    json!(require_grad(&vals_t, "values")?),
                );
                res.insert("grad_b".into(), json!(require_grad(&dense_b, "dense_b")?));
            }
            Ok(Value::Object(res))
        }
        "nested_to_padded" => {
            let seqs = parse_tensor_list(payload, "seqs", device, false)?;
            let pad_val = opt_f64(payload, "padding_value", 0.0)?;
            let nt = NestedTensor::from_tensors(&seqs)?;
            let padded = nt.to_padded_tensor(pad_val, None)?;
            Ok(json!({
                "lengths": nt.lengths(),
                "padded_shape": padded.dims(),
                "padded_values": canon_tensor(&padded)?,
            }))
        }
        "nested_varlen_sdpa" => {
            let q_seqs: Vec<Tensor> = parse_tensor_list(payload, "q_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let k_seqs: Vec<Tensor> = parse_tensor_list(payload, "k_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let v_seqs: Vec<Tensor> = parse_tensor_list(payload, "v_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let is_causal = opt_bool(payload, "is_causal", false)?;
            let outs = varlen_sdpa_seqs_with_layout(
                &q_seqs,
                &k_seqs,
                &v_seqs,
                is_causal,
                None,
                false,
                VarlenAttentionLayout::HeadSeqDim,
            )?;
            let mut out_vals = Vec::with_capacity(outs.len());
            for o in &outs {
                out_vals.push(canon_tensor(o)?);
            }
            let mut res = Map::new();
            res.insert("outputs".into(), json!(out_vals));
            if backward {
                let mut total: Option<Tensor> = None;
                for o in &outs {
                    let wl = weighted_loss(o)?;
                    total = Some(match total {
                        None => wl,
                        Some(acc) => acc.add(&wl)?,
                    });
                }
                if let Some(loss) = total {
                    loss.backward()?;
                }
                let mut grad_q = Vec::with_capacity(q_seqs.len());
                for (i, q) in q_seqs.iter().enumerate() {
                    grad_q.push(require_grad(q, &format!("q_seqs[{i}]"))?);
                }
                res.insert("grad_q".into(), json!(grad_q));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_sparse_nested_ops fn: {other}"
        ))),
    }
}

// ============================================================================
// 11. med_profiler_export_onnx_ops
// ============================================================================

fn eval_profiler_export_onnx_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    if fn_name != "export_and_onnx_mlp" {
        return Err(FireError::InvalidArgument(format!(
            "Unknown med_profiler_export_onnx_ops fn: {fn_name}"
        )));
    }

    let x_ex = make_tensor(req_field(payload, "x_example")?, device, false)?;
    let x_dyn = make_tensor(req_field(payload, "x_dynamic")?, device, false)?;
    let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
    let b1 = make_tensor(req_field(payload, "b1")?, device, false)?;
    let w2 = make_tensor(req_field(payload, "w2")?, device, false)?;
    let b2 = make_tensor(req_field(payload, "b2")?, device, false)?;
    let min_batch = opt_usize(payload, "min_batch", 1)?;
    let max_batch = opt_usize(payload, "max_batch", 8)?;

    if x_ex.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "x_example must be 2D, got {}",
            x_ex.shape()
        )));
    }
    let in_features = x_ex.dims()[1];

    let mut gb = GraphBuilder::new();
    let vx = gb.input(x_ex.shape().clone(), x_ex.dtype());
    let vw1 = gb.input(w1.shape().clone(), w1.dtype());
    let vb1 = gb.input(b1.shape().clone(), b1.dtype());
    let vw2 = gb.input(w2.shape().clone(), w2.dtype());
    let vb2 = gb.input(b2.shape().clone(), b2.dtype());
    let vw1_t = gb.transpose(vw1, 0, 1)?;
    let h1 = gb.matmul(vx, vw1_t)?;
    let h1_b = gb.binary(BinaryOp::Add, h1, vb1)?;
    let h = gb.unary(UnaryOp::Relu, h1_b);
    let vw2_t = gb.transpose(vw2, 0, 1)?;
    let h2 = gb.matmul(h, vw2_t)?;
    let out_id = gb.binary(BinaryOp::Add, h2, vb2)?;
    let ir = gb.finish(out_id)?;

    let prog = ExportedProgram::export_program(
        ir,
        vec![
            ("w1".to_string(), w1),
            ("b1".to_string(), b1),
            ("w2".to_string(), w2),
            ("b2".to_string(), b2),
        ],
        vec![TensorSpec {
            name: "x".to_string(),
            shape: vec![
                SymDim::Symbolic("B".to_string()),
                SymDim::Static(in_features),
            ],
            dtype: x_ex.dtype(),
        }],
        vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".to_string(),
            min: min_batch,
            max: max_batch,
        }],
    )?;

    let mut prof = ProfileSession::start(ProfilerConfig::new())?;
    let outs = {
        let _scope = record_function("mlp_forward");
        prog.run(&[x_dyn])?
    };
    prof.stop();
    let has_events = !prof.events().is_empty();

    let out = outs
        .into_iter()
        .next()
        .ok_or_else(|| FireError::BackendError("ExportedProgram returned no outputs".into()))?;

    let onnx_bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET)?;
    let summary = inspect_onnx_bytes(&onnx_bytes)?;

    let has_matmul_or_gemm = summary
        .op_types
        .iter()
        .any(|op| op == "MatMul" || op == "Gemm");
    let has_relu = summary.op_types.iter().any(|op| op == "Relu");

    Ok(json!({
        "dynamic_shape": out.dims(),
        "dynamic_values": canon_tensor(&out)?,
        "ir_version": summary.ir_version,
        "opset": summary.opset_version,
        "num_initializers": summary.num_initializers,
        "has_matmul_or_gemm": has_matmul_or_gemm,
        "has_relu": has_relu,
        "profile_has_events": has_events,
    }))
}
