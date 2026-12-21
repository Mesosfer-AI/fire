//! Fused CPU `RMSNorm`, `LayerNorm`, and chunked online `CrossEntropy` kernels (forward and backward).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, read_i32_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
};
use crate::{CrossEntropyOpts, ReductionMode, TensorView};

use super::{f64_vec_to_cpu_buf, read_index_i64, read_view_f64};

const CE_CHUNK_SIZE: usize = 256;

/// Validates and computes `RMSNorm(x, weight, eps) = x * rsqrt(mean(x^2, -1) + eps) * weight`.
pub(crate) fn run_rms_norm(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<PooledCpuBuffer> {
    if x.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "RMSNorm dtype mismatch: {} vs {}",
            x.dtype, weight.dtype
        )));
    }
    ensure_float_dtype(x.dtype, "rms_norm")?;
    let Some(&d) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "RMSNorm requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [d] {
        return Err(FireError::ShapeMismatch(format!(
            "RMSNorm weight shape {} must match last dim [{d}]",
            weight.shape
        )));
    }

    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&weight)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 || d == 0 {
        return Ok(out);
    }

    let rows = numel / d;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);

    let mut weights = Vec::with_capacity(d);
    for j in 0..d {
        weights.push(read_view_f64(&weight, w_buf.as_slice(), w_f32, j)?);
    }

    let mut row_vals = vec![0.0f64; d];
    for r in 0..rows {
        let base = r * d;
        let mut sum_sq = 0.0f64;
        for (j, rv) in row_vals.iter_mut().enumerate() {
            let v = read_view_f64(&x, x_buf.as_slice(), x_f32, base + j)?;
            *rv = v;
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / d as f64 + f64::from(eps)).sqrt();
        for (j, (&rv, &wv)) in row_vals.iter().zip(&weights).enumerate() {
            let val = rv * inv_rms * wv;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[base + j] = val as f32;
            } else {
                write_f64_at(out.as_mut_slice(), x.dtype, base + j, val)?;
            }
        }
    }
    Ok(out)
}

/// Validates and computes PyTorch-compatible `LayerNorm(x, [D], weight, bias, eps)`.
pub(crate) fn run_layer_norm(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<PooledCpuBuffer> {
    if x.dtype != weight.dtype || x.dtype != bias.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "LayerNorm dtype mismatch: {}, {}, {}",
            x.dtype, weight.dtype, bias.dtype
        )));
    }
    ensure_float_dtype(x.dtype, "layer_norm")?;
    let Some(&d) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "LayerNorm requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [d] || bias.shape.dims() != [d] {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {} and bias {} must match last dim [{d}]",
            weight.shape, bias.shape
        )));
    }

    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&weight)?;
    let b_buf = require_cpu_buf(&bias)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 || d == 0 {
        return Ok(out);
    }

    let rows = numel / d;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);
    let b_f32 = try_as_f32_slice(b_buf, bias.dtype);

    let mut weights = Vec::with_capacity(d);
    let mut biases = Vec::with_capacity(d);
    for j in 0..d {
        weights.push(read_view_f64(&weight, w_buf.as_slice(), w_f32, j)?);
        biases.push(read_view_f64(&bias, b_buf.as_slice(), b_f32, j)?);
    }

    let mut row_vals = vec![0.0f64; d];
    for r in 0..rows {
        let base = r * d;
        let mut sum = 0.0f64;
        for (j, rv) in row_vals.iter_mut().enumerate() {
            let v = read_view_f64(&x, x_buf.as_slice(), x_f32, base + j)?;
            *rv = v;
            sum += v;
        }
        let mean = sum / d as f64;
        let mut var_sum = 0.0f64;
        for &rv in &row_vals {
            let diff = rv - mean;
            var_sum += diff * diff;
        }
        let inv_std = 1.0 / (var_sum / d as f64 + f64::from(eps)).sqrt();
        for (j, ((&rv, &wv), &bv)) in row_vals.iter().zip(&weights).zip(&biases).enumerate() {
            let norm = (rv - mean) * inv_std;
            let val = norm * wv + bv;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[base + j] = val as f32;
            } else {
                write_f64_at(out.as_mut_slice(), x.dtype, base + j, val)?;
            }
        }
    }
    Ok(out)
}

/// Validates cross-entropy shapes/dtypes and returns `(n, v)`.
pub(crate) fn validate_cross_entropy(
    logits: &TensorView<'_>,
    targets: &TensorView<'_>,
) -> FireResult<(usize, usize)> {
    ensure_float_dtype(logits.dtype, "cross_entropy")?;
    if targets.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "cross_entropy targets must be I32, got {}",
            targets.dtype
        )));
    }
    if logits.shape.rank() != 2 || targets.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "cross_entropy expects logits [N, V] and targets [N], got {} and {}",
            logits.shape, targets.shape
        )));
    }
    let n = logits.shape.dims()[0];
    let v = logits.shape.dims()[1];
    if targets.shape.dims()[0] != n {
        return Err(FireError::ShapeMismatch(format!(
            "cross_entropy batch size mismatch: logits {n} vs targets {}",
            targets.shape.dims()[0]
        )));
    }
    if n == 0 || v == 0 {
        return Err(FireError::InvalidArgument(
            "cross_entropy requires non-empty logits [N, V]".into(),
        ));
    }
    Ok((n, v))
}

/// Chunked online log-sum-exp for one logit row (`O(1)` extra memory).
fn row_online_lse(
    logits: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    row: usize,
    v: usize,
) -> FireResult<(f64, f64)> {
    let mut running_max = f64::NEG_INFINITY;
    let mut running_sum = 0.0f64;
    let row_base = row * v;

    for start in (0..v).step_by(CE_CHUNK_SIZE) {
        let end = (start + CE_CHUNK_SIZE).min(v);
        let mut chunk_max = f64::NEG_INFINITY;
        for c in start..end {
            let val = read_view_f64(logits, bytes, f32_slice, row_base + c)?;
            if val > chunk_max {
                chunk_max = val;
            }
        }
        let new_max = running_max.max(chunk_max);
        if running_max.is_finite() {
            running_sum *= (running_max - new_max).exp();
        }
        for c in start..end {
            let val = read_view_f64(logits, bytes, f32_slice, row_base + c)?;
            running_sum += (val - new_max).exp();
        }
        running_max = new_max;
    }
    Ok((running_max, running_sum))
}

/// Computes mean cross-entropy loss via chunked online softmax without materializing `[N, V]` probabilities.
pub(crate) fn run_cross_entropy(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
) -> FireResult<f32> {
    let (n, v) = validate_cross_entropy(&logits, &targets)?;
    let l_buf = require_cpu_buf(&logits)?;
    let t_buf = require_cpu_buf(&targets)?;
    let l_f32 = try_as_f32_slice(l_buf, logits.dtype);

    let mut total_loss = 0.0f64;
    for r in 0..n {
        let t_pos = targets
            .strides
            .offset_for_flat(targets.shape, targets.offset, r);
        let target = read_i32_at(t_buf.as_slice(), t_pos)?;
        if target < 0 || (target as usize) >= v {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy target {target} out of bounds for vocab size {v}"
            )));
        }
        let (max_v, sum_exp) = row_online_lse(&logits, l_buf.as_slice(), l_f32, r, v)?;
        let target_logit =
            read_view_f64(&logits, l_buf.as_slice(), l_f32, r * v + target as usize)?;
        total_loss += (max_v + sum_exp.ln()) - target_logit;
    }
    Ok((total_loss / n as f64) as f32)
}

/// Computes exact gradient `dLoss/dLogits` for mean cross-entropy using chunked online softmax.
pub(crate) fn run_cross_entropy_backward(
    pool: &Arc<CpuSlabPool>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<PooledCpuBuffer> {
    let (n, v) = validate_cross_entropy(&logits, &targets)?;
    let l_buf = require_cpu_buf(&logits)?;
    let t_buf = require_cpu_buf(&targets)?;
    let l_f32 = try_as_f32_slice(l_buf, logits.dtype);

    let mut out = pool.alloc_zeroed(n * v * logits.dtype.byte_size())?;
    let scale = (grad_loss as f64) / (n as f64);

    for r in 0..n {
        let t_pos = targets
            .strides
            .offset_for_flat(targets.shape, targets.offset, r);
        let target = read_i32_at(t_buf.as_slice(), t_pos)?;
        if target < 0 || (target as usize) >= v {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_backward target {target} out of bounds for vocab size {v}"
            )));
        }
        let target_u = target as usize;
        let (max_v, sum_exp) = row_online_lse(&logits, l_buf.as_slice(), l_f32, r, v)?;
        let row_base = r * v;
        for c in 0..v {
            let z = read_view_f64(&logits, l_buf.as_slice(), l_f32, row_base + c)?;
            let p = (z - max_v).exp() / sum_exp;
            let g = if c == target_u {
                (p - 1.0) * scale
            } else {
                p * scale
            };
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[row_base + c] = g as f32;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, row_base + c, g)?;
            }
        }
    }
    Ok(out)
}

/// Validates and computes `RMSNorm(x, weight, eps)` with optional learnable `weight`
/// (parameterless RMSNorm when `weight` is `None`).
pub(crate) fn run_rms_norm_opt(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<PooledCpuBuffer> {
    if let Some(w) = weight {
        return run_rms_norm(pool, x, w, eps);
    }
    ensure_float_dtype(x.dtype, "rms_norm_opt")?;
    let Some(&d) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "RMSNorm requires input rank >= 1".into(),
        ));
    };

    let x_buf = require_cpu_buf(&x)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 || d == 0 {
        return Ok(out);
    }

    let rows = numel / d;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let mut row_vals = vec![0.0f64; d];

    for r in 0..rows {
        let base = r * d;
        let mut sum_sq = 0.0f64;
        for (j, rv) in row_vals.iter_mut().enumerate() {
            let v = read_view_f64(&x, x_buf.as_slice(), x_f32, base + j)?;
            *rv = v;
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / d as f64 + f64::from(eps)).sqrt();
        for (j, &rv) in row_vals.iter().enumerate() {
            let val = rv * inv_rms;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[base + j] = val as f32;
            } else {
                write_f64_at(out.as_mut_slice(), x.dtype, base + j, val)?;
            }
        }
    }
    Ok(out)
}

/// Validates `RMSNorm` backward inputs and returns the last dimension `d`.
pub(crate) fn validate_rms_norm_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    weight: Option<&TensorView<'_>>,
) -> FireResult<usize> {
    ensure_float_dtype(x.dtype, "rms_norm_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "rms_norm_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "rms_norm_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    let Some(&d) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "rms_norm_backward requires input rank >= 1".into(),
        ));
    };
    if let Some(w) = weight {
        if w.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "rms_norm_backward weight dtype mismatch: {} vs {}",
                w.dtype, x.dtype
            )));
        }
        if w.shape.dims() != [d] {
            return Err(FireError::ShapeMismatch(format!(
                "rms_norm_backward weight shape {} must match last dim [{d}]",
                w.shape
            )));
        }
    }
    Ok(d)
}

/// Fused analytical `RMSNorm` backward returning `(grad_x, Option<grad_weight>)`.
///
/// For each row: `dy_w = go * w`, `c = mean(dy_w * x) * inv_rms^2`,
/// `dx = inv_rms * (dy_w - x * c)`, `dw = sum_rows(go * x * inv_rms)`.
pub(crate) fn run_rms_norm_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<(PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let d = validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = weight.as_ref().map(require_cpu_buf).transpose()?;

    let numel = x.shape.numel();
    let mut grad_x = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 || d == 0 {
        let grad_w = match weight {
            Some(_) => Some(pool.alloc_zeroed(d * x.dtype.byte_size())?),
            None => None,
        };
        return Ok((grad_x, grad_w));
    }

    let rows = numel / d;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = w_buf.and_then(|wb| try_as_f32_slice(wb, x.dtype));

    let weights: Option<Vec<f64>> = match (weight.as_ref(), w_buf) {
        (Some(wv), Some(wb)) => {
            let mut vals = Vec::with_capacity(d);
            for j in 0..d {
                vals.push(read_view_f64(wv, wb.as_slice(), w_f32, j)?);
            }
            Some(vals)
        }
        _ => None,
    };

    let mut dw_acc = weights.as_ref().map(|_| vec![0.0f64; d]);
    let mut x_row = vec![0.0f64; d];
    let mut go_row = vec![0.0f64; d];
    let inv_d = 1.0 / d as f64;

    for r in 0..rows {
        let base = r * d;
        let mut sum_sq = 0.0f64;
        for j in 0..d {
            let xv = read_view_f64(&x, x_buf.as_slice(), x_f32, base + j)?;
            let gv = read_view_f64(&grad_out, go_buf.as_slice(), go_f32, base + j)?;
            x_row[j] = xv;
            go_row[j] = gv;
            sum_sq += xv * xv;
        }
        let inv_rms = 1.0 / (sum_sq * inv_d + f64::from(eps)).sqrt();
        let inv_rms2 = inv_rms * inv_rms;

        let mut dot_dyw_x = 0.0f64;
        for j in 0..d {
            let wv = weights.as_ref().map_or(1.0, |w| w[j]);
            dot_dyw_x += go_row[j] * wv * x_row[j];
            if let Some(dw) = dw_acc.as_mut() {
                dw[j] += go_row[j] * x_row[j] * inv_rms;
            }
        }
        let c = dot_dyw_x * inv_d * inv_rms2;

        for j in 0..d {
            let wv = weights.as_ref().map_or(1.0, |w| w[j]);
            let dy_w = go_row[j] * wv;
            let dx = inv_rms * (dy_w - x_row[j] * c);
            if x.dtype == DType::F32 {
                grad_x.as_f32_mut_slice()[base + j] = dx as f32;
            } else {
                write_f64_at(grad_x.as_mut_slice(), x.dtype, base + j, dx)?;
            }
        }
    }

    let grad_w = match dw_acc {
        Some(vals) => Some(f64_vec_to_cpu_buf(pool, x.dtype, &vals)?),
        None => None,
    };
    Ok((grad_x, grad_w))
}

/// Validates `LayerNorm` backward inputs and returns the last dimension `d`.
pub(crate) fn validate_layer_norm_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    weight: &TensorView<'_>,
) -> FireResult<usize> {
    ensure_float_dtype(x.dtype, "layer_norm_backward")?;
    if grad_out.dtype != x.dtype || weight.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "layer_norm_backward dtype mismatch: grad_out={}, x={}, weight={}",
            grad_out.dtype, x.dtype, weight.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "layer_norm_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    let Some(&d) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "layer_norm_backward requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [d] {
        return Err(FireError::ShapeMismatch(format!(
            "layer_norm_backward weight shape {} must match last dim [{d}]",
            weight.shape
        )));
    }
    Ok(d)
}

/// Fused analytical `LayerNorm` backward in `f64` returning `(grad_x, grad_weight, grad_bias)`.
pub(crate) fn run_layer_norm_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)> {
    let d = validate_layer_norm_backward(&grad_out, &x, &weight)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&weight)?;

    let numel = x.shape.numel();
    let mut grad_x = pool.alloc_zeroed(numel * x.dtype.byte_size())?;
    if numel == 0 || d == 0 {
        let grad_w = pool.alloc_zeroed(d * x.dtype.byte_size())?;
        let grad_b = pool.alloc_zeroed(d * x.dtype.byte_size())?;
        return Ok((grad_x, grad_w, grad_b));
    }

    let rows = numel / d;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);

    let mut weights = Vec::with_capacity(d);
    for j in 0..d {
        weights.push(read_view_f64(&weight, w_buf.as_slice(), w_f32, j)?);
    }

    let mut dw_acc = vec![0.0f64; d];
    let mut db_acc = vec![0.0f64; d];
    let mut x_row = vec![0.0f64; d];
    let mut go_row = vec![0.0f64; d];
    let mut xhat_row = vec![0.0f64; d];
    let inv_d = 1.0 / d as f64;

    for r in 0..rows {
        let base = r * d;
        let mut sum = 0.0f64;
        for j in 0..d {
            let xv = read_view_f64(&x, x_buf.as_slice(), x_f32, base + j)?;
            let gv = read_view_f64(&grad_out, go_buf.as_slice(), go_f32, base + j)?;
            x_row[j] = xv;
            go_row[j] = gv;
            sum += xv;
        }
        let mean = sum * inv_d;
        let mut var_sum = 0.0f64;
        for &xv in &x_row {
            let diff = xv - mean;
            var_sum += diff * diff;
        }
        let inv_std = 1.0 / (var_sum * inv_d + f64::from(eps)).sqrt();

        let mut sum_dyw = 0.0f64;
        let mut sum_dyw_xhat = 0.0f64;
        for j in 0..d {
            let xhat = (x_row[j] - mean) * inv_std;
            xhat_row[j] = xhat;
            let gv = go_row[j];
            db_acc[j] += gv;
            dw_acc[j] += gv * xhat;
            let dy_w = gv * weights[j];
            sum_dyw += dy_w;
            sum_dyw_xhat += dy_w * xhat;
        }
        let mean_dyw = sum_dyw * inv_d;
        let mean_dyw_xhat = sum_dyw_xhat * inv_d;

        for j in 0..d {
            let dy_w = go_row[j] * weights[j];
            let dx = inv_std * (dy_w - mean_dyw - xhat_row[j] * mean_dyw_xhat);
            if x.dtype == DType::F32 {
                grad_x.as_f32_mut_slice()[base + j] = dx as f32;
            } else {
                write_f64_at(grad_x.as_mut_slice(), x.dtype, base + j, dx)?;
            }
        }
    }

    let grad_w = f64_vec_to_cpu_buf(pool, x.dtype, &dw_acc)?;
    let grad_b = f64_vec_to_cpu_buf(pool, x.dtype, &db_acc)?;
    Ok((grad_x, grad_w, grad_b))
}

/// Validates extended cross-entropy shapes, dtypes (`I32` or `I64` targets), and `label_smoothing`.
pub(crate) fn validate_cross_entropy_ext(
    logits: &TensorView<'_>,
    targets: &TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(usize, usize)> {
    ensure_float_dtype(logits.dtype, "cross_entropy_ext")?;
    if !matches!(targets.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "cross_entropy_ext targets must be I32 or I64, got {}",
            targets.dtype
        )));
    }
    if opts.label_smoothing.is_nan() || opts.label_smoothing < 0.0 || opts.label_smoothing > 1.0 {
        return Err(FireError::InvalidArgument(format!(
            "label_smoothing must be in [0.0, 1.0], got {}",
            opts.label_smoothing
        )));
    }
    if logits.shape.rank() != 2 || targets.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "cross_entropy_ext expects logits [N, V] and targets [N], got {} and {}",
            logits.shape, targets.shape
        )));
    }
    let n = logits.shape.dims()[0];
    let v = logits.shape.dims()[1];
    if targets.shape.dims()[0] != n {
        return Err(FireError::ShapeMismatch(format!(
            "cross_entropy_ext batch size mismatch: logits {n} vs targets {}",
            targets.shape.dims()[0]
        )));
    }
    if v == 0 {
        return Err(FireError::InvalidArgument(
            "cross_entropy_ext requires non-empty class dimension V > 0".into(),
        ));
    }
    Ok((n, v))
}

/// Computes extended cross-entropy matching `torch.nn.functional.cross_entropy` with
/// `ignore_index`, `label_smoothing`, and `ReductionMode::{None, Mean, Sum}`.
pub(crate) fn run_cross_entropy_ext(
    pool: &Arc<CpuSlabPool>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (n, v) = validate_cross_entropy_ext(&logits, &targets, opts)?;
    let l_buf = require_cpu_buf(&logits)?;
    let t_buf = require_cpu_buf(&targets)?;

    let out_shape = match opts.reduction {
        ReductionMode::None => Shape::new(&[n]),
        ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
    };
    let mut out = pool.alloc_zeroed(out_shape.numel() * logits.dtype.byte_size())?;
    if n == 0 {
        if matches!(opts.reduction, ReductionMode::Mean) {
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[0] = f32::NAN;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, 0, f64::NAN)?;
            }
        }
        return Ok((out_shape, out));
    }

    let l_f32 = try_as_f32_slice(l_buf, logits.dtype);
    let eps = f64::from(opts.label_smoothing);
    let mut total_loss = 0.0f64;
    let mut valid_count = 0usize;

    for r in 0..n {
        let t_pos = targets
            .strides
            .offset_for_flat(targets.shape, targets.offset, r);
        let target = read_index_i64(t_buf.as_slice(), targets.dtype, t_pos)?;
        let row_loss = if target == opts.ignore_index {
            0.0f64
        } else {
            if target < 0 || (target as usize) >= v {
                return Err(FireError::OutOfBounds(format!(
                    "cross_entropy_ext target {target} out of bounds for vocab size {v}"
                )));
            }
            valid_count += 1;
            let (max_v, sum_exp) = row_online_lse(&logits, l_buf.as_slice(), l_f32, r, v)?;
            let lse = max_v + sum_exp.ln();
            let row_base = r * v;
            let nll_part = if eps < 1.0 {
                let target_logit =
                    read_view_f64(&logits, l_buf.as_slice(), l_f32, row_base + target as usize)?;
                (1.0 - eps) * (lse - target_logit)
            } else {
                0.0
            };
            let smooth_part = if eps > 0.0 {
                let mut sum_neg_log_p = 0.0f64;
                for c in 0..v {
                    let z = read_view_f64(&logits, l_buf.as_slice(), l_f32, row_base + c)?;
                    sum_neg_log_p += lse - z;
                }
                (eps / v as f64) * sum_neg_log_p
            } else {
                0.0
            };
            nll_part + smooth_part
        };

        if matches!(opts.reduction, ReductionMode::None) {
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[r] = row_loss as f32;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, r, row_loss)?;
            }
        } else {
            total_loss += row_loss;
        }
    }

    match opts.reduction {
        ReductionMode::None => {}
        ReductionMode::Sum => {
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[0] = total_loss as f32;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, 0, total_loss)?;
            }
        }
        ReductionMode::Mean => {
            let mean_loss = if valid_count == 0 {
                f64::NAN
            } else {
                total_loss / valid_count as f64
            };
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[0] = mean_loss as f32;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, 0, mean_loss)?;
            }
        }
    }

    Ok((out_shape, out))
}

/// Counts elements in `I32`/`I64` `targets` that are not equal to `ignore_index` on CPU.
pub(crate) fn run_count_valid_targets(
    targets: TensorView<'_>,
    ignore_index: i64,
) -> FireResult<usize> {
    if !matches!(targets.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "count_valid_targets targets must be I32 or I64, got {}",
            targets.dtype
        )));
    }
    let t_buf = require_cpu_buf(&targets)?;
    let n = targets.shape.numel();
    let is_contig = targets.is_contiguous();
    let mut count = 0usize;
    for flat in 0..n {
        let pos = if is_contig {
            targets.offset + flat
        } else {
            targets
                .strides
                .offset_for_flat(targets.shape, targets.offset, flat)
        };
        let t = read_index_i64(t_buf.as_slice(), targets.dtype, pos)?;
        if t != ignore_index {
            count += 1;
        }
    }
    Ok(count)
}

/// Validates extended cross-entropy backward inputs (unifying `grad_out` shape/dtype checks across backends).
pub(crate) fn validate_cross_entropy_ext_backward(
    grad_out: &TensorView<'_>,
    logits: &TensorView<'_>,
    targets: &TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(usize, usize)> {
    let (n, v) = validate_cross_entropy_ext(logits, targets, opts)?;
    if grad_out.dtype != logits.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cross_entropy_ext_backward grad_out dtype mismatch: expected {}, got {}",
            logits.dtype, grad_out.dtype
        )));
    }
    match opts.reduction {
        ReductionMode::None => {
            if grad_out.shape.dims() != [n] {
                return Err(FireError::ShapeMismatch(format!(
                    "cross_entropy_ext_backward with reduction=none expects grad_out [{n}], got {}",
                    grad_out.shape
                )));
            }
        }
        ReductionMode::Mean | ReductionMode::Sum => {
            if grad_out.shape.rank() > 1 || grad_out.shape.numel() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "cross_entropy_ext_backward expects scalar grad_out, got {}",
                    grad_out.shape
                )));
            }
        }
    }
    Ok((n, v))
}

/// Computes exact analytical gradient `dLoss/dLogits` for extended cross-entropy.
#[allow(dead_code)]
pub(crate) fn run_cross_entropy_ext_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<PooledCpuBuffer> {
    run_cross_entropy_ext_backward_scaled(pool, grad_out, logits, targets, opts, 1.0)
}

/// Computes exact analytical gradient `dLoss/dLogits` for extended cross-entropy with an extra
/// `ext_scale` multiplier applied in `f64` op-math (preventing `F16` underflow in chunked CE).
pub(crate) fn run_cross_entropy_ext_backward_scaled(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
    ext_scale: f64,
) -> FireResult<PooledCpuBuffer> {
    let (n, v) = validate_cross_entropy_ext_backward(&grad_out, &logits, &targets, opts)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let l_buf = require_cpu_buf(&logits)?;
    let t_buf = require_cpu_buf(&targets)?;

    let mut out = pool.alloc_zeroed(n * v * logits.dtype.byte_size())?;
    if n == 0 {
        return Ok(out);
    }

    let mut resolved_targets = Vec::with_capacity(n);
    let mut valid_count = 0usize;
    for r in 0..n {
        let t_pos = targets
            .strides
            .offset_for_flat(targets.shape, targets.offset, r);
        let target = read_index_i64(t_buf.as_slice(), targets.dtype, t_pos)?;
        if target == opts.ignore_index {
            resolved_targets.push(None);
        } else {
            if target < 0 || (target as usize) >= v {
                return Err(FireError::OutOfBounds(format!(
                    "cross_entropy_ext_backward target {target} out of bounds for vocab size {v}"
                )));
            }
            valid_count += 1;
            resolved_targets.push(Some(target as usize));
        }
    }

    if valid_count == 0 {
        return Ok(out);
    }

    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let l_f32 = try_as_f32_slice(l_buf, logits.dtype);

    let go_scalar = match opts.reduction {
        ReductionMode::None => 0.0f64,
        ReductionMode::Mean | ReductionMode::Sum => {
            read_view_f64(&grad_out, go_buf.as_slice(), go_f32, 0)?
        }
    };

    let eps = f64::from(opts.label_smoothing);
    let smooth_weight = eps / v as f64;
    let target_weight = 1.0 - eps;

    for (r, &maybe_target) in resolved_targets.iter().enumerate() {
        let Some(target_u) = maybe_target else {
            continue;
        };
        let scale = match opts.reduction {
            ReductionMode::None => {
                read_view_f64(&grad_out, go_buf.as_slice(), go_f32, r)? * ext_scale
            }
            ReductionMode::Sum => go_scalar * ext_scale,
            ReductionMode::Mean => (go_scalar / valid_count as f64) * ext_scale,
        };
        let (max_v, sum_exp) = row_online_lse(&logits, l_buf.as_slice(), l_f32, r, v)?;
        let row_base = r * v;
        for c in 0..v {
            let z = read_view_f64(&logits, l_buf.as_slice(), l_f32, row_base + c)?;
            let p = (z - max_v).exp() / sum_exp;
            let target_dist = if c == target_u {
                smooth_weight + target_weight
            } else {
                smooth_weight
            };
            let g = scale * (p - target_dist);
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[row_base + c] = g as f32;
            } else {
                write_f64_at(out.as_mut_slice(), logits.dtype, row_base + c, g)?;
            }
        }
    }

    Ok(out)
}
