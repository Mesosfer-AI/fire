//! Fused CPU Transformer primitives: RMSNorm, LayerNorm, CrossEntropy, Flash-style SDPA, Embedding, Int8Linear.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, read_float_at, read_i32_at, require_cpu_buf, write_float_at};
use crate::TensorView;

const CE_CHUNK_SIZE: usize = 256;
const SDPA_BLOCK_KV: usize = 16;

/// Helper to read a floating-point element at logical flat index from any strided CPU view.
#[inline]
fn read_view_float(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f32> {
    let idx = if view.is_contiguous() {
        view.offset + flat
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    };
    if let Some(s) = f32_slice {
        s.get(idx).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!("Index {idx} out of bounds for length {}", s.len()))
        })
    } else {
        read_float_at(bytes, view.dtype, idx)
    }
}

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
    let x_f32 = (x.dtype == DType::F32).then(|| x_buf.as_f32_slice());
    let w_f32 = (weight.dtype == DType::F32).then(|| w_buf.as_f32_slice());

    let mut weights = Vec::with_capacity(d);
    for j in 0..d {
        weights.push(read_view_float(&weight, w_buf.as_slice(), w_f32, j)? as f64);
    }

    let mut row_vals = vec![0.0f64; d];
    for r in 0..rows {
        let base = r * d;
        let mut sum_sq = 0.0f64;
        for (j, rv) in row_vals.iter_mut().enumerate() {
            let v = read_view_float(&x, x_buf.as_slice(), x_f32, base + j)? as f64;
            *rv = v;
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / d as f64 + eps as f64).sqrt();
        for (j, (&rv, &wv)) in row_vals.iter().zip(&weights).enumerate() {
            let val = (rv * inv_rms * wv) as f32;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[base + j] = val;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, base + j, val)?;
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
    let x_f32 = (x.dtype == DType::F32).then(|| x_buf.as_f32_slice());
    let w_f32 = (weight.dtype == DType::F32).then(|| w_buf.as_f32_slice());
    let b_f32 = (bias.dtype == DType::F32).then(|| b_buf.as_f32_slice());

    let mut weights = Vec::with_capacity(d);
    let mut biases = Vec::with_capacity(d);
    for j in 0..d {
        weights.push(read_view_float(&weight, w_buf.as_slice(), w_f32, j)? as f64);
        biases.push(read_view_float(&bias, b_buf.as_slice(), b_f32, j)? as f64);
    }

    let mut row_vals = vec![0.0f64; d];
    for r in 0..rows {
        let base = r * d;
        let mut sum = 0.0f64;
        for (j, rv) in row_vals.iter_mut().enumerate() {
            let v = read_view_float(&x, x_buf.as_slice(), x_f32, base + j)? as f64;
            *rv = v;
            sum += v;
        }
        let mean = sum / d as f64;
        let mut var_sum = 0.0f64;
        for &rv in &row_vals {
            let diff = rv - mean;
            var_sum += diff * diff;
        }
        let inv_std = 1.0 / (var_sum / d as f64 + eps as f64).sqrt();
        for (j, ((&rv, &wv), &bv)) in row_vals.iter().zip(&weights).zip(&biases).enumerate() {
            let norm = (rv - mean) * inv_std;
            let val = (norm * wv + bv) as f32;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[base + j] = val;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, base + j, val)?;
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
            let val = read_view_float(logits, bytes, f32_slice, row_base + c)? as f64;
            if val > chunk_max {
                chunk_max = val;
            }
        }
        let new_max = running_max.max(chunk_max);
        if running_max.is_finite() {
            running_sum *= (running_max - new_max).exp();
        }
        for c in start..end {
            let val = read_view_float(logits, bytes, f32_slice, row_base + c)? as f64;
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
    let l_f32 = (logits.dtype == DType::F32).then(|| l_buf.as_f32_slice());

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
            read_view_float(&logits, l_buf.as_slice(), l_f32, r * v + target as usize)? as f64;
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
    let l_f32 = (logits.dtype == DType::F32).then(|| l_buf.as_f32_slice());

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
            let z = read_view_float(&logits, l_buf.as_slice(), l_f32, row_base + c)? as f64;
            let p = (z - max_v).exp() / sum_exp;
            let g = if c == target_u {
                (p - 1.0) * scale
            } else {
                p * scale
            } as f32;
            if logits.dtype == DType::F32 {
                out.as_f32_mut_slice()[row_base + c] = g;
            } else {
                write_float_at(out.as_mut_slice(), logits.dtype, row_base + c, g)?;
            }
        }
    }
    Ok(out)
}

/// Validates 4D SDPA shapes and returns `(batch, heads, t_q, t_k, d, d_v)`.
pub(crate) fn validate_sdpa(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
) -> FireResult<(usize, usize, usize, usize, usize, usize)> {
    if q.dtype != k.dtype || q.dtype != v.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "SDPA dtype mismatch: {}, {}, {}",
            q.dtype, k.dtype, v.dtype
        )));
    }
    ensure_float_dtype(q.dtype, "sdpa")?;
    if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA requires 4D [B, H, T, D] tensors, got {}, {}, {}",
            q.shape, k.shape, v.shape
        )));
    }
    let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
    if qd[0] != kd[0]
        || qd[0] != vd[0]
        || qd[1] != kd[1]
        || qd[1] != vd[1]
        || qd[3] != kd[3]
        || kd[2] != vd[2]
    {
        return Err(FireError::ShapeMismatch(format!(
            "Incompatible SDPA shapes: q={}, k={}, v={}",
            q.shape, k.shape, v.shape
        )));
    }
    if qd[3] == 0 {
        return Err(FireError::InvalidArgument(
            "SDPA head dimension D cannot be 0".into(),
        ));
    }
    Ok((qd[0], qd[1], qd[2], kd[2], qd[3], vd[3]))
}

/// Block-tiled Flash-style scaled dot-product attention with online softmax (never materializes `[B, H, Q, K]`).
pub(crate) fn run_sdpa(
    pool: &Arc<CpuSlabPool>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<PooledCpuBuffer> {
    let (batch, heads, t_q, t_k, d, d_v) = validate_sdpa(&q, &k, &v)?;
    let q_buf = require_cpu_buf(&q)?;
    let k_buf = require_cpu_buf(&k)?;
    let v_buf = require_cpu_buf(&v)?;

    let out_numel = batch * heads * t_q * d_v;
    let mut out = pool.alloc_zeroed(out_numel * q.dtype.byte_size())?;
    if out_numel == 0 {
        return Ok(out);
    }

    let qs = q.strides.as_slice();
    let ks = k.strides.as_slice();
    let vs = v.strides.as_slice();
    let q_f32 = (q.dtype == DType::F32).then(|| q_buf.as_f32_slice());
    let k_f32 = (k.dtype == DType::F32).then(|| k_buf.as_f32_slice());
    let v_f32 = (v.dtype == DType::F32).then(|| v_buf.as_f32_slice());
    let scale = 1.0 / (d as f64).sqrt();

    let mut q_row = vec![0.0f64; d];
    let mut acc = vec![0.0f64; d_v];
    let mut block_scores = [0.0f64; SDPA_BLOCK_KV];

    for b in 0..batch {
        for h in 0..heads {
            let q_bh = q.offset + b * qs[0] + h * qs[1];
            let k_bh = k.offset + b * ks[0] + h * ks[1];
            let v_bh = v.offset + b * vs[0] + h * vs[1];
            let out_bh = (b * heads + h) * t_q * d_v;

            for qi in 0..t_q {
                let q_base = q_bh + qi * qs[2];
                for (dim_idx, qv) in q_row.iter_mut().enumerate() {
                    let pos = q_base + dim_idx * qs[3];
                    *qv = read_indexed_float(q_f32, q_buf.as_slice(), q.dtype, pos)? as f64;
                }

                let mut m_i = f64::NEG_INFINITY;
                let mut l_i = 0.0f64;
                acc.fill(0.0);

                for k_start in (0..t_k).step_by(SDPA_BLOCK_KV) {
                    if is_causal && k_start > qi {
                        break;
                    }
                    let block_len = (t_k - k_start).min(SDPA_BLOCK_KV);
                    let mut block_max = f64::NEG_INFINITY;

                    for (local_k, score_slot) in block_scores.iter_mut().take(block_len).enumerate()
                    {
                        let kj = k_start + local_k;
                        if is_causal && kj > qi {
                            *score_slot = f64::NEG_INFINITY;
                            continue;
                        }
                        let k_base = k_bh + kj * ks[2];
                        let mut dot = 0.0f64;
                        for (dim_idx, &qv) in q_row.iter().enumerate() {
                            let kv = read_indexed_float(
                                k_f32,
                                k_buf.as_slice(),
                                k.dtype,
                                k_base + dim_idx * ks[3],
                            )? as f64;
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s > block_max {
                            block_max = s;
                        }
                    }

                    if !block_max.is_finite() {
                        continue;
                    }

                    let new_m = m_i.max(block_max);
                    let alpha = if m_i.is_finite() {
                        (m_i - new_m).exp()
                    } else {
                        0.0
                    };
                    l_i *= alpha;
                    for a in &mut acc {
                        *a *= alpha;
                    }

                    for (local_k, &score) in block_scores.iter().take(block_len).enumerate() {
                        if !score.is_finite() {
                            continue;
                        }
                        let weight = (score - new_m).exp();
                        l_i += weight;
                        let v_base = v_bh + (k_start + local_k) * vs[2];
                        for (dv, acc_slot) in acc.iter_mut().enumerate() {
                            let vv = read_indexed_float(
                                v_f32,
                                v_buf.as_slice(),
                                v.dtype,
                                v_base + dv * vs[3],
                            )? as f64;
                            *acc_slot += weight * vv;
                        }
                    }
                    m_i = new_m;
                }

                let out_base = out_bh + qi * d_v;
                for (dv, &a_val) in acc.iter().enumerate() {
                    let val = if l_i > 0.0 { (a_val / l_i) as f32 } else { 0.0 };
                    if q.dtype == DType::F32 {
                        out.as_f32_mut_slice()[out_base + dv] = val;
                    } else {
                        write_float_at(out.as_mut_slice(), q.dtype, out_base + dv, val)?;
                    }
                }
            }
        }
    }

    Ok(out)
}

#[inline]
fn read_indexed_float(
    f32_slice: Option<&[f32]>,
    bytes: &[u8],
    dtype: DType,
    idx: usize,
) -> FireResult<f32> {
    if let Some(s) = f32_slice {
        s.get(idx).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "SDPA index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_float_at(bytes, dtype, idx)
    }
}

/// Validates embedding shapes/dtypes and returns `(vocab, dim, out_shape)`.
pub(crate) fn validate_embedding(
    weight: &TensorView<'_>,
    indices: &TensorView<'_>,
) -> FireResult<(usize, usize, Shape)> {
    ensure_float_dtype(weight.dtype, "embedding")?;
    if indices.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "embedding indices must be I32, got {}",
            indices.dtype
        )));
    }
    if weight.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "embedding weight must be 2D [V, D], got {}",
            weight.shape
        )));
    }
    let vocab = weight.shape.dims()[0];
    let dim = weight.shape.dims()[1];
    let mut out_dims = indices.shape.dims().to_vec();
    out_dims.push(dim);
    Ok((vocab, dim, Shape::from(out_dims)))
}

/// Embedding table lookup with `DType::I32` indices and strict bounds checking.
pub(crate) fn run_embedding(
    pool: &Arc<CpuSlabPool>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;
    let w_buf = require_cpu_buf(&weight)?;
    let idx_buf = require_cpu_buf(&indices)?;

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * weight.dtype.byte_size())?;
    let n_indices = indices.shape.numel();
    if n_indices == 0 || dim == 0 {
        return Ok((out_shape, out));
    }

    let ws = weight.strides.as_slice();
    let w_f32 = (weight.dtype == DType::F32).then(|| w_buf.as_f32_slice());

    for flat in 0..n_indices {
        let i_pos = indices
            .strides
            .offset_for_flat(indices.shape, indices.offset, flat);
        let raw_idx = read_i32_at(idx_buf.as_slice(), i_pos)?;
        if raw_idx < 0 || (raw_idx as usize) >= vocab {
            return Err(FireError::OutOfBounds(format!(
                "Embedding index {raw_idx} out of bounds for vocab size {vocab}"
            )));
        }
        let row = raw_idx as usize;
        let out_base = flat * dim;
        for j in 0..dim {
            let w_pos = weight.offset + row * ws[0] + j * ws[1];
            let val = read_indexed_float(w_f32, w_buf.as_slice(), weight.dtype, w_pos)?;
            if weight.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_base + j] = val;
            } else {
                write_float_at(out.as_mut_slice(), weight.dtype, out_base + j, val)?;
            }
        }
    }

    Ok((out_shape, out))
}

/// Validates weight-only Int8 linear inputs and returns `(m, n, k, out_shape)`.
pub(crate) fn validate_int8_linear(
    x: &TensorView<'_>,
    w_q: &TensorView<'_>,
    scales: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
) -> FireResult<(usize, usize, usize, Shape)> {
    ensure_float_dtype(x.dtype, "int8_linear")?;
    if w_q.dtype != DType::I8 {
        return Err(FireError::DTypeMismatch(format!(
            "int8_linear weight w_q must be I8, got {}",
            w_q.dtype
        )));
    }
    if scales.dtype != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "int8_linear scales must be F32, got {}",
            scales.dtype
        )));
    }
    if let Some(b) = bias {
        if b.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "int8_linear bias must be F32, got {}",
                b.dtype
            )));
        }
    }
    if x.shape.rank() == 0 || w_q.shape.rank() != 2 || scales.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "int8_linear expects x [..., K], w_q [N, K], scales [N]; got {}, {}, {}",
            x.shape, w_q.shape, scales.shape
        )));
    }
    let k = *x.shape.dims().last().unwrap_or(&0);
    let n = w_q.shape.dims()[0];
    if w_q.shape.dims()[1] != k || scales.shape.dims()[0] != n {
        return Err(FireError::ShapeMismatch(format!(
            "int8_linear shape mismatch: x={}, w_q={}, scales={}",
            x.shape, w_q.shape, scales.shape
        )));
    }
    if let Some(b) = bias {
        if b.shape.dims() != [n] {
            return Err(FireError::ShapeMismatch(format!(
                "int8_linear bias shape {} must match [{n}]",
                b.shape
            )));
        }
    }
    let m: usize = x.shape.dims()[..x.shape.rank() - 1].iter().product();
    let mut out_dims = x.shape.dims()[..x.shape.rank() - 1].to_vec();
    out_dims.push(n);
    Ok((m, n, k, Shape::from(out_dims)))
}

/// Weight-only symmetric per-channel Int8 linear: `x [..., K] * (w_q [N, K] * scales [N]) + bias`.
pub(crate) fn run_int8_linear(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (m, n, k, out_shape) = validate_int8_linear(&x, &w_q, &scales, bias.as_ref())?;
    let x_buf = require_cpu_buf(&x)?;
    let w_buf = require_cpu_buf(&w_q)?;
    let s_buf = require_cpu_buf(&scales)?;
    let b_buf = bias.as_ref().map(require_cpu_buf).transpose()?;

    let out_numel = out_shape.numel();
    let mut out = pool.alloc_zeroed(out_numel * x.dtype.byte_size())?;
    if m == 0 || n == 0 {
        return Ok((out_shape, out));
    }

    let x_f32 = (x.dtype == DType::F32).then(|| x_buf.as_f32_slice());
    let w_i8 = w_buf.as_i8_slice();
    let s_f32 = s_buf.as_f32_slice();
    let b_f32 = b_buf.map(PooledCpuBuffer::as_f32_slice);
    let ws = w_q.strides.as_slice();

    for row in 0..m {
        let x_row_base = row * k;
        for col in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                let xv = read_view_float(&x, x_buf.as_slice(), x_f32, x_row_base + p)?;
                let w_pos = w_q.offset + col * ws[0] + p * ws[1];
                let wv = *w_i8.get(w_pos).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "int8_linear weight index {w_pos} out of bounds"
                    ))
                })?;
                acc += xv * (wv as f32);
            }
            let s_pos = scales
                .strides
                .offset_for_flat(scales.shape, scales.offset, col);
            let scale = *s_f32.get(s_pos).ok_or_else(|| {
                FireError::OutOfBounds(format!("int8_linear scale index {s_pos} out of bounds"))
            })?;
            let mut val = acc * scale;
            if let (Some(bv), Some(bs)) = (bias.as_ref(), b_f32) {
                let b_pos = bv.strides.offset_for_flat(bv.shape, bv.offset, col);
                val += *bs.get(b_pos).ok_or_else(|| {
                    FireError::OutOfBounds(format!("int8_linear bias index {b_pos} out of bounds"))
                })?;
            }
            let out_idx = row * n + col;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_idx] = val;
            } else {
                write_float_at(out.as_mut_slice(), x.dtype, out_idx, val)?;
            }
        }
    }

    Ok((out_shape, out))
}
