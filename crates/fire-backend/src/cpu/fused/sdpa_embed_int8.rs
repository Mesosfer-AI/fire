//! Fused CPU tiled Flash-style SDPA, embedding lookup/backward, and weight-only Int8 linear kernels.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, read_f64_at, require_cpu_buf, try_as_f32_slice, write_f64_at,
};
use crate::{SdpaOpts, TensorView};

use super::{f64_vec_to_cpu_buf, read_index_i64, read_view_f64};

const SDPA_BLOCK_KV: usize = 16;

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
///
/// Routed directly through [`run_sdpa_ext`] so NaN propagation and `-inf` online-softmax guards apply uniformly.
pub(crate) fn run_sdpa(
    pool: &Arc<CpuSlabPool>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<PooledCpuBuffer> {
    let (out, _lse) = run_sdpa_ext(
        pool,
        q,
        k,
        v,
        SdpaOpts {
            is_causal,
            enable_gqa: false,
            window_size: None,
            scale: None,
        },
    )?;
    Ok(out)
}

#[inline]
fn read_indexed_f64(
    f32_slice: Option<&[f32]>,
    bytes: &[u8],
    dtype: DType,
    idx: usize,
) -> FireResult<f64> {
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "SDPA index {idx} out of bounds for length {}",
                s.len()
            ))
        })
    } else {
        read_f64_at(bytes, dtype, idx)
    }
}

/// Validates embedding shapes/dtypes (`I32` or `I64` indices) and returns `(vocab, dim, out_shape)`.
pub(crate) fn validate_embedding(
    weight: &TensorView<'_>,
    indices: &TensorView<'_>,
) -> FireResult<(usize, usize, Shape)> {
    ensure_float_dtype(weight.dtype, "embedding")?;
    if !matches!(indices.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "embedding indices must be I32 or I64, got {}",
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

/// Embedding table lookup with `DType::I32` or `DType::I64` indices and strict bounds checking.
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
    if n_indices == 0 {
        return Ok((out_shape, out));
    }

    let ws = weight.strides.as_slice();
    let w_f32 = try_as_f32_slice(w_buf, weight.dtype);

    for flat in 0..n_indices {
        let i_pos = indices
            .strides
            .offset_for_flat(indices.shape, indices.offset, flat);
        let raw_idx = read_index_i64(idx_buf.as_slice(), indices.dtype, i_pos)?;
        if raw_idx < 0 || (raw_idx as usize) >= vocab {
            return Err(FireError::OutOfBounds(format!(
                "Embedding index {raw_idx} out of bounds for vocab size {vocab}"
            )));
        }
        let row = raw_idx as usize;
        let out_base = flat * dim;
        for j in 0..dim {
            let w_pos = weight.offset + row * ws[0] + j * ws[1];
            let val = read_indexed_f64(w_f32, w_buf.as_slice(), weight.dtype, w_pos)?;
            if weight.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_base + j] = val as f32;
            } else {
                write_f64_at(out.as_mut_slice(), weight.dtype, out_base + j, val)?;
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

    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let w_i8 = w_buf.as_i8_slice();
    let s_f32 = try_as_f32_slice(s_buf, DType::F32);
    let b_f32 = b_buf.and_then(|bb| try_as_f32_slice(bb, DType::F32));
    let ws = w_q.strides.as_slice();

    for row in 0..m {
        let x_row_base = row * k;
        for col in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                let xv = read_view_f64(&x, x_buf.as_slice(), x_f32, x_row_base + p)? as f32;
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
            let scale = read_indexed_f64(s_f32, s_buf.as_slice(), scales.dtype, s_pos)? as f32;
            let mut val = acc * scale;
            if let (Some(bv), Some(bb)) = (bias.as_ref(), b_buf) {
                let b_pos = bv.strides.offset_for_flat(bv.shape, bv.offset, col);
                val += read_indexed_f64(b_f32, bb.as_slice(), bv.dtype, b_pos)? as f32;
            }
            let out_idx = row * n + col;
            if x.dtype == DType::F32 {
                out.as_f32_mut_slice()[out_idx] = val;
            } else {
                write_f64_at(out.as_mut_slice(), x.dtype, out_idx, f64::from(val))?;
            }
        }
    }

    Ok((out_shape, out))
}

/// Validates embedding backward inputs and returns `vocab_size * embed_dim`.
pub(crate) fn validate_embedding_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    vocab_size: usize,
    embed_dim: usize,
) -> FireResult<usize> {
    ensure_float_dtype(grad_out.dtype, "embedding_backward")?;
    if !matches!(indices.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "embedding_backward indices must be I32 or I64, got {}",
            indices.dtype
        )));
    }
    let idx_rank = indices.shape.rank();
    if grad_out.shape.rank() != idx_rank + 1
        || &grad_out.shape.dims()[..idx_rank] != indices.shape.dims()
        || grad_out.shape.dims()[idx_rank] != embed_dim
    {
        return Err(FireError::ShapeMismatch(format!(
            "embedding_backward grad_out shape {} does not match indices {} with embed_dim={embed_dim}",
            grad_out.shape, indices.shape
        )));
    }
    vocab_size.checked_mul(embed_dim).ok_or_else(|| {
        FireError::InvalidArgument("embedding_backward weight size overflows usize".into())
    })
}

/// Dense embedding backward scattering `grad_out [..., embed_dim]` into `grad_weight [vocab_size, embed_dim]`.
///
/// Supports both `DType::I32` and `DType::I64` indices with strict bounds checking.
pub(crate) fn run_embedding_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    vocab_size: usize,
    embed_dim: usize,
) -> FireResult<PooledCpuBuffer> {
    let total_weight_elems =
        validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let idx_buf = require_cpu_buf(&indices)?;
    let n_indices = indices.shape.numel();
    let mut grad_w_acc = vec![0.0f64; total_weight_elems];

    if n_indices == 0 {
        return f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_w_acc);
    }

    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);

    for flat in 0..n_indices {
        let i_pos = indices
            .strides
            .offset_for_flat(indices.shape, indices.offset, flat);
        let raw_idx = read_index_i64(idx_buf.as_slice(), indices.dtype, i_pos)?;
        if raw_idx < 0 || (raw_idx as usize) >= vocab_size {
            return Err(FireError::OutOfBounds(format!(
                "embedding_backward index {raw_idx} out of bounds for vocab size {vocab_size}"
            )));
        }
        let row = raw_idx as usize;
        let go_base = flat * embed_dim;
        let gw_base = row * embed_dim;
        for j in 0..embed_dim {
            let g = read_view_f64(&grad_out, go_buf.as_slice(), go_f32, go_base + j)?;
            grad_w_acc[gw_base + j] += g;
        }
    }

    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_w_acc)
}

/// Validates 4D extended SDPA shapes (including GQA & sliding window) and returns
/// `(b, hq, hkv, tq, tk, d, dv)`.
pub(crate) fn validate_sdpa_ext(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(usize, usize, usize, usize, usize, usize, usize)> {
    if q.dtype != k.dtype || q.dtype != v.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "SDPA dtype mismatch: {}, {}, {}",
            q.dtype, k.dtype, v.dtype
        )));
    }
    ensure_float_dtype(q.dtype, "sdpa_ext")?;
    if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA requires 4D [B, H, T, D] tensors, got {}, {}, {}",
            q.shape, k.shape, v.shape
        )));
    }
    let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
    let (b, hq, tq, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, hkv, tk, kd_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, vhkv, vtk, dv) = (vd[0], vd[1], vd[2], vd[3]);

    if b != kb || b != vb || hkv != vhkv || tk != vtk || d != kd_dim {
        return Err(FireError::ShapeMismatch(format!(
            "Incompatible SDPA shapes: q={}, k={}, v={}",
            q.shape, k.shape, v.shape
        )));
    }
    if opts.enable_gqa {
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(FireError::ShapeMismatch(format!(
                "SDPA GQA requires Hq ({hq}) divisible by Hkv ({hkv}) with Hkv > 0"
            )));
        }
    } else if hq != hkv {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA head mismatch without enable_gqa: Hq={hq} vs Hkv={hkv}"
        )));
    }
    if d == 0 {
        return Err(FireError::InvalidArgument(
            "SDPA head dimension D cannot be 0".into(),
        ));
    }
    if let Some(w) = opts.window_size {
        if w == 0 {
            return Err(FireError::InvalidArgument(
                "SDPA window_size must be >= 1".into(),
            ));
        }
    }
    Ok((b, hq, hkv, tq, tk, d, dv))
}

#[inline]
fn sdpa_key_range(qi: usize, tk: usize, opts: SdpaOpts) -> (usize, usize) {
    let k_min = match opts.window_size {
        Some(w) => qi.saturating_sub(w - 1),
        None => 0,
    };
    let k_max = match (opts.is_causal, opts.window_size) {
        (true, _) => qi.saturating_add(1).min(tk),
        (false, Some(w)) => qi.saturating_add(w).min(tk),
        (false, None) => tk,
    };
    if k_min >= k_max {
        (0, 0)
    } else {
        (k_min, k_max)
    }
}

/// Block-tiled online FlashAttention forward (`O(T)` memory) supporting GQA, causal masking,
/// sliding-window masking, and custom scale.
///
/// Returns `(out [B, Hq, Tq, Dv] in q.dtype, lse [B, Hq, Tq] in DType::F32)`.
pub(crate) fn run_sdpa_ext(
    pool: &Arc<CpuSlabPool>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let (batch, hq, hkv, tq, tk, d, dv) = validate_sdpa_ext(&q, &k, &v, opts)?;
    let q_buf = require_cpu_buf(&q)?;
    let k_buf = require_cpu_buf(&k)?;
    let v_buf = require_cpu_buf(&v)?;

    let out_numel = batch * hq * tq * dv;
    let lse_numel = batch * hq * tq;
    let lse_dtype = if q.dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let mut out = pool.alloc_zeroed(out_numel * q.dtype.byte_size())?;
    let mut lse = pool.alloc_zeroed(lse_numel * lse_dtype.byte_size())?;
    if lse_numel == 0 {
        return Ok((out, lse));
    }
    if tk == 0 || dv == 0 {
        if lse_dtype == DType::F32 {
            lse.as_f32_mut_slice().fill(f32::NEG_INFINITY);
        } else {
            let lse_bytes = lse.as_mut_slice();
            for idx in 0..lse_numel {
                write_f64_at(lse_bytes, lse_dtype, idx, f64::NEG_INFINITY)?;
            }
        }
        return Ok((out, lse));
    }

    let qs = q.strides.as_slice();
    let ks = k.strides.as_slice();
    let vs = v.strides.as_slice();
    let q_f32 = try_as_f32_slice(q_buf, q.dtype);
    let k_f32 = try_as_f32_slice(k_buf, k.dtype);
    let v_f32 = try_as_f32_slice(v_buf, v.dtype);

    let scale = opts
        .scale
        .map(f64::from)
        .unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let group_size = hq.checked_div(hkv).unwrap_or(1);

    let mut q_row = vec![0.0f64; d];
    let mut acc = vec![0.0f64; dv];
    let mut block_scores = [0.0f64; SDPA_BLOCK_KV];

    for bi in 0..batch {
        for q_h in 0..hq {
            let kv_h = q_h / group_size;
            let q_bh = q.offset + bi * qs[0] + q_h * qs[1];
            let k_bh = k.offset + bi * ks[0] + kv_h * ks[1];
            let v_bh = v.offset + bi * vs[0] + kv_h * vs[1];
            let lse_bh = (bi * hq + q_h) * tq;
            let out_bh = lse_bh * dv;

            for qi in 0..tq {
                let (k_min, k_max) = sdpa_key_range(qi, tk, opts);
                if k_min >= k_max {
                    if lse_dtype == DType::F32 {
                        lse.as_f32_mut_slice()[lse_bh + qi] = f32::NEG_INFINITY;
                    } else {
                        write_f64_at(
                            lse.as_mut_slice(),
                            lse_dtype,
                            lse_bh + qi,
                            f64::NEG_INFINITY,
                        )?;
                    }
                    continue;
                }

                let q_base = q_bh + qi * qs[2];
                for (dim_idx, qv) in q_row.iter_mut().enumerate() {
                    *qv = read_indexed_f64(
                        q_f32,
                        q_buf.as_slice(),
                        q.dtype,
                        q_base + dim_idx * qs[3],
                    )?;
                }

                let mut m_i = f64::NEG_INFINITY;
                let mut l_i = 0.0f64;
                acc.fill(0.0);

                for k_start in (k_min..k_max).step_by(SDPA_BLOCK_KV) {
                    let block_len = (k_max - k_start).min(SDPA_BLOCK_KV);
                    let mut block_max = f64::NEG_INFINITY;

                    for (local_k, score_slot) in block_scores.iter_mut().take(block_len).enumerate()
                    {
                        let kj = k_start + local_k;
                        let k_base = k_bh + kj * ks[2];
                        let mut dot = 0.0f64;
                        for (dim_idx, &qv) in q_row.iter().enumerate() {
                            let kv = read_indexed_f64(
                                k_f32,
                                k_buf.as_slice(),
                                k.dtype,
                                k_base + dim_idx * ks[3],
                            )?;
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s.is_nan() || (!block_max.is_nan() && s > block_max) {
                            block_max = s;
                        }
                    }

                    let new_m = if m_i.is_nan() || block_max.is_nan() {
                        f64::NAN
                    } else {
                        m_i.max(block_max)
                    };
                    let alpha = if m_i == f64::NEG_INFINITY {
                        0.0
                    } else {
                        (m_i - new_m).exp()
                    };
                    l_i *= alpha;
                    for a in &mut acc {
                        *a *= alpha;
                    }

                    for (local_k, &score) in block_scores.iter().take(block_len).enumerate() {
                        let weight = if new_m == f64::NEG_INFINITY {
                            0.0
                        } else {
                            (score - new_m).exp()
                        };
                        l_i += weight;
                        let v_base = v_bh + (k_start + local_k) * vs[2];
                        for (dv_i, acc_slot) in acc.iter_mut().enumerate() {
                            let vv = read_indexed_f64(
                                v_f32,
                                v_buf.as_slice(),
                                v.dtype,
                                v_base + dv_i * vs[3],
                            )?;
                            *acc_slot += weight * vv;
                        }
                    }
                    m_i = new_m;
                }

                let lse_val = if l_i > 0.0 || l_i.is_nan() {
                    m_i + l_i.ln()
                } else {
                    f64::NEG_INFINITY
                };
                if lse_dtype == DType::F32 {
                    lse.as_f32_mut_slice()[lse_bh + qi] = lse_val as f32;
                } else {
                    write_f64_at(lse.as_mut_slice(), lse_dtype, lse_bh + qi, lse_val)?;
                }

                let out_base = out_bh + qi * dv;
                for (dv_i, &a_val) in acc.iter().enumerate() {
                    let val = if l_i > 0.0 || l_i.is_nan() {
                        a_val / l_i
                    } else {
                        0.0
                    };
                    if q.dtype == DType::F32 {
                        out.as_f32_mut_slice()[out_base + dv_i] = val as f32;
                    } else {
                        write_f64_at(out.as_mut_slice(), q.dtype, out_base + dv_i, val)?;
                    }
                }
            }
        }
    }

    Ok((out, lse))
}

/// Validates extended SDPA backward inputs and returns `(batch, hq, hkv, tq, tk, d, dv)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sdpa_ext_backward(
    grad_out: &TensorView<'_>,
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    out: &TensorView<'_>,
    lse: &TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(usize, usize, usize, usize, usize, usize, usize)> {
    let (batch, hq, hkv, tq, tk, d, dv) = validate_sdpa_ext(q, k, v, opts)?;
    if grad_out.dtype != q.dtype || out.dtype != q.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "sdpa_ext_backward dtype mismatch: q={}, grad_out={}, out={}",
            q.dtype, grad_out.dtype, out.dtype
        )));
    }
    let expected_lse_dtype = if q.dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    if lse.dtype != expected_lse_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "sdpa_ext_backward lse must be {expected_lse_dtype}, got {}",
            lse.dtype
        )));
    }
    let expected_out_shape = Shape::new(&[batch, hq, tq, dv]);
    let expected_lse_shape = Shape::new(&[batch, hq, tq]);
    if grad_out.shape != &expected_out_shape
        || out.shape != &expected_out_shape
        || lse.shape != &expected_lse_shape
    {
        return Err(FireError::ShapeMismatch(format!(
            "sdpa_ext_backward shape mismatch: grad_out={}, out={}, lse={} (expected {expected_out_shape} and {expected_lse_shape})",
            grad_out.shape, out.shape, lse.shape
        )));
    }
    Ok((batch, hq, hkv, tq, tk, d, dv))
}

/// Tiled `O(T)` FlashAttention-2 backward pass recomputing attention probabilities block-by-block
/// from `(q, k, lse)` without materializing an `O(T^2)` attention matrix.
///
/// Accumulates gradients across GQA query head groups into `dK [B, Hkv, Tk, D]` and
/// `dV [B, Hkv, Tk, Dv]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sdpa_ext_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    out: TensorView<'_>,
    lse: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)> {
    let (batch, hq, hkv, tq, tk, d, dv) =
        validate_sdpa_ext_backward(&grad_out, &q, &k, &v, &out, &lse, opts)?;

    let go_buf = require_cpu_buf(&grad_out)?;
    let q_buf = require_cpu_buf(&q)?;
    let k_buf = require_cpu_buf(&k)?;
    let v_buf = require_cpu_buf(&v)?;
    let o_buf = require_cpu_buf(&out)?;
    let lse_buf = require_cpu_buf(&lse)?;

    let mut dq = pool.alloc_zeroed(q.shape.numel() * q.dtype.byte_size())?;
    let mut dk_acc = vec![0.0f64; k.shape.numel()];
    let mut dv_acc = vec![0.0f64; v.shape.numel()];

    if batch == 0 || hq == 0 || hkv == 0 || tq == 0 || tk == 0 || dv == 0 {
        let dk = f64_vec_to_cpu_buf(pool, k.dtype, &dk_acc)?;
        let dv_buf = f64_vec_to_cpu_buf(pool, v.dtype, &dv_acc)?;
        return Ok((dq, dk, dv_buf));
    }

    let gos = grad_out.strides.as_slice();
    let qs = q.strides.as_slice();
    let ks = k.strides.as_slice();
    let vs = v.strides.as_slice();
    let os = out.strides.as_slice();
    let ls = lse.strides.as_slice();

    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let q_f32 = try_as_f32_slice(q_buf, q.dtype);
    let k_f32 = try_as_f32_slice(k_buf, k.dtype);
    let v_f32 = try_as_f32_slice(v_buf, v.dtype);
    let o_f32 = try_as_f32_slice(o_buf, out.dtype);
    let lse_f32 = try_as_f32_slice(lse_buf, lse.dtype);

    let scale = opts
        .scale
        .map(f64::from)
        .unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let group_size = hq / hkv;

    let mut q_row = vec![0.0f64; d];
    let mut do_row = vec![0.0f64; dv];
    let mut dq_row = vec![0.0f64; d];
    let mut block_p = [0.0f64; SDPA_BLOCK_KV];
    let mut block_ds = [0.0f64; SDPA_BLOCK_KV];

    for bi in 0..batch {
        for q_h in 0..hq {
            let kv_h = q_h / group_size;
            let go_bh = grad_out.offset + bi * gos[0] + q_h * gos[1];
            let q_bh = q.offset + bi * qs[0] + q_h * qs[1];
            let k_bh = k.offset + bi * ks[0] + kv_h * ks[1];
            let v_bh = v.offset + bi * vs[0] + kv_h * vs[1];
            let o_bh = out.offset + bi * os[0] + q_h * os[1];
            let lse_bh = lse.offset + bi * ls[0] + q_h * ls[1];

            let dq_bh = (bi * hq + q_h) * tq * d;
            let dk_bh = (bi * hkv + kv_h) * tk * d;
            let dv_bh = (bi * hkv + kv_h) * tk * dv;

            for qi in 0..tq {
                let (k_min, k_max) = sdpa_key_range(qi, tk, opts);
                if k_min >= k_max {
                    continue;
                }
                let lse_i =
                    read_indexed_f64(lse_f32, lse_buf.as_slice(), lse.dtype, lse_bh + qi * ls[2])?;
                if lse_i == f64::NEG_INFINITY {
                    continue;
                }

                let q_base = q_bh + qi * qs[2];
                for (m, qv) in q_row.iter_mut().enumerate() {
                    *qv = read_indexed_f64(q_f32, q_buf.as_slice(), q.dtype, q_base + m * qs[3])?;
                }

                let go_base = go_bh + qi * gos[2];
                let o_base = o_bh + qi * os[2];
                let mut d_i = 0.0f64;
                for (u, dov) in do_row.iter_mut().enumerate() {
                    let g = read_indexed_f64(
                        go_f32,
                        go_buf.as_slice(),
                        grad_out.dtype,
                        go_base + u * gos[3],
                    )?;
                    let ov =
                        read_indexed_f64(o_f32, o_buf.as_slice(), out.dtype, o_base + u * os[3])?;
                    *dov = g;
                    d_i += g * ov;
                }

                dq_row.fill(0.0);

                for k_start in (k_min..k_max).step_by(SDPA_BLOCK_KV) {
                    let block_len = (k_max - k_start).min(SDPA_BLOCK_KV);

                    for local_k in 0..block_len {
                        let kj = k_start + local_k;
                        let k_base = k_bh + kj * ks[2];
                        let mut dot_qk = 0.0f64;
                        for (m, &qv) in q_row.iter().enumerate() {
                            let kv = read_indexed_f64(
                                k_f32,
                                k_buf.as_slice(),
                                k.dtype,
                                k_base + m * ks[3],
                            )?;
                            dot_qk += qv * kv;
                        }
                        let p_ij = (dot_qk * scale - lse_i).exp();

                        let v_base = v_bh + kj * vs[2];
                        let mut dp_ij = 0.0f64;
                        for (u, &dov) in do_row.iter().enumerate() {
                            let vv = read_indexed_f64(
                                v_f32,
                                v_buf.as_slice(),
                                v.dtype,
                                v_base + u * vs[3],
                            )?;
                            dp_ij += dov * vv;
                        }

                        block_p[local_k] = p_ij;
                        block_ds[local_k] = p_ij * (dp_ij - d_i) * scale;
                    }

                    for local_k in 0..block_len {
                        let kj = k_start + local_k;
                        let p_ij = block_p[local_k];
                        let ds_ij = block_ds[local_k];

                        let dv_row = &mut dv_acc[dv_bh + kj * dv..dv_bh + (kj + 1) * dv];
                        for (dv_slot, &dov) in dv_row.iter_mut().zip(&do_row) {
                            *dv_slot += p_ij * dov;
                        }

                        let dk_row = &mut dk_acc[dk_bh + kj * d..dk_bh + (kj + 1) * d];
                        let k_base = k_bh + kj * ks[2];
                        for m in 0..d {
                            dk_row[m] += ds_ij * q_row[m];
                            let kv = read_indexed_f64(
                                k_f32,
                                k_buf.as_slice(),
                                k.dtype,
                                k_base + m * ks[3],
                            )?;
                            dq_row[m] += ds_ij * kv;
                        }
                    }
                }

                let dq_base = dq_bh + qi * d;
                for (m, &val) in dq_row.iter().enumerate() {
                    if q.dtype == DType::F32 {
                        dq.as_f32_mut_slice()[dq_base + m] = val as f32;
                    } else {
                        write_f64_at(dq.as_mut_slice(), q.dtype, dq_base + m, val)?;
                    }
                }
            }
        }
    }

    let dk = f64_vec_to_cpu_buf(pool, k.dtype, &dk_acc)?;
    let dv_buf = f64_vec_to_cpu_buf(pool, v.dtype, &dv_acc)?;
    Ok((dq, dk, dv_buf))
}
