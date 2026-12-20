//! Normalization, embedding, extended cross-entropy, SDPA, concatenation, cast, backward, and iGPU/CUDA training dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::{
    is_igpu_native_float, sdpa_opts_to_flex_args, CrossEntropyOpts, ReductionMode, SdpaOpts,
};
use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, is_discrete_gpu_native_float, run_cuda_cat,
    run_cuda_or_rocm_rms_norm_opt, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_pair, run_discrete_gpu_host_fallback_scalar,
    run_discrete_gpu_host_fallback_shaped, run_discrete_gpu_host_fallback_triple,
    run_discrete_gpu_host_fallback_with, upload_to_discrete_gpu,
};
use crate::{
    cpu, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView, UnaryOp,
};
/// Dispatches `RMSNorm` with optional learnable `weight`.
pub fn run_rms_norm_opt(
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    if let Some(w) = weight {
        ensure_same_device(x.device(), w.device(), "rms_norm_opt")?;
        if x.dtype != w.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "RMSNorm dtype mismatch: {} vs {}",
                x.dtype, w.dtype
            )));
        }
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm_opt")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_rms_norm_opt(crate::cpu_pool(), x, weight, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_rms_norm_opt(x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let cpu_out =
                cpu::fused::run_rms_norm_opt(crate::cpu_pool(), rebind_view(x, &hx), wv, eps)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "RMSNorm requires input rank >= 1".into(),
                ));
            };
            if let Some(w) = weight {
                if w.shape.dims() != [d] {
                    return Err(FireError::ShapeMismatch(format!(
                        "RMSNorm weight shape {} must match last dim [{d}]",
                        w.shape
                    )));
                }
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_rms_norm_opt(x, weight, eps),
    }
}

/// Dispatches fused `RMSNorm` backward returning `(grad_x, Option<grad_weight>)`.
pub fn run_rms_norm_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<(StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "rms_norm_backward")?;
    if let Some(w) = weight {
        ensure_same_device(x.device(), w.device(), "rms_norm_backward")?;
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw) =
                cpu::fused::run_rms_norm_backward(crate::cpu_pool(), grad_out, x, weight, eps)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gx), gw.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, cu, hit) = ctx.run_rms_norm_backward(grad_out, x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gx), gw.map(StorageBuffer::Igpu)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let (gx, gw) = cpu::fused::run_rms_norm_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                wv,
                eps,
            )?;
            record_fallback_op();
            let gw_gpu = match gw {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                gw_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::fused::validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;
            record_meta_op();
            let gw = weight.map(|w| meta::empty_output(w.shape, w.dtype));
            Ok((meta::empty_output(x.shape, x.dtype), gw))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (gx, gw) = ctx.run_rms_norm_backward(grad_out, x, weight, eps)?;
            record_cuda_op(ord);
            Ok((StorageBuffer::Cuda(gx), gw.map(StorageBuffer::Cuda)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = weight.map(host_copy_buffer).transpose()?;
                let wv = match (weight, hw.as_ref()) {
                    (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                    _ => None,
                };
                cpu::fused::run_rms_norm_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x, &hx),
                    wv,
                    eps,
                )
            },
            |(gx, gw), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    gw.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches fused `LayerNorm` backward returning `(grad_x, grad_weight, grad_bias)`.
pub fn run_layer_norm_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), x.device(), "layer_norm_backward")?;
    ensure_same_device(x.device(), weight.device(), "layer_norm_backward")?;
    cpu::ensure_float_dtype(x.dtype, "layer_norm_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu::fused::run_layer_norm_backward(crate::cpu_pool(), grad_out, x, weight, eps)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                StorageBuffer::Cpu(gb),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_layer_norm_backward(grad_out, x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    StorageBuffer::Igpu(gb),
                ));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let (gx, gw, gb) = cpu::fused::run_layer_norm_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                eps,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gb.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = cpu::fused::validate_layer_norm_backward(&grad_out, &x, &weight)?;
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(weight.shape, weight.dtype),
                meta::empty_output(weight.shape, weight.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_triple(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(weight)?;
                cpu::fused::run_layer_norm_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x, &hx),
                    rebind_view(weight, &hw),
                    eps,
                )
            })
        }
    }
}

/// Dispatches native device `embedding` backward returning `grad_weight [vocab_size, embed_dim]`.
pub fn run_embedding_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    vocab_size: usize,
    embed_dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "embedding_backward")?;
    cpu::ensure_float_dtype(grad_out.dtype, "embedding_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                grad_out,
                indices,
                vocab_size,
                embed_dim,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_embedding_backward(grad_out, indices, vocab_size, embed_dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                vocab_size,
                embed_dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_embedding_backward(
                &grad_out, &indices, vocab_size, embed_dim,
            )?;
            record_meta_op();
            Ok(meta::empty_output(
                &Shape::new(&[vocab_size, embed_dim]),
                grad_out.dtype,
            ))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(grad_out.dtype)
                && matches!(indices.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_embedding_backward(grad_out, indices, vocab_size, embed_dim)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                vocab_size,
                embed_dim,
            )
        }),
    }
}

/// Dispatches extended cross-entropy (`ignore_index`, `reduction`, `label_smoothing`).
pub fn run_cross_entropy_ext(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy_ext")?;
    match logits.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::fused::run_cross_entropy_ext(crate::cpu_pool(), logits, targets, opts)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (shape, out, cu, hit) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let (shape, cpu_out) = cpu::fused::run_cross_entropy_ext(
                crate::cpu_pool(),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (n, _) = cpu::fused::validate_cross_entropy_ext(&logits, &targets, opts)?;
            let shape = match opts.reduction {
                ReductionMode::None => Shape::new(&[n]),
                ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
            };
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, logits.dtype)))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(logits.dtype)
                && matches!(targets.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hl = host_copy_buffer(logits)?;
                let ht = host_copy_buffer(targets)?;
                cpu::fused::run_cross_entropy_ext(
                    crate::cpu_pool(),
                    rebind_view(logits, &hl),
                    rebind_view(targets, &ht),
                    opts,
                )
            })
        }
    }
}

/// Dispatches extended cross-entropy backward wrt `logits`.
pub fn run_cross_entropy_ext_backward(
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<StorageBuffer> {
    run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
}

/// Dispatches extended cross-entropy backward wrt `logits`, multiplying each valid row's
/// gradient scale by `scale` in op-math (`f64` on CPU, `f32` on iGPU).
pub fn run_cross_entropy_ext_backward_scaled(
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
    scale: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        logits.device(),
        "cross_entropy_ext_backward",
    )?;
    ensure_same_device(
        logits.device(),
        targets.device(),
        "cross_entropy_ext_backward",
    )?;
    match logits.device() {
        Device::Cpu => {
            let out = cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                grad_out,
                logits,
                targets,
                opts,
                scale,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (out, cu, hit) = ctx.run_cross_entropy_ext_backward_scaled(
                    grad_out,
                    logits,
                    targets,
                    opts,
                    scale as f32,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let cpu_out = cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
                scale,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy_ext_backward(
                &grad_out, &logits, &targets, opts,
            )?;
            record_meta_op();
            Ok(meta::empty_output(logits.shape, logits.dtype))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(logits.dtype)
                && matches!(targets.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_cross_entropy_ext_backward_scaled(
                grad_out,
                logits,
                targets,
                opts,
                scale as f32,
            )?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
                scale,
            )
        }),
    }
}

/// Dispatches tiled `O(T)` SDPA with GQA, sliding window, custom scale, returning `(out, lse [B, Hq, Tq] F32)`.
pub fn run_sdpa_ext(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(q.device(), k.device(), "sdpa_ext")?;
    ensure_same_device(q.device(), v.device(), "sdpa_ext")?;
    match q.device() {
        Device::Cpu => {
            let (out, lse) = cpu::fused::run_sdpa_ext(crate::cpu_pool(), q, k, v, opts)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(lse)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (out, lse, cu, hit) = ctx.run_sdpa_ext(q, k, v, opts)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(out), StorageBuffer::Igpu(lse)));
            }
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let (out, lse) = cpu::fused::run_sdpa_ext(
                crate::cpu_pool(),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                opts,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, lse.as_slice())?,
            ))
        }
        Device::Meta => {
            let (b, hq, _, tq, _, _, dv) = cpu::fused::validate_sdpa_ext(&q, &k, &v, opts)?;
            let lse_dtype = if q.dtype == DType::F64 {
                DType::F64
            } else {
                DType::F32
            };
            record_meta_op();
            Ok((
                meta::empty_output(&Shape::new(&[b, hq, tq, dv]), q.dtype),
                meta::empty_output(&Shape::new(&[b, hq, tq]), lse_dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if is_discrete_gpu_native_float(q.dtype) {
                ensure_discrete_gpu_ready(dev)?;
                let (_b, _hq, _hk, _tq, _tk, d, _dv) =
                    cpu::fused::validate_sdpa_ext(&q, &k, &v, opts)?;
                if let Some((score_mod_code, scale, window)) = sdpa_opts_to_flex_args(opts, d)? {
                    return crate::dispatch_gpu_flex_sparse::cuda_rocm_flex_attention_fwd(
                        q,
                        k,
                        v,
                        None,
                        None,
                        None,
                        None,
                        score_mod_code,
                        scale,
                        0.0,
                        window,
                    );
                }
            }
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hq = host_copy_buffer(q)?;
                let hk = host_copy_buffer(k)?;
                let hv = host_copy_buffer(v)?;
                cpu::fused::run_sdpa_ext(
                    crate::cpu_pool(),
                    rebind_view(q, &hq),
                    rebind_view(k, &hk),
                    rebind_view(v, &hv),
                    opts,
                )
            })
        }
    }
}

/// Dispatches tiled `O(T)` Flash-style SDPA backward returning `(grad_q, grad_k, grad_v)`.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_ext_backward(
    grad_out: TensorView<'_>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    out: TensorView<'_>,
    lse: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), q.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), k.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), v.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), out.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), lse.device(), "sdpa_ext_backward")?;
    match q.device() {
        Device::Cpu => {
            let (dq, dk, dv) = cpu::fused::run_sdpa_ext_backward(
                crate::cpu_pool(),
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                opts,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(dq),
                StorageBuffer::Cpu(dk),
                StorageBuffer::Cpu(dv),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (dq, dk, dv, cu, hit) =
                    ctx.run_sdpa_ext_backward(grad_out, q, k, v, out, lse, opts)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(dq),
                    StorageBuffer::Igpu(dk),
                    StorageBuffer::Igpu(dv),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let ho = host_copy_buffer(out)?;
            let hl = host_copy_buffer(lse)?;
            let (dq, dk, dv) = cpu::fused::run_sdpa_ext_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                rebind_view(out, &ho),
                rebind_view(lse, &hl),
                opts,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, dq.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, dk.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, dv.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ =
                cpu::fused::validate_sdpa_ext_backward(&grad_out, &q, &k, &v, &out, &lse, opts)?;
            record_meta_op();
            Ok((
                meta::empty_output(q.shape, q.dtype),
                meta::empty_output(k.shape, k.dtype),
                meta::empty_output(v.shape, v.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if is_discrete_gpu_native_float(q.dtype) {
                ensure_discrete_gpu_ready(dev)?;
                let (_b, _hq, _hk, _tq, _tk, d, _dv) = cpu::fused::validate_sdpa_ext_backward(
                    &grad_out, &q, &k, &v, &out, &lse, opts,
                )?;
                if let Some((score_mod_code, scale, window)) = sdpa_opts_to_flex_args(opts, d)? {
                    let (dq, dk, dv, _dbias) =
                        crate::dispatch_gpu_flex_sparse::cuda_rocm_flex_attention_bwd(
                            grad_out,
                            q,
                            k,
                            v,
                            out,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            score_mod_code,
                            scale,
                            0.0,
                            window,
                            false,
                        )?;
                    return Ok((dq, dk, dv));
                }
            }
            run_discrete_gpu_host_fallback_triple(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hq = host_copy_buffer(q)?;
                let hk = host_copy_buffer(k)?;
                let hv = host_copy_buffer(v)?;
                let ho = host_copy_buffer(out)?;
                let hl = host_copy_buffer(lse)?;
                cpu::fused::run_sdpa_ext_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(q, &hq),
                    rebind_view(k, &hk),
                    rebind_view(v, &hv),
                    rebind_view(out, &ho),
                    rebind_view(lse, &hl),
                    opts,
                )
            })
        }
    }
}

/// Dispatches native concatenation along `dim` across CPU, OpenCL iGPU, and Meta (zero host fallback).
pub fn run_cat(views: &[TensorView<'_>], dim: usize) -> FireResult<(Shape, StorageBuffer)> {
    let first = views.first().ok_or_else(|| {
        FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
    })?;
    let device = first.device();
    for v in views {
        ensure_same_device(device, v.device(), "cat")?;
    }
    match device {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_cat(crate::cpu_pool(), views, dim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (shape, out, cu, hit) = ctx.run_cat(views, dim)?;
            record_igpu_op(cu, hit);
            Ok((shape, StorageBuffer::Igpu(out)))
        }
        Device::Meta => {
            let rank = first.shape.rank();
            if rank == 0 || dim >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "cat(): dim {dim} invalid for rank {rank}"
                )));
            }
            let ref_dims = first.shape.dims();
            let mut axis_total = 0usize;
            for v in views {
                if v.dtype != first.dtype {
                    return Err(FireError::DTypeMismatch(format!(
                        "cat(): dtype mismatch ({} vs {})",
                        first.dtype, v.dtype
                    )));
                }
                if v.shape.rank() != rank {
                    return Err(FireError::ShapeMismatch(format!(
                        "cat(): rank mismatch (expected {rank}, got {})",
                        v.shape.rank()
                    )));
                }
                for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
                    if ax != dim && e != a {
                        return Err(FireError::ShapeMismatch(format!(
                            "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                        )));
                    }
                }
                axis_total = axis_total.checked_add(v.shape.dims()[dim]).ok_or_else(|| {
                    FireError::InvalidArgument("cat(): output dim overflow".into())
                })?;
            }
            let mut out_dims = ref_dims.to_vec();
            out_dims[dim] = axis_total;
            let shape = Shape::try_new(&out_dims)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, first.dtype)))
        }
        Device::Cuda(ord) if first.shape.rank() <= 8 => run_cuda_cat(ord, views, dim),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let host_bufs: Vec<StorageBuffer> = views
                    .iter()
                    .map(|&v| host_copy_buffer(v))
                    .collect::<FireResult<Vec<_>>>()?;
                let host_views: Vec<TensorView<'_>> = views
                    .iter()
                    .zip(&host_bufs)
                    .map(|(&v, b)| rebind_view(v, b))
                    .collect();
                cpu::conv_pool::run_cat(crate::cpu_pool(), &host_views, dim)
            })
        }
    }
}

/// Copies dense contiguous bytes from `src` into a strided destination view on `Device::Igpu`
/// without any host-CPU round-trip.
pub fn run_copy_into_strided_igpu(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &fire_types::Strides,
    dst_offset: usize,
    dtype: DType,
    src: &StorageBuffer,
) -> FireResult<()> {
    match (dst, src) {
        (StorageBuffer::Igpu(d), StorageBuffer::Igpu(s)) => {
            let ctx = require_igpu()?;
            let (cu, hit) =
                ctx.copy_into_strided(d, dst_shape, dst_strides, dst_offset, dtype.byte_size(), s)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        (d, s) => Err(FireError::DeviceMismatch(format!(
            "run_copy_into_strided_igpu requires Igpu buffers, got {} and {}",
            d.device(),
            s.device()
        ))),
    }
}

/// Casts `x` to `dst_dtype` natively on CPU, Meta, and OpenCL iGPU across ALL 17x17 dtype pairs
/// with zero CPU fallback on `Device::Igpu`.
pub fn run_cast(x: TensorView<'_>, dst_dtype: DType) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_cast(crate::cpu_pool(), x, dst_dtype)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_cast(x, dst_dtype)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, dst_dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_gpu_spatial_bwd::run_cast_gpu(x, dst_dtype)
        }
    }
}

/// Counts elements in `targets` (`I32` or `I64`) not equal to `ignore_index` natively on device.
pub fn run_count_valid_targets(targets: TensorView<'_>, ignore_index: i64) -> FireResult<usize> {
    if !matches!(targets.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "count_valid_targets requires I32 or I64 targets, got {}",
            targets.dtype
        )));
    }
    match targets.device() {
        Device::Cpu => {
            let cnt = cpu::fused::run_count_valid_targets(targets, ignore_index)?;
            record_cpu_op();
            Ok(cnt)
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (cnt, cu, hit) = ctx.run_count_valid_targets(targets, ignore_index)?;
            record_igpu_op(cu, hit);
            Ok(cnt)
        }
        Device::Meta => {
            record_meta_op();
            Ok(targets.numel())
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let cnt = ctx.run_count_valid_targets(targets, ignore_index)?;
            record_cuda_op(ord);
            Ok(cnt)
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback_scalar(dev, || {
            let ht = host_copy_buffer(targets)?;
            cpu::fused::run_count_valid_targets(rebind_view(targets, &ht), ignore_index)
        }),
    }
}

/// Dispatches elementwise `clamp` backward natively on CPU, OpenCL iGPU, and Meta.
pub fn run_clamp_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "clamp_backward")?;
    cpu::ensure_float_dtype(x.dtype, "clamp_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "clamp_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "clamp_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp_backward requires at least one of min or max".into(),
        ));
    }
    match x.device() {
        Device::Cpu => {
            let out =
                cpu::elementwise::run_clamp_backward(crate::cpu_pool(), grad_out, x, min, max)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_clamp_backward(grad_out, x, min, max)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_clamp_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                min,
                max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_clamp_backward(grad_out, x, min, max)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_clamp_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                min,
                max,
            )
        }),
    }
}

/// Dispatches analytical unary backward (`Relu`, `Abs`, `Gelu`) natively on CPU, iGPU, and Meta.
pub fn run_unary_backward(
    op: UnaryOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "unary_backward")?;
    if !matches!(op, UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu) {
        return Err(FireError::InvalidArgument(format!(
            "unary_backward only supports Relu, Abs, and Gelu; got {op:?}"
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "unary_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "unary_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "unary_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_unary_backward(crate::cpu_pool(), op, grad_out, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_unary_backward(op, grad_out, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_unary_backward(
                crate::cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_unary_backward(op, grad_out, x)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_unary_backward(
                crate::cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
            )
        }),
    }
}

/// Computes FP32 tanh backward from the saved forward output on CUDA.
pub fn run_tanh_backward_from_output_cuda(
    grad_out: TensorView<'_>,
    output: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        output.device(),
        "tanh_backward_from_output",
    )?;
    let Device::Cuda(ordinal) = output.device() else {
        return Err(FireError::DeviceMismatch(
            "tanh_backward_from_output expects CUDA inputs".into(),
        ));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let grad_in = ctx.run_tanh_backward_from_output_f32(grad_out, output)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(grad_in))
}

/// Add a branch to the residual stream and produce its unweighted RMSNorm (`norm_dtype`).
pub fn run_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
    norm_dtype: DType,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    run_weighted_residual_rms768_cuda(x, branch, eps, norm_dtype, None)
}

/// Mix two residual streams using optional device scalar weights, then normalize to `norm_dtype`.
pub fn run_weighted_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
    norm_dtype: DType,
    scales: Option<[TensorView<'_>; 2]>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(x.device(), branch.device(), "residual_rms768")?;
    if let Some(pair) = scales {
        for s in pair {
            ensure_same_device(x.device(), s.device(), "residual_rms768")?;
        }
    }
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "residual_rms768 expects CUDA".into(),
        ));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let (sum, norm) = ctx.run_residual_rms768(x, branch, eps, norm_dtype, scales)?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(sum), StorageBuffer::Cuda(norm)))
}

/// Output tuple `(dx, db, dsx, dsb)` returned by [`run_weighted_residual_bwd_cuda`].
pub type WeightedResidualBwdOut = (
    Option<StorageBuffer>,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
);

/// Fused CUDA backward for weighted residual `sx * x + sb * branch` across `F32`/`F16`/`BF16`.
#[allow(clippy::too_many_arguments)]
pub fn run_weighted_residual_bwd_cuda(
    grad: TensorView<'_>,
    x: Option<TensorView<'_>>,
    branch: Option<TensorView<'_>>,
    sx: Option<TensorView<'_>>,
    sb: Option<TensorView<'_>>,
    need_dx: bool,
    need_db: bool,
    need_dsx: bool,
    need_dsb: bool,
    dx_dtype: DType,
    db_dtype: DType,
) -> FireResult<WeightedResidualBwdOut> {
    let Device::Cuda(ordinal) = grad.device() else {
        return Err(FireError::DeviceMismatch(
            "weighted_residual_bwd expects CUDA".into(),
        ));
    };
    for opt in [x, branch, sx, sb].into_iter().flatten() {
        ensure_same_device(grad.device(), opt.device(), "weighted_residual_bwd")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let (dx, db, dsx, dsb) = ctx.run_weighted_residual_bwd(
        grad, x, branch, sx, sb, need_dx, need_db, need_dsx, need_dsb, dx_dtype, db_dtype,
    )?;
    record_cuda_op(ordinal);
    Ok((
        dx.map(StorageBuffer::Cuda),
        db.map(StorageBuffer::Cuda),
        dsx.map(StorageBuffer::Cuda),
        dsb.map(StorageBuffer::Cuda),
    ))
}

/// Add a restored projection (`4 * projection`) or return its `4 * grad` gradient in `out_dtype`.
pub fn run_mlp_residual4_cuda(
    stream: TensorView<'_>,
    projection: Option<TensorView<'_>>,
    out_dtype: DType,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = stream.device() else {
        return Err(FireError::DeviceMismatch(
            "mlp_residual4 expects CUDA".into(),
        ));
    };
    if let Some(p) = projection {
        ensure_same_device(stream.device(), p.device(), "mlp_residual4")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?
        .run_mlp_residual4(stream, projection, out_dtype)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// CUDA FP16/BF16 logit softcap, or its gradient with FP32 upstream.
pub fn run_softcap15_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch("softcap15 expects CUDA".into()));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), "softcap15")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_softcap15(x, grad)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused CUDA backward for `cross_entropy(softcap15(raw_logits), targets)` returning `raw_logits` dtype gradients.
pub fn run_softcap15_ce_ext_backward_cuda(
    grad_out: TensorView<'_>,
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
    rows: usize,
    vocab: usize,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_ext_backward expects CUDA".into(),
        ));
    };
    ensure_same_device(
        raw_logits.device(),
        grad_out.device(),
        "softcap15_ce_ext_backward",
    )?;
    ensure_same_device(
        raw_logits.device(),
        targets.device(),
        "softcap15_ce_ext_backward",
    )?;
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_softcap15_ce_ext_backward_scaled(
        grad_out, raw_logits, targets, opts, rows, vocab, scale,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

fn run_scaled_relu2_cuda_with_scale(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
    scale: f32,
    op: &str,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!("{op} expects CUDA")));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), op)?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_scaled_relu2(x, grad, scale)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused scaled squared ReLU `(ReLU(x) / 2)^2`, or its VJP when `grad` is supplied.
pub fn run_scaled_relu2_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    run_scaled_relu2_cuda_with_scale(x, grad, 0.5, "scaled_relu2")
}

/// Fused squared ReLU `ReLU(x)^2`, or its VJP when `grad` is supplied.
pub fn run_relu2_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    run_scaled_relu2_cuda_with_scale(x, grad, 1.0, "relu2")
}

/// Fused CUDA `v + (scale * sigmoid(gate)) * ve` across `F32`/`F16`/`BF16`.
pub fn run_sigmoid_gated_add_fwd_cuda(
    v: TensorView<'_>,
    ve: TensorView<'_>,
    gate: TensorView<'_>,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = v.device() else {
        return Err(FireError::DeviceMismatch(
            "sigmoid_gated_add expects CUDA".into(),
        ));
    };
    ensure_same_device(v.device(), ve.device(), "sigmoid_gated_add")?;
    ensure_same_device(v.device(), gate.device(), "sigmoid_gated_add")?;
    let out =
        cuda::cuda_context_for_ordinal(ordinal)?.run_sigmoid_gated_add_fwd(v, ve, gate, scale)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused CUDA backward for `sigmoid_gated_add`, returning `(Option<dve>, Option<dgate>)`.
pub fn run_sigmoid_gated_add_bwd_cuda(
    grad_out: TensorView<'_>,
    ve: Option<TensorView<'_>>,
    gate: TensorView<'_>,
    need_dve: bool,
    need_dgate: bool,
    scale: f32,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    let Device::Cuda(ordinal) = grad_out.device() else {
        return Err(FireError::DeviceMismatch(
            "sigmoid_gated_add_bwd expects CUDA".into(),
        ));
    };
    if let Some(vev) = ve {
        ensure_same_device(grad_out.device(), vev.device(), "sigmoid_gated_add_bwd")?;
    }
    ensure_same_device(grad_out.device(), gate.device(), "sigmoid_gated_add_bwd")?;
    let (dve, dgate) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_sigmoid_gated_add_bwd(grad_out, ve, gate, need_dve, need_dgate, scale)?;
    record_cuda_op(ordinal);
    Ok((dve.map(StorageBuffer::Cuda), dgate.map(StorageBuffer::Cuda)))
}

/// Fills a strided view in-place on `Device::Igpu` with zero host fallback.
pub fn run_fill_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    val: f64,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_fill_strided(d, shape, strides, offset, dtype, val)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
/// (`F32`/`F16`/`BF16`) natively on `Device::Igpu`.
#[allow(clippy::too_many_arguments)]
pub fn run_axpy_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    rhs: TensorView<'_>,
    alpha: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), rhs.device(), "run_axpy_strided_igpu")?;
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_axpy_strided(d, shape, strides, offset, dtype, rhs, alpha)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_axpy_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Multiplies `grad` in-place by `inv_scale` in `f32` (`F32`/`F16`/`BF16`) natively on
/// `Device::Igpu` and returns `true` if any non-finite (`NaN`/`±Inf`) element is observed.
pub fn run_unscale_check_inf_igpu(
    grad: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    inv_scale: f32,
) -> FireResult<bool> {
    match grad {
        StorageBuffer::Igpu(g) => {
            let ctx = require_igpu()?;
            let (found_inf, cu, hit) =
                ctx.run_unscale_check_inf(g, shape, strides, offset, dtype, inv_scale)?;
            record_igpu_op(cu, hit);
            Ok(found_inf)
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_unscale_check_inf_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Runs broadcasted tensor or scalar comparison natively on `Device::Igpu`
/// (`op_code`: `0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`), returning a `DType::Bool` buffer.
pub fn run_compare_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    scalar: f64,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_compare_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_compare_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_compare(a, b, scalar, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted `where(cond, x, y)` natively on `Device::Igpu`.
pub fn run_where_igpu(
    cond: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if cond.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_where_igpu requires Igpu inputs, got {}",
            cond.device()
        )));
    }
    ensure_same_device(cond.device(), x.device(), "run_where_igpu")?;
    ensure_same_device(cond.device(), y.device(), "run_where_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_where(cond, x, y, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted logical ops (`0=And, 1=Or, 2=Not`) natively on `Device::Igpu`,
/// returning a `DType::Bool` buffer.
pub fn run_logical_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_logical_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_logical_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_logical(a, b, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer unary ops (`Neg`, `Abs`, `Sign`) natively on `Device::Igpu` across all 8 integer dtypes.
pub fn run_unary_int_igpu(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unary_int_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_unary(op, x)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer broadcast binary ops (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`) natively on `Device::Igpu`.
pub fn run_binary_int_igpu(
    op: crate::BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_binary_int_igpu requires Igpu inputs, got {}",
            a.device()
        )));
    }
    ensure_same_device(a.device(), b.device(), "run_binary_int_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_binary(op, a, b, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) natively on `Device::Igpu`.
pub fn run_int_reduce_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    op_code: u32,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_reduce_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_int_reduce(x, dim, keepdim, op_code, out_dtype)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs integer `min(dim)`, `max(dim)`, `argmin(dim)`, `argmax(dim)` natively on `Device::Igpu`.
pub fn run_int_extremum_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_min: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_extremum_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = if is_min {
        ctx.run_min_dim(x, dim, keepdim)?
    } else {
        ctx.run_max_dim(x, dim, keepdim)?
    };
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `any` (`is_all = false`) or `all` (`is_all = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_any_all_igpu(
    x: TensorView<'_>,
    dim: Option<usize>,
    keepdim: bool,
    is_all: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_any_all_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_any_all(x, dim, keepdim, is_all)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs `gather(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_gather_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_gather_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_gather_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_gather(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `index_select(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_index_select_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_index_select_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_index_select_igpu")?;
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_index_select(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs broadcasted `masked_fill(x, mask, value)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_masked_fill_igpu(
    x: TensorView<'_>,
    mask: TensorView<'_>,
    value: f64,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_masked_fill_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), mask.device(), "run_masked_fill_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_masked_fill(x, mask, value, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_tril_triu_igpu(
    x: TensorView<'_>,
    diagonal: isize,
    upper: bool,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_tril_triu_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_tril_triu(x, diagonal, upper)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs stable `sort` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_sort_igpu(
    x: TensorView<'_>,
    dim: usize,
    descending: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_sort_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, idxs, cu, hit) = ctx.run_sort(x, dim, descending)?;
    record_igpu_op(cu, hit);
    Ok((StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs stable `topk` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_topk_igpu(
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    largest: bool,
    sorted: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_topk_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = ctx.run_topk(x, k, dim, largest, sorted)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `unique` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_unique_igpu(
    x: TensorView<'_>,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> FireResult<(
    StorageBuffer,
    usize,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unique_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, uniq_len, inv, cnt, cu, hit) =
        ctx.run_unique(x, sorted, return_inverse, return_counts)?;
    record_igpu_op(cu, hit);
    Ok((
        StorageBuffer::Igpu(vals),
        uniq_len,
        inv.map(StorageBuffer::Igpu),
        cnt.map(StorageBuffer::Igpu),
    ))
}

fn resolve_rope_cs_strides_cpu(
    x_dims: &[usize; 4],
    cs: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<[usize; 4]> {
    let half = x_dims[3] / 2;
    let rank = cs.shape.rank();
    if rank == 0 || rank > 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must have rank 1..=4, got {}",
            cs.shape
        )));
    }
    let cs_dims = cs.shape.dims();
    let cs_strides = cs.strides.as_slice();
    if cs_dims[rank - 1] != half {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' last dim ({}) must equal head_dim/2 ({half})",
            cs_dims[rank - 1]
        )));
    }
    let mut out = [0usize; 4];
    out[3] = if half <= 1 { 0 } else { cs_strides[rank - 1] };
    let pad = 4 - rank;
    for ax in 0..3 {
        if ax < pad {
            out[ax] = 0;
        } else {
            let cs_ax = ax - pad;
            let cd = cs_dims[cs_ax];
            if cd == 1 {
                out[ax] = 0;
            } else if cd == x_dims[ax] {
                out[ax] = cs_strides[cs_ax];
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' shape {} cannot broadcast to [{}, {}, {}, {half}]",
                    cs.shape, x_dims[0], x_dims[1], x_dims[2]
                )));
            }
        }
    }
    Ok(out)
}

fn validate_rope_rms_norm_common(
    x: &TensorView<'_>,
    cos: &TensorView<'_>,
    sin: &TensorView<'_>,
    eps: f32,
    scale: f32,
    op: &str,
) -> FireResult<([usize; 4], [usize; 4], [usize; 4])> {
    cpu::ensure_float_dtype(x.dtype, op)?;
    if cos.dtype != x.dtype || sin.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch x={}, cos={}, sin={}",
            x.dtype, cos.dtype, sin.dtype
        )));
    }
    if cos.shape != sin.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: cos shape {} != sin shape {}",
            cos.shape, sin.shape
        )));
    }
    if x.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: input must be 4D, got {}",
            x.shape
        )));
    }
    let d = x.shape.dims();
    if d[3] < 2 || !d[3].is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: last dim must be positive and even, got {}",
            x.shape
        )));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: eps must be finite and >= 0, got {eps}"
        )));
    }
    if !scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: scale must be finite, got {scale}"
        )));
    }
    let dims = [d[0], d[1], d[2], d[3]];
    let c_st = resolve_rope_cs_strides_cpu(&dims, cos, op, "cos")?;
    let s_st = resolve_rope_cs_strides_cpu(&dims, sin, op, "sin")?;
    Ok((dims, c_st, s_st))
}

fn read_scalar_f64(bytes: &[u8], dtype: DType, idx: usize) -> FireResult<f64> {
    if dtype == DType::F64 {
        let start = idx
            .checked_mul(8)
            .ok_or_else(|| FireError::OutOfBounds("F64 element index overflow".into()))?;
        let end = start + 8;
        if end > bytes.len() {
            return Err(FireError::OutOfBounds("F64 read out of bounds".into()));
        }
        Ok(f64::from_le_bytes(bytes[start..end].try_into().map_err(
            |_| FireError::BackendError("F64 slice len".into()),
        )?))
    } else {
        Ok(cpu::read_float_at(bytes, dtype, idx)? as f64)
    }
}

fn write_scalar_f64(bytes: &mut [u8], dtype: DType, idx: usize, val: f64) -> FireResult<()> {
    if dtype == DType::F64 {
        let start = idx
            .checked_mul(8)
            .ok_or_else(|| FireError::OutOfBounds("F64 element index overflow".into()))?;
        let end = start + 8;
        if end > bytes.len() {
            return Err(FireError::OutOfBounds("F64 write out of bounds".into()));
        }
        bytes[start..end].copy_from_slice(&val.to_le_bytes());
        Ok(())
    } else {
        cpu::write_float_at(bytes, dtype, idx, val as f32)
    }
}

fn cpu_rope_rms_norm_fwd(
    x: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    eps: f32,
    scale: f32,
    conj: bool,
) -> FireResult<(fire_alloc::PooledCpuBuffer, fire_alloc::PooledCpuBuffer)> {
    const OP: &str = "rope_rms_norm";
    let (dims, c_st, s_st) = validate_rope_rms_norm_common(&x, &cos, &sin, eps, scale, OP)?;
    let xb = cpu::require_cpu_buf(&x)?.as_slice();
    let cb = cpu::require_cpu_buf(&cos)?.as_slice();
    let sb = cpu::require_cpu_buf(&sin)?.as_slice();
    let x_st = x.strides.as_slice();
    let rows = dims[0] * dims[1] * dims[2];
    let dim = dims[3];
    let half = dim / 2;
    let rstd_dtype = if x.dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let mut out_buf = crate::cpu_pool().alloc_zeroed(rows * dim * x.dtype.byte_size())?;
    let mut rstd_buf = crate::cpu_pool().alloc_zeroed(rows * rstd_dtype.byte_size())?;
    let out = out_buf.as_mut_slice();
    let rstd_bytes = rstd_buf.as_mut_slice();
    let sin_sign: f64 = if conj { 1.0 } else { -1.0 };
    let mut rot_row = vec![0.0f64; dim];

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let x_base = x.offset + i0 * x_st[0] + i1 * x_st[1] + i2 * x_st[2];
                let c_base = cos.offset + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin.offset + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let mut sq = 0.0f64;
                for k in 0..half {
                    let x1 = read_scalar_f64(xb, x.dtype, x_base + k * x_st[3])?;
                    let x2 = read_scalar_f64(xb, x.dtype, x_base + (k + half) * x_st[3])?;
                    let c = read_scalar_f64(cb, cos.dtype, c_base + k * c_st[3])?;
                    let s = read_scalar_f64(sb, sin.dtype, s_base + k * s_st[3])? * sin_sign;
                    let r1 = x1 * c + x2 * s;
                    let r2 = -x1 * s + x2 * c;
                    rot_row[k] = r1;
                    rot_row[k + half] = r2;
                    sq += r1 * r1 + r2 * r2;
                }
                let rstd = if x.dtype == DType::F64 {
                    1.0 / (sq / (dim as f64) + (eps as f64)).sqrt()
                } else {
                    (1.0f32 / ((sq as f32) / (dim as f32) + eps).sqrt()) as f64
                };
                write_scalar_f64(rstd_bytes, rstd_dtype, row, rstd)?;
                let eff = rstd * (scale as f64);
                let out_base = row * dim;
                for (j, &rj) in rot_row.iter().enumerate() {
                    write_scalar_f64(out, x.dtype, out_base + j, rj * eff)?;
                }
            }
        }
    }
    Ok((out_buf, rstd_buf))
}

fn cpu_rope_rms_norm_bwd(
    grad_out: TensorView<'_>,
    y: TensorView<'_>,
    rstd: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    scale: f32,
    conj: bool,
) -> FireResult<fire_alloc::PooledCpuBuffer> {
    const OP: &str = "rope_rms_norm_backward";
    let (dims, c_st, s_st) = validate_rope_rms_norm_common(&y, &cos, &sin, 0.0, scale, OP)?;
    if grad_out.shape != y.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: grad_out shape {} != y shape {}",
            grad_out.shape, y.shape
        )));
    }
    if grad_out.dtype != y.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{OP}: grad_out dtype {} != y dtype {}",
            grad_out.dtype, y.dtype
        )));
    }
    let rows = dims[0] * dims[1] * dims[2];
    if rstd.shape.checked_numel()? != rows {
        return Err(FireError::ShapeMismatch(format!(
            "{OP}: rstd numel {} != rows {rows}",
            rstd.shape
        )));
    }
    let dim = dims[3];
    let half = dim / 2;
    let mut gx_buf = crate::cpu_pool().alloc_zeroed(rows * dim * y.dtype.byte_size())?;
    if scale == 0.0 || rows == 0 {
        return Ok(gx_buf);
    }
    let gob = cpu::require_cpu_buf(&grad_out)?.as_slice();
    let yb = cpu::require_cpu_buf(&y)?.as_slice();
    let rb = cpu::require_cpu_buf(&rstd)?.as_slice();
    let cb = cpu::require_cpu_buf(&cos)?.as_slice();
    let sb = cpu::require_cpu_buf(&sin)?.as_slice();
    let go_st = grad_out.strides.as_slice();
    let y_st = y.strides.as_slice();
    let r_st = rstd.strides.as_slice();
    let gx = gx_buf.as_mut_slice();
    let sin_sign: f64 = if conj { 1.0 } else { -1.0 };
    let scale_f = scale as f64;
    let inv_scale = 1.0 / scale_f;

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let go_base = grad_out.offset + i0 * go_st[0] + i1 * go_st[1] + i2 * go_st[2];
                let y_base = y.offset + i0 * y_st[0] + i1 * y_st[1] + i2 * y_st[2];
                let c_base = cos.offset + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin.offset + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let r_idx = if rstd.shape.rank() == 3 {
                    rstd.offset + i0 * r_st[0] + i1 * r_st[1] + i2 * r_st[2]
                } else {
                    rstd.offset + row
                };
                let rstd_val = read_scalar_f64(rb, rstd.dtype, r_idx)?;
                let mut dot = 0.0f64;
                for j in 0..dim {
                    let uj = read_scalar_f64(yb, y.dtype, y_base + j * y_st[3])? * inv_scale;
                    let gyj = read_scalar_f64(gob, grad_out.dtype, go_base + j * go_st[3])?;
                    dot += gyj * uj;
                }
                let delta = dot / (dim as f64);
                let sr = scale_f * rstd_val;
                let gx_base = row * dim;
                for k in 0..half {
                    let u1 = read_scalar_f64(yb, y.dtype, y_base + k * y_st[3])? * inv_scale;
                    let u2 =
                        read_scalar_f64(yb, y.dtype, y_base + (k + half) * y_st[3])? * inv_scale;
                    let gy1 = read_scalar_f64(gob, grad_out.dtype, go_base + k * go_st[3])?;
                    let gy2 =
                        read_scalar_f64(gob, grad_out.dtype, go_base + (k + half) * go_st[3])?;
                    let gr1 = sr * (gy1 - u1 * delta);
                    let gr2 = sr * (gy2 - u2 * delta);
                    let c = read_scalar_f64(cb, cos.dtype, c_base + k * c_st[3])?;
                    let s = read_scalar_f64(sb, sin.dtype, s_base + k * s_st[3])? * sin_sign;
                    write_scalar_f64(gx, y.dtype, gx_base + k, gr1 * c - gr2 * s)?;
                    write_scalar_f64(gx, y.dtype, gx_base + k + half, gr1 * s + gr2 * c)?;
                }
            }
        }
    }
    Ok(gx_buf)
}

/// Dispatches fused half-split RoPE + unweighted RMSNorm + scale forward across CPU, CUDA, Meta,
/// and fallback GPU backends, returning `(y, rstd)`.
pub fn run_rope_rms_norm(
    x: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    eps: f32,
    scale: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(x.device(), cos.device(), "rope_rms_norm")?;
    ensure_same_device(x.device(), sin.device(), "rope_rms_norm")?;
    match x.device() {
        Device::Cpu => {
            let (out, rstd) = cpu_rope_rms_norm_fwd(x, cos, sin, eps, scale, conj)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(rstd)))
        }
        Device::Cuda(ord) if matches!(x.dtype, DType::F32 | DType::F16 | DType::BF16) => {
            ensure_discrete_gpu_ready(Device::Cuda(ord))?;
            let (out, rstd) = cuda::cuda_context_for_ordinal(ord)?
                .run_rope_rms_norm(x, cos, sin, eps, scale, conj)?;
            record_cuda_op(ord);
            Ok((StorageBuffer::Cuda(out), StorageBuffer::Cuda(rstd)))
        }
        Device::Meta => {
            let (dims, _, _) =
                validate_rope_rms_norm_common(&x, &cos, &sin, eps, scale, "rope_rms_norm")?;
            let rstd_dtype = if x.dtype == DType::F64 {
                DType::F64
            } else {
                DType::F32
            };
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(&Shape::new(&dims[..3]), rstd_dtype),
            ))
        }
        Device::Igpu => {
            let hx = host_copy_buffer(x)?;
            let hc = host_copy_buffer(cos)?;
            let hs = host_copy_buffer(sin)?;
            let (out, rstd) = cpu_rope_rms_norm_fwd(
                rebind_view(x, &hx),
                rebind_view(cos, &hc),
                rebind_view(sin, &hs),
                eps,
                scale,
                conj,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, rstd.as_slice())?,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                let hc = host_copy_buffer(cos)?;
                let hs = host_copy_buffer(sin)?;
                cpu_rope_rms_norm_fwd(
                    rebind_view(x, &hx),
                    rebind_view(cos, &hc),
                    rebind_view(sin, &hs),
                    eps,
                    scale,
                    conj,
                )
            })
        }
    }
}

/// Dispatches fused half-split RoPE + unweighted RMSNorm + scale backward across CPU, CUDA, Meta,
/// and fallback GPU backends, computing `grad_x` directly from saved `(y, rstd, cos, sin)`.
#[allow(clippy::too_many_arguments)]
pub fn run_rope_rms_norm_backward(
    grad_out: TensorView<'_>,
    y: TensorView<'_>,
    rstd: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    scale: f32,
    conj: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), y.device(), "rope_rms_norm_backward")?;
    ensure_same_device(y.device(), rstd.device(), "rope_rms_norm_backward")?;
    ensure_same_device(y.device(), cos.device(), "rope_rms_norm_backward")?;
    ensure_same_device(y.device(), sin.device(), "rope_rms_norm_backward")?;
    match y.device() {
        Device::Cpu => {
            let gx = cpu_rope_rms_norm_bwd(grad_out, y, rstd, cos, sin, scale, conj)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gx))
        }
        Device::Cuda(ord)
            if matches!(y.dtype, DType::F32 | DType::F16 | DType::BF16)
                && rstd.dtype == DType::F32 =>
        {
            ensure_discrete_gpu_ready(Device::Cuda(ord))?;
            let gx = cuda::cuda_context_for_ordinal(ord)?
                .run_rope_rms_norm_backward(grad_out, y, rstd, cos, sin, scale, conj)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(gx))
        }
        Device::Meta => {
            let _ = validate_rope_rms_norm_common(
                &y,
                &cos,
                &sin,
                0.0,
                scale,
                "rope_rms_norm_backward",
            )?;
            record_meta_op();
            Ok(meta::empty_output(y.shape, y.dtype))
        }
        Device::Igpu => {
            let hgo = host_copy_buffer(grad_out)?;
            let hy = host_copy_buffer(y)?;
            let hr = host_copy_buffer(rstd)?;
            let hc = host_copy_buffer(cos)?;
            let hs = host_copy_buffer(sin)?;
            let gx = cpu_rope_rms_norm_bwd(
                rebind_view(grad_out, &hgo),
                rebind_view(y, &hy),
                rebind_view(rstd, &hr),
                rebind_view(cos, &hc),
                rebind_view(sin, &hs),
                scale,
                conj,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hy = host_copy_buffer(y)?;
            let hr = host_copy_buffer(rstd)?;
            let hc = host_copy_buffer(cos)?;
            let hs = host_copy_buffer(sin)?;
            cpu_rope_rms_norm_bwd(
                rebind_view(grad_out, &hgo),
                rebind_view(y, &hy),
                rebind_view(rstd, &hr),
                rebind_view(cos, &hc),
                rebind_view(sin, &hs),
                scale,
                conj,
            )
        }),
    }
}

/// Single-pass CUDA forward for `cross_entropy(softcap15(raw_logits), targets)`, returning
/// `(loss_shape, loss_f32, lse_f32, valid_count_u64)`.
pub fn run_softcap15_ce_forward_cuda(
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_forward expects CUDA".into(),
        ));
    };
    ensure_same_device(
        raw_logits.device(),
        targets.device(),
        "softcap15_ce_forward",
    )?;
    let (shape, loss, lse, vc) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_softcap15_ce_forward(raw_logits, targets, opts)?;
    record_cuda_op(ordinal);
    Ok((
        shape,
        StorageBuffer::Cuda(loss),
        StorageBuffer::Cuda(lse),
        StorageBuffer::Cuda(vc),
    ))
}

/// Single-pass CUDA backward for `cross_entropy(softcap15(raw_logits), targets)` consuming
/// saved FP32 `lse` and `u64` `valid_count`.
#[allow(clippy::too_many_arguments)]
pub fn run_softcap15_ce_backward_lse_cuda(
    grad_out: TensorView<'_>,
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    lse: TensorView<'_>,
    valid_count: TensorView<'_>,
    opts: CrossEntropyOpts,
    rows: usize,
    vocab: usize,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_backward_lse expects CUDA".into(),
        ));
    };
    for v in [grad_out, targets, lse, valid_count] {
        ensure_same_device(raw_logits.device(), v.device(), "softcap15_ce_backward_lse")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_softcap15_ce_backward_lse(
        grad_out,
        raw_logits,
        targets,
        lse,
        valid_count,
        opts,
        rows,
        vocab,
        scale,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Dispatches embedding lookup with inline dtype cast (`weight.dtype -> out_dtype`),
/// running natively in a single CUDA launch when eligible.
pub fn run_embedding_cast(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(weight.device(), indices.device(), "embedding_cast")?;
    if out_dtype == weight.dtype {
        return crate::run_embedding(weight, indices);
    }
    match weight.device() {
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(weight.dtype)
                && is_discrete_gpu_native_float(out_dtype)
                && matches!(indices.dtype, DType::I32 | DType::I64) =>
        {
            let (_, _, out_shape) = cpu::fused::validate_embedding(&weight, &indices)?;
            let out = cuda::cuda_context_for_ordinal(ord)?
                .run_embedding_cast(weight, indices, out_dtype)?;
            record_cuda_op(ord);
            Ok((out_shape, StorageBuffer::Cuda(out)))
        }
        Device::Meta => {
            let (_, _, out_shape) = cpu::fused::validate_embedding(&weight, &indices)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, out_dtype)))
        }
        _ => {
            let (out_shape, buf) = crate::run_embedding(weight, indices)?;
            let out_strides = Strides::contiguous(&out_shape);
            let view = TensorView {
                buf: &buf,
                shape: &out_shape,
                strides: &out_strides,
                offset: 0,
                dtype: weight.dtype,
            };
            let cast_buf = run_cast(view, out_dtype)?;
            Ok((out_shape, cast_buf))
        }
    }
}

/// Dispatches embedding backward returning `grad_weight [vocab_size, embed_dim]` directly in
/// `out_dtype` (avoiding intermediate casts on CUDA when `out_dtype == DType::F32`).
pub fn run_embedding_backward_typed(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    vocab_size: usize,
    embed_dim: usize,
    out_dtype: DType,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        indices.device(),
        "embedding_backward_typed",
    )?;
    if out_dtype == grad_out.dtype {
        return run_embedding_backward(grad_out, indices, vocab_size, embed_dim);
    }
    cpu::ensure_float_dtype(grad_out.dtype, "embedding_backward_typed")?;
    cpu::ensure_float_dtype(out_dtype, "embedding_backward_typed")?;
    match grad_out.device() {
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(grad_out.dtype)
                && is_discrete_gpu_native_float(out_dtype)
                && matches!(indices.dtype, DType::I32 | DType::I64) =>
        {
            let out = cuda::cuda_context_for_ordinal(ord)?.run_embedding_backward_typed(
                grad_out, indices, vocab_size, embed_dim, out_dtype,
            )?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Meta => {
            let _ = cpu::fused::validate_embedding_backward(
                &grad_out, &indices, vocab_size, embed_dim,
            )?;
            record_meta_op();
            Ok(meta::empty_output(
                &Shape::new(&[vocab_size, embed_dim]),
                out_dtype,
            ))
        }
        _ => {
            if grad_out.dtype.byte_size() < out_dtype.byte_size() {
                let wide = run_cast(grad_out, out_dtype)?;
                let wide_strides = Strides::contiguous(grad_out.shape);
                let wide_view = TensorView {
                    buf: &wide,
                    shape: grad_out.shape,
                    strides: &wide_strides,
                    offset: 0,
                    dtype: out_dtype,
                };
                run_embedding_backward(wide_view, indices, vocab_size, embed_dim)
            } else {
                let buf = run_embedding_backward(grad_out, indices, vocab_size, embed_dim)?;
                let out_shape = Shape::new(&[vocab_size, embed_dim]);
                let out_strides = Strides::contiguous(&out_shape);
                let view = TensorView {
                    buf: &buf,
                    shape: &out_shape,
                    strides: &out_strides,
                    offset: 0,
                    dtype: grad_out.dtype,
                };
                run_cast(view, out_dtype)
            }
        }
    }
}

/// Fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale forward on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_rope_rms_norm_cuda(
    q: TensorView<'_>,
    k: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = q.device() else {
        return Err(FireError::DeviceMismatch(
            "qk_rope_rms_norm expects CUDA".into(),
        ));
    };
    for v in [k, cos, sin] {
        ensure_same_device(q.device(), v.device(), "qk_rope_rms_norm")?;
    }
    let (yq, yk, rq, rk) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_qk_rope_rms_norm(q, k, cos, sin, eps, scale_q, scale_k, conj)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(yq),
        StorageBuffer::Cuda(yk),
        StorageBuffer::Cuda(rq),
        StorageBuffer::Cuda(rk),
    ))
}

/// Fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale backward on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_rope_rms_norm_backward_cuda(
    gq: TensorView<'_>,
    gk: TensorView<'_>,
    yq: TensorView<'_>,
    yk: TensorView<'_>,
    rstd_q: TensorView<'_>,
    rstd_k: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    scale_q: f32,
    scale_k: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = yq.device() else {
        return Err(FireError::DeviceMismatch(
            "qk_rope_rms_norm_backward expects CUDA".into(),
        ));
    };
    for v in [gq, gk, yk, rstd_q, rstd_k, cos, sin] {
        ensure_same_device(yq.device(), v.device(), "qk_rope_rms_norm_backward")?;
    }
    let (dq, dk) = cuda::cuda_context_for_ordinal(ordinal)?.run_qk_rope_rms_norm_backward(
        gq, gk, yq, yk, rstd_q, rstd_k, cos, sin, scale_q, scale_k, conj,
    )?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(dq), StorageBuffer::Cuda(dk)))
}

/// Splits `[..., dq + dk + dv]` into contiguous `(q, k, v)` in one CUDA launch.
pub fn run_qkv_split_last_dim_cuda(
    qkv: TensorView<'_>,
    dq: usize,
    dk: usize,
    dv: usize,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = qkv.device() else {
        return Err(FireError::DeviceMismatch(
            "qkv_split_last_dim expects CUDA".into(),
        ));
    };
    let (q, k, v) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_qkv_split_last_dim(qkv, dq, dk, dv)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(q),
        StorageBuffer::Cuda(k),
        StorageBuffer::Cuda(v),
    ))
}

/// Packs optional `(gq, gk, gv)` gradients into `[rows, dq + dk + dv]` in one CUDA launch,
/// inferring `dtype` from the first present gradient view.
#[allow(clippy::too_many_arguments)]
pub fn run_qkv_pack_last_dim_cuda(
    gq: Option<TensorView<'_>>,
    gk: Option<TensorView<'_>>,
    gv: Option<TensorView<'_>>,
    rows: usize,
    dq: usize,
    dk: usize,
    dv: usize,
) -> FireResult<StorageBuffer> {
    let first = gq.or(gk).or(gv).ok_or_else(|| {
        FireError::InvalidArgument(
            "qkv_pack_last_dim expects at least one present gradient slice".into(),
        )
    })?;
    let Device::Cuda(ordinal) = first.device() else {
        return Err(FireError::DeviceMismatch(
            "qkv_pack_last_dim expects CUDA".into(),
        ));
    };
    for v in [gq, gk, gv].into_iter().flatten() {
        ensure_same_device(first.device(), v.device(), "qkv_pack_last_dim")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_qkv_pack_last_dim(
        gq,
        gk,
        gv,
        rows,
        dq,
        dk,
        dv,
        first.dtype,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Dynamically quantizes an `F32`/`F16`/`BF16` CUDA tensor into `F8E4M3Fn`/`F8E5M2` on-device,
/// returning `(fp8_out, inv_scale_f32)`.
pub fn run_fp8_quantize_cuda(
    x: TensorView<'_>,
    fp8_dtype: DType,
    transpose: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize expects CUDA".into(),
        ));
    };
    let (q, inv_scale) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_fp8_quantize(x, fp8_dtype, transpose)?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(q), StorageBuffer::Cuda(inv_scale)))
}
