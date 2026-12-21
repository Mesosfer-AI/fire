//! Normalization, embedding, extended cross-entropy, and fused RoPE-RMSNorm dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::super::{is_igpu_native_float, CrossEntropyOpts, ReductionMode};
use super::sdpa_cat_cast::run_cast;
use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, is_discrete_gpu_native_float, run_cuda_or_rocm_rms_norm_opt,
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_pair,
    run_discrete_gpu_host_fallback_scalar, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_triple, run_discrete_gpu_host_fallback_with,
    upload_to_discrete_gpu,
};
use crate::{
    cpu, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView,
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
