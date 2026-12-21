//! Extended SDPA, concatenation, strided copy, dtype cast, and elementwise backward dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::super::{is_igpu_native_float, sdpa_opts_to_flex_args, SdpaOpts};
use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, is_discrete_gpu_native_float, run_cuda_cat,
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_pair,
    run_discrete_gpu_host_fallback_shaped, run_discrete_gpu_host_fallback_triple,
};
use crate::{
    cpu, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView, UnaryOp,
};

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
