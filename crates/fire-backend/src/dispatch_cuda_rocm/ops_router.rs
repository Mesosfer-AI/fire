//! Core and extended discrete-GPU (`Device::Cuda` and `Device::Rocm`) op routing dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::{
    as_cuda_buf, as_rocm_buf, checked_byte_len, ensure_discrete_gpu_ready,
    is_discrete_gpu_native_float, is_discrete_gpu_wave13_int, materialize_cuda_expanded,
    materialize_cuda_if_needed, run_cuda_matmul_nd, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_scalar, run_discrete_gpu_host_fallback_shaped, CudaBufView,
};
use crate::cuda::kernels_core_ext::{
    CudaBitwiseOp, CudaReduceOp, CudaSpecialBinaryOp, CudaSpecialUnaryOp,
};
use crate::dispatch_comp_special::{SpecialBinaryOp, SpecialUnaryOp};
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::dispatch_flex_sparse::FlexScoreModKind;
use crate::dispatch_gpu_spatial_bwd;
use crate::rocm::ops_dispatch::{
    rocm_dispatch_context, RocmBitwiseOp, RocmSpecialBinaryOp, RocmSpecialUnaryOp,
};
use crate::{
    cpu, cpu_pool, cuda, host_copy_buffer, rebind_view, record_cuda_op, record_rocm_op,
    unsupported_device_err, BinaryOp, CrossEntropyOpts, FusedStep, ReduceOp, StorageBuffer,
    TensorView, UnaryOp,
};
pub(crate) fn run_cuda_or_rocm_materialize(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = view.device();
    ensure_discrete_gpu_ready(dev)?;
    let need_bytes = checked_byte_len(view.numel(), view.dtype, "materialize_contiguous")?;
    if view.is_dense_zero_offset() && view.buf.byte_len() == need_bytes {
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let src = as_cuda_buf(view.buf, "materialize_contiguous")?;
                let mut out = if need_bytes == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(need_bytes)?
                };
                ctx.copy_device_to_device(src, &mut out)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) => {
                let ctx = rocm_dispatch_context(ord)?;
                let src = as_rocm_buf(view.buf, "materialize_contiguous")?;
                let mut out = ctx.alloc_zeroed(need_bytes)?;
                ctx.copy_device_to_device(&mut out, src)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            other => return Err(unsupported_device_err(other)),
        }
    }
    dispatch_gpu_spatial_bwd::run_contiguous_copy_gpu(view)
}

pub(crate) fn run_cuda_or_rocm_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    match dev {
        Device::Cuda(ord) => {
            let cuda_ok = is_discrete_gpu_native_float(x.dtype)
                || (is_discrete_gpu_wave13_int(x.dtype)
                    && matches!(
                        op,
                        UnaryOp::Neg
                            | UnaryOp::Abs
                            | UnaryOp::Sign
                            | UnaryOp::Relu
                            | UnaryOp::Square
                    ));
            if cuda_ok {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let n = x.numel();
                let bytes = checked_byte_len(n, x.dtype, "unary")?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "unary")?;
                let mut out = if n == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(bytes)?
                };
                ctx.launch_unary(x_ref.as_buf(), &mut out, x_off, n, op, x.dtype)?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
        }
        Device::Rocm(ord) => {
            let native_ok = is_discrete_gpu_native_float(x.dtype)
                || (x.dtype == DType::I16
                    && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign));
            if x.is_contiguous() && native_ok {
                let n = x.numel();
                let bytes = checked_byte_len(n, x.dtype, "unary")?;
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "unary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_unary(x_buf, &mut out, x.offset, n, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
        }
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::elementwise::run_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_binary(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    match dev {
        Device::Cuda(ord) => {
            let cuda_ok = a.dtype == b.dtype
                && (is_discrete_gpu_native_float(a.dtype) || is_discrete_gpu_wave13_int(a.dtype));
            if cuda_ok {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                if a.shape == out_shape
                    && b.shape == out_shape
                    && a.is_contiguous()
                    && b.is_contiguous()
                {
                    let n = out_shape.checked_numel()?;
                    let bytes = checked_byte_len(n, a.dtype, "binary")?;
                    let a_buf = as_cuda_buf(a.buf, "binary")?;
                    let b_buf = as_cuda_buf(b.buf, "binary")?;
                    let mut out = if n == 0 {
                        ctx.alloc_zeroed(0)?
                    } else {
                        ctx.alloc_uninit(bytes)?
                    };
                    ctx.launch_binary_dense(
                        a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
                if out_shape.rank() <= 8 {
                    let out = ctx.run_binary_broadcast(op, a, b, out_shape)?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
                let a_exp = a.strides.expand(a.shape, out_shape)?;
                let b_exp = b.strides.expand(b.shape, out_shape)?;
                let (a_ref, a_off) =
                    materialize_cuda_expanded(&ctx, a, out_shape, &a_exp, "binary")?;
                let (b_ref, b_off) =
                    materialize_cuda_expanded(&ctx, b, out_shape, &b_exp, "binary")?;
                let n = out_shape.checked_numel()?;
                let bytes = checked_byte_len(n, a.dtype, "binary")?;
                let mut out = if n == 0 {
                    ctx.alloc_zeroed(0)?
                } else {
                    ctx.alloc_uninit(bytes)?
                };
                ctx.launch_binary_dense(
                    a_ref.as_buf(),
                    b_ref.as_buf(),
                    &mut out,
                    a_off,
                    b_off,
                    n,
                    op,
                    a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
        }
        Device::Rocm(ord) => {
            let native_ok = is_discrete_gpu_native_float(a.dtype)
                || (a.dtype == DType::I16
                    && matches!(
                        op,
                        BinaryOp::Add
                            | BinaryOp::Sub
                            | BinaryOp::Mul
                            | BinaryOp::Maximum
                            | BinaryOp::Minimum
                    ));
            if a.shape == out_shape
                && b.shape == out_shape
                && a.is_contiguous()
                && b.is_contiguous()
                && a.dtype == b.dtype
                && native_ok
            {
                let n = out_shape.numel();
                let bytes = checked_byte_len(n, a.dtype, "binary")?;
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "binary")?;
                let b_buf = as_rocm_buf(b.buf, "binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_binary_dense(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
        }
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::elementwise::run_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_reduce(
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
    let dims = x.shape.dims();
    let axis = dims[dim];
    if x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max) && axis > 0 {
        let op_code = match op {
            ReduceOp::Sum => 0u32,
            ReduceOp::Max => 2u32,
            ReduceOp::Mean | ReduceOp::Var => 0u32,
        };
        return dispatch_gpu_spatial_bwd::run_int_reduce17_gpu(
            x,
            dim,
            keepdim,
            op_code,
            DType::I16,
        );
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "reduce")?;
        match dev {
            Device::Cuda(ord) => {
                if axis == 0 && matches!(op, ReduceOp::Max) {
                    return Err(FireError::InvalidArgument(
                        "Cannot compute max over an empty dimension".into(),
                    ));
                }
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_reduce_axis(
                    x_ref.as_buf(),
                    &mut out,
                    x_off,
                    outer,
                    axis,
                    inner,
                    CudaReduceOp::from(op),
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape, StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) if x.is_contiguous() && axis > 0 => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "reduce")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_reduce_axis(x_buf, &mut out, x.offset, outer, axis, inner, op, x.dtype)?;
                record_rocm_op(ord);
                return Ok((out_shape, StorageBuffer::Rocm(out)));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_reduce(cpu_pool(), op, rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_argmax(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
    })
}

pub(crate) fn run_cuda_or_rocm_softmax(
    x: TensorView<'_>,
    dim: usize,
    log: bool,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let dims = x.shape.dims();
        let outer: usize = dims[..dim].iter().product();
        let axis = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let bytes = checked_byte_len(x.numel(), x.dtype, "softmax")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(
                    x_ref.as_buf(),
                    &mut out,
                    x_off,
                    outer,
                    axis,
                    inner,
                    log,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_contiguous() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "softmax")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_softmax(x_buf, &mut out, x.offset, outer, axis, inner, log, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::reduce::run_softmax(cpu_pool(), rebind_view(x, &hx), dim, log)
    })
}

pub(crate) fn run_cuda_or_rocm_matmul(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let out_shape = Shape::matmul_output(a.shape, b.shape)?;

    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(a.dtype) {
            return run_cuda_matmul_nd(ord, a, b);
        }
    }

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let native_dims = if a_dims.len() == 2 && b_dims.len() == 2 {
        Some((1usize, a_dims[0], a_dims[1], b_dims[1], true))
    } else if a_dims.len() == 3 && b_dims.len() == 3 && a_dims[0] == b_dims[0] {
        Some((a_dims[0], a_dims[1], a_dims[2], b_dims[2], false))
    } else {
        None
    };

    if let Some((batch, m, k, n, is_2d)) = native_dims {
        if a.is_contiguous() && b.is_contiguous() && is_discrete_gpu_native_float(a.dtype) {
            if let Device::Rocm(ord) = dev {
                let out_bytes = checked_byte_len(out_shape.numel(), a.dtype, "matmul")?;
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "matmul")?;
                let b_buf = as_rocm_buf(b.buf, "matmul")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                if is_2d
                    && a.dtype == DType::F32
                    && a.offset == 0
                    && b.offset == 0
                    && ctx.has_hipblas()
                {
                    ctx.hipblas_sgemm_row_major(a_buf, b_buf, &mut out, m, n, k, 1.0, 0.0)?;
                } else {
                    ctx.launch_matmul_tiled(
                        a_buf, b_buf, &mut out, a.offset, b.offset, batch, m, k, n, a.dtype,
                    )?;
                }
                record_rocm_op(ord);
                return Ok((out_shape, StorageBuffer::Rocm(out)));
            }
        }
    }

    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::matmul::run_matmul(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm_opt(
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "RMSNorm requires input rank >= 1".into(),
        ));
    };
    if let Some(w) = weight {
        if w.shape.dims() != [dim] {
            return Err(FireError::ShapeMismatch(format!(
                "RMSNorm weight shape {} must match last dim [{dim}]",
                w.shape
            )));
        }
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "rms_norm")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "rms_norm")?;
                let (w_ref, w_off) = match weight {
                    Some(w) => {
                        let (r, off) = materialize_cuda_if_needed(&ctx, w, "rms_norm")?;
                        (Some(r), off)
                    }
                    None => (None, 0),
                };
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_ref.as_buf(),
                    w_ref.as_ref().map(CudaBufView::as_buf),
                    &mut out,
                    x_off,
                    w_off,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_contiguous() && weight.is_none_or(|w| w.is_contiguous()) => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "rms_norm")?;
                let w_buf = weight.map(|w| as_rocm_buf(w.buf, "rms_norm")).transpose()?;
                let w_off = weight.map_or(0, |w| w.offset);
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_rms_norm(
                    x_buf, w_buf, &mut out, x.offset, w_off, rows, dim, eps, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = weight.map(host_copy_buffer).transpose()?;
        let wv = match (weight, hw.as_ref()) {
            (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
            _ => None,
        };
        cpu::fused::run_rms_norm_opt(cpu_pool(), rebind_view(x, &hx), wv, eps)
    })
}

pub(crate) fn run_cuda_or_rocm_rms_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    run_cuda_or_rocm_rms_norm_opt(x, Some(weight), eps)
}

pub(crate) fn run_cuda_or_rocm_layer_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let Some(&dim) = x.shape.dims().last() else {
        return Err(FireError::ShapeMismatch(
            "LayerNorm requires input rank >= 1".into(),
        ));
    };
    if weight.shape.dims() != [dim] || bias.shape.dims() != [dim] {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {} and bias {} must match last dim [{dim}]",
            weight.shape, bias.shape
        )));
    }
    if is_discrete_gpu_native_float(x.dtype) {
        let rows = x.numel().checked_div(dim).unwrap_or(0);
        let bytes = checked_byte_len(x.numel(), x.dtype, "layer_norm")?;
        match dev {
            Device::Cuda(ord) => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let (x_ref, x_off) = materialize_cuda_if_needed(&ctx, x, "layer_norm")?;
                let (w_ref, w_off) = materialize_cuda_if_needed(&ctx, weight, "layer_norm")?;
                let (b_ref, b_off) = materialize_cuda_if_needed(&ctx, bias, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_ref.as_buf(),
                    Some(w_ref.as_buf()),
                    Some(b_ref.as_buf()),
                    &mut out,
                    None,
                    None,
                    x_off,
                    w_off,
                    b_off,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if x.is_dense_zero_offset()
                    && weight.is_dense_zero_offset()
                    && bias.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "layer_norm")?;
                let w_buf = as_rocm_buf(weight.buf, "layer_norm")?;
                let b_buf = as_rocm_buf(bias.buf, "layer_norm")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_layer_norm(
                    x_buf,
                    Some(w_buf),
                    Some(b_buf),
                    &mut out,
                    None,
                    None,
                    rows,
                    dim,
                    eps,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(weight)?;
        let hb = host_copy_buffer(bias)?;
        cpu::fused::run_layer_norm(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(weight, &hw),
            rebind_view(bias, &hb),
            eps,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
) -> FireResult<f32> {
    let dev = logits.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(logits.dtype) && targets.dtype == DType::I32 {
            if logits.shape.rank() == 2 && logits.shape.dims()[0] == 0 {
                return Err(FireError::InvalidArgument(
                    "cross_entropy requires non-empty logits [N, V]".into(),
                ));
            }
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let opts = CrossEntropyOpts {
                ignore_index: i64::MIN,
                reduction: crate::ReductionMode::Mean,
                label_smoothing: 0.0,
            };
            let (_shape, loss_buf) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
            let raw = loss_buf.read_to_host_bytes()?;
            let val = cpu::read_float_at(&raw, logits.dtype, 0)?;
            record_cuda_op(ord);
            return Ok(val);
        }
    }
    run_discrete_gpu_host_fallback_scalar(dev, || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy(rebind_view(logits, &hl), rebind_view(targets, &ht))
    })
}

pub(crate) fn run_cuda_or_rocm_cross_entropy_backward(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<StorageBuffer> {
    let dev = logits.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(logits.dtype) && targets.dtype == DType::I32 {
            if logits.shape.rank() == 2 && logits.shape.dims()[0] == 0 {
                return Err(FireError::InvalidArgument(
                    "cross_entropy requires non-empty logits [N, V]".into(),
                ));
            }
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let scalar_shape = Shape::scalar();
            let scalar_strides = Strides::contiguous(&scalar_shape);
            let mut one_bytes = [0u8; 4];
            let elem_bytes = logits.dtype.byte_size();
            cpu::write_float_at(&mut one_bytes[..elem_bytes], logits.dtype, 0, 1.0)?;
            let go_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&one_bytes[..elem_bytes])?);
            let go_view = TensorView {
                buf: &go_sb,
                shape: &scalar_shape,
                strides: &scalar_strides,
                offset: 0,
                dtype: logits.dtype,
            };
            let opts = CrossEntropyOpts {
                ignore_index: i64::MIN,
                reduction: crate::ReductionMode::Mean,
                label_smoothing: 0.0,
            };
            let out = ctx
                .run_cross_entropy_ext_backward_scaled(go_view, logits, targets, opts, grad_loss)?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hl = host_copy_buffer(logits)?;
        let ht = host_copy_buffer(targets)?;
        cpu::fused::run_cross_entropy_backward(
            cpu_pool(),
            rebind_view(logits, &hl),
            rebind_view(targets, &ht),
            grad_loss,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_sdpa(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<StorageBuffer> {
    let dev = q.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(q.dtype) {
        let (_b, _h, _tq, _tk, d, _dv) = cpu::fused::validate_sdpa(&q, &k, &v)?;
        let score_mod = if is_causal {
            FlexScoreModKind::Causal
        } else {
            FlexScoreModKind::Noop
        };
        let scale = 1.0f32 / (d as f32).sqrt();
        let (out, _lse) = crate::dispatch_gpu_flex_sparse::cuda_rocm_flex_attention_fwd(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            score_mod.as_code(),
            scale,
            0.0,
            0,
        )?;
        return Ok(out);
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hq = host_copy_buffer(q)?;
        let hk = host_copy_buffer(k)?;
        let hv = host_copy_buffer(v)?;
        cpu::fused::run_sdpa(
            cpu_pool(),
            rebind_view(q, &hq),
            rebind_view(k, &hk),
            rebind_view(v, &hv),
            is_causal,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_embedding(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = weight.device();
    ensure_discrete_gpu_ready(dev)?;
    if let Device::Cuda(ord) = dev {
        if is_discrete_gpu_native_float(weight.dtype)
            && matches!(indices.dtype, DType::I32 | DType::I64)
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (out_shape, out) = ctx.run_embedding(weight, indices)?;
            record_cuda_op(ord);
            return Ok((out_shape, StorageBuffer::Cuda(out)));
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hw = host_copy_buffer(weight)?;
        let hi = host_copy_buffer(indices)?;
        cpu::fused::run_embedding(
            cpu_pool(),
            rebind_view(weight, &hw),
            rebind_view(indices, &hi),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_int8_linear(
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, StorageBuffer)> {
    run_discrete_gpu_host_fallback_shaped(x.device(), || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_q)?;
        let hs = host_copy_buffer(scales)?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let bias_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::fused::run_int8_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_q, &hw),
            rebind_view(scales, &hs),
            bias_view,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_precompile_fused(
    _steps: &[FusedStep],
    _num_inputs: usize,
    device: Device,
) -> FireResult<(u64, bool)> {
    ensure_discrete_gpu_ready(device)?;
    Ok((0, true))
}

pub(crate) fn run_cuda_or_rocm_fused_pointwise(
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    let out = run_discrete_gpu_host_fallback(device, || {
        let host_bufs: Vec<StorageBuffer> = inputs
            .iter()
            .map(|&v| host_copy_buffer(v))
            .collect::<FireResult<Vec<_>>>()?;
        let host_views: Vec<TensorView<'_>> = inputs
            .iter()
            .zip(&host_bufs)
            .map(|(&v, b)| rebind_view(v, b))
            .collect();
        cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, &host_views, out_shape)
    })?;
    Ok((out, 0, true))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_int4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    scales: TensorView<'_>,
    zeros: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "int4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && scales.is_contiguous()
                    && zeros.is_none_or(|z| z.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "int4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_cuda_buf(scales.buf, "int4_linear")?;
                let z_buf = zeros
                    .map(|z| as_cuda_buf(z.buf, "int4_linear"))
                    .transpose()?;
                let b_buf = bias
                    .map(|b| as_cuda_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    z_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    scales.offset,
                    zeros.map_or(0, |z| z.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    group_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if zeros.is_none()
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && scales.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "int4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "int4_linear")?;
                let s_buf = as_rocm_buf(scales.buf, "int4_linear")?;
                let b_buf = bias
                    .map(|b| as_rocm_buf(b.buf, "int4_linear"))
                    .transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_int4_linear(
                    x_buf,
                    w_buf,
                    s_buf,
                    None,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    group_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_packed)?;
        let hs = host_copy_buffer(scales)?;
        let hz = zeros.map(host_copy_buffer).transpose()?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let z_view = match (zeros, hz.as_ref()) {
            (Some(zv), Some(buf)) => Some(rebind_view(zv, buf)),
            _ => None,
        };
        let b_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::quant_adv::run_int4_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_packed, &hw),
            rebind_view(scales, &hs),
            z_view,
            b_view,
            out_features,
            in_features,
            group_size,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cuda_or_rocm_nf4_linear(
    x: TensorView<'_>,
    w_packed: TensorView<'_>,
    absmax: TensorView<'_>,
    dq_scales: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let m = x.numel().checked_div(in_features).unwrap_or(0);
    if is_discrete_gpu_native_float(x.dtype) {
        let out_bytes = checked_byte_len(out_shape.numel(), x.dtype, "nf4_linear")?;
        match dev {
            Device::Cuda(ord)
                if x.is_contiguous()
                    && w_packed.is_contiguous()
                    && absmax.is_contiguous()
                    && dq_scales.is_none_or(|d| d.is_contiguous())
                    && bias.is_none_or(|b| b.is_contiguous()) =>
            {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "nf4_linear")?;
                let w_buf = as_cuda_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_cuda_buf(absmax.buf, "nf4_linear")?;
                let dq_buf = dq_scales
                    .map(|d| as_cuda_buf(d.buf, "nf4_linear"))
                    .transpose()?;
                let b_buf = bias.map(|b| as_cuda_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    dq_buf,
                    b_buf,
                    &mut out,
                    x.offset,
                    w_packed.offset,
                    absmax.offset,
                    dq_scales.map_or(0, |d| d.offset),
                    bias.map_or(0, |b| b.offset),
                    m,
                    out_features,
                    in_features,
                    block_size,
                    dq_block_size,
                    x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord)
                if dq_scales.is_none()
                    && in_features.is_multiple_of(2)
                    && block_size > 0
                    && in_features.is_multiple_of(block_size)
                    && x.is_dense_zero_offset()
                    && w_packed.is_dense_zero_offset()
                    && absmax.is_dense_zero_offset()
                    && bias.is_none_or(|b| b.is_dense_zero_offset()) =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "nf4_linear")?;
                let w_buf = as_rocm_buf(w_packed.buf, "nf4_linear")?;
                let abs_buf = as_rocm_buf(absmax.buf, "nf4_linear")?;
                let b_buf = bias.map(|b| as_rocm_buf(b.buf, "nf4_linear")).transpose()?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_nf4_linear(
                    x_buf,
                    w_buf,
                    abs_buf,
                    b_buf,
                    &mut out,
                    m,
                    in_features,
                    out_features,
                    block_size,
                    x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let hx = host_copy_buffer(x)?;
        let hw = host_copy_buffer(w_packed)?;
        let ha = host_copy_buffer(absmax)?;
        let hd = dq_scales.map(host_copy_buffer).transpose()?;
        let hb = bias.map(host_copy_buffer).transpose()?;
        let d_view = match (dq_scales, hd.as_ref()) {
            (Some(dv), Some(buf)) => Some(rebind_view(dv, buf)),
            _ => None,
        };
        let b_view = match (bias, hb.as_ref()) {
            (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
            _ => None,
        };
        cpu::quant_adv::run_nf4_linear(
            cpu_pool(),
            rebind_view(x, &hx),
            rebind_view(w_packed, &hw),
            rebind_view(absmax, &ha),
            d_view,
            b_view,
            out_features,
            in_features,
            block_size,
            dq_block_size,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_fake_quantize_per_tensor(
    x: TensorView<'_>,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    let scale_f32 = scale as f32;
    if is_discrete_gpu_native_float(x.dtype) && scale_f32.is_finite() && scale_f32 > 0.0 {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "fake_quantize_per_tensor")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x_buf = as_cuda_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, None, x.offset, n, scale_f32, zero_point, quant_min,
                    quant_max, x.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "fake_quantize_per_tensor")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_fake_quantize_per_tensor(
                    x_buf, &mut out, n, scale_f32, zero_point, quant_min, quant_max, x.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::quant_adv::run_fake_quantize_per_tensor(
            cpu_pool(),
            rebind_view(x, &hx),
            scale,
            zero_point,
            quant_min,
            quant_max,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_cdist(
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
    spec: &cpu::comp_tensor_ops::CdistSpec,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = x1.device();
    ensure_discrete_gpu_ready(dev)?;
    let p_f32 = p as f32;
    let p_f32_valid = !p_f32.is_nan()
        && p_f32 >= 0.0
        && (p.is_infinite() == p_f32.is_infinite())
        && (p == 0.0 || p_f32 > 0.0);
    let no_batch_broadcast = spec.b1_shape == spec.out_batch && spec.b2_shape == spec.out_batch;
    if is_discrete_gpu_native_float(x1.dtype) && p_f32_valid && no_batch_broadcast {
        let out_bytes = checked_byte_len(spec.out_shape.numel(), x1.dtype, "cdist")?;
        match dev {
            Device::Cuda(ord) if x1.is_contiguous() && x2.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let x1_buf = as_cuda_buf(x1.buf, "cdist")?;
                let x2_buf = as_cuda_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    x1.offset,
                    x2.offset,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_cuda_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Cuda(out)));
            }
            Device::Rocm(ord) if x1.is_dense_zero_offset() && x2.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x1_buf = as_rocm_buf(x1.buf, "cdist")?;
                let x2_buf = as_rocm_buf(x2.buf, "cdist")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_cdist(
                    x1_buf,
                    x2_buf,
                    &mut out,
                    spec.batch_numel,
                    spec.p_rows,
                    spec.r_rows,
                    spec.m_cols,
                    p_f32,
                    x1.dtype,
                )?;
                record_rocm_op(ord);
                return Ok((spec.out_shape.clone(), StorageBuffer::Rocm(out)));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let h1 = host_copy_buffer(x1)?;
        let h2 = host_copy_buffer(x2)?;
        cpu::comp_tensor_ops::run_cdist(cpu_pool(), rebind_view(x1, &h1), rebind_view(x2, &h2), p)
    })
}

pub(crate) fn run_cuda_or_rocm_searchsorted(
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
    spec: &cpu::comp_tensor_ops::SearchsortedSpec,
) -> FireResult<StorageBuffer> {
    let dev = boundaries.device();
    ensure_discrete_gpu_ready(dev)?;
    if out_int32
        && boundaries.dtype == values.dtype
        && is_discrete_gpu_native_float(boundaries.dtype)
    {
        let out_bytes = checked_byte_len(values.numel(), DType::I32, "searchsorted")?;
        let sorted_rows = if spec.boundaries_is_1d {
            1
        } else {
            spec.num_rows
        };
        match dev {
            Device::Cuda(ord) if boundaries.is_contiguous() && values.is_contiguous() => {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let s_buf = as_cuda_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_cuda_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    boundaries.offset,
                    values.offset,
                    spec.num_rows,
                    sorted_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    right,
                    boundaries.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(StorageBuffer::Cuda(out));
            }
            Device::Rocm(ord)
                if boundaries.is_dense_zero_offset() && values.is_dense_zero_offset() =>
            {
                let ctx = rocm_dispatch_context(ord)?;
                let s_buf = as_rocm_buf(boundaries.buf, "searchsorted")?;
                let v_buf = as_rocm_buf(values.buf, "searchsorted")?;
                let mut out = ctx.alloc_zeroed(out_bytes)?;
                ctx.launch_searchsorted(
                    s_buf,
                    v_buf,
                    &mut out,
                    spec.num_rows,
                    spec.seq_len,
                    spec.vals_per_row,
                    spec.boundaries_is_1d,
                    right,
                    boundaries.dtype,
                )?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hb = host_copy_buffer(boundaries)?;
        let hv = host_copy_buffer(values)?;
        cpu::comp_tensor_ops::run_searchsorted(
            cpu_pool(),
            rebind_view(boundaries, &hb),
            rebind_view(values, &hv),
            right,
            out_int32,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_special_unary(
    op: SpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_unary")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let cu_op = match op {
                    SpecialUnaryOp::Entr => Some(CudaSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Expit => Some(CudaSpecialUnaryOp::Expit),
                    SpecialUnaryOp::Exp2 => Some(CudaSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(CudaSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(CudaSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(CudaSpecialUnaryOp::BesselI0),
                    SpecialUnaryOp::I1 => Some(CudaSpecialUnaryOp::BesselI1),
                    SpecialUnaryOp::BesselJ0 => Some(CudaSpecialUnaryOp::BesselJ0),
                    SpecialUnaryOp::BesselJ1 => Some(CudaSpecialUnaryOp::BesselJ1),
                    _ => None,
                };
                if let Some(cu_op) = cu_op {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, x.offset, n, cu_op, 0.0, x.dtype)?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if x.is_dense_zero_offset() => {
                let rocm_op = match op {
                    SpecialUnaryOp::Entr => Some(RocmSpecialUnaryOp::Entr),
                    SpecialUnaryOp::Exp2 => Some(RocmSpecialUnaryOp::Exp2),
                    SpecialUnaryOp::Ndtr => Some(RocmSpecialUnaryOp::Ndtr),
                    SpecialUnaryOp::Sinc => Some(RocmSpecialUnaryOp::Sinc),
                    SpecialUnaryOp::I0 => Some(RocmSpecialUnaryOp::I0),
                    _ => None,
                };
                if let Some(rocm_op) = rocm_op {
                    let ctx = rocm_dispatch_context(ord)?;
                    let x_buf = as_rocm_buf(x.buf, "special_unary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(x_buf, &mut out, n, rocm_op, x.dtype)?;
                    record_rocm_op(ord);
                    return Ok(StorageBuffer::Rocm(out));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_unary(cpu_pool(), op, rebind_view(x, &hx))
    })
}

pub(crate) fn run_cuda_or_rocm_special_logit(
    x: TensorView<'_>,
    eps: Option<f64>,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    ensure_discrete_gpu_ready(dev)?;
    if is_discrete_gpu_native_float(x.dtype) {
        let n = x.numel();
        let bytes = checked_byte_len(n, x.dtype, "special_logit")?;
        match dev {
            Device::Cuda(ord) if x.is_contiguous() => {
                let param_opt = match eps {
                    None => Some(-1.0f32),
                    Some(e) => {
                        let e32 = e as f32;
                        (e32.is_finite() && (0.0..=0.5).contains(&e32) && (e == 0.0 || e32 > 0.0))
                            .then_some(e32)
                    }
                };
                if let Some(param) = param_opt {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let x_buf = as_cuda_buf(x.buf, "special_logit")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_special_unary(
                        x_buf,
                        &mut out,
                        x.offset,
                        n,
                        CudaSpecialUnaryOp::Logit,
                        param,
                        x.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok(StorageBuffer::Cuda(out));
                }
            }
            Device::Rocm(ord) if eps.is_none() && x.is_dense_zero_offset() => {
                let ctx = rocm_dispatch_context(ord)?;
                let x_buf = as_rocm_buf(x.buf, "special_logit")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_unary(x_buf, &mut out, n, RocmSpecialUnaryOp::Logit, x.dtype)?;
                record_rocm_op(ord);
                return Ok(StorageBuffer::Rocm(out));
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu::special_ops::run_special_logit(cpu_pool(), rebind_view(x, &hx), eps)
    })
}

/// Runs native broadcast elementwise `pow(a, b)` on `Device::Cuda(ord)` (`F32`/`F16`/`BF16`,
/// zero host fallback).
pub(crate) fn run_cuda_pow(
    ord: usize,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let dev = Device::Cuda(ord);
    ensure_discrete_gpu_ready(dev)?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "run_pow_cuda dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if !is_discrete_gpu_native_float(a.dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "run_pow_cuda requires F32, F16, or BF16 on CUDA, got {}",
            a.dtype
        )));
    }
    let a_exp = a.strides.expand(a.shape, out_shape)?;
    let b_exp = b.strides.expand(b.shape, out_shape)?;
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let n = out_shape.checked_numel()?;
    let bytes = checked_byte_len(n, a.dtype, "run_pow_cuda")?;
    if n == 0 {
        let out = ctx.alloc_zeroed(0)?;
        record_cuda_op(ord);
        return Ok(StorageBuffer::Cuda(out));
    }
    let (a_ref, a_off) = materialize_cuda_expanded(&ctx, a, out_shape, &a_exp, "run_pow_cuda")?;
    let (b_ref, b_off) = materialize_cuda_expanded(&ctx, b, out_shape, &b_exp, "run_pow_cuda")?;
    let mut out = ctx.alloc_zeroed(bytes)?;
    ctx.launch_special_binary(
        a_ref.as_buf(),
        b_ref.as_buf(),
        &mut out,
        a_off,
        b_off,
        n,
        CudaSpecialBinaryOp::Pow,
        a.dtype,
    )?;
    record_cuda_op(ord);
    Ok(StorageBuffer::Cuda(out))
}

/// Attempts a native discrete GPU `launch_special_binary` for dense same-shape `F32`/`F16`/`BF16`.
/// Returns `Ok(Some(buf))` on native execution, `Ok(None)` when caller should fall back to CPU.
pub(crate) fn try_cuda_or_rocm_special_binary(
    cu_op: Option<CudaSpecialBinaryOp>,
    rocm_op: Option<RocmSpecialBinaryOp>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<Option<StorageBuffer>> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape != out_shape || b.shape != out_shape || !is_discrete_gpu_native_float(a.dtype) {
        return Ok(None);
    }
    let n = out_shape.numel();
    let bytes = checked_byte_len(n, a.dtype, "special_binary")?;
    match dev {
        Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() => {
            if let Some(op) = cu_op {
                let ctx = cuda::cuda_context_for_ordinal(ord)?;
                let a_buf = as_cuda_buf(a.buf, "special_binary")?;
                let b_buf = as_cuda_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(
                    a_buf, b_buf, &mut out, a.offset, b.offset, n, op, a.dtype,
                )?;
                record_cuda_op(ord);
                return Ok(Some(StorageBuffer::Cuda(out)));
            }
            Ok(None)
        }
        Device::Rocm(ord) if a.is_dense_zero_offset() && b.is_dense_zero_offset() => {
            if let Some(op) = rocm_op {
                let ctx = rocm_dispatch_context(ord)?;
                let a_buf = as_rocm_buf(a.buf, "special_binary")?;
                let b_buf = as_rocm_buf(b.buf, "special_binary")?;
                let mut out = ctx.alloc_zeroed(bytes)?;
                ctx.launch_special_binary(a_buf, b_buf, &mut out, n, op, a.dtype)?;
                record_rocm_op(ord);
                return Ok(Some(StorageBuffer::Rocm(out)));
            }
            Ok(None)
        }
        Device::Cuda(_) | Device::Rocm(_) => Ok(None),
        other => Err(unsupported_device_err(other)),
    }
}

pub(crate) fn run_cuda_or_rocm_special_binary(
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let (cu_op, rocm_op) = match op {
        SpecialBinaryOp::Xlogy => (
            Some(CudaSpecialBinaryOp::Xlogy),
            Some(RocmSpecialBinaryOp::Xlogy),
        ),
        SpecialBinaryOp::Xlog1py => (
            Some(CudaSpecialBinaryOp::Xlog1py),
            Some(RocmSpecialBinaryOp::Xlog1py),
        ),
        SpecialBinaryOp::Gammainc | SpecialBinaryOp::Gammaincc | SpecialBinaryOp::Zeta => {
            (None, None)
        }
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok(out);
    }
    run_discrete_gpu_host_fallback(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::special_ops::run_special_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
            out_shape,
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_float_binary(
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let (cu_op, rocm_op) = match op {
        CompFloatBinaryOp::Hypot => (
            Some(CudaSpecialBinaryOp::Hypot),
            Some(RocmSpecialBinaryOp::Hypot),
        ),
        CompFloatBinaryOp::Copysign => (
            Some(CudaSpecialBinaryOp::Copysign),
            Some(RocmSpecialBinaryOp::Copysign),
        ),
        CompFloatBinaryOp::Nextafter | CompFloatBinaryOp::Heaviside => (None, None),
    };
    if let Some(out) = try_cuda_or_rocm_special_binary(cu_op, rocm_op, a, b, out_shape)? {
        return Ok((out_shape.clone(), out));
    }
    run_discrete_gpu_host_fallback_shaped(a.device(), || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_float_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_comp_int_binary(
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<(Shape, StorageBuffer)> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    if a.shape == out_shape && b.shape == out_shape {
        let n = out_shape.numel();
        let bytes = checked_byte_len(n, a.dtype, "comp_int_binary")?;
        match dev {
            Device::Cuda(ord) if a.is_contiguous() && b.is_contiguous() && a.dtype == b.dtype => {
                let cu_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(CudaBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(CudaBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(CudaBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(CudaBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(CudaBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(cu_op), true) = (cu_op, dtype_ok) {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let a_buf = as_cuda_buf(a.buf, "comp_int_binary")?;
                    let b_buf = as_cuda_buf(b.buf, "comp_int_binary")?;
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(
                        a_buf,
                        Some(b_buf),
                        &mut out,
                        a.offset,
                        b.offset,
                        n,
                        cu_op,
                        a.dtype,
                    )?;
                    record_cuda_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Cuda(out)));
                }
            }
            Device::Rocm(ord) if a.dtype == b.dtype => {
                let rocm_op = match op {
                    CompIntBinaryOp::BitwiseAnd => Some(RocmBitwiseOp::And),
                    CompIntBinaryOp::BitwiseOr => Some(RocmBitwiseOp::Or),
                    CompIntBinaryOp::BitwiseXor => Some(RocmBitwiseOp::Xor),
                    CompIntBinaryOp::BitwiseLeftShift => Some(RocmBitwiseOp::LeftShift),
                    CompIntBinaryOp::BitwiseRightShift => Some(RocmBitwiseOp::RightShift),
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => None,
                };
                let dtype_ok = match op {
                    CompIntBinaryOp::BitwiseAnd
                    | CompIntBinaryOp::BitwiseOr
                    | CompIntBinaryOp::BitwiseXor => {
                        is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool
                    }
                    CompIntBinaryOp::BitwiseLeftShift | CompIntBinaryOp::BitwiseRightShift => {
                        is_discrete_gpu_wave13_int(a.dtype)
                    }
                    CompIntBinaryOp::Gcd | CompIntBinaryOp::Lcm => false,
                };
                if let (Some(rocm_op), true) = (rocm_op, dtype_ok) {
                    let ctx = rocm_dispatch_context(ord)?;
                    let a_owned = (!a.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(a))
                        .transpose()?;
                    let b_owned = (!b.is_dense_zero_offset())
                        .then(|| ctx.run_contiguous_copy(b))
                        .transpose()?;
                    let a_buf = match a_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(a.buf, "comp_int_binary")?,
                    };
                    let b_buf = match b_owned.as_ref() {
                        Some(buf) => buf,
                        None => as_rocm_buf(b.buf, "comp_int_binary")?,
                    };
                    let mut out = ctx.alloc_zeroed(bytes)?;
                    ctx.launch_bitwise_int(a_buf, Some(b_buf), &mut out, n, rocm_op, a.dtype)?;
                    record_rocm_op(ord);
                    return Ok((out_shape.clone(), StorageBuffer::Rocm(out)));
                }
            }
            Device::Cuda(_) | Device::Rocm(_) => {}
            other => return Err(unsupported_device_err(other)),
        }
    }
    run_discrete_gpu_host_fallback_shaped(dev, || {
        let ha = host_copy_buffer(a)?;
        let hb = host_copy_buffer(b)?;
        cpu::comp_tensor_ops::run_comp_int_binary(
            cpu_pool(),
            op,
            rebind_view(a, &ha),
            rebind_view(b, &hb),
        )
    })
}

pub(crate) fn run_cuda_or_rocm_bitwise_not(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    let dev = a.device();
    ensure_discrete_gpu_ready(dev)?;
    let n = a.numel();
    let bytes = checked_byte_len(n, a.dtype, "bitwise_not")?;
    match dev {
        Device::Cuda(ord)
            if a.is_contiguous()
                && (is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let a_buf = as_cuda_buf(a.buf, "bitwise_not")?;
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(
                a_buf,
                None,
                &mut out,
                a.offset,
                0,
                n,
                CudaBitwiseOp::Not,
                a.dtype,
            )?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
        Device::Rocm(ord) if is_discrete_gpu_wave13_int(a.dtype) || a.dtype == DType::Bool => {
            let ctx = rocm_dispatch_context(ord)?;
            let a_owned = (!a.is_dense_zero_offset())
                .then(|| ctx.run_contiguous_copy(a))
                .transpose()?;
            let a_buf = match a_owned.as_ref() {
                Some(buf) => buf,
                None => as_rocm_buf(a.buf, "bitwise_not")?,
            };
            let mut out = ctx.alloc_zeroed(bytes)?;
            ctx.launch_bitwise_int(a_buf, None, &mut out, n, RocmBitwiseOp::Not, a.dtype)?;
            record_rocm_op(ord);
            return Ok(StorageBuffer::Rocm(out));
        }
        Device::Cuda(_) | Device::Rocm(_) => {}
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let ha = host_copy_buffer(a)?;
        cpu::comp_tensor_ops::run_bitwise_not(cpu_pool(), rebind_view(a, &ha))
    })
}
