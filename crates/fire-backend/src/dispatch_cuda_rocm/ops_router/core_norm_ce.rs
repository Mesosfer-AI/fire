use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::super::{
    as_cuda_buf, as_rocm_buf, checked_byte_len, ensure_discrete_gpu_ready,
    is_discrete_gpu_native_float, is_discrete_gpu_wave13_int, materialize_cuda_expanded,
    materialize_cuda_if_needed, run_cuda_matmul_nd, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_scalar, run_discrete_gpu_host_fallback_shaped, CudaBufView,
};
use crate::cuda::kernels_core_ext::CudaReduceOp;
use crate::dispatch_gpu_spatial_bwd;
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::{
    cpu, cpu_pool, cuda, host_copy_buffer, rebind_view, record_cuda_op, record_rocm_op,
    unsupported_device_err, BinaryOp, CrossEntropyOpts, ReduceOp, StorageBuffer, TensorView,
    UnaryOp,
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
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_argext_cuda(x, dim, keepdim, false)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            let (shape, out) = ctx.run_argext_rocm(x, dim, keepdim, false)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(out)))
        }
        dev => run_discrete_gpu_host_fallback_shaped(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
        }),
    }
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
