#![forbid(unsafe_code)]
//! Wave 13 unified native discrete-GPU (`Device::Cuda` and `Device::Rocm`) dispatch wrappers.
//!
//! Routes all 6 Wave 13 spatial/vision backward & sliding-window ops (`conv3d_backward`,
//! `conv_transpose2d_backward`, `unfold_im2col`, `fold_col2im`, `adaptive_avg_pool2d_backward`,
//! `adaptive_max_pool2d_backward`) plus 17-dtype native `cast`, `contiguous_copy`, integer
//! compare/reduce, `where`, and `gather` directly to `CudaContext::run_*` and `RocmContext::run_*`
//! kernels, recording `record_cuda_op` / `record_rocm_op` with `cpu_fallback_ops == 0` (never
//! touching `record_fallback_op()`).

use fire_types::{DType, Device, FireResult, Shape};

use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::spatial_ext::{Conv3dParams, ConvTranspose2dParams};
use crate::cuda::CudaContext;
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::rocm::RocmContext;
use crate::{
    cuda, ensure_same_device, record_cuda_op, record_rocm_op, unsupported_device_err,
    StorageBuffer, TensorView,
};

/// Returns `true` for all 6 floating-point dtypes supported natively by Wave 13 CUDA/ROCm kernels
/// (`F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, and `F64`).
#[inline]
pub(crate) fn is_wave13_native_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 | DType::F64
    )
}

#[inline]
fn run_cuda_wave13<T>(ord: usize, f: impl FnOnce(&CudaContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let out = f(&ctx)?;
    record_cuda_op(ord);
    Ok(out)
}

#[inline]
fn run_rocm_wave13<T>(ord: usize, f: impl FnOnce(&RocmContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = rocm_dispatch_context(ord)?;
    let out = f(&ctx)?;
    record_rocm_op(ord);
    Ok(out)
}

// ============================================================================
// 1. Conv3d Backward (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `conv3d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_conv3d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    run_cuda_wave13(ord, |ctx| {
        let (gx, gw, gb) = ctx.run_conv3d_backward(grad_out, x, w, has_bias, params)?;
        Ok((
            StorageBuffer::Cuda(gx),
            StorageBuffer::Cuda(gw),
            gb.map(StorageBuffer::Cuda),
        ))
    })
}

/// Native ROCm `conv3d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_conv3d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    run_rocm_wave13(ord, |ctx| {
        let (gx, gw, gb) = ctx.run_conv3d_backward(grad_out, x, w, has_bias, params)?;
        Ok((
            StorageBuffer::Rocm(gx),
            StorageBuffer::Rocm(gw),
            gb.map(StorageBuffer::Rocm),
        ))
    })
}

/// Unified native discrete-GPU `conv3d_backward` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_conv3d_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv3d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv3d_backward")?;
    match x.device() {
        Device::Cuda(ord) => cuda_conv3d_backward(ord, grad_out, x, w, has_bias, params),
        Device::Rocm(ord) => rocm_conv3d_backward(ord, grad_out, x, w, has_bias, params),
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `conv3d_backward` (`cpu_fallback_ops == 0`).
pub fn try_run_conv3d_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> Option<FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)>> {
    if !is_wave13_native_float(x.dtype) {
        return None;
    }
    if !matches!(x.device(), Device::Cuda(_) | Device::Rocm(_))
        && !matches!(grad_out.device(), Device::Cuda(_) | Device::Rocm(_))
        && !matches!(w.device(), Device::Cuda(_) | Device::Rocm(_))
    {
        return None;
    }
    if let Err(err) = ensure_same_device(grad_out.device(), x.device(), "conv3d_backward")
        .and_then(|()| ensure_same_device(x.device(), w.device(), "conv3d_backward"))
    {
        return Some(Err(err));
    }
    match x.device() {
        Device::Cuda(ord) => Some(cuda_conv3d_backward(ord, grad_out, x, w, has_bias, params)),
        Device::Rocm(ord) => Some(rocm_conv3d_backward(ord, grad_out, x, w, has_bias, params)),
        _ => None,
    }
}

// ============================================================================
// 2. ConvTranspose2d Backward (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `conv_transpose2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_conv_transpose2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    run_cuda_wave13(ord, |ctx| {
        let (gx, gw, gb) = ctx.run_conv_transpose2d_backward(grad_out, x, w, has_bias, params)?;
        Ok((
            StorageBuffer::Cuda(gx),
            StorageBuffer::Cuda(gw),
            gb.map(StorageBuffer::Cuda),
        ))
    })
}

/// Native ROCm `conv_transpose2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_conv_transpose2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    run_rocm_wave13(ord, |ctx| {
        let (gx, gw, gb) = ctx.run_conv_transpose2d_backward(grad_out, x, w, has_bias, params)?;
        Ok((
            StorageBuffer::Rocm(gx),
            StorageBuffer::Rocm(gw),
            gb.map(StorageBuffer::Rocm),
        ))
    })
}

/// Unified native discrete-GPU `conv_transpose2d_backward` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_conv_transpose2d_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose2d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose2d_backward")?;
    match x.device() {
        Device::Cuda(ord) => cuda_conv_transpose2d_backward(ord, grad_out, x, w, has_bias, params),
        Device::Rocm(ord) => rocm_conv_transpose2d_backward(ord, grad_out, x, w, has_bias, params),
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `conv_transpose2d_backward` (`cpu_fallback_ops == 0`).
pub fn try_run_conv_transpose2d_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> Option<FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)>> {
    if !is_wave13_native_float(x.dtype) {
        return None;
    }
    if !matches!(x.device(), Device::Cuda(_) | Device::Rocm(_))
        && !matches!(grad_out.device(), Device::Cuda(_) | Device::Rocm(_))
        && !matches!(w.device(), Device::Cuda(_) | Device::Rocm(_))
    {
        return None;
    }
    if let Err(err) = ensure_same_device(grad_out.device(), x.device(), "conv_transpose2d_backward")
        .and_then(|()| ensure_same_device(x.device(), w.device(), "conv_transpose2d_backward"))
    {
        return Some(Err(err));
    }
    match x.device() {
        Device::Cuda(ord) => Some(cuda_conv_transpose2d_backward(
            ord, grad_out, x, w, has_bias, params,
        )),
        Device::Rocm(ord) => Some(rocm_conv_transpose2d_backward(
            ord, grad_out, x, w, has_bias, params,
        )),
        _ => None,
    }
}

// ============================================================================
// 3. Im2Col Unfold 2D (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `unfold_im2col` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_unfold_im2col(
    ord: usize,
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    run_cuda_wave13(ord, |ctx| {
        let (shape, out) = ctx.run_im2col_unfold2d(x, kernel_size, dilation, padding, stride)?;
        Ok((shape, StorageBuffer::Cuda(out)))
    })
}

/// Native ROCm `unfold_im2col` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_unfold_im2col(
    ord: usize,
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    run_rocm_wave13(ord, |ctx| {
        let (shape, out) = ctx.run_im2col_unfold2d(x, kernel_size, dilation, padding, stride)?;
        Ok((shape, StorageBuffer::Rocm(out)))
    })
}

/// Unified native discrete-GPU `unfold_im2col` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_unfold_im2col_gpu(
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cuda(ord) => cuda_unfold_im2col(ord, x, kernel_size, dilation, padding, stride),
        Device::Rocm(ord) => rocm_unfold_im2col(ord, x, kernel_size, dilation, padding, stride),
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `unfold_im2col` (`cpu_fallback_ops == 0`).
pub fn try_run_unfold_im2col_gpu(
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> Option<FireResult<(Shape, StorageBuffer)>> {
    if !is_wave13_native_float(x.dtype) {
        return None;
    }
    match x.device() {
        Device::Cuda(ord) => Some(cuda_unfold_im2col(
            ord,
            x,
            kernel_size,
            dilation,
            padding,
            stride,
        )),
        Device::Rocm(ord) => Some(rocm_unfold_im2col(
            ord,
            x,
            kernel_size,
            dilation,
            padding,
            stride,
        )),
        _ => None,
    }
}

// ============================================================================
// 4. Col2Im Fold 2D (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `fold_col2im` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_fold_col2im(
    ord: usize,
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    run_cuda_wave13(ord, |ctx| {
        let (shape, out) =
            ctx.run_col2im_fold2d(x, output_size, kernel_size, dilation, padding, stride)?;
        Ok((shape, StorageBuffer::Cuda(out)))
    })
}

/// Native ROCm `fold_col2im` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_fold_col2im(
    ord: usize,
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    run_rocm_wave13(ord, |ctx| {
        let (shape, out) =
            ctx.run_col2im_fold2d(x, output_size, kernel_size, dilation, padding, stride)?;
        Ok((shape, StorageBuffer::Rocm(out)))
    })
}

/// Unified native discrete-GPU `fold_col2im` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_fold_col2im_gpu(
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cuda(ord) => {
            cuda_fold_col2im(ord, x, output_size, kernel_size, dilation, padding, stride)
        }
        Device::Rocm(ord) => {
            rocm_fold_col2im(ord, x, output_size, kernel_size, dilation, padding, stride)
        }
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `fold_col2im` (`cpu_fallback_ops == 0`).
pub fn try_run_fold_col2im_gpu(
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> Option<FireResult<(Shape, StorageBuffer)>> {
    if !is_wave13_native_float(x.dtype) {
        return None;
    }
    match x.device() {
        Device::Cuda(ord) => Some(cuda_fold_col2im(
            ord,
            x,
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
        )),
        Device::Rocm(ord) => Some(rocm_fold_col2im(
            ord,
            x,
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
        )),
        _ => None,
    }
}

// ============================================================================
// 5. Adaptive Avg Pool 2D Backward (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `adaptive_avg_pool2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_adaptive_avg_pool2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    run_cuda_wave13(ord, |ctx| {
        Ok(StorageBuffer::Cuda(
            ctx.run_adaptive_avg_pool2d_backward(grad_out, in_shape)?,
        ))
    })
}

/// Native ROCm `adaptive_avg_pool2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_adaptive_avg_pool2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    run_rocm_wave13(ord, |ctx| {
        Ok(StorageBuffer::Rocm(
            ctx.run_adaptive_avg_pool2d_backward(grad_out, in_shape)?,
        ))
    })
}

/// Unified native discrete-GPU `adaptive_avg_pool2d_backward` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_adaptive_avg_pool2d_backward_gpu(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cuda(ord) => cuda_adaptive_avg_pool2d_backward(ord, grad_out, in_shape),
        Device::Rocm(ord) => rocm_adaptive_avg_pool2d_backward(ord, grad_out, in_shape),
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `adaptive_avg_pool2d_backward` (`cpu_fallback_ops == 0`).
pub fn try_run_adaptive_avg_pool2d_backward_gpu(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> Option<FireResult<StorageBuffer>> {
    if !is_wave13_native_float(grad_out.dtype) {
        return None;
    }
    match grad_out.device() {
        Device::Cuda(ord) => Some(cuda_adaptive_avg_pool2d_backward(ord, grad_out, in_shape)),
        Device::Rocm(ord) => Some(rocm_adaptive_avg_pool2d_backward(ord, grad_out, in_shape)),
        _ => None,
    }
}

// ============================================================================
// 6. Adaptive Max Pool 2D Backward (Native Zero-Fallback CUDA & ROCm)
// ============================================================================

/// Native CUDA `adaptive_max_pool2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_adaptive_max_pool2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    run_cuda_wave13(ord, |ctx| {
        Ok(StorageBuffer::Cuda(ctx.run_adaptive_max_pool2d_backward(
            grad_out, indices, in_shape,
        )?))
    })
}

/// Native ROCm `adaptive_max_pool2d_backward` launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_adaptive_max_pool2d_backward(
    ord: usize,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    run_rocm_wave13(ord, |ctx| {
        Ok(StorageBuffer::Rocm(ctx.run_adaptive_max_pool2d_backward(
            grad_out, indices, in_shape,
        )?))
    })
}

/// Unified native discrete-GPU `adaptive_max_pool2d_backward` dispatcher (`cpu_fallback_ops == 0`).
pub fn run_adaptive_max_pool2d_backward_gpu(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        indices.device(),
        "adaptive_max_pool2d_backward",
    )?;
    match grad_out.device() {
        Device::Cuda(ord) => cuda_adaptive_max_pool2d_backward(ord, grad_out, indices, in_shape),
        Device::Rocm(ord) => rocm_adaptive_max_pool2d_backward(ord, grad_out, indices, in_shape),
        other => Err(unsupported_device_err(other)),
    }
}

/// Optional native discrete-GPU hook for `adaptive_max_pool2d_backward` (`cpu_fallback_ops == 0`).
pub fn try_run_adaptive_max_pool2d_backward_gpu(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> Option<FireResult<StorageBuffer>> {
    if !is_wave13_native_float(grad_out.dtype) || indices.dtype != DType::I32 {
        return None;
    }
    if !matches!(grad_out.device(), Device::Cuda(_) | Device::Rocm(_))
        && !matches!(indices.device(), Device::Cuda(_) | Device::Rocm(_))
    {
        return None;
    }
    if let Err(err) = ensure_same_device(
        grad_out.device(),
        indices.device(),
        "adaptive_max_pool2d_backward",
    ) {
        return Some(Err(err));
    }
    match grad_out.device() {
        Device::Cuda(ord) => Some(cuda_adaptive_max_pool2d_backward(
            ord, grad_out, indices, in_shape,
        )),
        Device::Rocm(ord) => Some(rocm_adaptive_max_pool2d_backward(
            ord, grad_out, indices, in_shape,
        )),
        _ => None,
    }
}

// ============================================================================
// 7. Native 17-DType Cast, Contiguous Copy, & Integer/Indexing Primitives
// ============================================================================

/// Native CUDA 17×17 dtype cast launcher (`cpu_fallback_ops == 0`).
pub(crate) fn cuda_cast(
    ord: usize,
    x: TensorView<'_>,
    dst_dtype: DType,
) -> FireResult<StorageBuffer> {
    run_cuda_wave13(ord, |ctx| {
        Ok(StorageBuffer::Cuda(ctx.run_cast_dtype(x, dst_dtype)?))
    })
}

/// Native ROCm 17×17 dtype cast launcher (`cpu_fallback_ops == 0`).
pub(crate) fn rocm_cast(
    ord: usize,
    x: TensorView<'_>,
    dst_dtype: DType,
) -> FireResult<StorageBuffer> {
    run_rocm_wave13(ord, |ctx| {
        Ok(StorageBuffer::Rocm(ctx.run_cast_dtype(x, dst_dtype)?))
    })
}

/// Unified native discrete-GPU 17×17 dtype cast dispatcher (`cpu_fallback_ops == 0`).
pub fn run_cast_gpu(x: TensorView<'_>, dst_dtype: DType) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => cuda_cast(ord, x, dst_dtype),
        Device::Rocm(ord) => rocm_cast(ord, x, dst_dtype),
        other => Err(unsupported_device_err(other)),
    }
}

/// Unified native discrete-GPU 17-dtype strided contiguous copy (`cpu_fallback_ops == 0`).
pub fn run_contiguous_copy_gpu(x: TensorView<'_>) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave13(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_contiguous_copy(x)?))
        }),
        Device::Rocm(ord) => run_rocm_wave13(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_contiguous_copy(x)?))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Unified native discrete-GPU integer/scalar comparison (`0=Eq..=5=Ge`) producing `Bool`
/// across all real scalar dtypes including `I16`/`U16`/`U32`/`U64` (`cpu_fallback_ops == 0`).
pub fn run_int_compare_gpu(
    a: TensorView<'_>,
    b: TensorView<'_>,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "int_compare")?;
    match a.device() {
        Device::Cuda(ord) => run_cuda_wave13(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_int_compare(a, b, cmp_code)?))
        }),
        Device::Rocm(ord) => run_rocm_wave13(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_int_compare(a, b, cmp_code)?))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Unified native discrete-GPU integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) across
/// all 8 signed/unsigned integer dtypes (`cpu_fallback_ops == 0`).
pub fn run_int_reduce17_gpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    op_code: u32,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    let buf = match x.device() {
        Device::Cuda(ord) => run_cuda_wave13(ord, |ctx| {
            Ok(StorageBuffer::Cuda(
                ctx.run_int_reduce17(x, dim, op_code, out_dtype)?,
            ))
        })?,
        Device::Rocm(ord) => run_rocm_wave13(ord, |ctx| {
            Ok(StorageBuffer::Rocm(
                ctx.run_int_reduce17(x, dim, op_code, out_dtype)?,
            ))
        })?,
        other => return Err(unsupported_device_err(other)),
    };
    Ok((out_shape, buf))
}

/// Unified native discrete-GPU 17-dtype elementwise `where(cond, a, b)` (`cpu_fallback_ops == 0`).
pub fn run_where17_gpu(
    cond: TensorView<'_>,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(cond.device(), a.device(), "where17")?;
    ensure_same_device(a.device(), b.device(), "where17")?;
    match a.device() {
        Device::Cuda(ord) => run_cuda_wave13(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_where17(cond, a, b)?))
        }),
        Device::Rocm(ord) => run_rocm_wave13(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_where17(cond, a, b)?))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

/// Unified native discrete-GPU 17-dtype bounds-checked `gather(x, dim, index)` (`cpu_fallback_ops == 0`).
pub fn run_gather17_gpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "gather17")?;
    match x.device() {
        Device::Cuda(ord) => run_cuda_wave13(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_gather17(x, dim, index)?))
        }),
        Device::Rocm(ord) => run_rocm_wave13(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_gather17(x, dim, index)?))
        }),
        other => Err(unsupported_device_err(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use crate::dispatch_cuda_rocm::upload_to_discrete_gpu;
    use crate::execution_stats;
    use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
    use fire_types::Strides;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &StorageBuffer) -> Vec<f32> {
        let bytes = buf.copy_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn read_u64s(buf: &StorageBuffer) -> Vec<u64> {
        let bytes = buf.copy_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect()
    }

    fn tv<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn unified_cuda_and_rocm_wave13_dispatch_incurs_zero_fallback() {
        let cuda_ord = 918usize;
        let rocm_ord = 919usize;
        let _cuda_guard = MockCudaContextGuard::install(
            cuda_ord,
            new_mock_cuda_context(cuda_ord).expect("mock cuda"),
        );
        let _rocm_guard = MockRocmContextGuard::install(
            rocm_ord,
            new_mock_rocm_context(rocm_ord).expect("mock rocm"),
        );

        let before = execution_stats();
        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            // 1. Conv3d backward
            let sx = Shape::new(&[1, 1, 2, 2, 2]);
            let stx = Strides::contiguous(&sx);
            let sw = Shape::new(&[1, 1, 2, 2, 2]);
            let stw = Strides::contiguous(&sw);
            let sgo = Shape::new(&[1, 1, 1, 1, 1]);
            let stgo = Strides::contiguous(&sgo);
            let bx = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 8])).expect("x");
            let bw = upload_to_discrete_gpu(dev, &f32_bytes(&[2.0; 8])).expect("w");
            let bgo = upload_to_discrete_gpu(dev, &f32_bytes(&[3.0])).expect("go");
            let (gx, gw, gb) = run_conv3d_backward_gpu(
                tv(&bgo, &sgo, &stgo, DType::F32),
                tv(&bx, &sx, &stx, DType::F32),
                tv(&bw, &sw, &stw, DType::F32),
                true,
                Conv3dParams {
                    stride: [1, 1, 1],
                    padding: [0, 0, 0],
                    dilation: [1, 1, 1],
                    groups: 1,
                },
            )
            .expect("conv3d_bwd");
            assert_eq!(gx.device(), dev);
            assert_eq!(read_f32s(&gx), vec![6.0; 8]);
            assert_eq!(read_f32s(&gw), vec![3.0; 8]);
            assert_eq!(read_f32s(&gb.expect("gb")), vec![3.0]);

            // 2. ConvTranspose2d backward
            let sct_x = Shape::new(&[1, 1, 1, 1]);
            let stct_x = Strides::contiguous(&sct_x);
            let sct_w = Shape::new(&[1, 1, 2, 2]);
            let stct_w = Strides::contiguous(&sct_w);
            let sct_go = Shape::new(&[1, 1, 2, 2]);
            let stct_go = Strides::contiguous(&sct_go);
            let bct_x = upload_to_discrete_gpu(dev, &f32_bytes(&[2.0])).expect("ctx");
            let bct_w =
                upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).expect("ctw");
            let bct_go = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 4])).expect("ctgo");
            let (cgx, cgw, cgb) = run_conv_transpose2d_backward_gpu(
                tv(&bct_go, &sct_go, &stct_go, DType::F32),
                tv(&bct_x, &sct_x, &stct_x, DType::F32),
                tv(&bct_w, &sct_w, &stct_w, DType::F32),
                true,
                ConvTranspose2dParams {
                    stride: [1, 1],
                    padding: [0, 0],
                    output_padding: [0, 0],
                    dilation: [1, 1],
                    groups: 1,
                },
            )
            .expect("conv_transpose2d_bwd");
            assert_eq!(read_f32s(&cgx), vec![10.0]);
            assert_eq!(read_f32s(&cgw), vec![2.0; 4]);
            assert_eq!(read_f32s(&cgb.expect("cgb")), vec![4.0]);

            // 3 & 4. Unfold + Fold
            let simg = Shape::new(&[1, 1, 2, 2]);
            let stimg = Strides::contiguous(&simg);
            let bimg = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).expect("img");
            let (ush, ub) = run_unfold_im2col_gpu(
                tv(&bimg, &simg, &stimg, DType::F32),
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("unfold");
            assert_eq!(ush, Shape::new(&[1, 4, 1]));
            let ust = Strides::contiguous(&ush);
            let (fsh, fb) = run_fold_col2im_gpu(
                tv(&ub, &ush, &ust, DType::F32),
                [2, 2],
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("fold");
            assert_eq!(fsh, simg);
            assert_eq!(read_f32s(&fb), vec![1.0, 2.0, 3.0, 4.0]);

            // 5 & 6. Adaptive Avg & Max Pool2d Backward
            let sp_in = Shape::new(&[1, 1, 2, 2]);
            let sp_go = Shape::new(&[1, 1, 1, 1]);
            let stp_go = Strides::contiguous(&sp_go);
            let bp_go = upload_to_discrete_gpu(dev, &f32_bytes(&[8.0])).expect("pgo");
            let bp_idx = upload_to_discrete_gpu(dev, &i32_bytes(&[2])).expect("pidx");
            let avg_bwd = run_adaptive_avg_pool2d_backward_gpu(
                tv(&bp_go, &sp_go, &stp_go, DType::F32),
                &sp_in,
            )
            .expect("avg_bwd");
            assert_eq!(read_f32s(&avg_bwd), vec![2.0; 4]);
            let max_bwd = run_adaptive_max_pool2d_backward_gpu(
                tv(&bp_go, &sp_go, &stp_go, DType::F32),
                tv(&bp_idx, &sp_go, &stp_go, DType::I32),
                &sp_in,
            )
            .expect("max_bwd");
            assert_eq!(read_f32s(&max_bwd), vec![0.0, 0.0, 8.0, 0.0]);

            // 7. 17-DType Cast (`I16 -> U64`)
            let sc = Shape::new(&[3]);
            let stc = Strides::contiguous(&sc);
            let bi16 = upload_to_discrete_gpu(dev, &i16_bytes(&[0, 42, 1024])).expect("i16");
            let cast_u64 =
                run_cast_gpu(tv(&bi16, &sc, &stc, DType::I16), DType::U64).expect("cast");
            assert_eq!(read_u64s(&cast_u64), vec![0, 42, 1024]);
        }

        let after = execution_stats();
        assert!(after.cuda_ops >= before.cuda_ops + 7);
        assert!(after.rocm_ops >= before.rocm_ops + 7);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Unified Wave 13 CUDA/ROCm dispatch must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn r13_03_try_run_gpu_checks_device_mismatch() {
        use fire_types::FireError;

        let rocm_ord = 926usize;
        let _rocm_guard = MockRocmContextGuard::install(
            rocm_ord,
            new_mock_rocm_context(rocm_ord).expect("mock rocm"),
        );

        let s5 = Shape::new(&[1, 1, 2, 2, 2]);
        let st5 = Strides::contiguous(&s5);
        let s4 = Shape::new(&[1, 1, 2, 2]);
        let st4 = Strides::contiguous(&s4);
        let cpu_f32 = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes(&[1.0; 8])).expect("cpu");
        let gpu_f32 =
            upload_to_discrete_gpu(Device::Rocm(rocm_ord), &f32_bytes(&[1.0; 8])).expect("gpu");
        let cpu_i32 = StorageBuffer::from_bytes(Device::Cpu, &i32_bytes(&[0; 4])).expect("ci32");
        let gpu_i32 =
            upload_to_discrete_gpu(Device::Rocm(rocm_ord), &i32_bytes(&[0; 4])).expect("gi32");

        // All-CPU returns None cleanly.
        assert!(try_run_conv3d_backward_gpu(
            tv(&cpu_f32, &s5, &st5, DType::F32),
            tv(&cpu_f32, &s5, &st5, DType::F32),
            tv(&cpu_f32, &s5, &st5, DType::F32),
            false,
            Conv3dParams {
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups: 1,
            },
        )
        .is_none());

        // Mixed GPU/CPU returns Some(Err(DeviceMismatch)).
        assert!(matches!(
            try_run_conv3d_backward_gpu(
                tv(&cpu_f32, &s5, &st5, DType::F32),
                tv(&gpu_f32, &s5, &st5, DType::F32),
                tv(&gpu_f32, &s5, &st5, DType::F32),
                false,
                Conv3dParams {
                    stride: [1, 1, 1],
                    padding: [0, 0, 0],
                    dilation: [1, 1, 1],
                    groups: 1,
                },
            ),
            Some(Err(FireError::DeviceMismatch(_)))
        ));

        assert!(matches!(
            try_run_conv_transpose2d_backward_gpu(
                tv(&gpu_f32, &s4, &st4, DType::F32),
                tv(&gpu_f32, &s4, &st4, DType::F32),
                tv(&cpu_f32, &s4, &st4, DType::F32),
                false,
                ConvTranspose2dParams {
                    stride: [1, 1],
                    padding: [0, 0],
                    output_padding: [0, 0],
                    dilation: [1, 1],
                    groups: 1,
                },
            ),
            Some(Err(FireError::DeviceMismatch(_)))
        ));

        assert!(matches!(
            try_run_adaptive_max_pool2d_backward_gpu(
                tv(&gpu_f32, &s4, &st4, DType::F32),
                tv(&cpu_i32, &s4, &st4, DType::I32),
                &s4,
            ),
            Some(Err(FireError::DeviceMismatch(_)))
        ));

        assert!(matches!(
            try_run_adaptive_max_pool2d_backward_gpu(
                tv(&cpu_f32, &s4, &st4, DType::F32),
                tv(&gpu_i32, &s4, &st4, DType::I32),
                &s4,
            ),
            Some(Err(FireError::DeviceMismatch(_)))
        ));
    }
}
