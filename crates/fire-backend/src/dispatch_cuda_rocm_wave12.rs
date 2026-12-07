#![forbid(unsafe_code)]
//! Wave 12 native discrete-GPU (CUDA/ROCm) dispatch bridging zero-fallback execution.
//!
//! Routes supported float, FP8, integer, boolean, and `Complex64` operations directly to the 21
//! Wave 12 `CudaContext::run_wave12_*` and `RocmContext::run_wave12_*` native kernels, recording
//! `record_cuda_op` / `record_rocm_op` without touching `CPU_FALLBACK_OPS`. Unsupported dtypes
//! (e.g. `F64`, `Complex128`) either fall back cleanly through `run_discrete_gpu_host_fallback`
//! (for the 6 `dispatch_surface.rs` entry points) or return `None` (for `try_run_*` helpers) so
//! callers fall back cleanly with GPU readiness checks.

use fire_types::{DType, Device, FireResult};

use crate::cpu::surface_ops as cpu_surface;
use crate::cuda::CudaContext;
use crate::dispatch_cuda_rocm::{
    is_discrete_gpu_wave12_float, is_discrete_gpu_wave12_scalar as is_base_wave12_scalar,
    run_discrete_gpu_host_fallback,
};
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::rocm::RocmContext;
use crate::{
    cpu_pool, cuda, host_copy_buffer, rebind_view, record_cuda_op, record_rocm_op,
    unsupported_device_err, StorageBuffer, TensorView,
};

#[inline]
fn is_discrete_gpu_wave12_scalar(dtype: DType) -> bool {
    is_base_wave12_scalar(dtype)
        || matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64)
}

#[inline]
fn is_index_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::I32 | DType::I64)
}

#[inline]
fn run_cuda_wave12<T>(ord: usize, f: impl FnOnce(&CudaContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = cuda::cuda_context_for_ordinal(ord)?;
    let out = f(&ctx)?;
    record_cuda_op(ord);
    Ok(out)
}

#[inline]
fn run_rocm_wave12<T>(ord: usize, f: impl FnOnce(&RocmContext) -> FireResult<T>) -> FireResult<T> {
    let ctx = rocm_dispatch_context(ord)?;
    let out = f(&ctx)?;
    record_rocm_op(ord);
    Ok(out)
}

#[inline]
pub(crate) fn supports_segment_reduce_fwd(device: Device, dtype: DType, mode: u32) -> bool {
    if mode > 4 {
        return false;
    }
    match device {
        Device::Cuda(_) => is_discrete_gpu_wave12_float(dtype),
        Device::Rocm(_) => {
            if mode == 1 {
                is_discrete_gpu_wave12_float(dtype)
            } else {
                is_discrete_gpu_wave12_scalar(dtype)
            }
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn supports_segment_reduce_bwd(device: Device, dtype: DType, mode: u32) -> bool {
    mode <= 4
        && matches!(device, Device::Cuda(_) | Device::Rocm(_))
        && is_discrete_gpu_wave12_float(dtype)
}

// ============================================================================
// 1–6 (+ logsumexp_bwd): Surface Math & Reduction Discrete-GPU Dispatchers
// ============================================================================

/// 1. Dispatches numerically stable `logsumexp` along `dim` on `Device::Cuda` / `Device::Rocm`.
pub fn run_logsumexp_gpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    if is_discrete_gpu_wave12_float(x.dtype) {
        return match dev {
            Device::Cuda(ord) => run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_logsumexp_fwd(x, dim, keepdim)?,
                ))
            }),
            Device::Rocm(ord) => run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_logsumexp_fwd(x, dim, keepdim)?,
                ))
            }),
            other => Err(unsupported_device_err(other)),
        };
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu_surface::run_logsumexp(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
    })
}

/// Optional native discrete-GPU dispatcher for analytical `logsumexp` backward along `dim`.
pub fn try_run_logsumexp_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    lse: TensorView<'_>,
    dim: usize,
) -> Option<FireResult<StorageBuffer>> {
    if !is_discrete_gpu_wave12_float(x.dtype) || grad_out.dtype != x.dtype || lse.dtype != x.dtype {
        return None;
    }
    match x.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(
                ctx.run_wave12_logsumexp_bwd(grad_out, x, lse, dim)?,
            ))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(
                ctx.run_wave12_logsumexp_bwd(grad_out, x, lse, dim)?,
            ))
        })),
        _ => None,
    }
}

/// 2. Dispatches NaN-propagating `amax` (`is_max = true`) or `amin` (`is_max = false`) along `dim`
///    on `Device::Cuda` / `Device::Rocm`.
pub fn run_amax_amin_gpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_max: bool,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    match dev {
        Device::Cuda(ord) if is_discrete_gpu_wave12_float(x.dtype) || x.dtype.is_integer() => {
            return run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_amax_amin_fwd(x, dim, keepdim, is_max)?,
                ))
            });
        }
        Device::Rocm(ord) if is_discrete_gpu_wave12_scalar(x.dtype) => {
            return run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_amax_amin_fwd(x, dim, keepdim, is_max)?,
                ))
            });
        }
        Device::Cuda(_) | Device::Rocm(_) => {}
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        if is_max {
            cpu_surface::run_amax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
        } else {
            cpu_surface::run_amin(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
        }
    })
}

/// 3. Dispatches tie-splitting `amax`/`amin` backward along `dim` on `Device::Cuda` / `Device::Rocm`.
pub fn run_amax_amin_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    if is_discrete_gpu_wave12_float(x.dtype) && grad_out.dtype == x.dtype && y.dtype == x.dtype {
        return match dev {
            Device::Cuda(ord) => run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_amax_amin_bwd(grad_out, x, y, dim)?,
                ))
            }),
            Device::Rocm(ord) => run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_amax_amin_bwd(grad_out, x, y, dim)?,
                ))
            }),
            other => Err(unsupported_device_err(other)),
        };
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hg = host_copy_buffer(grad_out)?;
        let hx = host_copy_buffer(x)?;
        let hy = host_copy_buffer(y)?;
        cpu_surface::run_amax_amin_backward(
            cpu_pool(),
            rebind_view(grad_out, &hg),
            rebind_view(x, &hx),
            rebind_view(y, &hy),
            dim,
        )
    })
}

/// 4. Dispatches axis `prod` forward along `dim` on `Device::Cuda` / `Device::Rocm`.
pub fn run_prod_gpu(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<StorageBuffer> {
    let dev = x.device();
    match dev {
        Device::Cuda(ord) if is_discrete_gpu_wave12_float(x.dtype) || x.dtype.is_integer() => {
            return run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_prod_fwd(x, dim, keepdim)?,
                ))
            });
        }
        Device::Rocm(ord) if is_discrete_gpu_wave12_scalar(x.dtype) => {
            return run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_prod_fwd(x, dim, keepdim)?,
                ))
            });
        }
        Device::Cuda(_) | Device::Rocm(_) => {}
        other => return Err(unsupported_device_err(other)),
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hx = host_copy_buffer(x)?;
        cpu_surface::run_prod(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
    })
}

/// 5. Dispatches zero-safe axis `prod` backward along `dim` on `Device::Cuda` / `Device::Rocm`.
pub fn run_prod_backward_gpu(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    let dev = x.device();
    if is_discrete_gpu_wave12_float(x.dtype) && grad_out.dtype == x.dtype {
        return match dev {
            Device::Cuda(ord) => run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_prod_bwd(grad_out, x, dim)?,
                ))
            }),
            Device::Rocm(ord) => run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_prod_bwd(grad_out, x, dim)?,
                ))
            }),
            other => Err(unsupported_device_err(other)),
        };
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hg = host_copy_buffer(grad_out)?;
        let hx = host_copy_buffer(x)?;
        cpu_surface::run_prod_backward(
            cpu_pool(),
            rebind_view(grad_out, &hg),
            rebind_view(x, &hx),
            dim,
        )
    })
}

/// 6. Dispatches fused ternary `addcmul` (`is_div = false`) / `addcdiv` (`is_div = true`)
///    on `Device::Cuda` / `Device::Rocm`.
pub fn run_addcmul_addcdiv_gpu(
    input: TensorView<'_>,
    t1: TensorView<'_>,
    t2: TensorView<'_>,
    value: f64,
    is_div: bool,
) -> FireResult<StorageBuffer> {
    let dev = input.device();
    if is_discrete_gpu_wave12_float(input.dtype)
        && t1.dtype == input.dtype
        && t2.dtype == input.dtype
    {
        return match dev {
            Device::Cuda(ord) => run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(ctx.run_wave12_addcmul_addcdiv(
                    input, t1, t2, value, is_div,
                )?))
            }),
            Device::Rocm(ord) => run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(ctx.run_wave12_addcmul_addcdiv(
                    input, t1, t2, value, is_div,
                )?))
            }),
            other => Err(unsupported_device_err(other)),
        };
    }
    run_discrete_gpu_host_fallback(dev, || {
        let hi = host_copy_buffer(input)?;
        let h1 = host_copy_buffer(t1)?;
        let h2 = host_copy_buffer(t2)?;
        if is_div {
            cpu_surface::run_addcdiv(
                cpu_pool(),
                rebind_view(input, &hi),
                rebind_view(t1, &h1),
                rebind_view(t2, &h2),
                value,
            )
        } else {
            cpu_surface::run_addcmul(
                cpu_pool(),
                rebind_view(input, &hi),
                rebind_view(t1, &h1),
                rebind_view(t2, &h2),
                value,
            )
        }
    })
}

// ============================================================================
// 7–20: Native Discrete-GPU Dispatchers for Wave 11–12 Extended Operations
// ============================================================================

/// 7. Attempts native `nansum` (`is_mean = false`) / `nanmean` (`is_mean = true`) along `dim`
///    on `Device::Cuda` / `Device::Rocm`. Returns `None` when `dtype` is unsupported natively.
pub fn try_run_nan_reduce_gpu(
    x: TensorView<'_>,
    dim: usize,
    is_mean: bool,
) -> Option<FireResult<StorageBuffer>> {
    match x.device() {
        Device::Cuda(ord)
            if is_discrete_gpu_wave12_float(x.dtype) || (!is_mean && x.dtype.is_integer()) =>
        {
            Some(run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_nan_reduce(x, dim, is_mean)?,
                ))
            }))
        }
        Device::Rocm(ord)
            if (is_mean && is_discrete_gpu_wave12_float(x.dtype))
                || (!is_mean && is_discrete_gpu_wave12_scalar(x.dtype)) =>
        {
            Some(run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_nan_reduce(x, dim, is_mean)?,
                ))
            }))
        }
        _ => None,
    }
}

/// 8. Attempts native elementwise predicates (`0=isnan, 1=isinf, 2=isfinite, 3=isposinf,
/// 4=isneginf, 5=nan_to_num, 6=isclose, 7=signbit[ROCm]`) on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_predicates_gpu(
    x: TensorView<'_>,
    op_code: u32,
    nan: f64,
    posinf: f64,
    neginf: f64,
) -> Option<FireResult<StorageBuffer>> {
    match x.device() {
        Device::Cuda(ord)
            if op_code <= 6
                && (is_discrete_gpu_wave12_scalar(x.dtype) || x.dtype == DType::F64) =>
        {
            Some(run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(
                    ctx.run_wave12_predicates(x, op_code, nan, posinf, neginf)?,
                ))
            }))
        }
        Device::Rocm(ord) if op_code <= 7 && is_discrete_gpu_wave12_scalar(x.dtype) => {
            Some(run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(
                    ctx.run_wave12_predicates(x, op_code, nan, posinf, neginf)?,
                ))
            }))
        }
        _ => None,
    }
}

/// 9. Attempts native `scatter_reduce` forward (`mode`: `0=sum, 1=prod, 2=mean, 3=amax, 4=amin`)
///    on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_scatter_reduce_fwd_gpu(
    dst: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: u32,
    include_self: bool,
) -> Option<FireResult<StorageBuffer>> {
    if mode > 4 || dst.dtype != src.dtype || !is_index_dtype(index.dtype) {
        return None;
    }
    match dst.device() {
        Device::Cuda(ord) if is_discrete_gpu_wave12_float(dst.dtype) => {
            Some(run_cuda_wave12(ord, |ctx| {
                Ok(StorageBuffer::Cuda(ctx.run_wave12_scatter_reduce_fwd(
                    dst,
                    dim,
                    index,
                    src,
                    mode,
                    include_self,
                )?))
            }))
        }
        Device::Rocm(ord) if is_discrete_gpu_wave12_scalar(dst.dtype) => {
            Some(run_rocm_wave12(ord, |ctx| {
                Ok(StorageBuffer::Rocm(ctx.run_wave12_scatter_reduce_fwd(
                    dst,
                    dim,
                    index,
                    src,
                    mode,
                    include_self,
                )?))
            }))
        }
        _ => None,
    }
}

/// 10. Attempts native analytical `scatter_reduce` backward returning `(grad_dst, grad_src)`
///     on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_scatter_reduce_bwd_gpu(
    grad_out: TensorView<'_>,
    out: TensorView<'_>,
    dst: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: u32,
    include_self: bool,
) -> Option<FireResult<(StorageBuffer, StorageBuffer)>> {
    if mode > 4
        || !is_discrete_gpu_wave12_float(dst.dtype)
        || grad_out.dtype != dst.dtype
        || out.dtype != dst.dtype
        || src.dtype != dst.dtype
        || !is_index_dtype(index.dtype)
    {
        return None;
    }
    match dst.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            let (gd, gs) = ctx.run_wave12_scatter_reduce_bwd(
                grad_out,
                out,
                dst,
                dim,
                index,
                src,
                mode,
                include_self,
            )?;
            Ok((StorageBuffer::Cuda(gd), StorageBuffer::Cuda(gs)))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            let (gd, gs) = ctx.run_wave12_scatter_reduce_bwd(
                grad_out,
                out,
                dst,
                dim,
                index,
                src,
                mode,
                include_self,
            )?;
            Ok((StorageBuffer::Rocm(gd), StorageBuffer::Rocm(gs)))
        })),
        _ => None,
    }
}

/// 11. Attempts native ragged `segment_reduce` forward along dim 0
///     (`mode`: `0=sum, 1=mean, 2=max, 3=min, 4=prod`) on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_segment_reduce_fwd_gpu(
    data: TensorView<'_>,
    lengths: TensorView<'_>,
    mode: u32,
    initial: Option<f64>,
) -> Option<FireResult<StorageBuffer>> {
    if !is_index_dtype(lengths.dtype)
        || !supports_segment_reduce_fwd(data.device(), data.dtype, mode)
    {
        return None;
    }
    match data.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_segment_reduce_fwd(
                data, lengths, mode, initial,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_segment_reduce_fwd(
                data, lengths, mode, initial,
            )?))
        })),
        _ => None,
    }
}

/// 12. Attempts native analytical ragged `segment_reduce` backward along dim 0
///     (`mode`: `0=sum, 1=mean, 2=max, 3=min, 4=prod`) on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_segment_reduce_bwd_gpu(
    grad_out: TensorView<'_>,
    out: TensorView<'_>,
    data: TensorView<'_>,
    lengths: TensorView<'_>,
    mode: u32,
) -> Option<FireResult<StorageBuffer>> {
    if !is_index_dtype(lengths.dtype)
        || grad_out.dtype != data.dtype
        || out.dtype != data.dtype
        || !supports_segment_reduce_bwd(data.device(), data.dtype, mode)
    {
        return None;
    }
    match data.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_segment_reduce_bwd(
                grad_out, out, data, lengths, mode,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_segment_reduce_bwd(
                grad_out, out, data, lengths, mode,
            )?))
        })),
        _ => None,
    }
}

/// 13. Attempts native order statistics along `dim` (`mode`: `0=median`, `1=quantile`,
///     `2=kthvalue`, `3=mode`, `4=nanmedian`, `5=nanquantile[ROCm]`) returning `(values, i64_indices)`.
pub fn try_run_order_stats_gpu(
    x: TensorView<'_>,
    dim: usize,
    mode: u32,
    param: f64,
) -> Option<FireResult<(StorageBuffer, StorageBuffer)>> {
    if mode > 5 {
        return None;
    }
    match x.device() {
        Device::Cuda(ord) => {
            if !is_discrete_gpu_wave12_float(x.dtype) {
                return None;
            }
            // CUDA `order_stats` supports 0=median (param!=0 => nanmedian), 1=quantile, 2=kthvalue, 3=mode.
            // Translate ROCm-style mode=4 (`nanmedian`) to CUDA (mode=0, param=1.0); mode=5 (`nanquantile`) falls back.
            let (cu_mode, cu_param) = match mode {
                0..=3 => (mode, param),
                4 => (0u32, 1.0f64),
                _ => return None,
            };
            Some(run_cuda_wave12(ord, |ctx| {
                let (vals, idxs) = ctx.run_wave12_order_stats(x, dim, cu_mode, cu_param)?;
                Ok((StorageBuffer::Cuda(vals), StorageBuffer::Cuda(idxs)))
            }))
        }
        Device::Rocm(ord) => {
            // ROCm `order_stats` uses mode=4 for `nanmedian`; translate CUDA-style (mode=0, param!=0.0).
            let (rocm_mode, rocm_param) = if mode == 0 && param != 0.0 {
                (4u32, 0.0f64)
            } else {
                (mode, param)
            };
            let dtype_ok = if rocm_mode == 1 || rocm_mode == 5 {
                is_discrete_gpu_wave12_float(x.dtype)
            } else {
                is_discrete_gpu_wave12_scalar(x.dtype)
            };
            if !dtype_ok {
                return None;
            }
            Some(run_rocm_wave12(ord, |ctx| {
                let (vals, idxs) = ctx.run_wave12_order_stats(x, dim, rocm_mode, rocm_param)?;
                Ok((StorageBuffer::Rocm(vals), StorageBuffer::Rocm(idxs)))
            }))
        }
        _ => None,
    }
}

/// 14. Attempts native NCDHW 3D convolution forward on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_conv3d_fwd_gpu(
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
) -> Option<FireResult<StorageBuffer>> {
    if !is_discrete_gpu_wave12_float(input.dtype)
        || weight.dtype != input.dtype
        || bias.is_some_and(|b| b.dtype != input.dtype)
    {
        return None;
    }
    match input.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_conv3d_fwd(
                input, weight, bias, stride, padding, dilation, groups,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_conv3d_fwd(
                input, weight, bias, stride, padding, dilation, groups,
            )?))
        })),
        _ => None,
    }
}

/// 15. Attempts native NCHW transposed 2D convolution forward on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_conv_transpose2d_fwd_gpu(
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    stride: [usize; 2],
    padding: [usize; 2],
    output_padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Option<FireResult<StorageBuffer>> {
    if !is_discrete_gpu_wave12_float(input.dtype)
        || weight.dtype != input.dtype
        || bias.is_some_and(|b| b.dtype != input.dtype)
    {
        return None;
    }
    match input.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_conv_transpose2d_fwd(
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_conv_transpose2d_fwd(
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )?))
        })),
        _ => None,
    }
}

/// 16. Attempts native 4D/5D `grid_sample` forward on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_grid_sample_fwd_gpu(
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: u32,
    padding_mode: u32,
    align_corners: bool,
) -> Option<FireResult<StorageBuffer>> {
    if mode > 2
        || padding_mode > 2
        || !is_discrete_gpu_wave12_float(input.dtype)
        || grid.dtype != input.dtype
    {
        return None;
    }
    match input.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_grid_sample_fwd(
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_grid_sample_fwd(
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            )?))
        })),
        _ => None,
    }
}

/// 17. Attempts native 4D/5D `grid_sample` backward returning `(grad_input, grad_grid)`
///     on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_grid_sample_bwd_gpu(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: u32,
    padding_mode: u32,
    align_corners: bool,
) -> Option<FireResult<(StorageBuffer, StorageBuffer)>> {
    if mode > 2
        || padding_mode > 2
        || !is_discrete_gpu_wave12_float(input.dtype)
        || grad_out.dtype != input.dtype
        || grid.dtype != input.dtype
    {
        return None;
    }
    match input.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            let (gi, gg) = ctx.run_wave12_grid_sample_bwd(
                grad_out,
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            )?;
            Ok((StorageBuffer::Cuda(gi), StorageBuffer::Cuda(gg)))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            let (gi, gg) = ctx.run_wave12_grid_sample_bwd(
                grad_out,
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            )?;
            Ok((StorageBuffer::Rocm(gi), StorageBuffer::Rocm(gg)))
        })),
        _ => None,
    }
}

/// 18. Attempts native 4D/5D `affine_grid` forward generator on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_affine_grid_gpu(
    theta: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> Option<FireResult<StorageBuffer>> {
    if !is_discrete_gpu_wave12_float(theta.dtype) {
        return None;
    }
    match theta.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_affine_grid(
                theta,
                size,
                align_corners,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_affine_grid(
                theta,
                size,
                align_corners,
            )?))
        })),
        _ => None,
    }
}

/// 19. Attempts native 1D forward/inverse DFT along `dim` producing `Complex64`
///     on `Device::Cuda` / `Device::Rocm`.
pub fn try_run_fft1d_gpu(
    x: TensorView<'_>,
    dim: usize,
    inverse: bool,
    norm_scale: f64,
) -> Option<FireResult<StorageBuffer>> {
    if x.dtype != DType::Complex64 && !is_discrete_gpu_wave12_float(x.dtype) {
        return None;
    }
    match x.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(
                ctx.run_wave12_fft1d(x, dim, inverse, norm_scale)?,
            ))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(
                ctx.run_wave12_fft1d(x, dim, inverse, norm_scale)?,
            ))
        })),
        _ => None,
    }
}

/// 20. Attempts native CSR SpMM `Y [m, n] = A_csr [m, k] @ rhs [k, n]`
///     on `Device::Cuda` / `Device::Rocm`.
#[allow(clippy::too_many_arguments)]
pub fn try_run_csr_spmm_gpu(
    crow_indices: TensorView<'_>,
    col_indices: TensorView<'_>,
    values: TensorView<'_>,
    rhs: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> Option<FireResult<StorageBuffer>> {
    if !is_discrete_gpu_wave12_float(values.dtype)
        || rhs.dtype != values.dtype
        || !is_index_dtype(crow_indices.dtype)
        || !is_index_dtype(col_indices.dtype)
    {
        return None;
    }
    match values.device() {
        Device::Cuda(ord) => Some(run_cuda_wave12(ord, |ctx| {
            Ok(StorageBuffer::Cuda(ctx.run_wave12_csr_spmm(
                crow_indices,
                col_indices,
                values,
                rhs,
                m,
                k,
                n,
            )?))
        })),
        Device::Rocm(ord) => Some(run_rocm_wave12(ord, |ctx| {
            Ok(StorageBuffer::Rocm(ctx.run_wave12_csr_spmm(
                crow_indices,
                col_indices,
                values,
                rhs,
                m,
                k,
                n,
            )?))
        })),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::fft::{dispatch_fft_1d, FftNorm};
    use crate::cpu::spatial_ext::{
        run_conv3d, run_conv_transpose2d, run_csr_spmm_dispatch, Conv3dParams,
        ConvTranspose2dParams,
    };
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use crate::dispatch_adv_vision::{
        run_affine_grid, run_grid_sample, run_grid_sample_backward, GridSampleMode,
        GridSamplePaddingMode,
    };
    use crate::dispatch_cuda_rocm::upload_to_discrete_gpu;
    use crate::dispatch_dropin::{
        run_dropin_pred, run_kthvalue_dim, run_median_dim, run_mode_dim, run_nan_reduce_dim,
        run_quantile_dim, run_scatter_reduce, run_scatter_reduce_backward, run_segment_reduce,
        run_segment_reduce_backward, DropinPredOp, QuantileInterp, ScatterReduceMode,
        SegmentReduceMode,
    };
    use crate::dispatch_hp::run_nan_to_num;
    use crate::dispatch_surface::{
        run_addcdiv, run_addcmul, run_amax, run_amax_amin_backward, run_amin, run_logsumexp,
        run_prod, run_prod_backward,
    };
    use crate::execution_stats;
    use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};
    use fire_types::{Shape, Strides};

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn view<'a>(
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
    fn wave12_native_cuda_and_rocm_zero_fallback_routing() {
        let cuda_ord = 880usize;
        let rocm_ord = 881usize;
        let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda ctx");
        let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm ctx");
        let _cuda_guard = MockCudaContextGuard::install(cuda_ord, cuda_ctx);
        let _rocm_guard = MockRocmContextGuard::install(rocm_ord, rocm_ctx);

        let before = execution_stats();

        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            let is_rocm = matches!(dev, Device::Rocm(_));

            let s23 = Shape::new(&[2, 3]);
            let st23 = Strides::contiguous(&s23);
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);

            let x = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 2.0, 2.0, 0.0, 3.0, 4.0]))
                .expect("x");
            let y = upload_to_discrete_gpu(dev, &f32_bytes(&[2.0, 4.0])).expect("y");
            let go = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 2.0])).expect("go");
            let xv = view(&x, &s23, &st23, DType::F32);
            let yv = view(&y, &s2, &st2, DType::F32);
            let gov = view(&go, &s2, &st2, DType::F32);

            // 1–6: dispatch_surface routes
            let lse = run_logsumexp(xv, 1, false).expect("logsumexp");
            assert_eq!(lse.device(), dev);
            let lse_v = view(&lse, &s2, &st2, DType::F32);
            let lse_bwd = try_run_logsumexp_backward_gpu(gov, xv, lse_v, 1)
                .expect("native lse bwd")
                .expect("lse bwd ok");
            assert_eq!(lse_bwd.device(), dev);

            let amax = run_amax(xv, 1, false).expect("amax");
            let amin = run_amin(xv, 1, false).expect("amin");
            let abwd = run_amax_amin_backward(gov, xv, yv, 1).expect("amax_bwd");
            let pr = run_prod(xv, 1, false).expect("prod");
            let pbwd = run_prod_backward(gov, xv, 1).expect("prod_bwd");
            let acm = run_addcmul(xv, xv, xv, 0.5).expect("addcmul");
            let acd = run_addcdiv(xv, xv, xv, 0.5).expect("addcdiv");
            assert_eq!(amax.device(), dev);
            assert_eq!(amin.device(), dev);
            assert_eq!(abwd.device(), dev);
            assert_eq!(pr.device(), dev);
            assert_eq!(pbwd.device(), dev);
            assert_eq!(acm.device(), dev);
            assert_eq!(acd.device(), dev);
            if is_rocm {
                assert_eq!(amax.copy_to_host_f32().expect("amax"), vec![2.0, 4.0]);
                assert_eq!(amin.copy_to_host_f32().expect("amin"), vec![1.0, 0.0]);
                assert_eq!(pr.copy_to_host_f32().expect("prod"), vec![4.0, 0.0]);
                assert_eq!(
                    pbwd.copy_to_host_f32().expect("prod_bwd"),
                    vec![4.0, 2.0, 2.0, 24.0, 0.0, 0.0]
                );
            }

            // 7–13: dispatch_dropin + dispatch_hp::run_nan_to_num routes
            let (_, nsum) = run_nan_reduce_dim(xv, 1, false, false).expect("nansum");
            let (_, nmean) = run_nan_reduce_dim(xv, 1, false, true).expect("nanmean");
            assert_eq!(nsum.device(), dev);
            assert_eq!(nmean.device(), dev);

            let fin = run_dropin_pred(DropinPredOp::IsFinite, xv).expect("isfinite");
            let ntn = run_nan_to_num(xv, 0.0, 1.0, -1.0).expect("nan_to_num");
            assert_eq!(fin.device(), dev);
            assert_eq!(ntn.device(), dev);
            if is_rocm {
                assert_eq!(fin.copy_to_host_bool().expect("fin"), vec![true; 6]);
            }

            let idx = upload_to_discrete_gpu(dev, &i32_bytes(&[0, 1, 1, 0, 2, 2])).expect("idx");
            let idxv = view(&idx, &s23, &st23, DType::I32);
            let sr = run_scatter_reduce(xv, 1, idxv, xv, ScatterReduceMode::Sum, true)
                .expect("scatter_reduce");
            let srv = view(&sr, &s23, &st23, DType::F32);
            let (sgi, sgs) =
                run_scatter_reduce_backward(xv, xv, srv, 1, idxv, xv, ScatterReduceMode::Sum, true)
                    .expect("scatter_reduce_bwd");
            assert_eq!(sr.device(), dev);
            assert_eq!(sgi.device(), dev);
            assert_eq!(sgs.device(), dev);

            let (seg_sh, seg_out) =
                run_segment_reduce(xv, &[1, 1], 0, SegmentReduceMode::Sum, None)
                    .expect("segment_reduce");
            assert_eq!(seg_sh, s23);
            let seg_ov = view(&seg_out, &s23, &st23, DType::F32);
            let seg_gd = run_segment_reduce_backward(
                xv,
                xv,
                seg_ov,
                &[1, 1],
                0,
                SegmentReduceMode::Sum,
                None,
            )
            .expect("segment_reduce_bwd");
            assert_eq!(seg_gd.device(), dev);

            let (_, mv, mi) = run_median_dim(xv, 1, false, false).expect("median");
            let (_, kv, ki) = run_kthvalue_dim(xv, 2, 1, false).expect("kthvalue");
            let (_, modv, modi) = run_mode_dim(xv, 1, false).expect("mode");
            let (_, qv) = run_quantile_dim(xv, &[0.5], 1, false, QuantileInterp::Linear, false)
                .expect("quantile");
            assert_eq!(mv.device(), dev);
            assert_eq!(mi.device(), dev);
            assert_eq!(kv.device(), dev);
            assert_eq!(ki.device(), dev);
            assert_eq!(modv.device(), dev);
            assert_eq!(modi.device(), dev);
            assert_eq!(qv.device(), dev);

            // 14–15: spatial_ext conv3d & conv_transpose2d
            let sc3 = Shape::new(&[1, 1, 2, 2, 2]);
            let stc3 = Strides::contiguous(&sc3);
            let c3x = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 8])).expect("c3x");
            let c3w = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 8])).expect("c3w");
            let (c3_sh, c3_o) = run_conv3d(
                view(&c3x, &sc3, &stc3, DType::F32),
                view(&c3w, &sc3, &stc3, DType::F32),
                None,
                Conv3dParams::default(),
            )
            .expect("conv3d");
            assert_eq!(c3_sh.dims(), &[1, 1, 1, 1, 1]);
            assert_eq!(c3_o.device(), dev);
            if is_rocm {
                assert_eq!(c3_o.copy_to_host_f32().expect("c3"), vec![8.0]);
            }

            let sct = Shape::new(&[1, 1, 2, 2]);
            let stct = Strides::contiguous(&sct);
            let ctx_b = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 4])).expect("ctx");
            let ctw_b = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0; 4])).expect("ctw");
            let (ct_sh, ct_o) = run_conv_transpose2d(
                view(&ctx_b, &sct, &stct, DType::F32),
                view(&ctw_b, &sct, &stct, DType::F32),
                None,
                ConvTranspose2dParams::default(),
            )
            .expect("conv_transpose2d");
            assert_eq!(ct_sh.dims(), &[1, 1, 3, 3]);
            assert_eq!(ct_o.device(), dev);

            // 16–18: dispatch_adv_vision grid_sample fwd/bwd & affine_grid
            let sth = Shape::new(&[1, 2, 3]);
            let stth = Strides::contiguous(&sth);
            let th_b = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
                .expect("theta");
            let (ag_sh, ag_o) =
                run_affine_grid(view(&th_b, &sth, &stth, DType::F32), &[1, 1, 2, 2], false)
                    .expect("affine_grid");
            assert_eq!(ag_sh.dims(), &[1, 2, 2, 2]);
            assert_eq!(ag_o.device(), dev);

            let stag = Strides::contiguous(&ag_sh);
            let (gs_sh, gs_o) = run_grid_sample(
                view(&ctx_b, &sct, &stct, DType::F32),
                view(&ag_o, &ag_sh, &stag, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )
            .expect("grid_sample");
            assert_eq!(gs_sh, sct);
            assert_eq!(gs_o.device(), dev);

            let (gs_gi, gs_gg) = run_grid_sample_backward(
                view(&gs_o, &sct, &stct, DType::F32),
                view(&ctx_b, &sct, &stct, DType::F32),
                view(&ag_o, &ag_sh, &stag, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
                true,
                true,
            )
            .expect("grid_sample_bwd");
            assert_eq!(gs_gi.expect("gi").device(), dev);
            assert_eq!(gs_gg.expect("gg").device(), dev);

            // 19: cpu::fft::dispatch_fft_1d
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let fx = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 0.0, 0.0, 0.0])).expect("fx");
            let (fsh, fdt, fo) = dispatch_fft_1d(
                view(&fx, &s4, &st4, DType::F32),
                4,
                0,
                false,
                FftNorm::Backward,
            )
            .expect("fft1d");
            assert_eq!(fsh, s4);
            assert_eq!(fdt, DType::Complex64);
            assert_eq!(fo.device(), dev);

            // 20: cpu::spatial_ext::run_csr_spmm_dispatch
            let scrow = Shape::new(&[3]);
            let stcrow = Strides::contiguous(&scrow);
            let snnz = Shape::new(&[2]);
            let stnnz = Strides::contiguous(&snnz);
            let srhs = Shape::new(&[2, 2]);
            let strhs = Strides::contiguous(&srhs);
            let crow = upload_to_discrete_gpu(dev, &i32_bytes(&[0, 1, 2])).expect("crow");
            let col = upload_to_discrete_gpu(dev, &i32_bytes(&[0, 1])).expect("col");
            let vals = upload_to_discrete_gpu(dev, &f32_bytes(&[2.0, 3.0])).expect("vals");
            let rhs = upload_to_discrete_gpu(dev, &f32_bytes(&[1.0, 4.0, 5.0, 6.0])).expect("rhs");
            let sp = run_csr_spmm_dispatch(
                view(&crow, &scrow, &stcrow, DType::I32),
                view(&col, &snnz, &stnnz, DType::I32),
                view(&vals, &snnz, &stnnz, DType::F32),
                view(&rhs, &srhs, &strhs, DType::F32),
                2,
                2,
                2,
            )
            .expect("csr_spmm");
            assert_eq!(sp.device(), dev);
            if is_rocm {
                assert_eq!(
                    sp.copy_to_host_f32().expect("spmm"),
                    vec![2.0, 8.0, 15.0, 18.0]
                );
            }
        }

        let after = execution_stats();
        assert!(after.cuda_ops >= before.cuda_ops + 28);
        assert!(after.rocm_ops >= before.rocm_ops + 28);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Wave 12 native discrete-GPU routing must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn wave12_ext_int_and_cuda_f64_pred_native_routing_zero_fallback() {
        let cuda_ord = 882usize;
        let rocm_ord = 883usize;
        let cuda_ctx = new_mock_cuda_context(cuda_ord).expect("mock cuda ctx");
        let rocm_ctx = new_mock_rocm_context(rocm_ord).expect("mock rocm ctx");
        let _cuda_guard = MockCudaContextGuard::install(cuda_ord, cuda_ctx);
        let _rocm_guard = MockRocmContextGuard::install(rocm_ord, rocm_ctx);

        let before = execution_stats();
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);
        let i16_data: Vec<u8> = [1i16, -2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u16_data: Vec<u8> = [1u16, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u32_data: Vec<u8> = [1u32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_data: Vec<u8> = [1u64, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        for dev in [Device::Cuda(cuda_ord), Device::Rocm(rocm_ord)] {
            for (dtype, raw) in [
                (DType::I16, &i16_data),
                (DType::U16, &u16_data),
                (DType::U32, &u32_data),
                (DType::U64, &u64_data),
            ] {
                let x = upload_to_discrete_gpu(dev, raw).expect("upload int");
                let xv = view(&x, &s22, &st22, dtype);
                let amax = run_amax(xv, 1, false).expect("amax int");
                let amin = run_amin(xv, 1, false).expect("amin int");
                let prod = run_prod(xv, 1, false).expect("prod int");
                let (_, nsum) = run_nan_reduce_dim(xv, 1, false, false).expect("nansum int");
                let fin = run_dropin_pred(DropinPredOp::IsFinite, xv).expect("isfinite int");
                assert_eq!(amax.device(), dev);
                assert_eq!(amin.device(), dev);
                assert_eq!(prod.device(), dev);
                assert_eq!(nsum.device(), dev);
                assert_eq!(fin.device(), dev);
            }
        }

        // CUDA predicates natively support F64 as well.
        let f64_data: Vec<u8> = [1.0f64, f64::NAN, f64::INFINITY, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let x64 = upload_to_discrete_gpu(Device::Cuda(cuda_ord), &f64_data).expect("upload f64");
        let x64v = view(&x64, &s22, &st22, DType::F64);
        let fin64 = run_dropin_pred(DropinPredOp::IsFinite, x64v).expect("cuda f64 isfinite");
        assert_eq!(fin64.device(), Device::Cuda(cuda_ord));
        assert_eq!(
            fin64.copy_to_host_bool().expect("f64 fin"),
            vec![true, false, false, true]
        );

        let after = execution_stats();
        assert!(after.cuda_ops >= before.cuda_ops + 21);
        assert!(after.rocm_ops >= before.rocm_ops + 20);
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Extended integer Wave 12 ops and CUDA F64 predicates must incur zero CPU fallbacks"
        );
    }
}
