//! Distance, search, histogram, membership, and cumulative scan dispatchers.

use fire_types::{DType, Device, FireResult, Shape};

use crate::cpu::comp_tensor_ops as cpu_ops;
use crate::cpu::ensure_float_dtype;
use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_cdist, run_cuda_or_rocm_searchsorted, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_pair,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::igpu::kernels_comp_tensor::{
    is_igpu_native_compare_pair, is_igpu_native_histc, is_igpu_native_histogram_range,
    is_igpu_native_scalar,
};
use crate::{
    cpu_pool, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView,
};
/// Dispatches batched pairwise p-norm distance `[..., P, M] x [..., R, M] -> [..., P, R]`
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_cdist(
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    p: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x1.device(), x2.device(), "cdist")?;
    let spec = cpu_ops::validate_cdist(&x1, &x2, p, "cdist")?;
    match x1.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_cdist(cpu_pool(), x1, x2, p)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x1.dtype) {
                let (shape, out, cu, hit) = ctx.run_cdist(x1, x2, p)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h1 = host_copy_buffer(x1)?;
            let h2 = host_copy_buffer(x2)?;
            let (shape, cpu_out) =
                cpu_ops::run_cdist(cpu_pool(), rebind_view(x1, &h1), rebind_view(x2, &h2), p)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                spec.out_shape.clone(),
                meta::empty_output(&spec.out_shape, x1.dtype),
            ))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_cdist(x1, x2, p, &spec),
    }
}

/// Dispatches analytical `cdist` backward returning `(grad_x1, grad_x2)` matching
/// `(x1.shape, x2.shape)` natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_cdist_backward(
    grad_out: TensorView<'_>,
    x1: TensorView<'_>,
    x2: TensorView<'_>,
    dist: TensorView<'_>,
    p: f64,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), x1.device(), "cdist_backward")?;
    ensure_same_device(x1.device(), x2.device(), "cdist_backward")?;
    ensure_same_device(x1.device(), dist.device(), "cdist_backward")?;
    let _spec = cpu_ops::validate_cdist_backward(&grad_out, &x1, &x2, &dist, p)?;
    match x1.device() {
        Device::Cpu => {
            let (gx1, gx2) = cpu_ops::run_cdist_backward(cpu_pool(), grad_out, x1, x2, dist, p)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gx1), StorageBuffer::Cpu(gx2)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x1.dtype) {
                let (gx1, gx2, cu, hit) = ctx.run_cdist_backward(grad_out, x1, x2, dist, p)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gx1), StorageBuffer::Igpu(gx2)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let h1 = host_copy_buffer(x1)?;
            let h2 = host_copy_buffer(x2)?;
            let hd = host_copy_buffer(dist)?;
            let (gx1, gx2) = cpu_ops::run_cdist_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x1, &h1),
                rebind_view(x2, &h2),
                rebind_view(dist, &hd),
                p,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx1.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gx2.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(x1.shape, x1.dtype),
                meta::empty_output(x2.shape, x2.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let h1 = host_copy_buffer(x1)?;
                let h2 = host_copy_buffer(x2)?;
                let hd = host_copy_buffer(dist)?;
                cpu_ops::run_cdist_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x1, &h1),
                    rebind_view(x2, &h2),
                    rebind_view(dist, &hd),
                    p,
                )
            })
        }
    }
}

/// Dispatches 1-D or N-D `searchsorted` (`right=false` lower_bound, `right=true` upper_bound)
/// returning `DType::I32` if `out_int32` else `DType::I64` natively across CPU, iGPU, and Meta.
pub fn run_searchsorted(
    boundaries: TensorView<'_>,
    values: TensorView<'_>,
    right: bool,
    out_int32: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(boundaries.device(), values.device(), "searchsorted")?;
    let spec = cpu_ops::validate_searchsorted(&boundaries, &values, out_int32)?;
    match boundaries.device() {
        Device::Cpu => {
            let out = cpu_ops::run_searchsorted(cpu_pool(), boundaries, values, right, out_int32)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_compare_pair(boundaries.dtype, values.dtype) {
                let (out, cu, hit) = ctx.run_searchsorted(boundaries, values, right, out_int32)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hb = host_copy_buffer(boundaries)?;
            let hv = host_copy_buffer(values)?;
            let cpu_out = cpu_ops::run_searchsorted(
                cpu_pool(),
                rebind_view(boundaries, &hb),
                rebind_view(values, &hv),
                right,
                out_int32,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(values.shape, spec.out_dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            run_cuda_or_rocm_searchsorted(boundaries, values, right, out_int32, &spec)
        }
    }
}

/// Dispatches 1-D uniform histogram `histc` across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`
/// for `F32`/`F16`/`BF16` and integer dtypes), and Meta.
pub fn run_histc(
    input: TensorView<'_>,
    bins: usize,
    min: f64,
    max: f64,
) -> FireResult<StorageBuffer> {
    cpu_ops::validate_histc(&input, bins, min, max)?;
    match input.device() {
        Device::Cpu => {
            let out = cpu_ops::run_histc(cpu_pool(), input, bins, min, max)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_histc(input.dtype, min, max) {
                let (out, cu, hit) = ctx.run_histc(input, bins, min, max)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hi = host_copy_buffer(input)?;
            let cpu_out = cpu_ops::run_histc(cpu_pool(), rebind_view(input, &hi), bins, min, max)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(&Shape::new(&[bins]), input.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hi = host_copy_buffer(input)?;
            cpu_ops::run_histc(cpu_pool(), rebind_view(input, &hi), bins, min, max)
        }),
    }
}

/// Dispatches general `histogram` returning `(hist [B], bin_edges [B+1])` with uniform `num_bins`
/// (+ optional `range`) or explicit monotonic `bin_edges`, optional `weight`, and `density`.
pub fn run_histogram(
    input: TensorView<'_>,
    bin_edges: Option<TensorView<'_>>,
    num_bins: usize,
    range: Option<(f64, f64)>,
    weight: Option<TensorView<'_>>,
    density: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    if let Some(ev) = bin_edges {
        ensure_same_device(input.device(), ev.device(), "histogram")?;
    }
    if let Some(wv) = weight {
        ensure_same_device(input.device(), wv.device(), "histogram")?;
    }
    let b_count =
        cpu_ops::validate_histogram(&input, bin_edges.as_ref(), num_bins, range, weight.as_ref())?;
    match input.device() {
        Device::Cpu => {
            let (hist, edges) = cpu_ops::run_histogram(
                cpu_pool(),
                input,
                bin_edges,
                num_bins,
                range,
                weight,
                density,
            )?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(hist), StorageBuffer::Cpu(edges)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype)
                && (bin_edges.is_some() || is_igpu_native_histogram_range(range))
            {
                let (hist, edges, cu, hit) =
                    ctx.run_histogram(input, bin_edges, num_bins, range, weight, density)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(hist), StorageBuffer::Igpu(edges)));
            }
            let hi = host_copy_buffer(input)?;
            let he = bin_edges.map(host_copy_buffer).transpose()?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let ev_cpu = match (bin_edges, he.as_ref()) {
                (Some(ev), Some(buf)) => Some(rebind_view(ev, buf)),
                _ => None,
            };
            let wv_cpu = match (weight, hw.as_ref()) {
                (Some(wv), Some(buf)) => Some(rebind_view(wv, buf)),
                _ => None,
            };
            let (hist, edges) = cpu_ops::run_histogram(
                cpu_pool(),
                rebind_view(input, &hi),
                ev_cpu,
                num_bins,
                range,
                wv_cpu,
                density,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, hist.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, edges.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(&Shape::new(&[b_count]), input.dtype),
                meta::empty_output(&Shape::new(&[b_count + 1]), input.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hi = host_copy_buffer(input)?;
                let he = bin_edges.map(host_copy_buffer).transpose()?;
                let hw = weight.map(host_copy_buffer).transpose()?;
                let ev_cpu = match (bin_edges, he.as_ref()) {
                    (Some(ev), Some(buf)) => Some(rebind_view(ev, buf)),
                    _ => None,
                };
                let wv_cpu = match (weight, hw.as_ref()) {
                    (Some(wv), Some(buf)) => Some(rebind_view(wv, buf)),
                    _ => None,
                };
                cpu_ops::run_histogram(
                    cpu_pool(),
                    rebind_view(input, &hi),
                    ev_cpu,
                    num_bins,
                    range,
                    wv_cpu,
                    density,
                )
            })
        }
    }
}

/// Dispatches elementwise `isin(elements, test_elements, invert)` returning `DType::Bool`
/// matching `elements.shape()` across CPU, OpenCL iGPU, and Meta.
pub fn run_isin(
    elements: TensorView<'_>,
    test_elements: TensorView<'_>,
    invert: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(elements.device(), test_elements.device(), "isin")?;
    cpu_ops::ensure_real_scalar_dtype(elements.dtype, "isin")?;
    cpu_ops::ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
    match elements.device() {
        Device::Cpu => {
            let out = cpu_ops::run_isin(cpu_pool(), elements, test_elements, invert)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_compare_pair(elements.dtype, test_elements.dtype) {
                let (out, cu, hit) = ctx.run_isin(elements, test_elements, invert)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let he = host_copy_buffer(elements)?;
            let ht = host_copy_buffer(test_elements)?;
            let cpu_out = cpu_ops::run_isin(
                cpu_pool(),
                rebind_view(elements, &he),
                rebind_view(test_elements, &ht),
                invert,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(elements.shape, DType::Bool))
        }
        Device::Cuda(ord) => {
            let out = cuda::cuda_context_for_ordinal(ord)?.run_isin_cuda(
                elements,
                test_elements,
                invert,
            )?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let he = host_copy_buffer(elements)?;
            let ht = host_copy_buffer(test_elements)?;
            cpu_ops::run_isin(
                cpu_pool(),
                rebind_view(elements, &he),
                rebind_view(test_elements, &ht),
                invert,
            )
        }),
    }
}

/// Dispatches `cummax` (`is_max=true`) or `cummin` (`is_max=false`) along `dim`, returning
/// `(values [input.dtype], indices [DType::I64])` natively across CPU, OpenCL iGPU, and Meta.
pub fn run_cummax_or_cummin(
    input: TensorView<'_>,
    dim: usize,
    is_max: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let op = if is_max { "cummax" } else { "cummin" };
    cpu_ops::ensure_real_scalar_dtype(input.dtype, op)?;
    cpu_ops::validate_dim_or_scalar(input.shape, dim, op)?;
    match input.device() {
        Device::Cpu => {
            let (vals, idxs) = cpu_ops::run_cummax_or_cummin(cpu_pool(), input, dim, is_max)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_scalar(input.dtype) {
                let (vals, idxs, cu, hit) = ctx.run_cummax_or_cummin(input, dim, is_max)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hi = host_copy_buffer(input)?;
            let (vals, idxs) =
                cpu_ops::run_cummax_or_cummin(cpu_pool(), rebind_view(input, &hi), dim, is_max)?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(input.shape, input.dtype),
                meta::empty_output(input.shape, DType::I64),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hi = host_copy_buffer(input)?;
                cpu_ops::run_cummax_or_cummin(cpu_pool(), rebind_view(input, &hi), dim, is_max)
            })
        }
    }
}

/// Dispatches `cummax`/`cummin` backward (scatter-add of `grad_values` by `indices` along `dim`)
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_cumextremum_backward(
    grad_values: TensorView<'_>,
    indices: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_values.device(),
        indices.device(),
        "cumextremum_backward",
    )?;
    cpu_ops::validate_cumextremum_backward(&grad_values, &indices, dim)?;
    match grad_values.device() {
        Device::Cpu => {
            let out = cpu_ops::run_cumextremum_backward(cpu_pool(), grad_values, indices, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_values.dtype) {
                let (out, cu, hit) = ctx.run_cumextremum_backward(grad_values, indices, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_values)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_cumextremum_backward(
                cpu_pool(),
                rebind_view(grad_values, &hg),
                rebind_view(indices, &hi),
                dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(grad_values.shape, grad_values.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_values)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_cumextremum_backward(
                cpu_pool(),
                rebind_view(grad_values, &hg),
                rebind_view(indices, &hi),
                dim,
            )
        }),
    }
}

/// Dispatches numerically stable `logcumsumexp` along `dim` across CPU, OpenCL iGPU, and Meta.
pub fn run_logcumsumexp(input: TensorView<'_>, dim: usize) -> FireResult<StorageBuffer> {
    ensure_float_dtype(input.dtype, "logcumsumexp")?;
    cpu_ops::validate_dim_or_scalar(input.shape, dim, "logcumsumexp")?;
    match input.device() {
        Device::Cpu => {
            let out = cpu_ops::run_logcumsumexp(cpu_pool(), input, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (out, cu, hit) = ctx.run_logcumsumexp(input, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hi = host_copy_buffer(input)?;
            let cpu_out = cpu_ops::run_logcumsumexp(cpu_pool(), rebind_view(input, &hi), dim)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(input.shape, input.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hi = host_copy_buffer(input)?;
            cpu_ops::run_logcumsumexp(cpu_pool(), rebind_view(input, &hi), dim)
        }),
    }
}

/// Dispatches log-safe analytical `logcumsumexp` backward along `dim` across CPU, iGPU, and Meta.
pub fn run_logcumsumexp_backward(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    out: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), input.device(), "logcumsumexp_backward")?;
    ensure_same_device(input.device(), out.device(), "logcumsumexp_backward")?;
    cpu_ops::validate_logcumsumexp_backward(&grad_out, &input, &out, dim)?;
    match input.device() {
        Device::Cpu => {
            let gi = cpu_ops::run_logcumsumexp_backward(cpu_pool(), grad_out, input, out, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (gi, cu, hit) = ctx.run_logcumsumexp_backward(grad_out, input, out, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(input)?;
            let ho = host_copy_buffer(out)?;
            let cpu_out = cpu_ops::run_logcumsumexp_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(input, &hx),
                rebind_view(out, &ho),
                dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(input.shape, input.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(input)?;
            let ho = host_copy_buffer(out)?;
            cpu_ops::run_logcumsumexp_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(input, &hx),
                rebind_view(out, &ho),
                dim,
            )
        }),
    }
}
