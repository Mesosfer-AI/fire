//! Wave 10 Group 20 backend dispatchers for complementary tensor, distance, search, histogram,
//! scan, float-manipulation, and integer/bitwise operations across CPU, OpenCL iGPU
//! (`cpu_fallback_ops == 0` for `F32`/`F16`/`BF16` and `I8`/`U8`/`I16`/`U16`/`I32`/`U32`/`I64`/`U64`/`Bool`), and Meta.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::comp_tensor_ops as cpu_ops;
use crate::cpu::ensure_float_dtype;
use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_bitwise_not, run_cuda_or_rocm_cdist, run_cuda_or_rocm_comp_float_binary,
    run_cuda_or_rocm_comp_int_binary, run_cuda_or_rocm_searchsorted,
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_pair,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::igpu::kernels_comp_tensor::{
    is_igpu_native_compare_pair, is_igpu_native_histc, is_igpu_native_histogram_range,
    is_igpu_native_scalar,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

// ============================================================================
// Public Enums (Re-exported at crate root via `pub use dispatch_comp_tensor::*;`)
// ============================================================================

/// Complementary broadcasted floating-point binary operations with PyTorch 2.14.1 parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompFloatBinaryOp {
    Hypot,
    Copysign,
    Nextafter,
    Heaviside,
}

/// Complementary broadcasted integer and bitwise binary operations with PyTorch 2.14.1 parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompIntBinaryOp {
    Gcd,
    Lcm,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseLeftShift,
    BitwiseRightShift,
}

// ============================================================================
// 1. Pairwise p-Norm Distance: `cdist` & `cdist_backward`
// ============================================================================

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

// ============================================================================
// 2. Binary Search: `searchsorted`
// ============================================================================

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

// ============================================================================
// 3. Histograms: `histc` & `histogram`
// ============================================================================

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

// ============================================================================
// 4. Set Membership: `isin`
// ============================================================================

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
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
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

// ============================================================================
// 5. Cumulative Extrema: `cummax`, `cummin`, & `cumextremum_backward`
// ============================================================================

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

// ============================================================================
// 6. Cumulative LogSumExp: `logcumsumexp` & `logcumsumexp_backward`
// ============================================================================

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

// ============================================================================
// 7. Complementary Float Binary Ops, `frexp`, and `ldexp`
// ============================================================================

/// Dispatches broadcasted `CompFloatBinaryOp` (`Hypot`, `Copysign`, `Nextafter`, `Heaviside`)
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_comp_float_binary(
    op: CompFloatBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "comp_float_binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    ensure_float_dtype(a.dtype, "comp_float_binary")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_comp_float_binary(cpu_pool(), op, a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_comp_float_binary(op, a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu_ops::run_comp_float_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            run_cuda_or_rocm_comp_float_binary(op, a, b, &out_shape)
        }
    }
}

/// Dispatches `frexp(x)` returning `(mantissa [x.dtype], exponent [DType::I32])`
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_frexp(x: TensorView<'_>) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_float_dtype(x.dtype, "frexp")?;
    match x.device() {
        Device::Cpu => {
            let (m, e) = cpu_ops::run_frexp(cpu_pool(), x)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(m), StorageBuffer::Cpu(e)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (m, e, cu, hit) = ctx.run_frexp(x)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(m), StorageBuffer::Igpu(e)));
            }
            let hx = host_copy_buffer(x)?;
            let (m, e) = cpu_ops::run_frexp(cpu_pool(), rebind_view(x, &hx))?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, m.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, e.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(x.shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_frexp(cpu_pool(), rebind_view(x, &hx))
            })
        }
    }
}

/// Dispatches broadcasted `ldexp(x, exp) = x * 2^exp` natively across CPU,
/// OpenCL iGPU (`x` in `F32`/`F16`/`BF16`, `exp` in `I8`/`U8`/`I32`/`I64`/`Bool`), and Meta.
pub fn run_ldexp(x: TensorView<'_>, exp: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), exp.device(), "ldexp")?;
    ensure_float_dtype(x.dtype, "ldexp")?;
    cpu_ops::ensure_int_or_bool_dtype(exp.dtype, "ldexp")?;
    let out_shape = Shape::broadcast(x.shape, exp.shape)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_ldexp(cpu_pool(), x, exp)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) && is_igpu_native_scalar(exp.dtype) {
                let (shape, out, cu, hit) = ctx.run_ldexp(x, exp)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let he = host_copy_buffer(exp)?;
            let (shape, cpu_out) =
                cpu_ops::run_ldexp(cpu_pool(), rebind_view(x, &hx), rebind_view(exp, &he))?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = x.strides.expand(x.shape, &out_shape)?;
            let _ = exp.strides.expand(exp.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let he = host_copy_buffer(exp)?;
                cpu_ops::run_ldexp(cpu_pool(), rebind_view(x, &hx), rebind_view(exp, &he))
            })
        }
    }
}

// ============================================================================
// 8. Complementary Integer & Bitwise Ops: `gcd`, `lcm`, `bitwise_*`
// ============================================================================

/// Dispatches broadcasted `CompIntBinaryOp` (`Gcd`, `Lcm`, `BitwiseAnd`/`Or`/`Xor`,
/// `BitwiseLeftShift`, `BitwiseRightShift`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_comp_int_binary(
    op: CompIntBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "comp_int_binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op:?}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    cpu_ops::ensure_comp_int_dtype(op, a.dtype)?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_comp_int_binary(cpu_pool(), op, a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_scalar(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_comp_int_binary(op, a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu_ops::run_comp_int_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_comp_int_binary(op, a, b, &out_shape),
    }
}

/// Dispatches `bitwise_not` (`!b` on `Bool`, bitwise complement `!x` on all integer dtypes)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_bitwise_not(a: TensorView<'_>) -> FireResult<StorageBuffer> {
    cpu_ops::ensure_int_or_bool_dtype(a.dtype, "bitwise_not")?;
    match a.device() {
        Device::Cpu => {
            let out = cpu_ops::run_bitwise_not(cpu_pool(), a)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_scalar(a.dtype) {
                let (out, cu, hit) = ctx.run_bitwise_not(a)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let cpu_out = cpu_ops::run_bitwise_not(cpu_pool(), rebind_view(a, &ha))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(a.shape, a.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_bitwise_not(a),
    }
}

/// Dispatches broadcasted exact two's-complement wrapping integer subtraction (`a.wrapping_sub(b)`)
/// natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta for `I8`, `U8`, `I32`, `I64`.
pub fn run_int_sub_wrap(
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "int_sub_wrap")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "int_sub_wrap: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    cpu_ops::ensure_int_dtype(a.dtype, "int_sub_wrap")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_int_sub_wrap(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (shape, out, cu, hit) = ctx.run_int_sub_wrap(a, b)?;
            record_igpu_op(cu, hit);
            Ok((shape, StorageBuffer::Igpu(out)))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, a.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                cpu_ops::run_int_sub_wrap(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
            })
        }
    }
}

// ============================================================================
// Comprehensive Unit Tests (CPU + OpenCL iGPU Zero-Fallback + Meta)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{execution_stats, igpu_is_available};
    use fire_types::Strides;

    fn test_devices() -> Vec<Device> {
        let mut devs = vec![Device::Cpu];
        if igpu_is_available() {
            devs.push(Device::Igpu);
        }
        devs
    }

    fn make_f32(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_f64(dev: Device, data: &[f64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_f16(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_bf16(dev: Device, data: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_i32(dev: Device, data: &[i32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_i64(dev: Device, data: &[i64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_i8(dev: Device, data: &[i8]) -> FireResult<StorageBuffer> {
        let bytes: Vec<u8> = data.iter().map(|&x| x as u8).collect();
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_u8(dev: Device, data: &[u8]) -> FireResult<StorageBuffer> {
        StorageBuffer::from_bytes(dev, data)
    }

    fn make_bool(dev: Device, data: &[bool]) -> FireResult<StorageBuffer> {
        let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn read_f16(buf: &StorageBuffer) -> FireResult<Vec<f32>> {
        let bytes = buf.copy_to_host_bytes()?;
        let (chunks, _) = bytes.as_chunks::<2>();
        Ok(chunks
            .iter()
            .map(|&c| DType::f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect())
    }

    fn read_bf16(buf: &StorageBuffer) -> FireResult<Vec<f32>> {
        let bytes = buf.copy_to_host_bytes()?;
        let (chunks, _) = bytes.as_chunks::<2>();
        Ok(chunks
            .iter()
            .map(|&c| DType::bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect())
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

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{ctx}[{i}]: expected NaN, got {a}");
            } else if e.is_infinite() {
                assert_eq!(a, e, "{ctx}[{i}]: expected {e}, got {a}");
            } else {
                assert!(
                    (a - e).abs() <= tol,
                    "{ctx}[{i}]: actual={a}, expected={e}, diff={} > tol={tol}",
                    (a - e).abs()
                );
            }
        }
    }

    #[test]
    fn test_cdist_forward_and_backward_all_p_and_broadcast() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // 1. 2D cdist with identical point pair to verify zero-grad guard (no NaN)
            let x1_data = vec![0.0f32, 0.0, 1.0, 4.0, -2.0, 3.0]; // [3, 2]
            let x2_data = vec![0.0f32, 0.0, 4.0, 0.0]; // [2, 2]
            let s1 = Shape::new(&[3, 2]);
            let st1 = Strides::contiguous(&s1);
            let s2 = Shape::new(&[2, 2]);
            let st2 = Strides::contiguous(&s2);
            let b1 = make_f32(dev, &x1_data)?;
            let b2 = make_f32(dev, &x2_data)?;
            let v1 = view(&b1, &s1, &st1, DType::F32);
            let v2 = view(&b2, &s2, &st2, DType::F32);

            for &p in &[0.0f64, 1.0, 2.0, 3.0, 0.5, f64::INFINITY] {
                let (os, dist_buf) = run_cdist(v1, v2, p)?;
                assert_eq!(os.dims(), &[3, 2]);
                let d_host = dist_buf.copy_to_host_f32()?;
                assert_eq!(d_host[0], 0.0, "identical point dist must be 0 for p={p}");

                if p == 2.0 {
                    // (0,0)-(4,0)=4; (1,4)-(0,0)=sqrt(17); (1,4)-(4,0)=5; (-2,3)-(0,0)=sqrt(13); (-2,3)-(4,0)=sqrt(45)
                    assert_close(
                        &d_host,
                        &[
                            0.0,
                            4.0,
                            17.0f32.sqrt(),
                            5.0,
                            13.0f32.sqrt(),
                            45.0f32.sqrt(),
                        ],
                        1e-5,
                        "cdist L2",
                    );
                } else if p == 1.0 {
                    assert_close(&d_host, &[0.0, 4.0, 5.0, 7.0, 5.0, 9.0], 1e-5, "cdist L1");
                } else if p == 0.0 {
                    assert_close(&d_host, &[0.0, 1.0, 2.0, 2.0, 2.0, 2.0], 1e-5, "cdist L0");
                } else if p.is_infinite() {
                    assert_close(&d_host, &[0.0, 4.0, 4.0, 4.0, 3.0, 6.0], 1e-5, "cdist Linf");
                }

                // Backward with non-uniform grad_out
                let g_data = vec![1.5f32, -0.5, 2.0, 0.75, -1.25, 0.5];
                let gb = make_f32(dev, &g_data)?;
                let ost = Strides::contiguous(&os);
                let (gx1, gx2) = run_cdist_backward(
                    view(&gb, &os, &ost, DType::F32),
                    v1,
                    v2,
                    view(&dist_buf, &os, &ost, DType::F32),
                    p,
                )?;
                let gx1_h = gx1.copy_to_host_f32()?;
                let gx2_h = gx2.copy_to_host_f32()?;
                assert!(
                    gx1_h.iter().all(|v| v.is_finite()) && gx2_h.iter().all(|v| v.is_finite()),
                    "cdist backward produced non-finite grad for p={p}"
                );
                if p == 0.0 {
                    assert_eq!(gx1_h, vec![0.0; 6]);
                    assert_eq!(gx2_h, vec![0.0; 4]);
                }
            }

            // 2. Finite-difference gradient check on smooth non-identical points for p=1, 2, 3, inf
            let p1 = vec![0.3f32, -1.2, 2.4, 0.7, -0.8, 1.5]; // [2, 3]
            let p2 = vec![-0.9f32, 0.5, -0.4, 1.8, -2.1, 0.1]; // [2, 3]
            let gs = vec![0.6f32, -1.1, 0.8, 1.3]; // [2, 2]
            let sp = Shape::new(&[2, 3]);
            let stp = Strides::contiguous(&sp);
            let sgo = Shape::new(&[2, 2]);
            let stgo = Strides::contiguous(&sgo);
            let bp1 = make_f32(dev, &p1)?;
            let bp2 = make_f32(dev, &p2)?;
            let bg = make_f32(dev, &gs)?;

            for &p in &[1.0f64, 2.0, 3.0, f64::INFINITY] {
                let (_, db) = run_cdist(
                    view(&bp1, &sp, &stp, DType::F32),
                    view(&bp2, &sp, &stp, DType::F32),
                    p,
                )?;
                let (gx1, gx2) = run_cdist_backward(
                    view(&bg, &sgo, &stgo, DType::F32),
                    view(&bp1, &sp, &stp, DType::F32),
                    view(&bp2, &sp, &stp, DType::F32),
                    view(&db, &sgo, &stgo, DType::F32),
                    p,
                )?;
                let gx1_h = gx1.copy_to_host_f32()?;
                let gx2_h = gx2.copy_to_host_f32()?;

                let eps = 1e-3f32;
                let loss_at = |a: &[f32], b: &[f32]| -> FireResult<f32> {
                    let ba = make_f32(Device::Cpu, a)?;
                    let bb = make_f32(Device::Cpu, b)?;
                    let (_, out) = run_cdist(
                        view(&ba, &sp, &stp, DType::F32),
                        view(&bb, &sp, &stp, DType::F32),
                        p,
                    )?;
                    let dv = out.copy_to_host_f32()?;
                    Ok(dv.iter().zip(gs.iter()).map(|(d, g)| d * g).sum())
                };
                for idx in 0..p1.len() {
                    let mut ap = p1.clone();
                    let mut am = p1.clone();
                    ap[idx] += eps;
                    am[idx] -= eps;
                    let num = (loss_at(&ap, &p2)? - loss_at(&am, &p2)?) / (2.0 * eps);
                    assert!(
                        (gx1_h[idx] - num).abs() < 2e-3,
                        "cdist bwd x1 p={p} [{idx}]: got {}, num={num}",
                        gx1_h[idx]
                    );

                    let mut bp = p2.clone();
                    let mut bm = p2.clone();
                    bp[idx] += eps;
                    bm[idx] -= eps;
                    let num2 = (loss_at(&p1, &bp)? - loss_at(&p1, &bm)?) / (2.0 * eps);
                    assert!(
                        (gx2_h[idx] - num2).abs() < 2e-3,
                        "cdist bwd x2 p={p} [{idx}]: got {}, num={num2}",
                        gx2_h[idx]
                    );
                }
            }

            // 3. Batched broadcast [2, 1, 2, 2] x [1, 3, 2, 2] -> [2, 3, 2, 2] + backward reduction
            let bx1_s = Shape::new(&[2, 1, 2, 2]);
            let bx1_st = Strides::contiguous(&bx1_s);
            let bx2_s = Shape::new(&[1, 3, 2, 2]);
            let bx2_st = Strides::contiguous(&bx2_s);
            let bx1_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.5 - 1.0).collect();
            let bx2_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 + 0.3).collect();
            let bb1 = make_f32(dev, &bx1_data)?;
            let bb2 = make_f32(dev, &bx2_data)?;
            let (bos, bdist) = run_cdist(
                view(&bb1, &bx1_s, &bx1_st, DType::F32),
                view(&bb2, &bx2_s, &bx2_st, DType::F32),
                2.0,
            )?;
            assert_eq!(bos.dims(), &[2, 3, 2, 2]);
            let bost = Strides::contiguous(&bos);
            let bgo = make_f32(dev, &vec![1.0f32; bos.numel()])?;
            let (bgx1, bgx2) = run_cdist_backward(
                view(&bgo, &bos, &bost, DType::F32),
                view(&bb1, &bx1_s, &bx1_st, DType::F32),
                view(&bb2, &bx2_s, &bx2_st, DType::F32),
                view(&bdist, &bos, &bost, DType::F32),
                2.0,
            )?;
            assert_eq!(bgx1.byte_len(), 8 * 4);
            assert_eq!(bgx2.byte_len(), 12 * 4);

            // Compare iGPU broadcasted backward against CPU reference
            if dev == Device::Igpu {
                let c1 = make_f32(Device::Cpu, &bx1_data)?;
                let c2 = make_f32(Device::Cpu, &bx2_data)?;
                let (_, cdist) = run_cdist(
                    view(&c1, &bx1_s, &bx1_st, DType::F32),
                    view(&c2, &bx2_s, &bx2_st, DType::F32),
                    2.0,
                )?;
                let cgo = make_f32(Device::Cpu, &vec![1.0f32; bos.numel()])?;
                let (cgx1, cgx2) = run_cdist_backward(
                    view(&cgo, &bos, &bost, DType::F32),
                    view(&c1, &bx1_s, &bx1_st, DType::F32),
                    view(&c2, &bx2_s, &bx2_st, DType::F32),
                    view(&cdist, &bos, &bost, DType::F32),
                    2.0,
                )?;
                assert_close(
                    &bgx1.copy_to_host_f32()?,
                    &cgx1.copy_to_host_f32()?,
                    1e-4,
                    "cdist bcast bwd gx1",
                );
                assert_close(
                    &bgx2.copy_to_host_f32()?,
                    &cgx2.copy_to_host_f32()?,
                    1e-4,
                    "cdist bcast bwd gx2",
                );
            }

            // 4. Empty M == 0 -> all zeros without touching empty buffer raw_mem
            let e_buf = StorageBuffer::alloc_zeroed(dev, 0)?;
            let em1 = Shape::new(&[2, 0]);
            let em1_st = Strides::contiguous(&em1);
            let em2 = Shape::new(&[3, 0]);
            let em2_st = Strides::contiguous(&em2);
            let (ems, emo) = run_cdist(
                view(&e_buf, &em1, &em1_st, DType::F32),
                view(&e_buf, &em2, &em2_st, DType::F32),
                2.0,
            )?;
            assert_eq!(ems.dims(), &[2, 3]);
            assert_eq!(emo.copy_to_host_f32()?, vec![0.0f32; 6]);

            // 5. F16/BF16 native check
            let bf1 = make_bf16(dev, &[1.0, 2.0, 4.0, 6.0])?;
            let bf2 = make_bf16(dev, &[1.0, 2.0])?;
            let sf1 = Shape::new(&[2, 2]);
            let stf1 = Strides::contiguous(&sf1);
            let sf2 = Shape::new(&[1, 2]);
            let stf2 = Strides::contiguous(&sf2);
            let (_, bf_out) = run_cdist(
                view(&bf1, &sf1, &stf1, DType::BF16),
                view(&bf2, &sf2, &stf2, DType::BF16),
                2.0,
            )?;
            assert_close(&read_bf16(&bf_out)?, &[0.0, 5.0], 0.05, "cdist bf16");

            // Validation errors
            assert!(run_cdist(v1, v2, -1.0).is_err());
            assert!(run_cdist(v1, v2, f64::NAN).is_err());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "cdist on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_searchsorted_1d_nd_dtypes_and_nan() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // 1D float boundaries with 2D values including duplicates and NaN
            let b_s = Shape::new(&[4]);
            let b_st = Strides::contiguous(&b_s);
            let v_s = Shape::new(&[2, 3]);
            let v_st = Strides::contiguous(&v_s);
            let bb = make_f32(dev, &[1.0, 3.0, 3.0, 7.0])?;
            let vb = make_f32(dev, &[0.0, 3.0, 5.0, 7.0, 9.0, f32::NAN])?;

            let left_i64 = run_searchsorted(
                view(&bb, &b_s, &b_st, DType::F32),
                view(&vb, &v_s, &v_st, DType::F32),
                false,
                false,
            )?;
            assert_eq!(left_i64.copy_to_host_i64()?, vec![0, 1, 3, 3, 4, 4]);

            let right_i32 = run_searchsorted(
                view(&bb, &b_s, &b_st, DType::F32),
                view(&vb, &v_s, &v_st, DType::F32),
                true,
                true,
            )?;
            assert_eq!(right_i32.copy_to_host_i32()?, vec![0, 3, 3, 4, 4, 4]);

            // N-D boundaries [2, 3] with N-D values [2, 2]
            let nb_s = Shape::new(&[2, 3]);
            let nb_st = Strides::contiguous(&nb_s);
            let nv_s = Shape::new(&[2, 2]);
            let nv_st = Strides::contiguous(&nv_s);
            let nbb = make_i64(dev, &[10, 20, 30, -5, 0, 5])?;
            let nvb = make_i64(dev, &[20, 35, -10, 0])?;
            let nd_left = run_searchsorted(
                view(&nbb, &nb_s, &nb_st, DType::I64),
                view(&nvb, &nv_s, &nv_st, DType::I64),
                false,
                false,
            )?;
            assert_eq!(nd_left.copy_to_host_i64()?, vec![1, 3, 0, 1]);
            let nd_right = run_searchsorted(
                view(&nbb, &nb_s, &nb_st, DType::I64),
                view(&nvb, &nv_s, &nv_st, DType::I64),
                true,
                true,
            )?;
            assert_eq!(nd_right.copy_to_host_i32()?, vec![2, 3, 0, 2]);

            // Empty boundaries [0] with non-empty values [3]
            let eb_s = Shape::new(&[0]);
            let eb_st = Strides::contiguous(&eb_s);
            let ev_s = Shape::new(&[3]);
            let ev_st = Strides::contiguous(&ev_s);
            let eb = StorageBuffer::alloc_zeroed(dev, 0)?;
            let ev = make_i32(dev, &[1, 2, 3])?;
            let e_out = run_searchsorted(
                view(&eb, &eb_s, &eb_st, DType::I32),
                view(&ev, &ev_s, &ev_st, DType::I32),
                false,
                true,
            )?;
            assert_eq!(e_out.copy_to_host_i32()?, vec![0, 0, 0]);

            // 0-D scalar value against 1-D boundaries
            let sc_s = Shape::scalar();
            let sc_st = Strides::contiguous(&sc_s);
            let sc_b = make_f32(dev, &[3.0])?;
            let sc_out = run_searchsorted(
                view(&bb, &b_s, &b_st, DType::F32),
                view(&sc_b, &sc_s, &sc_st, DType::F32),
                true,
                false,
            )?;
            assert_eq!(sc_out.copy_to_host_i64()?, vec![3]);

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "searchsorted on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_histc_and_histogram_edge_cases() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // histc: closed right endpoint x == max lands in bins - 1; out-of-range & NaN ignored
            let s = Shape::new(&[7]);
            let st = Strides::contiguous(&s);
            let xb = make_f32(dev, &[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, f32::NAN])?;
            let h = run_histc(view(&xb, &s, &st, DType::F32), 3, 0.0, 3.0)?;
            assert_close(
                &h.copy_to_host_f32()?,
                &[1.0, 1.0, 2.0],
                1e-6,
                "histc closed max",
            );

            // histc auto-range (min == 0.0 && max == 0.0)
            let s2 = Shape::new(&[4]);
            let st2 = Strides::contiguous(&s2);
            let xb2 = make_f32(dev, &[1.0, 2.0, 1.0, 4.0])?;
            let h_auto = run_histc(view(&xb2, &s2, &st2, DType::F32), 3, 0.0, 0.0)?;
            assert_close(
                &h_auto.copy_to_host_f32()?,
                &[2.0, 1.0, 1.0],
                1e-6,
                "histc auto-range",
            );

            // histc constant input (min == max -> expanded ±1.0)
            let xb_const = make_f32(dev, &[5.0, 5.0, 5.0, 5.0])?;
            let h_const = run_histc(view(&xb_const, &s2, &st2, DType::F32), 4, 0.0, 0.0)?;
            assert_close(
                &h_const.copy_to_host_f32()?,
                &[0.0, 0.0, 4.0, 0.0],
                1e-6,
                "histc constant",
            );

            // histc empty input -> all zeros
            let e_s = Shape::new(&[0]);
            let e_st = Strides::contiguous(&e_s);
            let eb = StorageBuffer::alloc_zeroed(dev, 0)?;
            let h_empty = run_histc(view(&eb, &e_s, &e_st, DType::F32), 3, 0.0, 0.0)?;
            assert_eq!(h_empty.copy_to_host_f32()?, vec![0.0, 0.0, 0.0]);

            // histogram with explicit bin_edges, weight, and density=true
            let xh = make_f32(dev, &[0.5, 1.5, 2.5, 5.0])?;
            let wh = make_f32(dev, &[1.0, 2.0, 3.0, 4.0])?;
            let es = Shape::new(&[3]);
            let est = Strides::contiguous(&es);
            let edges_in = make_f32(dev, &[0.0, 2.0, 5.0])?; // widths: 2.0 and 3.0
            let (hist_w, edges_out) = run_histogram(
                view(&xh, &s2, &st2, DType::F32),
                Some(view(&edges_in, &es, &est, DType::F32)),
                0,
                None,
                Some(view(&wh, &s2, &st2, DType::F32)),
                false,
            )?;
            // bin 0 [0,2): 0.5 (w=1) + 1.5 (w=2) = 3.0
            // bin 1 [2,5]: 2.5 (w=3) + 5.0 (w=4) = 7.0
            assert_close(
                &hist_w.copy_to_host_f32()?,
                &[3.0, 7.0],
                1e-5,
                "histogram weighted",
            );
            assert_close(
                &edges_out.copy_to_host_f32()?,
                &[0.0, 2.0, 5.0],
                1e-5,
                "histogram edges",
            );

            let (hist_d, _) = run_histogram(
                view(&xh, &s2, &st2, DType::F32),
                Some(view(&edges_in, &es, &est, DType::F32)),
                0,
                None,
                Some(view(&wh, &s2, &st2, DType::F32)),
                true,
            )?;
            // total=10.0; bin 0: 3/(10*2)=0.15; bin 1: 7/(10*3)=7/30
            assert_close(
                &hist_d.copy_to_host_f32()?,
                &[0.15, 7.0 / 30.0],
                1e-5,
                "histogram density",
            );

            // histogram empty input auto-range spans [0.0, 1.0] (PyTorch Histogram.cpp:179-180)
            let (he_h, he_e) = run_histogram(
                view(&eb, &e_s, &e_st, DType::F32),
                None,
                2,
                None,
                None,
                false,
            )?;
            assert_close(
                &he_h.copy_to_host_f32()?,
                &[0.0, 0.0],
                1e-6,
                "histogram empty",
            );
            assert_close(
                &he_e.copy_to_host_f32()?,
                &[0.0, 0.5, 1.0],
                1e-6,
                "histogram empty edges",
            );

            // Validation errors
            assert!(run_histc(view(&xb, &s, &st, DType::F32), 0, 0.0, 1.0).is_err());
            let bad_edges = make_f32(dev, &[0.0, 3.0, 2.0])?;
            assert!(run_histogram(
                view(&xh, &s2, &st2, DType::F32),
                Some(view(&bad_edges, &es, &est, DType::F32)),
                0,
                None,
                None,
                false,
            )
            .is_err());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "histc/histogram on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_isin_float_int_bool_and_empty() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // Float with -0.0 == +0.0 and NaN != NaN
            let es = Shape::new(&[5]);
            let est = Strides::contiguous(&es);
            let ts = Shape::new(&[3]);
            let tst = Strides::contiguous(&ts);
            let eb = make_f32(dev, &[-0.0, 1.0, 2.0, f32::NAN, 4.0])?;
            let tb = make_f32(dev, &[0.0, f32::NAN, 4.0])?;
            let res = run_isin(
                view(&eb, &es, &est, DType::F32),
                view(&tb, &ts, &tst, DType::F32),
                false,
            )?;
            assert_eq!(
                res.copy_to_host_bool()?,
                vec![true, false, false, false, true]
            );
            let inv = run_isin(
                view(&eb, &es, &est, DType::F32),
                view(&tb, &ts, &tst, DType::F32),
                true,
            )?;
            assert_eq!(
                inv.copy_to_host_bool()?,
                vec![false, true, true, true, false]
            );

            // I64 exact 64-bit comparison (values > 2^53 that would collide in f32/f64!)
            let i_s = Shape::new(&[3]);
            let i_st = Strides::contiguous(&i_s);
            let i_t = Shape::new(&[2]);
            let i_tst = Strides::contiguous(&i_t);
            let big = (1i64 << 60) + 1;
            let big2 = (1i64 << 60) + 2;
            let ieb = make_i64(dev, &[big, big2, -42])?;
            let itb = make_i64(dev, &[big, 7])?;
            let ires = run_isin(
                view(&ieb, &i_s, &i_st, DType::I64),
                view(&itb, &i_t, &i_tst, DType::I64),
                false,
            )?;
            assert_eq!(ires.copy_to_host_bool()?, vec![true, false, false]);

            // Empty test_elements with invert=false and invert=true
            let empty_s = Shape::new(&[0]);
            let empty_st = Strides::contiguous(&empty_s);
            let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;
            let r_f = run_isin(
                view(&ieb, &i_s, &i_st, DType::I64),
                view(&empty_b, &empty_s, &empty_st, DType::I64),
                false,
            )?;
            assert_eq!(r_f.copy_to_host_bool()?, vec![false, false, false]);
            let r_t = run_isin(
                view(&ieb, &i_s, &i_st, DType::I64),
                view(&empty_b, &empty_s, &empty_st, DType::I64),
                true,
            )?;
            assert_eq!(r_t.copy_to_host_bool()?, vec![true, true, true]);

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "isin on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_cummax_cummin_ties_nan_and_backward() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // Ties + NaN latching rule: [3, 5, 5, 2, NaN, 9, NaN]
            let s = Shape::new(&[7]);
            let st = Strides::contiguous(&s);
            let xb = make_f32(dev, &[3.0, 5.0, 5.0, 2.0, f32::NAN, 9.0, f32::NAN])?;
            let (vmax, imax) = run_cummax_or_cummin(view(&xb, &s, &st, DType::F32), 0, true)?;
            assert_close(
                &vmax.copy_to_host_f32()?,
                &[3.0, 5.0, 5.0, 5.0, f32::NAN, f32::NAN, f32::NAN],
                1e-6,
                "cummax vals",
            );
            assert_eq!(imax.copy_to_host_i64()?, vec![0, 1, 2, 2, 4, 4, 4]);

            // cummin ties + NaN latching: [3, 1, 1, 2, NaN, -9, NaN]
            let xb2 = make_f32(dev, &[3.0, 1.0, 1.0, 2.0, f32::NAN, -9.0, f32::NAN])?;
            let (vmin, imin) = run_cummax_or_cummin(view(&xb2, &s, &st, DType::F32), 0, false)?;
            assert_close(
                &vmin.copy_to_host_f32()?,
                &[3.0, 1.0, 1.0, 1.0, f32::NAN, f32::NAN, f32::NAN],
                1e-6,
                "cummin vals",
            );
            assert_eq!(imin.copy_to_host_i64()?, vec![0, 1, 2, 2, 4, 4, 4]);

            // Backward scatter-add along dim=1 on 2D [2, 4]
            let s2 = Shape::new(&[2, 4]);
            let st2 = Strides::contiguous(&s2);
            let x2 = make_f32(dev, &[1.0, 4.0, 4.0, 2.0, 5.0, 3.0, 6.0, 1.0])?;
            let (_, idx2) = run_cummax_or_cummin(view(&x2, &s2, &st2, DType::F32), 1, true)?;
            // Row 0 indices: [0, 1, 2, 2]; Row 1 indices: [0, 0, 2, 2]
            assert_eq!(idx2.copy_to_host_i64()?, vec![0, 1, 2, 2, 0, 0, 2, 2]);
            let g2 = make_f32(dev, &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])?;
            let gi2 = run_cumextremum_backward(
                view(&g2, &s2, &st2, DType::F32),
                view(&idx2, &s2, &st2, DType::I64),
                1,
            )?;
            assert_close(
                &gi2.copy_to_host_f32()?,
                &[1.0, 2.0, 7.0, 0.0, 30.0, 0.0, 70.0, 0.0],
                1e-6,
                "cummax backward",
            );

            // Integer cummax on I32
            let xi = make_i32(dev, &[2, 2, 1, 5])?;
            let si = Shape::new(&[4]);
            let sti = Strides::contiguous(&si);
            let (vi, ii) = run_cummax_or_cummin(view(&xi, &si, &sti, DType::I32), 0, true)?;
            assert_eq!(vi.copy_to_host_i32()?, vec![2, 2, 2, 5]);
            assert_eq!(ii.copy_to_host_i64()?, vec![0, 1, 1, 3]);

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "cummax/cummin on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_logcumsumexp_forward_and_backward_stability() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // Extreme +1000 and -1000 values (must NOT overflow or produce NaN)
            let s = Shape::new(&[2, 3]);
            let st = Strides::contiguous(&s);
            let x_data = vec![1000.0f32, 1000.0, 1000.0, -1000.0, -1000.0, -1000.0];
            let xb = make_f32(dev, &x_data)?;
            let out = run_logcumsumexp(view(&xb, &s, &st, DType::F32), 1)?;
            let out_h = out.copy_to_host_f32()?;
            let ln2 = 2.0f32.ln();
            let ln3 = 3.0f32.ln();
            assert_close(
                &out_h,
                &[
                    1000.0,
                    1000.0 + ln2,
                    1000.0 + ln3,
                    -1000.0,
                    -1000.0 + ln2,
                    -1000.0 + ln3,
                ],
                1e-4,
                "logcumsumexp extreme",
            );

            // Backward on extreme values with positive & negative grad_out
            let g_data = vec![1.0f32, -2.0, 3.0, 1.0, -2.0, 3.0];
            let gb = make_f32(dev, &g_data)?;
            let gi = run_logcumsumexp_backward(
                view(&gb, &s, &st, DType::F32),
                view(&xb, &s, &st, DType::F32),
                view(&out, &s, &st, DType::F32),
                1,
            )?;
            // Analytical:
            // gi[0] = g0*1 + g1*(1/2) + g2*(1/3) = 1 - 1 + 1 = 1.0
            // gi[1] = g1*(1/2) + g2*(1/3) = -1 + 1 = 0.0
            // gi[2] = g2*(1/3) = 1.0
            assert_close(
                &gi.copy_to_host_f32()?,
                &[1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
                1e-4,
                "logcumsumexp bwd extreme",
            );

            // Finite-difference check on arbitrary values
            let xf = vec![0.3f32, -1.2, 2.1, 0.7];
            let gf = vec![0.5f32, -0.8, 1.4, -0.3];
            let sf = Shape::new(&[4]);
            let stf = Strides::contiguous(&sf);
            let bxf = make_f32(dev, &xf)?;
            let bgf = make_f32(dev, &gf)?;
            let of = run_logcumsumexp(view(&bxf, &sf, &stf, DType::F32), 0)?;
            let gif = run_logcumsumexp_backward(
                view(&bgf, &sf, &stf, DType::F32),
                view(&bxf, &sf, &stf, DType::F32),
                view(&of, &sf, &stf, DType::F32),
                0,
            )?
            .copy_to_host_f32()?;
            let eps = 1e-3f32;
            for idx in 0..4 {
                let mut xp = xf.clone();
                let mut xm = xf.clone();
                xp[idx] += eps;
                xm[idx] -= eps;
                let bp = make_f32(Device::Cpu, &xp)?;
                let bm = make_f32(Device::Cpu, &xm)?;
                let op =
                    run_logcumsumexp(view(&bp, &sf, &stf, DType::F32), 0)?.copy_to_host_f32()?;
                let om =
                    run_logcumsumexp(view(&bm, &sf, &stf, DType::F32), 0)?.copy_to_host_f32()?;
                let lp: f32 = op.iter().zip(gf.iter()).map(|(y, g)| y * g).sum();
                let lm: f32 = om.iter().zip(gf.iter()).map(|(y, g)| y * g).sum();
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (gif[idx] - num).abs() < 2e-3,
                    "logcumsumexp bwd [{idx}]: got {}, num={num}",
                    gif[idx]
                );
            }

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "logcumsumexp on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_comp_float_binary_frexp_ldexp() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            let s = Shape::new(&[4]);
            let st = Strides::contiguous(&s);

            // Hypot (including inf + NaN -> inf per IEEE-754)
            let a = make_f32(dev, &[3.0, 5.0, f32::INFINITY, 1.0])?;
            let b = make_f32(dev, &[4.0, 12.0, f32::NAN, f32::NAN])?;
            let (_, hyp) = run_comp_float_binary(
                CompFloatBinaryOp::Hypot,
                view(&a, &s, &st, DType::F32),
                view(&b, &s, &st, DType::F32),
            )?;
            assert_close(
                &hyp.copy_to_host_f32()?,
                &[5.0, 13.0, f32::INFINITY, f32::NAN],
                1e-5,
                "hypot",
            );

            // Copysign preserving IEEE -0.0 sign bit
            let ca = make_f32(dev, &[1.0, -2.0, 0.0, 3.0])?;
            let cb = make_f32(dev, &[-0.0, 0.0, -1.0, -5.0])?;
            let (_, cs) = run_comp_float_binary(
                CompFloatBinaryOp::Copysign,
                view(&ca, &s, &st, DType::F32),
                view(&cb, &s, &st, DType::F32),
            )?;
            let cs_h = cs.copy_to_host_f32()?;
            assert_eq!(cs_h[0], -1.0);
            assert_eq!(cs_h[1], 2.0);
            assert_eq!(
                cs_h[2].to_bits(),
                (-0.0f32).to_bits(),
                "copysign must preserve -0.0"
            );
            assert_eq!(cs_h[3], -3.0);

            // Nextafter exact ULP in F32 and F16
            let na = make_f32(dev, &[1.0, 1.0, 0.0, 0.0])?;
            let nb = make_f32(dev, &[2.0, 0.0, 1.0, -0.0])?;
            let (_, nx) = run_comp_float_binary(
                CompFloatBinaryOp::Nextafter,
                view(&na, &s, &st, DType::F32),
                view(&nb, &s, &st, DType::F32),
            )?;
            let nx_h = nx.copy_to_host_f32()?;
            assert_eq!(nx_h[0].to_bits(), 1.0f32.to_bits() + 1);
            assert_eq!(nx_h[1].to_bits(), 1.0f32.to_bits() - 1);
            assert_eq!(nx_h[2].to_bits(), 1u32);
            assert_eq!(nx_h[3].to_bits(), (-0.0f32).to_bits());

            // Nextafter exact ULP in F16
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let f16_a = make_f16(dev, &[1.0, 1.0])?;
            let f16_b = make_f16(dev, &[2.0, 0.0])?;
            let (_, f16_nx) = run_comp_float_binary(
                CompFloatBinaryOp::Nextafter,
                view(&f16_a, &s2, &st2, DType::F16),
                view(&f16_b, &s2, &st2, DType::F16),
            )?;
            let f16_vals = read_f16(&f16_nx)?;
            assert_eq!(f16_vals[0], 1.0 + 1.0 / 1024.0);
            assert_eq!(f16_vals[1], 1.0 - 1.0 / 2048.0);

            // Heaviside with broadcast [2, 1] x [1, 3]
            let ha_s = Shape::new(&[2, 1]);
            let ha_st = Strides::contiguous(&ha_s);
            let hb_s = Shape::new(&[1, 3]);
            let hb_st = Strides::contiguous(&hb_s);
            let ha = make_f32(dev, &[-1.0, 0.0])?;
            let hb = make_f32(dev, &[0.5, f32::NAN, 2.0])?;
            let (hs, hv) = run_comp_float_binary(
                CompFloatBinaryOp::Heaviside,
                view(&ha, &ha_s, &ha_st, DType::F32),
                view(&hb, &hb_s, &hb_st, DType::F32),
            )?;
            assert_eq!(hs.dims(), &[2, 3]);
            assert_close(
                &hv.copy_to_host_f32()?,
                &[0.0, 0.0, 0.0, 0.5, f32::NAN, 2.0],
                1e-6,
                "heaviside",
            );

            // frexp & ldexp exact round-trip + edge cases (0.0, -0.0, -0.75, 6.0, subnormal, inf)
            let fs = Shape::new(&[6]);
            let fst = Strides::contiguous(&fs);
            let sub = f32::from_bits(1);
            let fx = make_f32(dev, &[0.0, -0.0, -0.75, 6.0, sub, f32::INFINITY])?;
            let (mant, exp) = run_frexp(view(&fx, &fs, &fst, DType::F32))?;
            let m_h = mant.copy_to_host_f32()?;
            let e_h = exp.copy_to_host_i32()?;
            assert_eq!(m_h[0].to_bits(), 0.0f32.to_bits());
            assert_eq!(e_h[0], 0);
            assert_eq!(m_h[1].to_bits(), (-0.0f32).to_bits());
            assert_eq!(e_h[1], 0);
            assert_eq!(m_h[2], -0.75);
            assert_eq!(e_h[2], 0);
            assert_eq!(m_h[3], 0.75);
            assert_eq!(e_h[3], 3);
            assert_eq!(m_h[4], 0.5);
            assert_eq!(e_h[4], -148);
            assert_eq!(m_h[5], f32::INFINITY);
            assert_eq!(e_h[5], 0);

            let (ls, recon) = run_ldexp(
                view(&mant, &fs, &fst, DType::F32),
                view(&exp, &fs, &fst, DType::I32),
            )?;
            assert_eq!(ls.dims(), &[6]);
            let r_h = recon.copy_to_host_f32()?;
            assert_eq!(r_h[0].to_bits(), 0.0f32.to_bits());
            assert_eq!(r_h[1].to_bits(), (-0.0f32).to_bits());
            assert_eq!(r_h[2], -0.75);
            assert_eq!(r_h[3], 6.0);
            assert_eq!(r_h[4].to_bits(), sub.to_bits());
            assert_eq!(r_h[5], f32::INFINITY);

            // ldexp with I64 huge exponent clamping (must not wrap)
            let huge_e = make_i64(dev, &[10_000_000_000, -10_000_000_000])?;
            let lx = make_f32(dev, &[1.0, -1.0])?;
            let (_, l_out) = run_ldexp(
                view(&lx, &s2, &st2, DType::F32),
                view(&huge_e, &s2, &st2, DType::I64),
            )?;
            let lh = l_out.copy_to_host_f32()?;
            assert_eq!(lh[0], f32::INFINITY);
            assert_eq!(lh[1].to_bits(), (-0.0f32).to_bits());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "comp_float_binary/frexp/ldexp on iGPU must have zero CPU fallback"
                );
            }
        }

        // F64 exact nextafter on CPU
        let s = Shape::new(&[2]);
        let st = Strides::contiguous(&s);
        let a64 = make_f64(Device::Cpu, &[1.0, 0.0])?;
        let b64 = make_f64(Device::Cpu, &[2.0, -1.0])?;
        let (_, nx64) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&a64, &s, &st, DType::F64),
            view(&b64, &s, &st, DType::F64),
        )?;
        let out64 = nx64.copy_to_host_f64()?;
        assert_eq!(out64[0].to_bits(), 1.0f64.to_bits() + 1);
        assert_eq!(out64[1].to_bits(), 0x8000_0000_0000_0001u64);
        Ok(())
    }

    #[test]
    fn test_comp_int_binary_and_bitwise_not_all_dtypes() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // Gcd & Lcm on I32 including negatives, zeros, and overflow-safe large common factor
            let s = Shape::new(&[4]);
            let st = Strides::contiguous(&s);
            let a = make_i32(dev, &[0, -12, 1_000_000_000, 18])?;
            let b = make_i32(dev, &[0, 18, 1_000_000_000, 0])?;
            let (_, g) = run_comp_int_binary(
                CompIntBinaryOp::Gcd,
                view(&a, &s, &st, DType::I32),
                view(&b, &s, &st, DType::I32),
            )?;
            assert_eq!(g.copy_to_host_i32()?, vec![0, 6, 1_000_000_000, 18]);

            let (_, l) = run_comp_int_binary(
                CompIntBinaryOp::Lcm,
                view(&a, &s, &st, DType::I32),
                view(&b, &s, &st, DType::I32),
            )?;
            assert_eq!(l.copy_to_host_i32()?, vec![0, 36, 1_000_000_000, 0]);

            // Arithmetic right shift on I8 vs logical right shift on U8
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let i8_a = make_i8(dev, &[-8, -1, 16])?;
            let i8_b = make_i8(dev, &[1, 3, 2])?;
            let (_, i8_rs) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&i8_a, &s3, &st3, DType::I8),
                view(&i8_b, &s3, &st3, DType::I8),
            )?;
            assert_eq!(i8_rs.copy_to_host_i8()?, vec![-4, -1, 4]);

            let u8_a = make_u8(dev, &[0x80, 0xFF, 0x0F])?;
            let u8_b = make_u8(dev, &[1, 4, 2])?;
            let (_, u8_rs) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&u8_a, &s3, &st3, DType::U8),
                view(&u8_b, &s3, &st3, DType::U8),
            )?;
            assert_eq!(u8_rs.copy_to_host_bytes()?, vec![0x40, 0x0F, 0x03]);

            // Left shift with broadcast [2, 1] x [1, 3] on I64
            let ls_a = Shape::new(&[2, 1]);
            let ls_ast = Strides::contiguous(&ls_a);
            let ls_b = Shape::new(&[1, 3]);
            let ls_bst = Strides::contiguous(&ls_b);
            let la = make_i64(dev, &[1, -1])?;
            let lb = make_i64(dev, &[0, 3, 64])?;
            let (lsh_s, lsh) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseLeftShift,
                view(&la, &ls_a, &ls_ast, DType::I64),
                view(&lb, &ls_b, &ls_bst, DType::I64),
            )?;
            assert_eq!(lsh_s.dims(), &[2, 3]);
            assert_eq!(lsh.copy_to_host_i64()?, vec![1, 8, 0, -1, -8, 0]);

            // Bitwise And/Or/Xor/Not on Bool + Not on I32
            let bs = Shape::new(&[4]);
            let bst = Strides::contiguous(&bs);
            let ba = make_bool(dev, &[false, false, true, true])?;
            let bb = make_bool(dev, &[false, true, false, true])?;
            let (_, band) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseAnd,
                view(&ba, &bs, &bst, DType::Bool),
                view(&bb, &bs, &bst, DType::Bool),
            )?;
            assert_eq!(band.copy_to_host_bool()?, vec![false, false, false, true]);
            let (_, bor) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseOr,
                view(&ba, &bs, &bst, DType::Bool),
                view(&bb, &bs, &bst, DType::Bool),
            )?;
            assert_eq!(bor.copy_to_host_bool()?, vec![false, true, true, true]);
            let (_, bxor) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseXor,
                view(&ba, &bs, &bst, DType::Bool),
                view(&bb, &bs, &bst, DType::Bool),
            )?;
            assert_eq!(bxor.copy_to_host_bool()?, vec![false, true, true, false]);

            let bnot = run_bitwise_not(view(&ba, &bs, &bst, DType::Bool))?;
            assert_eq!(bnot.copy_to_host_bytes()?, vec![1, 1, 0, 0]);
            let inot = run_bitwise_not(view(&a, &s, &st, DType::I32))?;
            assert_eq!(
                inot.copy_to_host_i32()?,
                vec![!0i32, !(-12i32), !1_000_000_000i32, !18i32]
            );

            // Reject Gcd/Shift on Bool
            assert!(run_comp_int_binary(
                CompIntBinaryOp::Gcd,
                view(&ba, &bs, &bst, DType::Bool),
                view(&bb, &bs, &bst, DType::Bool),
            )
            .is_err());
            assert!(run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&ba, &bs, &bst, DType::Bool),
                view(&bb, &bs, &bst, DType::Bool),
            )
            .is_err());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "comp_int_binary/bitwise_not on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_meta_device_shape_and_byte_tracking() -> FireResult<()> {
        let s1 = Shape::new(&[2, 3, 4]);
        let st1 = Strides::contiguous(&s1);
        let s2 = Shape::new(&[1, 5, 4]);
        let st2 = Strides::contiguous(&s2);
        let m1 = meta::empty_output(&s1, DType::F32);
        let m2 = meta::empty_output(&s2, DType::F32);
        let (cs, cb) = run_cdist(
            view(&m1, &s1, &st1, DType::F32),
            view(&m2, &s2, &st2, DType::F32),
            2.0,
        )?;
        assert_eq!(cs.dims(), &[2, 3, 5]);
        assert_eq!(cb.device(), Device::Meta);
        assert_eq!(cb.byte_len(), 2 * 3 * 5 * 4);

        let (hm, he) = run_histogram(
            view(&m1, &s1, &st1, DType::F32),
            None,
            10,
            Some((0.0, 1.0)),
            None,
            false,
        )?;
        assert_eq!(hm.byte_len(), 10 * 4);
        assert_eq!(he.byte_len(), 11 * 4);

        let (cm_v, cm_i) = run_cummax_or_cummin(view(&m1, &s1, &st1, DType::F32), 1, true)?;
        assert_eq!(cm_v.byte_len(), s1.numel() * 4);
        assert_eq!(cm_i.byte_len(), s1.numel() * 8);

        let (fm, fe) = run_frexp(view(&m1, &s1, &st1, DType::F32))?;
        assert_eq!(fm.byte_len(), s1.numel() * 4);
        assert_eq!(fe.byte_len(), s1.numel() * 4);

        let mi = meta::empty_output(&s1, DType::I32);
        let bn = run_bitwise_not(view(&mi, &s1, &st1, DType::I32))?;
        assert_eq!(bn.byte_len(), s1.numel() * 4);
        Ok(())
    }

    #[test]
    fn test_extended_edge_cases_strided_dtypes_rank9_and_infs() -> FireResult<()> {
        for dev in test_devices() {
            let stats_before = execution_stats();

            // 1. histc exact bin boundary (bins=49, [0, 49], v=1.0 -> bin 1) + I32 histc
            let s1 = Shape::new(&[1]);
            let st1 = Strides::contiguous(&s1);
            let b49 = make_f32(dev, &[1.0])?;
            let h49 =
                run_histc(view(&b49, &s1, &st1, DType::F32), 49, 0.0, 49.0)?.copy_to_host_f32()?;
            assert_eq!(h49[0], 0.0);
            assert_eq!(h49[1], 1.0);

            let si = Shape::new(&[5]);
            let sti = Strides::contiguous(&si);
            let xi = make_i32(dev, &[0, 1, 2, 3, 3])?;
            let hi = run_histc(view(&xi, &si, &sti, DType::I32), 3, 0.0, 3.0)?;
            assert_eq!(hi.copy_to_host_i32()?, vec![1, 1, 3]);

            // 2. Strided transposed 2D cummax + backward with I32 indices + OOB rejection
            // Logical [2, 3] stored transposed from [3, 2] -> strides [1, 2]
            let ts = Shape::new(&[2, 3]);
            let tst = Strides::new(&[1, 2]);
            // Underlying [3, 2]: [[10, 1], [5, 4], [10, 4]] -> logical rows: [10, 5, 10] and [1, 4, 4]
            let tb = make_f32(dev, &[10.0, 1.0, 5.0, 4.0, 10.0, 4.0])?;
            let (tv, ti) = run_cummax_or_cummin(view(&tb, &ts, &tst, DType::F32), 1, true)?;
            assert_close(
                &tv.copy_to_host_f32()?,
                &[10.0, 10.0, 10.0, 1.0, 4.0, 4.0],
                1e-6,
                "strided cummax",
            );
            assert_eq!(ti.copy_to_host_i64()?, vec![0, 0, 2, 0, 1, 2]);

            // OOB index error on cumextremum_backward (both CPU and iGPU)
            let cs = Shape::new(&[3]);
            let cst = Strides::contiguous(&cs);
            let g_ok = make_f32(dev, &[1.0, 1.0, 1.0])?;
            let bad_idx = make_i32(dev, &[0, 3, 1])?;
            assert!(run_cumextremum_backward(
                view(&g_ok, &cs, &cst, DType::F32),
                view(&bad_idx, &cs, &cst, DType::I32),
                0
            )
            .is_err());

            // 3. logcumsumexp with -inf, +inf, NaN + backward with -inf
            let s5 = Shape::new(&[5]);
            let st5 = Strides::contiguous(&s5);
            let inf_x = make_f32(
                dev,
                &[
                    f32::NEG_INFINITY,
                    1.0,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    f32::NAN,
                ],
            )?;
            let inf_o = run_logcumsumexp(view(&inf_x, &s5, &st5, DType::F32), 0)?;
            assert_close(
                &inf_o.copy_to_host_f32()?,
                &[f32::NEG_INFINITY, 1.0, 1.0, f32::INFINITY, f32::NAN],
                1e-5,
                "logcumsumexp inf/nan",
            );

            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let bx = make_f32(dev, &[f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY])?;
            let bo = run_logcumsumexp(view(&bx, &s3, &st3, DType::F32), 0)?;
            let bg = make_f32(dev, &[0.0, 1.0, 1.0])?;
            let bgi = run_logcumsumexp_backward(
                view(&bg, &s3, &st3, DType::F32),
                view(&bx, &s3, &st3, DType::F32),
                view(&bo, &s3, &st3, DType::F32),
                0,
            )?;
            assert_close(
                &bgi.copy_to_host_f32()?,
                &[0.0, 2.0, 0.0],
                1e-5,
                "logcumsumexp bwd -inf",
            );

            // 4. BF16 nextafter exact ULP + F16 frexp + ldexp with Bool/U8 exponent
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let bfa = make_bf16(dev, &[1.0, 1.0])?;
            let bfb = make_bf16(dev, &[2.0, 0.0])?;
            let (_, bfn) = run_comp_float_binary(
                CompFloatBinaryOp::Nextafter,
                view(&bfa, &s2, &st2, DType::BF16),
                view(&bfb, &s2, &st2, DType::BF16),
            )?;
            let bfn_v = read_bf16(&bfn)?;
            assert_eq!(bfn_v[0], 1.0 + 1.0 / 128.0);
            assert_eq!(bfn_v[1], 1.0 - 1.0 / 256.0);

            let f16_x = make_f16(dev, &[6.0, -0.75])?;
            let (f16_m, f16_e) = run_frexp(view(&f16_x, &s2, &st2, DType::F16))?;
            assert_close(&read_f16(&f16_m)?, &[0.75, -0.75], 1e-4, "frexp f16");
            assert_eq!(f16_e.copy_to_host_i32()?, vec![3, 0]);

            let u8_e = make_u8(dev, &[1, 3])?;
            let (_, ld_u8) = run_ldexp(
                view(&f16_m, &s2, &st2, DType::F16),
                view(&u8_e, &s2, &st2, DType::U8),
            )?;
            assert_close(&read_f16(&ld_u8)?, &[1.5, -6.0], 1e-4, "ldexp f16 u8");

            // 5. Rank-9 (> 8) broadcast across float binary, ldexp, and int binary
            let r9_a = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 2, 1]);
            let r9_ast = Strides::contiguous(&r9_a);
            let r9_b = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 1, 2]);
            let r9_bst = Strides::contiguous(&r9_b);
            let fa9 = make_f32(dev, &[3.0, 5.0])?;
            let fb9 = make_f32(dev, &[4.0, 12.0])?;
            let (fs9, f9_out) = run_comp_float_binary(
                CompFloatBinaryOp::Hypot,
                view(&fa9, &r9_a, &r9_ast, DType::F32),
                view(&fb9, &r9_b, &r9_bst, DType::F32),
            )?;
            assert_eq!(fs9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
            assert_close(
                &f9_out.copy_to_host_f32()?,
                &[5.0, (9.0f32 + 144.0).sqrt(), (25.0f32 + 16.0).sqrt(), 13.0],
                1e-5,
                "rank9 hypot",
            );

            let e9 = make_i32(dev, &[1, 2])?;
            let (ls9, l9_out) = run_ldexp(
                view(&fa9, &r9_a, &r9_ast, DType::F32),
                view(&e9, &r9_b, &r9_bst, DType::I32),
            )?;
            assert_eq!(ls9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
            assert_close(
                &l9_out.copy_to_host_f32()?,
                &[6.0, 12.0, 10.0, 20.0],
                1e-6,
                "rank9 ldexp",
            );

            let ia9 = make_i32(dev, &[12, 18])?;
            let ib9 = make_i32(dev, &[8, 27])?;
            let (is9, i9_out) = run_comp_int_binary(
                CompIntBinaryOp::Gcd,
                view(&ia9, &r9_a, &r9_ast, DType::I32),
                view(&ib9, &r9_b, &r9_bst, DType::I32),
            )?;
            assert_eq!(is9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
            assert_eq!(i9_out.copy_to_host_i32()?, vec![4, 3, 2, 9]);

            // 6. I8::MIN gcd + I64 negative arithmetic right shift & out-of-range shift counts
            let i8m = make_i8(dev, &[-128, -12])?;
            let i8d = make_i8(dev, &[64, 8])?;
            let (_, i8g) = run_comp_int_binary(
                CompIntBinaryOp::Gcd,
                view(&i8m, &s2, &st2, DType::I8),
                view(&i8d, &s2, &st2, DType::I8),
            )?;
            assert_eq!(i8g.copy_to_host_i8()?, vec![64, 4]);

            let i64_v = make_i64(dev, &[-16, -5, 5])?;
            let i64_s = make_i64(dev, &[2, 64, 64])?;
            let (_, i64_rs) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&i64_v, &s3, &st3, DType::I64),
                view(&i64_s, &s3, &st3, DType::I64),
            )?;
            assert_eq!(i64_rs.copy_to_host_i64()?, vec![-4, -1, 0]);

            if dev == Device::Igpu {
                let stats_after = execution_stats();
                assert!(
                    stats_after.igpu_ops > stats_before.igpu_ops,
                    "expected native iGPU ops to execute"
                );
                assert_eq!(
                    stats_after.cpu_fallback_ops, stats_before.cpu_fallback_ops,
                    "extended edge-case tests on iGPU must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_ar10_m4_exact_int_float_compare_and_int_histc() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // 1. Mixed (I32/I64, F32) searchsorted & isin above 2^24 (no f32 truncation!)
            let b32_s = Shape::new(&[4]);
            let b32_st = Strides::contiguous(&b32_s);
            let b32 = make_i32(dev, &[16_777_215, 16_777_216, 16_777_217, 16_777_218])?;
            let vf_s = Shape::new(&[3]);
            let vf_st = Strides::contiguous(&vf_s);
            let vf = make_f32(dev, &[16_777_216.0, 16_777_218.0, f32::NAN])?;

            let ss_l = run_searchsorted(
                view(&b32, &b32_s, &b32_st, DType::I32),
                view(&vf, &vf_s, &vf_st, DType::F32),
                false,
                false,
            )?;
            assert_eq!(ss_l.copy_to_host_i64()?, vec![1, 3, 4]);
            let ss_r = run_searchsorted(
                view(&b32, &b32_s, &b32_st, DType::I32),
                view(&vf, &vf_s, &vf_st, DType::F32),
                true,
                false,
            )?;
            assert_eq!(ss_r.copy_to_host_i64()?, vec![2, 4, 4]);

            // Reverse direction: F32 boundaries vs I64 values above 2^53 and at i64::MIN/MAX
            let bf_s = Shape::new(&[3]);
            let bf_st = Strides::contiguous(&bf_s);
            let two_60 = 1i64 << 60;
            let bf = make_f32(
                dev,
                &[
                    -(9_223_372_036_854_775_808.0f32),
                    two_60 as f32,
                    f32::INFINITY,
                ],
            )?;
            let vi64_s = Shape::new(&[5]);
            let vi64_st = Strides::contiguous(&vi64_s);
            let vi64 = make_i64(dev, &[i64::MIN, two_60 - 1, two_60, two_60 + 1, i64::MAX])?;
            let ss_rev = run_searchsorted(
                view(&bf, &bf_s, &bf_st, DType::F32),
                view(&vi64, &vi64_s, &vi64_st, DType::I64),
                false,
                false,
            )?;
            assert_eq!(ss_rev.copy_to_host_i64()?, vec![0, 1, 1, 2, 2]);
            let ss_rev_r = run_searchsorted(
                view(&bf, &bf_s, &bf_st, DType::F32),
                view(&vi64, &vi64_s, &vi64_st, DType::I64),
                true,
                false,
            )?;
            assert_eq!(ss_rev_r.copy_to_host_i64()?, vec![1, 1, 2, 2, 2]);

            // isin mixed (I64, F32) and (F32, I32) without 24-bit truncation
            let in1 = run_isin(
                view(&vi64, &vi64_s, &vi64_st, DType::I64),
                view(&bf, &bf_s, &bf_st, DType::F32),
                false,
            )?;
            assert_eq!(
                in1.copy_to_host_bool()?,
                vec![true, false, true, false, false]
            );
            let in2 = run_isin(
                view(&b32, &b32_s, &b32_st, DType::I32),
                view(&vf, &vf_s, &vf_st, DType::F32),
                false,
            )?;
            assert_eq!(in2.copy_to_host_bool()?, vec![false, true, false, true]);

            // 2. Native integer histc on I32 & I64 above 2^24 (no f32 truncation!)
            let hi32_s = Shape::new(&[5]);
            let hi32_st = Strides::contiguous(&hi32_s);
            let hi32_x = make_i32(
                dev,
                &[16_777_216, 16_777_217, 16_777_218, 16_777_219, 16_777_220],
            )?;
            let hi32 = run_histc(
                view(&hi32_x, &hi32_s, &hi32_st, DType::I32),
                4,
                16_777_216.0,
                16_777_220.0,
            )?;
            assert_eq!(hi32.copy_to_host_i32()?, vec![1, 1, 1, 2]);

            // I64 auto-range with full 64-bit dynamic range [i64::MIN, i64::MAX] (128-bit mul_hi path)
            let hi64_s = Shape::new(&[4]);
            let hi64_st = Strides::contiguous(&hi64_s);
            let hi64_x = make_i64(dev, &[i64::MIN, -1, 0, i64::MAX])?;
            let hi64 = run_histc(view(&hi64_x, &hi64_s, &hi64_st, DType::I64), 2, 0.0, 0.0)?;
            assert_eq!(hi64.copy_to_host_i64()?, vec![2, 2]);

            // I64 auto-range near 2^60 where f32/f64 would lose low bits
            let hi64_hi = make_i64(dev, &[two_60, two_60 + 1, two_60 + 2, two_60 + 3])?;
            let hi64_r = run_histc(view(&hi64_hi, &hi64_s, &hi64_st, DType::I64), 3, 5.0, 5.0)?;
            assert_eq!(hi64_r.copy_to_host_i64()?, vec![1, 1, 2]);

            // I64 constant i64::MAX auto-range (must not overflow i64)
            let hi64_max = make_i64(dev, &[i64::MAX, i64::MAX, i64::MAX, i64::MAX])?;
            let hi64_c = run_histc(view(&hi64_max, &hi64_s, &hi64_st, DType::I64), 4, 0.0, 0.0)?;
            assert_eq!(hi64_c.copy_to_host_i64()?, vec![0, 0, 4, 0]);

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "M4 exact mixed compare and exact integer histc must stay native iGPU zero-fallback"
                );
            }

            // Explicit fractional bounds on I32 exceed exact f32 integer precision, so iGPU
            // cleanly routes them to the exact f64 CPU path (tested on CPU here to avoid
            // mutating the process-global `CPU_FALLBACK_OPS` counter during parallel tests).
            assert!(
                !is_igpu_native_histc(DType::I32, 16_777_215.5, 16_777_218.5),
                "fractional bounds on I32 must route to exact CPU f64 path on iGPU"
            );
            if dev == Device::Cpu {
                let frac_x = make_i32(Device::Cpu, &[16_777_216, 16_777_217, 16_777_218])?;
                let fs = Shape::new(&[3]);
                let fst = Strides::contiguous(&fs);
                let frac_h = run_histc(
                    view(&frac_x, &fs, &fst, DType::I32),
                    2,
                    16_777_215.5,
                    16_777_218.5,
                )?;
                assert_eq!(frac_h.copy_to_host_i32()?, vec![1, 2]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_ar10_m5_and_minor7_hist_autorange_and_f32_overflow() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // 1. histc triggers auto-range for ANY min == max (not just 0.0 == 0.0)
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let x = make_f32(dev, &[1.0, 2.0, 1.0, 4.0])?;
            let h_eq = run_histc(view(&x, &s4, &st4, DType::F32), 3, 5.0, 5.0)?;
            assert_close(
                &h_eq.copy_to_host_f32()?,
                &[2.0, 1.0, 1.0],
                1e-6,
                "histc min==max!=0 auto-range",
            );

            // 2. histc constant 2^23 (8_388_608.0f32) expands by ±1.0 (NOT ±0.5!), placing all
            // values at exact midpoint bin 2 instead of bin 3 (ULP above 2^23 is 1.0 in f32).
            let c23 = make_f32(dev, &[8_388_608.0, 8_388_608.0, 8_388_608.0, 8_388_608.0])?;
            let h_c23 = run_histc(view(&c23, &s4, &st4, DType::F32), 4, 0.0, 0.0)?;
            assert_close(
                &h_c23.copy_to_host_f32()?,
                &[0.0, 0.0, 4.0, 0.0],
                1e-6,
                "histc constant ±1.0 pad",
            );

            // 3. histogram constant non-empty range still expands by ±0.5
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let xc = make_f32(dev, &[5.0, 5.0])?;
            let (hc, ec) =
                run_histogram(view(&xc, &s2, &st2, DType::F32), None, 2, None, None, false)?;
            assert_close(
                &hc.copy_to_host_f32()?,
                &[0.0, 2.0],
                1e-6,
                "histogram const hist",
            );
            assert_close(
                &ec.copy_to_host_f32()?,
                &[4.5, 5.0, 5.5],
                1e-6,
                "histogram const edges ±0.5",
            );

            // 4. Non-empty all-NaN input with auto-range returns Err(InvalidArgument) for both
            let nan_b = make_f32(dev, &[f32::NAN, f32::NAN])?;
            assert!(run_histc(view(&nan_b, &s2, &st2, DType::F32), 4, 0.0, 0.0).is_err());
            assert!(run_histc(view(&nan_b, &s2, &st2, DType::F32), 4, 3.0, 3.0).is_err());
            assert!(run_histogram(
                view(&nan_b, &s2, &st2, DType::F32),
                None,
                4,
                None,
                None,
                false,
            )
            .is_err());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "M5 histc/histogram auto-range cases must have zero CPU fallback on iGPU"
                );
            }

            // 5. Minor #7: finite f64 bounds overflowing f32 route cleanly to the exact CPU f64
            // path (verify guard on all devices and exact computation on CPU to avoid racing
            // process-global `CPU_FALLBACK_OPS` across concurrent zero-fallback unit tests).
            assert!(
                !is_igpu_native_histc(DType::F32, -1e300, 1e300),
                "histc f64 bounds overflowing f32::MAX must route to CPU f64 path"
            );
            assert!(
                !is_igpu_native_histogram_range(Some((-1e300, 1e300))),
                "histogram f64 range overflowing f32::MAX must route to CPU f64 path"
            );
            if dev == Device::Cpu {
                let h_ovf = run_histc(view(&x, &s4, &st4, DType::F32), 2, -1e300, 1e300)?;
                assert_close(
                    &h_ovf.copy_to_host_f32()?,
                    &[0.0, 4.0],
                    1e-6,
                    "histc f64 range > f32::MAX",
                );
                let (hg_ovf, _eg_ovf) = run_histogram(
                    view(&x, &s4, &st4, DType::F32),
                    None,
                    2,
                    Some((-1e300, 1e300)),
                    None,
                    false,
                )?;
                assert_close(
                    &hg_ovf.copy_to_host_f32()?,
                    &[0.0, 4.0],
                    1e-6,
                    "histogram f64 range > f32::MAX",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_ar10_m6_m7_m8_minor2_m12_all_fixes() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // M6: cdist p == 0 must propagate NaN (explicit NaN and +inf - +inf)
            let s_cd = Shape::new(&[2, 2]);
            let st_cd = Strides::contiguous(&s_cd);
            let x1 = make_f32(dev, &[1.0, f32::NAN, f32::INFINITY, 2.0])?;
            let x2 = make_f32(dev, &[1.0, 0.0, f32::INFINITY, 5.0])?;
            let (_, cd0) = run_cdist(
                view(&x1, &s_cd, &st_cd, DType::F32),
                view(&x2, &s_cd, &st_cd, DType::F32),
                0.0,
            )?;
            assert_close(
                &cd0.copy_to_host_f32()?,
                &[f32::NAN, f32::NAN, 2.0, f32::NAN],
                1e-6,
                "cdist p=0 NaN propagation",
            );

            // M7: logcumsumexp_backward +inf - +inf produces NaN when grad_out[j >= k] != 0
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let lx = make_f32(dev, &[1.0, f32::INFINITY, 2.0])?;
            let lo = run_logcumsumexp(view(&lx, &s3, &st3, DType::F32), 0)?;
            assert_close(
                &lo.copy_to_host_f32()?,
                &[1.0, f32::INFINITY, f32::INFINITY],
                1e-6,
                "logcumsumexp fwd +inf",
            );
            let lg_all = make_f32(dev, &[1.0, 1.0, 1.0])?;
            let lgi_all = run_logcumsumexp_backward(
                view(&lg_all, &s3, &st3, DType::F32),
                view(&lx, &s3, &st3, DType::F32),
                view(&lo, &s3, &st3, DType::F32),
                0,
            )?;
            assert_close(
                &lgi_all.copy_to_host_f32()?,
                &[1.0, f32::NAN, 0.0],
                1e-6,
                "logcumsumexp bwd +inf grad=[1,1,1]",
            );
            // Non-zero grad strictly at j > k where out[j] == +inf also produces NaN at x[k] == +inf
            let lg_tail = make_f32(dev, &[1.0, 0.0, 1.0])?;
            let lgi_tail = run_logcumsumexp_backward(
                view(&lg_tail, &s3, &st3, DType::F32),
                view(&lx, &s3, &st3, DType::F32),
                view(&lo, &s3, &st3, DType::F32),
                0,
            )?;
            assert_close(
                &lgi_tail.copy_to_host_f32()?,
                &[1.0, f32::NAN, 0.0],
                1e-6,
                "logcumsumexp bwd +inf grad=[1,0,1]",
            );
            // Zero grad at all j >= k produces 0.0 (not NaN)
            let lg_zero = make_f32(dev, &[1.0, 0.0, 0.0])?;
            let lgi_zero = run_logcumsumexp_backward(
                view(&lg_zero, &s3, &st3, DType::F32),
                view(&lx, &s3, &st3, DType::F32),
                view(&lo, &s3, &st3, DType::F32),
                0,
            )?;
            assert_close(
                &lgi_zero.copy_to_host_f32()?,
                &[1.0, 0.0, 0.0],
                1e-6,
                "logcumsumexp bwd +inf grad=[1,0,0]",
            );
            // Cancelling grads with -inf input and -inf output also produce NaN
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let lxn = make_f32(dev, &[f32::NEG_INFINITY, f32::NEG_INFINITY])?;
            let lon = run_logcumsumexp(view(&lxn, &s2, &st2, DType::F32), 0)?;
            let lgn = make_f32(dev, &[1.0, -1.0])?;
            let lgin = run_logcumsumexp_backward(
                view(&lgn, &s2, &st2, DType::F32),
                view(&lxn, &s2, &st2, DType::F32),
                view(&lon, &s2, &st2, DType::F32),
                0,
            )?;
            assert_close(
                &lgin.copy_to_host_f32()?,
                &[f32::NAN, f32::NAN],
                1e-6,
                "logcumsumexp bwd -inf cancel",
            );

            // M8: Signed BitwiseRightShift with negative shift counts clamps to bitwidth-1
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let a8 = make_i8(dev, &[-5, 5, -128, 0])?;
            let b8 = make_i8(dev, &[-1, -1, -100, -5])?;
            let (_, r8) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&a8, &s4, &st4, DType::I8),
                view(&b8, &s4, &st4, DType::I8),
            )?;
            assert_eq!(r8.copy_to_host_i8()?, vec![-1, 0, -1, 0]);

            let a32 = make_i32(dev, &[-5, 5, i32::MIN, 0])?;
            let b32 = make_i32(dev, &[-1, -1, -32, -99])?;
            let (_, r32) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&a32, &s4, &st4, DType::I32),
                view(&b32, &s4, &st4, DType::I32),
            )?;
            assert_eq!(r32.copy_to_host_i32()?, vec![-1, 0, -1, 0]);

            let a64 = make_i64(dev, &[-5, 5, i64::MIN, 0])?;
            let b64 = make_i64(dev, &[-1, -1, -64, i64::MIN])?;
            let (_, r64) = run_comp_int_binary(
                CompIntBinaryOp::BitwiseRightShift,
                view(&a64, &s4, &st4, DType::I64),
                view(&b64, &s4, &st4, DType::I64),
            )?;
            assert_eq!(r64.copy_to_host_i64()?, vec![-1, 0, -1, 0]);

            // Minor #2: ldexp subnormal single-rounding (must NOT double-round!)
            let ldx = make_f32(dev, &[f32::from_bits(0x3E80_000B), f32::from_bits(3)])?;
            let lde = make_i32(dev, &[-127, -1])?;
            let (_, ldo) = run_ldexp(
                view(&ldx, &s2, &st2, DType::F32),
                view(&lde, &s2, &st2, DType::I32),
            )?;
            let ldo_h = ldo.copy_to_host_f32()?;
            assert_eq!(
                ldo_h[0].to_bits(),
                0x0010_0001u32,
                "F32 ldexp must single-round into subnormal (no double rounding)"
            );
            assert_eq!(
                ldo_h[1].to_bits(),
                2u32,
                "F32 ldexp subnormal half-tie rounds to even"
            );

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "M6/M7/M8/Minor#2 fixes on iGPU must have zero CPU fallback"
                );
            }
        }

        // Minor #2 F64 single-rounding on CPU
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let x64 = make_f64(
            Device::Cpu,
            &[
                f64::from_bits(0x3FD0_0000_0000_000B),
                f64::from_bits(3),
                f64::from_bits(1),
            ],
        )?;
        let e64 = make_i64(Device::Cpu, &[-1023, -1, 1074])?;
        let (_, out64) = run_ldexp(
            view(&x64, &s3, &st3, DType::F64),
            view(&e64, &s3, &st3, DType::I64),
        )?;
        let o64 = out64.copy_to_host_f64()?;
        assert_eq!(o64[0].to_bits(), 0x0002_0000_0000_0001u64);
        assert_eq!(o64[1].to_bits(), 2u64);
        assert_eq!(o64[2], 1.0f64);

        // M12: CPU exact 8-bit nextafter on F8E4M3Fn and F8E5M2
        let e4_a_bits: &[u8] = &[
            0x38, // 1.0 -> toward 2.0 (0x40) => 0x39 (1.125)
            0x38, // 1.0 -> toward 0.0 (0x00) => 0x37 (0.9375)
            0x00, // +0.0 -> toward 1.0 (0x38) => 0x01 (min subnormal)
            0x00, // +0.0 -> toward -1.0 (0xB8) => 0x81 (-min subnormal)
            0x00, // +0.0 -> toward -0.0 (0x80) => 0x80 (-0.0)
            0x07, // max subnormal -> toward 1.0 (0x38) => 0x08 (min normal)
            0x81, // -min subnormal -> toward +1.0 (0x38) => 0x80 (-0.0)
            0x7E, // max finite 448.0 -> toward 448.0 (0x7E) => 0x7E
            0x7E, // max finite 448.0 -> toward 0.0 (0x00) => 0x7D (416.0)
            0x7F, // NaN -> toward 1.0 (0x38) => 0x7F (NaN)
            0x38, // 1.0 -> toward -NaN (0xFF) => 0x7F (NaN)
        ];
        let e4_b_bits: &[u8] = &[
            0x40, 0x00, 0x38, 0xB8, 0x80, 0x38, 0x38, 0x7E, 0x00, 0x38, 0xFF,
        ];
        let e4_exp: &[u8] = &[
            0x39, 0x37, 0x01, 0x81, 0x80, 0x08, 0x80, 0x7E, 0x7D, 0x7F, 0x7F,
        ];
        let se4 = Shape::new(&[e4_a_bits.len()]);
        let ste4 = Strides::contiguous(&se4);
        let ba_e4 = StorageBuffer::from_bytes(Device::Cpu, e4_a_bits)?;
        let bb_e4 = StorageBuffer::from_bytes(Device::Cpu, e4_b_bits)?;
        let (_, out_e4) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&ba_e4, &se4, &ste4, DType::F8E4M3Fn),
            view(&bb_e4, &se4, &ste4, DType::F8E4M3Fn),
        )?;
        assert_eq!(out_e4.copy_to_host_bytes()?, e4_exp);

        let e5_a_bits: &[u8] = &[
            0x3C, // 1.0 -> toward 2.0 (0x40) => 0x3D (1.25)
            0x3C, // 1.0 -> toward 0.0 (0x00) => 0x3B (0.875)
            0x00, // +0.0 -> toward 1.0 (0x3C) => 0x01 (min subnormal)
            0x00, // +0.0 -> toward -1.0 (0xBC) => 0x81 (-min subnormal)
            0x03, // max subnormal -> toward 1.0 (0x3C) => 0x04 (min normal)
            0x7B, // max finite 57344.0 -> toward +Inf (0x7C) => 0x7C (+Inf)
            0x7C, // +Inf -> toward 0.0 (0x00) => 0x7B (57344.0)
            0xFC, // -Inf -> toward 0.0 (0x00) => 0xFB (-57344.0)
            0x7D, // NaN payload 0x7D -> toward 1.0 => 0x7F (NaN)
            0x3C, // 1.0 -> toward NaN 0xFE => 0x7F (NaN)
        ];
        let e5_b_bits: &[u8] = &[0x40, 0x00, 0x3C, 0xBC, 0x3C, 0x7C, 0x00, 0x00, 0x3C, 0xFE];
        let e5_exp: &[u8] = &[0x3D, 0x3B, 0x01, 0x81, 0x04, 0x7C, 0x7B, 0xFB, 0x7F, 0x7F];
        let se5 = Shape::new(&[e5_a_bits.len()]);
        let ste5 = Strides::contiguous(&se5);
        let ba_e5 = StorageBuffer::from_bytes(Device::Cpu, e5_a_bits)?;
        let bb_e5 = StorageBuffer::from_bytes(Device::Cpu, e5_b_bits)?;
        let (_, out_e5) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&ba_e5, &se5, &ste5, DType::F8E5M2),
            view(&bb_e5, &se5, &ste5, DType::F8E5M2),
        )?;
        assert_eq!(out_e5.copy_to_host_bytes()?, e5_exp);
        Ok(())
    }

    #[test]
    fn test_ar10_c2_int_sub_wrap_all_dtypes_broadcast_and_meta() -> FireResult<()> {
        for dev in test_devices() {
            let fb_before = execution_stats().cpu_fallback_ops;

            // I8 wrapping subtraction
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let a8 = make_i8(dev, &[i8::MIN, 10, i8::MAX])?;
            let b8 = make_i8(dev, &[1, 20, -1])?;
            let (os8, o8) = run_int_sub_wrap(
                view(&a8, &s3, &st3, DType::I8),
                view(&b8, &s3, &st3, DType::I8),
            )?;
            assert_eq!(os8.dims(), &[3]);
            assert_eq!(o8.copy_to_host_i8()?, vec![i8::MAX, -10, i8::MIN]);

            // U8 wrapping subtraction
            let au8 = make_u8(dev, &[0, 5, 255])?;
            let bu8 = make_u8(dev, &[1, 10, 255])?;
            let (_, ou8) = run_int_sub_wrap(
                view(&au8, &s3, &st3, DType::U8),
                view(&bu8, &s3, &st3, DType::U8),
            )?;
            assert_eq!(ou8.copy_to_host_bytes()?, vec![255, 251, 0]);

            // I32 wrapping subtraction + broadcast [2, 1] - [1, 3]
            let sa = Shape::new(&[2, 1]);
            let sta = Strides::contiguous(&sa);
            let sb = Shape::new(&[1, 3]);
            let stb = Strides::contiguous(&sb);
            let a32 = make_i32(dev, &[i32::MIN, 100])?;
            let b32 = make_i32(dev, &[1, -1, 100])?;
            let (os32, o32) = run_int_sub_wrap(
                view(&a32, &sa, &sta, DType::I32),
                view(&b32, &sb, &stb, DType::I32),
            )?;
            assert_eq!(os32.dims(), &[2, 3]);
            assert_eq!(
                o32.copy_to_host_i32()?,
                vec![
                    i32::MAX,
                    i32::MIN + 1,
                    i32::MIN.wrapping_sub(100),
                    99,
                    101,
                    0
                ]
            );

            // I64 wrapping subtraction with exact 64-bit precision (> 2^53) and wraparound
            let big = (1i64 << 60) + 5;
            let a64 = make_i64(dev, &[i64::MIN, big, i64::MAX])?;
            let b64 = make_i64(dev, &[1, 1i64 << 60, -1])?;
            let (_, o64) = run_int_sub_wrap(
                view(&a64, &s3, &st3, DType::I64),
                view(&b64, &s3, &st3, DType::I64),
            )?;
            assert_eq!(o64.copy_to_host_i64()?, vec![i64::MAX, 5, i64::MIN]);

            // Rank-9 (> 8) broadcast on I64
            let r9a = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 2, 1]);
            let r9ast = Strides::contiguous(&r9a);
            let r9b = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 1, 2]);
            let r9bst = Strides::contiguous(&r9b);
            let a9 = make_i64(dev, &[big, i64::MIN])?;
            let b9 = make_i64(dev, &[1i64 << 60, 1])?;
            let (os9, o9) = run_int_sub_wrap(
                view(&a9, &r9a, &r9ast, DType::I64),
                view(&b9, &r9b, &r9bst, DType::I64),
            )?;
            assert_eq!(os9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
            assert_eq!(
                o9.copy_to_host_i64()?,
                vec![5, big - 1, i64::MIN.wrapping_sub(1i64 << 60), i64::MAX]
            );

            // Reject non-integer dtypes (Bool, F32) and dtype mismatches
            let s1 = Shape::new(&[1]);
            let st1 = Strides::contiguous(&s1);
            let bb = make_bool(dev, &[true])?;
            let bf = make_f32(dev, &[1.0])?;
            assert!(run_int_sub_wrap(
                view(&bb, &s1, &st1, DType::Bool),
                view(&bb, &s1, &st1, DType::Bool),
            )
            .is_err());
            assert!(run_int_sub_wrap(
                view(&bf, &s1, &st1, DType::F32),
                view(&bf, &s1, &st1, DType::F32),
            )
            .is_err());
            assert!(run_int_sub_wrap(
                view(&a8, &s3, &st3, DType::I8),
                view(&au8, &s3, &st3, DType::U8),
            )
            .is_err());

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "run_int_sub_wrap on iGPU must have zero CPU fallback"
                );
            }
        }

        // Device::Meta support
        let ms1 = Shape::new(&[2, 1, 4]);
        let mst1 = Strides::contiguous(&ms1);
        let ms2 = Shape::new(&[1, 3, 4]);
        let mst2 = Strides::contiguous(&ms2);
        let m1 = meta::empty_output(&ms1, DType::I64);
        let m2 = meta::empty_output(&ms2, DType::I64);
        let (mos, mob) = run_int_sub_wrap(
            view(&m1, &ms1, &mst1, DType::I64),
            view(&m2, &ms2, &mst2, DType::I64),
        )?;
        assert_eq!(mos.dims(), &[2, 3, 4]);
        assert_eq!(mob.device(), Device::Meta);
        assert_eq!(mob.byte_len(), 2 * 3 * 4 * 8);
        Ok(())
    }
}
