//! Drop-in predicate, logical XOR, `isclose`, order-statistic, NaN-reduction, and scatter/segment dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::{DropinPredOp, QuantileInterp, ScatterReduceMode, SegmentReduceMode};
use crate::cpu::dropin_ops as cpu_ops;
use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_pair,
    run_discrete_gpu_host_fallback_shaped, run_discrete_gpu_host_fallback_shaped_pair,
    upload_to_discrete_gpu,
};
use crate::dispatch_gpu_reduce_spatial;
use crate::igpu::dropin_kernels::is_igpu_dropin_float;
use crate::igpu::dropin_ops::is_igpu_dropin_scalar_ext;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

#[inline]
const fn scatter_reduce_mode_code(mode: ScatterReduceMode) -> u32 {
    match mode {
        ScatterReduceMode::Sum => 0,
        ScatterReduceMode::Prod => 1,
        ScatterReduceMode::Mean => 2,
        ScatterReduceMode::Amax => 3,
        ScatterReduceMode::Amin => 4,
    }
}

#[inline]
const fn segment_reduce_mode_code(mode: SegmentReduceMode) -> u32 {
    match mode {
        SegmentReduceMode::Sum => 0,
        SegmentReduceMode::Mean => 1,
        SegmentReduceMode::Max => 2,
        SegmentReduceMode::Min => 3,
        SegmentReduceMode::Prod => 4,
    }
}

fn upload_segment_lengths_i64(dev: Device, lengths: &[usize]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(lengths.len().saturating_mul(8));
    for &len in lengths {
        let v = i64::try_from(len).map_err(|_| {
            FireError::InvalidArgument(format!("segment_reduce: length {len} overflows i64"))
        })?;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_to_discrete_gpu(dev, &bytes)
}

/// Dispatches elementwise `isfinite`/`isposinf`/`isneginf`/`signbit` returning `DType::Bool`.
pub fn run_dropin_pred(op: DropinPredOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    cpu_ops::ensure_pred_dtype(op, x.dtype)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_dropin_pred(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(x.dtype) {
                let (out, cu, hit) = ctx.run_dropin_pred(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_dropin_pred(cpu_pool(), op, rebind_view(x, &hx))?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let op_code = match op {
                DropinPredOp::IsFinite => 2u32,
                DropinPredOp::IsPosInf => 3u32,
                DropinPredOp::IsNegInf => 4u32,
                DropinPredOp::SignBit => 7u32,
            };
            if let Some(res) =
                dispatch_gpu_reduce_spatial::try_run_predicates_gpu(x, op_code, 0.0, 0.0, 0.0)
            {
                return res;
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_dropin_pred(cpu_pool(), op, rebind_view(x, &hx))
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, DType::Bool))
        }
    }
}

/// Dispatches broadcasted `logical_xor(a, b)` returning `DType::Bool` with shape `out_shape`.
pub fn run_logical_xor(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "logical_xor")?;
    let _ = a.strides.expand(a.shape, out_shape)?;
    let _ = b.strides.expand(b.shape, out_shape)?;
    match a.device() {
        Device::Cpu => {
            let out = cpu_ops::run_logical_xor(cpu_pool(), a, b, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(a.dtype) && is_igpu_dropin_scalar_ext(b.dtype) {
                let (out, cu, hit) = ctx.run_logical_xor(a, b, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu_ops::run_logical_xor(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            cpu_ops::run_logical_xor(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(out_shape, DType::Bool))
        }
    }
}

/// Dispatches broadcasted `isclose(a, b, rtol, atol, equal_nan)` returning `DType::Bool`.
pub fn run_isclose(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "isclose")?;
    cpu_ops::validate_isclose_tolerances(rtol, atol)?;
    cpu_ops::ensure_real_scalar_dtype(a.dtype, "isclose")?;
    cpu_ops::ensure_real_scalar_dtype(b.dtype, "isclose")?;
    let _ = a.strides.expand(a.shape, out_shape)?;
    let _ = b.strides.expand(b.shape, out_shape)?;
    match a.device() {
        Device::Cpu => {
            let out = cpu_ops::run_isclose(cpu_pool(), a, b, out_shape, rtol, atol, equal_nan)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(a.dtype) && is_igpu_dropin_scalar_ext(b.dtype) {
                let (out, cu, hit) = ctx.run_isclose(a, b, out_shape, rtol, atol, equal_nan)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu_ops::run_isclose(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
                rtol,
                atol,
                equal_nan,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            cpu_ops::run_isclose(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
                rtol,
                atol,
                equal_nan,
            )
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(out_shape, DType::Bool))
        }
    }
}

/// Dispatches `median` (`ignore_nan = false`) or `nanmedian` (`ignore_nan = true`) along `dim`,
/// returning `(out_shape, values [x.dtype], indices [DType::I64])`.
pub fn run_median_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    ignore_nan: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let op = if ignore_nan { "nanmedian" } else { "median" };
    let (out_shape, _) = cpu_ops::validate_order_stat_dim(&x, dim, keepdim, op)?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) =
                cpu_ops::run_median_dim(cpu_pool(), x, dim, keepdim, ignore_nan)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(x.dtype) {
                let (shape, vals, idxs, cu, hit) =
                    ctx.run_median_dim(x, dim, keepdim, ignore_nan)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_median_dim(cpu_pool(), rebind_view(x, &hx), dim, keepdim, ignore_nan)?;
            let gvals = StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?;
            let gidxs = StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?;
            record_fallback_op();
            Ok((shape, gvals, gidxs))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let (mode, param) = if ignore_nan { (4u32, 1.0) } else { (0u32, 0.0) };
            if let Some(res) =
                dispatch_gpu_reduce_spatial::try_run_order_stats_gpu(x, dim, mode, param)
            {
                let (vals, idxs) = res?;
                return Ok((out_shape, vals, idxs));
            }
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_median_dim(cpu_pool(), rebind_view(x, &hx), dim, keepdim, ignore_nan)
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, x.dtype),
                meta::empty_output(&out_shape, DType::I64),
            ))
        }
    }
}

/// Dispatches 1-indexed `kthvalue` along `dim`, returning `(out_shape, values, indices [I64])`.
pub fn run_kthvalue_dim(
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let (out_shape, _) = cpu_ops::validate_kthvalue_dim(&x, k, dim, keepdim)?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_kthvalue_dim(cpu_pool(), x, k, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_kthvalue_dim(x, k, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_kthvalue_dim(cpu_pool(), rebind_view(x, &hx), k, dim, keepdim)?;
            let gvals = StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?;
            let gidxs = StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?;
            record_fallback_op();
            Ok((shape, gvals, gidxs))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if k <= (1usize << 24) {
                if let Some(res) =
                    dispatch_gpu_reduce_spatial::try_run_order_stats_gpu(x, dim, 2, k as f64)
                {
                    let (vals, idxs) = res?;
                    return Ok((out_shape, vals, idxs));
                }
            }
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_kthvalue_dim(cpu_pool(), rebind_view(x, &hx), k, dim, keepdim)
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, x.dtype),
                meta::empty_output(&out_shape, DType::I64),
            ))
        }
    }
}

/// Dispatches `mode` along `dim`, returning `(out_shape, values [x.dtype], indices [DType::I64])`.
pub fn run_mode_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let (out_shape, _) = cpu_ops::validate_order_stat_dim(&x, dim, keepdim, "mode")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_mode_dim(cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_mode_dim(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_mode_dim(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            let gvals = StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?;
            let gidxs = StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?;
            record_fallback_op();
            Ok((shape, gvals, gidxs))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_order_stats_gpu(x, dim, 3, 0.0)
            {
                let (vals, idxs) = res?;
                return Ok((out_shape, vals, idxs));
            }
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_mode_dim(cpu_pool(), rebind_view(x, &hx), dim, keepdim)
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, x.dtype),
                meta::empty_output(&out_shape, DType::I64),
            ))
        }
    }
}

/// Dispatches `quantile` / `nanquantile` along `dim`, returning shape `[qs.len(), ...reduced_shape]`.
pub fn run_quantile_dim(
    x: TensorView<'_>,
    qs: &[f64],
    dim: usize,
    keepdim: bool,
    interp: QuantileInterp,
    ignore_nan: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let (out_shape, _) = cpu_ops::validate_quantile_dim(&x, qs, dim, keepdim, ignore_nan)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu_ops::run_quantile_dim(cpu_pool(), x, qs, dim, keepdim, interp, ignore_nan)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_quantile_dim(x, qs, dim, keepdim, interp, ignore_nan)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, out) = cpu_ops::run_quantile_dim(
                cpu_pool(),
                rebind_view(x, &hx),
                qs,
                dim,
                keepdim,
                interp,
                ignore_nan,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if qs.len() == 1 && interp == QuantileInterp::Linear {
                let mode = if ignore_nan { 5u32 } else { 1u32 };
                if let Some(res) =
                    dispatch_gpu_reduce_spatial::try_run_order_stats_gpu(x, dim, mode, qs[0])
                {
                    let (vals, _idxs) = res?;
                    return Ok((out_shape, vals));
                }
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_quantile_dim(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    qs,
                    dim,
                    keepdim,
                    interp,
                    ignore_nan,
                )
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
    }
}

/// Dispatches `nansum` (`is_mean = false`) or `nanmean` (`is_mean = true`) along `dim`.
pub fn run_nan_reduce_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_nan_reduce_dim(&x, dim, keepdim, is_mean)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_nan_reduce_dim(cpu_pool(), x, dim, keepdim, is_mean)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = if is_mean {
                is_igpu_dropin_float(x.dtype)
            } else {
                is_igpu_dropin_scalar_ext(x.dtype)
            };
            if native {
                let (shape, out, cu, hit) = ctx.run_nan_reduce_dim(x, dim, keepdim, is_mean)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, out) = cpu_ops::run_nan_reduce_dim(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                keepdim,
                is_mean,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_nan_reduce_gpu(x, dim, is_mean)
            {
                return Ok((out_shape, res?));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_nan_reduce_dim(cpu_pool(), rebind_view(x, &hx), dim, keepdim, is_mean)
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
    }
}

/// Dispatches out-of-place `scatter_reduce(input, dim, index, src, mode, include_self)`.
pub fn run_scatter_reduce(
    input: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(input.device(), index.device(), "scatter_reduce")?;
    ensure_same_device(input.device(), src.device(), "scatter_reduce")?;
    cpu_ops::validate_scatter_reduce(&input, dim, &index, &src, "scatter_reduce")?;
    match input.device() {
        Device::Cpu => {
            let out = cpu_ops::run_scatter_reduce(
                cpu_pool(),
                input,
                dim,
                index,
                src,
                mode,
                include_self,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_scalar_ext(input.dtype) {
                let (out, cu, hit) =
                    ctx.run_scatter_reduce(input, dim, index, src, mode, include_self)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hi = host_copy_buffer(input)?;
            let hk = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            let cpu_out = cpu_ops::run_scatter_reduce(
                cpu_pool(),
                rebind_view(input, &hi),
                dim,
                rebind_view(index, &hk),
                rebind_view(src, &hs),
                mode,
                include_self,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_scatter_reduce_fwd_gpu(
                input,
                dim,
                index,
                src,
                scatter_reduce_mode_code(mode),
                include_self,
            ) {
                return res;
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hi = host_copy_buffer(input)?;
                let hk = host_copy_buffer(index)?;
                let hs = host_copy_buffer(src)?;
                cpu_ops::run_scatter_reduce(
                    cpu_pool(),
                    rebind_view(input, &hi),
                    dim,
                    rebind_view(index, &hk),
                    rebind_view(src, &hs),
                    mode,
                    include_self,
                )
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(input.shape, input.dtype))
        }
    }
}

/// Dispatches exact analytical `(grad_input, grad_src)` backward for `scatter_reduce`.
#[allow(clippy::too_many_arguments)]
pub fn run_scatter_reduce_backward(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    output: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), input.device(), "scatter_reduce_backward")?;
    ensure_same_device(input.device(), output.device(), "scatter_reduce_backward")?;
    ensure_same_device(input.device(), index.device(), "scatter_reduce_backward")?;
    ensure_same_device(input.device(), src.device(), "scatter_reduce_backward")?;
    cpu_ops::validate_scatter_reduce_backward(&grad_out, &input, &output, dim, &index, &src)?;
    match input.device() {
        Device::Cpu => {
            let (gi, gs) = cpu_ops::run_scatter_reduce_backward(
                cpu_pool(),
                grad_out,
                input,
                output,
                dim,
                index,
                src,
                mode,
                include_self,
            )?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gi), StorageBuffer::Cpu(gs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(input.dtype) {
                let (gi, gs, cu, hit) = ctx.run_scatter_reduce_backward(
                    grad_out,
                    input,
                    output,
                    dim,
                    index,
                    src,
                    mode,
                    include_self,
                )?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gi), StorageBuffer::Igpu(gs)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(input)?;
            let ho = host_copy_buffer(output)?;
            let hk = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            let (gi, gs) = cpu_ops::run_scatter_reduce_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(input, &hi),
                rebind_view(output, &ho),
                dim,
                rebind_view(index, &hk),
                rebind_view(src, &hs),
                mode,
                include_self,
            )?;
            let ggi = StorageBuffer::from_bytes(Device::Igpu, gi.as_slice())?;
            let ggs = StorageBuffer::from_bytes(Device::Igpu, gs.as_slice())?;
            record_fallback_op();
            Ok((ggi, ggs))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_scatter_reduce_bwd_gpu(
                grad_out,
                output,
                input,
                dim,
                index,
                src,
                scatter_reduce_mode_code(mode),
                include_self,
            ) {
                return res;
            }
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hi = host_copy_buffer(input)?;
                let ho = host_copy_buffer(output)?;
                let hk = host_copy_buffer(index)?;
                let hs = host_copy_buffer(src)?;
                cpu_ops::run_scatter_reduce_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(input, &hi),
                    rebind_view(output, &ho),
                    dim,
                    rebind_view(index, &hk),
                    rebind_view(src, &hs),
                    mode,
                    include_self,
                )
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(input.shape, input.dtype),
                meta::empty_output(src.shape, src.dtype),
            ))
        }
    }
}

/// Dispatches ragged `segment_reduce(data, lengths, axis, mode, initial)`.
pub fn run_segment_reduce(
    data: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_segment_reduce(&data, lengths, axis, mode, "segment_reduce")?;
    match data.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu_ops::run_segment_reduce(cpu_pool(), data, lengths, axis, mode, initial)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = if mode == SegmentReduceMode::Mean {
                is_igpu_dropin_float(data.dtype)
            } else {
                is_igpu_dropin_scalar_ext(data.dtype)
            };
            if native {
                let (shape, out, cu, hit) =
                    ctx.run_segment_reduce(data, lengths, axis, mode, initial)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hd = host_copy_buffer(data)?;
            let (shape, out) = cpu_ops::run_segment_reduce(
                cpu_pool(),
                rebind_view(data, &hd),
                lengths,
                axis,
                mode,
                initial,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let mode_u32 = segment_reduce_mode_code(mode);
            if axis == 0
                && dispatch_gpu_reduce_spatial::supports_segment_reduce_fwd(
                    dev, data.dtype, mode_u32,
                )
            {
                let len_buf = upload_segment_lengths_i64(dev, lengths)?;
                let len_shape = Shape::new(&[lengths.len()]);
                let len_strides = Strides::contiguous(&len_shape);
                let len_view = TensorView {
                    buf: &len_buf,
                    shape: &len_shape,
                    strides: &len_strides,
                    offset: 0,
                    dtype: DType::I64,
                };
                if let Some(res) = dispatch_gpu_reduce_spatial::try_run_segment_reduce_fwd_gpu(
                    data, len_view, mode_u32, initial,
                ) {
                    return Ok((out_shape, res?));
                }
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hd = host_copy_buffer(data)?;
                cpu_ops::run_segment_reduce(
                    cpu_pool(),
                    rebind_view(data, &hd),
                    lengths,
                    axis,
                    mode,
                    initial,
                )
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, data.dtype),
            ))
        }
    }
}

/// Dispatches exact analytical `grad_data` backward for `segment_reduce`.
pub fn run_segment_reduce_backward(
    grad_out: TensorView<'_>,
    data: TensorView<'_>,
    output: TensorView<'_>,
    lengths: &[usize],
    axis: usize,
    mode: SegmentReduceMode,
    initial: Option<f64>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), data.device(), "segment_reduce_backward")?;
    ensure_same_device(data.device(), output.device(), "segment_reduce_backward")?;
    let _ =
        cpu_ops::validate_segment_reduce_backward(&grad_out, &data, &output, lengths, axis, mode)?;
    match data.device() {
        Device::Cpu => {
            let gd = cpu_ops::run_segment_reduce_backward(
                cpu_pool(),
                grad_out,
                data,
                output,
                lengths,
                axis,
                mode,
                initial,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gd))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(data.dtype) {
                let (gd, cu, hit) = ctx.run_segment_reduce_backward(
                    grad_out, data, output, lengths, axis, mode, initial,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gd));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hd = host_copy_buffer(data)?;
            let ho = host_copy_buffer(output)?;
            let gd = cpu_ops::run_segment_reduce_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(data, &hd),
                rebind_view(output, &ho),
                lengths,
                axis,
                mode,
                initial,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, gd.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let mode_u32 = segment_reduce_mode_code(mode);
            if axis == 0
                && (initial.is_none()
                    || matches!(mode, SegmentReduceMode::Sum | SegmentReduceMode::Mean))
                && grad_out.dtype == data.dtype
                && output.dtype == data.dtype
                && dispatch_gpu_reduce_spatial::supports_segment_reduce_bwd(
                    dev, data.dtype, mode_u32,
                )
            {
                let len_buf = upload_segment_lengths_i64(dev, lengths)?;
                let len_shape = Shape::new(&[lengths.len()]);
                let len_strides = Strides::contiguous(&len_shape);
                let len_view = TensorView {
                    buf: &len_buf,
                    shape: &len_shape,
                    strides: &len_strides,
                    offset: 0,
                    dtype: DType::I64,
                };
                if let Some(res) = dispatch_gpu_reduce_spatial::try_run_segment_reduce_bwd_gpu(
                    grad_out, output, data, len_view, mode_u32,
                ) {
                    return res;
                }
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hd = host_copy_buffer(data)?;
                let ho = host_copy_buffer(output)?;
                cpu_ops::run_segment_reduce_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(data, &hd),
                    rebind_view(output, &ho),
                    lengths,
                    axis,
                    mode,
                    initial,
                )
            })
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(data.shape, data.dtype))
        }
    }
}
