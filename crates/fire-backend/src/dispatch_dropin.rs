//! Wave 11 top-level backend dispatchers across `Device::Cpu`, native OpenCL 3.0 `Device::Igpu`
//! (`cpu_fallback_ops == 0`), `Device::Cuda`, `Device::Rocm`, and zero-byte `Device::Meta`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::dropin_ops as cpu_ops;
use crate::cpu::ensure_float_dtype;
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

// ============================================================================
// Public Enums (Re-exported at crate root via `pub use dispatch_dropin::*;`)
// ============================================================================

/// Elementwise floating/integer predicate operations matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinPredOp {
    IsFinite,
    IsPosInf,
    IsNegInf,
    SignBit,
}

/// Interpolation modes for `quantile` / `nanquantile` matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantileInterp {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

/// Reduction modes for `scatter_reduce` matching PyTorch 2.14.1 (`sum`, `prod`, `mean`, `amax`, `amin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScatterReduceMode {
    Sum,
    Prod,
    Mean,
    Amax,
    Amin,
}

/// Reduction modes for ragged `segment_reduce` matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegmentReduceMode {
    Sum,
    Prod,
    Mean,
    Max,
    Min,
}

/// Additional `torch.special.*` unary math operations (modified Bessel I0/I1/K0/K1/K0e/K1e,
/// spherical Bessel j0, Airy Ai, and Airy Ai').
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinSpecialUnaryOp {
    ModifiedBesselI0,
    ModifiedBesselI1,
    ModifiedBesselK0,
    ModifiedBesselK1,
    ScaledModifiedBesselK0,
    ScaledModifiedBesselK1,
    SphericalBesselJ0,
    AiryAi,
    AiryAiPrime,
}

/// Third/fourth-kind and shifted Chebyshev polynomial families (`V`, `W`, `T*`, `U*`, `V*`, `W*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinChebKind {
    V,
    W,
    ShiftedT,
    ShiftedU,
    ShiftedV,
    ShiftedW,
}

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

// ============================================================================
// 1. Predicates: `isfinite`, `isposinf`, `isneginf`, `signbit`
// ============================================================================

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

// ============================================================================
// 2. Broadcasted Logical XOR
// ============================================================================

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

// ============================================================================
// 3. Broadcasted `isclose`
// ============================================================================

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

// ============================================================================
// 4. Order Statistics: `median_dim`, `kthvalue_dim`, `mode_dim`, `quantile_dim`
// ============================================================================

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

// ============================================================================
// 5. NaN-Ignoring Reductions: `nansum` & `nanmean`
// ============================================================================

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

// ============================================================================
// 6. `scatter_reduce` & `scatter_reduce_backward`
// ============================================================================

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

// ============================================================================
// 7. `segment_reduce` & `segment_reduce_backward`
// ============================================================================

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

// ============================================================================
// 8. Special Math Unary Tails & Chebyshev Polynomial Families
// ============================================================================

/// Dispatches elementwise [`DropinSpecialUnaryOp`] (modified Bessel I0/I1/K0/K1/K0e/K1e,
/// spherical Bessel j0, Airy Ai, and Airy Ai').
pub fn run_dropin_special_unary(
    op: DropinSpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_float_dtype(x.dtype, "dropin_special_unary")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_dropin_special_unary(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(x.dtype) {
                let (out, cu, hit) = ctx.run_dropin_special_unary(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_dropin_special_unary(cpu_pool(), op, rebind_view(x, &hx))?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu_ops::run_dropin_special_unary(cpu_pool(), op, rebind_view(x, &hx))
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
    }
}

/// Dispatches broadcasted Chebyshev `V`/`W` and shifted `T`/`U`/`V`/`W` polynomials.
pub fn run_dropin_chebyshev(
    kind: DropinChebKind,
    x: TensorView<'_>,
    n: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), n.device(), "dropin_chebyshev")?;
    ensure_float_dtype(x.dtype, "dropin_chebyshev")?;
    cpu_ops::ensure_chebyshev_degree_dtype(n.dtype)?;
    let _ = x.strides.expand(x.shape, out_shape)?;
    let _ = n.strides.expand(n.shape, out_shape)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_dropin_chebyshev(cpu_pool(), kind, x, n, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(x.dtype) && is_igpu_dropin_scalar_ext(n.dtype) {
                let (out, cu, hit) = ctx.run_dropin_chebyshev(kind, x, n, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hn = host_copy_buffer(n)?;
            let cpu_out = cpu_ops::run_dropin_chebyshev(
                cpu_pool(),
                kind,
                rebind_view(x, &hx),
                rebind_view(n, &hn),
                out_shape,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hn = host_copy_buffer(n)?;
            cpu_ops::run_dropin_chebyshev(
                cpu_pool(),
                kind,
                rebind_view(x, &hx),
                rebind_view(n, &hn),
                out_shape,
            )
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(out_shape, x.dtype))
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

    fn make_f32_buf(dev: Device, vals: &[f32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc f32 buf")
    }

    fn make_i64_buf(dev: Device, vals: &[i64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc i64 buf")
    }

    fn make_i32_buf(dev: Device, vals: &[i32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc i32 buf")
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

    fn assert_close(got: f64, expected: f64, atol: f64, rtol: f64, label: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{label}: expected NaN, got {got}");
            return;
        }
        if expected.is_infinite() {
            assert_eq!(got, expected, "{label}: expected {expected}, got {got}");
            return;
        }
        let diff = (got - expected).abs();
        let tol = atol + rtol * expected.abs();
        assert!(
            diff <= tol,
            "{label}: got {got}, expected {expected} (diff {diff} > tol {tol})"
        );
    }

    #[test]
    fn dropin_predicates_logical_xor_and_isclose_parity() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s = Shape::new(&[6]);
        let st = Strides::contiguous(&s);

        for dev in test_devices() {
            let x = make_f32_buf(
                dev,
                &[0.0, -0.0, 1.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            );
            let xv = view(&x, &s, &st, DType::F32);

            assert_eq!(
                run_dropin_pred(DropinPredOp::IsFinite, xv)
                    .expect("isfinite")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![true, true, true, false, false, false]
            );
            assert_eq!(
                run_dropin_pred(DropinPredOp::IsPosInf, xv)
                    .expect("isposinf")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![false, false, false, true, false, false]
            );
            assert_eq!(
                run_dropin_pred(DropinPredOp::IsNegInf, xv)
                    .expect("isneginf")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![false, false, false, false, true, false]
            );
            assert_eq!(
                run_dropin_pred(DropinPredOp::SignBit, xv)
                    .expect("signbit")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![false, true, false, false, true, false]
            );

            // Signed integer signbit + isfinite
            let si = Shape::new(&[4]);
            let sti = Strides::contiguous(&si);
            let xi = make_i32_buf(dev, &[-5, 0, 7, i32::MIN]);
            let xiv = view(&xi, &si, &sti, DType::I32);
            assert_eq!(
                run_dropin_pred(DropinPredOp::SignBit, xiv)
                    .expect("int signbit")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![true, false, false, true]
            );
            assert_eq!(
                run_dropin_pred(DropinPredOp::IsFinite, xiv)
                    .expect("int isfinite")
                    .copy_to_host_bool()
                    .expect("read"),
                vec![true, true, true, true]
            );

            // logical_xor with broadcasting (2x1 xor 1x3 -> 2x3)
            let sa = Shape::new(&[2, 1]);
            let sta = Strides::contiguous(&sa);
            let sb = Shape::new(&[1, 3]);
            let stb = Strides::contiguous(&sb);
            let so = Shape::new(&[2, 3]);
            let a = make_f32_buf(dev, &[0.0, 2.5]);
            let b = make_i32_buf(dev, &[0, 1, -3]);
            let xor_out = run_logical_xor(
                view(&a, &sa, &sta, DType::F32),
                view(&b, &sb, &stb, DType::I32),
                &so,
            )
            .expect("logical_xor")
            .copy_to_host_bool()
            .expect("read");
            assert_eq!(xor_out, vec![false, true, true, true, false, false]);

            // isclose with equal_nan false vs true
            let ca = make_f32_buf(
                dev,
                &[
                    1.0,
                    1.0 + 1e-6,
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NAN,
                    -0.0,
                ],
            );
            let cb = make_f32_buf(
                dev,
                &[1.0, 1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0],
            );
            let ic_f = run_isclose(
                view(&ca, &s, &st, DType::F32),
                view(&cb, &s, &st, DType::F32),
                &s,
                1e-5,
                1e-8,
                false,
            )
            .expect("isclose false")
            .copy_to_host_bool()
            .expect("read");
            assert_eq!(ic_f, vec![true, true, true, false, false, true]);
            let ic_t = run_isclose(
                view(&ca, &s, &st, DType::F32),
                view(&cb, &s, &st, DType::F32),
                &s,
                1e-5,
                1e-8,
                true,
            )
            .expect("isclose true")
            .copy_to_host_bool()
            .expect("read");
            assert_eq!(ic_t, vec![true, true, true, false, true, true]);
        }

        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }

    #[test]
    fn dropin_order_stats_and_nan_reduces_parity() {
        let fb_before = execution_stats().cpu_fallback_ops;

        for dev in test_devices() {
            // PyTorch 2.14.1 median tie behavior: [2, 1, 1, 3] -> (1.0, 2)
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let x = make_f32_buf(dev, &[2.0, 1.0, 1.0, 3.0]);
            let (ms, mv, mi) =
                run_median_dim(view(&x, &s4, &st4, DType::F32), 0, false, false).expect("median");
            assert_eq!(ms.dims(), &[]);
            assert_eq!(mv.copy_to_host_f32().expect("v"), vec![1.0]);
            assert_eq!(mi.copy_to_host_i64().expect("i"), vec![2]);

            // median vs nanmedian with NaNs
            let s23 = Shape::new(&[2, 3]);
            let st23 = Strides::contiguous(&s23);
            let xn = make_f32_buf(dev, &[5.0, f32::NAN, 1.0, f32::NAN, f32::NAN, f32::NAN]);
            let (_, mv_nan, mi_nan) =
                run_median_dim(view(&xn, &s23, &st23, DType::F32), 1, false, false)
                    .expect("median nan");
            let v_nan = mv_nan.copy_to_host_f32().expect("v");
            let i_nan = mi_nan.copy_to_host_i64().expect("i");
            assert!(v_nan[0].is_nan() && v_nan[1].is_nan());
            assert_eq!(i_nan, vec![1, 0]);

            let (_, nmv, nmi) = run_median_dim(view(&xn, &s23, &st23, DType::F32), 1, true, true)
                .expect("nanmedian");
            let nm_vals = nmv.copy_to_host_f32().expect("v");
            assert_eq!(nm_vals[0], 1.0);
            assert!(nm_vals[1].is_nan());
            assert_eq!(nmi.copy_to_host_i64().expect("i"), vec![2, 0]);

            // kthvalue: NaN sorts after +inf
            let xk = make_f32_buf(dev, &[f32::NAN, 3.0, 1.0, f32::INFINITY]);
            let (_, kv, ki) =
                run_kthvalue_dim(view(&xk, &s4, &st4, DType::F32), 4, 0, false).expect("kthvalue");
            assert!(kv.copy_to_host_f32().expect("v")[0].is_nan());
            assert_eq!(ki.copy_to_host_i64().expect("i"), vec![0]);

            // mode: ties pick smallest value and its LAST occurrence
            let xm = make_f32_buf(dev, &[2.0, 1.0, 2.0, 1.0]);
            let (_, mode_v, mode_i) =
                run_mode_dim(view(&xm, &s4, &st4, DType::F32), 0, false).expect("mode");
            assert_eq!(mode_v.copy_to_host_f32().expect("v"), vec![1.0]);
            assert_eq!(mode_i.copy_to_host_i64().expect("i"), vec![3]);

            // quantile all 5 interpolation modes + ties-to-even Nearest
            let xq = make_f32_buf(dev, &[10.0, 20.0, 30.0, 40.0]);
            let qs = [0.25, 0.5];
            let (qsh, qlin) = run_quantile_dim(
                view(&xq, &s4, &st4, DType::F32),
                &qs,
                0,
                false,
                QuantileInterp::Linear,
                false,
            )
            .expect("quantile linear");
            assert_eq!(qsh.dims(), &[2]);
            let lin_v = qlin.copy_to_host_f32().expect("v");
            assert_close(f64::from(lin_v[0]), 17.5, 1e-5, 1e-5, "q linear 0.25");
            assert_close(f64::from(lin_v[1]), 25.0, 1e-5, 1e-5, "q linear 0.5");

            // Nearest: m=4, q=0.5 -> pos=1.5 -> round_ties_even(1.5)=2 -> 30.0
            let (_, qnear) = run_quantile_dim(
                view(&xq, &s4, &st4, DType::F32),
                &[0.5],
                0,
                false,
                QuantileInterp::Nearest,
                false,
            )
            .expect("quantile nearest");
            assert_eq!(qnear.copy_to_host_f32().expect("v"), vec![30.0]);

            // nansum & nanmean
            let (_, nsum) = run_nan_reduce_dim(view(&xn, &s23, &st23, DType::F32), 1, false, false)
                .expect("nansum");
            assert_eq!(nsum.copy_to_host_f32().expect("v"), vec![6.0, 0.0]);
            let (_, nmean) = run_nan_reduce_dim(view(&xn, &s23, &st23, DType::F32), 1, false, true)
                .expect("nanmean");
            let nm = nmean.copy_to_host_f32().expect("v");
            assert_eq!(nm[0], 3.0);
            assert!(nm[1].is_nan());
        }

        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }

    #[test]
    fn dropin_scatter_and_segment_reduce_fwd_bwd_parity() {
        let fb_before = execution_stats().cpu_fallback_ops;

        for dev in test_devices() {
            // scatter_reduce all 5 modes with zero factor in Prod & tie in Amax/Amin
            let sin = Shape::new(&[3]);
            let stin = Strides::contiguous(&sin);
            let ssrc = Shape::new(&[4]);
            let stsrc = Strides::contiguous(&ssrc);

            let input = make_f32_buf(dev, &[2.0, 5.0, 7.0]);
            let index = make_i64_buf(dev, &[0, 0, 1, 0]);
            let src = make_f32_buf(dev, &[0.0, 3.0, 5.0, 4.0]);
            let gout = make_f32_buf(dev, &[1.0, 2.0, 3.0]);

            for &mode in &[
                ScatterReduceMode::Sum,
                ScatterReduceMode::Prod,
                ScatterReduceMode::Mean,
                ScatterReduceMode::Amax,
                ScatterReduceMode::Amin,
            ] {
                for &inc in &[true, false] {
                    let out = run_scatter_reduce(
                        view(&input, &sin, &stin, DType::F32),
                        0,
                        view(&index, &ssrc, &stsrc, DType::I64),
                        view(&src, &ssrc, &stsrc, DType::F32),
                        mode,
                        inc,
                    )
                    .expect("scatter_reduce");
                    let (gi, gs) = run_scatter_reduce_backward(
                        view(&gout, &sin, &stin, DType::F32),
                        view(&input, &sin, &stin, DType::F32),
                        view(&out, &sin, &stin, DType::F32),
                        0,
                        view(&index, &ssrc, &stsrc, DType::I64),
                        view(&src, &ssrc, &stsrc, DType::F32),
                        mode,
                        inc,
                    )
                    .expect("scatter_reduce_backward");

                    let ov = out.copy_to_host_f32().expect("out");
                    let giv = gi.copy_to_host_f32().expect("gi");
                    let gsv = gs.copy_to_host_f32().expect("gs");

                    // Slot 2 is untouched: always retains input[2]=7.0 and grad_in[2]=grad_out[2]=3.0
                    assert_eq!(ov[2], 7.0);
                    assert_eq!(giv[2], 3.0);

                    if mode == ScatterReduceMode::Prod && inc {
                        // slot 0 factors: input[0]=2, src[0]=0, src[1]=3, src[3]=4 -> prod_other(src[0]) = 2*3*4 = 24
                        assert_eq!(ov[0], 0.0);
                        assert_eq!(giv[0], 0.0);
                        assert_eq!(gsv[0], 24.0);
                        assert_eq!(gsv[1], 0.0);
                        assert_eq!(gsv[3], 0.0);
                    }
                    if mode == ScatterReduceMode::Amax && inc {
                        // slot 1 has input[1]=5.0 and src[2]=5.0 -> tied! split grad_out[1]=2.0 evenly -> 1.0 each
                        assert_eq!(ov[1], 5.0);
                        assert_eq!(giv[1], 1.0);
                        assert_eq!(gsv[2], 1.0);
                    }
                }
            }

            // segment_reduce with empty segment + initial tie + Prod zero factor
            let sd = Shape::new(&[5]);
            let std = Strides::contiguous(&sd);
            let data = make_f32_buf(dev, &[0.0, 3.0, 5.0, 5.0, 2.0]);
            let lengths = [2usize, 0, 3];
            let so = Shape::new(&[3]);
            let sto = Strides::contiguous(&so);
            let sg = make_f32_buf(dev, &[2.0, 10.0, 6.0]);

            let (psh, pout) = run_segment_reduce(
                view(&data, &sd, &std, DType::F32),
                &lengths,
                0,
                SegmentReduceMode::Prod,
                Some(2.0),
            )
            .expect("seg prod");
            assert_eq!(psh.dims(), &[3]);
            assert_eq!(
                pout.copy_to_host_f32().expect("pout"),
                vec![0.0, 2.0, 100.0]
            );
            let pgrad = run_segment_reduce_backward(
                view(&sg, &so, &sto, DType::F32),
                view(&data, &sd, &std, DType::F32),
                view(&pout, &so, &sto, DType::F32),
                &lengths,
                0,
                SegmentReduceMode::Prod,
                Some(2.0),
            )
            .expect("seg prod bwd")
            .copy_to_host_f32()
            .expect("pg");
            // seg 0: init=2, data=[0, 3], g=2 => grad[0]=2*(2*3)=12, grad[1]=0
            // seg 2: init=2, data=[5, 5, 2], g=6 => grad=[6*20, 6*20, 6*50] = [120, 120, 300]
            assert_eq!(pgrad, vec![12.0, 0.0, 120.0, 120.0, 300.0]);

            // Max with initial=5.0 ties both 5.0s in seg 2 -> 3-way tie -> 6.0 / 3 = 2.0 each
            let (_, mout) = run_segment_reduce(
                view(&data, &sd, &std, DType::F32),
                &lengths,
                0,
                SegmentReduceMode::Max,
                Some(5.0),
            )
            .expect("seg max");
            assert_eq!(mout.copy_to_host_f32().expect("mout"), vec![5.0, 5.0, 5.0]);
            let mgrad = run_segment_reduce_backward(
                view(&sg, &so, &sto, DType::F32),
                view(&data, &sd, &std, DType::F32),
                view(&mout, &so, &sto, DType::F32),
                &lengths,
                0,
                SegmentReduceMode::Max,
                Some(5.0),
            )
            .expect("seg max bwd")
            .copy_to_host_f32()
            .expect("mg");
            assert_eq!(mgrad, vec![0.0, 0.0, 2.0, 2.0, 0.0]);
        }

        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }

    #[test]
    fn dropin_special_math_and_chebyshev_accuracy() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);

        let airy_pts = [-5.0f32, -1.5, 0.0, 1.5, 5.0];
        let airy_ref = [
            0.350_761_009_024_114_4_f64,
            0.464_256_583_647_816_8,
            0.355_028_053_887_817_2,
            0.071_749_492_363_241_15,
            0.000_108_344_428_141_418_4,
        ];

        let k_pts = [0.5f32, 1.0, 2.0, 5.0, 20.0];
        let k0_ref = [
            0.924_419_071_227_665_8_f64,
            0.421_024_438_240_708_33,
            0.113_893_872_749_533_4,
            0.003_691_098_334_042_594,
            5.741_237_76e-10,
        ];
        let k1_ref = [
            1.656_441_120_003_300_5_f64,
            0.601_907_230_197_234_6,
            0.139_865_881_816_522_4,
            0.004_044_613_445_452_164,
            5.883_058_0e-10,
        ];

        for dev in test_devices() {
            let ax = make_f32_buf(dev, &airy_pts);
            let ai = run_dropin_special_unary(
                DropinSpecialUnaryOp::AiryAi,
                view(&ax, &s5, &st5, DType::F32),
            )
            .expect("airy_ai")
            .copy_to_host_f32()
            .expect("read");
            for (i, (&got, &exp)) in ai.iter().zip(airy_ref.iter()).enumerate() {
                assert_close(f64::from(got), exp, 1e-6, 1e-5, &format!("{dev} airy[{i}]"));
            }

            let kx = make_f32_buf(dev, &k_pts);
            let k0 = run_dropin_special_unary(
                DropinSpecialUnaryOp::ModifiedBesselK0,
                view(&kx, &s5, &st5, DType::F32),
            )
            .expect("k0")
            .copy_to_host_f32()
            .expect("read");
            let k1 = run_dropin_special_unary(
                DropinSpecialUnaryOp::ModifiedBesselK1,
                view(&kx, &s5, &st5, DType::F32),
            )
            .expect("k1")
            .copy_to_host_f32()
            .expect("read");
            let k0e = run_dropin_special_unary(
                DropinSpecialUnaryOp::ScaledModifiedBesselK0,
                view(&kx, &s5, &st5, DType::F32),
            )
            .expect("k0e")
            .copy_to_host_f32()
            .expect("read");
            let k1e = run_dropin_special_unary(
                DropinSpecialUnaryOp::ScaledModifiedBesselK1,
                view(&kx, &s5, &st5, DType::F32),
            )
            .expect("k1e")
            .copy_to_host_f32()
            .expect("read");
            for i in 0..5 {
                let x = f64::from(k_pts[i]);
                assert_close(f64::from(k0[i]), k0_ref[i], 1e-6, 1e-5, "k0");
                assert_close(f64::from(k1[i]), k1_ref[i], 1e-6, 1e-5, "k1");
                assert_close(f64::from(k0e[i]), x.exp() * k0_ref[i], 1e-5, 1e-5, "k0e");
                assert_close(f64::from(k1e[i]), x.exp() * k1_ref[i], 1e-5, 1e-5, "k1e");
            }

            // Spherical Bessel j0
            let jx = make_f32_buf(dev, &[0.0, 1e-5, 1.0, std::f32::consts::PI, 2.5]);
            let j0 = run_dropin_special_unary(
                DropinSpecialUnaryOp::SphericalBesselJ0,
                view(&jx, &s5, &st5, DType::F32),
            )
            .expect("j0")
            .copy_to_host_f32()
            .expect("read");
            assert_close(f64::from(j0[0]), 1.0, 1e-6, 1e-6, "j0(0)");
            assert_close(f64::from(j0[2]), 1.0f64.sin(), 1e-6, 1e-6, "j0(1)");
            assert_close(f64::from(j0[3]), 0.0, 1e-6, 1e-6, "j0(pi)");

            // Chebyshev V, W, ShiftedT/U/V/W at x = 0.25, n = [-1, 0, 1, 2]
            let s1 = Shape::new(&[1]);
            let st1 = Strides::contiguous(&s1);
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let cx = make_f32_buf(dev, &[0.25]);
            let cn = make_i64_buf(dev, &[-1, 0, 1, 2]);
            let v_out = run_dropin_chebyshev(
                DropinChebKind::V,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb V")
            .copy_to_host_f32()
            .expect("read");
            assert_eq!(v_out, vec![0.0, 1.0, -0.5, -1.25]);

            let w_out = run_dropin_chebyshev(
                DropinChebKind::W,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb W")
            .copy_to_host_f32()
            .expect("read");
            assert_eq!(w_out, vec![0.0, 1.0, 1.5, -0.25]);

            let sv_out = run_dropin_chebyshev(
                DropinChebKind::ShiftedV,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb ShiftedV")
            .copy_to_host_f32()
            .expect("read");
            assert_eq!(sv_out, vec![0.0, 1.0, -2.0, 1.0]);

            let st_out = run_dropin_chebyshev(
                DropinChebKind::ShiftedT,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb ShiftedT")
            .copy_to_host_f32()
            .expect("read");
            // u = 2*0.25 - 1 = -0.5 -> T_0=1, T_1=-0.5, T_2=2*(-0.5)^2 - 1 = -0.5
            assert_eq!(st_out, vec![0.0, 1.0, -0.5, -0.5]);

            let su_out = run_dropin_chebyshev(
                DropinChebKind::ShiftedU,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb ShiftedU")
            .copy_to_host_f32()
            .expect("read");
            // u = -0.5 -> U_0=1, U_1=-1, U_2=2*(-0.5)*(-1)-1 = 0
            assert_eq!(su_out, vec![0.0, 1.0, -1.0, 0.0]);

            let sw_out = run_dropin_chebyshev(
                DropinChebKind::ShiftedW,
                view(&cx, &s1, &st1, DType::F32),
                view(&cn, &s4, &st4, DType::I64),
                &s4,
            )
            .expect("cheb ShiftedW")
            .copy_to_host_f32()
            .expect("read");
            // u = -0.5 -> W_0=1, W_1=0, W_2=2*(-0.5)*(0)-1 = -1
            assert_eq!(sw_out, vec![0.0, 1.0, 0.0, -1.0]);

            // Modified Bessel I0 and I1
            let ix = make_f32_buf(dev, &[0.0, 1.0, 2.0, -1.0, 5.0]);
            let i0 = run_dropin_special_unary(
                DropinSpecialUnaryOp::ModifiedBesselI0,
                view(&ix, &s5, &st5, DType::F32),
            )
            .expect("i0")
            .copy_to_host_f32()
            .expect("read");
            let i1 = run_dropin_special_unary(
                DropinSpecialUnaryOp::ModifiedBesselI1,
                view(&ix, &s5, &st5, DType::F32),
            )
            .expect("i1")
            .copy_to_host_f32()
            .expect("read");
            assert_close(f64::from(i0[0]), 1.0, 1e-6, 1e-6, "i0(0)");
            assert_close(f64::from(i0[1]), 1.266_065_877_8, 1e-6, 1e-5, "i0(1)");
            assert_close(f64::from(i0[3]), 1.266_065_877_8, 1e-6, 1e-5, "i0(-1)");
            assert_close(f64::from(i1[0]), 0.0, 1e-6, 1e-6, "i1(0)");
            assert_close(f64::from(i1[1]), 0.565_159_104, 1e-6, 1e-5, "i1(1)");
            assert_close(f64::from(i1[3]), -0.565_159_104, 1e-6, 1e-5, "i1(-1)");
        }

        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }

    #[test]
    fn dropin_meta_shapes_and_validation() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s = Shape::new(&[2, 5]);
        let st = Strides::contiguous(&s);
        let mb = meta::empty_output(&s, DType::F32);
        let mv = view(&mb, &s, &st, DType::F32);

        let pred = run_dropin_pred(DropinPredOp::IsFinite, mv).expect("meta pred");
        assert_eq!(pred.byte_len(), 10);

        let (qsh, qbuf) = run_quantile_dim(
            mv,
            &[0.25, 0.5, 0.75],
            1,
            false,
            QuantileInterp::Linear,
            false,
        )
        .expect("meta quantile");
        assert_eq!(qsh.dims(), &[3, 2]);
        assert_eq!(qbuf.byte_len(), 3 * 2 * 4);

        let (ssh, sbuf) =
            run_segment_reduce(mv, &[2, 0, 3], 1, SegmentReduceMode::Mean, None).expect("meta seg");
        assert_eq!(ssh.dims(), &[2, 3]);
        assert_eq!(sbuf.byte_len(), 2 * 3 * 4);

        // Validation error paths
        assert!(run_kthvalue_dim(mv, 0, 1, false).is_err());
        assert!(run_kthvalue_dim(mv, 6, 1, false).is_err());
        assert!(run_quantile_dim(mv, &[1.5], 1, false, QuantileInterp::Linear, false).is_err());
        assert!(run_segment_reduce(mv, &[2, 2], 1, SegmentReduceMode::Sum, None).is_err());

        // Scatter out-of-bounds index check on CPU and iGPU
        for dev in test_devices() {
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let inp = make_f32_buf(dev, &[1.0, 2.0, 3.0]);
            let bad_idx = make_i64_buf(dev, &[0, 5]);
            let src = make_f32_buf(dev, &[1.0, 1.0]);
            let err = run_scatter_reduce(
                view(&inp, &s3, &st3, DType::F32),
                0,
                view(&bad_idx, &s2, &st2, DType::I64),
                view(&src, &s2, &st2, DType::F32),
                ScatterReduceMode::Sum,
                true,
            )
            .expect_err("oob index must fail");
            assert_eq!(err.error_code(), "OUT_OF_BOUNDS");
        }
        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }

    #[test]
    fn dropin_remediation_parity_zero_fallback() {
        let fb_before = execution_stats().cpu_fallback_ops;

        for dev in test_devices() {
            // 1. segment_reduce(Mean, initial=Some(10.0))
            let s3 = Shape::new(&[3]);
            let st3 = Strides::contiguous(&s3);
            let sd = make_f32_buf(dev, &[1.0, 3.0, 5.0]);
            let (_, m_init) = run_segment_reduce(
                view(&sd, &s3, &st3, DType::F32),
                &[2, 0, 1],
                0,
                SegmentReduceMode::Mean,
                Some(10.0),
            )
            .expect("seg mean with initial");
            assert_eq!(
                m_init.copy_to_host_f32().expect("read"),
                vec![7.0, 10.0, 15.0]
            );

            // 2. Empty integer/bool segment_reduce Max/Min identities
            let s2 = Shape::new(&[2]);
            let st2 = Strides::contiguous(&s2);
            let xi32 = make_i32_buf(dev, &[10, 20]);
            let (_, imax) = run_segment_reduce(
                view(&xi32, &s2, &st2, DType::I32),
                &[2, 0],
                0,
                SegmentReduceMode::Max,
                None,
            )
            .expect("i32 max");
            let (_, imin) = run_segment_reduce(
                view(&xi32, &s2, &st2, DType::I32),
                &[2, 0],
                0,
                SegmentReduceMode::Min,
                None,
            )
            .expect("i32 min");
            let max32_b = imax.copy_to_host_bytes().expect("bytes");
            let min32_b = imin.copy_to_host_bytes().expect("bytes");
            let max32: Vec<i32> = max32_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            let min32: Vec<i32> = min32_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            assert_eq!(max32, vec![20, i32::MIN]);
            assert_eq!(min32, vec![10, i32::MAX]);

            let xb = StorageBuffer::from_bytes(dev, &[1u8, 0u8]).expect("bool buf");
            let (_, bmax) = run_segment_reduce(
                view(&xb, &s2, &st2, DType::Bool),
                &[2, 0],
                0,
                SegmentReduceMode::Max,
                None,
            )
            .expect("bool max");
            let (_, bmin) = run_segment_reduce(
                view(&xb, &s2, &st2, DType::Bool),
                &[2, 0],
                0,
                SegmentReduceMode::Min,
                None,
            )
            .expect("bool min");
            assert_eq!(bmax.copy_to_host_bool().expect("read"), vec![true, false]);
            assert_eq!(bmin.copy_to_host_bool().expect("read"), vec![false, true]);

            // 3. NaN backward for segment_reduce & scatter_reduce
            let s1 = Shape::new(&[1]);
            let st1 = Strides::contiguous(&s1);
            let d_nan = make_f32_buf(dev, &[1.0, f32::NAN, 3.0]);
            let g1 = make_f32_buf(dev, &[1.0]);
            let (_, o_nan) = run_segment_reduce(
                view(&d_nan, &s3, &st3, DType::F32),
                &[3],
                0,
                SegmentReduceMode::Max,
                None,
            )
            .expect("seg max nan");
            let seg_g = run_segment_reduce_backward(
                view(&g1, &s1, &st1, DType::F32),
                view(&d_nan, &s3, &st3, DType::F32),
                view(&o_nan, &s1, &st1, DType::F32),
                &[3],
                0,
                SegmentReduceMode::Max,
                None,
            )
            .expect("seg bwd nan")
            .copy_to_host_f32()
            .expect("read");
            assert_eq!(seg_g, vec![0.0, 1.0, 0.0]);

            let a_sc = make_f32_buf(dev, &[1.0, 2.0]);
            let s_sc = make_f32_buf(dev, &[f32::NAN, 3.0]);
            let i_sc = make_i64_buf(dev, &[0, 0]);
            let g_sc = make_f32_buf(dev, &[1.0, 1.0]);
            let o_sc = run_scatter_reduce(
                view(&a_sc, &s2, &st2, DType::F32),
                0,
                view(&i_sc, &s2, &st2, DType::I64),
                view(&s_sc, &s2, &st2, DType::F32),
                ScatterReduceMode::Amax,
                false,
            )
            .expect("scatter nan fwd");
            let (gi_sc, gs_sc) = run_scatter_reduce_backward(
                view(&g_sc, &s2, &st2, DType::F32),
                view(&a_sc, &s2, &st2, DType::F32),
                view(&o_sc, &s2, &st2, DType::F32),
                0,
                view(&i_sc, &s2, &st2, DType::I64),
                view(&s_sc, &s2, &st2, DType::F32),
                ScatterReduceMode::Amax,
                false,
            )
            .expect("scatter nan bwd");
            assert_eq!(gi_sc.copy_to_host_f32().expect("gi"), vec![0.0, 1.0]);
            let gsv = gs_sc.copy_to_host_f32().expect("gs");
            assert!(gsv[0].is_nan() && gsv[1].is_nan());

            // 4. Infinite inputs for spherical_bessel_j0, airy_ai, airy_ai_prime + Ai' accuracy
            let inf_buf = make_f32_buf(dev, &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
            let j0_inf = run_dropin_special_unary(
                DropinSpecialUnaryOp::SphericalBesselJ0,
                view(&inf_buf, &s3, &st3, DType::F32),
            )
            .expect("j0 inf")
            .copy_to_host_f32()
            .expect("read");
            assert_eq!(j0_inf[0], 0.0);
            assert_eq!(j0_inf[1], 0.0);
            assert!(j0_inf[2].is_nan());

            let ai_inf = run_dropin_special_unary(
                DropinSpecialUnaryOp::AiryAi,
                view(&inf_buf, &s3, &st3, DType::F32),
            )
            .expect("airy_ai inf")
            .copy_to_host_f32()
            .expect("read");
            assert!(ai_inf.iter().all(|v| v.is_nan()));

            let aip_inf = run_dropin_special_unary(
                DropinSpecialUnaryOp::AiryAiPrime,
                view(&inf_buf, &s3, &st3, DType::F32),
            )
            .expect("airy_ai_prime inf")
            .copy_to_host_f32()
            .expect("read");
            assert!(aip_inf.iter().all(|v| v.is_nan()));

            let s6 = Shape::new(&[6]);
            let st6 = Strides::contiguous(&s6);
            let aip_x = make_f32_buf(dev, &[-12.0, -5.5, -2.0, 0.0, 2.0, 8.0]);
            let aip_ref = [
                1.023_110_453_367_970_7_f64,
                0.864_197_217_771_398_4,
                0.618_259_020_741_691,
                -0.258_819_403_792_806_8,
                -0.053_090_384_433_653_63,
                -1.341_439_297_906_786_5e-7,
            ];
            let aip_got = run_dropin_special_unary(
                DropinSpecialUnaryOp::AiryAiPrime,
                view(&aip_x, &s6, &st6, DType::F32),
            )
            .expect("airy_ai_prime")
            .copy_to_host_f32()
            .expect("read");
            for (i, (&g, &r)) in aip_got.iter().zip(aip_ref.iter()).enumerate() {
                assert_close(f64::from(g), r, 1e-6, 1e-5, &format!("{dev} aip[{i}]"));
            }

            // 5. isclose large-integer (> 2^24) precision & invalid tolerance check
            let big_a = make_i64_buf(dev, &[16_777_217, 33_554_433, 2_000_000_002]);
            let big_b = make_i64_buf(dev, &[0, 16_777_216, 1_000_000_001]);
            let ic_rtol0 = run_isclose(
                view(&big_a, &s3, &st3, DType::I64),
                view(&big_b, &s3, &st3, DType::I64),
                &s3,
                0.0,
                16_777_216.0,
                false,
            )
            .expect("isclose big int rtol=0")
            .copy_to_host_bool()
            .expect("read");
            assert_eq!(ic_rtol0, vec![false, false, false]);

            let ic_rtol1 = run_isclose(
                view(&big_a, &s3, &st3, DType::I64),
                view(&big_b, &s3, &st3, DType::I64),
                &s3,
                1.0,
                0.0,
                false,
            )
            .expect("isclose big int rtol=1")
            .copy_to_host_bool()
            .expect("read");
            assert_eq!(ic_rtol1, vec![false, false, true]);

            let bad_tol = run_isclose(
                view(&big_a, &s3, &st3, DType::I64),
                view(&big_b, &s3, &st3, DType::I64),
                &s3,
                -1.0,
                0.0,
                false,
            )
            .expect_err("negative rtol must fail");
            assert_eq!(bad_tol.error_code(), "INVALID_ARGUMENT");

            // 6. quantile linear interpolation overflow guard on [-f32::MAX, f32::MAX]
            let ext = make_f32_buf(dev, &[-f32::MAX, f32::MAX]);
            let (_, q_ext) = run_quantile_dim(
                view(&ext, &s2, &st2, DType::F32),
                &[0.5],
                0,
                false,
                QuantileInterp::Linear,
                false,
            )
            .expect("quantile extreme");
            let qv = q_ext.copy_to_host_f32().expect("read")[0];
            assert!(qv.is_finite() && qv.abs() < 1.0, "{dev} q_ext={qv}");

            // 7. Chebyshev with huge out-of-range float degree (no OpenCL cast UB)
            let cx = make_f32_buf(dev, &[0.25]);
            let huge_n = make_f32_buf(dev, &[1.0e30]);
            let cheb_big = run_dropin_chebyshev(
                DropinChebKind::ShiftedT,
                view(&cx, &s1, &st1, DType::F32),
                view(&huge_n, &s1, &st1, DType::F32),
                &s1,
            )
            .expect("cheb huge float n")
            .copy_to_host_f32()
            .expect("read");
            assert!(cheb_big[0].is_finite());
        }

        assert_eq!(execution_stats().cpu_fallback_ops - fb_before, 0);
    }
}
