#![forbid(unsafe_code)]
//! Wave 12 unified backend dispatchers across `Device::Cpu`, native OpenCL 3.0 `Device::Igpu`
//! (`cpu_fallback_ops == 0` for all native iGPU dtypes), `Device::Cuda`, `Device::Rocm`,
//! and zero-byte `Device::Meta`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::cpu::ensure_float_dtype;
use crate::cpu::reduce::reduce_output_shape;
use crate::cpu::surface_ops as cpu_ops;
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::dispatch_gpu_reduce_spatial;
use crate::igpu::surface_kernels::{
    is_igpu_surface_any, is_igpu_surface_float, is_igpu_surface_int, is_igpu_surface_real_scalar,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

// ============================================================================
// Shared Validation & Layout Helpers (Reused by `igpu::surface_ops`)
// ============================================================================

#[inline]
pub(crate) fn checked_out_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

#[inline]
pub(crate) fn axis_layout(shape: &Shape, dim: usize) -> FireResult<(usize, usize, usize)> {
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "axis_layout: dimension {dim} out of range for shape {shape}"
        )));
    }
    let outer = dims[..dim]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "axis_layout: outer size overflow for shape {shape} along dim {dim}"
            ))
        })?;
    let axis_len = dims[dim];
    let inner = dims[dim + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "axis_layout: inner size overflow for shape {shape} along dim {dim}"
            ))
        })?;
    Ok((outer, axis_len, inner))
}

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn ensure_real_scalar_dtype(dtype: DType, op: &str) -> FireResult<()> {
    if dtype.is_floating_point() || dtype.is_integer() || dtype == DType::Bool {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op} requires a real numeric or Bool dtype, got {dtype}"
        )))
    }
}

pub(crate) fn validate_complex_inv_hyperbolic(op: u32, x: &TensorView<'_>) -> FireResult<()> {
    if op > 2 {
        return Err(FireError::InvalidArgument(format!(
            "complex_inv_hyperbolic: unknown op code {op} (expected 0=acosh, 1=asinh, 2=atanh)"
        )));
    }
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex_inv_hyperbolic requires Complex64 or Complex128 dtype, got {}",
            x.dtype
        )));
    }
    validate_view_strides(x, "complex_inv_hyperbolic")
}

fn validate_reduced_view_shape(
    reduced_shape: &Shape,
    x_shape: &Shape,
    dim: usize,
    label: &str,
    op: &str,
) -> FireResult<()> {
    let squeezed = reduce_output_shape(x_shape, dim, false)?;
    let kept = reduce_output_shape(x_shape, dim, true)?;
    if reduced_shape != &squeezed && reduced_shape != &kept {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {label} shape {reduced_shape} does not match reduction of {x_shape} along dim {dim} (expected {squeezed} or {kept})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_amax_amin_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    y: &TensorView<'_>,
    dim: usize,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "amax_amin_backward")?;
    if grad_out.dtype != x.dtype || y.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "amax_amin_backward dtype mismatch: grad_out={}, x={}, y={}",
            grad_out.dtype, x.dtype, y.dtype
        )));
    }
    validate_view_strides(x, "amax_amin_backward")?;
    validate_view_strides(y, "amax_amin_backward")?;
    validate_view_strides(grad_out, "amax_amin_backward")?;
    validate_reduced_view_shape(y.shape, x.shape, dim, "y", "amax_amin_backward")?;
    validate_reduced_view_shape(
        grad_out.shape,
        x.shape,
        dim,
        "grad_out",
        "amax_amin_backward",
    )?;
    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "amax_amin_backward: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }
    Ok(())
}

pub(crate) fn validate_prod_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    dim: usize,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "prod_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "prod_backward dtype mismatch: grad_out={}, x={}",
            grad_out.dtype, x.dtype
        )));
    }
    validate_view_strides(x, "prod_backward")?;
    validate_view_strides(grad_out, "prod_backward")?;
    validate_reduced_view_shape(grad_out.shape, x.shape, dim, "grad_out", "prod_backward")
}

pub(crate) fn validate_addcmul_addcdiv(
    input: &TensorView<'_>,
    tensor1: &TensorView<'_>,
    tensor2: &TensorView<'_>,
    is_div: bool,
) -> FireResult<Shape> {
    let op = if is_div { "addcdiv" } else { "addcmul" };
    if input.shape != tensor1.shape || input.shape != tensor2.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: all inputs must have identical shape, got input={}, tensor1={}, tensor2={}",
            input.shape, tensor1.shape, tensor2.shape
        )));
    }
    if input.dtype != tensor1.dtype || input.dtype != tensor2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: all inputs must have identical dtype, got input={}, tensor1={}, tensor2={}",
            input.dtype, tensor1.dtype, tensor2.dtype
        )));
    }
    let dtype = input.dtype;
    if is_div {
        if !(dtype.is_floating_point() || dtype.is_complex()) {
            return Err(FireError::DTypeMismatch(format!(
                "addcdiv requires floating-point or complex dtype, got {dtype}"
            )));
        }
    } else if !(dtype.is_floating_point() || dtype.is_integer() || dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "addcmul requires floating-point, integer, or complex dtype, got {dtype}"
        )));
    }
    validate_view_strides(input, op)?;
    validate_view_strides(tensor1, op)?;
    validate_view_strides(tensor2, op)?;
    Ok(input.shape.clone())
}

pub(crate) fn validate_cross(
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    dim: usize,
) -> FireResult<Shape> {
    if a.shape != b.shape {
        return Err(FireError::ShapeMismatch(format!(
            "cross: input shapes must match, got a={} and b={}",
            a.shape, b.shape
        )));
    }
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "cross: input dtypes must match, got a={} and b={}",
            a.dtype, b.dtype
        )));
    }
    let dtype = a.dtype;
    if !(dtype.is_floating_point() || dtype.is_integer() || dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "cross requires floating-point, integer, or complex dtype, got {dtype}"
        )));
    }
    validate_view_strides(a, "cross")?;
    validate_view_strides(b, "cross")?;
    let dims = a.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} out of range for shape {}",
            a.shape
        )));
    }
    if dims[dim] != 3 {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} must have size 3, got {} for shape {}",
            dims[dim], a.shape
        )));
    }
    Ok(a.shape.clone())
}

pub(crate) fn validate_fill_diagonal_layout(
    shape: &Shape,
    wrap: bool,
) -> FireResult<(usize, usize)> {
    let dims = shape.dims();
    let rank = dims.len();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "fill_diagonal: expected tensor with at least 2 dimensions, got shape {shape}"
        )));
    }
    if rank > 2 {
        let n = dims[0];
        if !dims.iter().all(|&d| d == n) {
            return Err(FireError::ShapeMismatch(format!(
                "fill_diagonal: all dimensions of input must be of equal length for rank > 2, got shape {shape}"
            )));
        }
    }
    let numel = shape.checked_numel()?;
    if numel == 0 {
        return Ok((0, 0));
    }
    let strides = Strides::contiguous(shape);
    let diag_stride = strides
        .as_slice()
        .iter()
        .try_fold(0usize, |acc, &s| acc.checked_add(s))
        .ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "fill_diagonal: diagonal stride overflows usize for shape {shape}"
            ))
        })?;
    let n_diag = if rank == 2 && wrap && dims[0] > dims[1] {
        numel.div_ceil(diag_stride)
    } else {
        dims[0].min(dims[1])
    };
    Ok((n_diag, diag_stride))
}

// ============================================================================
// 1. Complex Inverse Hyperbolic (`acosh`, `asinh`, `atanh`)
// ============================================================================

/// Dispatches principal-branch complex inverse hyperbolic ops (`0=acosh`, `1=asinh`, `2=atanh`)
/// natively across CPU (`Complex64`/`Complex128`), OpenCL iGPU (`Complex64`), CUDA/ROCm, and Meta.
pub fn run_complex_inv_hyperbolic(op: u32, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    validate_complex_inv_hyperbolic(op, &x)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_complex_inv_hyperbolic(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_inv_hyperbolic(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_complex_inv_hyperbolic(cpu_pool(), op, rebind_view(x, &hx))?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu_ops::run_complex_inv_hyperbolic(cpu_pool(), op, rebind_view(x, &hx))
        }),
        Device::Meta => {
            let out_bytes =
                checked_out_bytes(x.shape.checked_numel()?, x.dtype, "complex_inv_hyperbolic")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 2. Numerically Stable `logsumexp`
// ============================================================================

/// Dispatches `-inf`-safe, NaN-propagating `logsumexp` along `dim` (`axis_len == 0` yields `-inf`)
/// across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_logsumexp(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<StorageBuffer> {
    ensure_float_dtype(x.dtype, "logsumexp")?;
    validate_view_strides(&x, "logsumexp")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_logsumexp(cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_float(x.dtype) {
                let (out, cu, hit) = ctx.run_logsumexp(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_logsumexp(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_gpu_reduce_spatial::run_logsumexp_gpu(x, dim, keepdim)
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, x.dtype, "logsumexp")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 3 & 4. NaN-Propagating `amax` and `amin`
// ============================================================================

fn run_amax_amin_dispatch(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_max: bool,
) -> FireResult<StorageBuffer> {
    let op = if is_max { "amax" } else { "amin" };
    ensure_real_scalar_dtype(x.dtype, op)?;
    validate_view_strides(&x, op)?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    if x.shape.dims()[dim] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: expected reduction dim {dim} to have non-zero size for shape {}",
            x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = if is_max {
                cpu_ops::run_amax(cpu_pool(), x, dim, keepdim)?
            } else {
                cpu_ops::run_amin(cpu_pool(), x, dim, keepdim)?
            };
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_real_scalar(x.dtype) {
                let (out, cu, hit) = ctx.run_amax_amin(x, dim, keepdim, is_max)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = if is_max {
                cpu_ops::run_amax(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
            } else {
                cpu_ops::run_amin(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?
            };
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_gpu_reduce_spatial::run_amax_amin_gpu(x, dim, keepdim, is_max)
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

/// Dispatches NaN-propagating `amax` along `dim` across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_amax(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<StorageBuffer> {
    run_amax_amin_dispatch(x, dim, keepdim, true)
}

/// Dispatches NaN-propagating `amin` along `dim` across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_amin(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<StorageBuffer> {
    run_amax_amin_dispatch(x, dim, keepdim, false)
}

// ============================================================================
// 5. Tie-Splitting `amax` / `amin` Backward
// ============================================================================

/// Dispatches tie-splitting `amax`/`amin` backward across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_amax_amin_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "amax_amin_backward")?;
    ensure_same_device(x.device(), y.device(), "amax_amin_backward")?;
    validate_amax_amin_backward(&grad_out, &x, &y, dim)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_amax_amin_backward(cpu_pool(), grad_out, x, y, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_float(x.dtype) {
                let (out, cu, hit) = ctx.run_amax_amin_backward(grad_out, x, y, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hy = host_copy_buffer(y)?;
            let cpu_out = cpu_ops::run_amax_amin_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(y, &hy),
                dim,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_gpu_reduce_spatial::run_amax_amin_backward_gpu(grad_out, x, y, dim)
        }
        Device::Meta => {
            let out_bytes =
                checked_out_bytes(x.shape.checked_numel()?, x.dtype, "amax_amin_backward")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 6. Product Reduction (`prod`)
// ============================================================================

/// Dispatches `prod` along `dim` (`K == 0` yields `1`) across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_prod(x: TensorView<'_>, dim: usize, keepdim: bool) -> FireResult<StorageBuffer> {
    ensure_real_scalar_dtype(x.dtype, "prod")?;
    validate_view_strides(&x, "prod")?;
    let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_prod(cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_real_scalar(x.dtype) {
                let (out, cu, hit) = ctx.run_prod(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_prod(cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_gpu_reduce_spatial::run_prod_gpu(x, dim, keepdim)
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, x.dtype, "prod")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 7. Zero-Safe `prod` Backward
// ============================================================================

/// Dispatches zero-safe `prod` backward across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_prod_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "prod_backward")?;
    validate_prod_backward(&grad_out, &x, dim)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_prod_backward(cpu_pool(), grad_out, x, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_float(x.dtype) {
                let (out, cu, hit) = ctx.run_prod_backward(grad_out, x, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_prod_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                dim,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_gpu_reduce_spatial::run_prod_backward_gpu(grad_out, x, dim)
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, "prod_backward")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 8. `count_nonzero` (All DTypes -> `I64`)
// ============================================================================

/// Dispatches `count_nonzero` (global or along `dim`) outputting `DType::I64` across CPU,
/// OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_count_nonzero(x: TensorView<'_>, dim: Option<usize>) -> FireResult<StorageBuffer> {
    validate_view_strides(&x, "count_nonzero")?;
    let out_shape = match dim {
        None => Shape::scalar(),
        Some(d) => reduce_output_shape(x.shape, d, false)?,
    };
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_count_nonzero(cpu_pool(), x, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_any(x.dtype) {
                let (out, cu, hit) = ctx.run_count_nonzero(x, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_count_nonzero(cpu_pool(), rebind_view(x, &hx), dim)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu_ops::run_count_nonzero(cpu_pool(), rebind_view(x, &hx), dim)
        }),
        Device::Meta => {
            let out_bytes =
                checked_out_bytes(out_shape.checked_numel()?, DType::I64, "count_nonzero")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 9 & 10. Fused `addcmul` and `addcdiv`
// ============================================================================

fn run_addcmul_addcdiv_dispatch(
    input: TensorView<'_>,
    tensor1: TensorView<'_>,
    tensor2: TensorView<'_>,
    value: f64,
    is_div: bool,
) -> FireResult<StorageBuffer> {
    let op = if is_div { "addcdiv" } else { "addcmul" };
    ensure_same_device(input.device(), tensor1.device(), op)?;
    ensure_same_device(input.device(), tensor2.device(), op)?;
    let out_shape = validate_addcmul_addcdiv(&input, &tensor1, &tensor2, is_div)?;
    match input.device() {
        Device::Cpu => {
            let out = if is_div {
                cpu_ops::run_addcdiv(cpu_pool(), input, tensor1, tensor2, value)?
            } else {
                cpu_ops::run_addcmul(cpu_pool(), input, tensor1, tensor2, value)?
            };
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = if is_div {
                is_igpu_surface_float(input.dtype) || input.dtype == DType::Complex64
            } else {
                is_igpu_surface_float(input.dtype)
                    || is_igpu_surface_int(input.dtype)
                    || input.dtype == DType::Complex64
            };
            if native {
                let (out, cu, hit) =
                    ctx.run_addcmul_addcdiv(input, tensor1, tensor2, value, is_div)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hi = host_copy_buffer(input)?;
            let h1 = host_copy_buffer(tensor1)?;
            let h2 = host_copy_buffer(tensor2)?;
            let cpu_out = if is_div {
                cpu_ops::run_addcdiv(
                    cpu_pool(),
                    rebind_view(input, &hi),
                    rebind_view(tensor1, &h1),
                    rebind_view(tensor2, &h2),
                    value,
                )?
            } else {
                cpu_ops::run_addcmul(
                    cpu_pool(),
                    rebind_view(input, &hi),
                    rebind_view(tensor1, &h1),
                    rebind_view(tensor2, &h2),
                    value,
                )?
            };
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_gpu_reduce_spatial::run_addcmul_addcdiv_gpu(
            input, tensor1, tensor2, value, is_div,
        ),
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, input.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

/// Dispatches `input + value * tensor1 * tensor2` across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_addcmul(
    input: TensorView<'_>,
    tensor1: TensorView<'_>,
    tensor2: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    run_addcmul_addcdiv_dispatch(input, tensor1, tensor2, value, false)
}

/// Dispatches `input + value * tensor1 / tensor2` across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_addcdiv(
    input: TensorView<'_>,
    tensor1: TensorView<'_>,
    tensor2: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    run_addcmul_addcdiv_dispatch(input, tensor1, tensor2, value, true)
}

// ============================================================================
// 11. 3-D Vector Cross Product (`cross`)
// ============================================================================

/// Dispatches 3-D vector cross product `a x b` along `dim` across CPU, OpenCL iGPU, CUDA/ROCm, and Meta.
pub fn run_cross(a: TensorView<'_>, b: TensorView<'_>, dim: usize) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "cross")?;
    let out_shape = validate_cross(&a, &b, dim)?;
    match a.device() {
        Device::Cpu => {
            let out = cpu_ops::run_cross(cpu_pool(), a, b, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = is_igpu_surface_float(a.dtype)
                || is_igpu_surface_int(a.dtype)
                || a.dtype == DType::Complex64;
            if native {
                let (out, cu, hit) = ctx.run_cross(a, b, dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out =
                cpu_ops::run_cross(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb), dim)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            cpu_ops::run_cross(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb), dim)
        }),
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, a.dtype, "cross")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 12. Diagonal Fill (`fill_diagonal`)
// ============================================================================

/// Dispatches out-of-place `fill_diagonal(x, fill_value, wrap)` across CPU, OpenCL iGPU,
/// CUDA/ROCm, and Meta.
pub fn run_fill_diagonal(
    x: TensorView<'_>,
    fill_value: f64,
    wrap: bool,
) -> FireResult<StorageBuffer> {
    validate_view_strides(&x, "fill_diagonal")?;
    let _ = validate_fill_diagonal_layout(x.shape, wrap)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_fill_diagonal(cpu_pool(), x, fill_value, wrap)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_surface_any(x.dtype) {
                let (out, cu, hit) = ctx.run_fill_diagonal(x, fill_value, wrap)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu_ops::run_fill_diagonal(cpu_pool(), rebind_view(x, &hx), fill_value, wrap)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu_ops::run_fill_diagonal(cpu_pool(), rebind_view(x, &hx), fill_value, wrap)
        }),
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, "fill_diagonal")?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{execution_stats, igpu_is_available, run_unary_backward_hp, UnaryOp};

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

    fn make_f64_cpu_buf(vals: &[f64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc f64 buf")
    }

    fn make_c64_buf(dev: Device, pairs: &[(f32, f32)]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(pairs.len() * 8);
        for &(re, im) in pairs {
            bytes.extend_from_slice(&re.to_le_bytes());
            bytes.extend_from_slice(&im.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc c64 buf")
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
    fn logsumexp_empty_reduction_axis_returns_neg_inf() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s_empty_axis = Shape::new(&[2, 0, 3]);
        let st_empty_axis = Strides::contiguous(&s_empty_axis);
        let s_all_empty = Shape::new(&[0, 0]);
        let st_all_empty = Strides::contiguous(&s_all_empty);

        for dev in test_devices() {
            let empty_buf = StorageBuffer::from_bytes(dev, &[]).expect("empty buf");
            let vx = view(&empty_buf, &s_empty_axis, &st_empty_axis, DType::F32);
            for keepdim in [false, true] {
                let out = run_logsumexp(vx, 1, keepdim)
                    .expect("logsumexp empty axis")
                    .copy_to_host_f32()
                    .expect("d2h");
                assert_eq!(out.len(), 6);
                assert!(
                    out.iter().all(|&v| v == f32::NEG_INFINITY),
                    "dev={dev:?} keepdim={keepdim}: expected all -inf, got {out:?}"
                );
            }

            let v_all_empty = view(&empty_buf, &s_all_empty, &st_all_empty, DType::F32);
            let out_zero = run_logsumexp(v_all_empty, 1, false).expect("logsumexp [0,0]");
            assert_eq!(out_zero.byte_len(), 0);
        }

        // Verify CPU F64 empty reduction axis as well (no iGPU fallback).
        let cpu_empty = make_f64_cpu_buf(&[]);
        let s_f64 = Shape::new(&[2, 0]);
        let st_f64 = Strides::contiguous(&s_f64);
        let out_f64 = run_logsumexp(view(&cpu_empty, &s_f64, &st_f64, DType::F64), 1, false)
            .expect("cpu f64 empty axis")
            .copy_to_host_f64()
            .expect("d2h f64");
        assert_eq!(out_f64, vec![f64::NEG_INFINITY, f64::NEG_INFINITY]);

        // Verify Meta backend returns exact output byte size.
        let meta_empty = StorageBuffer::from_bytes(Device::Meta, &[]).expect("meta empty");
        let meta_out = run_logsumexp(
            view(&meta_empty, &s_empty_axis, &st_empty_axis, DType::F32),
            1,
            false,
        )
        .expect("meta logsumexp empty axis");
        assert_eq!(meta_out.byte_len(), 6 * 4);
        assert_eq!(execution_stats().cpu_fallback_ops, fb_before);
    }

    #[test]
    fn amax_amin_backward_nan_and_inf_grad_pytorch_parity() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let sx = Shape::new(&[3]);
        let stx = Strides::contiguous(&sx);
        let sy = Shape::scalar();
        let sty = Strides::contiguous(&sy);

        for dev in test_devices() {
            // 1) y = NaN with grad_out = 1.0 AND grad_out = 0.0 -> [NaN, NaN, NaN]
            let x_nan = make_f32_buf(dev, &[1.0, f32::NAN, 2.0]);
            let y_nan = make_f32_buf(dev, &[f32::NAN]);
            for g in [1.0f32, 0.0f32] {
                let go = make_f32_buf(dev, &[g]);
                let gx = run_amax_amin_backward(
                    view(&go, &sy, &sty, DType::F32),
                    view(&x_nan, &sx, &stx, DType::F32),
                    view(&y_nan, &sy, &sty, DType::F32),
                    0,
                )
                .expect("amax_amin bwd nan")
                .copy_to_host_f32()
                .expect("d2h");
                assert_eq!(gx.len(), 3);
                assert!(
                    gx.iter().all(|v| v.is_nan()),
                    "dev={dev:?} g={g}: expected [NaN, NaN, NaN], got {gx:?}"
                );
            }

            // 2) tie_count == 0 -> [NaN, NaN, NaN] even when grad_out == 0.0
            let x_fin = make_f32_buf(dev, &[1.0, 3.0, 3.0]);
            let y_nomatch = make_f32_buf(dev, &[9.0]);
            let go_zero = make_f32_buf(dev, &[0.0]);
            let gx_nomatch = run_amax_amin_backward(
                view(&go_zero, &sy, &sty, DType::F32),
                view(&x_fin, &sx, &stx, DType::F32),
                view(&y_nomatch, &sy, &sty, DType::F32),
                0,
            )
            .expect("amax_amin bwd tie_count=0")
            .copy_to_host_f32()
            .expect("d2h");
            assert!(
                gx_nomatch.iter().all(|v| v.is_nan()),
                "dev={dev:?}: expected all NaN for tie_count=0, got {gx_nomatch:?}"
            );

            // 3) grad_out = NaN -> [NaN, NaN, NaN]
            let y_tie = make_f32_buf(dev, &[3.0]);
            let go_nan = make_f32_buf(dev, &[f32::NAN]);
            let gx_gnan = run_amax_amin_backward(
                view(&go_nan, &sy, &sty, DType::F32),
                view(&x_fin, &sx, &stx, DType::F32),
                view(&y_tie, &sy, &sty, DType::F32),
                0,
            )
            .expect("amax_amin bwd grad=NaN")
            .copy_to_host_f32()
            .expect("d2h");
            assert!(
                gx_gnan.iter().all(|v| v.is_nan()),
                "dev={dev:?}: expected all NaN for grad_out=NaN, got {gx_gnan:?}"
            );

            // 4) grad_out = +Inf -> [NaN, +Inf, +Inf]
            let go_inf = make_f32_buf(dev, &[f32::INFINITY]);
            let gx_ginf = run_amax_amin_backward(
                view(&go_inf, &sy, &sty, DType::F32),
                view(&x_fin, &sx, &stx, DType::F32),
                view(&y_tie, &sy, &sty, DType::F32),
                0,
            )
            .expect("amax_amin bwd grad=+Inf")
            .copy_to_host_f32()
            .expect("d2h");
            assert!(
                gx_ginf[0].is_nan(),
                "dev={dev:?}: expected NaN at non-tie for +Inf grad, got {gx_ginf:?}"
            );
            assert_eq!(gx_ginf[1], f32::INFINITY);
            assert_eq!(gx_ginf[2], f32::INFINITY);

            // 5) grad_out = 6.0 -> [0.0, 3.0, 3.0]
            let go_fin = make_f32_buf(dev, &[6.0]);
            let gx_fin = run_amax_amin_backward(
                view(&go_fin, &sy, &sty, DType::F32),
                view(&x_fin, &sx, &stx, DType::F32),
                view(&y_tie, &sy, &sty, DType::F32),
                0,
            )
            .expect("amax_amin bwd tie")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx_fin, vec![0.0, 3.0, 3.0]);
        }
        assert_eq!(execution_stats().cpu_fallback_ops, fb_before);
    }

    #[test]
    fn prod_backward_prefix_suffix_subnormals_and_zeros() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let sy = Shape::scalar();
        let sty = Strides::contiguous(&sy);

        for dev in test_devices() {
            // Subnormal full product (`1e-20 * 1e-20 = 1e-40`) stays exact without division loss.
            let x_sub = make_f32_buf(dev, &[1.0e-20, 1.0e-20]);
            let go1 = make_f32_buf(dev, &[1.0]);
            let gx_sub = run_prod_backward(
                view(&go1, &sy, &sty, DType::F32),
                view(&x_sub, &s2, &st2, DType::F32),
                0,
            )
            .expect("prod_bwd subnormal")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx_sub, vec![1.0e-20, 1.0e-20]);

            // Single zero and multiple zeros.
            let x_z1 = make_f32_buf(dev, &[2.0, 0.0, 4.0]);
            let go3 = make_f32_buf(dev, &[3.0]);
            let gx_z1 = run_prod_backward(
                view(&go3, &sy, &sty, DType::F32),
                view(&x_z1, &s3, &st3, DType::F32),
                0,
            )
            .expect("prod_bwd 1 zero")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx_z1, vec![0.0, 24.0, 0.0]);

            let x_z2 = make_f32_buf(dev, &[0.0, 2.0, 0.0]);
            let gx_z2 = run_prod_backward(
                view(&go3, &sy, &sty, DType::F32),
                view(&x_z2, &s3, &st3, DType::F32),
                0,
            )
            .expect("prod_bwd 2 zeros")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx_z2, vec![0.0, 0.0, 0.0]);

            // Non-finite input: [Inf, 0.0, 2.0] -> [0.0, Inf, NaN].
            let x_inf = make_f32_buf(dev, &[f32::INFINITY, 0.0, 2.0]);
            let gx_inf = run_prod_backward(
                view(&go1, &sy, &sty, DType::F32),
                view(&x_inf, &s3, &st3, DType::F32),
                0,
            )
            .expect("prod_bwd inf")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx_inf[0], 0.0);
            assert_eq!(gx_inf[1], f32::INFINITY);
            assert!(gx_inf[2].is_nan());
        }
        assert_eq!(execution_stats().cpu_fallback_ops, fb_before);
    }

    #[test]
    fn acosh_backward_at_neg_one_and_complex_edge_cases() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);

        for dev in test_devices() {
            let x = make_f32_buf(dev, &[-1.0, 1.0]);
            let go = make_f32_buf(dev, &[1.0, 1.0]);
            let gx = run_unary_backward_hp(
                UnaryOp::Acosh,
                view(&go, &s2, &st2, DType::F32),
                view(&x, &s2, &st2, DType::F32),
            )
            .expect("acosh bwd")
            .copy_to_host_f32()
            .expect("d2h");
            assert_eq!(gx[0], f32::INFINITY, "dev={dev:?}: acosh bwd at -1.0");
            assert_eq!(gx[1], f32::INFINITY, "dev={dev:?}: acosh bwd at +1.0");

            // Large complex atanh must not overflow `mx * denom_r` to Inf.
            let z_large = make_c64_buf(dev, &[(3.0e38, 3.0e38), (1.0e20, 1.0e20)]);
            let out_atanh =
                run_complex_inv_hyperbolic(2, view(&z_large, &s2, &st2, DType::Complex64))
                    .expect("complex atanh large")
                    .copy_to_host_f32()
                    .expect("d2h c64");
            assert!(
                out_atanh[0] >= 0.0 && out_atanh[0].is_finite(),
                "dev={dev:?}: expected non-negative finite real part, got {out_atanh:?}"
            );
            if dev == Device::Cpu {
                assert!(
                    out_atanh[0] > 0.0,
                    "cpu: expected positive subnormal real part, got {out_atanh:?}"
                );
            }
            assert!(
                (out_atanh[1] - std::f32::consts::FRAC_PI_2).abs() < 1e-5,
                "dev={dev:?}: expected ~pi/2 imag part, got {out_atanh:?}"
            );
            assert!(
                (out_atanh[2] - 0.5e-20).abs() <= 1e-25,
                "dev={dev:?}: expected ~0.5e-20 real part, got {out_atanh:?}"
            );
            assert!(
                (out_atanh[3] - std::f32::consts::FRAC_PI_2).abs() < 1e-5,
                "dev={dev:?}: expected ~pi/2 imag part, got {out_atanh:?}"
            );

            // Near-branch-point acosh exercises `fire_c_sqrt_f32` tiny-modulus scaling (`r < 1e-30`).
            let z_tiny = make_c64_buf(dev, &[(1.0, 1.0e-35)]);
            let out_acosh =
                run_complex_inv_hyperbolic(0, view(&z_tiny, &s1, &st1, DType::Complex64))
                    .expect("complex acosh tiny imag")
                    .copy_to_host_f32()
                    .expect("d2h acosh");
            let expected_tiny = (1.0e-35_f64).sqrt() as f32;
            assert!(
                (out_acosh[0] - expected_tiny).abs() <= expected_tiny * 1e-4,
                "dev={dev:?}: expected re ~{expected_tiny}, got {out_acosh:?}"
            );
            assert!(
                (out_acosh[1] - expected_tiny).abs() <= expected_tiny * 1e-4,
                "dev={dev:?}: expected im ~{expected_tiny}, got {out_acosh:?}"
            );
        }
        assert_eq!(execution_stats().cpu_fallback_ops, fb_before);
    }

    #[test]
    fn surface_ext_int_dtypes_zero_fallback_and_u64_unsigned_parity() {
        let fb_before = execution_stats().cpu_fallback_ops;
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let s22 = Shape::new(&[2, 2]);
        let st22 = Strides::contiguous(&s22);

        type ExtSurfaceCase = (DType, Vec<u8>, Vec<u8>, Vec<u8>, f64);
        let ext_cases: &[ExtSurfaceCase] = &[
            (
                DType::I16,
                [-12i16, 0, 7]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                [2i16, -3, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
                [5i16, 6, -1].iter().flat_map(|v| v.to_le_bytes()).collect(),
                -42.0,
            ),
            (
                DType::U16,
                [40_000u16, 0, 5]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                [3u16, 2, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
                [7u16, 8, 9].iter().flat_map(|v| v.to_le_bytes()).collect(),
                60_000.0,
            ),
            (
                DType::U32,
                [3_000_000_000u32, 0, 7]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                [2u32, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
                [5u32, 6, 7].iter().flat_map(|v| v.to_le_bytes()).collect(),
                3_500_000_000.0,
            ),
            (
                DType::U64,
                [u64::MAX - 5, 0, 9]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                [2u64, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
                [5u64, 6, 7].iter().flat_map(|v| v.to_le_bytes()).collect(),
                1.0e19,
            ),
        ];

        for &(dtype, ref a_bytes, ref b_bytes, ref c_bytes, fill_v) in ext_cases {
            let ca = StorageBuffer::from_bytes(Device::Cpu, a_bytes).expect("cpu a");
            let cb = StorageBuffer::from_bytes(Device::Cpu, b_bytes).expect("cpu b");
            let cc = StorageBuffer::from_bytes(Device::Cpu, c_bytes).expect("cpu c");
            let mut m22_bytes = Vec::with_capacity(4 * dtype.byte_size());
            m22_bytes.extend_from_slice(&a_bytes[..dtype.byte_size() * 2]);
            m22_bytes.extend_from_slice(&b_bytes[..dtype.byte_size() * 2]);
            let cm = StorageBuffer::from_bytes(Device::Cpu, &m22_bytes).expect("cpu m");

            let cpu_amax = run_amax(view(&ca, &s3, &st3, dtype), 0, false)
                .expect("cpu amax")
                .copy_to_host_bytes()
                .expect("bytes");
            let cpu_amin = run_amin(view(&ca, &s3, &st3, dtype), 0, false)
                .expect("cpu amin")
                .copy_to_host_bytes()
                .expect("bytes");
            let cpu_prod = run_prod(view(&cb, &s3, &st3, dtype), 0, false)
                .expect("cpu prod")
                .copy_to_host_bytes()
                .expect("bytes");
            let cpu_cnz = run_count_nonzero(view(&ca, &s3, &st3, dtype), None)
                .expect("cpu cnz")
                .copy_to_host_bytes()
                .expect("bytes");
            let cpu_addcmul = run_addcmul(
                view(&ca, &s3, &st3, dtype),
                view(&cb, &s3, &st3, dtype),
                view(&cc, &s3, &st3, dtype),
                2.0,
            )
            .expect("cpu addcmul")
            .copy_to_host_bytes()
            .expect("bytes");
            let cpu_cross = run_cross(view(&cb, &s3, &st3, dtype), view(&cc, &s3, &st3, dtype), 0)
                .expect("cpu cross")
                .copy_to_host_bytes()
                .expect("bytes");
            let cpu_fill = run_fill_diagonal(view(&cm, &s22, &st22, dtype), fill_v, false)
                .expect("cpu fill_diagonal")
                .copy_to_host_bytes()
                .expect("bytes");

            if igpu_is_available() {
                let ga = StorageBuffer::from_bytes(Device::Igpu, a_bytes).expect("igpu a");
                let gb = StorageBuffer::from_bytes(Device::Igpu, b_bytes).expect("igpu b");
                let gc = StorageBuffer::from_bytes(Device::Igpu, c_bytes).expect("igpu c");
                let gm = StorageBuffer::from_bytes(Device::Igpu, &m22_bytes).expect("igpu m");

                assert_eq!(
                    run_amax(view(&ga, &s3, &st3, dtype), 0, false)
                        .expect("igpu amax")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_amax,
                    "amax mismatch for {dtype}"
                );
                assert_eq!(
                    run_amin(view(&ga, &s3, &st3, dtype), 0, false)
                        .expect("igpu amin")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_amin,
                    "amin mismatch for {dtype}"
                );
                assert_eq!(
                    run_prod(view(&gb, &s3, &st3, dtype), 0, false)
                        .expect("igpu prod")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_prod,
                    "prod mismatch for {dtype}"
                );
                assert_eq!(
                    run_count_nonzero(view(&ga, &s3, &st3, dtype), None)
                        .expect("igpu cnz")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_cnz,
                    "count_nonzero mismatch for {dtype}"
                );
                assert_eq!(
                    run_addcmul(
                        view(&ga, &s3, &st3, dtype),
                        view(&gb, &s3, &st3, dtype),
                        view(&gc, &s3, &st3, dtype),
                        2.0,
                    )
                    .expect("igpu addcmul")
                    .copy_to_host_bytes()
                    .expect("bytes"),
                    cpu_addcmul,
                    "addcmul mismatch for {dtype}"
                );
                assert_eq!(
                    run_cross(view(&gb, &s3, &st3, dtype), view(&gc, &s3, &st3, dtype), 0,)
                        .expect("igpu cross")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_cross,
                    "cross mismatch for {dtype}"
                );
                assert_eq!(
                    run_fill_diagonal(view(&gm, &s22, &st22, dtype), fill_v, false)
                        .expect("igpu fill_diagonal")
                        .copy_to_host_bytes()
                        .expect("bytes"),
                    cpu_fill,
                    "fill_diagonal mismatch for {dtype}"
                );
            }
        }
        assert_eq!(execution_stats().cpu_fallback_ops, fb_before);
    }
}
