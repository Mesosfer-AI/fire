//! Clamp, multi-axis reductions, variance, extremum, `lp_norm`, `matmul_nd`, `addmm`, and `outer`.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::is_igpu_native_float;
use crate::dispatch_cuda_rocm::{
    is_discrete_gpu_native_float, run_cuda_addmm, run_cuda_lp_norm, run_cuda_matmul_nd,
    run_cuda_or_rocm_matmul, run_cuda_outer, run_cuda_reduce_dims, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::rocm::ops_dispatch::rocm_dispatch_context;
use crate::{
    cpu, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, record_rocm_op,
    require_igpu, ReduceOp, StorageBuffer, TensorView,
};
/// Dispatches elementwise `clamp(x, min, max)`.
pub fn run_clamp(
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "clamp")?;
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp requires at least one of min or max".into(),
        ));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_clamp(crate::cpu_pool(), x, min, max)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) =
                    ctx.run_clamp(x, min.map(|v| v as f32), max.map(|v| v as f32))?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::elementwise::run_clamp(crate::cpu_pool(), rebind_view(x, &hx), min, max)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_clamp(x, min, max)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_clamp(crate::cpu_pool(), rebind_view(x, &hx), min, max)
        }),
    }
}

/// Dispatches multi-axis or global reduction (`dims: &[]` reduces all axes).
pub fn run_reduce_dims(
    op: ReduceOp,
    x: TensorView<'_>,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "reduce_dims")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::reduce::run_reduce_dims(crate::cpu_pool(), op, x, dims, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_reduce_dims(op, x, dims, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_reduce_dims(
                crate::cpu_pool(),
                op,
                rebind_view(x, &hx),
                dims,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            if cpu::reduce::reduce_dims_count(x.shape, dims) == 0 && matches!(op, ReduceOp::Max) {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) || x.dtype == DType::I16 => {
            run_cuda_reduce_dims(ord, op, x, dims, keepdim)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_reduce_dims(
                    crate::cpu_pool(),
                    op,
                    rebind_view(x, &hx),
                    dims,
                    keepdim,
                )
            })
        }
    }
}

/// Dispatches multi-axis / global variance with configurable Bessel `correction` (PyTorch `torch.var`).
pub fn run_var_ext(
    x: TensorView<'_>,
    dims: &[usize],
    correction: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "var_ext")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::reduce::run_var_ext(crate::cpu_pool(), x, dims, correction, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_var_ext(x, dims, correction, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_var_ext(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                dims,
                correction,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_var_ext(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    dims,
                    correction,
                    keepdim,
                )
            })
        }
    }
}

/// Dispatches `min(dim)` returning `(shape, values, i32_indices)` across all 15 non-complex dtypes.
pub fn run_min_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "min_dim does not support complex dtype {}",
            x.dtype
        )));
    }
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::reduce::run_min_dim(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype.is_integer() || x.dtype == DType::Bool {
                let (shape, vals, idxs, cu, hit) = ctx.run_min_dim(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::reduce::run_min_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute min over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, vals, idxs) = ctx.run_argext_val_cuda(x, dim, keepdim, true)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(vals), StorageBuffer::Cuda(idxs)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            let (shape, vals, idxs) = ctx.run_argext_val_rocm(x, dim, keepdim, true)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(vals), StorageBuffer::Rocm(idxs)))
        }
    }
}

/// Dispatches `max(dim)` returning `(shape, values, i32_indices)` across all 15 non-complex dtypes.
pub fn run_max_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "max_dim does not support complex dtype {}",
            x.dtype
        )));
    }
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::reduce::run_max_dim(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype.is_integer() || x.dtype == DType::Bool {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_dim(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::reduce::run_max_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, vals, idxs) = ctx.run_argext_val_cuda(x, dim, keepdim, false)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(vals), StorageBuffer::Cuda(idxs)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            let (shape, vals, idxs) = ctx.run_argext_val_rocm(x, dim, keepdim, false)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(vals), StorageBuffer::Rocm(idxs)))
        }
    }
}

/// Dispatches `argmin(dim)` returning compact `I32` indices.
pub fn run_argmin(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "argmin")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_argmin(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_argmin(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_argmin(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute argmin over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, DType::I32)))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_argext_cuda(x, dim, keepdim, true)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm_dispatch_context(ord)?;
            let (shape, out) = ctx.run_argext_rocm(x, dim, keepdim, true)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(out)))
        }
    }
}

/// Dispatches Lp / Inf vector norm along `dims` (`dims: &[]` reduces all axes).
pub fn run_lp_norm(
    x: TensorView<'_>,
    ord: f64,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "lp_norm")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_lp_norm(crate::cpu_pool(), x, ord, dims, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_lp_norm(x, ord as f32, dims, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_lp_norm(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                ord,
                dims,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            if cpu::reduce::reduce_dims_count(x.shape, dims) == 0
                && (ord < 0.0 || ord == f64::INFINITY)
            {
                return Err(FireError::InvalidArgument(format!(
                    "Cannot compute vector norm with ord={ord} over an empty dimension"
                )));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(dev_ord)
            if is_discrete_gpu_native_float(x.dtype)
                && (ord == 2.0
                    || ord == 1.0
                    || ord == f64::INFINITY
                    || ord == f64::NEG_INFINITY) =>
        {
            run_cuda_lp_norm(dev_ord, x, ord, dims, keepdim)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_lp_norm(crate::cpu_pool(), rebind_view(x, &hx), ord, dims, keepdim)
            })
        }
    }
}

/// Dispatches general N-D broadcasting PyTorch `matmul` (`1D`..`N-D`).
pub fn run_matmul_nd(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "matmul_nd")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "matmul_nd dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "matmul_nd")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_matmul_nd(crate::cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_matmul_nd(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu::matmul::run_matmul_nd(
                crate::cpu_pool(),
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
            let shape = cpu::matmul::matmul_nd_output_shape(a.shape, b.shape)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, a.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(a.dtype) => run_cuda_matmul_nd(ord, a, b),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if (a.shape.rank() == 2 && b.shape.rank() == 2)
                || (a.shape.rank() == 3
                    && b.shape.rank() == 3
                    && a.shape.dims()[0] == b.shape.dims()[0])
            {
                run_cuda_or_rocm_matmul(a, b)
            } else {
                run_discrete_gpu_host_fallback_shaped(dev, || {
                    let ha = host_copy_buffer(a)?;
                    let hb = host_copy_buffer(b)?;
                    cpu::matmul::run_matmul_nd(
                        crate::cpu_pool(),
                        rebind_view(a, &ha),
                        rebind_view(b, &hb),
                    )
                })
            }
        }
    }
}

/// Dispatches fused `addmm(bias, mat1, mat2, beta, alpha) = beta * bias + alpha * (mat1 @ mat2)`.
pub fn run_addmm(
    bias: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    beta: f64,
    alpha: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(bias.device(), mat1.device(), "addmm")?;
    ensure_same_device(mat1.device(), mat2.device(), "addmm")?;
    if bias.dtype != mat1.dtype || mat1.dtype != mat2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "addmm dtype mismatch: {}, {}, {}",
            bias.dtype, mat1.dtype, mat2.dtype
        )));
    }
    cpu::ensure_float_dtype(mat1.dtype, "addmm")?;
    match mat1.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::matmul::run_addmm(crate::cpu_pool(), bias, mat1, mat2, beta, alpha)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(mat1.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_addmm(bias, mat1, mat2, beta as f32, alpha as f32)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h0 = host_copy_buffer(bias)?;
            let h1 = host_copy_buffer(mat1)?;
            let h2 = host_copy_buffer(mat2)?;
            let (shape, cpu_out) = cpu::matmul::run_addmm(
                crate::cpu_pool(),
                rebind_view(bias, &h0),
                rebind_view(mat1, &h1),
                rebind_view(mat2, &h2),
                beta,
                alpha,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::matmul::validate_addmm(bias.shape, mat1.shape, mat2.shape)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, mat1.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(mat1.dtype) => {
            run_cuda_addmm(ord, bias, mat1, mat2, beta, alpha)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let h0 = host_copy_buffer(bias)?;
                let h1 = host_copy_buffer(mat1)?;
                let h2 = host_copy_buffer(mat2)?;
                cpu::matmul::run_addmm(
                    crate::cpu_pool(),
                    rebind_view(bias, &h0),
                    rebind_view(mat1, &h1),
                    rebind_view(mat2, &h2),
                    beta,
                    alpha,
                )
            })
        }
    }
}

/// Dispatches 1D outer product `outer(a [M], b [N]) -> [M, N]`.
pub fn run_outer(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "outer")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "outer dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "outer")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_outer(crate::cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_outer(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu::matmul::run_outer(
                crate::cpu_pool(),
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
            if a.shape.rank() != 1 || b.shape.rank() != 1 {
                return Err(FireError::ShapeMismatch(
                    "outer requires two 1D tensors".into(),
                ));
            }
            let shape = Shape::new(&[a.shape.dims()[0], b.shape.dims()[0]]);
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, a.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(a.dtype) => run_cuda_outer(ord, a, b),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                cpu::matmul::run_outer(crate::cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
            })
        }
    }
}
