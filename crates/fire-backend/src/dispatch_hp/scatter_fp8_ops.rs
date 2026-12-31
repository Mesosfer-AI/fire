//! High-priority scatter, gather, 1-D slice indexing, FP8 scaled GEMM, and FP8 quantize dispatchers.

use fire_types::{DType, Device, FireError, FireResult};

use super::{
    is_igpu_native_float_or_fp8, is_igpu_native_non_f64, validate_dim, validate_index_dtype,
};
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::{
    cpu, cpu_pool, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu,
    StorageBuffer, TensorView,
};

/// Device-agnostic validation for `scatter`, `scatter_scalar`, and `scatter_add` run BEFORE
/// device dispatch so `Device::Meta`, `Device::Cpu`, and `Device::Igpu` reject identical inputs.
fn validate_scatter_args(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<()> {
    validate_index_dtype(index.dtype, op)?;
    if let Some(sv) = src {
        if x.dtype != sv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dtype mismatch between self ({}) and src ({})",
                x.dtype, sv.dtype
            )));
        }
    }
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index rank {} must match self rank 0",
                index.shape.rank()
            )));
        }
        if let Some(sv) = src {
            if sv.shape.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: src rank {} must match self rank 0",
                    sv.shape.rank()
                )));
            }
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if index.shape.numel() == 0 {
        return Ok(());
    }
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match self rank {rank}",
            index.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let idx_dims = index.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > x_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {d}",
                index.shape, x.shape
            )));
        }
    }
    if let Some(sv) = src {
        if sv.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} must match self rank {rank}",
                sv.shape.rank()
            )));
        }
        let s_dims = sv.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > s_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {d}",
                    index.shape, sv.shape
                )));
            }
        }
    }
    Ok(())
}

/// Device-agnostic validation for `index_add` and `index_copy` run BEFORE device dispatch.
fn validate_index_source_args(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    source: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    validate_index_dtype(index.dtype, op)?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    if x.dtype != source.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between self ({}) and source ({})",
            x.dtype, source.dtype
        )));
    }
    let idx_len = index.shape.numel();
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if source.shape.rank() > 1 || source.shape.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index length {idx_len}",
                source.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if source.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} must match self rank {rank}",
            source.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let s_dims = source.shape.dims();
    for d in 0..rank {
        let expected = if d == dim { idx_len } else { x_dims[d] };
        if s_dims[d] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} must match expected size {expected} at dim {d} (self {})",
                source.shape, x.shape
            )));
        }
    }
    Ok(())
}

/// Dispatches out-of-place `scatter(x, dim, index, src)`.
pub fn run_scatter(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter")?;
    ensure_same_device(x.device(), src.device(), "scatter")?;
    validate_scatter_args(&x, dim, &index, Some(&src), "scatter")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter(cpu_pool(), x, dim, index, src)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_scatter(x, dim, index, src)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            cpu::scan_transform::run_scatter(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
            )
        }),
    }
}

/// Dispatches out-of-place scalar `scatter(x, dim, index, value)`.
pub fn run_scatter_scalar(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter_scalar")?;
    validate_scatter_args(&x, dim, &index, None, "scatter_scalar")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter_scalar(cpu_pool(), x, dim, index, value)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            // Byte-generic `scatter_scalar_bytes` handles all 11 dtypes including F64 natively.
            let (out, cu, hit) = ctx.run_scatter_scalar(x, dim, index, value)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            cpu::scan_transform::run_scatter_scalar(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                value,
            )
        }),
    }
}

/// Dispatches out-of-place `scatter_add(x, dim, index, src)`.
pub fn run_scatter_add_hp(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    src: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "scatter_add")?;
    ensure_same_device(x.device(), src.device(), "scatter_add")?;
    validate_scatter_args(&x, dim, &index, Some(&src), "scatter_add")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_scatter_add_hp(cpu_pool(), x, dim, index, src)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_scatter_add_hp(x, dim, index, src)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            let cpu_out = cpu::scan_transform::run_scatter_add_hp(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(src)?;
            cpu::scan_transform::run_scatter_add_hp(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(src, &hs),
            )
        }),
    }
}

/// Dispatches `take_along_dim(x, indices, dim)` with PyTorch non-`dim` broadcasting.
pub fn run_take_along_dim(
    x: TensorView<'_>,
    indices: TensorView<'_>,
    dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), indices.device(), "take_along_dim")?;
    validate_index_dtype(indices.dtype, "take_along_dim")?;
    let rank = x.shape.rank();
    if indices.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "take_along_dim: input rank {rank} must match indices rank {}",
            indices.shape.rank()
        )));
    }
    validate_dim(x.shape, dim, "take_along_dim")?;

    let mut out_numel = 1usize;
    if rank > 0 {
        let x_dims = x.shape.dims();
        let idx_dims = indices.shape.dims();
        for d in 0..rank {
            let sz = if d == dim {
                idx_dims[d]
            } else if x_dims[d] == idx_dims[d] {
                x_dims[d]
            } else if x_dims[d] == 1 {
                idx_dims[d]
            } else if idx_dims[d] == 1 {
                x_dims[d]
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "take_along_dim: cannot broadcast input shape {} and indices shape {} at dim {d}",
                    x.shape, indices.shape
                )));
            };
            out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                FireError::InvalidArgument("take_along_dim: output numel overflow".into())
            })?;
        }
    }
    let out_bytes = out_numel.checked_mul(x.dtype.byte_size()).ok_or_else(|| {
        FireError::OutOfBounds("take_along_dim: output byte size overflows usize".into())
    })?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_take_along_dim(cpu_pool(), x, indices, dim)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_take_along_dim(x, indices, dim)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(indices)?;
            cpu::scan_transform::run_take_along_dim(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(indices, &hi),
                dim,
            )
        }),
    }
}

/// Dispatches out-of-place `index_add(x, dim, index, source, alpha)`.
pub fn run_index_add(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
    alpha: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_add")?;
    ensure_same_device(x.device(), source.device(), "index_add")?;
    validate_index_source_args(&x, dim, &index, &source, "index_add")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_add(cpu_pool(), x, dim, index, source, alpha)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_non_f64(x.dtype) {
                let (out, cu, hit) = ctx.run_index_add(x, dim, index, source, alpha)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            let cpu_out = cpu::scan_transform::run_index_add(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
                alpha,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            cpu::scan_transform::run_index_add(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
                alpha,
            )
        }),
    }
}

/// Dispatches out-of-place `index_copy(x, dim, index, source)`.
pub fn run_index_copy(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    source: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_copy")?;
    ensure_same_device(x.device(), source.device(), "index_copy")?;
    validate_index_source_args(&x, dim, &index, &source, "index_copy")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_copy(cpu_pool(), x, dim, index, source)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_index_copy(x, dim, index, source)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            let hs = host_copy_buffer(source)?;
            cpu::scan_transform::run_index_copy(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                rebind_view(source, &hs),
            )
        }),
    }
}

/// Dispatches out-of-place `index_fill(x, dim, index, value)`.
pub fn run_index_fill(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
    value: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), index.device(), "index_fill")?;
    validate_index_dtype(index.dtype, "index_fill")?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "index_fill: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    validate_dim(x.shape, dim, "index_fill")?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::scan_transform::run_index_fill(cpu_pool(), x, dim, index, value)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            // Byte-generic `index_fill_bytes` handles all 11 dtypes including F64 natively.
            let (out, cu, hit) = ctx.run_index_fill(x, dim, index, value)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) => {
            let out =
                cuda::cuda_context_for_ordinal(ord)?.run_index_fill_cuda(x, dim, index, value)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(index)?;
            cpu::scan_transform::run_index_fill(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                rebind_view(index, &hi),
                value,
            )
        }),
    }
}

fn validate_scaled_mm_inputs(
    a: TensorView<'_>,
    b: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
) -> FireResult<usize> {
    ensure_same_device(a.device(), b.device(), "scaled_mm")?;
    if let Some(bv) = bias {
        ensure_same_device(a.device(), bv.device(), "scaled_mm")?;
    }
    if a.shape.rank() != 2 || b.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm requires 2D inputs, got {} and {}",
            a.shape, b.shape
        )));
    }
    let m = a.shape.dims()[0];
    let k_a = a.shape.dims()[1];
    let k_b = b.shape.dims()[0];
    let n = b.shape.dims()[1];
    if k_a != k_b {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm inner dimension mismatch: {} vs {}",
            a.shape, b.shape
        )));
    }
    if !matches!(a.dtype, DType::F8E4M3Fn | DType::F8E5M2)
        || !matches!(b.dtype, DType::F8E4M3Fn | DType::F8E5M2)
    {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
            a.dtype, b.dtype
        )));
    }
    if !matches!(out_dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm out_dtype must be F32, BF16, or F16, got {out_dtype}"
        )));
    }
    if let Some(bv) = bias {
        if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm bias must have shape [{n}], got {}",
                bv.shape
            )));
        }
        if !bv.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm bias must have a floating-point dtype, got {}",
                bv.dtype
            )));
        }
    }
    m.checked_mul(n)
        .and_then(|v| v.checked_mul(out_dtype.byte_size()))
        .ok_or_else(|| FireError::OutOfBounds("scaled_mm: output byte size overflows usize".into()))
}

fn validate_scale_view(scale: TensorView<'_>, label: &str) -> FireResult<()> {
    if scale.shape.checked_numel()? != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "scaled_mm: {label} must have 1 element, got shape {}",
            scale.shape
        )));
    }
    if !scale.dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "scaled_mm: {label} must have a floating-point dtype, got {}",
            scale.dtype
        )));
    }
    Ok(())
}

fn read_scale_view_f32(scale: TensorView<'_>, label: &str) -> FireResult<f32> {
    validate_scale_view(scale, label)?;
    match scale.buf {
        StorageBuffer::Cpu(b) => cpu::read_float_at(b.as_slice(), scale.dtype, scale.offset),
        _ => {
            let bytes = scale.buf.copy_to_host_bytes()?;
            cpu::read_float_at(&bytes, scale.dtype, scale.offset)
        }
    }
}

/// Dispatches 2D FP8 scaled GEMM `((a * scale_a) @ (b * scale_b)) + bias` natively across
/// CPU, CUDA, OpenCL iGPU (zero host fallback), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_mm(
    a: TensorView<'_>,
    b: TensorView<'_>,
    scale_a: f32,
    scale_b: f32,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    let out_bytes = validate_scaled_mm_inputs(a, b, bias, out_dtype)?;

    match a.device() {
        Device::Cpu => {
            let out = cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                a,
                b,
                scale_a,
                scale_b,
                bias,
                out_dtype,
                use_fast_accum,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let bias_is_native = bias.is_none_or(|bv| is_igpu_native_float_or_fp8(bv.dtype));
            if bias_is_native {
                let (out, cu, hit) =
                    ctx.run_scaled_mm(a, b, scale_a, scale_b, bias, out_dtype, use_fast_accum)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let cpu_out = cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                scale_a,
                scale_b,
                bias_view,
                out_dtype,
                use_fast_accum,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_scaled_mm(a, b, scale_a, scale_b, bias, out_dtype, use_fast_accum)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            cpu::fp8_gemm::run_scaled_mm(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                scale_a,
                scale_b,
                bias_view,
                out_dtype,
                use_fast_accum,
            )
        }),
    }
}

/// Dispatches 2D FP8 scaled GEMM with 1-element tensor scales `scale_a` and `scale_b`.
///
/// On `Device::Cuda(ord)` when both scales are 1-element `F32` views on the same
/// `Device::Cuda(ord)`, executes natively via `CudaContext::run_scaled_mm_device_scales` with
/// zero `DtoH` sync; otherwise reads the 1-element scales and delegates to [`run_scaled_mm`].
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_mm_device_scales(
    a: TensorView<'_>,
    b: TensorView<'_>,
    scale_a: TensorView<'_>,
    scale_b: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    let out_bytes = validate_scaled_mm_inputs(a, b, bias, out_dtype)?;
    validate_scale_view(scale_a, "scale_a")?;
    validate_scale_view(scale_b, "scale_b")?;

    if a.device() == Device::Meta {
        record_meta_op();
        return Ok(meta::alloc_zeroed(out_bytes));
    }

    if let Device::Cuda(ord) = a.device() {
        if scale_a.device() == Device::Cuda(ord)
            && scale_b.device() == Device::Cuda(ord)
            && scale_a.dtype == DType::F32
            && scale_b.dtype == DType::F32
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_scaled_mm_device_scales(
                a,
                b,
                scale_a,
                scale_b,
                bias,
                out_dtype,
                use_fast_accum,
            )?;
            record_cuda_op(ord);
            return Ok(StorageBuffer::Cuda(out));
        }
    }

    let sa = read_scale_view_f32(scale_a, "scale_a")?;
    let sb = read_scale_view_f32(scale_b, "scale_b")?;
    run_scaled_mm(a, b, sa, sb, bias, out_dtype, use_fast_accum)
}

/// Returns `(q_row_major [rows, cols], q_transposed_row_major [cols, rows], inv_scale [1] F32)`.
pub fn run_fp8_quantize_dual_cuda(
    x: TensorView<'_>,
    fp8_dtype: DType,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize_dual expects CUDA".into(),
        ));
    };
    let (q, qt, inv_scale) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_fp8_quantize_dual(x, fp8_dtype)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(q),
        StorageBuffer::Cuda(qt),
        StorageBuffer::Cuda(inv_scale),
    ))
}

/// Output tuple for [`run_fp8_quantize_pair_cuda`]:
/// `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
pub type Fp8QuantizePairOut = (
    StorageBuffer,
    Option<StorageBuffer>,
    StorageBuffer,
    StorageBuffer,
    Option<StorageBuffer>,
    StorageBuffer,
);

/// Quantizes `a` and `b` on the same CUDA device into `fp8_dtype` using 1 shared 8-byte zeroed
/// amax buffer and 1 `fire_cuda_fp8_amax_pair` launch.
/// Returns `(a_q, a_qt_opt, a_inv, b_q, b_qt_opt, b_inv)`.
pub fn run_fp8_quantize_pair_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    fp8_dtype: DType,
    need_a_t: bool,
    need_b_t: bool,
) -> FireResult<Fp8QuantizePairOut> {
    ensure_same_device(a.device(), b.device(), "fp8_quantize_pair")?;
    let Device::Cuda(ordinal) = a.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize_pair expects CUDA".into(),
        ));
    };
    let (a_q, a_qt, a_inv, b_q, b_qt, b_inv) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_fp8_quantize_pair(a, b, fp8_dtype, need_a_t, need_b_t)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(a_q),
        a_qt.map(StorageBuffer::Cuda),
        StorageBuffer::Cuda(a_inv),
        StorageBuffer::Cuda(b_q),
        b_qt.map(StorageBuffer::Cuda),
        StorageBuffer::Cuda(b_inv),
    ))
}
