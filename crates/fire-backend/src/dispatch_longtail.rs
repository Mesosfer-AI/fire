#![forbid(unsafe_code)]
//! Wave 13 top-level backend dispatchers for grouped GEMM / MoE (`grouped_mm`,
//! `scaled_grouped_mm`, `grouped_mm_backward`), Kronecker product (`kron`), `renorm` +
//! `renorm_backward`, `hardshrink` + `hardshrink_backward`, and `unfold1d_view_backward`
//! across `Device::Cpu`, native OpenCL 3.0 `Device::Igpu`, `Device::Cuda`, `Device::Rocm`,
//! and zero-byte `Device::Meta`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::longtail_ops as cpu_ops;
use crate::dispatch_surface::checked_out_bytes;
use crate::{
    cpu_pool, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, record_rocm_op,
    require_igpu, rocm, StorageBuffer, TensorView,
};

#[inline]
fn is_igpu_longtail_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

#[inline]
fn is_igpu_longtail_float_or_fp8(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2
    )
}

#[inline]
fn is_igpu_longtail_kron_dtype(dtype: DType, supports_fp64: bool) -> bool {
    supports_fp64 || !matches!(dtype, DType::F64 | DType::Complex128)
}

#[inline]
fn is_igpu_longtail_unfold_dtype(dtype: DType, supports_fp64: bool) -> bool {
    is_igpu_longtail_float_or_fp8(dtype)
        || dtype == DType::Complex64
        || (supports_fp64 && matches!(dtype, DType::F64 | DType::Complex128))
}

#[inline]
fn validate_grad_matches_input(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    if grad_out.strides.as_slice().len() != grad_out.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out stride rank {} does not match shape rank {}",
            grad_out.strides.as_slice().len(),
            grad_out.shape.rank()
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match x shape {}",
            grad_out.shape, x.shape
        )));
    }
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: grad_out dtype {} does not match x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    Ok(())
}

// ============================================================================
// 1. Grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`)
// ============================================================================

/// Dispatches grouped GEMM (`Batched3d3d`, `Ragged2d3d`, `Ragged3d2d`, `Ragged2d2d`) across
/// `Device::Cpu`, `Device::Igpu`, `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_grouped_mm(
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(Shape, StorageBuffer)> {
    let op = "grouped_mm";
    let dev = mat_a.device();
    ensure_same_device(dev, mat_b.device(), op)?;
    if let Some(ov) = offs {
        ensure_same_device(dev, ov.device(), op)?;
    }
    if let Some(bv) = bias {
        ensure_same_device(dev, bv.device(), op)?;
    }
    let (_mode, out_shape, resolved_out_dtype) =
        cpu_ops::validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), bias.as_ref(), out_dtype)?;

    match dev {
        Device::Cpu => {
            let (shape, out) =
                cpu_ops::run_grouped_mm(cpu_pool(), mat_a, mat_b, offs, bias, out_dtype)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = is_igpu_longtail_float(mat_a.dtype)
                && is_igpu_longtail_float(mat_b.dtype)
                && is_igpu_longtail_float(resolved_out_dtype)
                && bias.is_none_or(|bv| is_igpu_longtail_float(bv.dtype));
            if native {
                let (shape, out, cu, hit) =
                    ctx.run_grouped_mm(mat_a, mat_b, offs, bias, out_dtype)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(mat_a)?;
            let hb = host_copy_buffer(mat_b)?;
            let ho = offs.map(host_copy_buffer).transpose()?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let offs_view = match (offs, ho.as_ref()) {
                (Some(ov), Some(buf)) => Some(rebind_view(ov, buf)),
                _ => None,
            };
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu_ops::run_grouped_mm(
                cpu_pool(),
                rebind_view(mat_a, &ha),
                rebind_view(mat_b, &hb),
                offs_view,
                bias_view,
                out_dtype,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_grouped_mm(mat_a, mat_b, offs, bias, out_dtype)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_grouped_mm(mat_a, mat_b, offs, bias, out_dtype)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(out)))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, resolved_out_dtype, op)?;
            record_meta_op();
            Ok((out_shape, meta::alloc_zeroed(out_bytes)))
        }
    }
}

/// Dispatches scaled grouped GEMM (float/FP8 inputs with scalar, per-group, per-row, or per-col
/// scales) across `Device::Cpu`, `Device::Igpu`, `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_grouped_mm(
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    scale_a: TensorView<'_>,
    scale_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(Shape, StorageBuffer)> {
    let op = "scaled_grouped_mm";
    let dev = mat_a.device();
    ensure_same_device(dev, mat_b.device(), op)?;
    ensure_same_device(dev, scale_a.device(), op)?;
    ensure_same_device(dev, scale_b.device(), op)?;
    if let Some(ov) = offs {
        ensure_same_device(dev, ov.device(), op)?;
    }
    if let Some(bv) = bias {
        ensure_same_device(dev, bv.device(), op)?;
    }
    let (_mode, out_shape, resolved_out_dtype) = cpu_ops::validate_scaled_grouped_mm(
        &mat_a,
        &mat_b,
        &scale_a,
        &scale_b,
        offs.as_ref(),
        bias.as_ref(),
        out_dtype,
    )?;

    match dev {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_scaled_grouped_mm(
                cpu_pool(),
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                offs,
                bias,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = is_igpu_longtail_float_or_fp8(mat_a.dtype)
                && is_igpu_longtail_float_or_fp8(mat_b.dtype)
                && is_igpu_longtail_float_or_fp8(scale_a.dtype)
                && is_igpu_longtail_float_or_fp8(scale_b.dtype)
                && is_igpu_longtail_float(resolved_out_dtype)
                && bias.is_none_or(|bv| is_igpu_longtail_float(bv.dtype));
            if native {
                let (shape, out, cu, hit) = ctx
                    .run_scaled_grouped_mm(mat_a, mat_b, scale_a, scale_b, offs, bias, out_dtype)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(mat_a)?;
            let hb = host_copy_buffer(mat_b)?;
            let hsa = host_copy_buffer(scale_a)?;
            let hsb = host_copy_buffer(scale_b)?;
            let ho = offs.map(host_copy_buffer).transpose()?;
            let hbias = bias.map(host_copy_buffer).transpose()?;
            let offs_view = match (offs, ho.as_ref()) {
                (Some(ov), Some(buf)) => Some(rebind_view(ov, buf)),
                _ => None,
            };
            let bias_view = match (bias, hbias.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu_ops::run_scaled_grouped_mm(
                cpu_pool(),
                rebind_view(mat_a, &ha),
                rebind_view(mat_b, &hb),
                rebind_view(scale_a, &hsa),
                rebind_view(scale_b, &hsb),
                offs_view,
                bias_view,
                out_dtype,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) =
                ctx.run_scaled_grouped_mm(mat_a, mat_b, scale_a, scale_b, offs, bias, out_dtype)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let (shape, out) =
                ctx.run_scaled_grouped_mm(mat_a, mat_b, scale_a, scale_b, offs, bias, out_dtype)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(out)))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, resolved_out_dtype, op)?;
            record_meta_op();
            Ok((out_shape, meta::alloc_zeroed(out_bytes)))
        }
    }
}

/// Dispatches grouped GEMM backward `(dA, dB, dbias)` across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_grouped_mm_backward(
    grad_out: TensorView<'_>,
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    need_da: bool,
    need_db: bool,
    need_dbias: bool,
) -> FireResult<(
    Option<StorageBuffer>,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
)> {
    let op = "grouped_mm_backward";
    let dev = grad_out.device();
    ensure_same_device(dev, mat_a.device(), op)?;
    ensure_same_device(dev, mat_b.device(), op)?;
    if let Some(ov) = offs {
        ensure_same_device(dev, ov.device(), op)?;
    }
    if grad_out.strides.as_slice().len() != grad_out.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out stride rank {} does not match shape rank {}",
            grad_out.strides.as_slice().len(),
            grad_out.shape.rank()
        )));
    }
    let (mode, expected_out_shape, _) =
        cpu_ops::validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), None, Some(grad_out.dtype))?;
    if grad_out.shape != &expected_out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match expected forward output shape {expected_out_shape}",
            grad_out.shape
        )));
    }

    match dev {
        Device::Cpu => {
            let (da, db, dbias) = cpu_ops::run_grouped_mm_backward(
                cpu_pool(),
                grad_out,
                mat_a,
                mat_b,
                offs,
                need_da,
                need_db,
                need_dbias,
            )?;
            record_cpu_op();
            Ok((
                da.map(StorageBuffer::Cpu),
                db.map(StorageBuffer::Cpu),
                dbias.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let native = is_igpu_longtail_float(grad_out.dtype)
                && is_igpu_longtail_float(mat_a.dtype)
                && is_igpu_longtail_float(mat_b.dtype);
            if native {
                let (da, db, dbias, cu, hit) = ctx.run_grouped_mm_backward(
                    grad_out, mat_a, mat_b, offs, need_da, need_db, need_dbias,
                )?;
                record_igpu_op(cu, hit);
                return Ok((
                    da.map(StorageBuffer::Igpu),
                    db.map(StorageBuffer::Igpu),
                    dbias.map(StorageBuffer::Igpu),
                ));
            }
            let hg = host_copy_buffer(grad_out)?;
            let ha = host_copy_buffer(mat_a)?;
            let hb = host_copy_buffer(mat_b)?;
            let ho = offs.map(host_copy_buffer).transpose()?;
            let offs_view = match (offs, ho.as_ref()) {
                (Some(ov), Some(buf)) => Some(rebind_view(ov, buf)),
                _ => None,
            };
            let (da, db, dbias) = cpu_ops::run_grouped_mm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(mat_a, &ha),
                rebind_view(mat_b, &hb),
                offs_view,
                need_da,
                need_db,
                need_dbias,
            )?;
            let da_gpu = da
                .as_ref()
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            let db_gpu = db
                .as_ref()
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            let dbias_gpu = dbias
                .as_ref()
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            record_fallback_op();
            Ok((da_gpu, db_gpu, dbias_gpu))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (da, db, dbias) = ctx.run_grouped_mm_backward(
                grad_out, mat_a, mat_b, offs, need_da, need_db, need_dbias,
            )?;
            record_cuda_op(ord);
            Ok((
                da.map(StorageBuffer::Cuda),
                db.map(StorageBuffer::Cuda),
                dbias.map(StorageBuffer::Cuda),
            ))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let (da, db, dbias) = ctx.run_grouped_mm_backward(
                grad_out, mat_a, mat_b, offs, need_da, need_db, need_dbias,
            )?;
            record_rocm_op(ord);
            Ok((
                da.map(StorageBuffer::Rocm),
                db.map(StorageBuffer::Rocm),
                dbias.map(StorageBuffer::Rocm),
            ))
        }
        Device::Meta => {
            let da = if need_da {
                let bytes = checked_out_bytes(mat_a.shape.checked_numel()?, mat_a.dtype, op)?;
                Some(meta::alloc_zeroed(bytes))
            } else {
                None
            };
            let db = if need_db {
                let bytes = checked_out_bytes(mat_b.shape.checked_numel()?, mat_b.dtype, op)?;
                Some(meta::alloc_zeroed(bytes))
            } else {
                None
            };
            let dbias = if need_dbias {
                let dbias_shape = cpu_ops::grouped_mm_dbias_shape(mode)?;
                let bytes = checked_out_bytes(dbias_shape.checked_numel()?, grad_out.dtype, op)?;
                Some(meta::alloc_zeroed(bytes))
            } else {
                None
            };
            record_meta_op();
            Ok((da, db, dbias))
        }
    }
}

// ============================================================================
// 2. Kronecker Product (`kron`)
// ============================================================================

/// Dispatches N-D Kronecker product `kron(a, b)` across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_kron(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    let op = "kron";
    let dev = a.device();
    ensure_same_device(dev, b.device(), op)?;
    let out_shape = cpu_ops::validate_kron(&a, &b, out_dtype)?;

    match dev {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_kron(cpu_pool(), a, b, out_dtype)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let fp64 = ctx.supports_fp64();
            let native = is_igpu_longtail_kron_dtype(a.dtype, fp64)
                && is_igpu_longtail_kron_dtype(b.dtype, fp64)
                && is_igpu_longtail_kron_dtype(out_dtype, fp64);
            if native {
                let (shape, out, cu, hit) = ctx.run_kron(a, b, out_dtype)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu_ops::run_kron(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_dtype,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok((shape, gpu))
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_kron(a, b, out_dtype)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_kron(a, b, out_dtype)?;
            record_rocm_op(ord);
            Ok((shape, StorageBuffer::Rocm(out)))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(out_shape.checked_numel()?, out_dtype, op)?;
            record_meta_op();
            Ok((out_shape, meta::alloc_zeroed(out_bytes)))
        }
    }
}

// ============================================================================
// 3. `renorm` & `renorm_backward`
// ============================================================================

/// Dispatches `renorm(x, p, dim, maxnorm)` across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_renorm(
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<StorageBuffer> {
    let op = "renorm";
    cpu_ops::validate_renorm(&x, p, dim, maxnorm)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_renorm(cpu_pool(), x, p, dim, maxnorm)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_longtail_float_or_fp8(x.dtype) {
                let (out, cu, hit) = ctx.run_renorm(x, p, dim, maxnorm)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_renorm(cpu_pool(), rebind_view(x, &hx), p, dim, maxnorm)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_renorm(x, p, dim, maxnorm)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let out = ctx.run_renorm(x, p, dim, maxnorm)?;
            record_rocm_op(ord);
            Ok(StorageBuffer::Rocm(out))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

/// Dispatches analytical `renorm_backward(grad_out, x, p, dim, maxnorm)` across `Device::Cpu`,
/// `Device::Igpu`, `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_renorm_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<StorageBuffer> {
    let op = "renorm_backward";
    let dev = x.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    cpu_ops::validate_renorm(&x, p, dim, maxnorm)?;
    validate_grad_matches_input(&grad_out, &x, op)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_renorm_backward(cpu_pool(), grad_out, x, p, dim, maxnorm)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_longtail_float_or_fp8(x.dtype) {
                let (out, cu, hit) = ctx.run_renorm_backward(grad_out, x, p, dim, maxnorm)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_renorm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                p,
                dim,
                maxnorm,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_renorm_backward(grad_out, x, p, dim, maxnorm)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let out = ctx.run_renorm_backward(grad_out, x, p, dim, maxnorm)?;
            record_rocm_op(ord);
            Ok(StorageBuffer::Rocm(out))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 4. `hardshrink` & `hardshrink_backward`
// ============================================================================

/// Dispatches `hardshrink(x, lambd)` across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_hardshrink(x: TensorView<'_>, lambd: f64) -> FireResult<StorageBuffer> {
    let op = "hardshrink";
    cpu_ops::validate_hardshrink(&x, lambd)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_hardshrink(cpu_pool(), x, lambd)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_longtail_float_or_fp8(x.dtype) || x.dtype == DType::F64 {
                let (out, cu, hit) = ctx.run_hardshrink(x, lambd)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_hardshrink(cpu_pool(), rebind_view(x, &hx), lambd)?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_hardshrink(x, lambd)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let out = ctx.run_hardshrink(x, lambd)?;
            record_rocm_op(ord);
            Ok(StorageBuffer::Rocm(out))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

/// Dispatches `hardshrink_backward(grad_out, x, lambd)` across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_hardshrink_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    lambd: f64,
) -> FireResult<StorageBuffer> {
    let op = "hardshrink_backward";
    let dev = x.device();
    ensure_same_device(dev, grad_out.device(), op)?;
    cpu_ops::validate_hardshrink(&x, lambd)?;
    validate_grad_matches_input(&grad_out, &x, op)?;

    match dev {
        Device::Cpu => {
            let out = cpu_ops::run_hardshrink_backward(cpu_pool(), grad_out, x, lambd)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_longtail_float_or_fp8(x.dtype) || x.dtype == DType::F64 {
                let (out, cu, hit) = ctx.run_hardshrink_backward(grad_out, x, lambd)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_hardshrink_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                lambd,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_hardshrink_backward(grad_out, x, lambd)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let out = ctx.run_hardshrink_backward(grad_out, x, lambd)?;
            record_rocm_op(ord);
            Ok(StorageBuffer::Rocm(out))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(x.shape.checked_numel()?, x.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

// ============================================================================
// 5. `unfold1d_view_backward`
// ============================================================================

/// Dispatches 1D view `unfold` scatter-add backward across `Device::Cpu`, `Device::Igpu`,
/// `Device::Cuda`, `Device::Rocm`, and `Device::Meta`.
pub fn run_unfold1d_view_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<StorageBuffer> {
    let op = "unfold1d_view_backward";
    let _ = cpu_ops::validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;

    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_unfold1d_view_backward(
                cpu_pool(),
                grad_out,
                in_shape,
                dim,
                size,
                step,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_longtail_unfold_dtype(grad_out.dtype, ctx.supports_fp64()) {
                let (out, cu, hit) =
                    ctx.run_unfold1d_view_backward(grad_out, in_shape, dim, size, step)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_unfold1d_view_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                dim,
                size,
                step,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_unfold1d_view_backward(grad_out, in_shape, dim, size, step)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        Device::Rocm(ord) => {
            let ctx = rocm::rocm_context_for_ordinal(ord)?;
            let out = ctx.run_unfold1d_view_backward(grad_out, in_shape, dim, size, step)?;
            record_rocm_op(ord);
            Ok(StorageBuffer::Rocm(out))
        }
        Device::Meta => {
            let out_bytes = checked_out_bytes(in_shape.checked_numel()?, grad_out.dtype, op)?;
            record_meta_op();
            Ok(meta::alloc_zeroed(out_bytes))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::Strides;

    fn meta_view<'a>(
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
    fn meta_dispatch_dry_run_for_all_longtail_ops() {
        let sa = Shape::new(&[4, 3]);
        let sb = Shape::new(&[2, 3, 5]);
        let soffs = Shape::new(&[2]);
        let sbias = Shape::new(&[2, 5]);
        let ssa = Shape::new(&[4]);
        let ssb = Shape::new(&[2, 5]);
        let sout = Shape::new(&[4, 5]);

        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let stoffs = Strides::contiguous(&soffs);
        let stbias = Strides::contiguous(&sbias);
        let stsa = Strides::contiguous(&ssa);
        let stsb = Strides::contiguous(&ssb);
        let stout = Strides::contiguous(&sout);

        let ba = StorageBuffer::alloc_zeroed(Device::Meta, sa.numel() * 4).expect("meta a");
        let bb = StorageBuffer::alloc_zeroed(Device::Meta, sb.numel() * 4).expect("meta b");
        let bo = StorageBuffer::alloc_zeroed(Device::Meta, soffs.numel() * 4).expect("meta o");
        let bbi = StorageBuffer::alloc_zeroed(Device::Meta, sbias.numel() * 4).expect("meta bias");
        let bsa = StorageBuffer::alloc_zeroed(Device::Meta, ssa.numel() * 4).expect("meta sa");
        let bsb = StorageBuffer::alloc_zeroed(Device::Meta, ssb.numel() * 4).expect("meta sb");
        let bg = StorageBuffer::alloc_zeroed(Device::Meta, sout.numel() * 4).expect("meta g");

        let (gmm_shape, gmm_buf) = run_grouped_mm(
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&bb, &sb, &stb, DType::F32),
            Some(meta_view(&bo, &soffs, &stoffs, DType::I32)),
            Some(meta_view(&bbi, &sbias, &stbias, DType::F32)),
            None,
        )
        .expect("meta grouped_mm");
        assert_eq!(gmm_shape.dims(), &[4, 5]);
        assert_eq!(gmm_buf.device(), Device::Meta);
        assert_eq!(gmm_buf.byte_len(), 4 * 5 * 4);

        let (sgmm_shape, sgmm_buf) = run_scaled_grouped_mm(
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&bb, &sb, &stb, DType::F32),
            meta_view(&bsa, &ssa, &stsa, DType::F32),
            meta_view(&bsb, &ssb, &stsb, DType::F32),
            Some(meta_view(&bo, &soffs, &stoffs, DType::I32)),
            Some(meta_view(&bbi, &sbias, &stbias, DType::F32)),
            Some(DType::F32),
        )
        .expect("meta scaled_grouped_mm");
        assert_eq!(sgmm_shape.dims(), &[4, 5]);
        assert_eq!(sgmm_buf.byte_len(), 4 * 5 * 4);

        let (da, db, dbias) = run_grouped_mm_backward(
            meta_view(&bg, &sout, &stout, DType::F32),
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&bb, &sb, &stb, DType::F32),
            Some(meta_view(&bo, &soffs, &stoffs, DType::I32)),
            true,
            true,
            true,
        )
        .expect("meta grouped_mm_bwd");
        assert_eq!(da.expect("da").byte_len(), sa.numel() * 4);
        assert_eq!(db.expect("db").byte_len(), sb.numel() * 4);
        assert_eq!(dbias.expect("dbias").byte_len(), 2 * 5 * 4);

        let (ks, kb) = run_kron(
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&bo, &soffs, &stoffs, DType::I32),
            DType::F32,
        )
        .expect("meta kron");
        assert_eq!(ks.dims(), &[4, 6]);
        assert_eq!(kb.byte_len(), 24 * 4);

        let rb = run_renorm(meta_view(&ba, &sa, &sta, DType::F32), 2.0, 0, 1.0).expect("renorm");
        assert_eq!(rb.byte_len(), sa.numel() * 4);
        let rbb = run_renorm_backward(
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&ba, &sa, &sta, DType::F32),
            2.0,
            0,
            1.0,
        )
        .expect("renorm_bwd");
        assert_eq!(rbb.byte_len(), sa.numel() * 4);

        let hb = run_hardshrink(meta_view(&ba, &sa, &sta, DType::F32), 0.5).expect("hardshrink");
        assert_eq!(hb.byte_len(), sa.numel() * 4);
        let hbb = run_hardshrink_backward(
            meta_view(&ba, &sa, &sta, DType::F32),
            meta_view(&ba, &sa, &sta, DType::F32),
            0.5,
        )
        .expect("hardshrink_bwd");
        assert_eq!(hbb.byte_len(), sa.numel() * 4);

        let in_shape = Shape::new(&[5]);
        let ug_shape = Shape::new(&[3, 3]);
        let st_ug = Strides::contiguous(&ug_shape);
        let bug = StorageBuffer::alloc_zeroed(Device::Meta, ug_shape.numel() * 4).expect("ug");
        let ubb = run_unfold1d_view_backward(
            meta_view(&bug, &ug_shape, &st_ug, DType::F32),
            &in_shape,
            0,
            3,
            1,
        )
        .expect("unfold_bwd");
        assert_eq!(ubb.byte_len(), in_shape.numel() * 4);
    }
}
