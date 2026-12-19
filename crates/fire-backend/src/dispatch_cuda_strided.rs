#![forbid(unsafe_code)]
//! Direct CUDA strided, comparison, logical, predicate, masking, RoPE, and arange root dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::{
    cuda, dispatch_cuda_rocm, ensure_same_device, record_cuda_op, StorageBuffer, TensorView,
};
/// Fills a strided view in-place on `Device::Cuda(_)` across all 17 dtypes with zero host fallback.
pub fn run_fill_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    val: f64,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.run_fill_strided(d, shape, strides, offset, dtype, val)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Fills a strided view in-place on `Device::Cuda(_)` with a raw byte pattern (`elem_bytes` in
/// `1, 2, 4, 8, 16`) with zero host fallback.
pub fn run_fill_pattern_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    pat: [u8; 16],
    elem_bytes: usize,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_fill_strided(d, shape, strides, offset, elem_bytes, pat)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_pattern_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Copies dense contiguous bytes from `src` into a strided destination view on `Device::Cuda(_)`
/// across all 17 dtypes with zero host fallback.
pub fn run_copy_into_strided_cuda(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &Strides,
    dst_offset: usize,
    dtype: DType,
    src: &StorageBuffer,
) -> FireResult<()> {
    ensure_same_device(dst.device(), src.device(), "run_copy_into_strided_cuda")?;
    match (dst, src) {
        (StorageBuffer::Cuda(d), StorageBuffer::Cuda(s)) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_copy_into_strided(
                d,
                dst_shape,
                dst_strides,
                dst_offset,
                dtype.byte_size(),
                s,
                0,
            )?;
            record_cuda_op(ord);
            Ok(())
        }
        (d, s) => Err(FireError::DeviceMismatch(format!(
            "run_copy_into_strided_cuda requires Cuda buffers, got {} and {}",
            d.device(),
            s.device()
        ))),
    }
}

/// Updates a contiguous CUDA range with scalar-weight lerp against a separate source.
pub fn run_lerp_scalar_inplace_cuda(
    dst: &mut StorageBuffer,
    dst_offset: usize,
    end: TensorView<'_>,
    weight: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), end.device(), "run_lerp_scalar_inplace_cuda")?;
    let StorageBuffer::Cuda(dst) = dst else {
        return Err(FireError::DeviceMismatch(
            "run_lerp_scalar_inplace_cuda requires CUDA buffers".into(),
        ));
    };
    let ordinal = dst.ordinal();
    cuda::cuda_context_for_ordinal(ordinal)?
        .launch_lerp_scalar_inplace(dst, dst_offset, end, weight)?;
    record_cuda_op(ordinal);
    Ok(())
}

/// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
#[allow(clippy::too_many_arguments)]
pub fn run_axpy_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    rhs: TensorView<'_>,
    alpha: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), rhs.device(), "run_axpy_strided_cuda")?;
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_axpy_strided(d, shape, strides, offset, dtype, rhs, alpha)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_axpy_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Runs half-split Rotary Positional Embedding (RoPE) forward on 4D `[B, H, T, D]` tensors
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_apply_rope_cuda(
    x: TensorView<'_>,
    theta: f32,
    offset: usize,
) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_apply_rope(x, theta, offset)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_apply_rope_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs half-split Rotary Positional Embedding (RoPE) backward on 4D `[B, H, T, D]` tensors
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_apply_rope_backward_cuda(
    grad_out: TensorView<'_>,
    theta: f32,
    offset: usize,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_apply_rope_backward(grad_out, theta, offset)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_apply_rope_backward_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs broadcast elementwise `pow(a, b)` (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)`
/// with zero host fallback.
pub fn run_pow_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_pow_cuda")?;
    match a.device() {
        Device::Cuda(ord) => dispatch_cuda_rocm::run_cuda_pow(ord, a, b, out_shape),
        other => Err(FireError::DeviceMismatch(format!(
            "run_pow_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs broadcast elementwise comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex dtypes)
/// natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_compare_cuda")?;
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_broadcast_p2(a, b, out_shape, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided scalar `f64` comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex dtypes)
/// natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_scalar_cuda(
    a: TensorView<'_>,
    val: f64,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_scalar_f64_p2(a, val, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_scalar_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs strided exact `i64` scalar comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex
/// dtypes) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_scalar_i64_cuda(
    a: TensorView<'_>,
    val: i64,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_scalar_i64_p2(a, val, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_scalar_i64_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs strided `logical_not` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_logical_not_cuda(x: TensorView<'_>) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_logical_not_p2(x)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_logical_not_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs broadcast `logical_and` (`0`), `logical_or` (`1`), or `logical_xor` (`2`) (`rank <= 8`,
/// all 17 dtypes including mixed dtypes) natively on `Device::Cuda(_)`.
pub fn run_logical_binary_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    op_code: u32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_logical_binary_cuda")?;
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_logical_binary_p2(a, b, out_shape, op_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_logical_binary_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided `isnan` (`0`) / `isinf` (`1`) (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_float_pred_cuda(x: TensorView<'_>, pred_code: u32) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_float_pred_p2(x, pred_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_float_pred_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs 3-way broadcast `where(cond, x, y)` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_where_cuda(
    cond: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(cond.device(), x.device(), "run_where_cuda")?;
    ensure_same_device(x.device(), y.device(), "run_where_cuda")?;
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_where_broadcast_p2(cond, x, y, out_shape)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_where_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided in-place `masked_fill_(mask, pattern)` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
#[allow(clippy::too_many_arguments)]
pub fn run_masked_fill_strided_cuda(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &Strides,
    dst_offset: usize,
    dtype: DType,
    mask: TensorView<'_>,
    pattern: [u8; 16],
) -> FireResult<()> {
    ensure_same_device(dst.device(), mask.device(), "run_masked_fill_strided_cuda")?;
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_masked_fill_strided_p2(
                d,
                dst_shape,
                dst_strides,
                dst_offset,
                dtype.byte_size(),
                mask,
                pattern,
            )?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_masked_fill_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Generates a 1D `arange` float sequence directly on `Device::Cuda(_)` with zero host upload.
pub fn run_arange_f64_cuda(
    device: Device,
    n: usize,
    start: f64,
    step: f64,
    dtype: DType,
) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_arange_p2(n, start, step, 0, 0, false, dtype)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_arange_f64_cuda requires Cuda device, got {other}"
        ))),
    }
}

/// Generates a 1D `arange_i64` integer sequence directly on `Device::Cuda(_)` with zero host upload.
pub fn run_arange_i64_cuda(
    device: Device,
    n: usize,
    start: i64,
    step: i64,
    dtype: DType,
) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_arange_p2(n, 0.0, 0.0, start, step, true, dtype)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_arange_i64_cuda requires Cuda device, got {other}"
        ))),
    }
}
