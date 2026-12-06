//! CPU kernels and shared shape/contract validators for Wave 9 4D/5D `affine_grid`,
//! `grid_sample` (forward + `grad_input` + `grad_grid`), 1D/3D pooling (`max_pool1d/3d`,
//! `avg_pool1d/3d`, `adaptive_avg/max_pool1d/3d`), and `max_unpool2d`.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::spatial_ext::checked_bytes;
use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_adv_vision::{
    GridSampleMode, GridSamplePaddingMode, MaxUnpool2dParams, Pool1dParams, Pool3dParams,
};
use crate::TensorView;

// ============================================================================
// Shared Internal Helpers
// ============================================================================

#[inline]
fn checked_mul_all(dims: &[usize], ctx: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: element count overflow")))
    })
}

fn read_i64_at(bytes: &[u8], elem_idx: usize) -> FireResult<i64> {
    let start = elem_idx.checked_mul(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(8).ok_or_else(|| {
        FireError::OutOfBounds(format!("i64 index {elem_idx} overflows byte end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "i64 element index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        )));
    }
    Ok(i64::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
        bytes[start + 4],
        bytes[start + 5],
        bytes[start + 6],
        bytes[start + 7],
    ]))
}

fn materialize_f64(view: TensorView<'_>) -> FireResult<Vec<f64>> {
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if view.is_contiguous() {
        let base = view.offset;
        for i in 0..numel {
            let idx = base
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds("Element index overflow".into()))?;
            out.push(read_f64_at(bytes, view.dtype, idx)?);
        }
    } else {
        for flat in 0..numel {
            let idx = view.strides.offset_for_flat(view.shape, view.offset, flat);
            out.push(read_f64_at(bytes, view.dtype, idx)?);
        }
    }
    Ok(out)
}

fn materialize_i64_indices(view: TensorView<'_>, op_name: &str) -> FireResult<Vec<i64>> {
    if !matches!(view.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name} indices must be I32 or I64, got {}",
            view.dtype
        )));
    }
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.checked_numel()?;
    let mut out = Vec::with_capacity(numel);
    if view.is_contiguous() {
        let base = view.offset;
        for i in 0..numel {
            let idx = base
                .checked_add(i)
                .ok_or_else(|| FireError::OutOfBounds("Index offset overflow".into()))?;
            let val = match view.dtype {
                DType::I32 => i64::from(read_i32_at(bytes, idx)?),
                DType::I64 => read_i64_at(bytes, idx)?,
                _ => {
                    return Err(FireError::DTypeMismatch(format!(
                        "{op_name} indices must be I32 or I64, got {}",
                        view.dtype
                    )))
                }
            };
            out.push(val);
        }
    } else {
        for flat in 0..numel {
            let idx = view.strides.offset_for_flat(view.shape, view.offset, flat);
            let val = match view.dtype {
                DType::I32 => i64::from(read_i32_at(bytes, idx)?),
                DType::I64 => read_i64_at(bytes, idx)?,
                _ => {
                    return Err(FireError::DTypeMismatch(format!(
                        "{op_name} indices must be I32 or I64, got {}",
                        view.dtype
                    )))
                }
            };
            out.push(val);
        }
    }
    Ok(out)
}

fn f64_slice_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let total_bytes = checked_bytes(vals.len(), dtype.byte_size(), "cpu output buffer")?;
    let mut out = pool.alloc_zeroed(total_bytes)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if dtype == DType::F32 && is_aligned_4(&out) {
        for (dst, &v) in out.as_f32_mut_slice().iter_mut().zip(vals) {
            *dst = v as f32;
        }
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    for (i, &v) in vals.iter().enumerate() {
        write_f64_at(dst, dtype, i, v)?;
    }
    Ok(out)
}

fn i32_slice_to_cpu_buf(pool: &Arc<CpuSlabPool>, vals: &[i32]) -> FireResult<PooledCpuBuffer> {
    let total_bytes = checked_bytes(vals.len(), 4, "cpu i32 output buffer")?;
    let mut out = pool.alloc_zeroed(total_bytes)?;
    if vals.is_empty() {
        return Ok(out);
    }
    if is_aligned_4(&out) {
        out.as_i32_mut_slice().copy_from_slice(vals);
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    for (i, &v) in vals.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

#[inline]
fn adaptive_start(out_idx: usize, out_size: usize, in_size: usize) -> usize {
    (out_idx * in_size) / out_size
}

#[inline]
fn adaptive_end(out_idx: usize, out_size: usize, in_size: usize) -> usize {
    ((out_idx + 1) * in_size).div_ceil(out_size)
}

fn pool_output_dim(
    in_size: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    ceil_mode: bool,
    op_name: &str,
) -> FireResult<usize> {
    if kernel_size == 0 || stride == 0 || dilation == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: kernel_size ({kernel_size}), stride ({stride}), and dilation ({dilation}) must all be > 0"
        )));
    }
    if padding > kernel_size / 2 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: padding ({padding}) must be <= kernel_size / 2 ({})",
            kernel_size / 2
        )));
    }
    let eff_k = dilation
        .checked_mul(kernel_size - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name}: effective kernel size overflow"))
        })?;
    let num = (in_size as i128) + 2 * (padding as i128) - (eff_k as i128)
        + if ceil_mode { (stride - 1) as i128 } else { 0 };
    let mut out = num.div_euclid(stride as i128) + 1;
    if ceil_mode && (out - 1) * (stride as i128) >= (in_size as i128) + (padding as i128) {
        out -= 1;
    }
    if out < 1 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: calculated output size ({out}) is too small for input size {in_size}"
        )));
    }
    usize::try_from(out)
        .map_err(|_| FireError::InvalidArgument(format!("{op_name}: output size overflow")))
}

// ============================================================================
// 1. Validators (Shared Across CPU, iGPU, and Meta)
// ============================================================================

/// Validates `affine_grid` inputs and returns the output grid shape (`[N, H, W, 2]` or `[N, D, H, W, 3]`).
pub(crate) fn validate_affine_grid(theta: &TensorView<'_>, size: &[usize]) -> FireResult<Shape> {
    ensure_float_dtype(theta.dtype, "affine_grid")?;
    if size.len() != 4 && size.len() != 5 {
        return Err(FireError::InvalidArgument(format!(
            "affine_grid only supports 4D or 5D sizes, got len {}",
            size.len()
        )));
    }
    if size.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "affine_grid expects non-zero positive output size, got {size:?}"
        )));
    }
    let n = size[0];
    if size.len() == 4 {
        if theta.shape.dims() != [n, 2, 3] {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid (4D) expects theta shape [{n}, 2, 3], got {}",
                theta.shape
            )));
        }
        let out_dims = [n, size[2], size[3], 2];
        let _ = checked_mul_all(&out_dims, "affine_grid 4D output")?;
        Ok(Shape::new(&out_dims))
    } else {
        if theta.shape.dims() != [n, 3, 4] {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid (5D) expects theta shape [{n}, 3, 4], got {}",
                theta.shape
            )));
        }
        let out_dims = [n, size[2], size[3], size[4], 3];
        let _ = checked_mul_all(&out_dims, "affine_grid 5D output")?;
        Ok(Shape::new(&out_dims))
    }
}

/// Validates `affine_grid_backward` inputs and returns the output `grad_theta` shape (`[N, 2, 3]` or `[N, 3, 4]`).
pub(crate) fn validate_affine_grid_backward(
    grad_grid: &TensorView<'_>,
    size: &[usize],
) -> FireResult<Shape> {
    ensure_float_dtype(grad_grid.dtype, "affine_grid_backward")?;
    if size.len() != 4 && size.len() != 5 {
        return Err(FireError::InvalidArgument(format!(
            "affine_grid_backward only supports 4D or 5D sizes, got len {}",
            size.len()
        )));
    }
    if size.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "affine_grid_backward expects non-zero positive output size, got {size:?}"
        )));
    }
    let n = size[0];
    if size.len() == 4 {
        let expected_gg = [n, size[2], size[3], 2];
        if grad_grid.shape.dims() != expected_gg {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid_backward (4D) expects grad_grid shape {expected_gg:?}, got {}",
                grad_grid.shape
            )));
        }
        let out_dims = [n, 2, 3];
        let _ = checked_mul_all(&out_dims, "affine_grid_backward 4D")?;
        Ok(Shape::new(&out_dims))
    } else {
        let expected_gg = [n, size[2], size[3], size[4], 3];
        if grad_grid.shape.dims() != expected_gg {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid_backward (5D) expects grad_grid shape {expected_gg:?}, got {}",
                grad_grid.shape
            )));
        }
        let out_dims = [n, 3, 4];
        let _ = checked_mul_all(&out_dims, "affine_grid_backward 5D")?;
        Ok(Shape::new(&out_dims))
    }
}

/// Validates 4D/5D `grid_sample` inputs and returns the output shape.
pub(crate) fn validate_grid_sample(
    input: &TensorView<'_>,
    grid: &TensorView<'_>,
    mode: GridSampleMode,
    _padding_mode: GridSamplePaddingMode,
    _align_corners: bool,
) -> FireResult<Shape> {
    ensure_float_dtype(input.dtype, "grid_sample")?;
    if input.dtype != grid.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "grid_sample dtype mismatch: input={} vs grid={}",
            input.dtype, grid.dtype
        )));
    }
    let rank = input.shape.rank();
    if rank != 4 && rank != 5 {
        return Err(FireError::InvalidArgument(format!(
            "grid_sample expects 4D or 5D input, got {}",
            input.shape
        )));
    }
    if grid.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "grid_sample rank mismatch: input={} vs grid={}",
            input.shape, grid.shape
        )));
    }
    let in_d = input.shape.dims();
    let g_d = grid.shape.dims();
    if in_d[0] != g_d[0] {
        return Err(FireError::ShapeMismatch(format!(
            "grid_sample batch size mismatch: input={} vs grid={}",
            input.shape, grid.shape
        )));
    }
    if rank == 4 {
        if g_d[3] != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "grid_sample (4D) expects grid last dim 2, got {}",
                grid.shape
            )));
        }
        if in_d[2] == 0 || in_d[3] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "grid_sample (4D) expects non-empty spatial dimensions, got {}",
                input.shape
            )));
        }
        let out_dims = [in_d[0], in_d[1], g_d[1], g_d[2]];
        let _ = checked_mul_all(&out_dims, "grid_sample 4D output")?;
        Ok(Shape::new(&out_dims))
    } else {
        if mode == GridSampleMode::Bicubic {
            return Err(FireError::InvalidArgument(
                "grid_sample: bicubic interpolation is only supported for 4D inputs, not 5D".into(),
            ));
        }
        if g_d[4] != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "grid_sample (5D) expects grid last dim 3, got {}",
                grid.shape
            )));
        }
        if in_d[2] == 0 || in_d[3] == 0 || in_d[4] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "grid_sample (5D) expects non-empty spatial dimensions, got {}",
                input.shape
            )));
        }
        let out_dims = [in_d[0], in_d[1], g_d[1], g_d[2], g_d[3]];
        let _ = checked_mul_all(&out_dims, "grid_sample 5D output")?;
        Ok(Shape::new(&out_dims))
    }
}

/// Validates 4D/5D `grid_sample_backward` inputs and returns the expected `grad_out` shape.
pub(crate) fn validate_grid_sample_backward(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    grid: &TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> FireResult<Shape> {
    let out_shape = validate_grid_sample(input, grid, mode, padding_mode, align_corners)?;
    if grad_out.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "grid_sample_backward grad_out dtype {} does not match input dtype {}",
            grad_out.dtype, input.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "grid_sample_backward grad_out shape {} does not match expected {out_shape}",
            grad_out.shape
        )));
    }
    Ok(out_shape)
}

/// Validates 1D pooling input shape (`2D [C, L]` or `3D [N, C, L]`) and parameters.
pub(crate) fn validate_pool1d_shape(
    in_shape: &Shape,
    params: Pool1dParams,
    is_avg: bool,
    op_name: &str,
) -> FireResult<Shape> {
    if is_avg && params.dilation != 1 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} requires dilation == 1, got {}",
            params.dilation
        )));
    }
    let rank = in_shape.rank();
    if rank != 2 && rank != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 2D [C, L] or 3D [N, C, L] input, got {in_shape}"
        )));
    }
    let dims = in_shape.dims();
    let (c, l_in) = if rank == 2 {
        (dims[0], dims[1])
    } else {
        (dims[1], dims[2])
    };
    if c == 0 || l_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: non-batch dimensions must be > 0, got {in_shape}"
        )));
    }
    let l_out = pool_output_dim(
        l_in,
        params.kernel_size,
        params.stride,
        params.padding,
        params.dilation,
        params.ceil_mode,
        op_name,
    )?;
    if rank == 2 {
        let _ = checked_mul_all(&[c, l_out], op_name)?;
        Ok(Shape::new(&[c, l_out]))
    } else {
        let _ = checked_mul_all(&[dims[0], c, l_out], op_name)?;
        Ok(Shape::new(&[dims[0], c, l_out]))
    }
}

pub(crate) fn validate_pool1d(
    x: &TensorView<'_>,
    params: Pool1dParams,
    is_avg: bool,
    op_name: &str,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, op_name)?;
    validate_pool1d_shape(x.shape, params, is_avg, op_name)
}

pub(crate) fn validate_max_pool1d_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, op_name)?;
    if indices.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name} requires I32 indices, got {}",
            indices.dtype
        )));
    }
    let rank = in_shape.rank();
    if (rank != 2 && rank != 3) || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: incompatible input shape {in_shape} and grad_out shape {}",
            grad_out.shape
        )));
    }
    if indices.shape != grad_out.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: indices shape {} does not match grad_out shape {}",
            indices.shape, grad_out.shape
        )));
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let l_in = if rank == 2 {
        if in_d[0] != go_d[0] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        in_d[1]
    } else {
        if in_d[0] != go_d[0] || in_d[1] != go_d[1] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: batch/channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        in_d[2]
    };
    if l_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimension L must be > 0, got {in_shape}"
        )));
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

pub(crate) fn validate_avg_pool1d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    params: Pool1dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(grad_out.dtype, "avg_pool1d_backward")?;
    let expected = validate_pool1d_shape(in_shape, params, true, "avg_pool1d_backward")?;
    if grad_out.shape != &expected {
        return Err(FireError::ShapeMismatch(format!(
            "avg_pool1d_backward grad_out shape {} does not match expected {expected}",
            grad_out.shape
        )));
    }
    let _ = in_shape.checked_numel()?;
    Ok(expected)
}

pub(crate) fn validate_adaptive_pool1d(
    x: &TensorView<'_>,
    output_size: usize,
    op_name: &str,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, op_name)?;
    let rank = x.shape.rank();
    if rank != 2 && rank != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape
        )));
    }
    let dims = x.shape.dims();
    let (c, l_in) = if rank == 2 {
        (dims[0], dims[1])
    } else {
        (dims[1], dims[2])
    };
    let is_max = op_name.contains("max");
    if is_max && c == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: non-batch channel dimension C must be > 0, got {}",
            x.shape
        )));
    }
    if l_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimension L must be > 0, got {}",
            x.shape
        )));
    }
    if rank == 2 {
        let _ = checked_mul_all(&[dims[0], output_size], op_name)?;
        Ok(Shape::new(&[dims[0], output_size]))
    } else {
        let _ = checked_mul_all(&[dims[0], dims[1], output_size], op_name)?;
        Ok(Shape::new(&[dims[0], dims[1], output_size]))
    }
}

pub(crate) fn validate_adaptive_pool1d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, op_name)?;
    let rank = in_shape.rank();
    if (rank != 2 && rank != 3) || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: incompatible input shape {in_shape} and grad_out shape {}",
            grad_out.shape
        )));
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let l_in = if rank == 2 {
        if in_d[0] != go_d[0] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        in_d[1]
    } else {
        if in_d[0] != go_d[0] || in_d[1] != go_d[1] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: batch/channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        in_d[2]
    };
    if l_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimension L must be > 0, got {in_shape}"
        )));
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

/// Validates 3D pooling input shape (`4D [C, D, H, W]` or `5D [N, C, D, H, W]`) and parameters.
pub(crate) fn validate_pool3d_shape(
    in_shape: &Shape,
    params: Pool3dParams,
    is_avg: bool,
    op_name: &str,
) -> FireResult<Shape> {
    if is_avg && params.dilation != [1, 1, 1] {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} requires dilation == [1, 1, 1], got {:?}",
            params.dilation
        )));
    }
    let rank = in_shape.rank();
    if rank != 4 && rank != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {in_shape}"
        )));
    }
    let dims = in_shape.dims();
    let (c, d_in, h_in, w_in) = if rank == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[1], dims[2], dims[3], dims[4])
    };
    if c == 0 || d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: non-batch dimensions must be > 0, got {in_shape}"
        )));
    }
    let d_out = pool_output_dim(
        d_in,
        params.kernel_size[0],
        params.stride[0],
        params.padding[0],
        params.dilation[0],
        params.ceil_mode,
        op_name,
    )?;
    let h_out = pool_output_dim(
        h_in,
        params.kernel_size[1],
        params.stride[1],
        params.padding[1],
        params.dilation[1],
        params.ceil_mode,
        op_name,
    )?;
    let w_out = pool_output_dim(
        w_in,
        params.kernel_size[2],
        params.stride[2],
        params.padding[2],
        params.dilation[2],
        params.ceil_mode,
        op_name,
    )?;
    if rank == 4 {
        let _ = checked_mul_all(&[c, d_out, h_out, w_out], op_name)?;
        Ok(Shape::new(&[c, d_out, h_out, w_out]))
    } else {
        let _ = checked_mul_all(&[dims[0], c, d_out, h_out, w_out], op_name)?;
        Ok(Shape::new(&[dims[0], c, d_out, h_out, w_out]))
    }
}

pub(crate) fn validate_pool3d(
    x: &TensorView<'_>,
    params: Pool3dParams,
    is_avg: bool,
    op_name: &str,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, op_name)?;
    validate_pool3d_shape(x.shape, params, is_avg, op_name)
}

pub(crate) fn validate_max_pool3d_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, op_name)?;
    if indices.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name} requires I32 indices, got {}",
            indices.dtype
        )));
    }
    let rank = in_shape.rank();
    if (rank != 4 && rank != 5) || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: incompatible input shape {in_shape} and grad_out shape {}",
            grad_out.shape
        )));
    }
    if indices.shape != grad_out.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: indices shape {} does not match grad_out shape {}",
            indices.shape, grad_out.shape
        )));
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (d_in, h_in, w_in) = if rank == 4 {
        if in_d[0] != go_d[0] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        (in_d[1], in_d[2], in_d[3])
    } else {
        if in_d[0] != go_d[0] || in_d[1] != go_d[1] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: batch/channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        (in_d[2], in_d[3], in_d[4])
    };
    if d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimensions must be > 0, got {in_shape}"
        )));
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

pub(crate) fn validate_avg_pool3d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    params: Pool3dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(grad_out.dtype, "avg_pool3d_backward")?;
    let expected = validate_pool3d_shape(in_shape, params, true, "avg_pool3d_backward")?;
    if grad_out.shape != &expected {
        return Err(FireError::ShapeMismatch(format!(
            "avg_pool3d_backward grad_out shape {} does not match expected {expected}",
            grad_out.shape
        )));
    }
    let _ = in_shape.checked_numel()?;
    Ok(expected)
}

pub(crate) fn validate_adaptive_pool3d(
    x: &TensorView<'_>,
    output_size: [usize; 3],
    op_name: &str,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, op_name)?;
    let rank = x.shape.rank();
    if rank != 4 && rank != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
            x.shape
        )));
    }
    let dims = x.shape.dims();
    let (c, d_in, h_in, w_in) = if rank == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[1], dims[2], dims[3], dims[4])
    };
    let is_max = op_name.contains("max");
    if is_max && c == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: non-batch channel dimension C must be > 0, got {}",
            x.shape
        )));
    }
    if d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimensions must be > 0, got {}",
            x.shape
        )));
    }
    let [d_out, h_out, w_out] = output_size;
    if rank == 4 {
        let _ = checked_mul_all(&[dims[0], d_out, h_out, w_out], op_name)?;
        Ok(Shape::new(&[dims[0], d_out, h_out, w_out]))
    } else {
        let _ = checked_mul_all(&[dims[0], dims[1], d_out, h_out, w_out], op_name)?;
        Ok(Shape::new(&[dims[0], dims[1], d_out, h_out, w_out]))
    }
}

pub(crate) fn validate_adaptive_pool3d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, op_name)?;
    let rank = in_shape.rank();
    if (rank != 4 && rank != 5) || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: incompatible input shape {in_shape} and grad_out shape {}",
            grad_out.shape
        )));
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (d_in, h_in, w_in) = if rank == 4 {
        if in_d[0] != go_d[0] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        (in_d[1], in_d[2], in_d[3])
    } else {
        if in_d[0] != go_d[0] || in_d[1] != go_d[1] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: batch/channel mismatch {in_shape} vs {}",
                grad_out.shape
            )));
        }
        (in_d[2], in_d[3], in_d[4])
    };
    if d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimensions must be > 0, got {in_shape}"
        )));
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

/// Validates `max_unpool2d` input shape (`3D [C, H, W]` or `4D [N, C, H, W]`) and params,
/// computing and checking `output_size` against PyTorch's `(default - stride, default + stride)` range.
pub(crate) fn validate_max_unpool2d_shape(
    in_shape: &Shape,
    params: MaxUnpool2dParams,
    op_name: &str,
) -> FireResult<Shape> {
    let [kh, kw] = params.kernel_size;
    let [sh, sw] = params.stride;
    let [ph, pw] = params.padding;
    if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: kernel_size ({kh}, {kw}) and stride ({sh}, {sw}) must all be > 0"
        )));
    }
    let rank = in_shape.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 3D [C, H, W] or 4D [N, C, H, W] input, got {in_shape}"
        )));
    }
    let dims = in_shape.dims();
    let (c, h_in, w_in) = if rank == 3 {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[1], dims[2], dims[3])
    };
    if c == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: non-batch dimensions must be > 0, got {in_shape}"
        )));
    }
    let def_h = (h_in as i128 - 1) * (sh as i128) + (kh as i128) - 2 * (ph as i128);
    let def_w = (w_in as i128 - 1) * (sw as i128) + (kw as i128) - 2 * (pw as i128);
    let (h_out, w_out) = match params.output_size {
        None => {
            if def_h < 0 || def_w < 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: computed default output_size ({def_h}, {def_w}) must be non-negative"
                )));
            }
            let ho = usize::try_from(def_h).map_err(|_| {
                FireError::InvalidArgument(format!("{op_name}: default output height overflow"))
            })?;
            let wo = usize::try_from(def_w).map_err(|_| {
                FireError::InvalidArgument(format!("{op_name}: default output width overflow"))
            })?;
            (ho, wo)
        }
        Some([oh, ow]) => {
            let min_h = def_h - (sh as i128);
            let max_h = def_h + (sh as i128);
            let min_w = def_w - (sw as i128);
            let max_w = def_w + (sw as i128);
            if !((oh as i128) > min_h && (oh as i128) < max_h) {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: invalid output_size height {oh}, must be strictly between {min_h} and {max_h}"
                )));
            }
            if !((ow as i128) > min_w && (ow as i128) < max_w) {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: invalid output_size width {ow}, must be strictly between {min_w} and {max_w}"
                )));
            }
            (oh, ow)
        }
    };
    if rank == 3 {
        let _ = checked_mul_all(&[c, h_out, w_out], op_name)?;
        Ok(Shape::new(&[c, h_out, w_out]))
    } else {
        let _ = checked_mul_all(&[dims[0], c, h_out, w_out], op_name)?;
        Ok(Shape::new(&[dims[0], c, h_out, w_out]))
    }
}

pub(crate) fn validate_max_unpool2d(
    x: &TensorView<'_>,
    indices: &TensorView<'_>,
    params: MaxUnpool2dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "max_unpool2d")?;
    if !matches!(indices.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "max_unpool2d indices must be I32 or I64, got {}",
            indices.dtype
        )));
    }
    if indices.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "max_unpool2d indices shape {} does not match input shape {}",
            indices.shape, x.shape
        )));
    }
    validate_max_unpool2d_shape(x.shape, params, "max_unpool2d")
}

pub(crate) fn validate_max_unpool2d_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: &Shape,
    params: MaxUnpool2dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(grad_out.dtype, "max_unpool2d_backward")?;
    if !matches!(indices.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "max_unpool2d_backward indices must be I32 or I64, got {}",
            indices.dtype
        )));
    }
    let expected_out = validate_max_unpool2d_shape(in_shape, params, "max_unpool2d_backward")?;
    if indices.shape != in_shape {
        return Err(FireError::ShapeMismatch(format!(
            "max_unpool2d_backward indices shape {} does not match in_shape {in_shape}",
            indices.shape
        )));
    }
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "max_unpool2d_backward grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    let _ = in_shape.checked_numel()?;
    Ok(expected_out)
}

// ============================================================================
// 2. Affine Grid CPU Kernels (4D & 5D, Forward & Backward)
// ============================================================================

#[inline]
fn affine_base_coord(idx: usize, len: usize, align_corners: bool) -> f64 {
    if len <= 1 {
        0.0
    } else if align_corners {
        -1.0 + (2.0 * (idx as f64)) / ((len - 1) as f64)
    } else {
        -1.0 + (2.0 * (idx as f64) + 1.0) / (len as f64)
    }
}

/// Exact `f32` base-grid coordinate matching PyTorch `ATen/native/AffineGridGenerator.cpp`
/// (`torch::linspace(-1, 1, len, f32)` scaled by `(len - 1) / len` when `!align_corners`).
#[inline]
fn affine_base_coord_f32(idx: usize, len: usize, align_corners: bool) -> f32 {
    if len <= 1 {
        0.0f32
    } else {
        let step = 2.0f32 / ((len - 1) as f32);
        let lin = if idx < len / 2 {
            -1.0f32 + (idx as f32) * step
        } else {
            1.0f32 - ((len - 1 - idx) as f32) * step
        };
        if align_corners {
            lin
        } else {
            (lin * ((len - 1) as f32)) / (len as f32)
        }
    }
}

pub(crate) fn run_affine_grid(
    pool: &Arc<CpuSlabPool>,
    theta: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_affine_grid(&theta, size)?;
    let out_numel = out_shape.checked_numel()?;

    if theta.dtype != DType::F64 {
        let th: Vec<f32> = materialize_f64(theta)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut out = vec![0.0f32; out_numel];
        if size.len() == 4 {
            let (n, h, w) = (size[0], size[2], size[3]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            for ni in 0..n {
                let t = &th[ni * 6..ni * 6 + 6];
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = (ni * h + hi) * w * 2;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let dst = row_base + wi * 2;
                        out[dst] = t[0] * xw + t[1] * yh + t[2];
                        out[dst + 1] = t[3] * xw + t[4] * yh + t[5];
                    }
                }
            }
        } else {
            let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            let zs: Vec<f32> = (0..d)
                .map(|i| affine_base_coord_f32(i, d, align_corners))
                .collect();
            for ni in 0..n {
                let t = &th[ni * 12..ni * 12 + 12];
                for (di, &zd) in zs.iter().enumerate() {
                    for (hi, &yh) in ys.iter().enumerate() {
                        let row_base = ((ni * d + di) * h + hi) * w * 3;
                        for (wi, &xw) in xs.iter().enumerate() {
                            let dst = row_base + wi * 3;
                            out[dst] = t[0] * xw + t[1] * yh + t[2] * zd + t[3];
                            out[dst + 1] = t[4] * xw + t[5] * yh + t[6] * zd + t[7];
                            out[dst + 2] = t[8] * xw + t[9] * yh + t[10] * zd + t[11];
                        }
                    }
                }
            }
        }
        let total_bytes = checked_bytes(out_numel, theta.dtype.byte_size(), "affine_grid")?;
        let mut buf = pool.alloc_zeroed(total_bytes)?;
        if theta.dtype == DType::F32 && is_aligned_4(&buf) {
            buf.as_f32_mut_slice().copy_from_slice(&out);
        } else {
            let dst_bytes = buf.as_mut_slice();
            for (idx, &v) in out.iter().enumerate() {
                write_f64_at(dst_bytes, theta.dtype, idx, f64::from(v))?;
            }
        }
        return Ok((out_shape, buf));
    }

    let th = materialize_f64(theta)?;
    let mut out = vec![0.0f64; out_numel];

    if size.len() == 4 {
        let (n, h, w) = (size[0], size[2], size[3]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        for ni in 0..n {
            let t = &th[ni * 6..ni * 6 + 6];
            for (hi, &yh) in ys.iter().enumerate() {
                let row_base = (ni * h + hi) * w * 2;
                for (wi, &xw) in xs.iter().enumerate() {
                    let dst = row_base + wi * 2;
                    out[dst] = t[0] * xw + t[1] * yh + t[2];
                    out[dst + 1] = t[3] * xw + t[4] * yh + t[5];
                }
            }
        }
    } else {
        let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        let zs: Vec<f64> = (0..d)
            .map(|i| affine_base_coord(i, d, align_corners))
            .collect();
        for ni in 0..n {
            let t = &th[ni * 12..ni * 12 + 12];
            for (di, &zd) in zs.iter().enumerate() {
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = ((ni * d + di) * h + hi) * w * 3;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let dst = row_base + wi * 3;
                        out[dst] = t[0] * xw + t[1] * yh + t[2] * zd + t[3];
                        out[dst + 1] = t[4] * xw + t[5] * yh + t[6] * zd + t[7];
                        out[dst + 2] = t[8] * xw + t[9] * yh + t[10] * zd + t[11];
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, theta.dtype, &out)?))
}

pub(crate) fn run_affine_grid_backward(
    pool: &Arc<CpuSlabPool>,
    grad_grid: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_affine_grid_backward(&grad_grid, size)?;
    let out_numel = out_shape.checked_numel()?;

    if grad_grid.dtype != DType::F64 {
        let gg: Vec<f32> = materialize_f64(grad_grid)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut grad_theta = vec![0.0f32; out_numel];

        if size.len() == 4 {
            let (n, h, w) = (size[0], size[2], size[3]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            for ni in 0..n {
                let gt = &mut grad_theta[ni * 6..ni * 6 + 6];
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = (ni * h + hi) * w * 2;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let src = row_base + wi * 2;
                        let gx = gg[src];
                        let gy = gg[src + 1];
                        gt[0] += gx * xw;
                        gt[1] += gx * yh;
                        gt[2] += gx;
                        gt[3] += gy * xw;
                        gt[4] += gy * yh;
                        gt[5] += gy;
                    }
                }
            }
        } else {
            let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            let zs: Vec<f32> = (0..d)
                .map(|i| affine_base_coord_f32(i, d, align_corners))
                .collect();
            for ni in 0..n {
                let gt = &mut grad_theta[ni * 12..ni * 12 + 12];
                for (di, &zd) in zs.iter().enumerate() {
                    for (hi, &yh) in ys.iter().enumerate() {
                        let row_base = ((ni * d + di) * h + hi) * w * 3;
                        for (wi, &xw) in xs.iter().enumerate() {
                            let src = row_base + wi * 3;
                            let gx = gg[src];
                            let gy = gg[src + 1];
                            let gz = gg[src + 2];
                            gt[0] += gx * xw;
                            gt[1] += gx * yh;
                            gt[2] += gx * zd;
                            gt[3] += gx;
                            gt[4] += gy * xw;
                            gt[5] += gy * yh;
                            gt[6] += gy * zd;
                            gt[7] += gy;
                            gt[8] += gz * xw;
                            gt[9] += gz * yh;
                            gt[10] += gz * zd;
                            gt[11] += gz;
                        }
                    }
                }
            }
        }

        let total_bytes = checked_bytes(
            out_numel,
            grad_grid.dtype.byte_size(),
            "affine_grid_backward",
        )?;
        let mut buf = pool.alloc_zeroed(total_bytes)?;
        if grad_grid.dtype == DType::F32 && is_aligned_4(&buf) {
            buf.as_f32_mut_slice().copy_from_slice(&grad_theta);
        } else {
            let dst_bytes = buf.as_mut_slice();
            for (idx, &v) in grad_theta.iter().enumerate() {
                write_f64_at(dst_bytes, grad_grid.dtype, idx, f64::from(v))?;
            }
        }
        return Ok((out_shape, buf));
    }

    let gg = materialize_f64(grad_grid)?;
    let mut grad_theta = vec![0.0f64; out_numel];

    if size.len() == 4 {
        let (n, h, w) = (size[0], size[2], size[3]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        for ni in 0..n {
            let gt = &mut grad_theta[ni * 6..ni * 6 + 6];
            for (hi, &yh) in ys.iter().enumerate() {
                let row_base = (ni * h + hi) * w * 2;
                for (wi, &xw) in xs.iter().enumerate() {
                    let src = row_base + wi * 2;
                    let gx = gg[src];
                    let gy = gg[src + 1];
                    gt[0] += gx * xw;
                    gt[1] += gx * yh;
                    gt[2] += gx;
                    gt[3] += gy * xw;
                    gt[4] += gy * yh;
                    gt[5] += gy;
                }
            }
        }
    } else {
        let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        let zs: Vec<f64> = (0..d)
            .map(|i| affine_base_coord(i, d, align_corners))
            .collect();
        for ni in 0..n {
            let gt = &mut grad_theta[ni * 12..ni * 12 + 12];
            for (di, &zd) in zs.iter().enumerate() {
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = ((ni * d + di) * h + hi) * w * 3;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let src = row_base + wi * 3;
                        let gx = gg[src];
                        let gy = gg[src + 1];
                        let gz = gg[src + 2];
                        gt[0] += gx * xw;
                        gt[1] += gx * yh;
                        gt[2] += gx * zd;
                        gt[3] += gx;
                        gt[4] += gy * xw;
                        gt[5] += gy * yh;
                        gt[6] += gy * zd;
                        gt[7] += gy;
                        gt[8] += gz * xw;
                        gt[9] += gz * yh;
                        gt[10] += gz * zd;
                        gt[11] += gz;
                    }
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, grad_grid.dtype, &grad_theta)?,
    ))
}

// ============================================================================
// 3. Grid Sample CPU Kernels (4D & 5D, Bilinear/Nearest/Bicubic, Fwd & Bwd)
// ============================================================================

#[inline]
fn gs_unnormalize_with_grad(coord: f64, size: usize, align_corners: bool) -> (f64, f64) {
    if align_corners {
        let s = (size - 1) as f64;
        (((coord + 1.0) * 0.5) * s, s * 0.5)
    } else {
        let s = size as f64;
        (((coord + 1.0) * s - 1.0) * 0.5, s * 0.5)
    }
}

#[inline]
fn gs_clip_with_grad(val: f64, size: usize) -> (f64, f64) {
    if val <= 0.0 {
        (0.0, 0.0)
    } else {
        let max_v = (size - 1) as f64;
        if val >= max_v {
            (max_v, 0.0)
        } else if !val.is_finite() {
            (val, 0.0)
        } else {
            (val, 1.0)
        }
    }
}

#[inline]
fn gs_reflect_with_grad(val: f64, twice_low: i64, twice_high: i64) -> (f64, f64) {
    if twice_low == twice_high {
        return (0.0, 0.0);
    }
    let min_v = (twice_low as f64) * 0.5;
    let span = ((twice_high - twice_low) as f64) * 0.5;
    let mut v = val - min_v;
    let grad_mult = if v < 0.0 {
        v = -v;
        -1.0
    } else {
        1.0
    };
    let extra = v % span;
    let odd = ((v / span).floor() % 2.0) != 0.0;
    if !odd {
        (extra + min_v, grad_mult)
    } else {
        (span - extra + min_v, -grad_mult)
    }
}

#[inline]
fn gs_compute_coords(
    coord: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> f64 {
    match padding_mode {
        GridSamplePaddingMode::Zeros => coord,
        GridSamplePaddingMode::Border => gs_clip_with_grad(coord, size).0,
        GridSamplePaddingMode::Reflection => {
            let (tl, th) = if align_corners {
                (0i64, 2 * (size as i64 - 1))
            } else {
                (-1i64, 2 * (size as i64) - 1)
            };
            let (r, _) = gs_reflect_with_grad(coord, tl, th);
            gs_clip_with_grad(r, size).0
        }
    }
}

#[inline]
fn gs_compute_source_index_with_grad(
    coord: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> (f64, f64) {
    let (mut c, mut g) = gs_unnormalize_with_grad(coord, size, align_corners);
    match padding_mode {
        GridSamplePaddingMode::Zeros => (c, g),
        GridSamplePaddingMode::Border => {
            let (cc, gc) = gs_clip_with_grad(c, size);
            c = cc;
            g *= gc;
            (c, g)
        }
        GridSamplePaddingMode::Reflection => {
            let (tl, th) = if align_corners {
                (0i64, 2 * (size as i64 - 1))
            } else {
                (-1i64, 2 * (size as i64) - 1)
            };
            let (rc, gr) = gs_reflect_with_grad(c, tl, th);
            let (cc, gc) = gs_clip_with_grad(rc, size);
            c = cc;
            g *= gr * gc;
            (c, g)
        }
    }
}

#[inline]
fn gs_safe_floor_i64(v: f64, size: usize) -> i64 {
    if v.is_finite() && v >= -2.0 && v <= (size as f64) + 1.0 {
        v.floor() as i64
    } else {
        -10
    }
}

#[inline]
fn gs_safe_nearest_i64(v: f64, size: usize) -> i64 {
    if v.is_finite() && v >= -1.0 && v <= (size as f64) {
        v.round_ties_even() as i64
    } else {
        -10
    }
}

#[inline]
fn gs_cubic_coeffs(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let c1 = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let x1 = t;
    let x2 = 1.0 - t;
    [c2(x1 + 1.0), c1(x1), c1(x2), c2(x2 + 1.0)]
}

#[inline]
fn gs_cubic_coeffs_grad(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let x0 = -1.0 - t;
    let x1 = -t;
    let x2 = 1.0 - t;
    let x3 = 2.0 - t;
    [
        (-3.0 * A * x0 - 10.0 * A) * x0 - 8.0 * A,
        (-3.0 * (A + 2.0) * x1 - 2.0 * (A + 3.0)) * x1,
        (3.0 * (A + 2.0) * x2 - 2.0 * (A + 3.0)) * x2,
        (3.0 * A * x3 - 10.0 * A) * x3 + 8.0 * A,
    ]
}

#[inline]
fn gs_resolve_cubic_tap(
    tap: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> Option<usize> {
    let mapped = gs_compute_coords(tap, size, padding_mode, align_corners);
    if mapped.is_finite() && mapped >= 0.0 && mapped < (size as f64) {
        let idx = mapped as usize;
        (idx < size).then_some(idx)
    } else {
        None
    }
}

#[inline]
fn within_2d(h: i64, w: i64, h_in: usize, w_in: usize) -> bool {
    h >= 0 && (h as usize) < h_in && w >= 0 && (w as usize) < w_in
}

#[inline]
fn within_3d(d: i64, h: i64, w: i64, d_in: usize, h_in: usize, w_in: usize) -> bool {
    d >= 0 && (d as usize) < d_in && h >= 0 && (h as usize) < h_in && w >= 0 && (w as usize) < w_in
}

pub(crate) fn run_grid_sample(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_grid_sample(&input, &grid, mode, padding_mode, align_corners)?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let inp = materialize_f64(input)?;
    let grd = materialize_f64(grid)?;
    let mut out = vec![0.0f64; out_numel];

    let in_d = input.shape.dims();
    let g_d = grid.shape.dims();
    if input.shape.rank() == 4 {
        let (n, c, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (h_out, w_out) = (g_d[1], g_d[2]);
        let in_hw = h_in * w_in;
        let out_hw = h_out * w_out;

        for ni in 0..n {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let g_idx = ((ni * h_out + oh) * w_out + ow) * 2;
                    let x = grd[g_idx];
                    let y = grd[g_idx + 1];
                    match mode {
                        GridSampleMode::Bilinear => {
                            let (ix, _) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, _) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_nw = gs_safe_floor_i64(ix, w_in);
                            let iy_nw = gs_safe_floor_i64(iy, h_in);
                            let ix_ne = ix_nw + 1;
                            let iy_ne = iy_nw;
                            let ix_sw = ix_nw;
                            let iy_sw = iy_nw + 1;
                            let ix_se = ix_nw + 1;
                            let iy_se = iy_nw + 1;

                            let nw = (ix_se as f64 - ix) * (iy_se as f64 - iy);
                            let ne = (ix - ix_sw as f64) * (iy_sw as f64 - iy);
                            let sw = (ix_ne as f64 - ix) * (iy - iy_ne as f64);
                            let se = (ix - ix_nw as f64) * (iy - iy_nw as f64);

                            let ok_nw = within_2d(iy_nw, ix_nw, h_in, w_in);
                            let ok_ne = within_2d(iy_ne, ix_ne, h_in, w_in);
                            let ok_sw = within_2d(iy_sw, ix_sw, h_in, w_in);
                            let ok_se = within_2d(iy_se, ix_se, h_in, w_in);

                            for ci in 0..c {
                                let in_base = (ni * c + ci) * in_hw;
                                let mut acc = 0.0f64;
                                if ok_nw {
                                    acc += inp[in_base + (iy_nw as usize) * w_in + ix_nw as usize]
                                        * nw;
                                }
                                if ok_ne {
                                    acc += inp[in_base + (iy_ne as usize) * w_in + ix_ne as usize]
                                        * ne;
                                }
                                if ok_sw {
                                    acc += inp[in_base + (iy_sw as usize) * w_in + ix_sw as usize]
                                        * sw;
                                }
                                if ok_se {
                                    acc += inp[in_base + (iy_se as usize) * w_in + ix_se as usize]
                                        * se;
                                }
                                out[(ni * c + ci) * out_hw + oh * w_out + ow] = acc;
                            }
                        }
                        GridSampleMode::Nearest => {
                            let (ix, _) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, _) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_n = gs_safe_nearest_i64(ix, w_in);
                            let iy_n = gs_safe_nearest_i64(iy, h_in);
                            if within_2d(iy_n, ix_n, h_in, w_in) {
                                let off = (iy_n as usize) * w_in + ix_n as usize;
                                for ci in 0..c {
                                    out[(ni * c + ci) * out_hw + oh * w_out + ow] =
                                        inp[(ni * c + ci) * in_hw + off];
                                }
                            }
                        }
                        GridSampleMode::Bicubic => {
                            let (ix, _) = gs_unnormalize_with_grad(x, w_in, align_corners);
                            let (iy, _) = gs_unnormalize_with_grad(y, h_in, align_corners);
                            let ix_nw = ix.floor();
                            let iy_nw = iy.floor();
                            let tx = ix - ix_nw;
                            let ty = iy - iy_nw;
                            let xc = gs_cubic_coeffs(tx);
                            let yc = gs_cubic_coeffs(ty);
                            let xtaps: [Option<usize>; 4] = std::array::from_fn(|i| {
                                gs_resolve_cubic_tap(
                                    ix_nw - 1.0 + i as f64,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let ytaps: [Option<usize>; 4] = std::array::from_fn(|j| {
                                gs_resolve_cubic_tap(
                                    iy_nw - 1.0 + j as f64,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            for ci in 0..c {
                                let in_base = (ni * c + ci) * in_hw;
                                let mut acc = 0.0f64;
                                for j in 0..4 {
                                    let Some(ty_idx) = ytaps[j] else {
                                        continue;
                                    };
                                    let row = in_base + ty_idx * w_in;
                                    let mut row_acc = 0.0f64;
                                    for i in 0..4 {
                                        if let Some(tx_idx) = xtaps[i] {
                                            row_acc += inp[row + tx_idx] * xc[i];
                                        }
                                    }
                                    acc += row_acc * yc[j];
                                }
                                out[(ni * c + ci) * out_hw + oh * w_out + ow] = acc;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let (n, c, d_in, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3], in_d[4]);
        let (d_out, h_out, w_out) = (g_d[1], g_d[2], g_d[3]);
        let in_hw = h_in * w_in;
        let in_dhw = d_in * in_hw;
        let out_dhw = d_out * h_out * w_out;

        for ni in 0..n {
            for od in 0..d_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let out_spatial = (od * h_out + oh) * w_out + ow;
                        let g_idx = (ni * out_dhw + out_spatial) * 3;
                        let x = grd[g_idx];
                        let y = grd[g_idx + 1];
                        let z = grd[g_idx + 2];
                        let (ix, _) =
                            gs_compute_source_index_with_grad(x, w_in, padding_mode, align_corners);
                        let (iy, _) =
                            gs_compute_source_index_with_grad(y, h_in, padding_mode, align_corners);
                        let (iz, _) =
                            gs_compute_source_index_with_grad(z, d_in, padding_mode, align_corners);

                        match mode {
                            GridSampleMode::Bilinear => {
                                let ix_tnw = gs_safe_floor_i64(ix, w_in);
                                let iy_tnw = gs_safe_floor_i64(iy, h_in);
                                let iz_tnw = gs_safe_floor_i64(iz, d_in);
                                let ix_1 = ix_tnw + 1;
                                let iy_1 = iy_tnw + 1;
                                let iz_1 = iz_tnw + 1;

                                let wx0 = ix_1 as f64 - ix;
                                let wx1 = ix - ix_tnw as f64;
                                let wy0 = iy_1 as f64 - iy;
                                let wy1 = iy - iy_tnw as f64;
                                let wz0 = iz_1 as f64 - iz;
                                let wz1 = iz - iz_tnw as f64;

                                let corners = [
                                    (iz_tnw, iy_tnw, ix_tnw, wx0 * wy0 * wz0),
                                    (iz_tnw, iy_tnw, ix_1, wx1 * wy0 * wz0),
                                    (iz_tnw, iy_1, ix_tnw, wx0 * wy1 * wz0),
                                    (iz_tnw, iy_1, ix_1, wx1 * wy1 * wz0),
                                    (iz_1, iy_tnw, ix_tnw, wx0 * wy0 * wz1),
                                    (iz_1, iy_tnw, ix_1, wx1 * wy0 * wz1),
                                    (iz_1, iy_1, ix_tnw, wx0 * wy1 * wz1),
                                    (iz_1, iy_1, ix_1, wx1 * wy1 * wz1),
                                ];

                                for ci in 0..c {
                                    let in_base = (ni * c + ci) * in_dhw;
                                    let mut acc = 0.0f64;
                                    for &(cd, ch, cw, wt) in &corners {
                                        if within_3d(cd, ch, cw, d_in, h_in, w_in) {
                                            acc += inp[in_base
                                                + (cd as usize) * in_hw
                                                + (ch as usize) * w_in
                                                + cw as usize]
                                                * wt;
                                        }
                                    }
                                    out[(ni * c + ci) * out_dhw + out_spatial] = acc;
                                }
                            }
                            GridSampleMode::Nearest => {
                                let ix_n = gs_safe_nearest_i64(ix, w_in);
                                let iy_n = gs_safe_nearest_i64(iy, h_in);
                                let iz_n = gs_safe_nearest_i64(iz, d_in);
                                if within_3d(iz_n, iy_n, ix_n, d_in, h_in, w_in) {
                                    let off = (iz_n as usize) * in_hw
                                        + (iy_n as usize) * w_in
                                        + ix_n as usize;
                                    for ci in 0..c {
                                        out[(ni * c + ci) * out_dhw + out_spatial] =
                                            inp[(ni * c + ci) * in_dhw + off];
                                    }
                                }
                            }
                            GridSampleMode::Bicubic => {
                                return Err(FireError::InvalidArgument(
                                    "grid_sample: bicubic interpolation is not supported for 5D inputs"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, input.dtype, &out)?))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grid_sample_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
    need_grad_input: bool,
    need_grad_grid: bool,
) -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)> {
    let _out_shape =
        validate_grid_sample_backward(&grad_out, &input, &grid, mode, padding_mode, align_corners)?;
    if !need_grad_input && !need_grad_grid {
        return Ok((None, None));
    }

    let in_numel = input.shape.checked_numel()?;
    let grid_numel = grid.shape.checked_numel()?;
    let elem_size = input.dtype.byte_size();
    if in_numel == 0 || grid_numel == 0 {
        let gi = if need_grad_input {
            Some(pool.alloc_zeroed(checked_bytes(
                in_numel,
                elem_size,
                "grid_sample_backward grad_input",
            )?)?)
        } else {
            None
        };
        let gg = if need_grad_grid {
            Some(pool.alloc_zeroed(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_backward grad_grid",
            )?)?)
        } else {
            None
        };
        return Ok((gi, gg));
    }

    if mode == GridSampleMode::Nearest && !need_grad_input {
        let gg = pool.alloc_zeroed(checked_bytes(
            grid_numel,
            elem_size,
            "grid_sample_backward grad_grid",
        )?)?;
        return Ok((None, Some(gg)));
    }

    let go = materialize_f64(grad_out)?;
    let inp = materialize_f64(input)?;
    let grd = materialize_f64(grid)?;
    let mut grad_in = if need_grad_input {
        vec![0.0f64; in_numel]
    } else {
        Vec::new()
    };
    let mut grad_grd = if need_grad_grid {
        vec![0.0f64; grid_numel]
    } else {
        Vec::new()
    };

    let in_d = input.shape.dims();
    let g_d = grid.shape.dims();
    if input.shape.rank() == 4 {
        let (n, c, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (h_out, w_out) = (g_d[1], g_d[2]);
        let in_hw = h_in * w_in;
        let out_hw = h_out * w_out;

        for ni in 0..n {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let g_idx = ((ni * h_out + oh) * w_out + ow) * 2;
                    let x = grd[g_idx];
                    let y = grd[g_idx + 1];
                    match mode {
                        GridSampleMode::Bilinear => {
                            let (ix, gix_mult) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, giy_mult) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_nw = gs_safe_floor_i64(ix, w_in);
                            let iy_nw = gs_safe_floor_i64(iy, h_in);
                            let ix_ne = ix_nw + 1;
                            let iy_ne = iy_nw;
                            let ix_sw = ix_nw;
                            let iy_sw = iy_nw + 1;
                            let ix_se = ix_nw + 1;
                            let iy_se = iy_nw + 1;

                            let nw = (ix_se as f64 - ix) * (iy_se as f64 - iy);
                            let ne = (ix - ix_sw as f64) * (iy_sw as f64 - iy);
                            let sw = (ix_ne as f64 - ix) * (iy - iy_ne as f64);
                            let se = (ix - ix_nw as f64) * (iy - iy_nw as f64);

                            let ok_nw = within_2d(iy_nw, ix_nw, h_in, w_in);
                            let ok_ne = within_2d(iy_ne, ix_ne, h_in, w_in);
                            let ok_sw = within_2d(iy_sw, ix_sw, h_in, w_in);
                            let ok_se = within_2d(iy_se, ix_se, h_in, w_in);

                            let mut gix = 0.0f64;
                            let mut giy = 0.0f64;
                            for ci in 0..c {
                                let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                let in_base = (ni * c + ci) * in_hw;
                                if need_grad_input {
                                    if ok_nw {
                                        grad_in
                                            [in_base + (iy_nw as usize) * w_in + ix_nw as usize] +=
                                            nw * g_out;
                                    }
                                    if ok_ne {
                                        grad_in
                                            [in_base + (iy_ne as usize) * w_in + ix_ne as usize] +=
                                            ne * g_out;
                                    }
                                    if ok_sw {
                                        grad_in
                                            [in_base + (iy_sw as usize) * w_in + ix_sw as usize] +=
                                            sw * g_out;
                                    }
                                    if ok_se {
                                        grad_in
                                            [in_base + (iy_se as usize) * w_in + ix_se as usize] +=
                                            se * g_out;
                                    }
                                }
                                if need_grad_grid {
                                    if ok_nw {
                                        let v =
                                            inp[in_base + (iy_nw as usize) * w_in + ix_nw as usize];
                                        gix -= v * (iy_se as f64 - iy) * g_out;
                                        giy -= v * (ix_se as f64 - ix) * g_out;
                                    }
                                    if ok_ne {
                                        let v =
                                            inp[in_base + (iy_ne as usize) * w_in + ix_ne as usize];
                                        gix += v * (iy_sw as f64 - iy) * g_out;
                                        giy -= v * (ix - ix_sw as f64) * g_out;
                                    }
                                    if ok_sw {
                                        let v =
                                            inp[in_base + (iy_sw as usize) * w_in + ix_sw as usize];
                                        gix -= v * (iy - iy_ne as f64) * g_out;
                                        giy += v * (ix_ne as f64 - ix) * g_out;
                                    }
                                    if ok_se {
                                        let v =
                                            inp[in_base + (iy_se as usize) * w_in + ix_se as usize];
                                        gix += v * (iy - iy_nw as f64) * g_out;
                                        giy += v * (ix - ix_nw as f64) * g_out;
                                    }
                                }
                            }
                            if need_grad_grid {
                                grad_grd[g_idx] = gix_mult * gix;
                                grad_grd[g_idx + 1] = giy_mult * giy;
                            }
                        }
                        GridSampleMode::Nearest => {
                            if need_grad_input {
                                let (ix, _) = gs_compute_source_index_with_grad(
                                    x,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                );
                                let (iy, _) = gs_compute_source_index_with_grad(
                                    y,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                );
                                let ix_n = gs_safe_nearest_i64(ix, w_in);
                                let iy_n = gs_safe_nearest_i64(iy, h_in);
                                if within_2d(iy_n, ix_n, h_in, w_in) {
                                    let off = (iy_n as usize) * w_in + ix_n as usize;
                                    for ci in 0..c {
                                        let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                        grad_in[(ni * c + ci) * in_hw + off] += g_out;
                                    }
                                }
                            }
                        }
                        GridSampleMode::Bicubic => {
                            let (ix, gix_mult) = gs_unnormalize_with_grad(x, w_in, align_corners);
                            let (iy, giy_mult) = gs_unnormalize_with_grad(y, h_in, align_corners);
                            let ix_nw = ix.floor();
                            let iy_nw = iy.floor();
                            let tx = ix - ix_nw;
                            let ty = iy - iy_nw;
                            let xc = gs_cubic_coeffs(tx);
                            let yc = gs_cubic_coeffs(ty);
                            let xcg = gs_cubic_coeffs_grad(tx);
                            let ycg = gs_cubic_coeffs_grad(ty);
                            let xtaps: [Option<usize>; 4] = std::array::from_fn(|i| {
                                gs_resolve_cubic_tap(
                                    ix_nw - 1.0 + i as f64,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let ytaps: [Option<usize>; 4] = std::array::from_fn(|j| {
                                gs_resolve_cubic_tap(
                                    iy_nw - 1.0 + j as f64,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let mut gix = 0.0f64;
                            let mut giy = 0.0f64;
                            for ci in 0..c {
                                let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                let in_base = (ni * c + ci) * in_hw;
                                for j in 0..4 {
                                    let Some(ty_idx) = ytaps[j] else {
                                        continue;
                                    };
                                    let row = in_base + ty_idx * w_in;
                                    for i in 0..4 {
                                        let Some(tx_idx) = xtaps[i] else {
                                            continue;
                                        };
                                        if need_grad_input {
                                            grad_in[row + tx_idx] += g_out * xc[i] * yc[j];
                                        }
                                        if need_grad_grid {
                                            let val = inp[row + tx_idx];
                                            gix -= val * xcg[i] * yc[j] * g_out;
                                            giy -= val * ycg[j] * xc[i] * g_out;
                                        }
                                    }
                                }
                            }
                            if need_grad_grid {
                                grad_grd[g_idx] = gix_mult * gix;
                                grad_grd[g_idx + 1] = giy_mult * giy;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let (n, c, d_in, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3], in_d[4]);
        let (d_out, h_out, w_out) = (g_d[1], g_d[2], g_d[3]);
        let in_hw = h_in * w_in;
        let in_dhw = d_in * in_hw;
        let out_dhw = d_out * h_out * w_out;

        for ni in 0..n {
            for od in 0..d_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let out_spatial = (od * h_out + oh) * w_out + ow;
                        let g_idx = (ni * out_dhw + out_spatial) * 3;
                        let x = grd[g_idx];
                        let y = grd[g_idx + 1];
                        let z = grd[g_idx + 2];
                        let (ix, gix_mult) =
                            gs_compute_source_index_with_grad(x, w_in, padding_mode, align_corners);
                        let (iy, giy_mult) =
                            gs_compute_source_index_with_grad(y, h_in, padding_mode, align_corners);
                        let (iz, giz_mult) =
                            gs_compute_source_index_with_grad(z, d_in, padding_mode, align_corners);

                        match mode {
                            GridSampleMode::Bilinear => {
                                let ix_tnw = gs_safe_floor_i64(ix, w_in);
                                let iy_tnw = gs_safe_floor_i64(iy, h_in);
                                let iz_tnw = gs_safe_floor_i64(iz, d_in);
                                let ix_1 = ix_tnw + 1;
                                let iy_1 = iy_tnw + 1;
                                let iz_1 = iz_tnw + 1;

                                let wx0 = ix_1 as f64 - ix;
                                let wx1 = ix - ix_tnw as f64;
                                let wy0 = iy_1 as f64 - iy;
                                let wy1 = iy - iy_tnw as f64;
                                let wz0 = iz_1 as f64 - iz;
                                let wz1 = iz - iz_tnw as f64;

                                // (cd, ch, cw, weight, dw_dix, dw_diy, dw_diz)
                                let corners = [
                                    (
                                        iz_tnw,
                                        iy_tnw,
                                        ix_tnw,
                                        wx0 * wy0 * wz0,
                                        -wy0 * wz0,
                                        -wx0 * wz0,
                                        -wx0 * wy0,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_tnw,
                                        ix_1,
                                        wx1 * wy0 * wz0,
                                        wy0 * wz0,
                                        -wx1 * wz0,
                                        -wx1 * wy0,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_1,
                                        ix_tnw,
                                        wx0 * wy1 * wz0,
                                        -wy1 * wz0,
                                        wx0 * wz0,
                                        -wx0 * wy1,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_1,
                                        ix_1,
                                        wx1 * wy1 * wz0,
                                        wy1 * wz0,
                                        wx1 * wz0,
                                        -wx1 * wy1,
                                    ),
                                    (
                                        iz_1,
                                        iy_tnw,
                                        ix_tnw,
                                        wx0 * wy0 * wz1,
                                        -wy0 * wz1,
                                        -wx0 * wz1,
                                        wx0 * wy0,
                                    ),
                                    (
                                        iz_1,
                                        iy_tnw,
                                        ix_1,
                                        wx1 * wy0 * wz1,
                                        wy0 * wz1,
                                        -wx1 * wz1,
                                        wx1 * wy0,
                                    ),
                                    (
                                        iz_1,
                                        iy_1,
                                        ix_tnw,
                                        wx0 * wy1 * wz1,
                                        -wy1 * wz1,
                                        wx0 * wz1,
                                        wx0 * wy1,
                                    ),
                                    (
                                        iz_1,
                                        iy_1,
                                        ix_1,
                                        wx1 * wy1 * wz1,
                                        wy1 * wz1,
                                        wx1 * wz1,
                                        wx1 * wy1,
                                    ),
                                ];

                                let mut gix = 0.0f64;
                                let mut giy = 0.0f64;
                                let mut giz = 0.0f64;
                                for ci in 0..c {
                                    let g_out = go[(ni * c + ci) * out_dhw + out_spatial];
                                    let in_base = (ni * c + ci) * in_dhw;
                                    for &(cd, ch, cw, wt, dx, dy, dz) in &corners {
                                        if within_3d(cd, ch, cw, d_in, h_in, w_in) {
                                            let off = in_base
                                                + (cd as usize) * in_hw
                                                + (ch as usize) * w_in
                                                + cw as usize;
                                            if need_grad_input {
                                                grad_in[off] += wt * g_out;
                                            }
                                            if need_grad_grid {
                                                let v = inp[off];
                                                gix += v * dx * g_out;
                                                giy += v * dy * g_out;
                                                giz += v * dz * g_out;
                                            }
                                        }
                                    }
                                }
                                if need_grad_grid {
                                    grad_grd[g_idx] = gix_mult * gix;
                                    grad_grd[g_idx + 1] = giy_mult * giy;
                                    grad_grd[g_idx + 2] = giz_mult * giz;
                                }
                            }
                            GridSampleMode::Nearest => {
                                if need_grad_input {
                                    let ix_n = gs_safe_nearest_i64(ix, w_in);
                                    let iy_n = gs_safe_nearest_i64(iy, h_in);
                                    let iz_n = gs_safe_nearest_i64(iz, d_in);
                                    if within_3d(iz_n, iy_n, ix_n, d_in, h_in, w_in) {
                                        let off = (iz_n as usize) * in_hw
                                            + (iy_n as usize) * w_in
                                            + ix_n as usize;
                                        for ci in 0..c {
                                            let g_out = go[(ni * c + ci) * out_dhw + out_spatial];
                                            grad_in[(ni * c + ci) * in_dhw + off] += g_out;
                                        }
                                    }
                                }
                            }
                            GridSampleMode::Bicubic => {
                                return Err(FireError::InvalidArgument(
                                    "grid_sample_backward: bicubic interpolation is not supported for 5D inputs"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    let gi_buf = if need_grad_input {
        Some(f64_slice_to_cpu_buf(pool, input.dtype, &grad_in)?)
    } else {
        None
    };
    let gg_buf = if need_grad_grid {
        Some(f64_slice_to_cpu_buf(pool, grid.dtype, &grad_grd)?)
    } else {
        None
    };
    Ok((gi_buf, gg_buf))
}

// ============================================================================
// 4. 1D Pooling CPU Kernels (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)
// ============================================================================

pub(crate) fn run_max_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_pool1d(&x, params, false, "max_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    if l_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "max_pool1d input length {l_in} exceeds i32::MAX"
        )));
    }
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * l_out;
        for ol in 0..l_out {
            let mut best_val = f64::NEG_INFINITY;
            let mut best_idx = 0i32;
            let mut first = true;
            for kl in 0..params.kernel_size {
                let il = (ol as i128) * (params.stride as i128)
                    + (kl as i128) * (params.dilation as i128)
                    - (params.padding as i128);
                if il >= 0 && il < (l_in as i128) {
                    let ilu = il as usize;
                    let v = xd[in_base + ilu];
                    if first || v > best_val || v.is_nan() {
                        best_val = v;
                        best_idx = ilu as i32;
                        first = false;
                    }
                }
            }
            vals[out_base + ol] = best_val;
            idxs[out_base + ol] = best_idx;
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_max_pool_nd_backward_cpu(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    planes: usize,
    in_plane_size: usize,
    out_plane_size: usize,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    let in_numel = in_shape.checked_numel()?;
    let out_numel = grad_out.shape.checked_numel()?;
    if out_numel == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            op_name,
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let idx = materialize_i64_indices(indices, op_name)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_plane_size;
        let gi_base = p * in_plane_size;
        for s in 0..out_plane_size {
            let pos = idx[go_base + s];
            if pos < 0 || (pos as usize) >= in_plane_size {
                return Err(FireError::OutOfBounds(format!(
                    "{op_name} index {pos} out of bounds for plane size {in_plane_size}"
                )));
            }
            grad_in[gi_base + pos as usize] += go[go_base + s];
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_max_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, l_in, l_out) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1], go_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2], go_d[2])
    };
    run_max_pool_nd_backward_cpu(
        pool, grad_out, indices, in_shape, planes, l_in, l_out, op_name,
    )
}

pub(crate) fn run_avg_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_pool1d(&x, params, true, "avg_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * l_out;
        for ol in 0..l_out {
            let lstart_raw = (ol * params.stride) as i128 - params.padding as i128;
            let lend_raw =
                (lstart_raw + params.kernel_size as i128).min((l_in + params.padding) as i128);
            let pool_size = (lend_raw - lstart_raw) as usize;
            let lstart = lstart_raw.max(0) as usize;
            let lend = lend_raw.min(l_in as i128).max(0) as usize;
            if lstart >= lend {
                continue;
            }
            let denom = if params.count_include_pad {
                pool_size
            } else {
                lend - lstart
            };
            let mut sum = 0.0f64;
            for il in lstart..lend {
                sum += xd[in_base + il];
            }
            out[out_base + ol] = sum / denom as f64;
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_avg_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool1dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool1d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let (planes, l_in) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2])
    };
    let l_out = out_shape.dims()[out_shape.rank() - 1];
    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * l_out;
        let gi_base = p * l_in;
        for ol in 0..l_out {
            let lstart_raw = (ol * params.stride) as i128 - params.padding as i128;
            let lend_raw =
                (lstart_raw + params.kernel_size as i128).min((l_in + params.padding) as i128);
            let pool_size = (lend_raw - lstart_raw) as usize;
            let lstart = lstart_raw.max(0) as usize;
            let lend = lend_raw.min(l_in as i128).max(0) as usize;
            if lstart >= lend {
                continue;
            }
            let denom = if params.count_include_pad {
                pool_size
            } else {
                lend - lstart
            };
            let delta = go[go_base + ol] / denom as f64;
            for il in lstart..lend {
                grad_in[gi_base + il] += delta;
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_avg_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * output_size;
        for ol in 0..output_size {
            let il0 = adaptive_start(ol, output_size, l_in);
            let il1 = adaptive_end(ol, output_size, l_in);
            let mut sum = 0.0f64;
            for il in il0..il1 {
                sum += xd[in_base + il];
            }
            out[out_base + ol] = sum / (il1 - il0) as f64;
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_adaptive_avg_pool1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool1d_backward(&grad_out, in_shape, "adaptive_avg_pool1d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool1d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, l_in, l_out) = if in_shape.rank() == 2 {
        (in_d[0], in_d[1], go_d[1])
    } else {
        (in_d[0] * in_d[1], in_d[2], go_d[2])
    };
    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * l_out;
        let gi_base = p * l_in;
        for ol in 0..l_out {
            let il0 = adaptive_start(ol, l_out, l_in);
            let il1 = adaptive_end(ol, l_out, l_in);
            let delta = go[go_base + ol] / (il1 - il0) as f64;
            for il in il0..il1 {
                grad_in[gi_base + il] += delta;
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_max_pool1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, l_in) = if x.shape.rank() == 2 {
        (dims[0], dims[1])
    } else {
        (dims[0] * dims[1], dims[2])
    };
    if l_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool1d input length {l_in} exceeds i32::MAX"
        )));
    }
    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * l_in;
        let out_base = p * output_size;
        for ol in 0..output_size {
            let il0 = adaptive_start(ol, output_size, l_in);
            let il1 = adaptive_end(ol, output_size, l_in);
            let mut best_val = f64::NEG_INFINITY;
            let mut best_idx = il0 as i32;
            let mut first = true;
            for il in il0..il1 {
                let v = xd[in_base + il];
                if first || v > best_val || v.is_nan() {
                    best_val = v;
                    best_idx = il as i32;
                    first = false;
                }
            }
            vals[out_base + ol] = best_val;
            idxs[out_base + ol] = best_idx;
        }
    }
    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

// ============================================================================
// 5. 3D Pooling CPU Kernels (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)
// ============================================================================

pub(crate) fn run_max_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_pool3d(&x, params, false, "max_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let in_hw = h_in * w_in;
    let in_dhw = checked_mul_all(&[d_in, h_in, w_in], "max_pool3d spatial")?;
    if in_dhw > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
        )));
    }
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = 0i32;
                    let mut first = true;
                    for kd in 0..params.kernel_size[0] {
                        let id = (od as i128) * (params.stride[0] as i128)
                            + (kd as i128) * (params.dilation[0] as i128)
                            - (params.padding[0] as i128);
                        if id < 0 || id >= (d_in as i128) {
                            continue;
                        }
                        let idu = id as usize;
                        for kh in 0..params.kernel_size[1] {
                            let ih = (oh as i128) * (params.stride[1] as i128)
                                + (kh as i128) * (params.dilation[1] as i128)
                                - (params.padding[1] as i128);
                            if ih < 0 || ih >= (h_in as i128) {
                                continue;
                            }
                            let ihu = ih as usize;
                            for kw in 0..params.kernel_size[2] {
                                let iw = (ow as i128) * (params.stride[2] as i128)
                                    + (kw as i128) * (params.dilation[2] as i128)
                                    - (params.padding[2] as i128);
                                if iw < 0 || iw >= (w_in as i128) {
                                    continue;
                                }
                                let iwu = iw as usize;
                                let flat_dhw = idu * in_hw + ihu * w_in + iwu;
                                let v = xd[in_base + flat_dhw];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat_dhw as i32;
                                    first = false;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                    vals[o_pos] = best_val;
                    idxs[o_pos] = best_idx;
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

pub(crate) fn run_max_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<PooledCpuBuffer> {
    validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            op_name,
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, in_dhw, out_dhw) = if in_shape.rank() == 4 {
        (
            in_d[0],
            checked_mul_all(&in_d[1..4], op_name)?,
            checked_mul_all(&go_d[1..4], op_name)?,
        )
    } else {
        (
            checked_mul_all(&in_d[0..2], op_name)?,
            checked_mul_all(&in_d[2..5], op_name)?,
            checked_mul_all(&go_d[2..5], op_name)?,
        )
    };
    run_max_pool_nd_backward_cpu(
        pool, grad_out, indices, in_shape, planes, in_dhw, out_dhw, op_name,
    )
}

pub(crate) fn run_avg_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_pool3d(&x, params, true, "avg_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let d0_raw = (od * params.stride[0]) as i128 - params.padding[0] as i128;
            let d1_raw =
                (d0_raw + params.kernel_size[0] as i128).min((d_in + params.padding[0]) as i128);
            let d0 = d0_raw.max(0) as usize;
            let d1 = d1_raw.min(d_in as i128).max(0) as usize;
            for oh in 0..h_out {
                let h0_raw = (oh * params.stride[1]) as i128 - params.padding[1] as i128;
                let h1_raw = (h0_raw + params.kernel_size[1] as i128)
                    .min((h_in + params.padding[1]) as i128);
                let h0 = h0_raw.max(0) as usize;
                let h1 = h1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let w0_raw = (ow * params.stride[2]) as i128 - params.padding[2] as i128;
                    let w1_raw = (w0_raw + params.kernel_size[2] as i128)
                        .min((w_in + params.padding[2]) as i128);
                    let pool_size =
                        ((d1_raw - d0_raw) * (h1_raw - h0_raw) * (w1_raw - w0_raw)) as usize;
                    let w0 = w0_raw.max(0) as usize;
                    let w1 = w1_raw.min(w_in as i128).max(0) as usize;
                    if d0 >= d1 || h0 >= h1 || w0 >= w1 {
                        continue;
                    }
                    let denom = if params.count_include_pad {
                        pool_size
                    } else {
                        (d1 - d0) * (h1 - h0) * (w1 - w0)
                    };
                    let mut sum = 0.0f64;
                    for id in d0..d1 {
                        let d_off = in_base + id * in_hw;
                        for ih in h0..h1 {
                            let h_off = d_off + ih * w_in;
                            for iw in w0..w1 {
                                sum += xd[h_off + iw];
                            }
                        }
                    }
                    out[out_base + (od * h_out + oh) * w_out + ow] = sum / denom as f64;
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_avg_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool3dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool3d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let (planes, d_in, h_in, w_in) = if in_shape.rank() == 4 {
        (in_d[0], in_d[1], in_d[2], in_d[3])
    } else {
        (in_d[0] * in_d[1], in_d[2], in_d[3], in_d[4])
    };
    let out_d = out_shape.dims();
    let (d_out, h_out, w_out) = (
        out_d[out_shape.rank() - 3],
        out_d[out_shape.rank() - 2],
        out_d[out_shape.rank() - 1],
    );
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_dhw;
        let gi_base = p * in_dhw;
        for od in 0..d_out {
            let d0_raw = (od * params.stride[0]) as i128 - params.padding[0] as i128;
            let d1_raw =
                (d0_raw + params.kernel_size[0] as i128).min((d_in + params.padding[0]) as i128);
            let d0 = d0_raw.max(0) as usize;
            let d1 = d1_raw.min(d_in as i128).max(0) as usize;
            for oh in 0..h_out {
                let h0_raw = (oh * params.stride[1]) as i128 - params.padding[1] as i128;
                let h1_raw = (h0_raw + params.kernel_size[1] as i128)
                    .min((h_in + params.padding[1]) as i128);
                let h0 = h0_raw.max(0) as usize;
                let h1 = h1_raw.min(h_in as i128).max(0) as usize;
                for ow in 0..w_out {
                    let w0_raw = (ow * params.stride[2]) as i128 - params.padding[2] as i128;
                    let w1_raw = (w0_raw + params.kernel_size[2] as i128)
                        .min((w_in + params.padding[2]) as i128);
                    let pool_size =
                        ((d1_raw - d0_raw) * (h1_raw - h0_raw) * (w1_raw - w0_raw)) as usize;
                    let w0 = w0_raw.max(0) as usize;
                    let w1 = w1_raw.min(w_in as i128).max(0) as usize;
                    if d0 >= d1 || h0 >= h1 || w0 >= w1 {
                        continue;
                    }
                    let denom = if params.count_include_pad {
                        pool_size
                    } else {
                        (d1 - d0) * (h1 - h0) * (w1 - w0)
                    };
                    let delta = go[go_base + (od * h_out + oh) * w_out + ow] / denom as f64;
                    for id in d0..d1 {
                        let d_off = gi_base + id * in_hw;
                        for ih in h0..h1 {
                            let h_off = d_off + ih * w_in;
                            for iw in w0..w1 {
                                grad_in[h_off + iw] += delta;
                            }
                        }
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_avg_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let [d_out, h_out, w_out] = output_size;
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let mut sum = 0.0f64;
                    for id in id0..id1 {
                        let d_off = in_base + id * in_hw;
                        for ih in ih0..ih1 {
                            let h_off = d_off + ih * w_in;
                            for iw in iw0..iw1 {
                                sum += xd[h_off + iw];
                            }
                        }
                    }
                    let count = (id1 - id0) * (ih1 - ih0) * (iw1 - iw0);
                    out[out_base + (od * h_out + oh) * w_out + ow] = sum / count as f64;
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_adaptive_avg_pool3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool3d_backward(&grad_out, in_shape, "adaptive_avg_pool3d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if grad_out.shape.checked_numel()? == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool3d_backward",
        )?);
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, d_in, h_in, w_in, d_out, h_out, w_out) = if in_shape.rank() == 4 {
        (
            in_d[0], in_d[1], in_d[2], in_d[3], go_d[1], go_d[2], go_d[3],
        )
    } else {
        (
            in_d[0] * in_d[1],
            in_d[2],
            in_d[3],
            in_d[4],
            go_d[2],
            go_d[3],
            go_d[4],
        )
    };
    let in_hw = h_in * w_in;
    let in_dhw = d_in * in_hw;
    let out_dhw = d_out * h_out * w_out;

    let go = materialize_f64(grad_out)?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let go_base = p * out_dhw;
        let gi_base = p * in_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let count = (id1 - id0) * (ih1 - ih0) * (iw1 - iw0);
                    let delta = go[go_base + (od * h_out + oh) * w_out + ow] / count as f64;
                    for id in id0..id1 {
                        let d_off = gi_base + id * in_hw;
                        for ih in ih0..ih1 {
                            let h_off = d_off + ih * w_in;
                            for iw in iw0..iw1 {
                                grad_in[h_off + iw] += delta;
                            }
                        }
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

pub(crate) fn run_adaptive_max_pool3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (dims[0] * dims[1], dims[2], dims[3], dims[4])
    };
    let in_hw = h_in * w_in;
    let in_dhw = checked_mul_all(&[d_in, h_in, w_in], "adaptive_max_pool3d spatial")?;
    if in_dhw > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
        )));
    }
    let [d_out, h_out, w_out] = output_size;
    let out_dhw = d_out * h_out * w_out;

    let xd = materialize_f64(x)?;
    let mut vals = vec![0.0f64; out_numel];
    let mut idxs = vec![0i32; out_numel];

    for p in 0..planes {
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;
        for od in 0..d_out {
            let id0 = adaptive_start(od, d_out, d_in);
            let id1 = adaptive_end(od, d_out, d_in);
            for oh in 0..h_out {
                let ih0 = adaptive_start(oh, h_out, h_in);
                let ih1 = adaptive_end(oh, h_out, h_in);
                for ow in 0..w_out {
                    let iw0 = adaptive_start(ow, w_out, w_in);
                    let iw1 = adaptive_end(ow, w_out, w_in);
                    let mut best_val = f64::NEG_INFINITY;
                    let mut best_idx = (id0 * in_hw + ih0 * w_in + iw0) as i32;
                    let mut first = true;
                    for id in id0..id1 {
                        let d_flat = id * in_hw;
                        for ih in ih0..ih1 {
                            let h_flat = d_flat + ih * w_in;
                            for iw in iw0..iw1 {
                                let flat_dhw = h_flat + iw;
                                let v = xd[in_base + flat_dhw];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat_dhw as i32;
                                    first = false;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                    vals[o_pos] = best_val;
                    idxs[o_pos] = best_idx;
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

// ============================================================================
// 6. MaxUnpool2d CPU Kernels (Forward & Backward)
// ============================================================================

pub(crate) fn run_max_unpool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    indices: TensorView<'_>,
    params: MaxUnpool2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_max_unpool2d(&x, &indices, params)?;
    let x_numel = x.shape.checked_numel()?;
    let out_numel = out_shape.checked_numel()?;
    if x_numel == 0 {
        return Ok((
            out_shape,
            pool.alloc_zeroed(checked_bytes(
                out_numel,
                x.dtype.byte_size(),
                "max_unpool2d",
            )?)?,
        ));
    }
    let dims = x.shape.dims();
    let out_d = out_shape.dims();
    let (planes, in_hw, out_hw) = if x.shape.rank() == 3 {
        (dims[0], dims[1] * dims[2], out_d[1] * out_d[2])
    } else {
        (dims[0] * dims[1], dims[2] * dims[3], out_d[2] * out_d[3])
    };
    if out_hw == 0 {
        return Err(FireError::OutOfBounds(
            "max_unpool2d index out of bounds for empty output spatial plane".into(),
        ));
    }

    let xd = materialize_f64(x)?;
    let idx = materialize_i64_indices(indices, "max_unpool2d")?;
    let mut out = vec![0.0f64; out_numel];

    for p in 0..planes {
        let in_base = p * in_hw;
        let out_base = p * out_hw;
        for i in 0..in_hw {
            let dst = idx[in_base + i];
            if dst < 0 || (dst as usize) >= out_hw {
                return Err(FireError::OutOfBounds(format!(
                    "max_unpool2d index {dst} out of bounds for H_out*W_out={out_hw}"
                )));
            }
            out[out_base + dst as usize] = xd[in_base + i];
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

pub(crate) fn run_max_unpool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    params: MaxUnpool2dParams,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
    let in_numel = in_shape.checked_numel()?;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let in_d = in_shape.dims();
    let out_d = out_shape.dims();
    let (planes, in_hw, out_hw) = if in_shape.rank() == 3 {
        (in_d[0], in_d[1] * in_d[2], out_d[1] * out_d[2])
    } else {
        (in_d[0] * in_d[1], in_d[2] * in_d[3], out_d[2] * out_d[3])
    };
    if out_hw == 0 {
        return Err(FireError::OutOfBounds(
            "max_unpool2d_backward index out of bounds for empty output spatial plane".into(),
        ));
    }

    let go = materialize_f64(grad_out)?;
    let idx = materialize_i64_indices(indices, "max_unpool2d_backward")?;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let in_base = p * in_hw;
        let out_base = p * out_hw;
        for i in 0..in_hw {
            let src = idx[in_base + i];
            if src < 0 || (src as usize) >= out_hw {
                return Err(FireError::OutOfBounds(format!(
                    "max_unpool2d_backward index {src} out of bounds for H_out*W_out={out_hw}"
                )));
            }
            grad_in[in_base + i] = go[out_base + src as usize];
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_pool, StorageBuffer};
    use fire_types::Strides;

    #[test]
    fn test_m6_max_pool3d_backward_zero_batch_large_spatial_no_overflow() {
        let pool = cpu_pool();
        let in_shape = Shape::new(&[0, 1, 1_000_000_000, 1_000_000_000, 1_000_000_000]);
        let go_shape = Shape::new(&[0, 1, 500_000_000, 500_000_000, 500_000_000]);
        let go_strides = Strides::contiguous(&go_shape);
        let go_buf = StorageBuffer::Cpu(pool.alloc_zeroed(0).unwrap());
        let idx_buf = StorageBuffer::Cpu(pool.alloc_zeroed(0).unwrap());
        let vgo = TensorView {
            buf: &go_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let vidx = TensorView {
            buf: &idx_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let out = run_max_pool3d_backward(pool, vgo, vidx, &in_shape, "max_pool3d_backward")
            .expect("zero-batch 5D max_pool3d_backward must not overflow");
        assert_eq!(out.as_slice().len(), 0);
    }

    #[test]
    fn test_minor5_gs_clip_with_grad_non_finite() {
        let (v_nan, g_nan) = gs_clip_with_grad(f64::NAN, 4);
        assert!(v_nan.is_nan());
        assert_eq!(g_nan, 0.0);

        let (v_pinf, g_pinf) = gs_clip_with_grad(f64::INFINITY, 4);
        assert_eq!(v_pinf, 3.0);
        assert_eq!(g_pinf, 0.0);

        let (v_ninf, g_ninf) = gs_clip_with_grad(f64::NEG_INFINITY, 4);
        assert_eq!(v_ninf, 0.0);
        assert_eq!(g_ninf, 0.0);
    }
}
