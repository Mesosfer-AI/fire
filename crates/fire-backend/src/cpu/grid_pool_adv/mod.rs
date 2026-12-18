//! CPU kernels and shared shape/contract validators for 4D/5D `affine_grid`,
//! `grid_sample` (forward + `grad_input` + `grad_grid`), 1D/3D pooling (`max_pool1d/3d`,
//! `avg_pool1d/3d`, `adaptive_avg/max_pool1d/3d`), and `max_unpool2d`.

mod grid_sample;
mod pool_nd;
#[cfg(test)]
mod tests;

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

pub(crate) use grid_sample::{
    run_affine_grid, run_affine_grid_backward, run_grid_sample, run_grid_sample_backward,
};
pub(crate) use pool_nd::{
    run_adaptive_avg_pool1d, run_adaptive_avg_pool1d_backward, run_adaptive_avg_pool3d,
    run_adaptive_avg_pool3d_backward, run_adaptive_max_pool1d, run_adaptive_max_pool3d,
    run_avg_pool1d, run_avg_pool1d_backward, run_avg_pool3d, run_avg_pool3d_backward,
    run_max_pool1d, run_max_pool1d_backward, run_max_pool3d, run_max_pool3d_backward,
    run_max_unpool2d, run_max_unpool2d_backward,
};

// Shared Internal Helpers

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

// Validators (Shared Across CPU, iGPU, and Meta)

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
