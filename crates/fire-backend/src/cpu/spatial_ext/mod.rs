//! CPU compute kernels, shape/contract validators, and unified CPU / OpenCL iGPU / Meta
//! dispatchers for extended spatial vision ops (`conv3d`, `conv_transpose1d/2d/3d`,
//! `adaptive_avg_pool2d`, `adaptive_max_pool2d`, `interpolate` across all 5 modes,
//! `unfold_im2col`, `fold_col2im`, `embedding_bag`) and CSR `SpMM` (`run_csr_spmm_dispatch`).

mod conv3d_transpose;
mod pool_interp_spmm;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at,
};
use crate::TensorView;

pub(crate) use conv3d_transpose::{cpu_conv3d, cpu_conv_transpose2d};
pub use conv3d_transpose::{
    run_conv3d, run_conv3d_backward, run_conv_transpose1d, run_conv_transpose1d_backward,
    run_conv_transpose2d, run_conv_transpose2d_backward, run_conv_transpose3d,
    run_conv_transpose3d_backward,
};
pub(crate) use pool_interp_spmm::cpu_csr_spmm;
pub use pool_interp_spmm::{
    run_adaptive_avg_pool2d, run_adaptive_avg_pool2d_backward, run_adaptive_max_pool2d,
    run_adaptive_max_pool2d_backward, run_csr_spmm_dispatch, run_embedding_bag,
    run_embedding_bag_backward, run_fold_col2im, run_interpolate, run_interpolate_backward,
    run_unfold_im2col,
};

// Public Parameter Structs & Enums

/// Parameters for 3D convolution (`conv3d`) matching PyTorch `torch.nn.functional.conv3d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv3dParams {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

impl Default for Conv3dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        }
    }
}

/// Parameters for 1D transposed convolution matching PyTorch `torch.nn.functional.conv_transpose1d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTranspose1dParams {
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for ConvTranspose1dParams {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// Parameters for 2D transposed convolution matching PyTorch `torch.nn.functional.conv_transpose2d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTranspose2dParams {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for ConvTranspose2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            output_padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// Parameters for 3D transposed convolution matching PyTorch `torch.nn.functional.conv_transpose3d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvTranspose3dParams {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

impl Default for ConvTranspose3dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            output_padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        }
    }
}

/// Interpolation resampling mode matching PyTorch `torch.nn.functional.interpolate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolateMode {
    Nearest,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
}

/// Reduction mode for `embedding_bag` matching PyTorch `torch.nn.functional.embedding_bag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbeddingBagMode {
    Sum,
    Mean,
    Max,
}

// Shared Internal Helpers

#[inline]
fn is_igpu_native_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

#[inline]
fn checked_mul_all(dims: &[usize], ctx: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: element count overflow")))
    })
}

#[inline]
pub(crate) fn checked_bytes(numel: usize, elem_size: usize, ctx: &str) -> FireResult<usize> {
    numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::InvalidArgument(format!("{ctx}: byte size overflow")))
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
    let numel = view.shape.numel();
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
            "{op_name} requires I32 or I64 index tensor, got {}",
            view.dtype
        )));
    }
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let idx = if view.is_contiguous() {
            view.offset
                .checked_add(flat)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?
        } else {
            view.strides.offset_for_flat(view.shape, view.offset, flat)
        };
        let v = match view.dtype {
            DType::I32 => i64::from(read_i32_at(bytes, idx)?),
            DType::I64 => read_i64_at(bytes, idx)?,
            _ => unreachable!(),
        };
        out.push(v);
    }
    Ok(out)
}

fn materialize_i32(view: TensorView<'_>, op_name: &str) -> FireResult<Vec<i32>> {
    if view.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name} requires I32 tensor, got {}",
            view.dtype
        )));
    }
    let buf = require_cpu_buf(&view)?;
    let bytes = buf.as_slice();
    let numel = view.shape.numel();
    let mut out = Vec::with_capacity(numel);
    for flat in 0..numel {
        let idx = if view.is_contiguous() {
            view.offset
                .checked_add(flat)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op_name}: offset overflow")))?
        } else {
            view.strides.offset_for_flat(view.shape, view.offset, flat)
        };
        out.push(read_i32_at(bytes, idx)?);
    }
    Ok(out)
}

fn f64_slice_to_cpu_buf(
    pool: &Arc<CpuSlabPool>,
    dtype: DType,
    vals: &[f64],
) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_bytes(vals.len(), dtype.byte_size(), "f64_slice_to_cpu_buf")?;
    let mut out = pool.alloc_zeroed(byte_len)?;
    if dtype == DType::F32 && is_aligned_4(&out) {
        let dst = out.as_f32_mut_slice();
        for (d, &v) in dst.iter_mut().zip(vals.iter()) {
            *d = v as f32;
        }
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        write_f64_at(dst, dtype, idx, v)?;
    }
    Ok(out)
}

fn i32_slice_to_cpu_buf(pool: &Arc<CpuSlabPool>, vals: &[i32]) -> FireResult<PooledCpuBuffer> {
    let byte_len = checked_bytes(vals.len(), 4, "i32_slice_to_cpu_buf")?;
    let mut out = pool.alloc_zeroed(byte_len)?;
    if is_aligned_4(&out) {
        out.as_i32_mut_slice().copy_from_slice(vals);
        return Ok(out);
    }
    let dst = out.as_mut_slice();
    for (idx, &v) in vals.iter().enumerate() {
        let start = idx * 4;
        dst[start..start + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn conv_out_dim(
    in_dim: usize,
    k: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    op_name: &str,
    axis_name: &str,
) -> FireResult<usize> {
    if in_dim == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimension {axis_name} must be > 0"
        )));
    }
    if k == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: kernel dimension {axis_name} must be > 0"
        )));
    }
    if stride == 0 || dilation == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: stride ({stride}) and dilation ({dilation}) must be >= 1"
        )));
    }
    let eff_k = dilation
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{op_name}: effective kernel overflow on {axis_name}"
            ))
        })?;
    let padded = padding
        .checked_mul(2)
        .and_then(|p2| in_dim.checked_add(p2))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name}: padded input overflow on {axis_name}"))
        })?;
    if padded < eff_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: calculated output size is <= 0 on {axis_name} (padded={padded} < effective_kernel={eff_k})"
        )));
    }
    ((padded - eff_k) / stride).checked_add(1).ok_or_else(|| {
        FireError::InvalidArgument(format!("{op_name}: output size overflow on {axis_name}"))
    })
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose_out_dim(
    in_dim: usize,
    k: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    op_name: &str,
    axis_name: &str,
) -> FireResult<usize> {
    if stride == 0 || dilation == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: stride ({stride}) and dilation ({dilation}) must be >= 1"
        )));
    }
    if output_padding >= stride && output_padding >= dilation {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: output_padding ({output_padding}) must be smaller than either stride ({stride}) or dilation ({dilation}) on {axis_name}"
        )));
    }
    if in_dim == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimension {axis_name} must be > 0"
        )));
    }
    if k == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: kernel dimension {axis_name} must be > 0"
        )));
    }
    let t1 = (in_dim as i128 - 1)
        .checked_mul(stride as i128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: stride overflow")))?;
    let t2 = 2i128
        .checked_mul(padding as i128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: padding overflow")))?;
    let t3 = (dilation as i128)
        .checked_mul(k as i128 - 1)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: dilation overflow")))?;
    let out_i128 = t1
        .checked_sub(t2)
        .and_then(|v| v.checked_add(t3))
        .and_then(|v| v.checked_add(output_padding as i128))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: output size overflow")))?;
    if out_i128 <= 0 || out_i128 > usize::MAX as i128 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: calculated output size ({out_i128}) is invalid on {axis_name}"
        )));
    }
    Ok(out_i128 as usize)
}

// Shared Validators (used by CPU, OpenCL iGPU, and Meta backends)

pub(crate) fn validate_conv3d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: Conv3dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv3d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv3d: input dtype {} does not match weight dtype {}",
            x.dtype, w.dtype
        )));
    }
    if x.shape.rank() != 5 || w.shape.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "conv3d expects 5D input [N, C_in, D, H, W] and 5D weight [C_out, C_in/groups, Kd, Kh, Kw], got {} and {}",
            x.shape, w.shape
        )));
    }
    if params.groups == 0 {
        return Err(FireError::InvalidArgument(
            "conv3d: groups must be >= 1".into(),
        ));
    }
    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out, w_c_in, kd, kh, kw) = (w_d[0], w_d[1], w_d[2], w_d[3], w_d[4]);

    let expected_c_in = w_c_in.checked_mul(params.groups).ok_or_else(|| {
        FireError::InvalidArgument("conv3d: groups * (C_in/groups) overflow".into())
    })?;
    if !c_out.is_multiple_of(params.groups) || c_in != expected_c_in {
        return Err(FireError::ShapeMismatch(format!(
            "conv3d channel/groups mismatch: input {}, weight {}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv3d: bias dtype {} does not match input dtype {}",
                b.dtype, x.dtype
            )));
        }
        if b.shape.rank() != 1 || b.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "conv3d: expected 1D bias of shape [{c_out}], got {}",
                b.shape
            )));
        }
    }
    let d_out = conv_out_dim(
        d_in,
        kd,
        params.stride[0],
        params.padding[0],
        params.dilation[0],
        "conv3d",
        "D",
    )?;
    let h_out = conv_out_dim(
        h_in,
        kh,
        params.stride[1],
        params.padding[1],
        params.dilation[1],
        "conv3d",
        "H",
    )?;
    let w_out = conv_out_dim(
        w_in,
        kw,
        params.stride[2],
        params.padding[2],
        params.dilation[2],
        "conv3d",
        "W",
    )?;
    let _ = checked_mul_all(&[n, c_out, d_out, h_out, w_out], "conv3d output")?;
    Ok(Shape::new(&[n, c_out, d_out, h_out, w_out]))
}

pub(crate) fn validate_conv3d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: Conv3dParams,
) -> FireResult<Shape> {
    let out_shape = validate_conv3d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv3d_backward: grad_out dtype {} does not match input dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "conv3d_backward: grad_out shape {} does not match expected output shape {}",
            grad_out.shape, out_shape
        )));
    }
    Ok(out_shape)
}

pub(crate) fn validate_conv_transpose1d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: ConvTranspose1dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv_transpose1d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose1d: input dtype {} does not match weight dtype {}",
            x.dtype, w.dtype
        )));
    }
    if x.shape.rank() != 3 || w.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose1d expects 3D input [N, C_in, L] and 3D weight [C_in, C_out/groups, K], got {} and {}",
            x.shape, w.shape
        )));
    }
    if params.groups == 0 {
        return Err(FireError::InvalidArgument(
            "conv_transpose1d: groups must be >= 1".into(),
        ));
    }
    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let (n, c_in, l_in) = (x_d[0], x_d[1], x_d[2]);
    let (w_c_in, c_out_g, k) = (w_d[0], w_d[1], w_d[2]);
    if !c_in.is_multiple_of(params.groups) || w_c_in != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose1d channel/groups mismatch: input {}, weight {}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    let c_out = c_out_g
        .checked_mul(params.groups)
        .ok_or_else(|| FireError::InvalidArgument("conv_transpose1d: C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv_transpose1d: bias dtype {} does not match input dtype {}",
                b.dtype, x.dtype
            )));
        }
        if b.shape.rank() != 1 || b.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "conv_transpose1d: expected 1D bias of shape [{c_out}], got {}",
                b.shape
            )));
        }
    }
    let l_out = conv_transpose_out_dim(
        l_in,
        k,
        params.stride,
        params.padding,
        params.output_padding,
        params.dilation,
        "conv_transpose1d",
        "L",
    )?;
    let _ = checked_mul_all(&[n, c_out, l_out], "conv_transpose1d output")?;
    Ok(Shape::new(&[n, c_out, l_out]))
}

pub(crate) fn validate_conv_transpose1d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: ConvTranspose1dParams,
) -> FireResult<Shape> {
    let out_shape = validate_conv_transpose1d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose1d_backward: grad_out dtype {} does not match input dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose1d_backward: grad_out shape {} does not match expected output shape {}",
            grad_out.shape, out_shape
        )));
    }
    Ok(out_shape)
}

pub(crate) fn validate_conv_transpose2d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: ConvTranspose2dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv_transpose2d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose2d: input dtype {} does not match weight dtype {}",
            x.dtype, w.dtype
        )));
    }
    if x.shape.rank() != 4 || w.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose2d expects 4D input [N, C_in, H, W] and 4D weight [C_in, C_out/groups, Kh, Kw], got {} and {}",
            x.shape, w.shape
        )));
    }
    if params.groups == 0 {
        return Err(FireError::InvalidArgument(
            "conv_transpose2d: groups must be >= 1".into(),
        ));
    }
    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (w_c_in, c_out_g, kh, kw) = (w_d[0], w_d[1], w_d[2], w_d[3]);
    if !c_in.is_multiple_of(params.groups) || w_c_in != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose2d channel/groups mismatch: input {}, weight {}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    let c_out = c_out_g
        .checked_mul(params.groups)
        .ok_or_else(|| FireError::InvalidArgument("conv_transpose2d: C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv_transpose2d: bias dtype {} does not match input dtype {}",
                b.dtype, x.dtype
            )));
        }
        if b.shape.rank() != 1 || b.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "conv_transpose2d: expected 1D bias of shape [{c_out}], got {}",
                b.shape
            )));
        }
    }
    let h_out = conv_transpose_out_dim(
        h_in,
        kh,
        params.stride[0],
        params.padding[0],
        params.output_padding[0],
        params.dilation[0],
        "conv_transpose2d",
        "H",
    )?;
    let w_out = conv_transpose_out_dim(
        w_in,
        kw,
        params.stride[1],
        params.padding[1],
        params.output_padding[1],
        params.dilation[1],
        "conv_transpose2d",
        "W",
    )?;
    let _ = checked_mul_all(&[n, c_out, h_out, w_out], "conv_transpose2d output")?;
    Ok(Shape::new(&[n, c_out, h_out, w_out]))
}

pub(crate) fn validate_conv_transpose2d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: ConvTranspose2dParams,
) -> FireResult<Shape> {
    let out_shape = validate_conv_transpose2d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose2d_backward: grad_out dtype {} does not match input dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose2d_backward: grad_out shape {} does not match expected output shape {}",
            grad_out.shape, out_shape
        )));
    }
    Ok(out_shape)
}

pub(crate) fn validate_conv_transpose3d(
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    params: ConvTranspose3dParams,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "conv_transpose3d")?;
    if x.dtype != w.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose3d: input dtype {} does not match weight dtype {}",
            x.dtype, w.dtype
        )));
    }
    if x.shape.rank() != 5 || w.shape.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose3d expects 5D input [N, C_in, D, H, W] and 5D weight [C_in, C_out/groups, Kd, Kh, Kw], got {} and {}",
            x.shape, w.shape
        )));
    }
    if params.groups == 0 {
        return Err(FireError::InvalidArgument(
            "conv_transpose3d: groups must be >= 1".into(),
        ));
    }
    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (w_c_in, c_out_g, kd, kh, kw) = (w_d[0], w_d[1], w_d[2], w_d[3], w_d[4]);
    if !c_in.is_multiple_of(params.groups) || w_c_in != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose3d channel/groups mismatch: input {}, weight {}, groups={}",
            x.shape, w.shape, params.groups
        )));
    }
    let c_out = c_out_g
        .checked_mul(params.groups)
        .ok_or_else(|| FireError::InvalidArgument("conv_transpose3d: C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "conv_transpose3d: bias dtype {} does not match input dtype {}",
                b.dtype, x.dtype
            )));
        }
        if b.shape.rank() != 1 || b.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "conv_transpose3d: expected 1D bias of shape [{c_out}], got {}",
                b.shape
            )));
        }
    }
    let d_out = conv_transpose_out_dim(
        d_in,
        kd,
        params.stride[0],
        params.padding[0],
        params.output_padding[0],
        params.dilation[0],
        "conv_transpose3d",
        "D",
    )?;
    let h_out = conv_transpose_out_dim(
        h_in,
        kh,
        params.stride[1],
        params.padding[1],
        params.output_padding[1],
        params.dilation[1],
        "conv_transpose3d",
        "H",
    )?;
    let w_out = conv_transpose_out_dim(
        w_in,
        kw,
        params.stride[2],
        params.padding[2],
        params.output_padding[2],
        params.dilation[2],
        "conv_transpose3d",
        "W",
    )?;
    let _ = checked_mul_all(&[n, c_out, d_out, h_out, w_out], "conv_transpose3d output")?;
    Ok(Shape::new(&[n, c_out, d_out, h_out, w_out]))
}

pub(crate) fn validate_conv_transpose3d_backward(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    w: &TensorView<'_>,
    params: ConvTranspose3dParams,
) -> FireResult<Shape> {
    let out_shape = validate_conv_transpose3d(x, w, None, params)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_transpose3d_backward: grad_out dtype {} does not match input dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "conv_transpose3d_backward: grad_out shape {} does not match expected output shape {}",
            grad_out.shape, out_shape
        )));
    }
    Ok(out_shape)
}

pub(crate) fn validate_adaptive_pool2d(
    x: &TensorView<'_>,
    output_size: [usize; 2],
    op_name: &str,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, op_name)?;
    let rank = x.shape.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
            x.shape
        )));
    }
    let dims = x.shape.dims();
    let (h, w) = if rank == 3 {
        (dims[1], dims[2])
    } else {
        (dims[2], dims[3])
    };
    if h == 0 || w == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimensions H ({h}) and W ({w}) must be > 0"
        )));
    }
    if rank == 3 {
        let _ = checked_mul_all(&[dims[0], output_size[0], output_size[1]], op_name)?;
        Ok(Shape::new(&[dims[0], output_size[0], output_size[1]]))
    } else {
        let _ = checked_mul_all(&[dims[0], dims[1], output_size[0], output_size[1]], op_name)?;
        Ok(Shape::new(&[
            dims[0],
            dims[1],
            output_size[0],
            output_size[1],
        ]))
    }
}

pub(crate) fn validate_adaptive_pool2d_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, op_name)?;
    let rank = in_shape.rank();
    if (rank != 3 && rank != 4) || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: incompatible input shape {} and grad_out shape {}",
            in_shape, grad_out.shape
        )));
    }
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (h, w) = if rank == 3 {
        if in_d[0] != go_d[0] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: channel mismatch {} vs {}",
                in_shape, grad_out.shape
            )));
        }
        (in_d[1], in_d[2])
    } else {
        if in_d[0] != go_d[0] || in_d[1] != go_d[1] {
            return Err(FireError::ShapeMismatch(format!(
                "{op_name}: batch/channel mismatch {} vs {}",
                in_shape, grad_out.shape
            )));
        }
        (in_d[2], in_d[3])
    };
    if h == 0 || w == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input spatial dimensions H ({h}) and W ({w}) must be > 0"
        )));
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

pub(crate) fn validate_adaptive_max_pool2d_backward(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<()> {
    validate_adaptive_pool2d_backward(grad_out, in_shape, "adaptive_max_pool2d_backward")?;
    if indices.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "adaptive_max_pool2d_backward requires I32 indices, got {}",
            indices.dtype
        )));
    }
    if indices.shape != grad_out.shape {
        return Err(FireError::ShapeMismatch(format!(
            "adaptive_max_pool2d_backward: indices shape {} does not match grad_out shape {}",
            indices.shape, grad_out.shape
        )));
    }
    Ok(())
}

pub(crate) fn validate_interpolate(
    x: &TensorView<'_>,
    out_spatial: &[usize],
    mode: InterpolateMode,
) -> FireResult<Shape> {
    ensure_float_dtype(x.dtype, "interpolate")?;
    let rank = x.shape.rank();
    let valid_rank = match mode {
        InterpolateMode::Nearest => matches!(rank, 3..=5),
        InterpolateMode::Linear => rank == 3,
        InterpolateMode::Bilinear | InterpolateMode::Bicubic => rank == 4,
        InterpolateMode::Trilinear => rank == 5,
    };
    if !valid_rank {
        return Err(FireError::ShapeMismatch(format!(
            "interpolate({mode:?}): unsupported input rank {rank} for shape {}",
            x.shape
        )));
    }
    let spatial_dims = rank - 2;
    if out_spatial.len() != spatial_dims {
        return Err(FireError::InvalidArgument(format!(
            "interpolate({mode:?}): expected {spatial_dims} spatial output sizes, got {}",
            out_spatial.len()
        )));
    }
    let dims = x.shape.dims();
    for &d in &dims[2..] {
        if d == 0 {
            return Err(FireError::InvalidArgument(format!(
                "interpolate({mode:?}): input spatial sizes must be > 0, got {}",
                x.shape
            )));
        }
    }
    for &d in out_spatial {
        if d == 0 {
            return Err(FireError::InvalidArgument(format!(
                "interpolate({mode:?}): output spatial sizes must be > 0, got {out_spatial:?}"
            )));
        }
    }
    let mut out_dims = Vec::with_capacity(rank);
    out_dims.push(dims[0]);
    out_dims.push(dims[1]);
    out_dims.extend_from_slice(out_spatial);
    let _ = checked_mul_all(&out_dims, "interpolate output")?;
    Ok(Shape::new(&out_dims))
}

pub(crate) fn validate_interpolate_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    mode: InterpolateMode,
) -> FireResult<()> {
    ensure_float_dtype(grad_out.dtype, "interpolate_backward")?;
    let rank = in_shape.rank();
    let valid_rank = match mode {
        InterpolateMode::Nearest => matches!(rank, 3..=5),
        InterpolateMode::Linear => rank == 3,
        InterpolateMode::Bilinear | InterpolateMode::Bicubic => rank == 4,
        InterpolateMode::Trilinear => rank == 5,
    };
    if !valid_rank || grad_out.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "interpolate_backward({mode:?}): incompatible input shape {} and grad_out shape {}",
            in_shape, grad_out.shape
        )));
    }
    if grad_out.shape.dims()[0..2] != in_shape.dims()[0..2] {
        return Err(FireError::ShapeMismatch(format!(
            "interpolate_backward({mode:?}): batch/channel mismatch {} vs {}",
            in_shape, grad_out.shape
        )));
    }
    for &d in &in_shape.dims()[2..] {
        if d == 0 {
            return Err(FireError::InvalidArgument(format!(
                "interpolate_backward({mode:?}): input spatial dims must be > 0, got {in_shape}"
            )));
        }
    }
    for &d in &grad_out.shape.dims()[2..] {
        if d == 0 {
            return Err(FireError::InvalidArgument(format!(
                "interpolate_backward({mode:?}): grad_out spatial dims must be > 0, got {}",
                grad_out.shape
            )));
        }
    }
    let _ = in_shape.checked_numel()?;
    let _ = grad_out.shape.checked_numel()?;
    Ok(())
}

pub(crate) fn validate_unfold_im2col(
    x: &TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, usize, usize)> {
    ensure_float_dtype(x.dtype, "unfold_im2col")?;
    let rank = x.shape.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "unfold_im2col expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
            x.shape
        )));
    }
    let dims = x.shape.dims();
    let (c, h, w) = if rank == 4 {
        (dims[1], dims[2], dims[3])
    } else {
        (dims[0], dims[1], dims[2])
    };
    let h_out = conv_out_dim(
        h,
        kernel_size[0],
        stride[0],
        padding[0],
        dilation[0],
        "unfold_im2col",
        "H",
    )?;
    let w_out = conv_out_dim(
        w,
        kernel_size[1],
        stride[1],
        padding[1],
        dilation[1],
        "unfold_im2col",
        "W",
    )?;
    let kk = kernel_size[0]
        .checked_mul(kernel_size[1])
        .ok_or_else(|| FireError::InvalidArgument("unfold_im2col: kernel area overflow".into()))?;
    let col_ch = c.checked_mul(kk).ok_or_else(|| {
        FireError::InvalidArgument("unfold_im2col: channel*kernel overflow".into())
    })?;
    let l = h_out
        .checked_mul(w_out)
        .ok_or_else(|| FireError::InvalidArgument("unfold_im2col: output L overflow".into()))?;
    let out_shape = if rank == 4 {
        let _ = checked_mul_all(&[dims[0], col_ch, l], "unfold_im2col output")?;
        Shape::new(&[dims[0], col_ch, l])
    } else {
        let _ = checked_mul_all(&[col_ch, l], "unfold_im2col output")?;
        Shape::new(&[col_ch, l])
    };
    Ok((out_shape, h_out, w_out))
}

pub(crate) fn validate_fold_col2im(
    x: &TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, usize, usize)> {
    ensure_float_dtype(x.dtype, "fold_col2im")?;
    let rank = x.shape.rank();
    if rank != 2 && rank != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "fold_col2im expects 2D [C*kH*kW, L] or 3D [N, C*kH*kW, L] input, got {}",
            x.shape
        )));
    }
    let h_out = conv_out_dim(
        output_size[0],
        kernel_size[0],
        stride[0],
        padding[0],
        dilation[0],
        "fold_col2im",
        "H",
    )?;
    let w_out = conv_out_dim(
        output_size[1],
        kernel_size[1],
        stride[1],
        padding[1],
        dilation[1],
        "fold_col2im",
        "W",
    )?;
    let expected_l = h_out
        .checked_mul(w_out)
        .ok_or_else(|| FireError::InvalidArgument("fold_col2im: expected L overflow".into()))?;
    let kk = kernel_size[0]
        .checked_mul(kernel_size[1])
        .ok_or_else(|| FireError::InvalidArgument("fold_col2im: kernel area overflow".into()))?;

    let dims = x.shape.dims();
    let (col_ch, l) = if rank == 3 {
        (dims[1], dims[2])
    } else {
        (dims[0], dims[1])
    };
    if !col_ch.is_multiple_of(kk) {
        return Err(FireError::ShapeMismatch(format!(
            "fold_col2im: input channel dim ({col_ch}) must be divisible by kH*kW ({kk})"
        )));
    }
    if l != expected_l {
        return Err(FireError::ShapeMismatch(format!(
            "fold_col2im: input L ({l}) does not match expected sliding blocks ({expected_l}) for output_size={output_size:?}"
        )));
    }
    let c = col_ch / kk;
    let out_shape = if rank == 3 {
        let _ = checked_mul_all(
            &[dims[0], c, output_size[0], output_size[1]],
            "fold_col2im output",
        )?;
        Shape::new(&[dims[0], c, output_size[0], output_size[1]])
    } else {
        let _ = checked_mul_all(&[c, output_size[0], output_size[1]], "fold_col2im output")?;
        Shape::new(&[c, output_size[0], output_size[1]])
    };
    Ok((out_shape, h_out, w_out))
}

pub(crate) fn validate_embedding_bag_args(
    weight: &TensorView<'_>,
    indices: &TensorView<'_>,
    offsets: Option<&TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<&TensorView<'_>>,
    padding_idx: Option<i64>,
) -> FireResult<(Shape, Option<usize>, usize, usize, bool)> {
    ensure_float_dtype(weight.dtype, "embedding_bag")?;
    if weight.shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "embedding_bag expects 2D weight [V, D], got {}",
            weight.shape
        )));
    }
    if !matches!(indices.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "embedding_bag indices must be I32 or I64, got {}",
            indices.dtype
        )));
    }
    let v = weight.shape.dims()[0];
    let d = weight.shape.dims()[1];

    let (num_bags, fixed_bag_len, is_2d) = match indices.shape.rank() {
        2 => {
            if offsets.is_some() {
                return Err(FireError::InvalidArgument(
                    "embedding_bag: offsets must be None when indices is 2D".into(),
                ));
            }
            (indices.shape.dims()[0], indices.shape.dims()[1], true)
        }
        1 => {
            let ov = offsets.ok_or_else(|| {
                FireError::InvalidArgument(
                    "embedding_bag: offsets must be provided when indices is 1D".into(),
                )
            })?;
            if !matches!(ov.dtype, DType::I32 | DType::I64) {
                return Err(FireError::DTypeMismatch(format!(
                    "embedding_bag offsets must be I32 or I64, got {}",
                    ov.dtype
                )));
            }
            if ov.shape.rank() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "embedding_bag expects 1D offsets, got {}",
                    ov.shape
                )));
            }
            let nb = ov.shape.dims()[0];
            if nb == 0 && indices.shape.numel() > 0 {
                return Err(FireError::InvalidArgument(
                    "embedding_bag: offsets cannot be empty when indices is non-empty".into(),
                ));
            }
            (nb, 0, false)
        }
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag expects 1D or 2D indices, got rank {r} ({})",
                indices.shape
            )));
        }
    };

    if let Some(psw) = per_sample_weights {
        if mode != EmbeddingBagMode::Sum {
            return Err(FireError::InvalidArgument(format!(
                "embedding_bag: per_sample_weights is only supported in Sum mode, got {mode:?}"
            )));
        }
        if psw.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_bag: per_sample_weights dtype {} does not match weight dtype {}",
                psw.dtype, weight.dtype
            )));
        }
        if psw.shape != indices.shape {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag: per_sample_weights shape {} must match indices shape {}",
                psw.shape, indices.shape
            )));
        }
    }

    let resolved_pad = match padding_idx {
        Some(pidx) => {
            let v_i64 = i64::try_from(v).map_err(|_| {
                FireError::InvalidArgument("embedding_bag: vocab size overflows i64".into())
            })?;
            if pidx < -v_i64 || pidx >= v_i64 {
                return Err(FireError::InvalidArgument(format!(
                    "embedding_bag: padding_idx ({pidx}) out of range [-{v_i64}, {v_i64})"
                )));
            }
            let norm = if pidx < 0 { pidx + v_i64 } else { pidx };
            Some(norm as usize)
        }
        None => None,
    };

    let _ = checked_mul_all(&[num_bags, d], "embedding_bag output")?;
    Ok((
        Shape::new(&[num_bags, d]),
        resolved_pad,
        num_bags,
        fixed_bag_len,
        is_2d,
    ))
}

pub(crate) fn validate_csr_spmm(
    crow: &TensorView<'_>,
    col: &TensorView<'_>,
    values: &TensorView<'_>,
    dense_b: &TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(values.dtype, "csr_spmm")?;
    if dense_b.dtype != values.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "csr_spmm: values dtype {} does not match dense_b dtype {}",
            values.dtype, dense_b.dtype
        )));
    }
    if !matches!(crow.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "csr_spmm: crow_indices must be I32 or I64, got {}",
            crow.dtype
        )));
    }
    if !matches!(col.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "csr_spmm: col_indices must be I32 or I64, got {}",
            col.dtype
        )));
    }
    let expected_crow = m
        .checked_add(1)
        .ok_or_else(|| FireError::InvalidArgument("csr_spmm: m + 1 overflow".into()))?;
    if crow.shape.rank() != 1 || crow.shape.dims()[0] != expected_crow {
        return Err(FireError::ShapeMismatch(format!(
            "csr_spmm: expected crow_indices shape [{expected_crow}], got {}",
            crow.shape
        )));
    }
    if col.shape.rank() != 1
        || values.shape.rank() != 1
        || col.shape.dims()[0] != values.shape.dims()[0]
    {
        return Err(FireError::ShapeMismatch(format!(
            "csr_spmm: col_indices {} and values {} must be 1D with identical nnz",
            col.shape, values.shape
        )));
    }
    if dense_b.shape.rank() != 2 || dense_b.shape.dims() != [k, n] {
        return Err(FireError::ShapeMismatch(format!(
            "csr_spmm: expected dense_b shape [{k}, {n}], got {}",
            dense_b.shape
        )));
    }
    let _ = checked_mul_all(&[m, n], "csr_spmm output")?;
    Ok(Shape::new(&[m, n]))
}
