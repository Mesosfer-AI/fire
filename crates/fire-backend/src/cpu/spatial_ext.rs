//! CPU compute kernels, shape/contract validators, and unified CPU / OpenCL iGPU / Meta
//! dispatchers for Wave 8 extended spatial vision ops (`conv3d`, `conv_transpose1d/2d/3d`,
//! `adaptive_avg_pool2d`, `adaptive_max_pool2d`, `interpolate` across all 5 modes,
//! `unfold_im2col`, `fold_col2im`, `embedding_bag`) and CSR `SpMM` (`run_csr_spmm_dispatch`).

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::{
    ensure_float_dtype, is_aligned_4, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at,
};
use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_opt_pair,
    run_discrete_gpu_host_fallback_pair_opt, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_shaped_pair, run_discrete_gpu_host_fallback_with,
    upload_to_discrete_gpu,
};
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

// ============================================================================
// Public Parameter Structs & Enums
// ============================================================================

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

// ============================================================================
// Shared Internal Helpers
// ============================================================================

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

// ============================================================================
// Shared Validators (used by CPU, OpenCL iGPU, and Meta backends)
// ============================================================================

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

// ============================================================================
// CPU Kernels: Conv3d & ConvTranspose1d/2d/3d
// ============================================================================

pub(crate) fn cpu_conv3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_dims = x.shape.dims();
    let w_dims = w.shape.dims();
    let o_dims = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
    let (c_out, c_in_g, kd, kh, kw) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
    let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
    let c_out_g = c_out / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut out = vec![0.0f64; out_numel];
    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                let b_val = bd.as_ref().map_or(0.0, |b| b[oc]);
                let o_c = o_n + oc * dhw_out;
                let w_oc = oc * c_in_g * k_dhw;
                for od in 0..d_out {
                    let o_d = o_c + od * hw_out;
                    for oh in 0..h_out {
                        let o_h = o_d + oh * w_out;
                        for ow in 0..w_out {
                            let mut acc = b_val;
                            for icl in 0..c_in_g {
                                let ic = g * c_in_g + icl;
                                let x_c = x_n + ic * dhw_in;
                                let w_c = w_oc + icl * k_dhw;
                                for tkd in 0..kd {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    let x_d = x_c + (id as usize) * hw_in;
                                    let w_d = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        let x_h = x_d + (ih as usize) * w_in;
                                        let w_h = w_d + tkh * kw;
                                        for tkw in 0..kw {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            acc += xd[x_h + iw as usize] * wd[w_h + tkw];
                                        }
                                    }
                                }
                            }
                            out[o_h + ow] = acc;
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_grad_bias(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    n: usize,
    c_out: usize,
    spatial: usize,
) -> FireResult<PooledCpuBuffer> {
    let go = materialize_f64(grad_out)?;
    let mut gb = vec![0.0f64; c_out];
    for batch in 0..n {
        for (oc, gbo) in gb.iter_mut().enumerate() {
            let base = (batch * c_out + oc) * spatial;
            *gbo += go[base..base + spatial].iter().sum::<f64>();
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gb)
}

fn cpu_conv3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
        let gw = pool.alloc_zeroed(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(c_out, elem_size, "conv3d_backward gb")?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_dims = x.shape.dims();
    let w_dims = w.shape.dims();
    let o_dims = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
    let (c_in_g, kd, kh, kw) = (w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
    let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
    let c_out_g = c_out / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                let o_c = o_n + oc * dhw_out;
                let w_oc = oc * c_in_g * k_dhw;
                for od in 0..d_out {
                    let o_d = o_c + od * hw_out;
                    for oh in 0..h_out {
                        let o_h = o_d + oh * w_out;
                        for ow in 0..w_out {
                            let gv = go[o_h + ow];
                            if has_bias {
                                gb[oc] += gv;
                            }
                            for icl in 0..c_in_g {
                                let ic = g * c_in_g + icl;
                                let x_c = x_n + ic * dhw_in;
                                let w_c = w_oc + icl * k_dhw;
                                for tkd in 0..kd {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    let x_d = x_c + (id as usize) * hw_in;
                                    let w_d = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        let x_h = x_d + (ih as usize) * w_in;
                                        let w_h = w_d + tkh * kw;
                                        for tkw in 0..kw {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            let xi = x_h + iw as usize;
                                            let wi = w_h + tkw;
                                            gx[xi] += gv * wd[wi];
                                            gw[wi] += gv * xd[xi];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

fn cpu_conv_transpose1d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose1dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let (n, c_in, l_in) = (x.shape.dims()[0], x.shape.dims()[1], x.shape.dims()[2]);
    let (c_out_g, k) = (w.shape.dims()[1], w.shape.dims()[2]);
    let (c_out, l_out) = (out_shape.dims()[1], out_shape.dims()[2]);
    let c_in_g = c_in / params.groups;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * l_out;
                out[base..base + l_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * l_in;
        let o_n = batch * c_out * l_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * l_in;
                let w_ic = ic * c_out_g * k;
                for il in 0..l_in {
                    let xv = xd[x_c + il];
                    for ocl in 0..c_out_g {
                        let oc = g * c_out_g + ocl;
                        let o_c = o_n + oc * l_out;
                        let w_c = w_ic + ocl * k;
                        for tk in 0..k {
                            let ol = (il * params.stride + tk * params.dilation) as isize
                                - params.padding as isize;
                            if ol >= 0 && ol < l_out as isize {
                                out[o_c + ol as usize] += xv * wd[w_c + tk];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose1d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose1dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose1d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose1d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose1d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let (n, c_in, l_in) = (x.shape.dims()[0], x.shape.dims()[1], x.shape.dims()[2]);
    let (c_out_g, k) = (w.shape.dims()[1], w.shape.dims()[2]);
    let l_out = out_shape.dims()[2];
    let c_in_g = c_in / params.groups;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * l_out;
                *gbo += go[base..base + l_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * l_in;
        let o_n = batch * c_out * l_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * l_in;
                let w_ic = ic * c_out_g * k;
                for il in 0..l_in {
                    let xi = x_c + il;
                    let xv = xd[xi];
                    let mut gxv = 0.0f64;
                    for ocl in 0..c_out_g {
                        let oc = g * c_out_g + ocl;
                        let o_c = o_n + oc * l_out;
                        let w_c = w_ic + ocl * k;
                        for tk in 0..k {
                            let ol = (il * params.stride + tk * params.dilation) as isize
                                - params.padding as isize;
                            if ol >= 0 && ol < l_out as isize {
                                let gv = go[o_c + ol as usize];
                                let wi = w_c + tk;
                                gxv += gv * wd[wi];
                                gw[wi] += gv * xv;
                            }
                        }
                    }
                    gx[xi] = gxv;
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

pub(crate) fn cpu_conv_transpose2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose2dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (c_out_g, kh, kw) = (w_d[1], w_d[2], w_d[3]);
    let (c_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * hw_out;
                out[base..base + hw_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * hw_in;
        let o_n = batch * c_out * hw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * hw_in;
                let w_ic = ic * c_out_g * k_hw;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let xv = xd[x_c + ih * w_in + iw];
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let o_c = o_n + oc * hw_out;
                            let w_c = w_ic + ocl * k_hw;
                            for tkh in 0..kh {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || oh >= h_out as isize {
                                    continue;
                                }
                                let o_h = o_c + (oh as usize) * w_out;
                                let w_h = w_c + tkh * kw;
                                for tkw in 0..kw {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow >= 0 && ow < w_out as isize {
                                        out[o_h + ow as usize] += xv * wd[w_h + tkw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose2d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose2d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose2d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (c_out_g, kh, kw) = (w_d[1], w_d[2], w_d[3]);
    let (h_out, w_out) = (o_d[2], o_d[3]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let k_hw = kh * kw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * hw_out;
                *gbo += go[base..base + hw_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * hw_in;
        let o_n = batch * c_out * hw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * hw_in;
                let w_ic = ic * c_out_g * k_hw;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let xi = x_c + ih * w_in + iw;
                        let xv = xd[xi];
                        let mut gxv = 0.0f64;
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let o_c = o_n + oc * hw_out;
                            let w_c = w_ic + ocl * k_hw;
                            for tkh in 0..kh {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || oh >= h_out as isize {
                                    continue;
                                }
                                let o_h = o_c + (oh as usize) * w_out;
                                let w_h = w_c + tkh * kw;
                                for tkw in 0..kw {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow >= 0 && ow < w_out as isize {
                                        let gv = go[o_h + ow as usize];
                                        let wi = w_h + tkw;
                                        gxv += gv * wd[wi];
                                        gw[wi] += gv * xv;
                                    }
                                }
                            }
                        }
                        gx[xi] = gxv;
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

fn cpu_conv_transpose3d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose3dParams,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;
    let bd = bias.map(materialize_f64).transpose()?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out_g, kd, kh, kw) = (w_d[1], w_d[2], w_d[3], w_d[4]);
    let (c_out, d_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3], o_d[4]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut out = vec![0.0f64; out_numel];
    if let Some(ref b) = bd {
        for batch in 0..n {
            for (oc, &bv) in b.iter().enumerate() {
                let base = (batch * c_out + oc) * dhw_out;
                out[base..base + dhw_out].fill(bv);
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * dhw_in;
                let w_ic = ic * c_out_g * k_dhw;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let xv = xd[x_c + id * hw_in + ih * w_in + iw];
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let o_c = o_n + oc * dhw_out;
                                let w_c = w_ic + ocl * k_dhw;
                                for tkd in 0..kd {
                                    let od = (id * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if od < 0 || od >= d_out as isize {
                                        continue;
                                    }
                                    let o_d_off = o_c + (od as usize) * hw_out;
                                    let w_d_off = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let oh = (ih * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if oh < 0 || oh >= h_out as isize {
                                            continue;
                                        }
                                        let o_h_off = o_d_off + (oh as usize) * w_out;
                                        let w_h_off = w_d_off + tkh * kw;
                                        for tkw in 0..kw {
                                            let ow = (iw * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if ow >= 0 && ow < w_out as isize {
                                                out[o_h_off + ow as usize] +=
                                                    xv * wd[w_h_off + tkw];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_conv_transpose3d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose3dParams,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;
    let x_numel = x.shape.checked_numel()?;
    let w_numel = w.shape.checked_numel()?;
    let go_numel = grad_out.shape.checked_numel()?;
    let c_out = out_shape.dims()[1];
    let elem_size = x.dtype.byte_size();
    if go_numel == 0 || x_numel == 0 || w_numel == 0 {
        let gx = pool.alloc_zeroed(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose3d_backward gx",
        )?)?;
        let gw = pool.alloc_zeroed(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose3d_backward gw",
        )?)?;
        let gb = if has_bias {
            if go_numel == 0 {
                Some(pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose3d_backward gb",
                )?)?)
            } else {
                let n = out_shape.dims()[0];
                let spatial = go_numel / (n * c_out);
                Some(cpu_conv_grad_bias(pool, grad_out, n, c_out, spatial)?)
            }
        } else {
            None
        };
        return Ok((gx, gw, gb));
    }

    let go = materialize_f64(grad_out)?;
    let xd = materialize_f64(x)?;
    let wd = materialize_f64(w)?;

    let x_d = x.shape.dims();
    let w_d = w.shape.dims();
    let o_d = out_shape.dims();
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out_g, kd, kh, kw) = (w_d[1], w_d[2], w_d[3], w_d[4]);
    let (d_out, h_out, w_out) = (o_d[2], o_d[3], o_d[4]);
    let c_in_g = c_in / params.groups;

    let hw_in = h_in * w_in;
    let dhw_in = d_in * hw_in;
    let hw_out = h_out * w_out;
    let dhw_out = d_out * hw_out;
    let k_hw = kh * kw;
    let k_dhw = kd * k_hw;

    let mut gx = vec![0.0f64; x_numel];
    let mut gw = vec![0.0f64; w_numel];
    let mut gb = if has_bias {
        vec![0.0f64; c_out]
    } else {
        Vec::new()
    };

    if has_bias {
        for batch in 0..n {
            for (oc, gbo) in gb.iter_mut().enumerate() {
                let base = (batch * c_out + oc) * dhw_out;
                *gbo += go[base..base + dhw_out].iter().sum::<f64>();
            }
        }
    }

    for batch in 0..n {
        let x_n = batch * c_in * dhw_in;
        let o_n = batch * c_out * dhw_out;
        for g in 0..params.groups {
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                let x_c = x_n + ic * dhw_in;
                let w_ic = ic * c_out_g * k_dhw;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let xi = x_c + id * hw_in + ih * w_in + iw;
                            let xv = xd[xi];
                            let mut gxv = 0.0f64;
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let o_c = o_n + oc * dhw_out;
                                let w_c = w_ic + ocl * k_dhw;
                                for tkd in 0..kd {
                                    let od = (id * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if od < 0 || od >= d_out as isize {
                                        continue;
                                    }
                                    let o_d_off = o_c + (od as usize) * hw_out;
                                    let w_d_off = w_c + tkd * k_hw;
                                    for tkh in 0..kh {
                                        let oh = (ih * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if oh < 0 || oh >= h_out as isize {
                                            continue;
                                        }
                                        let o_h_off = o_d_off + (oh as usize) * w_out;
                                        let w_h_off = w_d_off + tkh * kw;
                                        for tkw in 0..kw {
                                            let ow = (iw * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if ow >= 0 && ow < w_out as isize {
                                                let gv = go[o_h_off + ow as usize];
                                                let wi = w_h_off + tkw;
                                                gxv += gv * wd[wi];
                                                gw[wi] += gv * xv;
                                            }
                                        }
                                    }
                                }
                            }
                            gx[xi] = gxv;
                        }
                    }
                }
            }
        }
    }

    let gx_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gx)?;
    let gw_buf = f64_slice_to_cpu_buf(pool, x.dtype, &gw)?;
    let gb_buf = if has_bias {
        Some(f64_slice_to_cpu_buf(pool, x.dtype, &gb)?)
    } else {
        None
    };
    Ok((gx_buf, gw_buf, gb_buf))
}

// ============================================================================
// CPU Kernels: Adaptive Avg/Max Pool 2D
// ============================================================================

#[inline]
fn adaptive_start(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 * in_sz as u128) / out_sz as u128) as usize
}

#[inline]
fn adaptive_end(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 + 1) * in_sz as u128).div_ceil(out_sz as u128) as usize
}

fn cpu_adaptive_avg_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let (planes, h, w) = if x.shape.rank() == 3 {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[0] * dims[1], dims[2], dims[3])
    };
    let [h_out, w_out] = output_size;
    let hw_in = h * w;
    let hw_out = h_out * w_out;

    let mut out = vec![0.0f64; total];
    for p in 0..planes {
        let x_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let mut sum = 0.0f64;
                for ih in ih0..ih1 {
                    let row = x_p + ih * w;
                    for iw in iw0..iw1 {
                        sum += xd[row + iw];
                    }
                }
                let denom = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                out[o_p + oh * w_out + ow] = sum / denom;
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_adaptive_avg_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
    let in_numel = in_shape.checked_numel()?;
    if in_numel == 0 || grad_out.shape.numel() == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool2d_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (planes, h, w, h_out, w_out) = if in_shape.rank() == 3 {
        (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
    } else {
        (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
    };
    let hw_in = h * w;
    let hw_out = h_out * w_out;
    let mut gi = vec![0.0f64; in_numel];
    for p in 0..planes {
        let g_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let denom = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                let delta = go[o_p + oh * w_out + ow] / denom;
                for ih in ih0..ih1 {
                    let row = g_p + ih * w;
                    for iw in iw0..iw1 {
                        gi[row + iw] += delta;
                    }
                }
            }
        }
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

fn cpu_adaptive_max_pool2d(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }
    let dims = x.shape.dims();
    let (planes, h, w) = if x.shape.rank() == 3 {
        (dims[0], dims[1], dims[2])
    } else {
        (dims[0] * dims[1], dims[2], dims[3])
    };
    let hw_in = h
        .checked_mul(w)
        .ok_or_else(|| FireError::InvalidArgument("adaptive_max_pool2d: H*W overflow".into()))?;
    if hw_in > i32::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "adaptive_max_pool2d spatial area {hw_in} exceeds i32::MAX"
        )));
    }
    let xd = materialize_f64(x)?;
    let [h_out, w_out] = output_size;
    let hw_out = h_out * w_out;

    let mut vals = vec![0.0f64; total];
    let mut idxs = vec![0i32; total];
    for p in 0..planes {
        let x_p = p * hw_in;
        let o_p = p * hw_out;
        for oh in 0..h_out {
            let ih0 = adaptive_start(oh, h, h_out);
            let ih1 = adaptive_end(oh, h, h_out);
            for ow in 0..w_out {
                let iw0 = adaptive_start(ow, w, w_out);
                let iw1 = adaptive_end(ow, w, w_out);
                let mut best_val = f64::NEG_INFINITY;
                let mut best_idx = -1i32;
                let mut stop_nan = false;
                for ih in ih0..ih1 {
                    if stop_nan {
                        break;
                    }
                    let row = x_p + ih * w;
                    for iw in iw0..iw1 {
                        let v = xd[row + iw];
                        let flat_hw = (ih * w + iw) as i32;
                        if best_idx < 0 || v.is_nan() {
                            best_val = v;
                            best_idx = flat_hw;
                            if v.is_nan() {
                                stop_nan = true;
                                break;
                            }
                        } else if v > best_val {
                            best_val = v;
                            best_idx = flat_hw;
                        }
                    }
                }
                let pos = o_p + oh * w_out + ow;
                vals[pos] = best_val;
                idxs[pos] = best_idx.max(0);
            }
        }
    }
    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, x.dtype, &vals)?,
        i32_slice_to_cpu_buf(pool, &idxs)?,
    ))
}

fn cpu_adaptive_max_pool2d_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
    let in_numel = in_shape.checked_numel()?;
    let total_out = grad_out.shape.numel();
    if in_numel == 0 || total_out == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_max_pool2d_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let idxs = materialize_i32(indices, "adaptive_max_pool2d_backward")?;

    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let (h_in, w_in, h_out, w_out) = if in_shape.rank() == 3 {
        (in_d[1], in_d[2], go_d[1], go_d[2])
    } else {
        (in_d[2], in_d[3], go_d[2], go_d[3])
    };
    let in_plane = h_in * w_in;
    let out_plane = h_out * w_out;

    let mut gi = vec![0.0f64; in_numel];
    for pos in 0..total_out {
        let plane = pos / out_plane;
        let idx = idxs[pos];
        if idx < 0 || (idx as usize) >= in_plane {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward: index {idx} out of bounds for spatial plane {in_plane}"
            )));
        }
        gi[plane * in_plane + idx as usize] += go[pos];
    }
    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

// ============================================================================
// CPU Kernels: Interpolation (Nearest, Linear, Bilinear, Bicubic, Trilinear)
// ============================================================================

#[inline]
fn nearest_src_index(dst: usize, in_sz: usize, out_sz: usize) -> usize {
    if out_sz == in_sz {
        return dst;
    }
    if out_sz == 2 * in_sz {
        return dst >> 1;
    }
    let scale = (in_sz as f64) / (out_sz as f64);
    let idx = ((dst as f64) * scale).floor() as isize;
    idx.clamp(0, (in_sz - 1) as isize) as usize
}

/// Computes linear sampling `(i0, i1, w0, w1)` matching PyTorch `UpSample.h`.
#[inline]
fn linear_sample_weights(
    dst: usize,
    in_sz: usize,
    out_sz: usize,
    align_corners: bool,
) -> (usize, usize, f64, f64) {
    if out_sz == in_sz {
        return (dst, dst, 1.0, 0.0);
    }
    let real = if align_corners {
        if out_sz > 1 {
            (dst as f64) * ((in_sz - 1) as f64) / ((out_sz - 1) as f64)
        } else {
            0.0
        }
    } else {
        let scale = (in_sz as f64) / (out_sz as f64);
        let r = ((dst as f64) + 0.5) * scale - 0.5;
        if r < 0.0 {
            0.0
        } else {
            r
        }
    };
    let i0 = (real.floor() as isize).clamp(0, (in_sz - 1) as isize) as usize;
    let i1 = (i0 + 1).min(in_sz - 1);
    let w1 = (real - i0 as f64).clamp(0.0, 1.0);
    let w0 = 1.0 - w1;
    (i0, i1, w0, w1)
}

/// Keys cubic convolution kernel (`a = -0.75`) matching PyTorch `UpSampleBicubic2d.cpp`.
#[inline]
fn cubic_weights(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let x0 = t + 1.0;
    let w0 = ((A * x0 - 5.0 * A) * x0 + 8.0 * A) * x0 - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let s = 1.0 - t;
    let w2 = ((A + 2.0) * s - (A + 3.0)) * s * s + 1.0;
    let x3 = 2.0 - t;
    let w3 = ((A * x3 - 5.0 * A) * x3 + 8.0 * A) * x3 - 4.0 * A;
    [w0, w1, w2, w3]
}

/// Computes bicubic 4-tap clamped indices and Keys weights matching PyTorch `UpSampleBicubic2d.cpp`.
#[inline]
fn bicubic_taps(
    dst: usize,
    in_sz: usize,
    out_sz: usize,
    align_corners: bool,
) -> ([usize; 4], [f64; 4]) {
    let real = if align_corners {
        if out_sz > 1 {
            (dst as f64) * ((in_sz - 1) as f64) / ((out_sz - 1) as f64)
        } else {
            0.0
        }
    } else {
        let scale = (in_sz as f64) / (out_sz as f64);
        ((dst as f64) + 0.5) * scale - 0.5
    };
    let in_max = (in_sz - 1) as isize;
    let base = (real.floor() as isize).min(in_max);
    let t = (real - base as f64).clamp(0.0, 1.0);
    let w = cubic_weights(t);
    let idxs = [
        (base - 1).clamp(0, in_max) as usize,
        base.clamp(0, in_max) as usize,
        (base + 1).clamp(0, in_max) as usize,
        (base + 2).clamp(0, in_max) as usize,
    ];
    (idxs, w)
}

fn cpu_interpolate(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    out_spatial: &[usize],
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_interpolate(&x, out_spatial, mode)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let planes = dims[0] * dims[1];
    let mut out = vec![0.0f64; total];

    match mode {
        InterpolateMode::Nearest => {
            let (d_in, h_in, w_in, d_out, h_out, w_out) = match x.shape.rank() {
                3 => (1, 1, dims[2], 1, 1, out_spatial[0]),
                4 => (1, dims[2], dims[3], 1, out_spatial[0], out_spatial[1]),
                5 => (
                    dims[2],
                    dims[3],
                    dims[4],
                    out_spatial[0],
                    out_spatial[1],
                    out_spatial[2],
                ),
                _ => unreachable!(),
            };
            let id_map: Vec<usize> = (0..d_out)
                .map(|od| nearest_src_index(od, d_in, d_out))
                .collect();
            let ih_map: Vec<usize> = (0..h_out)
                .map(|oh| nearest_src_index(oh, h_in, h_out))
                .collect();
            let iw_map: Vec<usize> = (0..w_out)
                .map(|ow| nearest_src_index(ow, w_in, w_out))
                .collect();
            let in_vol = d_in * h_in * w_in;
            let out_vol = d_out * h_out * w_out;
            for p in 0..planes {
                let xp = p * in_vol;
                let op = p * out_vol;
                for (od, &id) in id_map.iter().enumerate() {
                    let xd_off = xp + id * h_in * w_in;
                    let od_off = op + od * h_out * w_out;
                    for (oh, &ih) in ih_map.iter().enumerate() {
                        let xh_off = xd_off + ih * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &iw) in iw_map.iter().enumerate() {
                            out[oh_off + ow] = xd[xh_off + iw];
                        }
                    }
                }
            }
        }
        InterpolateMode::Linear => {
            let (l_in, l_out) = (dims[2], out_spatial[0]);
            let taps: Vec<_> = (0..l_out)
                .map(|ol| linear_sample_weights(ol, l_in, l_out, align_corners))
                .collect();
            for p in 0..planes {
                let xp = p * l_in;
                let op = p * l_out;
                for (ol, &(i0, i1, w0, w1)) in taps.iter().enumerate() {
                    out[op + ol] = xd[xp + i0] * w0 + xd[xp + i1] * w1;
                }
            }
        }
        InterpolateMode::Bilinear => {
            let (h_in, w_in) = (dims[2], dims[3]);
            let (h_out, w_out) = (out_spatial[0], out_spatial[1]);
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let hw_out = h_out * w_out;
            for p in 0..planes {
                let xp = p * hw_in;
                let op = p * hw_out;
                for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                    let r0 = xp + y0 * w_in;
                    let r1 = xp + y1 * w_in;
                    let orow = op + oh * w_out;
                    for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                        let v00 = xd[r0 + x0];
                        let v01 = xd[r0 + x1];
                        let v10 = xd[r1 + x0];
                        let v11 = xd[r1 + x1];
                        out[orow + ow] =
                            wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
                    }
                }
            }
        }
        InterpolateMode::Bicubic => {
            let (h_in, w_in) = (dims[2], dims[3]);
            let (h_out, w_out) = (out_spatial[0], out_spatial[1]);
            if h_in == h_out && w_in == w_out {
                out.copy_from_slice(&xd);
            } else {
                let htaps: Vec<_> = (0..h_out)
                    .map(|oh| bicubic_taps(oh, h_in, h_out, align_corners))
                    .collect();
                let wtaps: Vec<_> = (0..w_out)
                    .map(|ow| bicubic_taps(ow, w_in, w_out, align_corners))
                    .collect();
                let hw_in = h_in * w_in;
                let hw_out = h_out * w_out;
                for p in 0..planes {
                    let xp = p * hw_in;
                    let op = p * hw_out;
                    for (oh, &(ys, wy)) in htaps.iter().enumerate() {
                        let orow = op + oh * w_out;
                        for (ow, &(xs, wx)) in wtaps.iter().enumerate() {
                            let mut acc = 0.0f64;
                            for j in 0..4 {
                                let row = xp + ys[j] * w_in;
                                let row_sum = wx[0] * xd[row + xs[0]]
                                    + wx[1] * xd[row + xs[1]]
                                    + wx[2] * xd[row + xs[2]]
                                    + wx[3] * xd[row + xs[3]];
                                acc += wy[j] * row_sum;
                            }
                            out[orow + ow] = acc;
                        }
                    }
                }
            }
        }
        InterpolateMode::Trilinear => {
            let (d_in, h_in, w_in) = (dims[2], dims[3], dims[4]);
            let (d_out, h_out, w_out) = (out_spatial[0], out_spatial[1], out_spatial[2]);
            let dtaps: Vec<_> = (0..d_out)
                .map(|od| linear_sample_weights(od, d_in, d_out, align_corners))
                .collect();
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let dhw_in = d_in * hw_in;
            let hw_out = h_out * w_out;
            let dhw_out = d_out * hw_out;
            for p in 0..planes {
                let xp = p * dhw_in;
                let op = p * dhw_out;
                for (od, &(z0, z1, wz0, wz1)) in dtaps.iter().enumerate() {
                    let s0 = xp + z0 * hw_in;
                    let s1 = xp + z1 * hw_in;
                    let od_off = op + od * hw_out;
                    for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                        let r00 = s0 + y0 * w_in;
                        let r01 = s0 + y1 * w_in;
                        let r10 = s1 + y0 * w_in;
                        let r11 = s1 + y1 * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                            let c00 = wx0 * xd[r00 + x0] + wx1 * xd[r00 + x1];
                            let c01 = wx0 * xd[r01 + x0] + wx1 * xd[r01 + x1];
                            let c10 = wx0 * xd[r10 + x0] + wx1 * xd[r10 + x1];
                            let c11 = wx0 * xd[r11 + x0] + wx1 * xd[r11 + x1];
                            out[oh_off + ow] =
                                wz0 * (wy0 * c00 + wy1 * c01) + wz1 * (wy0 * c10 + wy1 * c11);
                        }
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_interpolate_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<PooledCpuBuffer> {
    validate_interpolate_backward(&grad_out, in_shape, mode)?;
    let in_numel = in_shape.checked_numel()?;
    let total_out = grad_out.shape.numel();
    if in_numel == 0 || total_out == 0 {
        return pool.alloc_zeroed(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "interpolate_backward",
        )?);
    }
    let go = materialize_f64(grad_out)?;
    let in_d = in_shape.dims();
    let go_d = grad_out.shape.dims();
    let planes = in_d[0] * in_d[1];
    let mut gi = vec![0.0f64; in_numel];

    match mode {
        InterpolateMode::Nearest => {
            let (d_in, h_in, w_in, d_out, h_out, w_out) = match in_shape.rank() {
                3 => (1, 1, in_d[2], 1, 1, go_d[2]),
                4 => (1, in_d[2], in_d[3], 1, go_d[2], go_d[3]),
                5 => (in_d[2], in_d[3], in_d[4], go_d[2], go_d[3], go_d[4]),
                _ => unreachable!(),
            };
            let id_map: Vec<usize> = (0..d_out)
                .map(|od| nearest_src_index(od, d_in, d_out))
                .collect();
            let ih_map: Vec<usize> = (0..h_out)
                .map(|oh| nearest_src_index(oh, h_in, h_out))
                .collect();
            let iw_map: Vec<usize> = (0..w_out)
                .map(|ow| nearest_src_index(ow, w_in, w_out))
                .collect();
            let in_vol = d_in * h_in * w_in;
            let out_vol = d_out * h_out * w_out;
            for p in 0..planes {
                let gp = p * in_vol;
                let op = p * out_vol;
                for (od, &id) in id_map.iter().enumerate() {
                    let gd_off = gp + id * h_in * w_in;
                    let od_off = op + od * h_out * w_out;
                    for (oh, &ih) in ih_map.iter().enumerate() {
                        let gh_off = gd_off + ih * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &iw) in iw_map.iter().enumerate() {
                            gi[gh_off + iw] += go[oh_off + ow];
                        }
                    }
                }
            }
        }
        InterpolateMode::Linear => {
            let (l_in, l_out) = (in_d[2], go_d[2]);
            let taps: Vec<_> = (0..l_out)
                .map(|ol| linear_sample_weights(ol, l_in, l_out, align_corners))
                .collect();
            for p in 0..planes {
                let gp = p * l_in;
                let op = p * l_out;
                for (ol, &(i0, i1, w0, w1)) in taps.iter().enumerate() {
                    let g = go[op + ol];
                    gi[gp + i0] += g * w0;
                    gi[gp + i1] += g * w1;
                }
            }
        }
        InterpolateMode::Bilinear => {
            let (h_in, w_in) = (in_d[2], in_d[3]);
            let (h_out, w_out) = (go_d[2], go_d[3]);
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let hw_out = h_out * w_out;
            for p in 0..planes {
                let gp = p * hw_in;
                let op = p * hw_out;
                for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                    let r0 = gp + y0 * w_in;
                    let r1 = gp + y1 * w_in;
                    let orow = op + oh * w_out;
                    for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                        let g = go[orow + ow];
                        gi[r0 + x0] += g * wy0 * wx0;
                        gi[r0 + x1] += g * wy0 * wx1;
                        gi[r1 + x0] += g * wy1 * wx0;
                        gi[r1 + x1] += g * wy1 * wx1;
                    }
                }
            }
        }
        InterpolateMode::Bicubic => {
            let (h_in, w_in) = (in_d[2], in_d[3]);
            let (h_out, w_out) = (go_d[2], go_d[3]);
            if h_in == h_out && w_in == w_out {
                gi.copy_from_slice(&go);
            } else {
                let htaps: Vec<_> = (0..h_out)
                    .map(|oh| bicubic_taps(oh, h_in, h_out, align_corners))
                    .collect();
                let wtaps: Vec<_> = (0..w_out)
                    .map(|ow| bicubic_taps(ow, w_in, w_out, align_corners))
                    .collect();
                let hw_in = h_in * w_in;
                let hw_out = h_out * w_out;
                for p in 0..planes {
                    let gp = p * hw_in;
                    let op = p * hw_out;
                    for (oh, &(ys, wy)) in htaps.iter().enumerate() {
                        let orow = op + oh * w_out;
                        for (ow, &(xs, wx)) in wtaps.iter().enumerate() {
                            let g = go[orow + ow];
                            for j in 0..4 {
                                let gy = g * wy[j];
                                let row = gp + ys[j] * w_in;
                                for i in 0..4 {
                                    gi[row + xs[i]] += gy * wx[i];
                                }
                            }
                        }
                    }
                }
            }
        }
        InterpolateMode::Trilinear => {
            let (d_in, h_in, w_in) = (in_d[2], in_d[3], in_d[4]);
            let (d_out, h_out, w_out) = (go_d[2], go_d[3], go_d[4]);
            let dtaps: Vec<_> = (0..d_out)
                .map(|od| linear_sample_weights(od, d_in, d_out, align_corners))
                .collect();
            let htaps: Vec<_> = (0..h_out)
                .map(|oh| linear_sample_weights(oh, h_in, h_out, align_corners))
                .collect();
            let wtaps: Vec<_> = (0..w_out)
                .map(|ow| linear_sample_weights(ow, w_in, w_out, align_corners))
                .collect();
            let hw_in = h_in * w_in;
            let dhw_in = d_in * hw_in;
            let hw_out = h_out * w_out;
            let dhw_out = d_out * hw_out;
            for p in 0..planes {
                let gp = p * dhw_in;
                let op = p * dhw_out;
                for (od, &(z0, z1, wz0, wz1)) in dtaps.iter().enumerate() {
                    let s0 = gp + z0 * hw_in;
                    let s1 = gp + z1 * hw_in;
                    let od_off = op + od * hw_out;
                    for (oh, &(y0, y1, wy0, wy1)) in htaps.iter().enumerate() {
                        let r00 = s0 + y0 * w_in;
                        let r01 = s0 + y1 * w_in;
                        let r10 = s1 + y0 * w_in;
                        let r11 = s1 + y1 * w_in;
                        let oh_off = od_off + oh * w_out;
                        for (ow, &(x0, x1, wx0, wx1)) in wtaps.iter().enumerate() {
                            let g = go[oh_off + ow];
                            gi[r00 + x0] += g * wz0 * wy0 * wx0;
                            gi[r00 + x1] += g * wz0 * wy0 * wx1;
                            gi[r01 + x0] += g * wz0 * wy1 * wx0;
                            gi[r01 + x1] += g * wz0 * wy1 * wx1;
                            gi[r10 + x0] += g * wz1 * wy0 * wx0;
                            gi[r10 + x1] += g * wz1 * wy0 * wx1;
                            gi[r11 + x0] += g * wz1 * wy1 * wx0;
                            gi[r11 + x1] += g * wz1 * wy1 * wx1;
                        }
                    }
                }
            }
        }
    }

    f64_slice_to_cpu_buf(pool, grad_out.dtype, &gi)
}

// ============================================================================
// CPU Kernels: Unfold (im2col) & Fold (col2im)
// ============================================================================

fn cpu_unfold_im2col(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (out_shape, h_out, w_out) =
        validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let dims = x.shape.dims();
    let (n, c, h, w) = if x.shape.rank() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else {
        (1, dims[0], dims[1], dims[2])
    };
    let [kh, kw] = kernel_size;
    let l = h_out * w_out;
    let col_ch = c * kh * kw;
    let hw = h * w;

    let mut out = vec![0.0f64; total];
    for batch in 0..n {
        let x_n = batch * c * hw;
        let o_n = batch * col_ch * l;
        for ch in 0..c {
            let x_c = x_n + ch * hw;
            for tkh in 0..kh {
                for tkw in 0..kw {
                    let row = o_n + ((ch * kh + tkh) * kw + tkw) * l;
                    for oh in 0..h_out {
                        let ih =
                            (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let x_row = x_c + (ih as usize) * w;
                        let o_row = row + oh * w_out;
                        for ow in 0..w_out {
                            let iw =
                                (ow * stride[1] + tkw * dilation[1]) as isize - padding[1] as isize;
                            if iw >= 0 && iw < w as isize {
                                out[o_row + ow] = xd[x_row + iw as usize];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

fn cpu_fold_col2im(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (out_shape, h_out, w_out) =
        validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
    let total = out_shape.numel();
    if total == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let xd = materialize_f64(x)?;
    let (n, c) = if out_shape.rank() == 4 {
        (out_shape.dims()[0], out_shape.dims()[1])
    } else {
        (1, out_shape.dims()[0])
    };
    let [h, w] = output_size;
    let [kh, kw] = kernel_size;
    let l = h_out * w_out;
    let col_ch = c * kh * kw;
    let hw = h * w;

    let mut out = vec![0.0f64; total];
    for batch in 0..n {
        let x_n = batch * col_ch * l;
        let o_n = batch * c * hw;
        for ch in 0..c {
            let o_c = o_n + ch * hw;
            for tkh in 0..kh {
                for tkw in 0..kw {
                    let row = x_n + ((ch * kh + tkh) * kw + tkw) * l;
                    for oh in 0..h_out {
                        let ih =
                            (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let o_row = o_c + (ih as usize) * w;
                        let x_row = row + oh * w_out;
                        for ow in 0..w_out {
                            let iw =
                                (ow * stride[1] + tkw * dilation[1]) as isize - padding[1] as isize;
                            if iw >= 0 && iw < w as isize {
                                out[o_row + iw as usize] += xd[x_row + ow];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out_shape, f64_slice_to_cpu_buf(pool, x.dtype, &out)?))
}

// ============================================================================
// CPU Kernels: EmbeddingBag
// ============================================================================

fn compute_bag_bounds(
    offsets_vec: Option<&[i64]>,
    num_bags: usize,
    num_indices: usize,
    fixed_bag_len: usize,
    is_2d: bool,
) -> FireResult<Vec<(usize, usize)>> {
    let mut bounds = Vec::with_capacity(num_bags);
    if is_2d {
        for bag in 0..num_bags {
            let s = bag * fixed_bag_len;
            bounds.push((s, s + fixed_bag_len));
        }
        return Ok(bounds);
    }
    let offs = offsets_vec.ok_or_else(|| {
        FireError::InvalidArgument("embedding_bag: missing offsets for 1D indices".into())
    })?;
    if num_bags == 0 {
        return Ok(bounds);
    }
    if offs[0] != 0 {
        return Err(FireError::InvalidArgument(format!(
            "embedding_bag: offsets[0] must be 0, got {}",
            offs[0]
        )));
    }
    let ni_i64 = num_indices as i64;
    for bag in 0..num_bags {
        let s = offs[bag];
        let e = if bag + 1 < num_bags {
            offs[bag + 1]
        } else {
            ni_i64
        };
        if s < 0 || e < s || e > ni_i64 {
            return Err(FireError::InvalidArgument(format!(
                "embedding_bag: invalid bag {bag} offset range [{s}, {e}) for indices.len()={num_indices}"
            )));
        }
        bounds.push((s as usize, e as usize));
    }
    Ok(bounds)
}

#[allow(clippy::too_many_arguments)]
fn cpu_embedding_bag(
    pool: &Arc<CpuSlabPool>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
) -> FireResult<(Shape, PooledCpuBuffer, Option<PooledCpuBuffer>)> {
    let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) = validate_embedding_bag_args(
        &weight,
        &indices,
        offsets.as_ref(),
        mode,
        per_sample_weights.as_ref(),
        padding_idx,
    )?;
    let v = weight.shape.dims()[0];
    let d = weight.shape.dims()[1];
    let num_indices = indices.shape.numel();
    let total = out_shape.numel();
    let is_max = mode == EmbeddingBagMode::Max;

    // Validate offsets & indices even when `d == 0` for strict error-contract parity.
    let idxs = materialize_i64_indices(indices, "embedding_bag indices")?;
    let offs_vec = offsets
        .map(|ov| materialize_i64_indices(ov, "embedding_bag offsets"))
        .transpose()?;
    let bounds = compute_bag_bounds(
        offs_vec.as_deref(),
        num_bags,
        num_indices,
        fixed_bag_len,
        is_2d,
    )?;
    for &raw_idx in &idxs {
        if raw_idx < 0 || (raw_idx as usize) >= v {
            return Err(FireError::OutOfBounds(format!(
                "embedding_bag: index {raw_idx} out of bounds for vocab size {v}"
            )));
        }
    }

    if total == 0 {
        let max_buf = is_max.then(|| pool.alloc_zeroed(0)).transpose()?;
        return Ok((out_shape, pool.alloc_zeroed(0)?, max_buf));
    }

    let wd = materialize_f64(weight)?;
    let psw = per_sample_weights.map(materialize_f64).transpose()?;

    let mut out = vec![0.0f64; total];
    let mut max_idxs = if is_max {
        vec![-1i32; total]
    } else {
        Vec::new()
    };

    for (bag, &(s, e)) in bounds.iter().enumerate() {
        let out_row = bag * d;
        match mode {
            EmbeddingBagMode::Sum => {
                for pos in s..e {
                    let row_idx = idxs[pos] as usize;
                    if resolved_pad == Some(row_idx) {
                        continue;
                    }
                    let scale = psw.as_ref().map_or(1.0, |p| p[pos]);
                    let w_row = row_idx * d;
                    for col in 0..d {
                        out[out_row + col] += wd[w_row + col] * scale;
                    }
                }
            }
            EmbeddingBagMode::Mean => {
                let mut count = 0usize;
                for &raw in &idxs[s..e] {
                    let row_idx = raw as usize;
                    if resolved_pad == Some(row_idx) {
                        continue;
                    }
                    count += 1;
                    let w_row = row_idx * d;
                    for col in 0..d {
                        out[out_row + col] += wd[w_row + col];
                    }
                }
                if count > 0 {
                    let inv = 1.0 / (count as f64);
                    for col in 0..d {
                        out[out_row + col] *= inv;
                    }
                }
            }
            EmbeddingBagMode::Max => {
                for col in 0..d {
                    let mut best = f64::NEG_INFINITY;
                    let mut best_row = -1i32;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let val = wd[row_idx * d + col];
                        if best_row < 0 || val > best {
                            best = val;
                            best_row = row_idx as i32;
                        }
                    }
                    out[out_row + col] = if best_row < 0 { 0.0 } else { best };
                    max_idxs[out_row + col] = best_row;
                }
            }
        }
    }

    let out_buf = f64_slice_to_cpu_buf(pool, weight.dtype, &out)?;
    let max_buf = if is_max {
        Some(i32_slice_to_cpu_buf(pool, &max_idxs)?)
    } else {
        None
    };
    Ok((out_shape, out_buf, max_buf))
}

#[allow(clippy::too_many_arguments)]
fn cpu_embedding_bag_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    max_indices: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
    need_weight_grad: bool,
    need_psw_grad: bool,
) -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)> {
    let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) = validate_embedding_bag_args(
        &weight,
        &indices,
        offsets.as_ref(),
        mode,
        per_sample_weights.as_ref(),
        padding_idx,
    )?;
    if grad_out.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
            grad_out.dtype, weight.dtype
        )));
    }
    if grad_out.shape != &out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "embedding_bag_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, out_shape
        )));
    }
    if mode == EmbeddingBagMode::Max {
        let max_v = max_indices.ok_or_else(|| {
            FireError::InvalidArgument(
                "embedding_bag_backward: Max mode requires saved max_indices".into(),
            )
        })?;
        if max_v.dtype != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_bag_backward: max_indices must be I32, got {}",
                max_v.dtype
            )));
        }
        if max_v.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag_backward: max_indices shape {} does not match expected {}",
                max_v.shape, out_shape
            )));
        }
    }

    let v = weight.shape.dims()[0];
    let d = weight.shape.dims()[1];
    let w_numel = weight.shape.checked_numel()?;
    let num_indices = indices.shape.checked_numel()?;
    let elem_size = weight.dtype.byte_size();

    let idxs = materialize_i64_indices(indices, "embedding_bag_backward indices")?;
    let offs_vec = offsets
        .map(|ov| materialize_i64_indices(ov, "embedding_bag_backward offsets"))
        .transpose()?;
    let bounds = compute_bag_bounds(
        offs_vec.as_deref(),
        num_bags,
        num_indices,
        fixed_bag_len,
        is_2d,
    )?;
    for &(s, e) in &bounds {
        for &raw in &idxs[s..e] {
            if raw < 0 || (raw as usize) >= v {
                return Err(FireError::OutOfBounds(format!(
                    "embedding_bag_backward: index {raw} out of bounds for vocab size {v}"
                )));
            }
        }
    }

    if out_shape.numel() == 0 || num_indices == 0 {
        let gw_bytes = checked_bytes(w_numel, elem_size, "embedding_bag_backward gw")?;
        let gpsw_bytes = checked_bytes(num_indices, elem_size, "embedding_bag_backward gpsw")?;
        let gw = need_weight_grad
            .then(|| pool.alloc_zeroed(gw_bytes))
            .transpose()?;
        let gpsw = (need_psw_grad && per_sample_weights.is_some())
            .then(|| pool.alloc_zeroed(gpsw_bytes))
            .transpose()?;
        return Ok((gw, gpsw));
    }

    let go = materialize_f64(grad_out)?;
    let psw = per_sample_weights.map(materialize_f64).transpose()?;

    let gw_buf = if need_weight_grad {
        let mut gw = vec![0.0f64; w_numel];
        match mode {
            EmbeddingBagMode::Sum => {
                for (bag, &(s, e)) in bounds.iter().enumerate() {
                    let go_row = bag * d;
                    for pos in s..e {
                        let row_idx = idxs[pos] as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let scale = psw.as_ref().map_or(1.0, |p| p[pos]);
                        let gw_row = row_idx * d;
                        for col in 0..d {
                            gw[gw_row + col] += go[go_row + col] * scale;
                        }
                    }
                }
            }
            EmbeddingBagMode::Mean => {
                for (bag, &(s, e)) in bounds.iter().enumerate() {
                    let mut count = 0usize;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad != Some(row_idx) {
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    let inv = 1.0 / (count as f64);
                    let go_row = bag * d;
                    for &raw in &idxs[s..e] {
                        let row_idx = raw as usize;
                        if resolved_pad == Some(row_idx) {
                            continue;
                        }
                        let gw_row = row_idx * d;
                        for col in 0..d {
                            gw[gw_row + col] += go[go_row + col] * inv;
                        }
                    }
                }
            }
            EmbeddingBagMode::Max => {
                let max_v = max_indices.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "embedding_bag_backward: Max mode requires saved max_indices".into(),
                    )
                })?;
                if max_v.shape != &out_shape {
                    return Err(FireError::ShapeMismatch(format!(
                        "embedding_bag_backward: max_indices shape {} does not match expected {}",
                        max_v.shape, out_shape
                    )));
                }
                let max_idxs = materialize_i32(max_v, "embedding_bag_backward max_indices")?;
                for bag in 0..num_bags {
                    let go_row = bag * d;
                    for col in 0..d {
                        let r = max_idxs[go_row + col];
                        if r >= 0 && (r as usize) < v {
                            if resolved_pad != Some(r as usize) {
                                gw[(r as usize) * d + col] += go[go_row + col];
                            }
                        } else if r != -1 {
                            return Err(FireError::OutOfBounds(format!(
                                "embedding_bag_backward: max_indices value {r} out of bounds for vocab size {v}"
                            )));
                        }
                    }
                }
            }
        }
        Some(f64_slice_to_cpu_buf(pool, weight.dtype, &gw)?)
    } else {
        None
    };

    let gpsw_buf = if need_psw_grad && per_sample_weights.is_some() {
        let wd = materialize_f64(weight)?;
        let mut gpsw = vec![0.0f64; num_indices];
        for (bag, &(s, e)) in bounds.iter().enumerate() {
            let go_row = bag * d;
            for pos in s..e {
                let row_idx = idxs[pos] as usize;
                if resolved_pad == Some(row_idx) {
                    continue;
                }
                let w_row = row_idx * d;
                let mut dot = 0.0f64;
                for col in 0..d {
                    dot += go[go_row + col] * wd[w_row + col];
                }
                gpsw[pos] = dot;
            }
        }
        Some(f64_slice_to_cpu_buf(pool, weight.dtype, &gpsw)?)
    } else {
        None
    };

    Ok((gw_buf, gpsw_buf))
}

// ============================================================================
// CPU Kernel: CSR SpMM
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_csr_spmm(
    pool: &Arc<CpuSlabPool>,
    crow: TensorView<'_>,
    col: TensorView<'_>,
    values: TensorView<'_>,
    dense_b: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
    let total = out_shape.numel();
    let crow_v = materialize_i64_indices(crow, "csr_spmm crow_indices")?;
    let col_v = materialize_i64_indices(col, "csr_spmm col_indices")?;
    let nnz = values.shape.numel();
    let nnz_i64 = nnz as i64;

    for row in 0..m {
        let s = crow_v[row];
        let e = crow_v[row + 1];
        if s < 0 || e < s || e > nnz_i64 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid crow_indices range [{s}, {e}) at row {row} for nnz={nnz}"
            )));
        }
        for &c in &col_v[(s as usize)..(e as usize)] {
            if c < 0 || (c as usize) >= k {
                return Err(FireError::OutOfBounds(format!(
                    "csr_spmm: column index {c} out of bounds for K={k}"
                )));
            }
        }
    }

    if total == 0 {
        return pool.alloc_zeroed(0);
    }

    let vals_v = materialize_f64(values)?;
    let b_v = materialize_f64(dense_b)?;
    let mut out = vec![0.0f64; total];
    for row in 0..m {
        let s = crow_v[row] as usize;
        let e = crow_v[row + 1] as usize;
        let out_row = row * n;
        for p in s..e {
            let c = col_v[p] as usize;
            let a_val = vals_v[p];
            let b_row = c * n;
            for j in 0..n {
                out[out_row + j] += a_val * b_v[b_row + j];
            }
        }
    }
    f64_slice_to_cpu_buf(pool, values.dtype, &out)
}

// ============================================================================
// Top-Level Unified Dispatchers (CPU + OpenCL iGPU + Meta)
// ============================================================================

/// Dispatches 3D convolution forward across CPU, OpenCL iGPU (`F32`/`F16`/`BF16` native), and Meta.
pub fn run_conv3d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv3d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv3d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv3d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv3d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv3d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = crate::dispatch_cuda_rocm_wave12::try_run_conv3d_fwd_gpu(
                x,
                w,
                bias,
                params.stride,
                params.padding,
                params.dilation,
                params.groups,
            ) {
                let out = res?;
                let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
                return Ok((out_shape, out));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv3d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 3D convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv3d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv3d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv3d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu_conv3d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv3d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv3d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}

/// Dispatches 1D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose1d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose1d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose1d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose1d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose1d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose1d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose1d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 1D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose1d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose1dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose1d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose1d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose1d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose1d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv_transpose1d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose2d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose2d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose2d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose2d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose2d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose2d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) = crate::dispatch_cuda_rocm_wave12::try_run_conv_transpose2d_fwd_gpu(
                x,
                w,
                bias,
                params.stride,
                params.padding,
                params.output_padding,
                params.dilation,
                params.groups,
            ) {
                let out = res?;
                let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
                return Ok((out_shape, out));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose2d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose2d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose2d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose2d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose2d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose2d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv_transpose2d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}

/// Dispatches 3D transposed convolution forward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose3d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: ConvTranspose3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv_transpose3d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv_transpose3d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_conv_transpose3d(cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv_transpose3d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (shape, cpu_out) = cpu_conv_transpose3d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
                cpu_conv_transpose3d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 3D transposed convolution backward across CPU, OpenCL iGPU, and Meta.
pub fn run_conv_transpose3d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: ConvTranspose3dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv_transpose3d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv_transpose3d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu_conv_transpose3d_backward(cpu_pool(), grad_out, x, w, has_bias, params)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv_transpose3d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu_conv_transpose3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;
            let c_out = out_shape.dims()[1];
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                has_bias.then(|| meta::empty_output(&Shape::new(&[c_out]), x.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair_opt(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu_conv_transpose3d_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            })
        }
    }
}

/// Dispatches `adaptive_avg_pool2d` forward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool2d(
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_adaptive_avg_pool2d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool2d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_adaptive_avg_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_adaptive_avg_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches `adaptive_avg_pool2d` backward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool2d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_adaptive_avg_pool2d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) = ctx.run_adaptive_avg_pool2d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_adaptive_avg_pool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_adaptive_avg_pool2d_backward(cpu_pool(), rebind_view(grad_out, &hgo), in_shape)
        }),
    }
}

/// Dispatches `adaptive_max_pool2d` forward across CPU, OpenCL iGPU, and Meta, returning
/// `(out_shape, values_buf, i32_indices_buf)`.
pub fn run_adaptive_max_pool2d(
    x: TensorView<'_>,
    output_size: [usize; 2],
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_adaptive_max_pool2d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool2d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_adaptive_max_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, x.dtype),
                meta::empty_output(&out_shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_adaptive_max_pool2d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches `adaptive_max_pool2d` backward across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        indices.device(),
        "adaptive_max_pool2d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_adaptive_max_pool2d_backward(cpu_pool(), grad_out, indices, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) =
                    ctx.run_adaptive_max_pool2d_backward(grad_out, indices, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_adaptive_max_pool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_adaptive_max_pool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
            )
        }),
    }
}

/// Dispatches `interpolate` forward across CPU, OpenCL iGPU (all 5 modes native), and Meta.
pub fn run_interpolate(
    x: TensorView<'_>,
    out_spatial: &[usize],
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_interpolate(cpu_pool(), x, out_spatial, mode, align_corners)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_interpolate(x, out_spatial, mode, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_interpolate(
                cpu_pool(),
                rebind_view(x, &hx),
                out_spatial,
                mode,
                align_corners,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let out_shape = validate_interpolate(&x, out_spatial, mode)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_interpolate(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    out_spatial,
                    mode,
                    align_corners,
                )
            })
        }
    }
}

/// Dispatches `interpolate` backward across CPU, OpenCL iGPU (all 5 modes native), and Meta.
pub fn run_interpolate_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    mode: InterpolateMode,
    align_corners: bool,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cpu => {
            let gi = cpu_interpolate_backward(cpu_pool(), grad_out, in_shape, mode, align_corners)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(gi))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (gi, cu, hit) =
                    ctx.run_interpolate_backward(grad_out, in_shape, mode, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(gi));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_interpolate_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                mode,
                align_corners,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            validate_interpolate_backward(&grad_out, in_shape, mode)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_interpolate_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                mode,
                align_corners,
            )
        }),
    }
}

/// Dispatches `unfold_im2col` across CPU, OpenCL iGPU, and Meta.
pub fn run_unfold_im2col(
    x: TensorView<'_>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu_unfold_im2col(cpu_pool(), x, kernel_size, dilation, padding, stride)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_unfold_im2col(x, kernel_size, dilation, padding, stride)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_unfold_im2col(
                cpu_pool(),
                rebind_view(x, &hx),
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _) =
                validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_unfold_im2col(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    kernel_size,
                    dilation,
                    padding,
                    stride,
                )
            })
        }
    }
}

/// Dispatches `fold_col2im` across CPU, OpenCL iGPU, and Meta.
pub fn run_fold_col2im(
    x: TensorView<'_>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<(Shape, StorageBuffer)> {
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_fold_col2im(
                cpu_pool(),
                x,
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_fold_col2im(x, output_size, kernel_size, dilation, padding, stride)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu_fold_col2im(
                cpu_pool(),
                rebind_view(x, &hx),
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _) =
                validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_fold_col2im(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    output_size,
                    kernel_size,
                    dilation,
                    padding,
                    stride,
                )
            })
        }
    }
}

/// Dispatches `embedding_bag` forward across CPU, OpenCL iGPU, and Meta, returning
/// `(out_shape, output_buf, Option<max_indices_i32_buf>)`.
pub fn run_embedding_bag(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
) -> FireResult<(Shape, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(weight.device(), indices.device(), "embedding_bag")?;
    if let Some(ov) = offsets {
        ensure_same_device(weight.device(), ov.device(), "embedding_bag")?;
    }
    if let Some(pv) = per_sample_weights {
        ensure_same_device(weight.device(), pv.device(), "embedding_bag")?;
    }
    match weight.device() {
        Device::Cpu => {
            let (shape, out, max_buf) = cpu_embedding_bag(
                cpu_pool(),
                weight,
                indices,
                offsets,
                mode,
                per_sample_weights,
                padding_idx,
            )?;
            record_cpu_op();
            Ok((
                shape,
                StorageBuffer::Cpu(out),
                max_buf.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (shape, out, max_buf, cu, hit) = ctx.run_embedding_bag(
                    weight,
                    indices,
                    offsets,
                    mode,
                    per_sample_weights,
                    padding_idx,
                )?;
                record_igpu_op(cu, hit);
                return Ok((
                    shape,
                    StorageBuffer::Igpu(out),
                    max_buf.map(StorageBuffer::Igpu),
                ));
            }
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let ho = offsets.map(host_copy_buffer).transpose()?;
            let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
            let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let pv = per_sample_weights
                .zip(hp.as_ref())
                .map(|(v, b)| rebind_view(v, b));
            let (shape, out, max_buf) = cpu_embedding_bag(
                cpu_pool(),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
                ov,
                mode,
                pv,
                padding_idx,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                max_buf
                    .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _, _, _) = validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, weight.dtype),
                (mode == EmbeddingBagMode::Max).then(|| meta::empty_output(&out_shape, DType::I32)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hw = host_copy_buffer(weight)?;
                let hi = host_copy_buffer(indices)?;
                let ho = offsets.map(host_copy_buffer).transpose()?;
                let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
                let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
                let pv = per_sample_weights
                    .zip(hp.as_ref())
                    .map(|(v, b)| rebind_view(v, b));
                cpu_embedding_bag(
                    cpu_pool(),
                    rebind_view(weight, &hw),
                    rebind_view(indices, &hi),
                    ov,
                    mode,
                    pv,
                    padding_idx,
                )
            },
            |(shape, out, max_buf), d| {
                let go = upload_to_discrete_gpu(d, out.as_slice())?;
                let gm = max_buf
                    .as_ref()
                    .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                    .transpose()?;
                Ok((shape, go, gm))
            },
        ),
    }
}

/// Dispatches `embedding_bag` backward across CPU, OpenCL iGPU, and Meta, returning
/// `(Option<grad_weight>, Option<grad_per_sample_weights>)`.
#[allow(clippy::too_many_arguments)]
pub fn run_embedding_bag_backward(
    grad_out: TensorView<'_>,
    weight: TensorView<'_>,
    indices: TensorView<'_>,
    offsets: Option<TensorView<'_>>,
    mode: EmbeddingBagMode,
    per_sample_weights: Option<TensorView<'_>>,
    max_indices: Option<TensorView<'_>>,
    padding_idx: Option<i64>,
    need_weight_grad: bool,
    need_psw_grad: bool,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), weight.device(), "embedding_bag_backward")?;
    ensure_same_device(weight.device(), indices.device(), "embedding_bag_backward")?;
    if let Some(ov) = offsets {
        ensure_same_device(weight.device(), ov.device(), "embedding_bag_backward")?;
    }
    if let Some(pv) = per_sample_weights {
        ensure_same_device(weight.device(), pv.device(), "embedding_bag_backward")?;
    }
    if let Some(mv) = max_indices {
        ensure_same_device(weight.device(), mv.device(), "embedding_bag_backward")?;
    }
    match weight.device() {
        Device::Cpu => {
            let (gw, gpsw) = cpu_embedding_bag_backward(
                cpu_pool(),
                grad_out,
                weight,
                indices,
                offsets,
                mode,
                per_sample_weights,
                max_indices,
                padding_idx,
                need_weight_grad,
                need_psw_grad,
            )?;
            record_cpu_op();
            Ok((gw.map(StorageBuffer::Cpu), gpsw.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (gw, gpsw, cu, hit) = ctx.run_embedding_bag_backward(
                    grad_out,
                    weight,
                    indices,
                    offsets,
                    mode,
                    per_sample_weights,
                    max_indices,
                    padding_idx,
                    need_weight_grad,
                    need_psw_grad,
                )?;
                record_igpu_op(cu, hit);
                return Ok((gw.map(StorageBuffer::Igpu), gpsw.map(StorageBuffer::Igpu)));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let ho = offsets.map(host_copy_buffer).transpose()?;
            let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
            let hm = max_indices.map(host_copy_buffer).transpose()?;
            let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let pv = per_sample_weights
                .zip(hp.as_ref())
                .map(|(v, b)| rebind_view(v, b));
            let mv = max_indices.zip(hm.as_ref()).map(|(v, b)| rebind_view(v, b));
            let (gw, gpsw) = cpu_embedding_bag_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
                ov,
                mode,
                pv,
                mv,
                padding_idx,
                need_weight_grad,
                need_psw_grad,
            )?;
            record_fallback_op();
            Ok((
                gw.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
                gpsw.map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                    .transpose()?,
            ))
        }
        Device::Meta => {
            let (out_shape, _, _, _, _) = validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
            if grad_out.dtype != weight.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
                    grad_out.dtype, weight.dtype
                )));
            }
            if grad_out.shape != &out_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "embedding_bag_backward: grad_out shape {} does not match expected {}",
                    grad_out.shape, out_shape
                )));
            }
            if mode == EmbeddingBagMode::Max {
                let mv = max_indices.ok_or_else(|| {
                    FireError::InvalidArgument(
                        "embedding_bag_backward: Max mode requires saved max_indices".into(),
                    )
                })?;
                if mv.dtype != DType::I32 {
                    return Err(FireError::DTypeMismatch(format!(
                        "embedding_bag_backward: max_indices must be I32, got {}",
                        mv.dtype
                    )));
                }
                if mv.shape != &out_shape {
                    return Err(FireError::ShapeMismatch(format!(
                        "embedding_bag_backward: max_indices shape {} does not match expected {}",
                        mv.shape, out_shape
                    )));
                }
            }
            record_meta_op();
            Ok((
                need_weight_grad.then(|| meta::empty_output(weight.shape, weight.dtype)),
                (need_psw_grad && per_sample_weights.is_some())
                    .then(|| meta::empty_output(indices.shape, weight.dtype)),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_opt_pair(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hw = host_copy_buffer(weight)?;
                let hi = host_copy_buffer(indices)?;
                let ho = offsets.map(host_copy_buffer).transpose()?;
                let hp = per_sample_weights.map(host_copy_buffer).transpose()?;
                let hm = max_indices.map(host_copy_buffer).transpose()?;
                let ov = offsets.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
                let pv = per_sample_weights
                    .zip(hp.as_ref())
                    .map(|(v, b)| rebind_view(v, b));
                let mv = max_indices.zip(hm.as_ref()).map(|(v, b)| rebind_view(v, b));
                cpu_embedding_bag_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(weight, &hw),
                    rebind_view(indices, &hi),
                    ov,
                    mode,
                    pv,
                    mv,
                    padding_idx,
                    need_weight_grad,
                    need_psw_grad,
                )
            })
        }
    }
}

/// Dispatches CSR SpMM `C[m, n] = A_csr[m, k] @ B[k, n]` across CPU, native OpenCL iGPU
/// (`F32`/`F16`/`BF16`, zero CPU fallback), and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_csr_spmm_dispatch(
    crow: TensorView<'_>,
    col: TensorView<'_>,
    values: TensorView<'_>,
    dense_b: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<StorageBuffer> {
    let dev = values.device();
    ensure_same_device(dev, crow.device(), "csr_spmm")?;
    ensure_same_device(dev, col.device(), "csr_spmm")?;
    ensure_same_device(dev, dense_b.device(), "csr_spmm")?;
    match dev {
        Device::Cpu => {
            let out = cpu_csr_spmm(cpu_pool(), crow, col, values, dense_b, m, k, n)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(values.dtype) {
                let (out, cu, hit) = ctx.run_csr_spmm(crow, col, values, dense_b, m, k, n)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hcrow = host_copy_buffer(crow)?;
            let hcol = host_copy_buffer(col)?;
            let hval = host_copy_buffer(values)?;
            let hb = host_copy_buffer(dense_b)?;
            let cpu_out = cpu_csr_spmm(
                cpu_pool(),
                rebind_view(crow, &hcrow),
                rebind_view(col, &hcol),
                rebind_view(values, &hval),
                rebind_view(dense_b, &hb),
                m,
                k,
                n,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
            record_meta_op();
            Ok(meta::empty_output(&out_shape, values.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            if let Some(res) = crate::dispatch_cuda_rocm_wave12::try_run_csr_spmm_gpu(
                crow, col, values, dense_b, m, k, n,
            ) {
                return res;
            }
            run_discrete_gpu_host_fallback(dev, || {
                let hcrow = host_copy_buffer(crow)?;
                let hcol = host_copy_buffer(col)?;
                let hval = host_copy_buffer(values)?;
                let hb = host_copy_buffer(dense_b)?;
                cpu_csr_spmm(
                    cpu_pool(),
                    rebind_view(crow, &hcrow),
                    rebind_view(col, &hcol),
                    rebind_view(values, &hval),
                    rebind_view(dense_b, &hb),
                    m,
                    k,
                    n,
                )
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::Strides;

    fn test_devices() -> Vec<Device> {
        let mut devs = vec![Device::Cpu];
        if crate::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        devs
    }

    fn f32_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn i32_buf(dev: Device, vals: &[i32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn i64_buf(dev: Device, vals: &[i64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    #[test]
    fn conv_zero_cin_preserves_bias_fwd_and_grad_bias_bwd_cpu_and_igpu() -> FireResult<()> {
        let bias_vals = [1.5f32, -2.25f32];
        let b_shape = Shape::new(&[2]);
        let b_st = Strides::contiguous(&b_shape);

        for dev in test_devices() {
            let b_buf = f32_buf(dev, &bias_vals)?;
            let vb = TensorView {
                buf: &b_buf,
                shape: &b_shape,
                strides: &b_st,
                offset: 0,
                dtype: DType::F32,
            };
            let empty_buf = StorageBuffer::alloc_zeroed(dev, 0)?;

            // 1) conv3d: x=[2,0,2,2,2], w=[2,0,1,1,1] -> out=[2,2,2,2,2] (spatial=8)
            let x3_s = Shape::new(&[2, 0, 2, 2, 2]);
            let x3_st = Strides::contiguous(&x3_s);
            let w3_s = Shape::new(&[2, 0, 1, 1, 1]);
            let w3_st = Strides::contiguous(&w3_s);
            let vx3 = TensorView {
                buf: &empty_buf,
                shape: &x3_s,
                strides: &x3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vw3 = TensorView {
                buf: &empty_buf,
                shape: &w3_s,
                strides: &w3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let p3 = Conv3dParams::default();
            let (out_s, out_b) = run_conv3d(vx3, vw3, Some(vb), p3)?;
            assert_eq!(out_s.dims(), &[2, 2, 2, 2, 2]);
            let out_v = out_b.copy_to_host_f32()?;
            for batch in 0..2 {
                for (ch, &bv) in bias_vals.iter().enumerate() {
                    let base = (batch * 2 + ch) * 8;
                    assert!(out_v[base..base + 8].iter().all(|&v| v == bv));
                }
            }
            let (_, out_nb) = run_conv3d(vx3, vw3, None, p3)?;
            assert!(out_nb.copy_to_host_f32()?.iter().all(|&v| v == 0.0));

            let go3_vals: Vec<f32> = (0..32)
                .map(|i| if (i / 8) % 2 == 0 { 2.0 } else { -3.0 })
                .collect();
            let go3_b = f32_buf(dev, &go3_vals)?;
            let go3_st = Strides::contiguous(&out_s);
            let vgo3 = TensorView {
                buf: &go3_b,
                shape: &out_s,
                strides: &go3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let (gx3, gw3, gb3) = run_conv3d_backward(vgo3, vx3, vw3, true, p3)?;
            assert_eq!(gx3.byte_len(), 0);
            assert_eq!(gw3.byte_len(), 0);
            assert_eq!(
                gb3.ok_or_else(|| FireError::BackendError("missing gb3".into()))?
                    .copy_to_host_f32()?,
                vec![32.0, -48.0]
            );

            // 2) conv_transpose1d: x=[2,0,3], w=[0,2,2] -> out=[2,2,4] (spatial=4)
            let xt1_s = Shape::new(&[2, 0, 3]);
            let xt1_st = Strides::contiguous(&xt1_s);
            let wt1_s = Shape::new(&[0, 2, 2]);
            let wt1_st = Strides::contiguous(&wt1_s);
            let vxt1 = TensorView {
                buf: &empty_buf,
                shape: &xt1_s,
                strides: &xt1_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vwt1 = TensorView {
                buf: &empty_buf,
                shape: &wt1_s,
                strides: &wt1_st,
                offset: 0,
                dtype: DType::F32,
            };
            let pt1 = ConvTranspose1dParams::default();
            let (ot1_s, ot1_b) = run_conv_transpose1d(vxt1, vwt1, Some(vb), pt1)?;
            assert_eq!(ot1_s.dims(), &[2, 2, 4]);
            let ot1_v = ot1_b.copy_to_host_f32()?;
            for batch in 0..2 {
                for (ch, &bv) in bias_vals.iter().enumerate() {
                    let base = (batch * 2 + ch) * 4;
                    assert!(ot1_v[base..base + 4].iter().all(|&v| v == bv));
                }
            }
            let got1_vals: Vec<f32> = (0..16)
                .map(|i| if (i / 4) % 2 == 0 { 1.5 } else { -2.0 })
                .collect();
            let got1_b = f32_buf(dev, &got1_vals)?;
            let got1_st = Strides::contiguous(&ot1_s);
            let (_, _, gbt1) = run_conv_transpose1d_backward(
                TensorView {
                    buf: &got1_b,
                    shape: &ot1_s,
                    strides: &got1_st,
                    offset: 0,
                    dtype: DType::F32,
                },
                vxt1,
                vwt1,
                true,
                pt1,
            )?;
            assert_eq!(
                gbt1.ok_or_else(|| FireError::BackendError("missing gbt1".into()))?
                    .copy_to_host_f32()?,
                vec![12.0, -16.0]
            );

            // 3) conv_transpose2d: x=[2,0,2,2], w=[0,2,1,1] -> out=[2,2,2,2] (spatial=4)
            let xt2_s = Shape::new(&[2, 0, 2, 2]);
            let xt2_st = Strides::contiguous(&xt2_s);
            let wt2_s = Shape::new(&[0, 2, 1, 1]);
            let wt2_st = Strides::contiguous(&wt2_s);
            let vxt2 = TensorView {
                buf: &empty_buf,
                shape: &xt2_s,
                strides: &xt2_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vwt2 = TensorView {
                buf: &empty_buf,
                shape: &wt2_s,
                strides: &wt2_st,
                offset: 0,
                dtype: DType::F32,
            };
            let pt2 = ConvTranspose2dParams::default();
            let (ot2_s, ot2_b) = run_conv_transpose2d(vxt2, vwt2, Some(vb), pt2)?;
            assert_eq!(ot2_s.dims(), &[2, 2, 2, 2]);
            assert_eq!(ot2_b.copy_to_host_f32()?, ot1_v);
            let got2_st = Strides::contiguous(&ot2_s);
            let (_, _, gbt2) = run_conv_transpose2d_backward(
                TensorView {
                    buf: &got1_b,
                    shape: &ot2_s,
                    strides: &got2_st,
                    offset: 0,
                    dtype: DType::F32,
                },
                vxt2,
                vwt2,
                true,
                pt2,
            )?;
            assert_eq!(
                gbt2.ok_or_else(|| FireError::BackendError("missing gbt2".into()))?
                    .copy_to_host_f32()?,
                vec![12.0, -16.0]
            );

            // 4) conv_transpose3d: x=[2,0,2,2,2], w=[0,2,1,1,1] -> out=[2,2,2,2,2] (spatial=8)
            let xt3_s = Shape::new(&[2, 0, 2, 2, 2]);
            let xt3_st = Strides::contiguous(&xt3_s);
            let wt3_s = Shape::new(&[0, 2, 1, 1, 1]);
            let wt3_st = Strides::contiguous(&wt3_s);
            let vxt3 = TensorView {
                buf: &empty_buf,
                shape: &xt3_s,
                strides: &xt3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vwt3 = TensorView {
                buf: &empty_buf,
                shape: &wt3_s,
                strides: &wt3_st,
                offset: 0,
                dtype: DType::F32,
            };
            let pt3 = ConvTranspose3dParams::default();
            let (ot3_s, ot3_b) = run_conv_transpose3d(vxt3, vwt3, Some(vb), pt3)?;
            assert_eq!(ot3_s.dims(), &[2, 2, 2, 2, 2]);
            assert_eq!(ot3_b.copy_to_host_f32()?, out_v);
            let (_, _, gbt3) = run_conv_transpose3d_backward(vgo3, vxt3, vwt3, true, pt3)?;
            assert_eq!(
                gbt3.ok_or_else(|| FireError::BackendError("missing gbt3".into()))?
                    .copy_to_host_f32()?,
                vec![32.0, -48.0]
            );
        }
        Ok(())
    }

    #[test]
    fn embedding_bag_forward_empty_and_zero_vocab_validation_cpu_and_igpu() -> FireResult<()> {
        for dev in test_devices() {
            let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;

            // 1) V=0, D=3, num_indices=0, offsets=[0, 0] -> zeroed output + -1 max_indices
            let w0_s = Shape::new(&[0, 3]);
            let w0_st = Strides::contiguous(&w0_s);
            let i0_s = Shape::new(&[0]);
            let i0_st = Strides::contiguous(&i0_s);
            let o2_s = Shape::new(&[2]);
            let o2_st = Strides::contiguous(&o2_s);
            let off_ok = i64_buf(dev, &[0, 0])?;
            let off_bad = i64_buf(dev, &[0, 1])?;

            let vw0 = TensorView {
                buf: &empty_b,
                shape: &w0_s,
                strides: &w0_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vi0 = TensorView {
                buf: &empty_b,
                shape: &i0_s,
                strides: &i0_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vo_ok = TensorView {
                buf: &off_ok,
                shape: &o2_s,
                strides: &o2_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vo_bad = TensorView {
                buf: &off_bad,
                shape: &o2_s,
                strides: &o2_st,
                offset: 0,
                dtype: DType::I64,
            };

            let (s_max, out_max, max_idx) =
                run_embedding_bag(vw0, vi0, Some(vo_ok), EmbeddingBagMode::Max, None, None)?;
            assert_eq!(s_max.dims(), &[2, 3]);
            assert_eq!(out_max.copy_to_host_f32()?, vec![0.0; 6]);
            assert_eq!(
                max_idx
                    .ok_or_else(|| FireError::BackendError("missing max_indices".into()))?
                    .copy_to_host_i32()?,
                vec![-1i32; 6]
            );
            assert!(matches!(
                run_embedding_bag(vw0, vi0, Some(vo_bad), EmbeddingBagMode::Sum, None, None),
                Err(FireError::InvalidArgument(_))
            ));

            // 2) Empty output (D=0) still validates OOB indices and bad offsets.
            let wd0_s = Shape::new(&[4, 0]);
            let wd0_st = Strides::contiguous(&wd0_s);
            let i_oob_s = Shape::new(&[2]);
            let i_oob_st = Strides::contiguous(&i_oob_s);
            let i_oob_b = i64_buf(dev, &[0, 9])?;
            let off_1d = i64_buf(dev, &[0, 1])?;
            let off_1d_bad = i64_buf(dev, &[1, 2])?;
            assert!(matches!(
                run_embedding_bag(
                    TensorView {
                        buf: &empty_b,
                        shape: &wd0_s,
                        strides: &wd0_st,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &i_oob_b,
                        shape: &i_oob_s,
                        strides: &i_oob_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    Some(TensorView {
                        buf: &off_1d,
                        shape: &o2_s,
                        strides: &o2_st,
                        offset: 0,
                        dtype: DType::I64,
                    }),
                    EmbeddingBagMode::Sum,
                    None,
                    None,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            let i_ok_b = i64_buf(dev, &[0, 1])?;
            assert!(matches!(
                run_embedding_bag(
                    TensorView {
                        buf: &empty_b,
                        shape: &wd0_s,
                        strides: &wd0_st,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &i_ok_b,
                        shape: &i_oob_s,
                        strides: &i_oob_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    Some(TensorView {
                        buf: &off_1d_bad,
                        shape: &o2_s,
                        strides: &o2_st,
                        offset: 0,
                        dtype: DType::I64,
                    }),
                    EmbeddingBagMode::Sum,
                    None,
                    None,
                ),
                Err(FireError::InvalidArgument(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn embedding_bag_backward_bounds_and_max_indices_validation_cpu_and_igpu() -> FireResult<()> {
        let w_s = Shape::new(&[4, 2]);
        let w_st = Strides::contiguous(&w_s);
        let go_s = Shape::new(&[2, 2]);
        let go_st = Strides::contiguous(&go_s);
        let idx_s = Shape::new(&[3]);
        let idx_st = Strides::contiguous(&idx_s);
        let off_s = Shape::new(&[2]);
        let off_st = Strides::contiguous(&off_s);

        for dev in test_devices() {
            let w_b = f32_buf(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
            let go_b = f32_buf(dev, &[1.0, 2.0, 3.0, 4.0])?;
            let idx_ok = i64_buf(dev, &[0, 2, 3])?;
            let idx_oob = i64_buf(dev, &[0, 4, 3])?;
            let idx_neg = i64_buf(dev, &[0, -1, 3])?;
            let off_ok = i64_buf(dev, &[0, 2])?;
            let off_bad = i64_buf(dev, &[1, 2])?;
            let psw_b = f32_buf(dev, &[1.0, 2.0, 3.0])?;
            // Valid max_indices placed at offset 3 surrounded by invalid sentinels.
            let max_padded = i32_buf(dev, &[99, 99, 99, 2, 0, 3, -1, 99])?;
            let max_oob = i32_buf(dev, &[2, 0, 5, 3])?;

            let vw = TensorView {
                buf: &w_b,
                shape: &w_s,
                strides: &w_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vgo = TensorView {
                buf: &go_b,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vi_ok = TensorView {
                buf: &idx_ok,
                shape: &idx_s,
                strides: &idx_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vi_oob = TensorView {
                buf: &idx_oob,
                shape: &idx_s,
                strides: &idx_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vi_neg = TensorView {
                buf: &idx_neg,
                shape: &idx_s,
                strides: &idx_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vo_ok = TensorView {
                buf: &off_ok,
                shape: &off_s,
                strides: &off_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vo_bad = TensorView {
                buf: &off_bad,
                shape: &off_s,
                strides: &off_st,
                offset: 0,
                dtype: DType::I64,
            };
            let vpsw = TensorView {
                buf: &psw_b,
                shape: &idx_s,
                strides: &idx_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vmax_off = TensorView {
                buf: &max_padded,
                shape: &go_s,
                strides: &go_st,
                offset: 3,
                dtype: DType::I32,
            };
            let vmax_oob = TensorView {
                buf: &max_oob,
                shape: &go_s,
                strides: &go_st,
                offset: 0,
                dtype: DType::I32,
            };

            // 1) Max mode missing max_indices -> InvalidArgument.
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    vi_ok,
                    Some(vo_ok),
                    EmbeddingBagMode::Max,
                    None,
                    None,
                    None,
                    true,
                    false,
                ),
                Err(FireError::InvalidArgument(_))
            ));
            // 2) Max mode undersized max_indices -> ShapeMismatch.
            let small_s = Shape::new(&[1, 2]);
            let small_st = Strides::contiguous(&small_s);
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    vi_ok,
                    Some(vo_ok),
                    EmbeddingBagMode::Max,
                    None,
                    Some(TensorView {
                        buf: &max_padded,
                        shape: &small_s,
                        strides: &small_st,
                        offset: 3,
                        dtype: DType::I32,
                    }),
                    None,
                    true,
                    false,
                ),
                Err(FireError::ShapeMismatch(_))
            ));
            // 3) Max mode wrong dtype max_indices -> DTypeMismatch.
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    vi_ok,
                    Some(vo_ok),
                    EmbeddingBagMode::Max,
                    None,
                    Some(vgo),
                    None,
                    true,
                    false,
                ),
                Err(FireError::DTypeMismatch(_))
            ));
            // 4) Max mode with non-zero offset max_indices scatters to exact rows.
            let (gw_max, _) = run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_ok),
                EmbeddingBagMode::Max,
                None,
                Some(vmax_off),
                None,
                true,
                false,
            )?;
            let gw_v = gw_max
                .ok_or_else(|| FireError::BackendError("missing gw_max".into()))?
                .copy_to_host_f32()?;
            // bag0: col0->row2 (+1.0), col1->row0 (+2.0); bag1: col0->row3 (+3.0), col1->-1 (skip)
            assert_eq!(gw_v, vec![0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0]);

            // 5) OOB indices / max_indices / bad offsets rejected across weight & psw backward.
            for bad_vi in [vi_oob, vi_neg] {
                assert!(matches!(
                    run_embedding_bag_backward(
                        vgo,
                        vw,
                        bad_vi,
                        Some(vo_ok),
                        EmbeddingBagMode::Sum,
                        Some(vpsw),
                        None,
                        None,
                        true,
                        true,
                    ),
                    Err(FireError::OutOfBounds(_))
                ));
                assert!(matches!(
                    run_embedding_bag_backward(
                        vgo,
                        vw,
                        bad_vi,
                        Some(vo_ok),
                        EmbeddingBagMode::Sum,
                        Some(vpsw),
                        None,
                        None,
                        false,
                        true,
                    ),
                    Err(FireError::OutOfBounds(_))
                ));
            }
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    vi_ok,
                    Some(vo_ok),
                    EmbeddingBagMode::Max,
                    None,
                    Some(vmax_oob),
                    None,
                    true,
                    false,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    vi_ok,
                    Some(vo_bad),
                    EmbeddingBagMode::Sum,
                    Some(vpsw),
                    None,
                    None,
                    false,
                    true,
                ),
                Err(FireError::InvalidArgument(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn csr_spmm_empty_output_validates_indices_cpu_and_igpu() -> FireResult<()> {
        let crow_s = Shape::new(&[3]);
        let crow_st = Strides::contiguous(&crow_s);
        let nnz_s = Shape::new(&[1]);
        let nnz_st = Strides::contiguous(&nnz_s);
        let b_s = Shape::new(&[3, 0]);
        let b_st = Strides::contiguous(&b_s);

        for dev in test_devices() {
            let crow_ok = i64_buf(dev, &[0, 1, 1])?;
            let crow_bad = i64_buf(dev, &[0, 2, 1])?;
            let col_ok = i64_buf(dev, &[2])?;
            let col_oob = i64_buf(dev, &[3])?;
            let vals_b = f32_buf(dev, &[1.0])?;
            let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;

            let vval = TensorView {
                buf: &vals_b,
                shape: &nnz_s,
                strides: &nnz_st,
                offset: 0,
                dtype: DType::F32,
            };
            let vb = TensorView {
                buf: &empty_b,
                shape: &b_s,
                strides: &b_st,
                offset: 0,
                dtype: DType::F32,
            };

            let out = run_csr_spmm_dispatch(
                TensorView {
                    buf: &crow_ok,
                    shape: &crow_s,
                    strides: &crow_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                TensorView {
                    buf: &col_ok,
                    shape: &nnz_s,
                    strides: &nnz_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                vval,
                vb,
                2,
                3,
                0,
            )?;
            assert_eq!(out.byte_len(), 0);

            assert!(matches!(
                run_csr_spmm_dispatch(
                    TensorView {
                        buf: &crow_bad,
                        shape: &crow_s,
                        strides: &crow_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    TensorView {
                        buf: &col_ok,
                        shape: &nnz_s,
                        strides: &nnz_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    vval,
                    vb,
                    2,
                    3,
                    0,
                ),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                run_csr_spmm_dispatch(
                    TensorView {
                        buf: &crow_ok,
                        shape: &crow_s,
                        strides: &crow_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    TensorView {
                        buf: &col_oob,
                        shape: &nnz_s,
                        strides: &nnz_st,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    vval,
                    vb,
                    2,
                    3,
                    0,
                ),
                Err(FireError::OutOfBounds(_))
            ));
        }
        Ok(())
    }
}
