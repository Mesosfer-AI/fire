//! Backend dispatchers for Wave 9 4D/5D `affine_grid`, `grid_sample` (forward + `grad_input` +
//! `grad_grid`), 1D/3D pooling (`max_pool1d/3d`, `avg_pool1d/3d`, `adaptive_avg/max_pool1d/3d`),
//! and `max_unpool2d` across CPU, OpenCL iGPU (zero fallback for `F32`/`F16`/`BF16`), and Meta.

use fire_types::{DType, Device, FireResult, Shape};

use crate::cpu::grid_pool_adv as cpu_ops;
use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_opt_pair, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_shaped_pair,
};
use crate::dispatch_cuda_rocm_wave12;
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

// ============================================================================
// Public Types (Re-exported at crate root via `pub use dispatch_adv_vision::*;`)
// ============================================================================

/// Interpolation mode for 4D/5D `grid_sample` matching `torch.nn.functional.grid_sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridSampleMode {
    #[default]
    Bilinear,
    Nearest,
    Bicubic,
}

/// Out-of-bounds padding mode for 4D/5D `grid_sample` matching `torch.nn.functional.grid_sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GridSamplePaddingMode {
    #[default]
    Zeros,
    Border,
    Reflection,
}

/// Parameters for 1D pooling (`max_pool1d` / `avg_pool1d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool1dParams {
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

/// Parameters for 3D pooling (`max_pool3d` / `avg_pool3d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool3dParams {
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

/// Parameters for 2D max unpooling (`max_unpool2d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxUnpool2dParams {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub output_size: Option<[usize; 2]>,
}

// ============================================================================
// 1. Affine Grid (4D & 5D, Forward & Backward)
// ============================================================================

/// Dispatches 4D/5D `affine_grid` forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_affine_grid(
    theta: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_affine_grid(&theta, size)?;
    match theta.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_affine_grid(cpu_pool(), theta, size, align_corners)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(theta.dtype) {
                let (shape, out, cu, hit) = ctx.run_affine_grid(theta, size, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ht = host_copy_buffer(theta)?;
            let (shape, cpu_out) =
                cpu_ops::run_affine_grid(cpu_pool(), rebind_view(theta, &ht), size, align_corners)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, theta.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if let Some(res) =
                dispatch_cuda_rocm_wave12::try_run_affine_grid_gpu(theta, size, align_corners)
            {
                return Ok((out_shape, res?));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let ht = host_copy_buffer(theta)?;
                cpu_ops::run_affine_grid(cpu_pool(), rebind_view(theta, &ht), size, align_corners)
            })
        }
    }
}

/// Dispatches 4D/5D `affine_grid` backward (`grad_theta`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_affine_grid_backward(
    grad_grid: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_affine_grid_backward(&grad_grid, size)?;
    match grad_grid.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu_ops::run_affine_grid_backward(cpu_pool(), grad_grid, size, align_corners)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_grid.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_affine_grid_backward(grad_grid, size, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hg = host_copy_buffer(grad_grid)?;
            let (shape, cpu_out) = cpu_ops::run_affine_grid_backward(
                cpu_pool(),
                rebind_view(grad_grid, &hg),
                size,
                align_corners,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, grad_grid.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hg = host_copy_buffer(grad_grid)?;
                cpu_ops::run_affine_grid_backward(
                    cpu_pool(),
                    rebind_view(grad_grid, &hg),
                    size,
                    align_corners,
                )
            })
        }
    }
}

// ============================================================================
// 2. Grid Sample (4D & 5D, Forward & Backward)
// ============================================================================

/// Dispatches 4D/5D `grid_sample` forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_grid_sample(
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(input.device(), grid.device(), "grid_sample")?;
    let out_shape =
        cpu_ops::validate_grid_sample(&input, &grid, mode, padding_mode, align_corners)?;
    match input.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_grid_sample(
                cpu_pool(),
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            )?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_grid_sample(input, grid, mode, padding_mode, align_corners)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hi = host_copy_buffer(input)?;
            let hg = host_copy_buffer(grid)?;
            let (shape, cpu_out) = cpu_ops::run_grid_sample(
                cpu_pool(),
                rebind_view(input, &hi),
                rebind_view(grid, &hg),
                mode,
                padding_mode,
                align_corners,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, input.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let mode_u32 = match mode {
                GridSampleMode::Bilinear => 0u32,
                GridSampleMode::Nearest => 1u32,
                GridSampleMode::Bicubic => 2u32,
            };
            let pad_u32 = match padding_mode {
                GridSamplePaddingMode::Zeros => 0u32,
                GridSamplePaddingMode::Border => 1u32,
                GridSamplePaddingMode::Reflection => 2u32,
            };
            if let Some(res) = dispatch_cuda_rocm_wave12::try_run_grid_sample_fwd_gpu(
                input,
                grid,
                mode_u32,
                pad_u32,
                align_corners,
            ) {
                return Ok((out_shape, res?));
            }
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hi = host_copy_buffer(input)?;
                let hg = host_copy_buffer(grid)?;
                cpu_ops::run_grid_sample(
                    cpu_pool(),
                    rebind_view(input, &hi),
                    rebind_view(grid, &hg),
                    mode,
                    padding_mode,
                    align_corners,
                )
            })
        }
    }
}

/// Dispatches 4D/5D `grid_sample` backward (`(Option<grad_input>, Option<grad_grid>)`)
/// natively across CPU, OpenCL iGPU, and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_grid_sample_backward(
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
    need_grad_input: bool,
    need_grad_grid: bool,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), input.device(), "grid_sample_backward")?;
    ensure_same_device(input.device(), grid.device(), "grid_sample_backward")?;
    let _out_shape = cpu_ops::validate_grid_sample_backward(
        &grad_out,
        &input,
        &grid,
        mode,
        padding_mode,
        align_corners,
    )?;
    match input.device() {
        Device::Cpu => {
            let (gi, gg) = cpu_ops::run_grid_sample_backward(
                cpu_pool(),
                grad_out,
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
                need_grad_input,
                need_grad_grid,
            )?;
            record_cpu_op();
            Ok((gi.map(StorageBuffer::Cpu), gg.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (gi, gg, cu, hit) = ctx.run_grid_sample_backward(
                    grad_out,
                    input,
                    grid,
                    mode,
                    padding_mode,
                    align_corners,
                    need_grad_input,
                    need_grad_grid,
                )?;
                record_igpu_op(cu, hit);
                return Ok((gi.map(StorageBuffer::Igpu), gg.map(StorageBuffer::Igpu)));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(input)?;
            let hg = host_copy_buffer(grid)?;
            let (gi, gg) = cpu_ops::run_grid_sample_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(input, &hi),
                rebind_view(grid, &hg),
                mode,
                padding_mode,
                align_corners,
                need_grad_input,
                need_grad_grid,
            )?;
            record_fallback_op();
            let gi_dev = gi
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            let gg_dev = gg
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            Ok((gi_dev, gg_dev))
        }
        Device::Meta => {
            record_meta_op();
            let gi = need_grad_input.then(|| meta::empty_output(input.shape, input.dtype));
            let gg = need_grad_grid.then(|| meta::empty_output(grid.shape, grid.dtype));
            Ok((gi, gg))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if !need_grad_input && !need_grad_grid {
                ensure_discrete_gpu_ready(dev)?;
                return Ok((None, None));
            }
            let mode_u32 = match mode {
                GridSampleMode::Bilinear => 0u32,
                GridSampleMode::Nearest => 1u32,
                GridSampleMode::Bicubic => 2u32,
            };
            let pad_u32 = match padding_mode {
                GridSamplePaddingMode::Zeros => 0u32,
                GridSamplePaddingMode::Border => 1u32,
                GridSamplePaddingMode::Reflection => 2u32,
            };
            if let Some(res) = dispatch_cuda_rocm_wave12::try_run_grid_sample_bwd_gpu(
                grad_out,
                input,
                grid,
                mode_u32,
                pad_u32,
                align_corners,
            ) {
                let (gi, gg) = res?;
                return Ok((need_grad_input.then_some(gi), need_grad_grid.then_some(gg)));
            }
            run_discrete_gpu_host_fallback_opt_pair(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hi = host_copy_buffer(input)?;
                let hg = host_copy_buffer(grid)?;
                cpu_ops::run_grid_sample_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(input, &hi),
                    rebind_view(grid, &hg),
                    mode,
                    padding_mode,
                    align_corners,
                    need_grad_input,
                    need_grad_grid,
                )
            })
        }
    }
}

// ============================================================================
// 3. 1D Pooling (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)
// ============================================================================

/// Dispatches 1D max pooling (`[C, L]` or `[N, C, L]`) returning `(shape, vals, indices_i32)`.
pub fn run_max_pool1d(
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool1d(&x, params, false, "max_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_max_pool1d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool1d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_max_pool1d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_max_pool1d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 1D max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_pool1d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool1d_bwd_impl(grad_out, indices, in_shape, "max_pool1d_backward")
}

fn dispatch_max_pool1d_bwd_impl(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), op_name)?;
    cpu_ops::validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
    match grad_out.device() {
        Device::Cpu => {
            let out =
                cpu_ops::run_max_pool1d_backward(cpu_pool(), grad_out, indices, in_shape, op_name)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_pool1d_backward(grad_out, indices, in_shape, op_name)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )
        }),
    }
}

/// Dispatches 1D average pooling (`[C, L]` or `[N, C, L]`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool1d(
    x: TensorView<'_>,
    params: Pool1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool1d(&x, params, true, "avg_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_avg_pool1d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool1d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_avg_pool1d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_avg_pool1d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 1D average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool1d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool1dParams,
) -> FireResult<StorageBuffer> {
    let _expected = cpu_ops::validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_avg_pool1d_backward(cpu_pool(), grad_out, in_shape, params)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool1d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches 1D adaptive average pooling natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool1d(
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool1d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_adaptive_avg_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 1D adaptive average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool1d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    cpu_ops::validate_adaptive_pool1d_backward(
        &grad_out,
        in_shape,
        "adaptive_avg_pool1d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_adaptive_avg_pool1d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_adaptive_avg_pool1d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_adaptive_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_adaptive_avg_pool1d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )
        }),
    }
}

/// Dispatches 1D adaptive max pooling returning `(shape, vals, indices_i32)`.
pub fn run_adaptive_max_pool1d(
    x: TensorView<'_>,
    output_size: usize,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_adaptive_max_pool1d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool1d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_adaptive_max_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_adaptive_max_pool1d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 1D adaptive max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool1d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool1d_bwd_impl(grad_out, indices, in_shape, "adaptive_max_pool1d_backward")
}

// ============================================================================
// 4. 3D Pooling (Max, Avg, AdaptiveAvg, AdaptiveMax + Backwards)
// ============================================================================

/// Dispatches 3D max pooling (`[C, D, H, W]` or `[N, C, D, H, W]`) returning `(shape, vals, indices_i32)`.
pub fn run_max_pool3d(
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool3d(&x, params, false, "max_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_max_pool3d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool3d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_max_pool3d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_max_pool3d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 3D max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_pool3d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool3d_bwd_impl(grad_out, indices, in_shape, "max_pool3d_backward")
}

fn dispatch_max_pool3d_bwd_impl(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    op_name: &str,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), op_name)?;
    cpu_ops::validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
    match grad_out.device() {
        Device::Cpu => {
            let out =
                cpu_ops::run_max_pool3d_backward(cpu_pool(), grad_out, indices, in_shape, op_name)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_pool3d_backward(grad_out, indices, in_shape, op_name)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                op_name,
            )
        }),
    }
}

/// Dispatches 3D average pooling (`[C, D, H, W]` or `[N, C, D, H, W]`) natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool3d(
    x: TensorView<'_>,
    params: Pool3dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_pool3d(&x, params, true, "avg_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_avg_pool3d(cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool3d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_avg_pool3d(cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_avg_pool3d(cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 3D average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_avg_pool3d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool3dParams,
) -> FireResult<StorageBuffer> {
    let _expected = cpu_ops::validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_avg_pool3d_backward(cpu_pool(), grad_out, in_shape, params)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool3d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches 3D adaptive average pooling natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool3d(
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_adaptive_avg_pool3d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu_ops::run_adaptive_avg_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 3D adaptive average pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_avg_pool3d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    cpu_ops::validate_adaptive_pool3d_backward(
        &grad_out,
        in_shape,
        "adaptive_avg_pool3d_backward",
    )?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_adaptive_avg_pool3d_backward(cpu_pool(), grad_out, in_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_adaptive_avg_pool3d_backward(grad_out, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let cpu_out = cpu_ops::run_adaptive_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            cpu_ops::run_adaptive_avg_pool3d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
            )
        }),
    }
}

/// Dispatches 3D adaptive max pooling returning `(shape, vals, indices_i32)`.
pub fn run_adaptive_max_pool3d(
    x: TensorView<'_>,
    output_size: [usize; 3],
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let out_shape = cpu_ops::validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu_ops::run_adaptive_max_pool3d(cpu_pool(), x, output_size)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_adaptive_max_pool3d(x, output_size)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu_ops::run_adaptive_max_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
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
                cpu_ops::run_adaptive_max_pool3d(cpu_pool(), rebind_view(x, &hx), output_size)
            })
        }
    }
}

/// Dispatches 3D adaptive max pooling backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_adaptive_max_pool3d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    dispatch_max_pool3d_bwd_impl(grad_out, indices, in_shape, "adaptive_max_pool3d_backward")
}

// ============================================================================
// 5. MaxUnpool2d (Forward & Backward)
// ============================================================================

/// Dispatches 2D max unpooling (`[C, H, W]` or `[N, C, H, W]`, `I32`/`I64` indices)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_unpool2d(
    x: TensorView<'_>,
    indices: TensorView<'_>,
    params: MaxUnpool2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), indices.device(), "max_unpool2d")?;
    let out_shape = cpu_ops::validate_max_unpool2d(&x, &indices, params)?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu_ops::run_max_unpool2d(cpu_pool(), x, indices, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_max_unpool2d(x, indices, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hi = host_copy_buffer(indices)?;
            let (shape, cpu_out) = cpu_ops::run_max_unpool2d(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(indices, &hi),
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_shape.clone(), meta::empty_output(&out_shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hi = host_copy_buffer(indices)?;
                cpu_ops::run_max_unpool2d(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(indices, &hi),
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D max unpooling backward (`grad_x[i] = grad_out[indices[i]]`)
/// natively across CPU, OpenCL iGPU, and Meta.
pub fn run_max_unpool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
    params: MaxUnpool2dParams,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "max_unpool2d_backward")?;
    let _out_shape =
        cpu_ops::validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                grad_out,
                indices,
                in_shape,
                params,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_max_unpool2d_backward(grad_out, indices, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu_ops::run_max_unpool2d_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(indices, &hi),
                in_shape,
                params,
            )
        }),
    }
}

// ============================================================================
// Comprehensive Unit Tests (CPU F32/F64/F16/BF16, Meta, Errors, Live iGPU Zero-Fallback)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{execution_stats, igpu_is_available, run_max_pool2d, Pool2dParams};
    use fire_types::{FireError, Strides};

    fn make_f32_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_f64_buf(vals: &[f64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(Device::Cpu, &bytes)
    }

    fn make_f16_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_bf16_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_i32_buf(dev: Device, vals: &[i32]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn make_i64_buf(dev: Device, vals: &[i64]) -> FireResult<StorageBuffer> {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes)
    }

    fn read_float_vec(buf: &StorageBuffer, dtype: DType) -> FireResult<Vec<f32>> {
        let bytes = buf.copy_to_host_bytes()?;
        let elem_sz = dtype.byte_size();
        let n = bytes.len() / elem_sz;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(crate::cpu::read_float_at(&bytes, dtype, i)?);
        }
        Ok(out)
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

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{ctx}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
            );
        }
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{ctx}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
            );
        }
    }

    fn det_vals_f64(n: usize, seed: f64) -> Vec<f64> {
        (0..n)
            .map(|i| ((i as f64 + 1.0) * 0.37 + seed * 1.13).sin() * 1.3 + 0.15)
            .collect()
    }

    fn det_vals_f32(n: usize, seed: f64) -> Vec<f32> {
        det_vals_f64(n, seed)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }

    fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    // ---- 1. Affine Grid 4D & 5D (F64 gradcheck + PyTorch parity + Meta) ----

    #[test]
    fn affine_grid_4d_and_5d_f64_gradcheck_and_unit_dim() -> FireResult<()> {
        let eps = 1e-6f64;
        // 4D with H=1, W=3 exact PyTorch values
        let th4_vals = vec![1.0, 0.2, -0.3, -0.1, 0.8, 0.4];
        let th4_s = Shape::new(&[1, 2, 3]);
        let th4_st = Strides::contiguous(&th4_s);
        let th4_b = make_f64_buf(&th4_vals)?;

        let (gs_false, gb_false) = run_affine_grid(
            view(&th4_b, &th4_s, &th4_st, DType::F64),
            &[1, 2, 1, 3],
            false,
        )?;
        assert_eq!(gs_false.dims(), &[1, 1, 3, 2]);
        assert_close_f64(
            &gb_false.copy_to_host_f64()?,
            &[
                -2.0 / 3.0 - 0.3,
                0.1 * (2.0 / 3.0) + 0.4,
                -0.3,
                0.4,
                2.0 / 3.0 - 0.3,
                -0.1 * (2.0 / 3.0) + 0.4,
            ],
            1e-12,
            "affine4d_ac_false",
        );

        let (gs_true, gb_true) = run_affine_grid(
            view(&th4_b, &th4_s, &th4_st, DType::F64),
            &[1, 2, 1, 3],
            true,
        )?;
        assert_eq!(gs_true.dims(), &[1, 1, 3, 2]);
        assert_close_f64(
            &gb_true.copy_to_host_f64()?,
            &[-1.3, 0.5, -0.3, 0.4, 0.7, 0.3],
            1e-12,
            "affine4d_ac_true",
        );

        // 4D & 5D finite-difference gradcheck
        for ac in [false, true] {
            let size4 = [2, 3, 3, 4];
            let th_s = Shape::new(&[2, 2, 3]);
            let th_st = Strides::contiguous(&th_s);
            let mut th = det_vals_f64(12, 1.0);
            let th_b = make_f64_buf(&th)?;
            let (out_s, _) = run_affine_grid(view(&th_b, &th_s, &th_st, DType::F64), &size4, ac)?;
            let out_st = Strides::contiguous(&out_s);
            let w = det_vals_f64(out_s.numel(), 2.0);
            let wb = make_f64_buf(&w)?;
            let (gt_s, gt_b) =
                run_affine_grid_backward(view(&wb, &out_s, &out_st, DType::F64), &size4, ac)?;
            assert_eq!(gt_s, th_s);
            let analytic = gt_b.copy_to_host_f64()?;
            for idx in 0..th.len() {
                let orig = th[idx];
                th[idx] = orig + eps;
                let bp = make_f64_buf(&th)?;
                let fp = run_affine_grid(view(&bp, &th_s, &th_st, DType::F64), &size4, ac)?
                    .1
                    .copy_to_host_f64()?;
                th[idx] = orig - eps;
                let bm = make_f64_buf(&th)?;
                let fm = run_affine_grid(view(&bm, &th_s, &th_st, DType::F64), &size4, ac)?
                    .1
                    .copy_to_host_f64()?;
                th[idx] = orig;
                let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                assert!((analytic[idx] - num).abs() < 1e-7, "affine4d grad[{idx}]");
            }

            let size5 = [2, 2, 2, 3, 2];
            let th5_s = Shape::new(&[2, 3, 4]);
            let th5_st = Strides::contiguous(&th5_s);
            let mut th5 = det_vals_f64(24, 3.0);
            let th5_b = make_f64_buf(&th5)?;
            let (o5_s, _) = run_affine_grid(view(&th5_b, &th5_s, &th5_st, DType::F64), &size5, ac)?;
            let o5_st = Strides::contiguous(&o5_s);
            let w5 = det_vals_f64(o5_s.numel(), 4.0);
            let w5b = make_f64_buf(&w5)?;
            let (gt5_s, gt5_b) =
                run_affine_grid_backward(view(&w5b, &o5_s, &o5_st, DType::F64), &size5, ac)?;
            assert_eq!(gt5_s, th5_s);
            let analytic5 = gt5_b.copy_to_host_f64()?;
            for idx in 0..th5.len() {
                let orig = th5[idx];
                th5[idx] = orig + eps;
                let bp = make_f64_buf(&th5)?;
                let fp = run_affine_grid(view(&bp, &th5_s, &th5_st, DType::F64), &size5, ac)?
                    .1
                    .copy_to_host_f64()?;
                th5[idx] = orig - eps;
                let bm = make_f64_buf(&th5)?;
                let fm = run_affine_grid(view(&bm, &th5_s, &th5_st, DType::F64), &size5, ac)?
                    .1
                    .copy_to_host_f64()?;
                th5[idx] = orig;
                let num = (dot_f64(&fp, &w5) - dot_f64(&fm, &w5)) / (2.0 * eps);
                assert!((analytic5[idx] - num).abs() < 1e-7, "affine5d grad[{idx}]");
            }
        }
        Ok(())
    }

    // ---- 2. Grid Sample 4D & 5D (All Modes/Padding/AlignCorners F64 Gradcheck) ----

    #[test]
    fn grid_sample_4d_and_5d_f64_gradcheck_all_modes() -> FireResult<()> {
        let eps = 1e-6f64;
        // 4D smooth grid coordinates (avoid exact integer pixel boundaries for finite-diff)
        let in4_s = Shape::new(&[1, 2, 3, 4]);
        let in4_st = Strides::contiguous(&in4_s);
        let g4_s = Shape::new(&[1, 2, 2, 2]);
        let g4_st = Strides::contiguous(&g4_s);
        let mut x4 = det_vals_f64(in4_s.numel(), 10.0);
        // Includes interior and OOB coords (stay away from exact reflection crease points)
        let mut g4 = vec![-1.37, 0.23, 0.47, 1.31, -0.73, -1.27, 1.43, -0.19];

        for mode in [GridSampleMode::Bilinear, GridSampleMode::Bicubic] {
            for pad in [
                GridSamplePaddingMode::Zeros,
                GridSamplePaddingMode::Border,
                GridSamplePaddingMode::Reflection,
            ] {
                for ac in [false, true] {
                    let xb = make_f64_buf(&x4)?;
                    let gb = make_f64_buf(&g4)?;
                    let (os, ob) = run_grid_sample(
                        view(&xb, &in4_s, &in4_st, DType::F64),
                        view(&gb, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                    )?;
                    assert_eq!(os.dims(), &[1, 2, 2, 2]);
                    let _ = ob.copy_to_host_f64()?;
                    let ost = Strides::contiguous(&os);
                    let w = det_vals_f64(os.numel(), 11.0);
                    let wb = make_f64_buf(&w)?;

                    let (gi_opt, gg_opt) = run_grid_sample_backward(
                        view(&wb, &os, &ost, DType::F64),
                        view(&xb, &in4_s, &in4_st, DType::F64),
                        view(&gb, &g4_s, &g4_st, DType::F64),
                        mode,
                        pad,
                        ac,
                        true,
                        true,
                    )?;
                    let gi = gi_opt
                        .ok_or_else(|| FireError::BackendError("missing gi".into()))?
                        .copy_to_host_f64()?;
                    let gg = gg_opt
                        .ok_or_else(|| FireError::BackendError("missing gg".into()))?
                        .copy_to_host_f64()?;

                    // Check grad_input
                    for i in 0..x4.len() {
                        let orig = x4[i];
                        x4[i] = orig + eps;
                        let bp = make_f64_buf(&x4)?;
                        let fp = run_grid_sample(
                            view(&bp, &in4_s, &in4_st, DType::F64),
                            view(&gb, &g4_s, &g4_st, DType::F64),
                            mode,
                            pad,
                            ac,
                        )?
                        .1
                        .copy_to_host_f64()?;
                        x4[i] = orig - eps;
                        let bm = make_f64_buf(&x4)?;
                        let fm = run_grid_sample(
                            view(&bm, &in4_s, &in4_st, DType::F64),
                            view(&gb, &g4_s, &g4_st, DType::F64),
                            mode,
                            pad,
                            ac,
                        )?
                        .1
                        .copy_to_host_f64()?;
                        x4[i] = orig;
                        let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                        assert!(
                            (gi[i] - num).abs() < 1e-6,
                            "gs4d {mode:?}/{pad:?}/ac={ac} gi[{i}]: analytic={} num={num}",
                            gi[i]
                        );
                    }
                    // Check grad_grid
                    for i in 0..g4.len() {
                        let orig = g4[i];
                        g4[i] = orig + eps;
                        let bp = make_f64_buf(&g4)?;
                        let fp = run_grid_sample(
                            view(&xb, &in4_s, &in4_st, DType::F64),
                            view(&bp, &g4_s, &g4_st, DType::F64),
                            mode,
                            pad,
                            ac,
                        )?
                        .1
                        .copy_to_host_f64()?;
                        g4[i] = orig - eps;
                        let bm = make_f64_buf(&g4)?;
                        let fm = run_grid_sample(
                            view(&xb, &in4_s, &in4_st, DType::F64),
                            view(&bm, &g4_s, &g4_st, DType::F64),
                            mode,
                            pad,
                            ac,
                        )?
                        .1
                        .copy_to_host_f64()?;
                        g4[i] = orig;
                        let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                        assert!(
                            (gg[i] - num).abs() < 1e-6,
                            "gs4d {mode:?}/{pad:?}/ac={ac} gg[{i}]: analytic={} num={num}",
                            gg[i]
                        );
                    }
                }
            }
        }

        // 5D Bilinear gradcheck across all padding modes & align_corners
        let in5_s = Shape::new(&[1, 2, 2, 3, 2]);
        let in5_st = Strides::contiguous(&in5_s);
        let g5_s = Shape::new(&[1, 2, 1, 2, 3]);
        let g5_st = Strides::contiguous(&g5_s);
        let mut x5 = det_vals_f64(in5_s.numel(), 12.0);
        let mut g5 = vec![
            -0.31, 0.27, -0.43, 1.29, -0.61, 0.37, 0.17, 1.23, -1.19, -0.83, -0.29, 0.71,
        ];
        for pad in [
            GridSamplePaddingMode::Zeros,
            GridSamplePaddingMode::Border,
            GridSamplePaddingMode::Reflection,
        ] {
            for ac in [false, true] {
                let xb = make_f64_buf(&x5)?;
                let gb = make_f64_buf(&g5)?;
                let (os, _) = run_grid_sample(
                    view(&xb, &in5_s, &in5_st, DType::F64),
                    view(&gb, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                )?;
                let ost = Strides::contiguous(&os);
                let w = det_vals_f64(os.numel(), 13.0);
                let wb = make_f64_buf(&w)?;
                let (gi_opt, gg_opt) = run_grid_sample_backward(
                    view(&wb, &os, &ost, DType::F64),
                    view(&xb, &in5_s, &in5_st, DType::F64),
                    view(&gb, &g5_s, &g5_st, DType::F64),
                    GridSampleMode::Bilinear,
                    pad,
                    ac,
                    true,
                    true,
                )?;
                let gi = gi_opt
                    .ok_or_else(|| FireError::BackendError("missing gi5".into()))?
                    .copy_to_host_f64()?;
                let gg = gg_opt
                    .ok_or_else(|| FireError::BackendError("missing gg5".into()))?
                    .copy_to_host_f64()?;

                for i in 0..x5.len() {
                    let orig = x5[i];
                    x5[i] = orig + eps;
                    let bp = make_f64_buf(&x5)?;
                    let fp = run_grid_sample(
                        view(&bp, &in5_s, &in5_st, DType::F64),
                        view(&gb, &g5_s, &g5_st, DType::F64),
                        GridSampleMode::Bilinear,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    x5[i] = orig - eps;
                    let bm = make_f64_buf(&x5)?;
                    let fm = run_grid_sample(
                        view(&bm, &in5_s, &in5_st, DType::F64),
                        view(&gb, &g5_s, &g5_st, DType::F64),
                        GridSampleMode::Bilinear,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    x5[i] = orig;
                    let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                    assert!(
                        (gi[i] - num).abs() < 1e-6,
                        "gs5d {pad:?}/ac={ac} gi[{i}]: analytic={} num={num}",
                        gi[i]
                    );
                }
                for i in 0..g5.len() {
                    let orig = g5[i];
                    g5[i] = orig + eps;
                    let bp = make_f64_buf(&g5)?;
                    let fp = run_grid_sample(
                        view(&xb, &in5_s, &in5_st, DType::F64),
                        view(&bp, &g5_s, &g5_st, DType::F64),
                        GridSampleMode::Bilinear,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    g5[i] = orig - eps;
                    let bm = make_f64_buf(&g5)?;
                    let fm = run_grid_sample(
                        view(&xb, &in5_s, &in5_st, DType::F64),
                        view(&bm, &g5_s, &g5_st, DType::F64),
                        GridSampleMode::Bilinear,
                        pad,
                        ac,
                    )?
                    .1
                    .copy_to_host_f64()?;
                    g5[i] = orig;
                    let num = (dot_f64(&fp, &w) - dot_f64(&fm, &w)) / (2.0 * eps);
                    assert!(
                        (gg[i] - num).abs() < 1e-6,
                        "gs5d {pad:?}/ac={ac} gg[{i}]: analytic={} num={num}",
                        gg[i]
                    );
                }
            }
        }
        Ok(())
    }

    // ---- 3. 1D & 3D Pooling Exact PyTorch Parity + Unbatched + F64 Gradcheck ----

    #[test]
    fn pooling_1d_and_3d_exact_semantics_and_gradcheck() -> FireResult<()> {
        let eps = 1e-6f64;

        // avg_pool1d ceil_mode + count_include_pad exact match to PyTorch
        let x1_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let s1 = Shape::new(&[1, 1, 6]);
        let st1 = Strides::contiguous(&s1);
        let b1 = make_f64_buf(&x1_vals)?;
        let p_cm_cip = Pool1dParams {
            kernel_size: 3,
            stride: 2,
            padding: 1,
            dilation: 1,
            ceil_mode: true,
            count_include_pad: true,
        };
        let (os, ob) = run_avg_pool1d(view(&b1, &s1, &st1, DType::F64), p_cm_cip)?;
        assert_eq!(os.dims(), &[1, 1, 4]);
        assert_close_f64(
            &ob.copy_to_host_f64()?,
            &[1.0, 3.0, 5.0, 3.0],
            1e-12,
            "avg1d_cm_cip",
        );

        let p_cm_nocip = Pool1dParams {
            count_include_pad: false,
            ..p_cm_cip
        };
        let (_, ob2) = run_avg_pool1d(view(&b1, &s1, &st1, DType::F64), p_cm_nocip)?;
        assert_close_f64(
            &ob2.copy_to_host_f64()?,
            &[1.5, 3.0, 5.0, 6.0],
            1e-12,
            "avg1d_cm_nocip",
        );

        // Unbatched 2D [C, L] max_pool1d with dilation=2, padding=1
        let su1 = Shape::new(&[2, 7]);
        let stu1 = Strides::contiguous(&su1);
        let mut xu1 = det_vals_f64(14, 21.0);
        let bu1 = make_f64_buf(&xu1)?;
        let pm1 = Pool1dParams {
            kernel_size: 3,
            stride: 2,
            padding: 1,
            dilation: 2,
            ceil_mode: true,
            count_include_pad: false,
        };
        let (ms1, mv1, mi1) = run_max_pool1d(view(&bu1, &su1, &stu1, DType::F64), pm1)?;
        assert_eq!(ms1.rank(), 2);
        let mst1 = Strides::contiguous(&ms1);
        let wm1 = det_vals_f64(ms1.numel(), 22.0);
        let wm1b = make_f64_buf(&wm1)?;
        let gxm1 = run_max_pool1d_backward(
            view(&wm1b, &ms1, &mst1, DType::F64),
            view(&mi1, &ms1, &mst1, DType::I32),
            &su1,
        )?
        .copy_to_host_f64()?;
        let _ = mv1.copy_to_host_f64()?;
        for i in 0..xu1.len() {
            let orig = xu1[i];
            xu1[i] = orig + eps;
            let bp = make_f64_buf(&xu1)?;
            let fp = run_max_pool1d(view(&bp, &su1, &stu1, DType::F64), pm1)?
                .1
                .copy_to_host_f64()?;
            xu1[i] = orig - eps;
            let bm = make_f64_buf(&xu1)?;
            let fm = run_max_pool1d(view(&bm, &su1, &stu1, DType::F64), pm1)?
                .1
                .copy_to_host_f64()?;
            xu1[i] = orig;
            let num = (dot_f64(&fp, &wm1) - dot_f64(&fm, &wm1)) / (2.0 * eps);
            assert!((gxm1[i] - num).abs() < 1e-6, "max1d_bwd[{i}]");
        }

        // avg_pool1d & adaptive_avg_pool1d & adaptive_max_pool1d gradchecks
        let (as1, _) = run_adaptive_avg_pool1d(view(&bu1, &su1, &stu1, DType::F64), 3)?;
        let ast1 = Strides::contiguous(&as1);
        let wa1 = det_vals_f64(as1.numel(), 23.0);
        let wa1b = make_f64_buf(&wa1)?;
        let gxa1 = run_adaptive_avg_pool1d_backward(view(&wa1b, &as1, &ast1, DType::F64), &su1)?
            .copy_to_host_f64()?;
        for i in 0..xu1.len() {
            let orig = xu1[i];
            xu1[i] = orig + eps;
            let fp =
                run_adaptive_avg_pool1d(view(&make_f64_buf(&xu1)?, &su1, &stu1, DType::F64), 3)?
                    .1
                    .copy_to_host_f64()?;
            xu1[i] = orig - eps;
            let fm =
                run_adaptive_avg_pool1d(view(&make_f64_buf(&xu1)?, &su1, &stu1, DType::F64), 3)?
                    .1
                    .copy_to_host_f64()?;
            xu1[i] = orig;
            let num = (dot_f64(&fp, &wa1) - dot_f64(&fm, &wa1)) / (2.0 * eps);
            assert!((gxa1[i] - num).abs() < 1e-6, "adapt_avg1d_bwd[{i}]");
        }

        // 3D Pooling (unbatched 4D + batched 5D) gradcheck
        let s3 = Shape::new(&[1, 2, 3, 4, 3]);
        let st3 = Strides::contiguous(&s3);
        let mut x3 = det_vals_f64(s3.numel(), 30.0);
        let b3 = make_f64_buf(&x3)?;
        let pa3 = Pool3dParams {
            kernel_size: [2, 3, 2],
            stride: [2, 2, 1],
            padding: [0, 1, 0],
            dilation: [1, 1, 1],
            ceil_mode: true,
            count_include_pad: true,
        };
        let (o3s, _) = run_avg_pool3d(view(&b3, &s3, &st3, DType::F64), pa3)?;
        let o3st = Strides::contiguous(&o3s);
        let w3 = det_vals_f64(o3s.numel(), 31.0);
        let w3b = make_f64_buf(&w3)?;
        let gx3 = run_avg_pool3d_backward(view(&w3b, &o3s, &o3st, DType::F64), &s3, pa3)?
            .copy_to_host_f64()?;
        for i in 0..x3.len() {
            let orig = x3[i];
            x3[i] = orig + eps;
            let fp = run_avg_pool3d(view(&make_f64_buf(&x3)?, &s3, &st3, DType::F64), pa3)?
                .1
                .copy_to_host_f64()?;
            x3[i] = orig - eps;
            let fm = run_avg_pool3d(view(&make_f64_buf(&x3)?, &s3, &st3, DType::F64), pa3)?
                .1
                .copy_to_host_f64()?;
            x3[i] = orig;
            let num = (dot_f64(&fp, &w3) - dot_f64(&fm, &w3)) / (2.0 * eps);
            assert!((gx3[i] - num).abs() < 1e-6, "avg3d_bwd[{i}]");
        }

        // adaptive_avg_pool3d & adaptive_max_pool3d on unbatched 4D [C, D, H, W]
        let s3u = Shape::new(&[2, 3, 3, 4]);
        let st3u = Strides::contiguous(&s3u);
        let x3u = det_vals_f64(s3u.numel(), 32.0);
        let b3u = make_f64_buf(&x3u)?;
        let (aa3s, _) = run_adaptive_avg_pool3d(view(&b3u, &s3u, &st3u, DType::F64), [2, 2, 2])?;
        assert_eq!(aa3s.dims(), &[2, 2, 2, 2]);
        let (am3s, _, am3i) =
            run_adaptive_max_pool3d(view(&b3u, &s3u, &st3u, DType::F64), [2, 2, 2])?;
        let am3st = Strides::contiguous(&am3s);
        let wam3 = det_vals_f64(am3s.numel(), 33.0);
        let wam3b = make_f64_buf(&wam3)?;
        let gx_am3 = run_adaptive_max_pool3d_backward(
            view(&wam3b, &am3s, &am3st, DType::F64),
            view(&am3i, &am3s, &am3st, DType::I32),
            &s3u,
        )?
        .copy_to_host_f64()?;
        assert_eq!(gx_am3.len(), s3u.numel());
        Ok(())
    }

    // ---- 4. MaxUnpool2d (I32 & I64, 3D & 4D, Explicit output_size, Roundtrip w/ MaxPool2d) ----

    #[test]
    fn max_unpool2d_cpu_roundtrip_and_i64_indices() -> FireResult<()> {
        // Roundtrip with max_pool2d on [1, 2, 4, 5] -> [1, 2, 2, 2] -> unpool with output_size=[4, 5]
        let in_s = Shape::new(&[1, 2, 4, 5]);
        let in_st = Strides::contiguous(&in_s);
        let x_vals = det_vals_f32(in_s.numel(), 40.0);
        let xb = make_f32_buf(Device::Cpu, &x_vals)?;
        let p2 = Pool2dParams {
            kernel_size: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
            count_include_pad: false,
        };
        let (ps, pv, pi) = run_max_pool2d(view(&xb, &in_s, &in_st, DType::F32), p2)?;
        let pst = Strides::contiguous(&ps);
        let up = MaxUnpool2dParams {
            kernel_size: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
            output_size: Some([4, 5]),
        };
        let (us, uv) = run_max_unpool2d(
            view(&pv, &ps, &pst, DType::F32),
            view(&pi, &ps, &pst, DType::I32),
            up,
        )?;
        assert_eq!(us, in_s);
        let ust = Strides::contiguous(&us);
        let go_vals: Vec<f32> = (1..=us.numel()).map(|k| k as f32).collect();
        let gob = make_f32_buf(Device::Cpu, &go_vals)?;
        let gx = run_max_unpool2d_backward(
            view(&gob, &us, &ust, DType::F32),
            view(&pi, &ps, &pst, DType::I32),
            &ps,
            up,
        )?
        .copy_to_host_f32()?;
        let idxs = pi.copy_to_host_i32()?;
        let uv_f32 = uv.copy_to_host_f32()?;
        let pv_f32 = pv.copy_to_host_f32()?;
        let hw = 20;
        for c in 0..2 {
            for i in 0..4 {
                let pos = idxs[c * 4 + i] as usize;
                assert_eq!(uv_f32[c * hw + pos], pv_f32[c * 4 + i]);
                assert_eq!(gx[c * 4 + i], go_vals[c * hw + pos]);
            }
        }

        // Direct unbatched 3D with I64 indices
        let s3 = Shape::new(&[1, 2, 2]);
        let st3 = Strides::contiguous(&s3);
        let b3 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0])?;
        let i64b = make_i64_buf(Device::Cpu, &[0, 3, 5, 7])?;
        let up3 = MaxUnpool2dParams {
            kernel_size: [2, 2],
            stride: [2, 2],
            padding: [0, 0],
            output_size: Some([3, 3]),
        };
        let (u3s, u3v) = run_max_unpool2d(
            view(&b3, &s3, &st3, DType::F64),
            view(&i64b, &s3, &st3, DType::I64),
            up3,
        )?;
        assert_eq!(u3s.dims(), &[1, 3, 3]);
        assert_close_f64(
            &u3v.copy_to_host_f64()?,
            &[1.0, 0.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
            1e-12,
            "unpool_3d_i64",
        );
        let go3 = make_f64_buf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])?;
        let u3st = Strides::contiguous(&u3s);
        let gx3 = run_max_unpool2d_backward(
            view(&go3, &u3s, &u3st, DType::F64),
            view(&i64b, &s3, &st3, DType::I64),
            &s3,
            up3,
        )?
        .copy_to_host_f64()?;
        assert_close_f64(&gx3, &[1.0, 4.0, 6.0, 8.0], 1e-12, "unpool_3d_bwd_i64");
        Ok(())
    }

    // ---- 5. Meta Backend Shape Propagation + Invalid/OOB Error Paths ----

    #[test]
    fn meta_shapes_and_error_paths() -> FireResult<()> {
        // Meta 4D affine_grid + grid_sample + 1D/3D pooling + max_unpool2d
        let m_th = meta::empty_output(&Shape::new(&[2, 2, 3]), DType::F32);
        let th_s = Shape::new(&[2, 2, 3]);
        let th_st = Strides::contiguous(&th_s);
        let (ag_s, ag_b) =
            run_affine_grid(view(&m_th, &th_s, &th_st, DType::F32), &[2, 3, 4, 5], false)?;
        assert_eq!(ag_s.dims(), &[2, 4, 5, 2]);
        assert_eq!(ag_b.device(), Device::Meta);

        let ag_st = Strides::contiguous(&ag_s);
        let (gt_s, _) =
            run_affine_grid_backward(view(&ag_b, &ag_s, &ag_st, DType::F32), &[2, 3, 4, 5], false)?;
        assert_eq!(gt_s.dims(), &[2, 2, 3]);

        let m_in = meta::empty_output(&Shape::new(&[2, 3, 6, 6]), DType::F32);
        let in_s = Shape::new(&[2, 3, 6, 6]);
        let in_st = Strides::contiguous(&in_s);
        let (gs_s, gs_b) = run_grid_sample(
            view(&m_in, &in_s, &in_st, DType::F32),
            view(&ag_b, &ag_s, &ag_st, DType::F32),
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Reflection,
            false,
        )?;
        assert_eq!(gs_s.dims(), &[2, 3, 4, 5]);
        let gs_st = Strides::contiguous(&gs_s);
        let (gi_m, gg_m) = run_grid_sample_backward(
            view(&gs_b, &gs_s, &gs_st, DType::F32),
            view(&m_in, &in_s, &in_st, DType::F32),
            view(&ag_b, &ag_s, &ag_st, DType::F32),
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Reflection,
            false,
            true,
            false,
        )?;
        assert!(gi_m.is_some());
        assert!(gg_m.is_none());

        // 5D Bicubic MUST return InvalidArgument
        let m5_in = meta::empty_output(&Shape::new(&[1, 2, 3, 3, 3]), DType::F32);
        let s5 = Shape::new(&[1, 2, 3, 3, 3]);
        let st5 = Strides::contiguous(&s5);
        let m5_g = meta::empty_output(&Shape::new(&[1, 2, 2, 2, 3]), DType::F32);
        let g5_s = Shape::new(&[1, 2, 2, 2, 3]);
        let g5_st = Strides::contiguous(&g5_s);
        assert!(matches!(
            run_grid_sample(
                view(&m5_in, &s5, &st5, DType::F32),
                view(&m5_g, &g5_s, &g5_st, DType::F32),
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Zeros,
                false,
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // Padding > kernel_size / 2 -> InvalidArgument
        let x1_b = make_f32_buf(Device::Cpu, &[1.0; 8])?;
        let x1_s = Shape::new(&[1, 1, 8]);
        let x1_st = Strides::contiguous(&x1_s);
        assert!(matches!(
            run_max_pool1d(
                view(&x1_b, &x1_s, &x1_st, DType::F32),
                Pool1dParams {
                    kernel_size: 2,
                    stride: 1,
                    padding: 2,
                    dilation: 1,
                    ceil_mode: false,
                    count_include_pad: false,
                },
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // max_unpool2d invalid output_size -> InvalidArgument
        let xu = make_f32_buf(Device::Cpu, &[1.0, 2.0, 3.0, 4.0])?;
        let iu = make_i32_buf(Device::Cpu, &[0, 1, 2, 3])?;
        let su = Shape::new(&[1, 1, 2, 2]);
        let stu = Strides::contiguous(&su);
        assert!(matches!(
            run_max_unpool2d(
                view(&xu, &su, &stu, DType::F32),
                view(&iu, &su, &stu, DType::I32),
                MaxUnpool2dParams {
                    kernel_size: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                    output_size: Some([6, 4]), // default=4, valid=(2, 6), 6 is out of range!
                },
            ),
            Err(FireError::InvalidArgument(_))
        ));

        // OOB index in max_unpool2d & max_pool1d_backward on CPU (and iGPU if present)
        let mut devs = vec![Device::Cpu];
        if igpu_is_available() {
            devs.push(Device::Igpu);
        }
        for dev in devs {
            let x_dev = make_f32_buf(dev, &[1.0, 2.0, 3.0, 4.0])?;
            let i_oob = make_i32_buf(dev, &[0, 1, 16, 3])?; // H_out*W_out = 16 -> 16 is OOB
            let i_neg = make_i32_buf(dev, &[0, -1, 2, 3])?;
            let up = MaxUnpool2dParams {
                kernel_size: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
                output_size: None,
            };
            let fb_before = execution_stats().cpu_fallback_ops;
            assert!(matches!(
                run_max_unpool2d(
                    view(&x_dev, &su, &stu, DType::F32),
                    view(&i_oob, &su, &stu, DType::I32),
                    up,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            assert!(matches!(
                run_max_unpool2d(
                    view(&x_dev, &su, &stu, DType::F32),
                    view(&i_neg, &su, &stu, DType::I32),
                    up,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            let go_u = make_f32_buf(dev, &[1.0; 16])?;
            let go_s = Shape::new(&[1, 1, 4, 4]);
            let go_st = Strides::contiguous(&go_s);
            assert!(matches!(
                run_max_unpool2d_backward(
                    view(&go_u, &go_s, &go_st, DType::F32),
                    view(&i_oob, &su, &stu, DType::I32),
                    &su,
                    up,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            assert!(matches!(
                run_max_pool1d_backward(
                    view(
                        &x_dev,
                        &Shape::new(&[1, 1, 4]),
                        &Strides::contiguous(&Shape::new(&[1, 1, 4])),
                        DType::F32
                    ),
                    view(
                        &i_oob,
                        &Shape::new(&[1, 1, 4]),
                        &Strides::contiguous(&Shape::new(&[1, 1, 4])),
                        DType::I32
                    ),
                    &Shape::new(&[1, 1, 8]),
                ),
                Err(FireError::OutOfBounds(_))
            ));
            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "iGPU OOB checks must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }

    // ---- 6. Live iGPU Zero-Fallback Parity Across ALL 22 Ops (F32, F16, BF16) ----

    #[test]
    fn live_igpu_zero_fallback_parity_all_22_ops() -> FireResult<()> {
        if !igpu_is_available() {
            return Ok(());
        }
        let dtypes = [
            (DType::F32, 1e-4f32),
            (DType::F16, 2e-2f32),
            (DType::BF16, 6e-2f32),
        ];

        for (dtype, tol) in dtypes {
            let make_buf = |dev: Device, vals: &[f32]| -> FireResult<StorageBuffer> {
                match dtype {
                    DType::F32 => make_f32_buf(dev, vals),
                    DType::F16 => make_f16_buf(dev, vals),
                    DType::BF16 => make_bf16_buf(dev, vals),
                    _ => make_f32_buf(dev, vals),
                }
            };

            let fb_before = execution_stats().cpu_fallback_ops;

            // 1 & 2. affine_grid 4D + 5D forward & backward
            let th4_s = Shape::new(&[2, 2, 3]);
            let th4_st = Strides::contiguous(&th4_s);
            let th4_v = det_vals_f32(12, 1.0);
            for ac in [false, true] {
                let c_th = make_buf(Device::Cpu, &th4_v)?;
                let g_th = make_buf(Device::Igpu, &th4_v)?;
                let (cs, cb) =
                    run_affine_grid(view(&c_th, &th4_s, &th4_st, dtype), &[2, 3, 4, 5], ac)?;
                let (gs, gb) =
                    run_affine_grid(view(&g_th, &th4_s, &th4_st, dtype), &[2, 3, 4, 5], ac)?;
                assert_eq!(cs, gs);
                assert_close_f32(
                    &read_float_vec(&gb, dtype)?,
                    &read_float_vec(&cb, dtype)?,
                    tol,
                    "igpu_affine4d_fwd",
                );
                let cst = Strides::contiguous(&cs);
                let gg_v = det_vals_f32(cs.numel(), 2.0);
                let c_gg = make_buf(Device::Cpu, &gg_v)?;
                let g_gg = make_buf(Device::Igpu, &gg_v)?;
                let (_, cgt) =
                    run_affine_grid_backward(view(&c_gg, &cs, &cst, dtype), &[2, 3, 4, 5], ac)?;
                let (_, ggt) =
                    run_affine_grid_backward(view(&g_gg, &cs, &cst, dtype), &[2, 3, 4, 5], ac)?;
                assert_close_f32(
                    &read_float_vec(&ggt, dtype)?,
                    &read_float_vec(&cgt, dtype)?,
                    tol * 4.0,
                    "igpu_affine4d_bwd",
                );
            }

            let th5_s = Shape::new(&[2, 3, 4]);
            let th5_st = Strides::contiguous(&th5_s);
            let th5_v = det_vals_f32(24, 3.0);
            let c_th5 = make_buf(Device::Cpu, &th5_v)?;
            let g_th5 = make_buf(Device::Igpu, &th5_v)?;
            let (cs5, cb5) = run_affine_grid(
                view(&c_th5, &th5_s, &th5_st, dtype),
                &[2, 2, 3, 3, 4],
                false,
            )?;
            let (gs5, gb5) = run_affine_grid(
                view(&g_th5, &th5_s, &th5_st, dtype),
                &[2, 2, 3, 3, 4],
                false,
            )?;
            assert_eq!(cs5, gs5);
            assert_close_f32(
                &read_float_vec(&gb5, dtype)?,
                &read_float_vec(&cb5, dtype)?,
                tol,
                "igpu_affine5d_fwd",
            );
            let cst5 = Strides::contiguous(&cs5);
            let (_, cgt5) =
                run_affine_grid_backward(view(&cb5, &cs5, &cst5, dtype), &[2, 2, 3, 3, 4], false)?;
            let (_, ggt5) =
                run_affine_grid_backward(view(&gb5, &cs5, &cst5, dtype), &[2, 2, 3, 3, 4], false)?;
            assert_close_f32(
                &read_float_vec(&ggt5, dtype)?,
                &read_float_vec(&cgt5, dtype)?,
                tol * 6.0,
                "igpu_affine5d_bwd",
            );

            // 3 & 4. grid_sample 4D (Bilinear, Nearest, Bicubic x Zeros/Border/Reflection) & 5D (Bilinear, Nearest)
            let in4_s = Shape::new(&[2, 2, 4, 5]);
            let in4_st = Strides::contiguous(&in4_s);
            let g4_s = Shape::new(&[2, 3, 3, 2]);
            let g4_st = Strides::contiguous(&g4_s);
            let x4_v = det_vals_f32(in4_s.numel(), 5.0);
            let g4_v: Vec<f32> = det_vals_f32(g4_s.numel(), 6.0)
                .into_iter()
                .map(|v| v * 1.1)
                .collect();
            let c_x4 = make_buf(Device::Cpu, &x4_v)?;
            let g_x4 = make_buf(Device::Igpu, &x4_v)?;
            let c_g4 = make_buf(Device::Cpu, &g4_v)?;
            let g_g4 = make_buf(Device::Igpu, &g4_v)?;

            for mode in [
                GridSampleMode::Bilinear,
                GridSampleMode::Nearest,
                GridSampleMode::Bicubic,
            ] {
                for pad in [
                    GridSamplePaddingMode::Zeros,
                    GridSamplePaddingMode::Border,
                    GridSamplePaddingMode::Reflection,
                ] {
                    let (os, co) = run_grid_sample(
                        view(&c_x4, &in4_s, &in4_st, dtype),
                        view(&c_g4, &g4_s, &g4_st, dtype),
                        mode,
                        pad,
                        false,
                    )?;
                    let (gos, go) = run_grid_sample(
                        view(&g_x4, &in4_s, &in4_st, dtype),
                        view(&g_g4, &g4_s, &g4_st, dtype),
                        mode,
                        pad,
                        false,
                    )?;
                    assert_eq!(os, gos);
                    assert_close_f32(
                        &read_float_vec(&go, dtype)?,
                        &read_float_vec(&co, dtype)?,
                        tol * 2.0,
                        &format!("igpu_gs4d_fwd_{mode:?}_{pad:?}_{dtype}"),
                    );
                    let ost = Strides::contiguous(&os);
                    let gw_v = det_vals_f32(os.numel(), 7.0);
                    let c_gw = make_buf(Device::Cpu, &gw_v)?;
                    let g_gw = make_buf(Device::Igpu, &gw_v)?;
                    let (cgi, cgg) = run_grid_sample_backward(
                        view(&c_gw, &os, &ost, dtype),
                        view(&c_x4, &in4_s, &in4_st, dtype),
                        view(&c_g4, &g4_s, &g4_st, dtype),
                        mode,
                        pad,
                        false,
                        true,
                        true,
                    )?;
                    let (ggi, ggg) = run_grid_sample_backward(
                        view(&g_gw, &os, &ost, dtype),
                        view(&g_x4, &in4_s, &in4_st, dtype),
                        view(&g_g4, &g4_s, &g4_st, dtype),
                        mode,
                        pad,
                        false,
                        true,
                        true,
                    )?;
                    assert_close_f32(
                        &read_float_vec(
                            ggi.as_ref()
                                .ok_or_else(|| FireError::BackendError("ggi".into()))?,
                            dtype,
                        )?,
                        &read_float_vec(
                            cgi.as_ref()
                                .ok_or_else(|| FireError::BackendError("cgi".into()))?,
                            dtype,
                        )?,
                        tol * 4.0,
                        &format!("igpu_gs4d_bwd_gi_{mode:?}_{pad:?}_{dtype}"),
                    );
                    assert_close_f32(
                        &read_float_vec(
                            ggg.as_ref()
                                .ok_or_else(|| FireError::BackendError("ggg".into()))?,
                            dtype,
                        )?,
                        &read_float_vec(
                            cgg.as_ref()
                                .ok_or_else(|| FireError::BackendError("cgg".into()))?,
                            dtype,
                        )?,
                        tol * 6.0,
                        &format!("igpu_gs4d_bwd_gg_{mode:?}_{pad:?}_{dtype}"),
                    );
                }
            }

            // 5D grid_sample Bilinear & Nearest on iGPU
            let in5_s = Shape::new(&[1, 2, 3, 3, 4]);
            let in5_st = Strides::contiguous(&in5_s);
            let g5_s = Shape::new(&[1, 2, 2, 2, 3]);
            let g5_st = Strides::contiguous(&g5_s);
            let x5_v = det_vals_f32(in5_s.numel(), 8.0);
            let g5_v = det_vals_f32(g5_s.numel(), 9.0);
            let c_x5 = make_buf(Device::Cpu, &x5_v)?;
            let g_x5 = make_buf(Device::Igpu, &x5_v)?;
            let c_g5 = make_buf(Device::Cpu, &g5_v)?;
            let g_g5 = make_buf(Device::Igpu, &g5_v)?;
            for mode in [GridSampleMode::Bilinear, GridSampleMode::Nearest] {
                let (os, co) = run_grid_sample(
                    view(&c_x5, &in5_s, &in5_st, dtype),
                    view(&c_g5, &g5_s, &g5_st, dtype),
                    mode,
                    GridSamplePaddingMode::Reflection,
                    true,
                )?;
                let (_, go) = run_grid_sample(
                    view(&g_x5, &in5_s, &in5_st, dtype),
                    view(&g_g5, &g5_s, &g5_st, dtype),
                    mode,
                    GridSamplePaddingMode::Reflection,
                    true,
                )?;
                assert_close_f32(
                    &read_float_vec(&go, dtype)?,
                    &read_float_vec(&co, dtype)?,
                    tol * 2.0,
                    "igpu_gs5d_fwd",
                );
                let ost = Strides::contiguous(&os);
                let (cgi, cgg) = run_grid_sample_backward(
                    view(&co, &os, &ost, dtype),
                    view(&c_x5, &in5_s, &in5_st, dtype),
                    view(&c_g5, &g5_s, &g5_st, dtype),
                    mode,
                    GridSamplePaddingMode::Reflection,
                    true,
                    true,
                    true,
                )?;
                let (ggi, ggg) = run_grid_sample_backward(
                    view(&go, &os, &ost, dtype),
                    view(&g_x5, &in5_s, &in5_st, dtype),
                    view(&g_g5, &g5_s, &g5_st, dtype),
                    mode,
                    GridSamplePaddingMode::Reflection,
                    true,
                    true,
                    true,
                )?;
                assert_close_f32(
                    &read_float_vec(
                        ggi.as_ref()
                            .ok_or_else(|| FireError::BackendError("ggi5".into()))?,
                        dtype,
                    )?,
                    &read_float_vec(
                        cgi.as_ref()
                            .ok_or_else(|| FireError::BackendError("cgi5".into()))?,
                        dtype,
                    )?,
                    tol * 4.0,
                    "igpu_gs5d_bwd_gi",
                );
                assert_close_f32(
                    &read_float_vec(
                        ggg.as_ref()
                            .ok_or_else(|| FireError::BackendError("ggg5".into()))?,
                        dtype,
                    )?,
                    &read_float_vec(
                        cgg.as_ref()
                            .ok_or_else(|| FireError::BackendError("cgg5".into()))?,
                        dtype,
                    )?,
                    tol * 6.0,
                    "igpu_gs5d_bwd_gg",
                );
            }

            // 5..12. 1D Pooling ops (max, avg, adaptive_avg, adaptive_max + backwards)
            let s1 = Shape::new(&[2, 3, 9]);
            let st1 = Strides::contiguous(&s1);
            let x1_v = det_vals_f32(s1.numel(), 14.0);
            let c_x1 = make_buf(Device::Cpu, &x1_v)?;
            let g_x1 = make_buf(Device::Igpu, &x1_v)?;
            let pm1 = Pool1dParams {
                kernel_size: 3,
                stride: 2,
                padding: 1,
                dilation: 2,
                ceil_mode: true,
                count_include_pad: false,
            };
            let (ms1, cmv1, cmi1) = run_max_pool1d(view(&c_x1, &s1, &st1, dtype), pm1)?;
            let (_, gmv1, gmi1) = run_max_pool1d(view(&g_x1, &s1, &st1, dtype), pm1)?;
            assert_close_f32(
                &read_float_vec(&gmv1, dtype)?,
                &read_float_vec(&cmv1, dtype)?,
                tol,
                "igpu_max1d",
            );
            assert_eq!(gmi1.copy_to_host_i32()?, cmi1.copy_to_host_i32()?);
            let mst1 = Strides::contiguous(&ms1);
            let cgx_m1 = run_max_pool1d_backward(
                view(&cmv1, &ms1, &mst1, dtype),
                view(&cmi1, &ms1, &mst1, DType::I32),
                &s1,
            )?;
            let ggx_m1 = run_max_pool1d_backward(
                view(&gmv1, &ms1, &mst1, dtype),
                view(&gmi1, &ms1, &mst1, DType::I32),
                &s1,
            )?;
            assert_close_f32(
                &read_float_vec(&ggx_m1, dtype)?,
                &read_float_vec(&cgx_m1, dtype)?,
                tol * 2.0,
                "igpu_max1d_bwd",
            );

            let pa1 = Pool1dParams {
                kernel_size: 3,
                stride: 2,
                padding: 1,
                dilation: 1,
                ceil_mode: true,
                count_include_pad: true,
            };
            let (as1, cav1) = run_avg_pool1d(view(&c_x1, &s1, &st1, dtype), pa1)?;
            let (_, gav1) = run_avg_pool1d(view(&g_x1, &s1, &st1, dtype), pa1)?;
            assert_close_f32(
                &read_float_vec(&gav1, dtype)?,
                &read_float_vec(&cav1, dtype)?,
                tol,
                "igpu_avg1d",
            );
            let ast1 = Strides::contiguous(&as1);
            let cgx_a1 = run_avg_pool1d_backward(view(&cav1, &as1, &ast1, dtype), &s1, pa1)?;
            let ggx_a1 = run_avg_pool1d_backward(view(&gav1, &as1, &ast1, dtype), &s1, pa1)?;
            assert_close_f32(
                &read_float_vec(&ggx_a1, dtype)?,
                &read_float_vec(&cgx_a1, dtype)?,
                tol,
                "igpu_avg1d_bwd",
            );

            let (aas1, caav1) = run_adaptive_avg_pool1d(view(&c_x1, &s1, &st1, dtype), 4)?;
            let (_, gaav1) = run_adaptive_avg_pool1d(view(&g_x1, &s1, &st1, dtype), 4)?;
            assert_close_f32(
                &read_float_vec(&gaav1, dtype)?,
                &read_float_vec(&caav1, dtype)?,
                tol,
                "igpu_aavg1d",
            );
            let aast1 = Strides::contiguous(&aas1);
            let cgx_aa1 =
                run_adaptive_avg_pool1d_backward(view(&caav1, &aas1, &aast1, dtype), &s1)?;
            let ggx_aa1 =
                run_adaptive_avg_pool1d_backward(view(&gaav1, &aas1, &aast1, dtype), &s1)?;
            assert_close_f32(
                &read_float_vec(&ggx_aa1, dtype)?,
                &read_float_vec(&cgx_aa1, dtype)?,
                tol,
                "igpu_aavg1d_bwd",
            );

            let (ams1, camv1, cami1) = run_adaptive_max_pool1d(view(&c_x1, &s1, &st1, dtype), 4)?;
            let (_, gamv1, gami1) = run_adaptive_max_pool1d(view(&g_x1, &s1, &st1, dtype), 4)?;
            assert_close_f32(
                &read_float_vec(&gamv1, dtype)?,
                &read_float_vec(&camv1, dtype)?,
                tol,
                "igpu_amax1d",
            );
            assert_eq!(gami1.copy_to_host_i32()?, cami1.copy_to_host_i32()?);
            let amst1 = Strides::contiguous(&ams1);
            let cgx_am1 = run_adaptive_max_pool1d_backward(
                view(&camv1, &ams1, &amst1, dtype),
                view(&cami1, &ams1, &amst1, DType::I32),
                &s1,
            )?;
            let ggx_am1 = run_adaptive_max_pool1d_backward(
                view(&gamv1, &ams1, &amst1, dtype),
                view(&gami1, &ams1, &amst1, DType::I32),
                &s1,
            )?;
            assert_close_f32(
                &read_float_vec(&ggx_am1, dtype)?,
                &read_float_vec(&cgx_am1, dtype)?,
                tol * 2.0,
                "igpu_amax1d_bwd",
            );

            // 13..20. 3D Pooling ops (max, avg, adaptive_avg, adaptive_max + backwards)
            let s3 = Shape::new(&[1, 2, 4, 5, 4]);
            let st3 = Strides::contiguous(&s3);
            let x3_v = det_vals_f32(s3.numel(), 15.0);
            let c_x3 = make_buf(Device::Cpu, &x3_v)?;
            let g_x3 = make_buf(Device::Igpu, &x3_v)?;
            let pm3 = Pool3dParams {
                kernel_size: [2, 3, 2],
                stride: [2, 2, 2],
                padding: [0, 1, 0],
                dilation: [2, 1, 1],
                ceil_mode: true,
                count_include_pad: false,
            };
            let (ms3, cmv3, cmi3) = run_max_pool3d(view(&c_x3, &s3, &st3, dtype), pm3)?;
            let (_, gmv3, gmi3) = run_max_pool3d(view(&g_x3, &s3, &st3, dtype), pm3)?;
            assert_close_f32(
                &read_float_vec(&gmv3, dtype)?,
                &read_float_vec(&cmv3, dtype)?,
                tol,
                "igpu_max3d",
            );
            assert_eq!(gmi3.copy_to_host_i32()?, cmi3.copy_to_host_i32()?);
            let mst3 = Strides::contiguous(&ms3);
            let cgx_m3 = run_max_pool3d_backward(
                view(&cmv3, &ms3, &mst3, dtype),
                view(&cmi3, &ms3, &mst3, DType::I32),
                &s3,
            )?;
            let ggx_m3 = run_max_pool3d_backward(
                view(&gmv3, &ms3, &mst3, dtype),
                view(&gmi3, &ms3, &mst3, DType::I32),
                &s3,
            )?;
            assert_close_f32(
                &read_float_vec(&ggx_m3, dtype)?,
                &read_float_vec(&cgx_m3, dtype)?,
                tol * 2.0,
                "igpu_max3d_bwd",
            );

            let pa3 = Pool3dParams {
                kernel_size: [2, 3, 2],
                stride: [2, 2, 2],
                padding: [0, 1, 0],
                dilation: [1, 1, 1],
                ceil_mode: true,
                count_include_pad: true,
            };
            let (as3, cav3) = run_avg_pool3d(view(&c_x3, &s3, &st3, dtype), pa3)?;
            let (_, gav3) = run_avg_pool3d(view(&g_x3, &s3, &st3, dtype), pa3)?;
            assert_close_f32(
                &read_float_vec(&gav3, dtype)?,
                &read_float_vec(&cav3, dtype)?,
                tol,
                "igpu_avg3d",
            );
            let ast3 = Strides::contiguous(&as3);
            let cgx_a3 = run_avg_pool3d_backward(view(&cav3, &as3, &ast3, dtype), &s3, pa3)?;
            let ggx_a3 = run_avg_pool3d_backward(view(&gav3, &as3, &ast3, dtype), &s3, pa3)?;
            assert_close_f32(
                &read_float_vec(&ggx_a3, dtype)?,
                &read_float_vec(&cgx_a3, dtype)?,
                tol,
                "igpu_avg3d_bwd",
            );

            let (aas3, caav3) = run_adaptive_avg_pool3d(view(&c_x3, &s3, &st3, dtype), [2, 2, 3])?;
            let (_, gaav3) = run_adaptive_avg_pool3d(view(&g_x3, &s3, &st3, dtype), [2, 2, 3])?;
            assert_close_f32(
                &read_float_vec(&gaav3, dtype)?,
                &read_float_vec(&caav3, dtype)?,
                tol,
                "igpu_aavg3d",
            );
            let aast3 = Strides::contiguous(&aas3);
            let cgx_aa3 =
                run_adaptive_avg_pool3d_backward(view(&caav3, &aas3, &aast3, dtype), &s3)?;
            let ggx_aa3 =
                run_adaptive_avg_pool3d_backward(view(&gaav3, &aas3, &aast3, dtype), &s3)?;
            assert_close_f32(
                &read_float_vec(&ggx_aa3, dtype)?,
                &read_float_vec(&cgx_aa3, dtype)?,
                tol,
                "igpu_aavg3d_bwd",
            );

            let (ams3, camv3, cami3) =
                run_adaptive_max_pool3d(view(&c_x3, &s3, &st3, dtype), [2, 2, 3])?;
            let (_, gamv3, gami3) =
                run_adaptive_max_pool3d(view(&g_x3, &s3, &st3, dtype), [2, 2, 3])?;
            assert_close_f32(
                &read_float_vec(&gamv3, dtype)?,
                &read_float_vec(&camv3, dtype)?,
                tol,
                "igpu_amax3d",
            );
            assert_eq!(gami3.copy_to_host_i32()?, cami3.copy_to_host_i32()?);
            let amst3 = Strides::contiguous(&ams3);
            let cgx_am3 = run_adaptive_max_pool3d_backward(
                view(&camv3, &ams3, &amst3, dtype),
                view(&cami3, &ams3, &amst3, DType::I32),
                &s3,
            )?;
            let ggx_am3 = run_adaptive_max_pool3d_backward(
                view(&gamv3, &ams3, &amst3, dtype),
                view(&gami3, &ams3, &amst3, DType::I32),
                &s3,
            )?;
            assert_close_f32(
                &read_float_vec(&ggx_am3, dtype)?,
                &read_float_vec(&cgx_am3, dtype)?,
                tol * 2.0,
                "igpu_amax3d_bwd",
            );

            // 21 & 22. max_unpool2d forward & backward (both I32 and I64 indices!)
            let su = Shape::new(&[1, 2, 2, 2]);
            let stu = Strides::contiguous(&su);
            let xu_v = det_vals_f32(8, 16.0);
            let idx_i32 = [0i32, 3, 8, 15, 1, 5, 10, 14];
            let idx_i64: Vec<i64> = idx_i32.iter().map(|&v| i64::from(v)).collect();
            let c_xu = make_buf(Device::Cpu, &xu_v)?;
            let g_xu = make_buf(Device::Igpu, &xu_v)?;
            let c_i64 = make_i64_buf(Device::Cpu, &idx_i64)?;
            let g_i64 = make_i64_buf(Device::Igpu, &idx_i64)?;
            let up = MaxUnpool2dParams {
                kernel_size: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
                output_size: None,
            };
            let (us, cu_out) = run_max_unpool2d(
                view(&c_xu, &su, &stu, dtype),
                view(&c_i64, &su, &stu, DType::I64),
                up,
            )?;
            let (_, gu_out) = run_max_unpool2d(
                view(&g_xu, &su, &stu, dtype),
                view(&g_i64, &su, &stu, DType::I64),
                up,
            )?;
            assert_close_f32(
                &read_float_vec(&gu_out, dtype)?,
                &read_float_vec(&cu_out, dtype)?,
                tol,
                "igpu_unpool2d_fwd",
            );
            let ust = Strides::contiguous(&us);
            let go_v = det_vals_f32(us.numel(), 17.0);
            let c_go = make_buf(Device::Cpu, &go_v)?;
            let g_go = make_buf(Device::Igpu, &go_v)?;
            let cgx_u = run_max_unpool2d_backward(
                view(&c_go, &us, &ust, dtype),
                view(&c_i64, &su, &stu, DType::I64),
                &su,
                up,
            )?;
            let ggx_u = run_max_unpool2d_backward(
                view(&g_go, &us, &ust, dtype),
                view(&g_i64, &su, &stu, DType::I64),
                &su,
                up,
            )?;
            assert_close_f32(
                &read_float_vec(&ggx_u, dtype)?,
                &read_float_vec(&cgx_u, dtype)?,
                tol,
                "igpu_unpool2d_bwd",
            );

            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "All 22 ops on iGPU ({dtype}) MUST execute with cpu_fallback_ops == 0"
            );
        }
        Ok(())
    }

    // ---- 7. Direct PyTorch 2.14.1 Golden Reference Parity (10-digit F64 match) ----

    #[test]
    fn pytorch_2_14_golden_parity_grid_sample_and_1x1_edge_cases() -> FireResult<()> {
        let x4 = det_vals_f64(24, 10.0);
        let g4 = vec![-1.37, 0.23, 0.47, 1.31, -0.73, -1.27, 1.43, -0.19];
        let w4 = det_vals_f64(8, 11.0);
        let in4_s = Shape::new(&[1, 2, 3, 4]);
        let in4_st = Strides::contiguous(&in4_s);
        let g4_s = Shape::new(&[1, 2, 2, 2]);
        let g4_st = Strides::contiguous(&g4_s);
        let w4_s = Shape::new(&[1, 2, 2, 2]);
        let w4_st = Strides::contiguous(&w4_s);
        let xb = make_f64_buf(&x4)?;
        let gb = make_f64_buf(&g4)?;
        let wb = make_f64_buf(&w4)?;

        let cases: &[(_, _, _, [f64; 8], [f64; 4], [f64; 8])] = &[
            (
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Reflection,
                false,
                [
                    1.0435637019,
                    0.3730583633,
                    -0.8508947101,
                    1.0943481467,
                    -0.490333167,
                    1.3021142091,
                    -0.374609264,
                    -0.4627910946,
                ],
                [1.1760110935, 0.0490004622, 0.1453432491, 0.2583879984],
                [
                    -0.9740622157,
                    3.574874511,
                    -0.3330939978,
                    0.0,
                    0.1107243627,
                    0.0,
                    -0.7690461118,
                    3.2499525324,
                ],
            ),
            (
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Border,
                false,
                [
                    1.199082182,
                    0.3326888974,
                    -0.865219926,
                    1.3188078006,
                    -0.6700811099,
                    1.337416809,
                    -0.3664253002,
                    -0.4933093022,
                ],
                [1.1440391088, 0.0398349052, -0.001419858, 0.3726994545],
                [
                    0.0,
                    3.8942918991,
                    -0.3931990814,
                    -0.0794131275,
                    0.0518583039,
                    -0.2618148443,
                    0.0,
                    3.123151809,
                ],
            ),
            (
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Border,
                true,
                [
                    1.1146381305,
                    0.3467470139,
                    -0.9438719359,
                    1.4053710862,
                    -0.8760983521,
                    1.4682045263,
                    -0.4381048443,
                    -0.3400458336,
                ],
                [0.7731480575, 0.637277133, -0.113690952, 0.2497105998],
                [
                    -0.1918299189,
                    2.3551600852,
                    -0.3737242643,
                    0.0457269031,
                    -0.1025761091,
                    0.1683746997,
                    -0.1591930708,
                    1.6984414311,
                ],
            ),
            (
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Reflection,
                false,
                [
                    1.2283481836,
                    0.3055454757,
                    -0.966260858,
                    1.2698864188,
                    -0.6048512809,
                    1.3764868252,
                    -0.3249877289,
                    -0.5945469385,
                ],
                [1.2241249235, 0.0064891366, 0.1514872028, 0.2445385477],
                [
                    -0.9216887136,
                    3.9115686818,
                    -0.4316994675,
                    -1.1135199187,
                    -0.0014673588,
                    -1.3016420064,
                    -0.7420469816,
                    3.3250983319,
                ],
            ),
            (
                GridSampleMode::Bicubic,
                GridSamplePaddingMode::Reflection,
                true,
                [
                    1.2328617603,
                    0.6880216323,
                    -0.5630610518,
                    1.3109658059,
                    -0.6817293518,
                    1.0283113593,
                    -0.5988227287,
                    -0.5817837713,
                ],
                [0.7286797524, 0.3266196323, 0.0777633986, 0.097304741],
                [
                    -1.0308189481,
                    3.0167833668,
                    0.0482912246,
                    -0.7601465409,
                    0.1625406116,
                    -1.0066878528,
                    -0.8457147404,
                    2.485061375,
                ],
            ),
        ];

        for &(mode, pad, ac, exp_y, exp_gx4, exp_gg) in cases {
            let (_, y_buf) = run_grid_sample(
                view(&xb, &in4_s, &in4_st, DType::F64),
                view(&gb, &g4_s, &g4_st, DType::F64),
                mode,
                pad,
                ac,
            )?;
            let (gi, gg) = run_grid_sample_backward(
                view(&wb, &w4_s, &w4_st, DType::F64),
                view(&xb, &in4_s, &in4_st, DType::F64),
                view(&gb, &g4_s, &g4_st, DType::F64),
                mode,
                pad,
                ac,
                true,
                true,
            )?;
            assert_close_f64(
                &y_buf.copy_to_host_f64()?,
                &exp_y,
                1e-9,
                &format!("torch_gs4d_y_{mode:?}_{pad:?}_{ac}"),
            );
            let gi_v = gi
                .ok_or_else(|| FireError::BackendError("gi".into()))?
                .copy_to_host_f64()?;
            assert_close_f64(
                &gi_v[..4],
                &exp_gx4,
                1e-9,
                &format!("torch_gs4d_gi_{mode:?}_{pad:?}_{ac}"),
            );
            let gg_v = gg
                .ok_or_else(|| FireError::BackendError("gg".into()))?
                .copy_to_host_f64()?;
            assert_close_f64(
                &gg_v,
                &exp_gg,
                1e-9,
                &format!("torch_gs4d_gg_{mode:?}_{pad:?}_{ac}"),
            );
        }

        // 1x1 Bicubic Zeros ac=False edge case
        let x11_s = Shape::new(&[1, 1, 1, 1]);
        let x11_st = Strides::contiguous(&x11_s);
        let g11_s = Shape::new(&[1, 1, 2, 2]);
        let g11_st = Strides::contiguous(&g11_s);
        let o11_s = Shape::new(&[1, 1, 1, 2]);
        let o11_st = Strides::contiguous(&o11_s);
        let x11b = make_f64_buf(&[3.5])?;
        let g11b = make_f64_buf(&[-0.5, 0.25, 1.2, -1.4])?;
        let ones2 = make_f64_buf(&[1.0, 1.0])?;
        let (_, y11) = run_grid_sample(
            view(&x11b, &x11_s, &x11_st, DType::F64),
            view(&g11b, &g11_s, &g11_st, DType::F64),
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Zeros,
            false,
        )?;
        let (gi11, gg11) = run_grid_sample_backward(
            view(&ones2, &o11_s, &o11_st, DType::F64),
            view(&x11b, &x11_s, &x11_st, DType::F64),
            view(&g11b, &g11_s, &g11_st, DType::F64),
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Zeros,
            false,
            true,
            true,
        )?;
        assert_close_f64(
            &y11.copy_to_host_f64()?,
            &[2.9755353928, 0.5252625],
            1e-9,
            "1x1_y",
        );
        assert_close_f64(
            &gi11
                .ok_or_else(|| FireError::BackendError("gi11".into()))?
                .copy_to_host_f64()?,
            &[1.0002279694],
            1e-9,
            "1x1_gi",
        );
        assert_close_f64(
            &gg11
                .ok_or_else(|| FireError::BackendError("gg11".into()))?
                .copy_to_host_f64()?,
            &[1.507604599, -0.7750511169, -0.770765625, 1.0565625],
            1e-9,
            "1x1_gg",
        );

        // 5D Bilinear Reflection ac=False golden parity
        let x5 = det_vals_f64(24, 12.0);
        let g5 = vec![
            -0.31, 0.27, -0.43, 1.29, -0.61, 0.37, 0.17, 1.23, -1.19, -0.83, -0.29, 0.71,
        ];
        let w5 = det_vals_f64(8, 13.0);
        let in5_s = Shape::new(&[1, 2, 2, 3, 2]);
        let in5_st = Strides::contiguous(&in5_s);
        let g5_s = Shape::new(&[1, 2, 1, 2, 3]);
        let g5_st = Strides::contiguous(&g5_s);
        let o5_s = Shape::new(&[1, 2, 2, 1, 2]);
        let o5_st = Strides::contiguous(&o5_s);
        let x5b = make_f64_buf(&x5)?;
        let g5b = make_f64_buf(&g5)?;
        let w5b = make_f64_buf(&w5)?;
        let (_, y5) = run_grid_sample(
            view(&x5b, &in5_s, &in5_st, DType::F64),
            view(&g5b, &g5_s, &g5_st, DType::F64),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Reflection,
            false,
        )?;
        let (gi5, gg5) = run_grid_sample_backward(
            view(&w5b, &o5_s, &o5_st, DType::F64),
            view(&x5b, &in5_s, &in5_st, DType::F64),
            view(&g5b, &g5_s, &g5_st, DType::F64),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Reflection,
            false,
            true,
            true,
        )?;
        assert_close_f64(
            &y5.copy_to_host_f64()?,
            &[
                0.7621380114,
                -0.5356222657,
                0.2132534318,
                -0.7716018977,
                0.830114052,
                1.0569567712,
                1.3646709326,
                1.1583823421,
            ],
            1e-9,
            "torch_gs5d_y",
        );
        let gi5_v = gi5
            .ok_or_else(|| FireError::BackendError("gi5".into()))?
            .copy_to_host_f64()?;
        assert_close_f64(
            &gi5_v[..6],
            &[
                0.0,
                0.0602739828,
                0.4189150676,
                0.1038632506,
                0.2952158308,
                0.0873347325,
            ],
            1e-9,
            "torch_gs5d_gi",
        );
        let gg5_v = gg5
            .ok_or_else(|| FireError::BackendError("gg5".into()))?
            .copy_to_host_f64()?;
        assert_close_f64(
            &gg5_v,
            &[
                -0.5509256938,
                -1.7254380657,
                -1.5354509019,
                0.0,
                0.5579591189,
                -2.3098663767,
                -0.2212409518,
                0.0,
                0.0,
                0.0,
                1.1859391795,
                0.0,
            ],
            1e-9,
            "torch_gs5d_gg",
        );
        Ok(())
    }

    // ---- 8. Strided/Offset Views, Empty Batches (0-size Guard), Masks, and NaN/Tie Parity ----

    #[test]
    fn strided_offset_empty_masks_and_nan_parity_cpu_and_igpu() -> FireResult<()> {
        let mut devs = vec![Device::Cpu];
        if igpu_is_available() {
            devs.push(Device::Igpu);
        }

        // Reference non-contiguous (transposed H<->W + offset=3) grid_sample on CPU vs iGPU
        let mut raw = vec![99.0f32; 3];
        raw.extend(det_vals_f32(12, 50.0));
        let in_s = Shape::new(&[1, 1, 3, 4]);
        // Transposed layout of [1, 1, 4, 3]: strides [12, 12, 1, 3]
        let in_st_t = Strides::new(&[12, 12, 1, 3]);
        let g_s = Shape::new(&[1, 2, 2, 2]);
        let g_st = Strides::contiguous(&g_s);
        let g_v = vec![-0.4f32, 0.3, 0.6, -0.2, 0.0, 0.8, -0.9, -0.5];

        let cpu_raw = make_f32_buf(Device::Cpu, &raw)?;
        let cpu_g = make_f32_buf(Device::Cpu, &g_v)?;
        let cpu_v = TensorView {
            buf: &cpu_raw,
            shape: &in_s,
            strides: &in_st_t,
            offset: 3,
            dtype: DType::F32,
        };
        let (os, cpu_out) = run_grid_sample(
            cpu_v,
            view(&cpu_g, &g_s, &g_st, DType::F32),
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Border,
            false,
        )?;
        let cpu_out_f32 = cpu_out.copy_to_host_f32()?;

        for dev in devs {
            let fb_before = execution_stats().cpu_fallback_ops;

            // Strided + offset view parity
            let dev_raw = make_f32_buf(dev, &raw)?;
            let dev_g = make_f32_buf(dev, &g_v)?;
            let dev_v = TensorView {
                buf: &dev_raw,
                shape: &in_s,
                strides: &in_st_t,
                offset: 3,
                dtype: DType::F32,
            };
            let (_, dev_out) = run_grid_sample(
                dev_v,
                view(&dev_g, &g_s, &g_st, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
            )?;
            assert_close_f32(
                &dev_out.copy_to_host_f32()?,
                &cpu_out_f32,
                1e-5,
                "strided_gs",
            );

            // Partial backward masks: (false, true), (true, false), (false, false), plus Nearest (false, true)
            let ost = Strides::contiguous(&os);
            let (gi_n, gg_y) = run_grid_sample_backward(
                view(&dev_out, &os, &ost, DType::F32),
                dev_v,
                view(&dev_g, &g_s, &g_st, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Border,
                false,
                false,
                true,
            )?;
            assert!(gi_n.is_none() && gg_y.is_some());
            let (gi_n2, gg_n2) = run_grid_sample_backward(
                view(&dev_out, &os, &ost, DType::F32),
                dev_v,
                view(&dev_g, &g_s, &g_st, DType::F32),
                GridSampleMode::Nearest,
                GridSamplePaddingMode::Zeros,
                false,
                false,
                true,
            )?;
            assert!(gi_n2.is_none());
            assert_eq!(
                gg_n2
                    .ok_or_else(|| FireError::BackendError("gg_n2".into()))?
                    .copy_to_host_f32()?,
                vec![0.0f32; 8]
            );
            let (gi_0, gg_0) = run_grid_sample_backward(
                view(&dev_out, &os, &ost, DType::F32),
                dev_v,
                view(&dev_g, &g_s, &g_st, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
                false,
                false,
            )?;
            assert!(gi_0.is_none() && gg_0.is_none());

            // Empty batch N == 0 across grid_sample, max_pool1d, avg_pool3d, max_unpool2d (zero 0-size NDRange!)
            let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;
            let e4_s = Shape::new(&[0, 2, 3, 3]);
            let e4_st = Strides::contiguous(&e4_s);
            let eg4_s = Shape::new(&[0, 2, 2, 2]);
            let eg4_st = Strides::contiguous(&eg4_s);
            let (eos, eob) = run_grid_sample(
                view(&empty_b, &e4_s, &e4_st, DType::F32),
                view(&empty_b, &eg4_s, &eg4_st, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
            )?;
            assert_eq!(eos.dims(), &[0, 2, 2, 2]);
            assert_eq!(eob.byte_len(), 0);

            // C == 0 in grid_sample_backward -> grad_grid is all zeros of size grid.numel()
            let c0_in_s = Shape::new(&[1, 0, 3, 4]);
            let c0_in_st = Strides::contiguous(&c0_in_s);
            let c0_o_s = Shape::new(&[1, 0, 2, 2]);
            let c0_o_st = Strides::contiguous(&c0_o_s);
            let (gi_c0, gg_c0) = run_grid_sample_backward(
                view(&empty_b, &c0_o_s, &c0_o_st, DType::F32),
                view(&empty_b, &c0_in_s, &c0_in_st, DType::F32),
                view(&dev_g, &g_s, &g_st, DType::F32),
                GridSampleMode::Bilinear,
                GridSamplePaddingMode::Zeros,
                false,
                true,
                true,
            )?;
            assert_eq!(
                gi_c0
                    .ok_or_else(|| FireError::BackendError("gi_c0".into()))?
                    .byte_len(),
                0
            );
            assert_eq!(
                gg_c0
                    .ok_or_else(|| FireError::BackendError("gg_c0".into()))?
                    .copy_to_host_f32()?,
                vec![0.0f32; 8]
            );

            // Empty batch N == 0 for max_pool1d and max_unpool2d
            let e1_s = Shape::new(&[0, 2, 4]);
            let e1_st = Strides::contiguous(&e1_s);
            let (ep1s, ep1v, ep1i) = run_max_pool1d(
                view(&empty_b, &e1_s, &e1_st, DType::F32),
                Pool1dParams {
                    kernel_size: 2,
                    stride: 2,
                    padding: 0,
                    dilation: 1,
                    ceil_mode: false,
                    count_include_pad: false,
                },
            )?;
            assert_eq!(ep1s.dims(), &[0, 2, 2]);
            assert_eq!(ep1v.byte_len(), 0);
            assert_eq!(ep1i.byte_len(), 0);

            let (eu_s, eu_b) = run_max_unpool2d(
                view(&empty_b, &e4_s, &e4_st, DType::F32),
                view(&empty_b, &e4_s, &e4_st, DType::I32),
                MaxUnpool2dParams {
                    kernel_size: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                    output_size: None,
                },
            )?;
            assert_eq!(eu_s.dims(), &[0, 2, 6, 6]);
            assert_eq!(eu_b.byte_len(), 0);

            // MaxPool1d NaN propagation & ties-pick-first & -inf handling
            let nan_vals = vec![
                1.0f32,
                f32::NAN,
                5.0, // NaN at idx 1
                f32::NAN,
                5.0,
                f32::NAN, // last NaN at idx 2 (matches PyTorch)
                3.0,
                5.0,
                5.0, // tie -> first max at idx 1
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY, // -inf -> idx 0
            ];
            let ns = Shape::new(&[4, 3]);
            let nst = Strides::contiguous(&ns);
            let nb = make_f32_buf(dev, &nan_vals)?;
            let (_, nv, ni) = run_max_pool1d(
                view(&nb, &ns, &nst, DType::F32),
                Pool1dParams {
                    kernel_size: 3,
                    stride: 3,
                    padding: 0,
                    dilation: 1,
                    ceil_mode: false,
                    count_include_pad: false,
                },
            )?;
            let nv_f = nv.copy_to_host_f32()?;
            let ni_i = ni.copy_to_host_i32()?;
            assert!(nv_f[0].is_nan() && ni_i[0] == 1, "single NaN mismatch");
            assert!(nv_f[1].is_nan() && ni_i[1] == 2, "double NaN mismatch");
            assert_eq!(nv_f[2], 5.0);
            assert_eq!(ni_i[2], 1);
            assert_eq!(nv_f[3], f32::NEG_INFINITY);
            assert_eq!(ni_i[3], 0);

            if dev == Device::Igpu {
                assert_eq!(
                    execution_stats().cpu_fallback_ops,
                    fb_before,
                    "iGPU strided/empty/NaN tests must have zero CPU fallback"
                );
            }
        }
        Ok(())
    }
}
