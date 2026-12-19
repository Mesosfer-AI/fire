//! Backend dispatchers for 4D/5D `affine_grid` and `grid_sample` forward/backward.

use fire_types::{Device, FireResult, Shape};

use super::{GridSampleMode, GridSamplePaddingMode};
use crate::cpu::grid_pool_adv as cpu_ops;
use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, run_discrete_gpu_host_fallback_opt_pair,
    run_discrete_gpu_host_fallback_shaped,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::dispatch_gpu_reduce_spatial;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};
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
                dispatch_gpu_reduce_spatial::try_run_affine_grid_gpu(theta, size, align_corners)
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
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_grid_sample_fwd_gpu(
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
            if let Some(res) = dispatch_gpu_reduce_spatial::try_run_grid_sample_bwd_gpu(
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
