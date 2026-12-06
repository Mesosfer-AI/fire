//! Backend dispatcher for Wave 8 medium-priority and domain subsystem operations:
//! non-constant padding modes, extended activations (`leaky_relu`..`prelu`),
//! pointwise losses (`smooth_l1`, `huber`, `bce`, `kl_div`), N-D `nll_loss`, and `ctc_loss`.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_discrete_gpu_host_fallback, run_discrete_gpu_host_fallback_opt_pair,
    run_discrete_gpu_host_fallback_pair, run_discrete_gpu_host_fallback_shaped,
    run_discrete_gpu_host_fallback_with, upload_to_discrete_gpu,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

pub use crate::cpu::losses_act::{SELU_ALPHA, SELU_SCALE};

/// Padding mode matching PyTorch `torch.nn.functional.pad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PadMode {
    #[default]
    Constant,
    Reflect,
    Replicate,
    Circular,
}

/// Loss reduction mode matching PyTorch `reduction` (`none` / `mean` / `sum` / `batchmean`).
///
/// Only `kl_div` accepts `LossReduction::BatchMean`; all other losses return `InvalidArgument`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LossReduction {
    None,
    #[default]
    Mean,
    Sum,
    BatchMean,
}

/// Extended unary activation codes dispatched natively across CPU, OpenCL iGPU, and Meta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtActivationOp {
    LeakyRelu,
    Elu,
    Selu,
    Celu,
    Mish,
    Hardswish,
    Hardsigmoid,
    Hardtanh,
    Softplus,
    Softsign,
    LogSigmoid,
}

/// Elementwise binary loss codes dispatched natively across CPU, OpenCL iGPU, and Meta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointwiseLossOp {
    SmoothL1,
    Huber,
    BinaryCrossEntropy,
    KlDiv,
    KlDivLogTarget,
}

// ============================================================================
// 1. Extended Padding Modes
// ============================================================================

/// Dispatches 1D/2D/3D padding in `Constant`, `Reflect`, `Replicate`, or `Circular` mode
/// natively across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_pad_mode(
    x: TensorView<'_>,
    pad: &[isize],
    mode: PadMode,
    value: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "pad_with_mode")?;
    if mode == PadMode::Constant {
        return crate::run_pad(x, pad, value);
    }
    let out_shape = cpu::losses_act::validate_pad_mode(x.shape, pad, mode)?;

    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::losses_act::run_pad_mode(cpu_pool(), x, pad, mode, value)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_pad_mode(x, pad, mode, value)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::losses_act::run_pad_mode(cpu_pool(), rebind_view(x, &hx), pad, mode, value)?;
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
                cpu::losses_act::run_pad_mode(cpu_pool(), rebind_view(x, &hx), pad, mode, value)
            })
        }
    }
}

/// Dispatches backward pass of `pad_with_mode` natively across CPU, OpenCL iGPU, and Meta.
pub fn run_pad_mode_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(grad_out.dtype, "pad_with_mode_backward")?;
    let expected_out = cpu::losses_act::validate_pad_mode(in_shape, pad, mode)?;
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "pad_with_mode_backward: grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    if mode == PadMode::Constant {
        let neg_pad: Vec<isize> = pad
            .iter()
            .map(|&p| {
                p.checked_neg().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "pad_with_mode_backward: pad negation overflow for {p}"
                    ))
                })
            })
            .collect::<FireResult<_>>()?;
        let (_, buf) = crate::run_pad(grad_out, &neg_pad, 0.0)?;
        return Ok(buf);
    }

    match grad_out.device() {
        Device::Cpu => {
            let out =
                cpu::losses_act::run_pad_mode_backward(cpu_pool(), grad_out, in_shape, pad, mode)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_pad_mode_backward(grad_out, in_shape, pad, mode)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let cpu_out = cpu::losses_act::run_pad_mode_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                pad,
                mode,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            cpu::losses_act::run_pad_mode_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                pad,
                mode,
            )
        }),
    }
}

// ============================================================================
// 2. Extended Activations & PReLU
// ============================================================================

/// Dispatches an extended unary activation forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_ext_activation(
    op: ExtActivationOp,
    x: TensorView<'_>,
    p0: f64,
    p1: f64,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "ext_activation")?;
    cpu::losses_act::validate_ext_activation_params(op, p0, p1)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::losses_act::run_ext_activation(cpu_pool(), op, x, p0, p1)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_ext_activation(op, x, p0, p1)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::losses_act::run_ext_activation(cpu_pool(), op, rebind_view(x, &hx), p0, p1)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::losses_act::run_ext_activation(cpu_pool(), op, rebind_view(x, &hx), p0, p1)
        }),
    }
}

/// Dispatches an extended unary activation backward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_ext_activation_backward(
    op: ExtActivationOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    p0: f64,
    p1: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "ext_activation_backward")?;
    cpu::ensure_float_dtype(x.dtype, "ext_activation_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "ext_activation_backward: dtype mismatch ({} vs {})",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "ext_activation_backward: shape mismatch ({} vs {})",
            grad_out.shape, x.shape
        )));
    }
    cpu::losses_act::validate_ext_activation_params(op, p0, p1)?;

    match x.device() {
        Device::Cpu => {
            let out =
                cpu::losses_act::run_ext_activation_backward(cpu_pool(), op, grad_out, x, p0, p1)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_ext_activation_backward(op, grad_out, x, p0, p1)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::losses_act::run_ext_activation_backward(
                cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                p0,
                p1,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::losses_act::run_ext_activation_backward(
                cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                p0,
                p1,
            )
        }),
    }
}

/// Dispatches `prelu(x, weight)` forward natively across CPU, OpenCL iGPU, and Meta.
pub fn run_prelu(x: TensorView<'_>, weight: TensorView<'_>) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), weight.device(), "prelu")?;
    cpu::ensure_float_dtype(x.dtype, "prelu")?;
    if x.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "prelu: dtype mismatch ({} vs {})",
            x.dtype, weight.dtype
        )));
    }
    let _ = cpu::losses_act::validate_prelu_shapes(x.shape, weight.shape)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::losses_act::run_prelu(cpu_pool(), x, weight)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_prelu(x, weight)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let cpu_out = cpu::losses_act::run_prelu(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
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
            let hw = host_copy_buffer(weight)?;
            cpu::losses_act::run_prelu(cpu_pool(), rebind_view(x, &hx), rebind_view(weight, &hw))
        }),
    }
}

/// Dispatches `prelu` backward natively across CPU, OpenCL iGPU, and Meta, returning `(grad_x, grad_weight)`.
pub fn run_prelu_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), x.device(), "prelu_backward")?;
    ensure_same_device(x.device(), weight.device(), "prelu_backward")?;
    cpu::ensure_float_dtype(x.dtype, "prelu_backward")?;
    if grad_out.dtype != x.dtype || x.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "prelu_backward: dtype mismatch (grad_out={}, x={}, weight={})",
            grad_out.dtype, x.dtype, weight.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "prelu_backward: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    let _ = cpu::losses_act::validate_prelu_shapes(x.shape, weight.shape)?;

    match x.device() {
        Device::Cpu => {
            let (gx, gw) = cpu::losses_act::run_prelu_backward(cpu_pool(), grad_out, x, weight)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gx), StorageBuffer::Cpu(gw)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, cu, hit) = ctx.run_prelu_backward(grad_out, x, weight)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gx), StorageBuffer::Igpu(gw)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let (gx, gw) = cpu::losses_act::run_prelu_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(weight.shape, weight.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(weight)?;
                cpu::losses_act::run_prelu_backward(
                    cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x, &hx),
                    rebind_view(weight, &hw),
                )
            })
        }
    }
}

// ============================================================================
// 3. Pointwise Binary Losses
// ============================================================================

/// Dispatches elementwise unreduced pointwise loss forward across CPU, OpenCL iGPU, and Meta.
///
/// Callers must pass equal-shaped views (broadcasted via zero-copy `expand` beforehand).
pub fn run_pointwise_loss_elem(
    op: PointwiseLossOp,
    input: TensorView<'_>,
    target: TensorView<'_>,
    param: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(input.device(), target.device(), "pointwise_loss")?;
    cpu::ensure_float_dtype(input.dtype, "pointwise_loss")?;
    if input.dtype != target.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "pointwise_loss: dtype mismatch ({} vs {})",
            input.dtype, target.dtype
        )));
    }
    if input.shape != target.shape {
        return Err(FireError::ShapeMismatch(format!(
            "pointwise_loss: expected expanded equal shapes, got {} vs {}",
            input.shape, target.shape
        )));
    }
    cpu::losses_act::validate_pointwise_loss_param(op, param)?;

    match input.device() {
        Device::Cpu => {
            let out =
                cpu::losses_act::run_pointwise_loss_elem(cpu_pool(), op, input, target, param)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (out, cu, hit) = ctx.run_pointwise_loss_elem(op, input, target, param)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(input)?;
            let ht = host_copy_buffer(target)?;
            let cpu_out = cpu::losses_act::run_pointwise_loss_elem(
                cpu_pool(),
                op,
                rebind_view(input, &hx),
                rebind_view(target, &ht),
                param,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(input.shape, input.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(input)?;
            let ht = host_copy_buffer(target)?;
            cpu::losses_act::run_pointwise_loss_elem(
                cpu_pool(),
                op,
                rebind_view(input, &hx),
                rebind_view(target, &ht),
                param,
            )
        }),
    }
}

/// Dispatches elementwise pointwise loss backward across CPU, OpenCL iGPU, and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_pointwise_loss_elem_backward(
    op: PointwiseLossOp,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    target: TensorView<'_>,
    param: f64,
    need_input: bool,
    need_target: bool,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), input.device(), "pointwise_loss_backward")?;
    ensure_same_device(input.device(), target.device(), "pointwise_loss_backward")?;
    cpu::ensure_float_dtype(input.dtype, "pointwise_loss_backward")?;
    if grad_out.dtype != input.dtype || input.dtype != target.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "pointwise_loss_backward: dtype mismatch (grad_out={}, input={}, target={})",
            grad_out.dtype, input.dtype, target.dtype
        )));
    }
    if grad_out.shape != input.shape || input.shape != target.shape {
        return Err(FireError::ShapeMismatch(format!(
            "pointwise_loss_backward: shape mismatch (grad_out={}, input={}, target={})",
            grad_out.shape, input.shape, target.shape
        )));
    }
    cpu::losses_act::validate_pointwise_loss_param(op, param)?;

    match input.device() {
        Device::Cpu => {
            let (gx, gt) = cpu::losses_act::run_pointwise_loss_elem_backward(
                cpu_pool(),
                op,
                grad_out,
                input,
                target,
                param,
                need_input,
                need_target,
            )?;
            record_cpu_op();
            Ok((gx.map(StorageBuffer::Cpu), gt.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (gx, gt, cu, hit) = ctx.run_pointwise_loss_elem_backward(
                    op,
                    grad_out,
                    input,
                    target,
                    param,
                    need_input,
                    need_target,
                )?;
                record_igpu_op(cu, hit);
                return Ok((gx.map(StorageBuffer::Igpu), gt.map(StorageBuffer::Igpu)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(input)?;
            let ht = host_copy_buffer(target)?;
            let (gx, gt) = cpu::losses_act::run_pointwise_loss_elem_backward(
                cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(input, &hx),
                rebind_view(target, &ht),
                param,
                need_input,
                need_target,
            )?;
            record_fallback_op();
            let gx_gpu = gx
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            let gt_gpu = gt
                .map(|b| StorageBuffer::from_bytes(Device::Igpu, b.as_slice()))
                .transpose()?;
            Ok((gx_gpu, gt_gpu))
        }
        Device::Meta => {
            record_meta_op();
            let gx = need_input.then(|| meta::empty_output(input.shape, input.dtype));
            let gt = need_target.then(|| meta::empty_output(target.shape, target.dtype));
            Ok((gx, gt))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_opt_pair(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(input)?;
                let ht = host_copy_buffer(target)?;
                cpu::losses_act::run_pointwise_loss_elem_backward(
                    cpu_pool(),
                    op,
                    rebind_view(grad_out, &hg),
                    rebind_view(input, &hx),
                    rebind_view(target, &ht),
                    param,
                    need_input,
                    need_target,
                )
            })
        }
    }
}

// ============================================================================
// 4. NLL Loss (1D, 2D, and N-D)
// ============================================================================

/// Dispatches 1D/2D/N-D `nll_loss` forward natively across CPU, OpenCL iGPU, and Meta.
///
/// Returns `(out_shape, loss_buf, total_weight_buf, total_weight_dtype)`.
pub fn run_nll_loss(
    input: TensorView<'_>,
    target: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    ignore_index: i64,
    reduction: LossReduction,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer, DType)> {
    ensure_same_device(input.device(), target.device(), "nll_loss")?;
    if let Some(w) = weight {
        ensure_same_device(input.device(), w.device(), "nll_loss")?;
    }
    let layout = cpu::losses_act::validate_nll_loss(
        input.shape,
        input.dtype,
        target.shape,
        target.dtype,
        weight.as_ref().map(|w| (w.shape, w.dtype)),
        reduction,
    )?;

    match input.device() {
        Device::Cpu => {
            let (shape, out, tw) = cpu::losses_act::run_nll_loss(
                cpu_pool(),
                input,
                target,
                weight,
                ignore_index,
                reduction,
            )?;
            record_cpu_op();
            Ok((
                shape,
                StorageBuffer::Cpu(out),
                StorageBuffer::Cpu(tw),
                DType::F64,
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(input.dtype) {
                let (shape, out, tw, cu, hit) =
                    ctx.run_nll_loss(input, target, weight, ignore_index, reduction)?;
                record_igpu_op(cu, hit);
                return Ok((
                    shape,
                    StorageBuffer::Igpu(out),
                    StorageBuffer::Igpu(tw),
                    DType::F32,
                ));
            }
            let hx = host_copy_buffer(input)?;
            let ht = host_copy_buffer(target)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let (shape, out, tw) = cpu::losses_act::run_nll_loss(
                cpu_pool(),
                rebind_view(input, &hx),
                rebind_view(target, &ht),
                wv,
                ignore_index,
                reduction,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, tw.as_slice())?,
                DType::F64,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                layout.out_shape.clone(),
                meta::empty_output(&layout.out_shape, input.dtype),
                meta::empty_output(&Shape::new(&[]), DType::F64),
                DType::F64,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hx = host_copy_buffer(input)?;
                let ht = host_copy_buffer(target)?;
                let hw = weight.map(host_copy_buffer).transpose()?;
                let wv = match (weight, hw.as_ref()) {
                    (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                    _ => None,
                };
                cpu::losses_act::run_nll_loss(
                    cpu_pool(),
                    rebind_view(input, &hx),
                    rebind_view(target, &ht),
                    wv,
                    ignore_index,
                    reduction,
                )
            },
            |(shape, out, tw), d| {
                Ok((
                    shape,
                    upload_to_discrete_gpu(d, out.as_slice())?,
                    upload_to_discrete_gpu(d, tw.as_slice())?,
                    DType::F64,
                ))
            },
        ),
    }
}

/// Dispatches 1D/2D/N-D `nll_loss` backward natively across CPU, OpenCL iGPU, and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_nll_loss_backward(
    grad_out: TensorView<'_>,
    input_shape: &Shape,
    dtype: DType,
    target: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    total_weight: TensorView<'_>,
    ignore_index: i64,
    reduction: LossReduction,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), target.device(), "nll_loss_backward")?;
    ensure_same_device(
        grad_out.device(),
        total_weight.device(),
        "nll_loss_backward",
    )?;
    if let Some(w) = weight {
        ensure_same_device(grad_out.device(), w.device(), "nll_loss_backward")?;
    }
    let layout = cpu::losses_act::validate_nll_loss(
        input_shape,
        dtype,
        target.shape,
        target.dtype,
        weight.as_ref().map(|w| (w.shape, w.dtype)),
        reduction,
    )?;
    if grad_out.dtype != dtype {
        return Err(FireError::DTypeMismatch(format!(
            "nll_loss_backward: grad_out dtype ({}) must match input dtype ({dtype})",
            grad_out.dtype
        )));
    }
    if grad_out.shape != &layout.out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "nll_loss_backward: grad_out shape {} does not match expected {}",
            grad_out.shape, layout.out_shape
        )));
    }
    cpu::ensure_float_dtype(total_weight.dtype, "nll_loss_backward")?;
    if total_weight.numel() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "nll_loss_backward: total_weight must have 1 element, got shape {}",
            total_weight.shape
        )));
    }

    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::losses_act::run_nll_loss_backward(
                cpu_pool(),
                grad_out,
                input_shape,
                dtype,
                target,
                weight,
                total_weight,
                ignore_index,
                reduction,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(dtype) && total_weight.dtype == DType::F32 {
                let (out, cu, hit) = ctx.run_nll_loss_backward(
                    grad_out,
                    input_shape,
                    dtype,
                    target,
                    weight,
                    total_weight,
                    ignore_index,
                    reduction,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let ht = host_copy_buffer(target)?;
            let htw = host_copy_buffer(total_weight)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let cpu_out = cpu::losses_act::run_nll_loss_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                input_shape,
                dtype,
                rebind_view(target, &ht),
                wv,
                rebind_view(total_weight, &htw),
                ignore_index,
                reduction,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(input_shape, dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let ht = host_copy_buffer(target)?;
            let htw = host_copy_buffer(total_weight)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            cpu::losses_act::run_nll_loss_backward(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                input_shape,
                dtype,
                rebind_view(target, &ht),
                wv,
                rebind_view(total_weight, &htw),
                ignore_index,
                reduction,
            )
        }),
    }
}

// ============================================================================
// 5. CTC Loss
// ============================================================================

/// Dispatches batched 3D `[T, N, C]` CTC forward alpha DP natively across CPU, OpenCL iGPU, and Meta.
///
/// Returns `(loss_buf [N], raw_nll_buf [N], log_alpha_buf [N, T, 2*Smax+1], alpha_shape, aux_dtype)`.
pub fn run_ctc_loss(
    log_probs: TensorView<'_>,
    targets: TensorView<'_>,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer, Shape, DType)> {
    ensure_same_device(log_probs.device(), targets.device(), "ctc_loss")?;
    let layout = cpu::losses_act::validate_ctc_loss(
        log_probs.shape,
        log_probs.dtype,
        targets.shape,
        targets.dtype,
        input_lengths,
        target_lengths,
        blank,
    )?;
    let alpha_shape = Shape::try_new(&[layout.batch, layout.max_t, layout.s_len])?;

    match log_probs.device() {
        Device::Cpu => {
            let (loss, raw_nll, log_alpha) = cpu::losses_act::run_ctc_loss(
                cpu_pool(),
                log_probs,
                targets,
                input_lengths,
                target_lengths,
                blank,
                zero_infinity,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(loss),
                StorageBuffer::Cpu(raw_nll),
                StorageBuffer::Cpu(log_alpha),
                alpha_shape,
                DType::F64,
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(log_probs.dtype) {
                let (loss, raw_nll, log_alpha, cu, hit) = ctx.run_ctc_loss(
                    log_probs,
                    targets,
                    input_lengths,
                    target_lengths,
                    blank,
                    zero_infinity,
                )?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(loss),
                    StorageBuffer::Igpu(raw_nll),
                    StorageBuffer::Igpu(log_alpha),
                    alpha_shape,
                    DType::F32,
                ));
            }
            let hlp = host_copy_buffer(log_probs)?;
            let ht = host_copy_buffer(targets)?;
            let (loss, raw_nll, log_alpha) = cpu::losses_act::run_ctc_loss(
                cpu_pool(),
                rebind_view(log_probs, &hlp),
                rebind_view(targets, &ht),
                input_lengths,
                target_lengths,
                blank,
                zero_infinity,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, loss.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, raw_nll.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, log_alpha.as_slice())?,
                alpha_shape,
                DType::F64,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                meta::empty_output(&Shape::new(&[layout.batch]), log_probs.dtype),
                meta::empty_output(&Shape::new(&[layout.batch]), DType::F64),
                meta::empty_output(&alpha_shape, DType::F64),
                alpha_shape,
                DType::F64,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hlp = host_copy_buffer(log_probs)?;
                let ht = host_copy_buffer(targets)?;
                cpu::losses_act::run_ctc_loss(
                    cpu_pool(),
                    rebind_view(log_probs, &hlp),
                    rebind_view(targets, &ht),
                    input_lengths,
                    target_lengths,
                    blank,
                    zero_infinity,
                )
            },
            |(loss, raw_nll, log_alpha), d| {
                Ok((
                    upload_to_discrete_gpu(d, loss.as_slice())?,
                    upload_to_discrete_gpu(d, raw_nll.as_slice())?,
                    upload_to_discrete_gpu(d, log_alpha.as_slice())?,
                    alpha_shape,
                    DType::F64,
                ))
            },
        ),
    }
}

/// Dispatches batched 3D `[T, N, C]` CTC backward beta DP natively across CPU, OpenCL iGPU, and Meta.
#[allow(clippy::too_many_arguments)]
pub fn run_ctc_loss_backward(
    grad_out: TensorView<'_>,
    log_probs: TensorView<'_>,
    targets: TensorView<'_>,
    raw_nll: TensorView<'_>,
    log_alpha: TensorView<'_>,
    input_lengths: &[usize],
    target_lengths: &[usize],
    blank: usize,
    zero_infinity: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), log_probs.device(), "ctc_loss_backward")?;
    ensure_same_device(log_probs.device(), targets.device(), "ctc_loss_backward")?;
    ensure_same_device(log_probs.device(), raw_nll.device(), "ctc_loss_backward")?;
    ensure_same_device(log_probs.device(), log_alpha.device(), "ctc_loss_backward")?;
    let layout = cpu::losses_act::validate_ctc_loss(
        log_probs.shape,
        log_probs.dtype,
        targets.shape,
        targets.dtype,
        input_lengths,
        target_lengths,
        blank,
    )?;
    if grad_out.dtype != log_probs.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "ctc_loss_backward: grad_out dtype ({}) must match log_probs dtype ({})",
            grad_out.dtype, log_probs.dtype
        )));
    }
    if grad_out.shape.dims() != [layout.batch] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: grad_out shape {} must match [N={}]",
            grad_out.shape, layout.batch
        )));
    }
    cpu::ensure_float_dtype(raw_nll.dtype, "ctc_loss_backward")?;
    cpu::ensure_float_dtype(log_alpha.dtype, "ctc_loss_backward")?;
    if raw_nll.shape.dims() != [layout.batch] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: raw_nll shape {} must match [N={}]",
            raw_nll.shape, layout.batch
        )));
    }
    if log_alpha.shape.dims() != [layout.batch, layout.max_t, layout.s_len] {
        return Err(FireError::ShapeMismatch(format!(
            "ctc_loss_backward: log_alpha shape {} must match [N={}, T={}, S={}]",
            log_alpha.shape, layout.batch, layout.max_t, layout.s_len
        )));
    }

    match log_probs.device() {
        Device::Cpu => {
            let out = cpu::losses_act::run_ctc_loss_backward(
                cpu_pool(),
                grad_out,
                log_probs,
                targets,
                raw_nll,
                log_alpha,
                input_lengths,
                target_lengths,
                blank,
                zero_infinity,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(log_probs.dtype)
                && raw_nll.dtype == DType::F32
                && log_alpha.dtype == DType::F32
            {
                let (out, cu, hit) = ctx.run_ctc_loss_backward(
                    grad_out,
                    log_probs,
                    targets,
                    raw_nll,
                    log_alpha,
                    input_lengths,
                    target_lengths,
                    blank,
                    zero_infinity,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hlp = host_copy_buffer(log_probs)?;
            let ht = host_copy_buffer(targets)?;
            let hnll = host_copy_buffer(raw_nll)?;
            let ha = host_copy_buffer(log_alpha)?;
            let cpu_out = cpu::losses_act::run_ctc_loss_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(log_probs, &hlp),
                rebind_view(targets, &ht),
                rebind_view(raw_nll, &hnll),
                rebind_view(log_alpha, &ha),
                input_lengths,
                target_lengths,
                blank,
                zero_infinity,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(log_probs.shape, log_probs.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hgo = host_copy_buffer(grad_out)?;
            let hlp = host_copy_buffer(log_probs)?;
            let ht = host_copy_buffer(targets)?;
            let hnll = host_copy_buffer(raw_nll)?;
            let ha = host_copy_buffer(log_alpha)?;
            cpu::losses_act::run_ctc_loss_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(log_probs, &hlp),
                rebind_view(targets, &ht),
                rebind_view(raw_nll, &hnll),
                rebind_view(log_alpha, &ha),
                input_lengths,
                target_lengths,
                blank,
                zero_infinity,
            )
        }),
    }
}
