//! Pluggable CPU, Intel/portable OpenCL 3.0 iGPU, and zero-byte Meta compute backends for Fire.

mod core_ops_types;
pub mod cpu;
pub mod cuda;
pub mod dispatch_adv_quant;
pub mod dispatch_adv_vision;
pub mod dispatch_comp_special;
pub mod dispatch_comp_tensor;
pub mod dispatch_cuda_rocm;
mod dispatch_cuda_strided;
pub mod dispatch_dropin;
mod dispatch_ext;
pub mod dispatch_flex_sparse;
pub mod dispatch_gpu_flex_sparse;
pub mod dispatch_gpu_reduce_spatial;
pub mod dispatch_gpu_spatial_bwd;
mod dispatch_hp;
pub mod dispatch_longtail;
pub mod dispatch_med;
pub mod dispatch_surface;
pub mod igpu;
pub mod meta;
pub mod rocm;
mod telemetry_runtime;

pub use core_ops_types::*;
pub use dispatch_adv_quant::*;
pub use dispatch_adv_vision::*;
pub use dispatch_comp_special::*;
pub use dispatch_comp_tensor::*;
pub use dispatch_cuda_strided::*;
pub use dispatch_dropin::*;
pub use dispatch_ext::*;
pub use dispatch_flex_sparse::*;
pub use dispatch_hp::*;
pub use dispatch_longtail::*;
pub use dispatch_med::*;
pub use dispatch_surface::*;
pub use telemetry_runtime::*;

pub(crate) use telemetry_runtime::{
    cpu_pool, record_cpu_op, record_cuda_op, record_fallback_op, record_igpu_op,
    record_kernel_compile, record_meta_op, record_rocm_op, require_igpu, unsupported_device_err,
};

use fire_types::{DType, Device, FireError, FireResult, Shape};

#[cfg(test)]
use fire_alloc::PooledCpuBuffer;
#[cfg(test)]
use fire_types::Strides;
#[cfg(test)]
use std::sync::atomic::Ordering;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use telemetry_runtime::PROFILER_ACTIVE;

pub use cuda::async_rt::{
    current_cuda_stream, set_current_cuda_stream, CudaEvent, CudaGraph, CudaStream,
};
pub use cuda::introspect_nccl::{
    cuda_get_device_properties, cuda_get_rng_state, cuda_get_rng_state_all, cuda_initial_seed,
    cuda_manual_seed, cuda_manual_seed_all, cuda_mem_get_info, cuda_memory_stats,
    cuda_memory_summary, cuda_reset_peak_memory_stats, cuda_set_rng_state, cuda_set_rng_state_all,
    nccl_capabilities, nccl_is_available, nccl_version, nvtx_current_depth, nvtx_is_available,
    nvtx_mark, nvtx_range_pop, nvtx_range_push, CudaDeviceProperties, CudaMemoryStats,
    NcclCapabilities,
};
pub use fire_alloc::MemoryStatsSnapshot;
pub use igpu::pool::IgpuBuffer;
pub use igpu::IgpuContext;
pub use rocm::async_rt::{
    current_rocm_stream, set_current_rocm_stream, HipGraph, RocmEvent, RocmStream,
};
pub use rocm::introspect_rccl::{
    rccl_capabilities, rccl_is_available, rccl_version, rocm_get_device_properties,
    rocm_get_rng_state, rocm_get_rng_state_all, rocm_initial_seed, rocm_manual_seed,
    rocm_manual_seed_all, rocm_mem_get_info, rocm_memory_stats, rocm_memory_summary,
    rocm_reset_peak_memory_stats, rocm_set_rng_state, rocm_set_rng_state_all, roctx_current_depth,
    roctx_is_available, roctx_mark, roctx_range_pop, roctx_range_push, RcclCapabilities,
    RocmDeviceProperties, RocmMemoryStats,
};
pub use rocm::{RocmBuffer, RocmContext};

fn ensure_same_device(a: Device, b: Device, op: &str) -> FireResult<()> {
    if a == b {
        Ok(())
    } else {
        Err(FireError::DeviceMismatch(format!(
            "{op} inputs must be on the same device, got {a} and {b}"
        )))
    }
}

fn host_copy_buffer(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let bytes = view.buf.copy_to_host_bytes()?;
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn rebind_view<'a>(view: TensorView<'a>, buf: &'a StorageBuffer) -> TensorView<'a> {
    TensorView {
        buf,
        shape: view.shape,
        strides: view.strides,
        offset: view.offset,
        dtype: view.dtype,
    }
}

/// Copies any strided/offset/broadcast tensor view into dense contiguous storage on the same device.
pub fn materialize_contiguous(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    match view.device() {
        Device::Cpu => {
            let out = cpu::materialize_contiguous(cpu_pool(), view)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if let Some((buf, cu, hit)) = ctx.materialize_contiguous(view)? {
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(buf));
            }
            let h = host_copy_buffer(view)?;
            let cpu_out = cpu::materialize_contiguous(cpu_pool(), rebind_view(view, &h))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(view.shape, view.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_materialize(view),
    }
}

/// Dispatches an elementwise unary kernel on `x.device()`.
pub fn run_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "unary")?;
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_unary(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (out, cu, hit) = ctx.run_unary(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let h = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_unary(cpu_pool(), op, rebind_view(x, &h))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_unary(op, x),
    }
}

/// Dispatches an elementwise broadcast binary kernel on `a.device()`.
pub fn run_binary(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Binary op dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype != DType::I16 {
        cpu::ensure_float_dtype(a.dtype, "binary")?;
    }
    match a.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_binary(cpu_pool(), op, a, b, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) || a.dtype == DType::I16 {
                let (out, cu, hit) = ctx.run_binary(op, a, b, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu::elementwise::run_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, out_shape)?;
            let _ = b.strides.expand(b.shape, out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(out_shape, a.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_binary(op, a, b, out_shape)
        }
    }
}

/// Dispatches an axis reduction (`Sum`, `Mean`, Welford `Var`, `Max`) along `dim`.
pub fn run_reduce(
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "reduce")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_reduce(cpu_pool(), op, x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_reduce(op, x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_reduce(cpu_pool(), op, rebind_view(x, &h), dim, keepdim)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 && matches!(op, ReduceOp::Max) {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_reduce(op, x, dim, keepdim)
        }
    }
}

/// Dispatches `argmax` along `dim`, producing compact `DType::I32` indices.
pub fn run_argmax(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "argmax")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_argmax(cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_argmax(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &h), dim, keepdim)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute argmax over an empty dimension".into(),
                ));
            }
            record_meta_op();
            let buf = meta::empty_output(&out_shape, DType::I32);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_argmax(x, dim, keepdim)
        }
    }
}

/// Dispatches numerically stable `softmax` (`log=false`) or `log_softmax` (`log=true`) along `dim`.
pub fn run_softmax(x: TensorView<'_>, dim: usize, log: bool) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, if log { "log_softmax" } else { "softmax" })?;
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "Softmax dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::reduce::run_softmax(cpu_pool(), x, dim, log)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_softmax(x, dim, log)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let h = host_copy_buffer(x)?;
            let cpu_out = cpu::reduce::run_softmax(cpu_pool(), rebind_view(x, &h), dim, log)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_softmax(x, dim, log)
        }
    }
}

/// Dispatches tiled 2D or 3D batched matrix multiplication `a @ b`.
pub fn run_matmul(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "matmul")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Matmul dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "matmul")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_matmul(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_matmul(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) =
                cpu::matmul::run_matmul(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = Shape::matmul_output(a.shape, b.shape)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, a.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_matmul(a, b),
    }
}

/// Dispatches fused `RMSNorm` along the last dimension.
pub fn run_rms_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), weight.device(), "rms_norm")?;
    if x.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "RMSNorm dtype mismatch: {} vs {}",
            x.dtype, weight.dtype
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_rms_norm(cpu_pool(), x, weight, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_rms_norm(x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let cpu_out = cpu::fused::run_rms_norm(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                eps,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "RMSNorm requires input rank >= 1".into(),
                ));
            };
            if weight.shape.dims() != [d] {
                return Err(FireError::ShapeMismatch(format!(
                    "RMSNorm weight shape {} must match last dim [{d}]",
                    weight.shape
                )));
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_rms_norm(x, weight, eps)
        }
    }
}

/// Dispatches `LayerNorm` along the last dimension.
pub fn run_layer_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), weight.device(), "layer_norm")?;
    ensure_same_device(x.device(), bias.device(), "layer_norm")?;
    if x.dtype != weight.dtype || x.dtype != bias.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "LayerNorm dtype mismatch: {}, {}, {}",
            x.dtype, weight.dtype, bias.dtype
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "layer_norm")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_layer_norm(cpu_pool(), x, weight, bias, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_layer_norm(x, weight, bias, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let hb = host_copy_buffer(bias)?;
            let cpu_out = cpu::fused::run_layer_norm(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                rebind_view(bias, &hb),
                eps,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "LayerNorm requires input rank >= 1".into(),
                ));
            };
            if weight.shape.dims() != [d] || bias.shape.dims() != [d] {
                return Err(FireError::ShapeMismatch(format!(
                    "LayerNorm weight {} and bias {} must match last dim [{d}]",
                    weight.shape, bias.shape
                )));
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_layer_norm(x, weight, bias, eps)
        }
    }
}

/// Dispatches chunked online mean `cross_entropy` loss over `logits [N, V]` and `I32` `targets [N]`.
pub fn run_cross_entropy(logits: TensorView<'_>, targets: TensorView<'_>) -> FireResult<f32> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy")?;
    match logits.device() {
        Device::Cpu => {
            let loss = cpu::fused::run_cross_entropy(logits, targets)?;
            record_cpu_op();
            Ok(loss)
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (loss, cu, hit) = ctx.run_cross_entropy(logits, targets)?;
                record_igpu_op(cu, hit);
                return Ok(loss);
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let loss =
                cpu::fused::run_cross_entropy(rebind_view(logits, &hl), rebind_view(targets, &ht))?;
            record_fallback_op();
            Ok(loss)
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy(&logits, &targets)?;
            record_meta_op();
            Ok(0.0)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_cross_entropy(logits, targets)
        }
    }
}

/// Dispatches chunked online `cross_entropy_backward` gradient wrt `logits`.
pub fn run_cross_entropy_backward(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy_backward")?;
    match logits.device() {
        Device::Cpu => {
            let out =
                cpu::fused::run_cross_entropy_backward(cpu_pool(), logits, targets, grad_loss)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (out, cu, hit) = ctx.run_cross_entropy_backward(logits, targets, grad_loss)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let cpu_out = cpu::fused::run_cross_entropy_backward(
                cpu_pool(),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                grad_loss,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy(&logits, &targets)?;
            record_meta_op();
            Ok(meta::empty_output(logits.shape, logits.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_cross_entropy_backward(logits, targets, grad_loss)
        }
    }
}

/// Dispatches block-tiled Flash-style scaled dot-product attention (`[B, H, T, D]`).
pub fn run_sdpa(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(q.device(), k.device(), "sdpa")?;
    ensure_same_device(q.device(), v.device(), "sdpa")?;
    match q.device() {
        Device::Cpu => {
            let out = cpu::fused::run_sdpa(cpu_pool(), q, k, v, is_causal)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (out, cu, hit) = ctx.run_sdpa(q, k, v, is_causal)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let cpu_out = cpu::fused::run_sdpa(
                cpu_pool(),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                is_causal,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let (b, h, t_q, _, _, d_v) = cpu::fused::validate_sdpa(&q, &k, &v)?;
            record_meta_op();
            Ok(meta::empty_output(&Shape::new(&[b, h, t_q, d_v]), q.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_sdpa(q, k, v, is_causal)
        }
    }
}

/// Dispatches `I32` embedding lookup over `weight [V, D]` and `indices [...]`.
pub fn run_embedding(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(weight.device(), indices.device(), "embedding")?;
    match weight.device() {
        Device::Cpu => {
            let (shape, out) = cpu::fused::run_embedding(cpu_pool(), weight, indices)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (shape, out, cu, hit) = ctx.run_embedding(weight, indices)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let (shape, cpu_out) = cpu::fused::run_embedding(
                cpu_pool(),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
            )?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let (_, _, out_shape) = cpu::fused::validate_embedding(&weight, &indices)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, weight.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_embedding(weight, indices)
        }
    }
}

/// Dispatches weight-only symmetric per-channel Int8 linear layer.
pub fn run_int8_linear(
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w_q.device(), "int8_linear")?;
    ensure_same_device(x.device(), scales.device(), "int8_linear")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "int8_linear")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::fused::run_int8_linear(cpu_pool(), x, w_q, scales, bias)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_int8_linear(x, w_q, scales, bias)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w_q)?;
            let hs = host_copy_buffer(scales)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hb.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::fused::run_int8_linear(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w_q, &hw),
                rebind_view(scales, &hs),
                bias_view,
            )?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let (_, _, _, out_shape) =
                cpu::fused::validate_int8_linear(&x, &w_q, &scales, bias.as_ref())?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_int8_linear(x, w_q, scales, bias)
        }
    }
}

/// Precompiles and caches a fused pointwise kernel ahead of execution.
pub fn precompile_fused_pointwise(
    steps: &[FusedStep],
    num_inputs: usize,
    device: Device,
) -> FireResult<(u64, bool)> {
    cpu::elementwise::validate_fused_steps(steps, num_inputs)?;
    match device {
        Device::Cpu | Device::Meta => Ok((0, true)),
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.precompile_fused_pointwise(steps, num_inputs)?;
            record_kernel_compile(cu, hit);
            Ok((cu, hit))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_precompile_fused(steps, num_inputs, device)
        }
    }
}

/// Executes a fused pointwise chain in a single CPU loop or dynamically JIT-compiled OpenCL C kernel.
pub fn run_fused_pointwise(
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    cpu::elementwise::validate_fused_steps(steps, inputs.len())?;
    for inp in inputs {
        ensure_same_device(device, inp.device(), "fused_pointwise")?;
    }
    let dtype = inputs.first().map_or(DType::F32, |v| v.dtype);
    cpu::ensure_float_dtype(dtype, "fused_pointwise")?;
    for inp in inputs {
        if inp.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Fused pointwise input dtype mismatch: expected {dtype}, got {}",
                inp.dtype
            )));
        }
    }

    match device {
        Device::Cpu => {
            let out = cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, inputs, out_shape)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), 0, true))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let all_native = inputs.iter().all(|v| is_igpu_native_float(v.dtype));
            if all_native {
                let (out, cu, hit) = ctx.run_fused_pointwise(steps, inputs, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(out), cu, hit));
            }
            let host_bufs: Vec<StorageBuffer> = inputs
                .iter()
                .map(|&v| host_copy_buffer(v))
                .collect::<FireResult<Vec<_>>>()?;
            let host_views: Vec<TensorView<'_>> = inputs
                .iter()
                .zip(&host_bufs)
                .map(|(&v, b)| rebind_view(v, b))
                .collect();
            let cpu_out =
                cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, &host_views, out_shape)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((gpu, 0, true))
        }
        Device::Meta => {
            for inp in inputs {
                let _ = inp.strides.expand(inp.shape, out_shape)?;
            }
            record_meta_op();
            Ok((meta::empty_output(out_shape, dtype), 0, true))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_fused_pointwise(steps, inputs, out_shape, device)
        }
    }
}

/// Runs a single in-place AdamW update on separate dense `F32`/`F16`/`BF16` CUDA buffers.
/// Coefficients are `[decay, first_weight, second_weight, bias_correction2, epsilon, negative_step_size]`.
#[allow(clippy::too_many_arguments)]
pub fn run_adamw_f32_cuda(
    param: &mut StorageBuffer,
    grad: &StorageBuffer,
    first: &mut StorageBuffer,
    second: &mut StorageBuffer,
    dtypes: [DType; 4],
    numel: usize,
    coefficients: [f32; 6],
) -> FireResult<()> {
    let (
        StorageBuffer::Cuda(param),
        StorageBuffer::Cuda(grad),
        StorageBuffer::Cuda(first),
        StorageBuffer::Cuda(second),
    ) = (param, grad, first, second)
    else {
        return Err(FireError::DeviceMismatch(
            "run_adamw_f32_cuda requires CUDA buffers".into(),
        ));
    };
    let ordinal = param.ordinal();
    cuda::cuda_context_for_ordinal(ordinal)?.launch_adamw_f32_step(
        param,
        grad,
        first,
        second,
        dtypes,
        numel,
        coefficients,
    )?;
    if numel != 0 {
        record_cuda_op(ordinal);
    }
    Ok(())
}

/// Runs a batched in-place scaled AdamW update across packed `F32`/`F16`/`BF16` CUDA buffers on one device.
pub fn run_adamw_f32_multi_cuda(items: &mut [AdamwF32MultiItem<'_>]) -> FireResult<()> {
    if items.is_empty() {
        return Ok(());
    }
    let mut ordinal: Option<usize> = None;
    let mut cuda_items = Vec::with_capacity(items.len());
    for item in items.iter_mut() {
        let (
            StorageBuffer::Cuda(param),
            StorageBuffer::Cuda(grad),
            StorageBuffer::Cuda(first),
            StorageBuffer::Cuda(second),
        ) = (
            &mut *item.param,
            item.grad,
            &mut *item.first,
            &mut *item.second,
        )
        else {
            return Err(FireError::DeviceMismatch(
                "run_adamw_f32_multi_cuda requires CUDA buffers".into(),
            ));
        };
        let ord = *ordinal.get_or_insert_with(|| param.ordinal());
        if param.ordinal() != ord
            || grad.ordinal() != ord
            || first.ordinal() != ord
            || second.ordinal() != ord
        {
            return Err(FireError::DeviceMismatch(format!(
                "run_adamw_f32_multi_cuda requires all buffers on cuda:{ord}"
            )));
        }
        cuda_items.push(cuda::ops_dispatch::CudaAdamwF32MultiItem {
            param,
            grad,
            first,
            second,
            dtypes: item.dtypes,
            numel: item.numel,
            coefficients: item.coefficients,
        });
    }
    let Some(ord) = ordinal else {
        return Ok(());
    };
    let launches =
        cuda::cuda_context_for_ordinal(ord)?.launch_adamw_f32_multi_step(&mut cuda_items)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(())
}

/// Runs batched CUDA `GradScaler` unscaling and `Inf`/`NaN` overflow detection across contiguous
/// `F32`/`F16`/`BF16` views on a single CUDA device.
pub fn run_unscale_check_inf_cuda(
    items: &mut [UnscaleCudaItem<'_>],
    inv_scale: f32,
) -> FireResult<bool> {
    if !inv_scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "run_unscale_check_inf_cuda: inv_scale must be finite, got {inv_scale}"
        )));
    }
    if items.is_empty() {
        return Ok(false);
    }
    let mut ordinal: Option<usize> = None;
    let mut cuda_items = Vec::with_capacity(items.len());
    for item in items.iter_mut() {
        let (cuda_buf, buf_ord) = match &mut item.buf {
            UnscaleCudaBuf::Mut(StorageBuffer::Cuda(buf)) => {
                let o = buf.ordinal();
                (cuda::ops_dispatch::CudaUnscaleBuf::Mut(buf), o)
            }
            UnscaleCudaBuf::Ref(StorageBuffer::Cuda(buf)) => {
                let o = buf.ordinal();
                (cuda::ops_dispatch::CudaUnscaleBuf::Ref(buf), o)
            }
            _ => {
                return Err(FireError::DeviceMismatch(
                    "run_unscale_check_inf_cuda requires CUDA buffers".into(),
                ));
            }
        };
        let ord = *ordinal.get_or_insert(buf_ord);
        if buf_ord != ord {
            return Err(FireError::DeviceMismatch(format!(
                "run_unscale_check_inf_cuda requires all buffers on cuda:{ord}"
            )));
        }
        cuda_items.push(cuda::ops_dispatch::CudaUnscaleItem {
            buf: cuda_buf,
            offset: item.offset,
            numel: item.numel,
            dtype: item.dtype,
            read_only: item.read_only,
        });
    }
    let Some(ord) = ordinal else {
        return Ok(false);
    };
    let (found_inf, launches) = cuda::cuda_context_for_ordinal(ord)?
        .launch_unscale_check_inf(&mut cuda_items, inv_scale)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(found_inf)
}

/// Runs a batched in-place FP32 CUDA Muon optimizer step across stacked weights/moments/variance,
/// scratch workspace, and per-matrix gradient views on a single CUDA device.
pub fn run_muon_f32_cuda_step(params: &mut MuonF32CudaParams<'_>) -> FireResult<()> {
    if params.grads.is_empty() {
        return Ok(());
    }
    let (
        StorageBuffer::Cuda(weights),
        StorageBuffer::Cuda(mom),
        StorageBuffer::Cuda(var),
        StorageBuffer::Cuda(work),
    ) = (
        &mut *params.weights,
        &mut *params.mom,
        &mut *params.var,
        &mut *params.work,
    )
    else {
        return Err(FireError::DeviceMismatch(
            "run_muon_f32_cuda_step requires CUDA buffers".into(),
        ));
    };
    let ord = weights.ordinal();
    if mom.ordinal() != ord || var.ordinal() != ord || work.ordinal() != ord {
        return Err(FireError::DeviceMismatch(format!(
            "run_muon_f32_cuda_step requires all buffers on cuda:{ord}"
        )));
    }
    let mut cuda_grads = Vec::with_capacity(params.grads.len());
    for &(grad_buf, grad_off) in params.grads {
        let StorageBuffer::Cuda(g) = grad_buf else {
            return Err(FireError::DeviceMismatch(
                "run_muon_f32_cuda_step requires CUDA gradient buffers".into(),
            ));
        };
        if g.ordinal() != ord {
            return Err(FireError::DeviceMismatch(format!(
                "run_muon_f32_cuda_step requires all buffers on cuda:{ord}"
            )));
        }
        cuda_grads.push((g, grad_off));
    }
    let mut cuda_params = cuda::ops_dispatch::CudaMuonStepParams {
        weights,
        mom,
        var,
        work,
        grads: &cuda_grads,
        start_idx: params.start_idx,
        rows: params.rows,
        cols: params.cols,
        mu: params.mu,
        beta: params.beta,
        lr: params.lr,
        wd: params.wd,
        coeffs: params.coeffs,
        steps: params.steps,
        chunk: params.chunk,
        compact: params.compact,
        tc_level: params.tc_level,
        grad_scale: params.grad_scale,
    };
    let launches = cuda::cuda_context_for_ordinal(ord)?.launch_muon_f32_step(&mut cuda_params)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(())
}

#[cfg(test)]
mod lib_tests;
