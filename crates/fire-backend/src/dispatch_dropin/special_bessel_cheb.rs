//! Drop-in special unary (modified/spherical Bessel, Airy) and Chebyshev polynomial dispatchers.

use fire_types::{Device, FireResult, Shape};

use super::{DropinChebKind, DropinSpecialUnaryOp};
use crate::cpu::dropin_ops as cpu_ops;
use crate::cpu::ensure_float_dtype;
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::igpu::dropin_kernels::is_igpu_dropin_float;
use crate::igpu::dropin_ops::is_igpu_dropin_scalar_ext;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

/// Dispatches elementwise [`DropinSpecialUnaryOp`] (modified Bessel I0/I1/K0/K1/K0e/K1e,
/// spherical Bessel j0, Airy Ai, and Airy Ai').
pub fn run_dropin_special_unary(
    op: DropinSpecialUnaryOp,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_float_dtype(x.dtype, "dropin_special_unary")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_dropin_special_unary(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(x.dtype) {
                let (out, cu, hit) = ctx.run_dropin_special_unary(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu_ops::run_dropin_special_unary(cpu_pool(), op, rebind_view(x, &hx))?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu_ops::run_dropin_special_unary(cpu_pool(), op, rebind_view(x, &hx))
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
    }
}

/// Dispatches broadcasted Chebyshev `V`/`W` and shifted `T`/`U`/`V`/`W` polynomials.
pub fn run_dropin_chebyshev(
    kind: DropinChebKind,
    x: TensorView<'_>,
    n: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), n.device(), "dropin_chebyshev")?;
    ensure_float_dtype(x.dtype, "dropin_chebyshev")?;
    cpu_ops::ensure_chebyshev_degree_dtype(n.dtype)?;
    let _ = x.strides.expand(x.shape, out_shape)?;
    let _ = n.strides.expand(n.shape, out_shape)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu_ops::run_dropin_chebyshev(cpu_pool(), kind, x, n, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_dropin_float(x.dtype) && is_igpu_dropin_scalar_ext(n.dtype) {
                let (out, cu, hit) = ctx.run_dropin_chebyshev(kind, x, n, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hn = host_copy_buffer(n)?;
            let cpu_out = cpu_ops::run_dropin_chebyshev(
                cpu_pool(),
                kind,
                rebind_view(x, &hx),
                rebind_view(n, &hn),
                out_shape,
            )?;
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            record_fallback_op();
            Ok(gpu)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            let hn = host_copy_buffer(n)?;
            cpu_ops::run_dropin_chebyshev(
                cpu_pool(),
                kind,
                rebind_view(x, &hx),
                rebind_view(n, &hn),
                out_shape,
            )
        }),
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(out_shape, x.dtype))
        }
    }
}
