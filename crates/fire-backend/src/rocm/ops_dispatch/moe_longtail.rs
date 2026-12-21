//! ROCm runtime dispatch for MoE grouped matmul (fwd/scaled/bwd), Kronecker product,
//! Lp renorm (fwd/bwd), hardshrink (fwd/bwd), and 1D unfold view backward.

mod grouped_gemm;
mod longtail_ops;
#[cfg(test)]
mod tests;

use fire_types::{FireError, FireResult};

use crate::{cpu_pool, StorageBuffer, TensorView};

fn rocm_view_to_cpu_storage(
    view: TensorView<'_>,
    op: &str,
    name: &str,
) -> FireResult<StorageBuffer> {
    let StorageBuffer::Rocm(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' expected Device::Rocm storage, got {}",
            view.buf.device()
        )));
    };
    let bytes = buf.read_to_host_bytes()?;
    Ok(StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes)?))
}
