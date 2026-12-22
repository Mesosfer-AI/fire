//! Differentiable tensor operations delegating kernel execution to `fire-backend`.

pub mod activations;
pub mod adv_indexing;
pub mod amp;
mod binary;
pub mod comp_scan_bitwise;
pub mod comp_search_grid;
mod compare;
pub mod complex_fft;
pub mod conv;
pub mod dropin_factories_pred;
pub mod dropin_scatter_blas;
pub mod dropin_stats_math;
pub mod flex_attn;
pub mod foreach;
pub mod fp8_linear;
pub mod fp8_ops;
pub mod gradcheck;
pub mod gradgradcheck;
pub mod grouped_mm;
mod indexing;
mod linalg;
pub mod linalg_complex;
pub mod linalg_dropin;
pub mod linalg_full;
pub mod longtail_ops;
mod loss_embed;
pub mod losses_ext;
pub mod metric_pool_ops;
mod norm;
pub mod quant_grid_ops;
mod reduce;
pub mod scan_einsum;
mod sdpa;
pub mod spatial_ext;
pub mod special_fft_masked_dropin;
pub mod special_windows;
pub mod surface_algebra;
pub mod surface_math_reduce;
mod unary;

pub use compare::CompareOp;
pub use grouped_mm::{grouped_mm, scaled_grouped_mm};
pub use linalg::{clear_inference_weight_cache, clear_inference_weight_cache_for_device};
pub use longtail_ops::{ger, hardshrink, matrix_sqrth, msort, renorm};

use fire_types::{DType, Device, FireError, FireResult};

use crate::tensor::Tensor;

pub(crate) fn validate_same_device(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({} vs {})",
            a.device(),
            b.device()
        )));
    }
    Ok(())
}

pub(crate) fn validate_same_dtype(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    if a.dtype() != b.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch ({} vs {})",
            a.dtype(),
            b.dtype()
        )));
    }
    Ok(())
}

pub(crate) fn validate_float_dtype(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

/// Creates a 1-element constant tensor broadcastable to `like` without widening 0-D scalars.
pub(crate) fn scalar_const_like(val: f32, like: &Tensor) -> FireResult<Tensor> {
    scalar_const(val, like.rank() == 0, like.dtype(), like.device())
}

pub(crate) fn scalar_const(
    val: f32,
    is_scalar_rank: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape: &[usize] = if is_scalar_rank { &[] } else { &[1] };
    match dtype {
        DType::F64 => {
            let bytes = f64::from(val).to_le_bytes();
            Tensor::from_bytes(&bytes, shape, DType::F64, device)
        }
        DType::F32 => Tensor::full(shape, val, device),
        DType::F16 => {
            let bytes = DType::f32_to_f16_bits(val).to_le_bytes();
            Tensor::from_bytes(&bytes, shape, DType::F16, device)
        }
        DType::BF16 => {
            let bytes = DType::f32_to_bf16_bits(val).to_le_bytes();
            Tensor::from_bytes(&bytes, shape, DType::BF16, device)
        }
        DType::F8E4M3Fn => {
            let bytes = [DType::f32_to_f8e4m3fn_bits(val)];
            Tensor::from_bytes(&bytes, shape, DType::F8E4M3Fn, device)
        }
        DType::F8E5M2 => {
            let bytes = [DType::f32_to_f8e5m2_bits(val)];
            Tensor::from_bytes(&bytes, shape, DType::F8E5M2, device)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "scalar_const requires floating-point dtype, got {other}"
        ))),
    }
}

/// Creates a 1-element constant tensor in full `f64` precision broadcastable to `like`.
pub(crate) fn scalar_const_f64_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}
