//! Differentiable tensor operations delegating kernel execution to `fire-backend`.

mod binary;
mod compare;
mod indexing;
mod linalg;
mod loss_embed;
mod norm;
mod reduce;
mod sdpa;
mod unary;

pub use compare::CompareOp;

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
        other => Err(FireError::DTypeMismatch(format!(
            "scalar_const requires floating-point dtype, got {other}"
        ))),
    }
}

/// High-accuracy error function `erf(z)` (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
pub(crate) fn erf_f64(z: f64) -> f64 {
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let x = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
}
