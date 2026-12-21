//! Differentiable loss and activation `Module` layers matching PyTorch 2.14.1 semantics.
//!
//! Includes [`Reduction`], 10 loss modules (`MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`,
//! `BCEWithLogitsLoss`, `BCELoss`, `NLLLoss`, `KLDivLoss`, `CosineEmbeddingLoss`, `CTCLoss`),
//! and 13 activation modules (`LeakyReLU`, `ELU`, `SELU`, `CELU`, `Mish`, `Hardswish`,
//! `Hardsigmoid`, `Hardtanh`, `Softplus`, `Softsign`, `LogSigmoid`, `PReLU`, `GLU`).

mod activations;
mod losses;

#[cfg(test)]
mod tests;

pub use activations::*;
pub use losses::*;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

/// Reduction mode shared by all Wave 8 loss modules, matching PyTorch `reduction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    /// Return unreduced per-element (or per-sample) losses.
    None,
    /// Mean over all elements (or valid weighted elements for `NLLLoss` / length-normalized mean for `CTCLoss`).
    #[default]
    Mean,
    /// Sum over all elements.
    Sum,
    /// Sum over all elements divided by the batch dimension (`dim 0`, or `1` for 0-D scalars).
    BatchMean,
}

/// Creates a 1-element (or 0-D scalar for 0-D `like`) constant tensor matching `like`'s dtype and device.
fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

fn validate_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<()> {
    if a.device() != b.device() {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: device mismatch ({} vs {})",
            a.device(),
            b.device()
        )));
    }
    if a.dtype() != b.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch ({} vs {})",
            a.dtype(),
            b.dtype()
        )));
    }
    if !a.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            a.dtype()
        )));
    }
    Ok(())
}

fn validate_float_single(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn apply_reduction(
    elem: &Tensor,
    reduction: Reduction,
    batch_size: Option<usize>,
) -> FireResult<Tensor> {
    match reduction {
        Reduction::None => Ok(elem.clone()),
        Reduction::Sum => elem.sum_dims(&[], false),
        Reduction::Mean => elem.mean_dims(&[], false),
        Reduction::BatchMean => {
            let b = batch_size.unwrap_or_else(|| elem.dims().first().copied().unwrap_or(1));
            let total = elem.sum_dims(&[], false)?;
            let denom = Tensor::full_with_dtype(&[], b as f64, elem.dtype(), elem.device())?;
            total.div(&denom)
        }
    }
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let t = Tensor::from_f64(vals, shape, device)?;
    if dtype == DType::F64 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}
