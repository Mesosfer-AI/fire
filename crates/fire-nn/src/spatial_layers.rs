//! Extended spatial, normalization, padding, `EmbeddingBag`, `WeightNormLinear`, and
//! `SpectralNormLinear` `Module` implementations matching PyTorch 2.14.1 semantics.
//!
//! All layers are built as `#![forbid(unsafe_code)]` differentiable `Tensor` compositions
//! supporting full [`crate::module::Module`] lifecycle (`forward`, `parameters`,
//! `named_parameters`, `buffers`, `named_buffers`, `state_dict`, `load_state_dict`,
//! `train`, `eval`, `is_training`, `to_device_dtype`).

use fire_tensor::Tensor;
use fire_types::{DType, FireError, FireResult};

pub mod conv_transpose;
pub mod embedding_bag;
pub mod norm_padding;
pub mod pool_upsample_fold;
pub mod weight_spectral_norm;

#[cfg(test)]
mod tests;

pub use conv_transpose::*;
pub use embedding_bag::*;
pub use norm_padding::*;
pub use pool_upsample_fold::*;
pub use weight_spectral_norm::*;

fn cast_dtype(t: &Tensor, dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

fn validate_float_tensor(op: &str, t: &Tensor) -> FireResult<()> {
    if !t.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            t.dtype()
        )));
    }
    Ok(())
}

fn conv_out_size(
    op: &str,
    in_len: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> FireResult<usize> {
    let eff_k = dilation
        .checked_mul(kernel.saturating_sub(1))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: kernel dilation overflow")))?;
    let padded = in_len
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: padded size overflow")))?;
    if padded < eff_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: padded input size {padded} is smaller than effective kernel size {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}
