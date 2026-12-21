//! Wave 13 long-tail neural network layers matching PyTorch 2.14.1 semantics:
//! [`Hardshrink`], [`LinearCrossEntropyLoss`], [`AdaptiveLogSoftmaxWithLoss`] (with [`AsmOutput`]
//! and [`TailCluster`]), [`FeatureAlphaDropout`] / [`feature_alpha_dropout`], and lightweight
//! weight parametrizations ([`Parametrization`], [`AffineParametrization`], [`ParametrizedLinear`]).

mod adaptive_ce_loss;
mod parametrization_dropout;

#[cfg(test)]
mod tests;

pub use adaptive_ce_loss::*;
pub use parametrization_dropout::*;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

fn validate_float_tensor(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}
