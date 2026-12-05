//! Core [`Module`] trait implemented by all neural network layers in `fire-nn`.

use fire_tensor::Tensor;
use fire_types::FireResult;

/// Common interface for differentiable neural network modules.
pub trait Module {
    /// Runs the layer forward pass on input tensor `x`.
    fn forward(&self, x: &Tensor) -> FireResult<Tensor>;

    /// Returns all trainable parameter tensors owned by this module.
    fn parameters(&self) -> Vec<Tensor>;

    /// Returns `(parameter_name, tensor)` pairs suitable for checkpoints and state dicts.
    fn named_parameters(&self) -> Vec<(String, Tensor)>;
}
