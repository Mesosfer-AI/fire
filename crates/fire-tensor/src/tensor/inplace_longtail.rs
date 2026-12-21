//! Wave 13 in-place view mutators (`squeeze_`, `unsqueeze_`, `transpose_`, `t_`, `swapaxes_`,
//! `swapdims_`) and extended value in-place `Tensor` mutation methods (structural, scan,
//! scatter/index reduction, bitwise, comparisons, logical, float/special math, and BLAS).
//!
//! Every in-place mutation follows PyTorch 2.x semantics:
//! 1. Rejects inference tensors mutated outside `inference_mode()`, read-only external buffers
//!    (for value mutators), views of `requires_grad` leaf tensors under grad mode, and for
//!    extended value mutators any `requires_grad` target or float/complex operand while
//!    `is_grad_enabled()`. View mutators (`squeeze_`..`swapdims_`) support differentiable non-leaf
//!    mutations while preserving `is_view`, `is_inference`, and `retains_grad`.
//! 2. Rejects broadcast shapes that would expand `self.shape()` with `FireError::ShapeMismatch`
//!    before mutating `self` or bumping its storage version.
//! 3. Computes updated values under `no_grad` (safe for self-aliasing because results materialize
//!    in a temporary buffer before copy-back), casts back to `self.dtype()` where PyTorch does
//!    (e.g. `eq_`..`ge_` and `logical_*_` write 0/1 in `self.dtype()`), writes back through both
//!    contiguous and strided views, and bumps `storage_version()` by exactly 1.

mod math_scan_inplace;
mod view_shape_inplace;

#[cfg(test)]
mod tests;

use fire_types::{FireError, FireResult};

use crate::autograd::{is_grad_enabled, no_grad};
use crate::tensor::Tensor;

impl Tensor {
    /// Guards extended value in-place mutators against read-only storage, inference tensors
    /// outside `inference_mode()`, views of `requires_grad` leaves, and any `requires_grad`
    /// destination or float/complex RHS operand while `is_grad_enabled()` (so autograd is never
    /// silently corrupted or dropped).
    pub(super) fn ensure_value_inplace_allowed(
        &self,
        op: &str,
        rhs_operands: &[&Tensor],
    ) -> FireResult<()> {
        self.ensure_inplace_allowed(op)?;
        if is_grad_enabled() {
            for rhs in rhs_operands {
                if rhs.requires_grad() && rhs.dtype().supports_autograd() {
                    return Err(FireError::InvalidArgument(format!(
                        "{op}: in-place operation with a requires_grad operand is not allowed while grad is enabled"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates that `out.shape() == self.shape()`, casts `out` to `self.dtype()` under
    /// `no_grad()` when needed, and writes back into `self` (bumping `storage_version()` by 1).
    pub(super) fn write_back_inplace(&self, op: &str, out: &Tensor) -> FireResult<()> {
        if out.shape() != self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: output with shape {} doesn't match the broadcast shape {}",
                self.shape(),
                out.shape()
            )));
        }
        let aligned = if out.dtype() == self.dtype() {
            out.clone()
        } else {
            no_grad(|| out.to_dtype(self.dtype()))?
        };
        self.copy_(&aligned)
    }
}
