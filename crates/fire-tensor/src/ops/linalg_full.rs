//! Differentiable `fire.linalg` tensor operations (`qr`, `svd`, `svdvals`, `cholesky`,
//! `lu_factor`, `lu`, `lu_solve`, `solve`, `solve_triangular`, `inv`, `pinv`, `eigh`,
//! `eigvalsh`, `det`, `slogdet`, `matrix_norm`, `cond`, `lstsq`, `kron`, `cross`).

use fire_types::{DType, Device, FireError, FireResult};

pub use fire_backend::cpu::linalg_decomp::QrMode;

use crate::autograd::no_grad;
pub use crate::ops::linalg_complex::{eig, eigvals};
pub use crate::ops::longtail_ops::matrix_sqrth;
use crate::tensor::Tensor;

pub mod decomp_qr_svd_eigh;
pub mod inv_det_norm_lstsq;
pub mod kron_cross;
pub mod lu_cholesky_solve;

pub use decomp_qr_svd_eigh::*;
pub use inv_det_norm_lstsq::*;
pub use kron_cross::*;
pub use lu_cholesky_solve::*;

/// Builds an `[n, n]` `DType::Bool` diagonal mask (`true` iff `i == j`) on `device`.
fn diag_bool_mask(n: usize, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Tensor::zeros(&[0, 0], DType::Bool, device);
    }
    let idx = Tensor::arange_i64(0, n as i64, 1, DType::I32, device)?;
    idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)
}

/// Embeds a batched vector `v [..., n]` into a batched diagonal matrix `[..., n, n]`
/// using fully differentiable operations (`Cpu`, `Igpu`, and `Meta` safe).
fn diag_embed_batched(v: &Tensor) -> FireResult<Tensor> {
    let rank = v.rank();
    if rank == 0 {
        return Err(FireError::ShapeMismatch(
            "diag_embed_batched requires rank >= 1".into(),
        ));
    }
    let n = v.dims()[rank - 1];
    if n == 0 {
        let mut out_dims = v.dims().to_vec();
        out_dims.push(0);
        return Tensor::zeros(&out_dims, v.dtype(), v.device());
    }
    let mask = no_grad(|| diag_bool_mask(n, v.device()))?;
    let eye = no_grad(|| {
        let one = Tensor::ones(&[1, 1], v.dtype(), v.device())?;
        let zero = Tensor::zeros(&[1, 1], v.dtype(), v.device())?;
        Tensor::where_cond(&mask, &one, &zero)
    })?;
    v.unsqueeze(-1)?.mul(&eye)
}

/// Replaces the main diagonal of `[..., n, n]` matrix `mat` with `1.0` (differentiable).
fn set_diag_to_one(mat: &Tensor) -> FireResult<Tensor> {
    let n = mat.dims()[mat.rank() - 1];
    if n == 0 {
        return Ok(mat.clone());
    }
    let mask = no_grad(|| diag_bool_mask(n, mat.device()))?;
    mat.masked_fill(&mask, 1.0)
}

#[inline]
fn validate_linalg_float(op: &str, t: &Tensor) -> FireResult<()> {
    if matches!(t.dtype(), DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(FireError::DTypeMismatch(format!(
            "{op}: requires F32 or F64 dtype, got {}",
            t.dtype()
        )))
    }
}

fn check_non_inference_outputs(op: &str, outputs: &[&Tensor]) -> FireResult<()> {
    for (i, t) in outputs.iter().enumerate() {
        if t.is_inference() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: cannot attach autograd graph to inference output {i}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests_decomp;
#[cfg(test)]
mod tests_solvers;
