//! Differentiable complex `fire.linalg` & general non-symmetric `eig`/`eigvals` (Group 21).
//!
//! Provides:
//! - General non-symmetric [`eig`] and [`eigvals`] for `F32`, `F64`, `Complex64`, and `Complex128`
//!   with analytical Wirtinger / real-projected autograd.
//! - Full `Complex64` / `Complex128` dispatchers with exact PyTorch return dtypes and analytical
//!   Wirtinger backward passes seamlessly invoked by `fire_tensor::ops::linalg_full`.

pub mod complex_decomp_solve;
pub mod complex_inv_norm_lstsq;
pub mod eig_nonsym;
mod helpers;

pub(crate) use complex_decomp_solve::{
    complex_cholesky, complex_lu, complex_lu_factor, complex_lu_solve, complex_qr, complex_solve,
    complex_solve_triangular, complex_svd, complex_svdvals,
};
pub(crate) use complex_inv_norm_lstsq::{
    complex_cond, complex_det, complex_eigh, complex_eigvalsh, complex_inv, complex_inv_ex,
    complex_lstsq, complex_matrix_norm, complex_pinv, complex_slogdet,
};
pub use eig_nonsym::*;
pub(crate) use helpers::{adjoint, reduce_complex_grad_to_shape};

#[cfg(test)]
mod tests;
