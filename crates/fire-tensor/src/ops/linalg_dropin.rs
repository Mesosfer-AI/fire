//! Wave 11 Group 26A linear algebra extensions (`fire.linalg`):
//! - Matrix functions & powers: [`linalg_matrix_exp`], [`linalg_matrix_power`]
//! - Rank, products & norms: [`linalg_matrix_rank`], [`linalg_multi_dot`], [`linalg_vecdot`],
//!   [`linalg_norm`], [`linalg_diagonal`], [`linalg_vander`]
//! - Householder QR primitives: [`geqrf`], [`linalg_householder_product`], [`ormqr`]
//! - Bunch-Kaufman LDL factorization & solve: [`linalg_ldl_factor_ex`], [`linalg_ldl_factor`],
//!   [`linalg_ldl_solve`]
//! - Extended & checked decompositions/solvers: [`linalg_cholesky_ex`], [`cholesky_solve`],
//!   [`linalg_lu_factor_ex`], [`linalg_solve_ex`]
//! - Tensor linear algebra: [`linalg_tensorsolve`], [`linalg_tensorinv`]
//! - Low-rank & iterative eigensolvers: [`svd_lowrank`], [`pca_lowrank`], [`lobpcg`]

pub mod ex_solvers;
mod helpers;
pub mod householder_qr;
pub mod ldl_solvers;
pub mod lowrank_lobpcg;
pub mod matrix_exp_power;
pub mod norms_products_rank;
pub mod tensor_solve_inv;

pub use ex_solvers::{cholesky_solve, linalg_cholesky_ex, linalg_lu_factor_ex, linalg_solve_ex};
pub use householder_qr::{geqrf, linalg_householder_product, ormqr};
pub use ldl_solvers::{linalg_ldl_factor, linalg_ldl_factor_ex, linalg_ldl_solve};
pub use lowrank_lobpcg::{lobpcg, pca_lowrank, svd_lowrank};
pub use matrix_exp_power::{linalg_matrix_exp, linalg_matrix_power};
pub use norms_products_rank::{
    linalg_diagonal, linalg_matrix_rank, linalg_multi_dot, linalg_norm, linalg_vander,
    linalg_vecdot,
};
pub use tensor_solve_inv::{linalg_tensorinv, linalg_tensorsolve};

#[cfg(test)]
mod tests;
