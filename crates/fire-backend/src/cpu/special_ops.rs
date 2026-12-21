//! CPU special math kernels (`fire.special`).
//!
//! All scalar implementations operate in IEEE-754 double precision (`f64`) using
//! Lanczos/Stirling gamma approximations, Miller/Hankel Bessel evaluations,
//! Laplace continued fractions, Modified Lentz incomplete gamma, Euler-Maclaurin
//! Hurwitz zeta summation, and division-free 3-term orthogonal polynomial recurrences.
//! Zero `unsafe` code and zero panics in production paths.

pub mod bessel_ortho_poly;
pub mod dispatch_runners;
pub mod gamma_erf_zeta;

pub use bessel_ortho_poly::*;
pub use dispatch_runners::*;
pub use gamma_erf_zeta::*;

pub(crate) use dispatch_runners::{
    ensure_ortho_degree_dtype, run_special_binary, run_special_logit, run_special_multigammaln,
    run_special_ortho_poly, run_special_polygamma, run_special_unary, validate_logit_eps,
    validate_multigammaln_p,
};
