//! Differentiable `cdist`, `tensordot`, `searchsorted`, `bucketize`, `histc`, `histogram`,
//! `isin`, `meshgrid`, `cartesian_prod`, `block_diag`, and `vander` (Group 20).

pub mod cdist_tensordot;
pub mod search_hist_grid;

pub use cdist_tensordot::*;
pub use search_hist_grid::*;

#[cfg(test)]
mod tests;
