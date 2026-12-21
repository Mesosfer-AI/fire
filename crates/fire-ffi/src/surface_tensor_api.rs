//! Wave 12 C-ABI entrypoints for Group 28 surface tensor operations and autograd mode toggles:
//! - Inverse hyperbolics (`acosh`, `asinh`, `atanh` for real & complex dtypes)
//! - Reductions & array helpers (`logsumexp`, `amax`, `amin`, `aminmax`, `prod_all`, `prod_dim`,
//!   `count_nonzero`, `argwhere`, `fliplr`, `flipud`, `broadcast_to`)
//! - Fused arithmetic, algebra, combinatorics, calculus, histograms & linalg (`addcmul`,
//!   `addcdiv`, `addmv`, `addbmm`, `linalg_cross`, `combinations`, `gradient`, `histogramdd`,
//!   `cholesky_inverse`, `lu_unpack`, `linalg_polar`)
//! - Version-bumping in-place ops, `index_put` / `index_put_`, stochastic fills, and autograd
//!   leaf / `grad_fn` queries
//! - Thread-local autograd mode toggles (`set_detect_anomaly`, `is_anomaly_enabled`,
//!   `is_anomaly_check_nan_enabled`, `set_grad_enabled`)
//!
//! All handles use the crate-wide opaque `u64` registry (`crate::handles`), returning `0` on
//! handle-producing errors or `-1` on `c_int` status/query errors with diagnostics stored in
//! `fire_last_error` / `fire_last_error_code`.

pub mod inplace_ops;
pub mod math_reduce_algebra;

pub use inplace_ops::*;
pub use math_reduce_algebra::*;

#[cfg(test)]
mod tests;

use fire_types::{FireError, FireResult};

fn check_distinct_u64_ptrs(a: *mut u64, name_a: &str, b: *mut u64, name_b: &str) -> FireResult<()> {
    let size = std::mem::size_of::<u64>();
    if !a.is_null() && (a as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_a}'"
        )));
    }
    if !b.is_null() && (b as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_b}'"
        )));
    }
    if !a.is_null() && !b.is_null() && (a as usize).abs_diff(b as usize) < size {
        return Err(FireError::InvalidArgument(format!(
            "Overlapping output pointers for '{name_a}' and '{name_b}'"
        )));
    }
    Ok(())
}
