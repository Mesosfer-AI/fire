//! Wave 12 C-ABI entrypoints for `nn::init` (`init_ext`), `nn::utils` parameter vectorization /
//! Conv-BN / Linear-BN fusion / weight & spectral norm removal, runtime device/backend inspection
//! & kernel catalog counts (`cuda`, `rocm`, `igpu`), and Wave 12 distribution & transform tails.

pub mod backend_dist_tails;
pub mod nn_init_utils;

pub use backend_dist_tails::*;
pub use nn_init_utils::*;

#[cfg(test)]
mod tests;

use fire_types::{FireError, FireResult};

fn validate_req_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output pointer for '{name}'"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    if (ptr as usize)
        .checked_add(std::mem::size_of::<T>())
        .is_none()
    {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name}'"
        )));
    }
    Ok(())
}

fn check_disjoint_u64_ptrs(a: *mut u64, name_a: &str, b: *mut u64, name_b: &str) -> FireResult<()> {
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
