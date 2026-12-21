//! Wave 11 C-ABI entrypoints for Groups 23, 24, and 26A runtime state, checkpoint bundles,
//! tensor factories & predicates, order statistics & elementary math, scatter/segment reductions,
//! BLAS contractions, linear algebra extensions, special/Chebyshev functions, Hermitian FFTs,
//! spectral windows, and masked tensor tails.

pub mod linalg_special_fft;
pub mod runtime_ckpt_factories;
pub mod stats_scatter_blas;

pub use linalg_special_fft::*;
pub use runtime_ckpt_factories::*;
pub use stats_scatter_blas::*;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{get_tensor, insert_tensor, remove_tensor, write_slice};

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

/// Validates that an optional output pointer is either null or properly aligned for `u64`.
fn validate_opt_out_u64(ptr: *mut u64, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Ok(());
    }
    let align = std::mem::align_of::<u64>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    Ok(())
}

/// Inserts `primary` and (when `out_secondary` is non-null) `secondary` atomically, rolling back
/// `primary` if inserting or writing `secondary` fails.
///
/// # Safety
/// `out_secondary` must be null or valid and aligned for writing a single `u64`.
unsafe fn store_primary_and_opt_secondary(
    primary: Tensor,
    secondary: Tensor,
    out_secondary: *mut u64,
    name: &str,
) -> FireResult<u64> {
    let primary_h = insert_tensor(primary)?;
    if !out_secondary.is_null() {
        // SAFETY: Caller guarantees non-null `out_secondary` is writable for one `u64`;
        // `write_slice` validates alignment before dereferencing.
        let slot = match unsafe { write_slice(out_secondary, 1, name) } {
            Ok(s) => s,
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        };
        match insert_tensor(secondary) {
            Ok(sec_h) => slot[0] = sec_h,
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        }
    }
    Ok(primary_h)
}
