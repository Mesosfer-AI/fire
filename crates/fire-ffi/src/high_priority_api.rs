//! Wave 7 High-Priority C-ABI entrypoints (`finfo`/`iinfo`, `empty_like`, extended math, scans,
//! transforms, views, `einsum`, set ops, scatter & advanced indexing, FP8 `scaled_mm` &
//! `Float8Linear`, higher-order autograd, tensor hooks, custom `Function`, `foreach_*`, and ROCm).

pub mod indexing_fp8_autograd;
pub mod math_scan_views;

pub use indexing_fp8_autograd::*;
pub use math_scan_views::*;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{get_tensor, insert_tensor, read_slice, remove_tensor};

unsafe fn collect_tensors(
    handles: *const u64,
    count: usize,
    name: &str,
) -> FireResult<Vec<Tensor>> {
    // SAFETY: Caller guarantees `handles` is readable for `count` elements when `count > 0`;
    // `read_slice` validates non-null when `count > 0`.
    let ids = unsafe { read_slice(handles, count, name)? };
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

fn store_tensor_list(tensors: Vec<Tensor>, out_slots: &mut [u64]) -> FireResult<()> {
    if tensors.len() != out_slots.len() {
        return Err(FireError::BackendError(format!(
            "Internal output length mismatch: got {}, expected {}",
            tensors.len(),
            out_slots.len()
        )));
    }
    let mut inserted = Vec::with_capacity(tensors.len());
    for (idx, t) in tensors.into_iter().enumerate() {
        match insert_tensor(t) {
            Ok(h) => {
                inserted.push(h);
                out_slots[idx] = h;
            }
            Err(err) => {
                for prev in inserted {
                    let _ = remove_tensor(prev);
                }
                out_slots.fill(0);
                return Err(err);
            }
        }
    }
    Ok(())
}
