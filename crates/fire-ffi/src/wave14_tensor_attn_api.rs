//! Wave 14 C-ABI entrypoints covering Group 35 (MemoryFormat, untyped storage metadata,
//! strided/permuted factories, atomic in-place storage/layout mutators, `FlexAttention` &
//! `FlexBlockMask`, `SobolEngine`, `conv_tbc`, `fractional_max_pool2d`/`3d`, `rrelu`,
//! `threshold`, `binomial`, `poisson`) and Group 36 sparse tensor formats (`SparseBsrTensor`,
//! `SparseBscTensor`, CSR `sampled_addmm`, and 2:4 `SparseSemiStructuredTensor`).
//!
//! All `extern "C"` entrypoints trap Rust panics at the FFI boundary via `handles::catch_*`,
//! validate raw pointers/lengths/handles before dereferencing, use atomic `handles::update_tensor`
//! for in-place tensor metadata mutations, and roll back handles cleanly on partial failure.

pub mod sparse_nanochat_fp8;
pub mod storage_flex_sobol_pool;

pub use sparse_nanochat_fp8::*;
pub use storage_flex_sobol_pool::*;

#[cfg(test)]
mod tests_attn_layout;
#[cfg(test)]
mod tests_sparse_fp8;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use fire_sparse::{SparseBscTensor, SparseBsrTensor, SparseSemiStructuredTensor};
use fire_tensor::{FlexBlockMask, SobolEngine, Tensor};
use fire_types::{FireError, FireResult};

use crate::handles::get_tensor;

static W14_NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_w14_handle() -> u64 {
    W14_NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

struct LocalTable<T> {
    map: OnceLock<Mutex<HashMap<u64, T>>>,
    label: &'static str,
    lock_name: &'static str,
}

impl<T> LocalTable<T> {
    const fn new(label: &'static str, lock_name: &'static str) -> Self {
        Self {
            map: OnceLock::new(),
            label,
            lock_name,
        }
    }

    fn lock(&self) -> FireResult<MutexGuard<'_, HashMap<u64, T>>> {
        self.map
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| {
                FireError::BackendError(format!("Poisoned FFI {} registry lock", self.lock_name))
            })
    }

    fn insert(&self, val: T) -> FireResult<u64> {
        let id = next_w14_handle();
        let prev = { self.lock()?.insert(id, val) };
        drop(prev);
        Ok(id)
    }

    fn with<F, R>(&self, id: u64, f: F) -> FireResult<R>
    where
        F: FnOnce(&T) -> FireResult<R>,
    {
        if id == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Null {} handle (0)",
                self.label
            )));
        }
        let guard = self.lock()?;
        let item = guard.get(&id).ok_or_else(|| {
            FireError::InvalidArgument(format!("Unknown {} handle {id}", self.label))
        })?;
        f(item)
    }

    fn remove(&self, id: u64) -> FireResult<()> {
        if id != 0 {
            let removed = { self.lock()?.remove(&id) };
            drop(removed);
        }
        Ok(())
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map
            .get()
            .and_then(|m| m.lock().ok())
            .map(|g| g.len())
            .unwrap_or(0)
    }
}

impl<T: Clone> LocalTable<T> {
    fn get_clone(&self, id: u64) -> FireResult<T> {
        self.with(id, |item| Ok(item.clone()))
    }
}

static FLEX_BLOCK_MASKS: LocalTable<FlexBlockMask> =
    LocalTable::new("FlexBlockMask", "flex_block_mask");
static SOBOL_ENGINES: LocalTable<Arc<Mutex<SobolEngine>>> =
    LocalTable::new("SobolEngine", "sobol_engine");
static SPARSE_BSR: LocalTable<SparseBsrTensor> = LocalTable::new("SparseBsrTensor", "sparse_bsr");
static SPARSE_BSC: LocalTable<SparseBscTensor> = LocalTable::new("SparseBscTensor", "sparse_bsc");
static SPARSE_SEMI: LocalTable<SparseSemiStructuredTensor> =
    LocalTable::new("SparseSemiStructuredTensor", "sparse_semi");

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}
