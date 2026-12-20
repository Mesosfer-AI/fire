//! Wave 14 C-ABI entrypoints covering Group 35 (MemoryFormat, untyped storage metadata,
//! strided/permuted factories, atomic in-place storage/layout mutators, `FlexAttention` &
//! `FlexBlockMask`, `SobolEngine`, `conv_tbc`, `fractional_max_pool2d`/`3d`, `rrelu`,
//! `threshold`, `binomial`, `poisson`) and Group 36 sparse tensor formats (`SparseBsrTensor`,
//! `SparseBscTensor`, CSR `sampled_addmm`, and 2:4 `SparseSemiStructuredTensor`).
//!
//! All `extern "C"` entrypoints trap Rust panics at the FFI boundary via `handles::catch_*`,
//! validate raw pointers/lengths/handles before dereferencing, use atomic `handles::update_tensor`
//! for in-place tensor metadata mutations, and roll back handles cleanly on partial failure.

use std::collections::HashMap;
use std::os::raw::c_char;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_sparse::{
    bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, semi_structured_linear, semi_structured_mm,
    SparseBscTensor, SparseBsrTensor, SparseSemiStructuredTensor,
};
use fire_tensor::{
    binomial, conv_tbc, create_block_mask, flex_attention, flex_attention_with_lse,
    fractional_max_pool2d_with_indices, fractional_max_pool3d_with_indices, poisson, rrelu,
    threshold as tensor_threshold, FlexBlockMask, FlexScoreMod, SobolEngine, Tensor,
};
use fire_types::{DType, Device, FireError, FireResult, Generator, MemoryFormat, Shape};
use serde_json::json;

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype,
    get_tensor, insert_sparse_csr, insert_tensor, read_slice, remove_tensor, update_tensor,
    validate_out_ptr, with_sparse_csr, write_out_scalar,
};

// ---------------------------------------------------------------------------
// Module-Local Opaque Handle Registry (Wave 14 Types)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Internal Validation, Rollback & RNG Helpers
// ---------------------------------------------------------------------------

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

fn with_opt_seeded_gen<R, F>(has_seed: i32, seed: u64, f: F) -> FireResult<R>
where
    F: FnOnce(Option<&mut Generator>) -> FireResult<R>,
{
    if has_seed != 0 {
        let mut rng = Generator::new(seed);
        f(Some(&mut rng))
    } else {
        f(None)
    }
}

fn insert_tensor_pair(a: Tensor, b: Tensor) -> FireResult<(u64, u64)> {
    let ha = insert_tensor(a)?;
    match insert_tensor(b) {
        Ok(hb) => Ok((ha, hb)),
        Err(err) => {
            let _ = remove_tensor(ha);
            Err(err)
        }
    }
}

fn insert_tensor_triple(a: Tensor, b: Tensor, c: Tensor) -> FireResult<(u64, u64, u64)> {
    let (ha, hb) = insert_tensor_pair(a, b)?;
    match insert_tensor(c) {
        Ok(hc) => Ok((ha, hb, hc)),
        Err(err) => {
            let _ = remove_tensor(ha);
            let _ = remove_tensor(hb);
            Err(err)
        }
    }
}

fn check_disjoint_ranges(ranges: &[(&str, usize, usize)]) -> FireResult<()> {
    for i in 0..ranges.len() {
        let (na, a0, a_len) = ranges[i];
        let a1 = a0.checked_add(a_len).ok_or_else(|| {
            FireError::InvalidArgument(format!("Output pointer address overflow for '{na}'"))
        })?;
        for &(nb, b0, b_len) in &ranges[i + 1..] {
            let b1 = b0.checked_add(b_len).ok_or_else(|| {
                FireError::InvalidArgument(format!("Output pointer address overflow for '{nb}'"))
            })?;
            if a0 < b1 && b0 < a1 {
                return Err(FireError::InvalidArgument(format!(
                    "Overlapping output pointers for '{na}' and '{nb}'"
                )));
            }
        }
    }
    Ok(())
}

/// Inserts `primary` and (when `out_secondary` is non-null) `secondary` atomically, rolling back
/// `primary` if inserting `secondary` fails.
///
/// # Safety
/// `out_secondary` must be null or previously validated via `validate_out_ptr(out_secondary, 1, ...)`.
unsafe fn store_primary_and_opt_secondary(
    primary: Tensor,
    secondary: Tensor,
    out_secondary: *mut u64,
) -> FireResult<u64> {
    let primary_h = insert_tensor(primary)?;
    if !out_secondary.is_null() {
        match insert_tensor(secondary) {
            Ok(sec_h) => {
                // SAFETY: Caller validated `out_secondary` is non-null, aligned, non-wrapping, and
                // writable for one `u64`.
                unsafe { write_out_scalar(out_secondary, sec_h) };
            }
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        }
    }
    Ok(primary_h)
}

fn decode_flex_score_mod(
    score_mod_code: i32,
    softcap: f64,
    window_size: i32,
    bias_id: u64,
    doc_ids_id: u64,
    slopes_id: u64,
) -> FireResult<FlexScoreMod> {
    match score_mod_code {
        0 => Ok(FlexScoreMod::Noop),
        1 => Ok(FlexScoreMod::Causal),
        2 => {
            if window_size <= 0 {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_flex_attention: SlidingWindow requires window_size >= 1, got {window_size}"
                )));
            }
            Ok(FlexScoreMod::SlidingWindow {
                window: window_size as usize,
            })
        }
        3 => Ok(FlexScoreMod::Alibi {
            slopes: get_opt_tensor(slopes_id)?,
        }),
        4 | 5 => {
            let cap = softcap as f32;
            if !softcap.is_finite() || !cap.is_finite() || cap <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_flex_attention: softcap must be finite and > 0, got {softcap}"
                )));
            }
            if score_mod_code == 4 {
                Ok(FlexScoreMod::Softcap { cap })
            } else {
                Ok(FlexScoreMod::SoftcapCausal { cap })
            }
        }
        6 => {
            if doc_ids_id == 0 {
                return Err(FireError::InvalidArgument(
                    "fire_w14_flex_attention: DocumentMask requires non-zero doc_ids_id".into(),
                ));
            }
            Ok(FlexScoreMod::DocumentMask {
                doc_ids: get_tensor(doc_ids_id)?,
            })
        }
        7 => {
            if bias_id == 0 {
                return Err(FireError::InvalidArgument(
                    "fire_w14_flex_attention: BiasTensor requires non-zero bias_id".into(),
                ));
            }
            Ok(FlexScoreMod::BiasTensor {
                bias: get_tensor(bias_id)?,
            })
        }
        _ => Err(FireError::InvalidArgument(format!(
            "fire_w14_flex_attention: unknown score_mod_code {score_mod_code} (expected 0..=7)"
        ))),
    }
}

fn shape_2d_dims(shape: &Shape, op: &str) -> FireResult<(usize, usize)> {
    match shape.dims() {
        [rows, cols] => Ok((*rows, *cols)),
        _ => Err(FireError::ShapeMismatch(format!(
            "{op}: expected 2D shape, got {shape}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. MemoryFormat & Storage Mutation (Group 35A)
// ---------------------------------------------------------------------------

/// Converts `tensor_id` to the requested `MemoryFormat` (`0=Contiguous, 1=Preserve,
/// 2=ChannelsLast, 3=ChannelsLast3d`), returning a new tensor handle (`0` on error).
#[no_mangle]
pub extern "C" fn fire_w14_tensor_to_memory_format(tensor_id: u64, format_code: i32) -> u64 {
    catch_handle(|| {
        let fmt = MemoryFormat::from_code(format_code)?;
        let out = get_tensor(tensor_id)?.to_memory_format(fmt)?;
        insert_tensor(out)
    })
}

/// Returns `1` if `tensor_id` is contiguous under `format_code`, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_w14_tensor_is_contiguous_format(tensor_id: u64, format_code: i32) -> i32 {
    catch_i32(|| {
        let fmt = MemoryFormat::from_code(format_code)?;
        Ok(i32::from(get_tensor(tensor_id)?.is_contiguous_format(fmt)))
    })
}

/// Returns a heap-allocated JSON string describing `tensor_id`'s backing untyped storage:
/// `{"nbytes", "device", "data_ptr", "is_pinned", "is_shared", "storage_offset", "element_size"}`
/// (must be freed with `fire_string_free`; returns null on error).
#[no_mangle]
pub extern "C" fn fire_w14_tensor_untyped_storage_info_json(tensor_id: u64) -> *mut c_char {
    catch_cstring(|| {
        let t = get_tensor(tensor_id)?;
        let info = t.untyped_storage_info();
        Ok(json!({
            "nbytes": info.nbytes,
            "device": info.device.to_string(),
            "data_ptr": info.data_ptr,
            "is_pinned": info.is_pinned,
            "is_shared": false,
            "storage_offset": t.storage_offset(),
            "element_size": t.dtype().byte_size(),
        })
        .to_string())
    })
}

/// Allocates a safely zeroed tensor with explicit shape `shape_ptr[0..ndim]` and strides
/// `stride_ptr[0..ndim]` (`torch.empty_strided`), returning a tensor handle (`0` on error).
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` and `stride_ptr` must each be aligned and readable for `ndim`
/// `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_empty_strided(
    shape_ptr: *const usize,
    stride_ptr: *const usize,
    ndim: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        // SAFETY: Caller guarantees `stride_ptr` is readable for `ndim` elements when `ndim > 0`.
        let strides = unsafe { read_slice(stride_ptr, ndim, "stride_ptr")? };
        insert_tensor(Tensor::empty_strided(shape, strides, dt, dev)?)
    })
}

/// Allocates a safely zeroed strided tensor inheriting `dtype` (when `dtype < 0`) and `device`
/// (when `device < 0`) from `tensor_id` (`torch.Tensor.new_empty_strided`).
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` and `stride_ptr` must each be aligned and readable for `ndim`
/// `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_new_empty_strided(
    tensor_id: u64,
    shape_ptr: *const usize,
    stride_ptr: *const usize,
    ndim: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let base = get_tensor(tensor_id)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        // SAFETY: Caller guarantees `stride_ptr` is readable for `ndim` elements when `ndim > 0`.
        let strides = unsafe { read_slice(stride_ptr, ndim, "stride_ptr")? };
        let dt_opt = if dtype < 0 {
            None
        } else {
            Some(decode_dtype(dtype)?)
        };
        let dev_opt = if device < 0 {
            None
        } else {
            Some(decode_device(device)?)
        };
        insert_tensor(base.new_empty_strided(shape, strides, dt_opt, dev_opt)?)
    })
}

/// Allocates a safely zeroed tensor of shape `shape_ptr[0..ndim]` whose physical storage order
/// follows permutation `layout_ptr[0..ndim]` (`torch.empty_permuted`).
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` and `layout_ptr` must each be aligned and readable for `ndim`
/// `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_empty_permuted(
    shape_ptr: *const usize,
    layout_ptr: *const usize,
    ndim: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        // SAFETY: Caller guarantees `layout_ptr` is readable for `ndim` elements when `ndim > 0`.
        let layout = unsafe { read_slice(layout_ptr, ndim, "layout_ptr")? };
        insert_tensor(Tensor::empty_permuted(shape, layout, dt, dev)?)
    })
}

/// Atomically mutates `tensor_id`'s view metadata in place (`torch.Tensor.as_strided_`) via
/// `handles::update_tensor`, returning `0` on success or `-1` on error.
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` and `stride_ptr` must each be aligned and readable for `ndim`
/// `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_tensor_as_strided_inplace(
    tensor_id: u64,
    shape_ptr: *const usize,
    stride_ptr: *const usize,
    ndim: usize,
    storage_offset: usize,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        // SAFETY: Caller guarantees `stride_ptr` is readable for `ndim` elements when `ndim > 0`.
        let strides = unsafe { read_slice(stride_ptr, ndim, "stride_ptr")? };
        update_tensor(tensor_id, |t| {
            t.as_strided_(shape, strides, Some(storage_offset))
        })
    })
}

/// Out-of-place strided scatter (`torch.as_strided_scatter`): clones `tensor_id` and scatters
/// `src_id` into view `(shape_ptr, stride_ptr, storage_offset)`.
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` and `stride_ptr` must each be aligned and readable for `ndim`
/// `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_tensor_as_strided_scatter(
    tensor_id: u64,
    src_id: u64,
    shape_ptr: *const usize,
    stride_ptr: *const usize,
    ndim: usize,
    storage_offset: usize,
) -> u64 {
    catch_handle(|| {
        let base = get_tensor(tensor_id)?;
        let src = get_tensor(src_id)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        // SAFETY: Caller guarantees `stride_ptr` is readable for `ndim` elements when `ndim > 0`.
        let strides = unsafe { read_slice(stride_ptr, ndim, "stride_ptr")? };
        insert_tensor(base.as_strided_scatter(&src, shape, strides, Some(storage_offset))?)
    })
}

/// Atomically resizes `tensor_id` in place to `shape_ptr[0..ndim]` (`torch.Tensor.resize_`) via
/// `handles::update_tensor`, returning `0` on success or `-1` on error.
///
/// # Safety
/// When `ndim > 0`, `shape_ptr` must be aligned and readable for `ndim` `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_tensor_resize_inplace(
    tensor_id: u64,
    shape_ptr: *const usize,
    ndim: usize,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        update_tensor(tensor_id, |t| t.resize_(shape, None))
    })
}

/// Atomically resizes `tensor_id` in place to match `other_id`'s shape (`torch.Tensor.resize_as_`)
/// via `handles::update_tensor`, returning `0` on success or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_w14_tensor_resize_as_inplace(tensor_id: u64, other_id: u64) -> i32 {
    catch_status(|| {
        let other = get_tensor(other_id)?;
        update_tensor(tensor_id, |t| t.resize_as_(&other, None))
    })
}

/// Atomically rebinds `tensor_id` in place to `source_id`'s storage at `(storage_offset, shape,
/// stride)` (`torch.Tensor.set_`) via `handles::update_tensor`. Passing a null `stride_ptr`
/// computes default contiguous strides for `shape`.
///
/// # Safety
/// - When `ndim > 0`, `shape_ptr` must be aligned and readable for `ndim` `usize` elements.
/// - `stride_ptr` must be null or (when `ndim > 0`) aligned and readable for `ndim` `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_tensor_set_storage_inplace(
    tensor_id: u64,
    source_id: u64,
    storage_offset: usize,
    shape_ptr: *const usize,
    stride_ptr: *const usize,
    ndim: usize,
) -> i32 {
    catch_status(|| {
        let source = get_tensor(source_id)?;
        // SAFETY: Caller guarantees `shape_ptr` is readable for `ndim` elements when `ndim > 0`.
        let shape = unsafe { read_slice(shape_ptr, ndim, "shape_ptr")? };
        let strides = if stride_ptr.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `stride_ptr` is readable for `ndim` elements when `ndim > 0`.
            Some(unsafe { read_slice(stride_ptr, ndim, "stride_ptr")? })
        };
        update_tensor(tensor_id, |t| {
            t.set_storage_(&source, storage_offset, shape, strides)
        })
    })
}

// ---------------------------------------------------------------------------
// 2. FlexAttention & BlockMask (Group 35B)
// ---------------------------------------------------------------------------

/// Builds a `FlexBlockMask` handle from a 4D `Bool` tensor `mask_id` (either a coarse block mask
/// `[B, H, ceil(seq_q / block_size_q), ceil(seq_kv / block_size_kv)]` or a dense element-level
/// mask `[B, H, seq_q, seq_kv]`). Returns `0` on error.
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_from_tensor(
    mask_id: u64,
    block_size_q: usize,
    block_size_kv: usize,
    seq_q: usize,
    seq_kv: usize,
) -> u64 {
    catch_handle(|| {
        let mask = get_tensor(mask_id)?;
        if block_size_q == 0 || block_size_kv == 0 {
            return Err(FireError::InvalidArgument(format!(
                "FlexBlockMask requires positive block_size, got ({block_size_q}, {block_size_kv})"
            )));
        }
        if mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "FlexBlockMask requires Bool mask, got {}",
                mask.dtype()
            )));
        }
        let dims = mask.dims();
        if dims.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask expects 4D [B, H, Q, KV] mask, got {}",
                mask.shape()
            )));
        }
        let exp_qb = seq_q.div_ceil(block_size_q);
        let exp_kvb = seq_kv.div_ceil(block_size_kv);
        let bm = if dims[2] == exp_qb && dims[3] == exp_kvb {
            FlexBlockMask::from_block_mask(mask, seq_q, seq_kv, (block_size_q, block_size_kv))?
        } else if dims[2] == seq_q && dims[3] == seq_kv {
            let (b, h) = (dims[0], dims[1]);
            let dev = mask.device();
            if dev == Device::Meta {
                create_block_mask(
                    |_, _, _, _| false,
                    b,
                    h,
                    seq_q,
                    seq_kv,
                    (block_size_q, block_size_kv),
                    Device::Meta,
                )?
            } else {
                let vals = mask.to_bool_vec()?;
                create_block_mask(
                    |bi, hi, qi, kj| vals[((bi * h + hi) * seq_q + qi) * seq_kv + kj],
                    b,
                    h,
                    seq_q,
                    seq_kv,
                    (block_size_q, block_size_kv),
                    dev,
                )?
            }
        } else {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask mask dims ({}, {}) match neither block dims ({exp_qb}, {exp_kvb}) nor dense dims ({seq_q}, {seq_kv})",
                dims[2], dims[3]
            )));
        };
        FLEX_BLOCK_MASKS.insert(bm)
    })
}

/// Creates a causal (`kv_idx <= q_idx`) `FlexBlockMask` handle on `device` (`0` on error).
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_causal(
    batch: usize,
    heads: usize,
    seq_q: usize,
    seq_kv: usize,
    block_size_q: usize,
    block_size_kv: usize,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let bm = create_block_mask(
            |_b, _h, q_idx, kv_idx| kv_idx <= q_idx,
            batch,
            heads,
            seq_q,
            seq_kv,
            (block_size_q, block_size_kv),
            dev,
        )?;
        FLEX_BLOCK_MASKS.insert(bm)
    })
}

/// Creates a causal sliding-window (`kv_idx <= q_idx && q_idx - kv_idx < window_size`)
/// `FlexBlockMask` handle on `device` (`0` on error).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_flex_block_mask_sliding_window(
    batch: usize,
    heads: usize,
    seq_q: usize,
    seq_kv: usize,
    window_size: usize,
    block_size_q: usize,
    block_size_kv: usize,
    device: i32,
) -> u64 {
    catch_handle(|| {
        if window_size == 0 {
            return Err(FireError::InvalidArgument(
                "fire_w14_flex_block_mask_sliding_window: window_size must be >= 1".into(),
            ));
        }
        let dev = decode_device(device)?;
        let bm = create_block_mask(
            |_b, _h, q_idx, kv_idx| kv_idx <= q_idx && (q_idx - kv_idx) < window_size,
            batch,
            heads,
            seq_q,
            seq_kv,
            (block_size_q, block_size_kv),
            dev,
        )?;
        FLEX_BLOCK_MASKS.insert(bm)
    })
}

/// Creates a document-packed `FlexBlockMask` handle from 1D `[T]` or 2D `[B, T]` `I32`/`I64`
/// `doc_ids_id` (optionally intersecting with causal `kv_idx <= q_idx` when `causal != 0`).
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_document(
    doc_ids_id: u64,
    causal: i32,
    block_size_q: usize,
    block_size_kv: usize,
) -> u64 {
    catch_handle(|| {
        let doc_t = get_tensor(doc_ids_id)?;
        let (b, seq) = match doc_t.dims() {
            [t] => (1usize, *t),
            [b, t] => (*b, *t),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "fire_w14_flex_block_mask_document expects 1D [T] or 2D [B, T] doc_ids, got {}",
                    doc_t.shape()
                )));
            }
        };
        if !matches!(doc_t.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "fire_w14_flex_block_mask_document requires I32 or I64 doc_ids, got {}",
                doc_t.dtype()
            )));
        }
        let dev = doc_t.device();
        let is_causal = causal != 0;
        let bm = if dev == Device::Meta {
            create_block_mask(
                |_, _, _, _| false,
                b,
                1,
                seq,
                seq,
                (block_size_q, block_size_kv),
                Device::Meta,
            )?
        } else {
            let ids: Vec<i64> = match doc_t.dtype() {
                DType::I32 => doc_t.to_i32_vec()?.into_iter().map(i64::from).collect(),
                DType::I64 => doc_t.to_i64_vec()?,
                other => {
                    return Err(FireError::DTypeMismatch(format!(
                        "doc_ids must be I32 or I64, got {other}"
                    )));
                }
            };
            create_block_mask(
                |bi, _hi, qi, kj| {
                    let same = ids[bi * seq + qi] == ids[bi * seq + kj];
                    if is_causal {
                        same && kj <= qi
                    } else {
                        same
                    }
                },
                b,
                1,
                seq,
                seq,
                (block_size_q, block_size_kv),
                dev,
            )?
        };
        FLEX_BLOCK_MASKS.insert(bm)
    })
}

/// Returns a heap-allocated JSON summary of `FlexBlockMask` metadata:
/// `{"shape", "block_mask_shape", "block_size", "block_size_q", "block_size_kv",
/// "active_blocks", "total_blocks", "sparsity"}` (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_info_json(bm_id: u64) -> *mut c_char {
    catch_cstring(|| {
        let bm = FLEX_BLOCK_MASKS.get_clone(bm_id)?;
        let shape = bm.shape();
        let (block_size_q, block_size_kv) = bm.block_size();
        let bm_tensor = bm.block_mask();
        let bm_dims = bm_tensor.dims();
        let total_blocks = bm_tensor.numel();
        let active_blocks = if total_blocks == 0 || bm_tensor.device() == Device::Meta {
            0usize
        } else {
            bm_tensor.to_bool_vec()?.iter().filter(|&&b| b).count()
        };
        let sparsity = bm.sparsity()?;
        Ok(json!({
            "shape": shape,
            "block_mask_shape": bm_dims,
            "block_size": [block_size_q, block_size_kv],
            "block_size_q": block_size_q,
            "block_size_kv": block_size_kv,
            "active_blocks": active_blocks,
            "total_blocks": total_blocks,
            "sparsity": sparsity,
        })
        .to_string())
    })
}

/// Materializes `FlexBlockMask` `bm_id` into a dense `Bool [B, H, Q_len, KV_len]` tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_to_tensor(bm_id: u64) -> u64 {
    catch_handle(|| {
        let bm = FLEX_BLOCK_MASKS.get_clone(bm_id)?;
        insert_tensor(bm.to_dense()?)
    })
}

/// Releases a `FlexBlockMask` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_flex_block_mask_free(bm_id: u64) -> i32 {
    catch_status(|| FLEX_BLOCK_MASKS.remove(bm_id))
}

/// Executes differentiable `FlexAttention` over 4D `[B, H, T, D]` tensors `(q_id, k_id, v_id)`.
///
/// - `score_mod_code`: `0=Noop, 1=Causal, 2=SlidingWindow, 3=Alibi, 4=Softcap, 5=SoftcapCausal,
///   6=DocumentMask, 7=BiasTensor`.
/// - Pass `0` for unused optional handles (`bias_id`, `block_mask_id`, `doc_ids_id`, `slopes_id`).
/// - When `return_lse != 0`, writes the LSE tensor handle to `*out_lse_id` (rolling back the
///   output tensor handle if inserting LSE fails).
///
/// # Safety
/// When `return_lse != 0`, `out_lse_id` must be non-null, aligned, and writable for one `u64`
/// (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_flex_attention(
    q_id: u64,
    k_id: u64,
    v_id: u64,
    score_mod_code: i32,
    has_scale: i32,
    scale: f64,
    softcap: f64,
    window_size: i32,
    enable_gqa: i32,
    bias_id: u64,
    block_mask_id: u64,
    doc_ids_id: u64,
    slopes_id: u64,
    return_lse: i32,
    out_lse_id: *mut u64,
) -> u64 {
    catch_handle(|| {
        let want_lse = return_lse != 0;
        if want_lse {
            validate_out_ptr(out_lse_id, 1, "out_lse_id")?;
        }
        let q = get_tensor(q_id)?;
        let k = get_tensor(k_id)?;
        let v = get_tensor(v_id)?;
        let score_mod = decode_flex_score_mod(
            score_mod_code,
            softcap,
            window_size,
            bias_id,
            doc_ids_id,
            slopes_id,
        )?;
        let scale_opt = if has_scale != 0 {
            let s = scale as f32;
            if !scale.is_finite() || !s.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "fire_w14_flex_attention: scale must be finite, got {scale}"
                )));
            }
            Some(s)
        } else {
            None
        };
        let bm_opt = if block_mask_id == 0 {
            None
        } else {
            Some(FLEX_BLOCK_MASKS.get_clone(block_mask_id)?)
        };

        if want_lse {
            let (out, lse) = flex_attention_with_lse(
                &q,
                &k,
                &v,
                Some(&score_mod),
                bm_opt.as_ref(),
                scale_opt,
                enable_gqa != 0,
            )?;
            // SAFETY: `out_lse_id` was validated non-null, aligned, and non-wrapping above;
            // caller guarantees writability for one `u64`.
            unsafe { store_primary_and_opt_secondary(out, lse, out_lse_id) }
        } else {
            let out = flex_attention(
                &q,
                &k,
                &v,
                Some(&score_mod),
                bm_opt.as_ref(),
                scale_opt,
                enable_gqa != 0,
            )?;
            insert_tensor(out)
        }
    })
}

// ---------------------------------------------------------------------------
// 3. SobolEngine (Group 35B)
// ---------------------------------------------------------------------------

fn with_sobol_engine<F, R>(eng_id: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut SobolEngine) -> FireResult<R>,
{
    let engine = SOBOL_ENGINES.get_clone(eng_id)?;
    let mut guard = engine.lock().map_err(|_| {
        FireError::BackendError(format!(
            "Poisoned FFI sobol_engine lock for handle {eng_id}"
        ))
    })?;
    f(&mut guard)
}

/// Creates a `SobolEngine` handle (`dimension` in `1..=1111`, optional Owen scrambling & seed).
#[no_mangle]
pub extern "C" fn fire_w14_sobol_new(
    dimension: usize,
    scramble: i32,
    has_seed: i32,
    seed: u64,
) -> u64 {
    catch_handle(|| {
        let seed_opt = (has_seed != 0).then_some(seed);
        let eng = SobolEngine::new(dimension, scramble != 0, seed_opt)?;
        SOBOL_ENGINES.insert(Arc::new(Mutex::new(eng)))
    })
}

/// Draws `n` quasi-random Sobol points of shape `[n, dimension]` in `dtype` on `device`.
#[no_mangle]
pub extern "C" fn fire_w14_sobol_draw(eng_id: u64, n: usize, dtype: i32, device: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let out = with_sobol_engine(eng_id, |eng| eng.draw(n, dt, dev))?;
        insert_tensor(out)
    })
}

/// Draws `2^m` Sobol points verifying the Sobol balance invariant (`num_generated + 2^m` is a power of 2).
#[no_mangle]
pub extern "C" fn fire_w14_sobol_draw_base2(eng_id: u64, m: u32, dtype: i32, device: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let m_usize = usize::try_from(m).map_err(|_| {
            FireError::InvalidArgument(format!(
                "fire_w14_sobol_draw_base2: exponent m={m} overflows usize"
            ))
        })?;
        let out = with_sobol_engine(eng_id, |eng| eng.draw_base2(m_usize, dt, dev))?;
        insert_tensor(out)
    })
}

/// Advances `SobolEngine` `eng_id` by `n` points without allocating an output tensor.
#[no_mangle]
pub extern "C" fn fire_w14_sobol_fast_forward(eng_id: u64, n: usize) -> i32 {
    catch_status(|| {
        with_sobol_engine(eng_id, |eng| {
            eng.fast_forward(n)?;
            Ok(())
        })
    })
}

/// Resets `SobolEngine` `eng_id` back to point 0 (preserving scrambling matrices & shift).
#[no_mangle]
pub extern "C" fn fire_w14_sobol_reset(eng_id: u64) -> i32 {
    catch_status(|| {
        with_sobol_engine(eng_id, |eng| {
            eng.reset();
            Ok(())
        })
    })
}

/// Returns the dimensionality of `SobolEngine` `eng_id`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_w14_sobol_dimension(eng_id: u64) -> i64 {
    catch_i64(|| {
        with_sobol_engine(eng_id, |eng| {
            i64::try_from(eng.dimension()).map_err(|_| {
                FireError::InvalidArgument("fire_w14_sobol_dimension overflows i64".into())
            })
        })
    })
}

/// Returns the number of Sobol points drawn/fast-forwarded by `eng_id`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_w14_sobol_num_generated(eng_id: u64) -> i64 {
    catch_i64(|| {
        with_sobol_engine(eng_id, |eng| {
            i64::try_from(eng.num_generated()).map_err(|_| {
                FireError::InvalidArgument("fire_w14_sobol_num_generated overflows i64".into())
            })
        })
    })
}

/// Releases a `SobolEngine` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sobol_free(eng_id: u64) -> i32 {
    catch_status(|| SOBOL_ENGINES.remove(eng_id))
}

// ---------------------------------------------------------------------------
// 4. ConvTBC, FractionalMaxPool2d/3d, RReLU, Threshold, Binomial, Poisson (Group 35B)
// ---------------------------------------------------------------------------

/// Computes differentiable 1D Time-Batch-Channel convolution (`torch.conv_tbc`).
#[no_mangle]
pub extern "C" fn fire_w14_conv_tbc(
    input_id: u64,
    weight_id: u64,
    bias_id: u64,
    pad: usize,
) -> u64 {
    catch_handle(|| {
        let inp = get_tensor(input_id)?;
        let wt = get_tensor(weight_id)?;
        let bias = get_tensor(bias_id)?;
        insert_tensor(conv_tbc(&inp, &wt, &bias, pad)?)
    })
}

/// Computes differentiable 2D fractional max pooling (`torch.nn.functional.fractional_max_pool2d`),
/// writing the `I64` argmax indices handle to `*out_indices_id` when `out_indices_id` is non-null.
/// Pass `0` for `random_samples_id` to sample uniformly from the default RNG.
///
/// # Safety
/// `out_indices_id` must be null or an aligned, writable pointer to one `u64` (may be uninitialized).
#[no_mangle]
pub unsafe extern "C" fn fire_w14_fractional_max_pool2d_with_indices(
    input_id: u64,
    kh: usize,
    kw: usize,
    oh: usize,
    ow: usize,
    random_samples_id: u64,
    out_indices_id: *mut u64,
) -> u64 {
    catch_handle(|| {
        if !out_indices_id.is_null() {
            validate_out_ptr(out_indices_id, 1, "out_indices_id")?;
        }
        let inp = get_tensor(input_id)?;
        let rs = get_opt_tensor(random_samples_id)?;
        let (out, idxs) =
            fractional_max_pool2d_with_indices(&inp, [kh, kw], [oh, ow], rs.as_ref(), None)?;
        // SAFETY: Non-null `out_indices_id` was validated non-null, aligned, and non-wrapping above;
        // caller guarantees writability for one `u64`.
        unsafe { store_primary_and_opt_secondary(out, idxs, out_indices_id) }
    })
}

/// Computes differentiable 3D fractional max pooling (`torch.nn.functional.fractional_max_pool3d`),
/// writing the `I64` argmax indices handle to `*out_indices_id` when `out_indices_id` is non-null.
/// Pass `0` for `random_samples_id` to sample uniformly from the default RNG.
///
/// # Safety
/// `out_indices_id` must be null or an aligned, writable pointer to one `u64` (may be uninitialized).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_fractional_max_pool3d_with_indices(
    input_id: u64,
    kd: usize,
    kh: usize,
    kw: usize,
    od: usize,
    oh: usize,
    ow: usize,
    random_samples_id: u64,
    out_indices_id: *mut u64,
) -> u64 {
    catch_handle(|| {
        if !out_indices_id.is_null() {
            validate_out_ptr(out_indices_id, 1, "out_indices_id")?;
        }
        let inp = get_tensor(input_id)?;
        let rs = get_opt_tensor(random_samples_id)?;
        let (out, idxs) = fractional_max_pool3d_with_indices(
            &inp,
            [kd, kh, kw],
            [od, oh, ow],
            rs.as_ref(),
            None,
        )?;
        // SAFETY: Non-null `out_indices_id` was validated non-null, aligned, and non-wrapping above;
        // caller guarantees writability for one `u64`.
        unsafe { store_primary_and_opt_secondary(out, idxs, out_indices_id) }
    })
}

/// Computes differentiable randomized leaky ReLU (`torch.nn.functional.rrelu`).
#[no_mangle]
pub extern "C" fn fire_w14_rrelu(
    input_id: u64,
    lower: f64,
    upper: f64,
    training: i32,
    has_seed: i32,
    seed: u64,
) -> u64 {
    catch_handle(|| {
        let inp = get_tensor(input_id)?;
        let out = with_opt_seeded_gen(has_seed, seed, |rng| {
            rrelu(&inp, lower, upper, training != 0, rng)
        })?;
        insert_tensor(out)
    })
}

/// Computes differentiable elementwise threshold (`torch.nn.functional.threshold`).
#[no_mangle]
pub extern "C" fn fire_w14_threshold(input_id: u64, threshold: f64, value: f64) -> u64 {
    catch_handle(|| {
        let inp = get_tensor(input_id)?;
        insert_tensor(tensor_threshold(&inp, threshold, value)?)
    })
}

/// Draws independent `Binomial(count, probs)` samples elementwise (`torch.binomial`).
#[no_mangle]
pub extern "C" fn fire_w14_binomial(count_id: u64, probs_id: u64, has_seed: i32, seed: u64) -> u64 {
    catch_handle(|| {
        let count = get_tensor(count_id)?;
        let probs = get_tensor(probs_id)?;
        let out = with_opt_seeded_gen(has_seed, seed, |rng| binomial(&count, &probs, rng))?;
        insert_tensor(out)
    })
}

/// Draws independent `Poisson(rates)` samples elementwise (`torch.poisson`).
#[no_mangle]
pub extern "C" fn fire_w14_poisson(rates_id: u64, has_seed: i32, seed: u64) -> u64 {
    catch_handle(|| {
        let rates = get_tensor(rates_id)?;
        let out = with_opt_seeded_gen(has_seed, seed, |rng| poisson(&rates, rng))?;
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// 5. Sparse BSR, BSC, SampledAddmm & 2:4 Semi-Structured (Group 36)
// ---------------------------------------------------------------------------

/// Converts a 2D dense tensor `dense_id` into a `SparseBsrTensor` handle with blocksize
/// `(block_r, block_c)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_from_dense(
    dense_id: u64,
    block_r: usize,
    block_c: usize,
) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_BSR.insert(SparseBsrTensor::from_dense(&dense, (block_r, block_c))?)
    })
}

/// Constructs a 2D `SparseBsrTensor` handle from `(crow_id, col_id, values_id, rows, cols)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_new(
    crow_id: u64,
    col_id: u64,
    values_id: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let crow = get_tensor(crow_id)?;
        let col = get_tensor(col_id)?;
        let vals = get_tensor(values_id)?;
        let shape = Shape::try_new(&[rows, cols])?;
        SPARSE_BSR.insert(SparseBsrTensor::new(crow, col, vals, shape)?)
    })
}

/// Materializes a `SparseBsrTensor` handle into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_to_dense(bsr_id: u64) -> u64 {
    catch_handle(|| {
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        insert_tensor(bsr.to_dense()?)
    })
}

/// Exports cloned tensor handles (`crow_indices`, `col_indices`, `values`) and shape/blocksize
/// metadata from `SparseBsrTensor` `bsr_id` into caller-provided output pointers (`0` on success,
/// `-1` on error). Never leaks handles on validation or insertion failure.
///
/// # Safety
/// All seven output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_sparse_bsr_parts(
    bsr_id: u64,
    out_crow: *mut u64,
    out_col: *mut u64,
    out_values: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
    out_br: *mut usize,
    out_bc: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_crow, 1, "out_crow")?;
        validate_out_ptr(out_col, 1, "out_col")?;
        validate_out_ptr(out_values, 1, "out_values")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        validate_out_ptr(out_br, 1, "out_br")?;
        validate_out_ptr(out_bc, 1, "out_bc")?;
        check_disjoint_ranges(&[
            ("out_crow", out_crow as usize, u64_sz),
            ("out_col", out_col as usize, u64_sz),
            ("out_values", out_values as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
            ("out_br", out_br as usize, usize_sz),
            ("out_bc", out_bc as usize, usize_sz),
        ])?;

        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let (rows, cols) = shape_2d_dims(bsr.shape(), "fire_w14_sparse_bsr_parts")?;
        let (br, bc) = bsr.blocksize();
        let (crow_h, col_h, vals_h) = insert_tensor_triple(
            bsr.crow_indices().clone(),
            bsr.col_indices().clone(),
            bsr.values().clone(),
        )?;

        // SAFETY: All seven output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_crow, crow_h);
            write_out_scalar(out_col, col_h);
            write_out_scalar(out_values, vals_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
            write_out_scalar(out_br, br);
            write_out_scalar(out_bc, bc);
        }
        Ok(())
    })
}

/// Computes differentiable BSR sparse-dense matrix multiplication `bsr @ dense`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_mm(bsr_id: u64, dense_id: u64) -> u64 {
    catch_handle(|| {
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsr_mm(&bsr, &dense)?)
    })
}

/// Computes differentiable BSR matrix multiply-add `beta * bias + alpha * (bsr @ dense)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_addmm(
    bias_id: u64,
    bsr_id: u64,
    dense_id: u64,
    beta: f64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let bias = get_tensor(bias_id)?;
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsr_addmm(&bias, &bsr, &dense, beta, alpha)?)
    })
}

/// Releases a `SparseBsrTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_free(bsr_id: u64) -> i32 {
    catch_status(|| SPARSE_BSR.remove(bsr_id))
}

/// Converts a 2D dense tensor `dense_id` into a `SparseBscTensor` handle with blocksize
/// `(block_r, block_c)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_from_dense(
    dense_id: u64,
    block_r: usize,
    block_c: usize,
) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_BSC.insert(SparseBscTensor::from_dense(&dense, (block_r, block_c))?)
    })
}

/// Constructs a 2D `SparseBscTensor` handle from `(ccol_id, row_id, values_id, rows, cols)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_new(
    ccol_id: u64,
    row_id: u64,
    values_id: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let ccol = get_tensor(ccol_id)?;
        let row = get_tensor(row_id)?;
        let vals = get_tensor(values_id)?;
        let shape = Shape::try_new(&[rows, cols])?;
        SPARSE_BSC.insert(SparseBscTensor::new(ccol, row, vals, shape)?)
    })
}

/// Materializes a `SparseBscTensor` handle into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_to_dense(bsc_id: u64) -> u64 {
    catch_handle(|| {
        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        insert_tensor(bsc.to_dense()?)
    })
}

/// Exports cloned tensor handles (`ccol_indices`, `row_indices`, `values`) and shape/blocksize
/// metadata from `SparseBscTensor` `bsc_id` into caller-provided output pointers (`0` on success,
/// `-1` on error). Never leaks handles on validation or insertion failure.
///
/// # Safety
/// All seven output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_sparse_bsc_parts(
    bsc_id: u64,
    out_ccol: *mut u64,
    out_row: *mut u64,
    out_values: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
    out_br: *mut usize,
    out_bc: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_ccol, 1, "out_ccol")?;
        validate_out_ptr(out_row, 1, "out_row")?;
        validate_out_ptr(out_values, 1, "out_values")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        validate_out_ptr(out_br, 1, "out_br")?;
        validate_out_ptr(out_bc, 1, "out_bc")?;
        check_disjoint_ranges(&[
            ("out_ccol", out_ccol as usize, u64_sz),
            ("out_row", out_row as usize, u64_sz),
            ("out_values", out_values as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
            ("out_br", out_br as usize, usize_sz),
            ("out_bc", out_bc as usize, usize_sz),
        ])?;

        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        let (rows, cols) = shape_2d_dims(bsc.shape(), "fire_w14_sparse_bsc_parts")?;
        let (br, bc) = bsc.blocksize();
        let (ccol_h, row_h, vals_h) = insert_tensor_triple(
            bsc.ccol_indices().clone(),
            bsc.row_indices().clone(),
            bsc.values().clone(),
        )?;

        // SAFETY: All seven output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_ccol, ccol_h);
            write_out_scalar(out_row, row_h);
            write_out_scalar(out_values, vals_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
            write_out_scalar(out_br, br);
            write_out_scalar(out_bc, bc);
        }
        Ok(())
    })
}

/// Computes differentiable BSC sparse-dense matrix multiplication `bsc @ dense`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_mm(bsc_id: u64, dense_id: u64) -> u64 {
    catch_handle(|| {
        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsc_mm(&bsc, &dense)?)
    })
}

/// Releases a `SparseBscTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_free(bsc_id: u64) -> i32 {
    catch_status(|| SPARSE_BSC.remove(bsc_id))
}

/// Computes differentiable CSR sampled dense-dense matrix multiply-add
/// (`torch.sparse.sampled_addmm`), returning a new `SparseCsrTensor` handle in `handles.rs`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_sampled_addmm(
    csr_id: u64,
    mat1_id: u64,
    mat2_id: u64,
    beta: f64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let csr = with_sparse_csr(csr_id, |s| Ok(s.clone()))?;
        let mat1 = get_tensor(mat1_id)?;
        let mat2 = get_tensor(mat2_id)?;
        let out = sampled_addmm(&csr, &mat1, &mat2, beta, alpha)?;
        insert_sparse_csr(out)
    })
}

/// Packs a 2D dense tensor `dense_id` (`K % 4 == 0`) into a `2:4` `SparseSemiStructuredTensor`
/// handle (pruning each 4-element group to top-2 magnitude entries when `prune_to_2_4 != 0`).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_from_dense(dense_id: u64, prune_to_2_4: i32) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_SEMI.insert(SparseSemiStructuredTensor::from_dense(
            &dense,
            prune_to_2_4 != 0,
        )?)
    })
}

/// Decompresses a `2:4` `SparseSemiStructuredTensor` handle back into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_to_dense(semi_id: u64) -> u64 {
    catch_handle(|| {
        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        insert_tensor(semi.to_dense()?)
    })
}

/// Exports cloned tensor handles (`compressed_values`, `metadata`) and logical shape `(rows, cols)`
/// from `SparseSemiStructuredTensor` `semi_id` (`0` on success, `-1` on error). Never leaks handles
/// on validation or insertion failure.
///
/// # Safety
/// All four output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_w14_sparse_semi_parts(
    semi_id: u64,
    out_comp: *mut u64,
    out_meta: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_comp, 1, "out_comp")?;
        validate_out_ptr(out_meta, 1, "out_meta")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        check_disjoint_ranges(&[
            ("out_comp", out_comp as usize, u64_sz),
            ("out_meta", out_meta as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
        ])?;

        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        let (rows, cols) = shape_2d_dims(semi.shape(), "fire_w14_sparse_semi_parts")?;
        let (comp_h, meta_h) =
            insert_tensor_pair(semi.compressed_values().clone(), semi.metadata().clone())?;

        // SAFETY: All four output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_comp, comp_h);
            write_out_scalar(out_meta, meta_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
        }
        Ok(())
    })
}

/// Computes differentiable `2:4` semi-structured sparse-dense matrix multiplication `semi @ rhs`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_mm(semi_id: u64, rhs_id: u64) -> u64 {
    catch_handle(|| {
        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        let rhs = get_tensor(rhs_id)?;
        insert_tensor(semi_structured_mm(&semi, &rhs)?)
    })
}

/// Computes differentiable `2:4` semi-structured linear projection `input @ weight^T + bias`
/// (`bias_id == 0` omits bias).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_linear(
    input_id: u64,
    semi_weight_id: u64,
    bias_id: u64,
) -> u64 {
    catch_handle(|| {
        let inp = get_tensor(input_id)?;
        let semi = SPARSE_SEMI.get_clone(semi_weight_id)?;
        let bias = get_opt_tensor(bias_id)?;
        insert_tensor(semi_structured_linear(&inp, &semi, bias.as_ref())?)
    })
}

/// Releases a `SparseSemiStructuredTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_free(semi_id: u64) -> i32 {
    catch_status(|| SPARSE_SEMI.remove(semi_id))
}

/// Computes fused `cross_entropy(15 * tanh(logits / 15), targets)` (`reduction`: `0=none, 1=mean, 2=sum`).
#[no_mangle]
pub extern "C" fn fire_softcap15_cross_entropy(
    logits: u64,
    targets: u64,
    ignore_index: i64,
    reduction: i32,
    label_smoothing: f32,
) -> u64 {
    catch_handle(|| {
        let tl = get_tensor(logits)?;
        let tt = get_tensor(targets)?;
        let red = match reduction {
            0 => ReductionMode::None,
            1 => ReductionMode::Mean,
            2 => ReductionMode::Sum,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown reduction mode code {reduction} (expected 0=none, 1=mean, 2=sum)"
                )));
            }
        };
        let opts = CrossEntropyOpts {
            ignore_index,
            reduction: red,
            label_smoothing,
        };
        insert_tensor(tl.softcap15_cross_entropy(&tt, opts)?)
    })
}

/// Runs embedding table lookup with fused output dtype cast (`out_dtype` code).
#[no_mangle]
pub extern "C" fn fire_embedding_cast(weight: u64, indices: u64, out_dtype: i32) -> u64 {
    catch_handle(|| {
        let w = get_tensor(weight)?;
        let idx = get_tensor(indices)?;
        let dt = decode_dtype(out_dtype)?;
        insert_tensor(w.embedding_cast(&idx, dt)?)
    })
}

/// Runs fused Q/K/V linear projections preserving FP32 master weights and weight gradients.
///
/// Writes the `K` and `V` output tensor handles into `*out_k` and `*out_v` and returns the `Q`
/// handle (`0` on error, rolling back all handles cleanly on partial failure).
///
/// # Safety
/// `out_k` and `out_v` must be non-null, disjoint, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_qkv_linear_fp32_grad(
    x: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    out_k: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        let sz = validate_out_ptr(out_k, 1, "out_k")?;
        validate_out_ptr(out_v, 1, "out_v")?;
        check_disjoint_ranges(&[("out_k", out_k as usize, sz), ("out_v", out_v as usize, sz)])?;
        let tx = get_tensor(x)?;
        let twq = get_tensor(wq)?;
        let twk = get_tensor(wk)?;
        let twv = get_tensor(wv)?;
        let (q, k, v) = tx.qkv_linear_fp32_grad(&twq, &twk, &twv)?;
        let (hq, hk, hv) = insert_tensor_triple(q, k, v)?;
        // SAFETY: `out_k` and `out_v` were validated non-null, aligned, non-wrapping, and disjoint
        // above; caller guarantees each is writable for one `u64`.
        unsafe {
            write_out_scalar(out_k, hk);
            write_out_scalar(out_v, hv);
        }
        Ok(hq)
    })
}

/// Applies fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale.
///
/// Writes the `K` output handle to `*out_k` and returns the `Q` handle (`0` on error).
///
/// # Safety
/// `out_k` must be non-null, aligned, and writable for one `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_qk_rope_rms_norm(
    q: u64,
    k: u64,
    cos: u64,
    sin: u64,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: i32,
    out_k: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_k, 1, "out_k")?;
        let tq = get_tensor(q)?;
        let tk = get_tensor(k)?;
        let tc = get_tensor(cos)?;
        let ts = get_tensor(sin)?;
        let (yq, yk) = tq.qk_rope_rms_norm(&tk, &tc, &ts, eps, scale_q, scale_k, conj != 0)?;
        let (hq, hk) = insert_tensor_pair(yq, yk)?;
        // SAFETY: `out_k` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees it is writable for one `u64`.
        unsafe { write_out_scalar(out_k, hk) };
        Ok(hq)
    })
}

/// Dynamically quantizes `x` into `fp8_dtype` (`F8E4M3Fn`/`F8E5M2`) with optional 2D transpose.
///
/// Writes the `[1] F32` inverse scale tensor handle to `*out_inv_scale` and returns the quantized
/// FP8 tensor handle (`0` on error).
///
/// # Safety
/// `out_inv_scale` must be non-null, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_fp8_quantize(
    x: u64,
    fp8_dtype: i32,
    transpose: i32,
    out_inv_scale: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_inv_scale, 1, "out_inv_scale")?;
        let tx = get_tensor(x)?;
        let dt = decode_dtype(fp8_dtype)?;
        let (q, inv_scale) = tx.fp8_quantize(dt, transpose != 0)?;
        let (hq, hs) = insert_tensor_pair(q, inv_scale)?;
        // SAFETY: `out_inv_scale` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees it is writable for one `u64`.
        unsafe { write_out_scalar(out_inv_scale, hs) };
        Ok(hq)
    })
}

/// Differentiable dynamic tensorwise FP8 linear projection `input @ weight^T + bias`.
///
/// Pass `bias == 0` for no bias and `out_dtype < 0` to inherit `x`'s dtype.
#[no_mangle]
pub extern "C" fn fire_fp8_linear(x: u64, weight: u64, bias: u64, out_dtype: i32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let dt_opt = if out_dtype < 0 {
            None
        } else {
            Some(decode_dtype(out_dtype)?)
        };
        insert_tensor(tx.fp8_linear(&tw, tb.as_ref(), dt_opt)?)
    })
}

/// Fused differentiable dynamic tensorwise FP8 Q/K/V linear projection.
///
/// Writes K and V tensor handles to `*out_k` and `*out_v` and returns the Q tensor handle (`0` on
/// error, rolling back all handles cleanly on partial failure).
///
/// # Safety
/// `out_k` and `out_v` must be non-null, disjoint, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_fp8_qkv_linear(
    x: u64,
    w_q: u64,
    w_k: u64,
    w_v: u64,
    out_k: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        let sz = validate_out_ptr(out_k, 1, "out_k")?;
        validate_out_ptr(out_v, 1, "out_v")?;
        check_disjoint_ranges(&[("out_k", out_k as usize, sz), ("out_v", out_v as usize, sz)])?;
        let tx = get_tensor(x)?;
        let twq = get_tensor(w_q)?;
        let twk = get_tensor(w_k)?;
        let twv = get_tensor(w_v)?;
        let (q, k, v) = tx.fp8_qkv_linear(&twq, &twk, &twv)?;
        let (hq, hk, hv) = insert_tensor_triple(q, k, v)?;
        // SAFETY: `out_k` and `out_v` were validated non-null, aligned, non-wrapping, and disjoint
        // above; caller guarantees each is writable for one `u64`.
        unsafe {
            write_out_scalar(out_k, hk);
            write_out_scalar(out_v, hv);
        }
        Ok(hq)
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::mem::MaybeUninit;
    use std::ptr;

    use fire_sparse::SparseCsrTensor;
    use serde_json::Value;

    use super::*;
    use crate::compile_api::fire_string_free;
    use crate::handles::remove_sparse_csr;
    use crate::tensor_api::fire_tensor_free;

    fn take_json(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null(), "expected non-null JSON C string");
        // SAFETY: `ptr` was returned by `catch_cstring` and remains valid until `fire_string_free`.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("valid utf8")
            .to_owned();
        // SAFETY: `ptr` was allocated by `CString::into_raw` inside `catch_cstring`.
        unsafe { fire_string_free(ptr) };
        serde_json::from_str(&s).expect("valid json")
    }

    #[test]
    fn test_memory_format_storage_info_and_inplace_mutators() {
        let vals: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
        let hx =
            insert_tensor(Tensor::from_f32(&vals, &[2, 3, 2, 2], Device::Cpu).unwrap()).unwrap();
        assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 0), 1);
        assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 2), 0);
        assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 99), -1);

        let hcl = fire_w14_tensor_to_memory_format(hx, 2);
        assert_ne!(hcl, 0);
        assert_eq!(fire_w14_tensor_is_contiguous_format(hcl, 2), 1);
        assert_eq!(fire_w14_tensor_is_contiguous_format(hcl, 0), 0);
        assert_eq!(
            get_tensor(hcl).unwrap().strides().as_slice(),
            &[12, 1, 6, 3]
        );

        let info = take_json(fire_w14_tensor_untyped_storage_info_json(hx));
        assert_eq!(info["nbytes"], 24 * 4);
        assert_eq!(info["device"], "cpu");
        assert_ne!(info["data_ptr"].as_u64().unwrap(), 0);
        assert_eq!(info["is_pinned"], false);
        assert_eq!(info["is_shared"], false);
        assert_eq!(info["storage_offset"], 0);
        assert_eq!(info["element_size"], 4);
        assert!(fire_w14_tensor_untyped_storage_info_json(0).is_null());

        // empty_strided, new_empty_strided, empty_permuted
        let sh = [2usize, 3];
        let st = [10usize, 2];
        // SAFETY: `sh` and `st` are valid readable 2-element slices.
        let hes = unsafe { fire_w14_empty_strided(sh.as_ptr(), st.as_ptr(), 2, 0, 0) };
        assert_ne!(hes, 0);
        assert_eq!(get_tensor(hes).unwrap().strides().as_slice(), &[10, 2]);
        // SAFETY: Null pointer with non-zero ndim is rejected cleanly.
        assert_eq!(
            unsafe { fire_w14_empty_strided(ptr::null(), st.as_ptr(), 2, 0, 0) },
            0
        );

        // SAFETY: `sh` and `st` are valid readable slices; negative dtype/device inherits.
        let hnes = unsafe { fire_w14_new_empty_strided(hx, sh.as_ptr(), st.as_ptr(), 2, -1, -1) };
        assert_ne!(hnes, 0);
        assert_eq!(get_tensor(hnes).unwrap().dtype(), DType::F32);
        assert_eq!(get_tensor(hnes).unwrap().device(), Device::Cpu);

        let sh4 = [2usize, 3, 2, 2];
        let perm = [0usize, 2, 3, 1];
        // SAFETY: `sh4` and `perm` are valid readable 4-element slices.
        let hep = unsafe { fire_w14_empty_permuted(sh4.as_ptr(), perm.as_ptr(), 4, 0, 0) };
        assert_ne!(hep, 0);
        assert_eq!(fire_w14_tensor_is_contiguous_format(hep, 2), 1);

        // as_strided_, as_strided_scatter, resize_, resize_as_, set_storage_
        let hvec = insert_tensor(
            Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6], Device::Cpu).unwrap(),
        )
        .unwrap();
        let s22 = [2usize, 2];
        let st21 = [2usize, 1];
        let hsrc = insert_tensor(
            Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu).unwrap(),
        )
        .unwrap();
        // SAFETY: `s22` and `st21` are valid 2-element slices.
        let hscat = unsafe {
            fire_w14_tensor_as_strided_scatter(hvec, hsrc, s22.as_ptr(), st21.as_ptr(), 2, 1)
        };
        assert_ne!(hscat, 0);
        assert_eq!(
            get_tensor(hscat).unwrap().to_f32_vec().unwrap(),
            vec![0.0, 10.0, 20.0, 30.0, 40.0, 5.0]
        );

        // SAFETY: `s22` and `st21` are valid 2-element slices.
        assert_eq!(
            unsafe { fire_w14_tensor_as_strided_inplace(hvec, s22.as_ptr(), st21.as_ptr(), 2, 1) },
            0
        );
        assert_eq!(get_tensor(hvec).unwrap().dims(), &[2, 2]);
        assert_eq!(get_tensor(hvec).unwrap().storage_offset(), 1);

        let hres =
            insert_tensor(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu).unwrap())
                .unwrap();
        let sh23 = [2usize, 3];
        // SAFETY: `sh23` is readable for 2 elements.
        assert_eq!(
            unsafe { fire_w14_tensor_resize_inplace(hres, sh23.as_ptr(), 2) },
            0
        );
        assert_eq!(get_tensor(hres).unwrap().dims(), &[2, 3]);
        assert_eq!(fire_w14_tensor_resize_as_inplace(hres, hsrc), 0);
        assert_eq!(get_tensor(hres).unwrap().dims(), &[2, 2]);

        let hdst = insert_tensor(Tensor::empty(&[0], DType::F32, Device::Cpu).unwrap()).unwrap();
        // SAFETY: `s22` is readable for 2 elements; null `stride_ptr` uses default contiguous strides.
        assert_eq!(
            unsafe {
                fire_w14_tensor_set_storage_inplace(hdst, hscat, 1, s22.as_ptr(), ptr::null(), 2)
            },
            0
        );
        assert_eq!(
            get_tensor(hdst).unwrap().to_f32_vec().unwrap(),
            vec![10.0, 20.0, 30.0, 40.0]
        );

        for h in [hx, hcl, hes, hnes, hep, hvec, hsrc, hscat, hres, hdst] {
            assert_eq!(fire_tensor_free(h), 0);
        }
    }

    #[test]
    fn test_flex_block_mask_flex_attention_and_sobol() {
        let bm_before = FLEX_BLOCK_MASKS.len();
        let sb_before = SOBOL_ENGINES.len();

        let bm_c = fire_w14_flex_block_mask_causal(1, 2, 4, 4, 2, 2, 0);
        assert_ne!(bm_c, 0);
        let info = take_json(fire_w14_flex_block_mask_info_json(bm_c));
        assert_eq!(info["shape"], json!([1, 2, 4, 4]));
        assert_eq!(info["block_size_q"], 2);
        assert_eq!(info["block_size_kv"], 2);
        assert_eq!(info["total_blocks"], 8);
        assert_eq!(info["active_blocks"], 6);

        let hd = fire_w14_flex_block_mask_to_tensor(bm_c);
        assert_ne!(hd, 0);
        // Roundtrip dense bool tensor through `from_tensor`.
        let bm_rt = fire_w14_flex_block_mask_from_tensor(hd, 2, 2, 4, 4);
        assert_ne!(bm_rt, 0);

        let bm_sw = fire_w14_flex_block_mask_sliding_window(1, 1, 4, 4, 2, 2, 2, 0);
        assert_ne!(bm_sw, 0);
        assert_eq!(
            fire_w14_flex_block_mask_sliding_window(1, 1, 4, 4, 0, 2, 2, 0),
            0
        );

        let hdoc =
            insert_tensor(Tensor::from_i64(&[0, 0, 1, 1], &[1, 4], Device::Cpu).unwrap()).unwrap();
        let bm_doc = fire_w14_flex_block_mask_document(hdoc, 1, 2, 2);
        assert_ne!(bm_doc, 0);
        let hdoc_i32 =
            insert_tensor(Tensor::from_i32(&[0, 0, 1, 1], &[4], Device::Cpu).unwrap()).unwrap();
        let bm_doc_i32 = fire_w14_flex_block_mask_document(hdoc_i32, 0, 2, 2);
        assert_ne!(bm_doc_i32, 0);
        let hdoc_bad =
            insert_tensor(Tensor::from_f32(&[0.0, 0.0, 1.0, 1.0], &[4], Device::Cpu).unwrap())
                .unwrap();
        assert_eq!(fire_w14_flex_block_mask_document(hdoc_bad, 0, 2, 2), 0);
        assert_eq!(fire_tensor_free(hdoc_i32), 0);
        assert_eq!(fire_tensor_free(hdoc_bad), 0);
        assert_eq!(fire_w14_flex_block_mask_free(bm_doc_i32), 0);

        // FlexAttention forward with LSE + null LSE pointer rejection.
        let qkv_vals: Vec<f32> = (0..32)
            .map(|i| ((i as f32) * 0.125) - std::f32::consts::FRAC_1_SQRT_2)
            .collect();
        let hq = insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap())
            .unwrap();
        let hk = insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap())
            .unwrap();
        let hv = insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap())
            .unwrap();

        // SAFETY: Null `out_lse_id` when `return_lse == 1` is validated and rejected cleanly.
        assert_eq!(
            unsafe {
                fire_w14_flex_attention(
                    hq,
                    hk,
                    hv,
                    1,
                    0,
                    0.0,
                    0.0,
                    0,
                    0,
                    0,
                    bm_c,
                    0,
                    0,
                    1,
                    ptr::null_mut(),
                )
            },
            0
        );

        let mut lse_slot = MaybeUninit::<u64>::uninit();
        // SAFETY: `lse_slot` is an aligned writable `MaybeUninit<u64>`.
        let hout = unsafe {
            fire_w14_flex_attention(
                hq,
                hk,
                hv,
                1,
                0,
                0.0,
                0.0,
                0,
                0,
                0,
                bm_c,
                0,
                0,
                1,
                lse_slot.as_mut_ptr(),
            )
        };
        assert_ne!(hout, 0);
        // SAFETY: `fire_w14_flex_attention` wrote `lse_slot` on success.
        let hlse = unsafe { lse_slot.assume_init() };
        assert_ne!(hlse, 0);
        assert_eq!(get_tensor(hout).unwrap().dims(), &[1, 2, 4, 4]);
        assert_eq!(get_tensor(hlse).unwrap().dims(), &[1, 2, 4]);

        for h in [hd, hdoc, hq, hk, hv, hout, hlse] {
            assert_eq!(fire_tensor_free(h), 0);
        }
        for bm in [bm_c, bm_rt, bm_sw, bm_doc] {
            assert_eq!(fire_w14_flex_block_mask_free(bm), 0);
        }
        assert_eq!(FLEX_BLOCK_MASKS.len(), bm_before);

        // SobolEngine lifecycle
        let eng = fire_w14_sobol_new(4, 1, 1, 42);
        assert_ne!(eng, 0);
        assert_eq!(fire_w14_sobol_dimension(eng), 4);
        assert_eq!(fire_w14_sobol_num_generated(eng), 0);
        let hs1 = fire_w14_sobol_draw_base2(eng, 2, 0, 0);
        assert_ne!(hs1, 0);
        assert_eq!(get_tensor(hs1).unwrap().dims(), &[4, 4]);
        assert_eq!(fire_w14_sobol_num_generated(eng), 4);
        assert_eq!(fire_w14_sobol_fast_forward(eng, 4), 0);
        assert_eq!(fire_w14_sobol_num_generated(eng), 8);
        let hs2 = fire_w14_sobol_draw(eng, 3, 8, 0);
        assert_ne!(hs2, 0);
        assert_eq!(get_tensor(hs2).unwrap().dtype(), DType::F64);
        assert_eq!(fire_w14_sobol_reset(eng), 0);
        assert_eq!(fire_w14_sobol_num_generated(eng), 0);
        assert_eq!(fire_tensor_free(hs1), 0);
        assert_eq!(fire_tensor_free(hs2), 0);
        assert_eq!(fire_w14_sobol_free(eng), 0);
        assert_eq!(fire_w14_sobol_dimension(eng), -1);

        // Concurrent draws on independent per-engine Arc<Mutex<SobolEngine>> handles.
        let eng_a = fire_w14_sobol_new(3, 1, 1, 101);
        let eng_b = fire_w14_sobol_new(5, 0, 0, 0);
        assert_ne!(eng_a, 0);
        assert_ne!(eng_b, 0);
        let ta = std::thread::spawn(move || {
            let h = fire_w14_sobol_draw_base2(eng_a, 3, 0, 0);
            assert_ne!(h, 0);
            assert_eq!(fire_w14_sobol_num_generated(eng_a), 8);
            assert_eq!(fire_tensor_free(h), 0);
        });
        let tb = std::thread::spawn(move || {
            let h = fire_w14_sobol_draw(eng_b, 6, 8, 0);
            assert_ne!(h, 0);
            assert_eq!(fire_w14_sobol_num_generated(eng_b), 6);
            assert_eq!(fire_tensor_free(h), 0);
        });
        ta.join().unwrap();
        tb.join().unwrap();
        assert_eq!(fire_w14_sobol_free(eng_a), 0);
        assert_eq!(fire_w14_sobol_free(eng_b), 0);
        assert_eq!(SOBOL_ENGINES.len(), sb_before);
    }

    #[test]
    fn test_conv_tbc_fmp_activations_samplers_and_sparse_ops() {
        let bsr_before = SPARSE_BSR.len();
        let bsc_before = SPARSE_BSC.len();
        let semi_before = SPARSE_SEMI.len();

        // ConvTBC: input [T=4, B=2, Cin=3], weight [K=3, Cin=3, Cout=2], bias [2], pad=1 -> [4, 2, 2]
        let hin =
            insert_tensor(Tensor::ones(&[4, 2, 3], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hwt =
            insert_tensor(Tensor::ones(&[3, 3, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hbi = insert_tensor(Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hconv = fire_w14_conv_tbc(hin, hwt, hbi, 1);
        assert_ne!(hconv, 0);
        assert_eq!(get_tensor(hconv).unwrap().dims(), &[4, 2, 2]);

        // FractionalMaxPool2d & 3d with indices
        let h2d = insert_tensor(
            Tensor::from_f32(
                &(0..16).map(|v| v as f32).collect::<Vec<_>>(),
                &[1, 1, 4, 4],
                Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
        let mut idx2 = MaybeUninit::<u64>::uninit();
        // SAFETY: `idx2` is aligned and writable for one `u64`.
        let hp2 = unsafe {
            fire_w14_fractional_max_pool2d_with_indices(h2d, 2, 2, 2, 2, 0, idx2.as_mut_ptr())
        };
        assert_ne!(hp2, 0);
        // SAFETY: Written on success.
        let hi2 = unsafe { idx2.assume_init() };
        assert_eq!(get_tensor(hp2).unwrap().dims(), &[1, 1, 2, 2]);
        assert_eq!(get_tensor(hi2).unwrap().dtype(), DType::I64);

        let h3d = insert_tensor(
            Tensor::from_f32(
                &(0..64).map(|v| v as f32).collect::<Vec<_>>(),
                &[1, 1, 4, 4, 4],
                Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
        let mut idx3 = MaybeUninit::<u64>::uninit();
        // SAFETY: `idx3` is aligned and writable for one `u64`.
        let hp3 = unsafe {
            fire_w14_fractional_max_pool3d_with_indices(h3d, 2, 2, 2, 2, 2, 2, 0, idx3.as_mut_ptr())
        };
        assert_ne!(hp3, 0);
        // SAFETY: Written on success.
        let hi3 = unsafe { idx3.assume_init() };
        assert_eq!(get_tensor(hp3).unwrap().dims(), &[1, 1, 2, 2, 2]);

        // RReLU, Threshold, Binomial, Poisson
        let hact_in =
            insert_tensor(Tensor::from_f32(&[-2.0, 0.5, 2.0], &[3], Device::Cpu).unwrap()).unwrap();
        let hrr = fire_w14_rrelu(hact_in, 0.125, 0.375, 0, 1, 7);
        assert_ne!(hrr, 0);
        assert_eq!(
            get_tensor(hrr).unwrap().to_f32_vec().unwrap(),
            vec![-0.5, 0.5, 2.0]
        );
        let hth = fire_w14_threshold(hact_in, 1.0, -1.0);
        assert_ne!(hth, 0);
        assert_eq!(
            get_tensor(hth).unwrap().to_f32_vec().unwrap(),
            vec![-1.0, -1.0, 2.0]
        );

        let hcnt =
            insert_tensor(Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu).unwrap()).unwrap();
        let hprb =
            insert_tensor(Tensor::from_f32(&[0.5, 0.25], &[2], Device::Cpu).unwrap()).unwrap();
        let hbin = fire_w14_binomial(hcnt, hprb, 1, 99);
        assert_ne!(hbin, 0);
        let hpoi = fire_w14_poisson(hcnt, 1, 99);
        assert_ne!(hpoi, 0);

        for h in [
            hin, hwt, hbi, hconv, h2d, hp2, hi2, h3d, hp3, hi3, hact_in, hrr, hth, hcnt, hprb,
            hbin, hpoi,
        ] {
            assert_eq!(fire_tensor_free(h), 0);
        }

        // Sparse BSR & BSC roundtrip, parts, mm, addmm, and overlapping pointer rejection
        let dense_data = [
            1.0f32, 2.0, 0.0, 0.0, //
            3.0, 4.0, 0.0, 0.0, //
            0.0, 0.0, 5.0, 6.0, //
            0.0, 0.0, 7.0, 8.0,
        ];
        let hdense =
            insert_tensor(Tensor::from_f32(&dense_data, &[4, 4], Device::Cpu).unwrap()).unwrap();
        let hrhs = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hbias = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();

        let bsr = fire_w14_sparse_bsr_from_dense(hdense, 2, 2);
        assert_ne!(bsr, 0);
        let hrt_bsr = fire_w14_sparse_bsr_to_dense(bsr);
        assert_eq!(
            get_tensor(hrt_bsr).unwrap().to_f32_vec().unwrap(),
            dense_data
        );

        let (mut crow, mut col, mut vals) = (
            MaybeUninit::<u64>::uninit(),
            MaybeUninit::<u64>::uninit(),
            MaybeUninit::<u64>::uninit(),
        );
        let (mut rows, mut cols, mut br, mut bc) = (
            MaybeUninit::<usize>::uninit(),
            MaybeUninit::<usize>::uninit(),
            MaybeUninit::<usize>::uninit(),
            MaybeUninit::<usize>::uninit(),
        );
        // SAFETY: Passing duplicate pointer `crow` twice must be rejected cleanly with zero leaks.
        assert_eq!(
            unsafe {
                fire_w14_sparse_bsr_parts(
                    bsr,
                    crow.as_mut_ptr(),
                    crow.as_mut_ptr(),
                    vals.as_mut_ptr(),
                    rows.as_mut_ptr(),
                    cols.as_mut_ptr(),
                    br.as_mut_ptr(),
                    bc.as_mut_ptr(),
                )
            },
            -1
        );
        // SAFETY: All 7 pointers are distinct, aligned, and writable.
        assert_eq!(
            unsafe {
                fire_w14_sparse_bsr_parts(
                    bsr,
                    crow.as_mut_ptr(),
                    col.as_mut_ptr(),
                    vals.as_mut_ptr(),
                    rows.as_mut_ptr(),
                    cols.as_mut_ptr(),
                    br.as_mut_ptr(),
                    bc.as_mut_ptr(),
                )
            },
            0
        );
        // SAFETY: All 7 slots were initialized by `fire_w14_sparse_bsr_parts`.
        let (hcrow, hcol, hvals) = unsafe {
            assert_eq!((rows.assume_init(), cols.assume_init()), (4, 4));
            assert_eq!((br.assume_init(), bc.assume_init()), (2, 2));
            (crow.assume_init(), col.assume_init(), vals.assume_init())
        };
        let bsr2 = fire_w14_sparse_bsr_new(hcrow, hcol, hvals, 4, 4);
        assert_ne!(bsr2, 0);
        let hmm_bsr = fire_w14_sparse_bsr_mm(bsr2, hrhs);
        let haddmm_bsr = fire_w14_sparse_bsr_addmm(hbias, bsr2, hrhs, 1.0, 2.0);
        assert_eq!(
            get_tensor(hmm_bsr).unwrap().to_f32_vec().unwrap(),
            vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
        );
        assert_eq!(
            get_tensor(haddmm_bsr).unwrap().to_f32_vec().unwrap(),
            vec![7.0, 7.0, 15.0, 15.0, 23.0, 23.0, 31.0, 31.0]
        );

        let bsc = fire_w14_sparse_bsc_from_dense(hdense, 2, 2);
        assert_ne!(bsc, 0);
        let hrt_bsc = fire_w14_sparse_bsc_to_dense(bsc);
        assert_eq!(
            get_tensor(hrt_bsc).unwrap().to_f32_vec().unwrap(),
            dense_data
        );
        // SAFETY: All 7 pointers are distinct, aligned, and writable.
        assert_eq!(
            unsafe {
                fire_w14_sparse_bsc_parts(
                    bsc,
                    crow.as_mut_ptr(),
                    col.as_mut_ptr(),
                    vals.as_mut_ptr(),
                    rows.as_mut_ptr(),
                    cols.as_mut_ptr(),
                    br.as_mut_ptr(),
                    bc.as_mut_ptr(),
                )
            },
            0
        );
        // SAFETY: All 7 slots were initialized by `fire_w14_sparse_bsc_parts`.
        let (hccol, hrow, hbvals) =
            unsafe { (crow.assume_init(), col.assume_init(), vals.assume_init()) };
        let bsc2 = fire_w14_sparse_bsc_new(hccol, hrow, hbvals, 4, 4);
        assert_ne!(bsc2, 0);
        let hmm_bsc = fire_w14_sparse_bsc_mm(bsc2, hrhs);
        assert_eq!(
            get_tensor(hmm_bsc).unwrap().to_f32_vec().unwrap(),
            vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
        );

        // CSR sampled_addmm
        let csr_in = SparseCsrTensor::from_dense(&get_tensor(hdense).unwrap()).unwrap();
        let hcsr = insert_sparse_csr(csr_in).unwrap();
        let hm1 = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hm2 = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hcsr_out = fire_w14_sparse_sampled_addmm(hcsr, hm1, hm2, 1.0, 0.5);
        assert_ne!(hcsr_out, 0);
        let csr_dense = with_sparse_csr(hcsr_out, SparseCsrTensor::to_dense).unwrap();
        assert_eq!(csr_dense.dims(), &[4, 4]);
        assert_eq!(remove_sparse_csr(hcsr).unwrap(), ());
        assert_eq!(remove_sparse_csr(hcsr_out).unwrap(), ());

        // 2:4 Semi-Structured sparse
        let semi = fire_w14_sparse_semi_from_dense(hdense, 0);
        assert_ne!(semi, 0);
        let hrt_semi = fire_w14_sparse_semi_to_dense(semi);
        assert_eq!(
            get_tensor(hrt_semi).unwrap().to_f32_vec().unwrap(),
            dense_data
        );
        // SAFETY: All 4 pointers are distinct, aligned, and writable.
        assert_eq!(
            unsafe {
                fire_w14_sparse_semi_parts(
                    semi,
                    crow.as_mut_ptr(),
                    col.as_mut_ptr(),
                    rows.as_mut_ptr(),
                    cols.as_mut_ptr(),
                )
            },
            0
        );
        // SAFETY: All 4 slots were initialized by `fire_w14_sparse_semi_parts`.
        let (hcomp, hmeta) = unsafe {
            assert_eq!((rows.assume_init(), cols.assume_init()), (4, 4));
            (crow.assume_init(), col.assume_init())
        };
        assert_eq!(get_tensor(hcomp).unwrap().dims(), &[4, 2]);
        assert_eq!(get_tensor(hmeta).unwrap().dims(), &[4, 1]);

        let hmm_semi = fire_w14_sparse_semi_mm(semi, hrhs);
        assert_eq!(
            get_tensor(hmm_semi).unwrap().to_f32_vec().unwrap(),
            vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
        );
        let hlin_in =
            insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hlin_b = insert_tensor(Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let hlin_out = fire_w14_sparse_semi_linear(hlin_in, semi, hlin_b);
        assert_ne!(hlin_out, 0);
        assert_eq!(
            get_tensor(hlin_out).unwrap().to_f32_vec().unwrap(),
            vec![4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0]
        );

        for h in [
            hdense, hrhs, hbias, hrt_bsr, hcrow, hcol, hvals, hmm_bsr, haddmm_bsr, hrt_bsc, hccol,
            hrow, hbvals, hmm_bsc, hm1, hm2, hrt_semi, hcomp, hmeta, hmm_semi, hlin_in, hlin_b,
            hlin_out,
        ] {
            assert_eq!(fire_tensor_free(h), 0);
        }
        assert_eq!(fire_w14_sparse_bsr_free(bsr), 0);
        assert_eq!(fire_w14_sparse_bsr_free(bsr2), 0);
        assert_eq!(fire_w14_sparse_bsc_free(bsc), 0);
        assert_eq!(fire_w14_sparse_bsc_free(bsc2), 0);
        assert_eq!(fire_w14_sparse_semi_free(semi), 0);
        assert_eq!(SPARSE_BSR.len(), bsr_before);
        assert_eq!(SPARSE_BSC.len(), bsc_before);
        assert_eq!(SPARSE_SEMI.len(), semi_before);
    }

    #[test]
    fn test_fused_v2_and_fp8_quantize_ffi() {
        let logits = [1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0, 0.0, -0.5];
        let h_logits =
            insert_tensor(Tensor::from_f32(&logits, &[2, 4], Device::Cpu).unwrap()).unwrap();
        let h_targets =
            insert_tensor(Tensor::from_i64(&[3, 1], &[2], Device::Cpu).unwrap()).unwrap();
        let h_ce_mean = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 1, 0.0);
        assert_ne!(h_ce_mean, 0);
        assert!(get_tensor(h_ce_mean).unwrap().dims().is_empty());
        assert!(get_tensor(h_ce_mean).unwrap().to_f32_vec().unwrap()[0].is_finite());

        let h_ce_none = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 0, 0.1);
        assert_ne!(h_ce_none, 0);
        assert_eq!(get_tensor(h_ce_none).unwrap().dims(), &[2]);

        let h_ce_sum = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 2, 0.0);
        assert_ne!(h_ce_sum, 0);
        assert!(get_tensor(h_ce_sum).unwrap().dims().is_empty());
        assert_eq!(
            fire_softcap15_cross_entropy(h_logits, h_targets, -100, 3, 0.0),
            0
        );
        assert_eq!(
            fire_softcap15_cross_entropy(h_logits, h_targets, -100, -1, 0.0),
            0
        );

        let emb_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let h_ew =
            insert_tensor(Tensor::from_f32(&emb_vals, &[4, 3], Device::Cpu).unwrap()).unwrap();
        let h_idx = insert_tensor(Tensor::from_i64(&[0, 2], &[2], Device::Cpu).unwrap()).unwrap();
        let h_emb_f16 = fire_embedding_cast(h_ew, h_idx, 1);
        assert_ne!(h_emb_f16, 0);
        assert_eq!(get_tensor(h_emb_f16).unwrap().dims(), &[2, 3]);
        assert_eq!(get_tensor(h_emb_f16).unwrap().dtype(), DType::F16);
        let h_emb_bf16 = fire_embedding_cast(h_ew, h_idx, 2);
        assert_ne!(h_emb_bf16, 0);
        assert_eq!(get_tensor(h_emb_bf16).unwrap().dtype(), DType::BF16);
        assert_eq!(fire_embedding_cast(h_ew, h_idx, 99), 0);
        assert_eq!(fire_embedding_cast(h_ew, h_idx, 3), 0);

        let h_x = insert_tensor(
            Tensor::ones(&[2, 4], DType::F32, Device::Cpu)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap(),
        )
        .unwrap();
        let h_wq = insert_tensor(Tensor::ones(&[4, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let h_wk = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let h_wv = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
        let mut out_k = MaybeUninit::<u64>::uninit();
        let mut out_v = MaybeUninit::<u64>::uninit();
        let (pk, pv) = (out_k.as_mut_ptr(), out_v.as_mut_ptr());
        // SAFETY: Null/aliased pointers are rejected before dereferencing; CPU tensors fail cleanly.
        unsafe {
            assert_eq!(
                fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, ptr::null_mut(), pv),
                0
            );
            assert_eq!(
                fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, ptr::null_mut()),
                0
            );
            assert_eq!(fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, pk), 0);
            assert_eq!(fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, pv), 0);
        }

        let q_vals: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let k_vals: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.5).collect();
        let h_q =
            insert_tensor(Tensor::from_f32(&q_vals, &[1, 2, 2, 4], Device::Cpu).unwrap()).unwrap();
        let h_k =
            insert_tensor(Tensor::from_f32(&k_vals, &[1, 2, 1, 4], Device::Cpu).unwrap()).unwrap();
        let h_cos =
            insert_tensor(Tensor::ones(&[1, 2, 1, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
        let h_sin =
            insert_tensor(Tensor::zeros(&[1, 2, 1, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
        // SAFETY: Null `out_k` is validated and rejected cleanly.
        assert_eq!(
            unsafe {
                fire_qk_rope_rms_norm(h_q, h_k, h_cos, h_sin, 1e-6, 1.2, 0.8, 1, ptr::null_mut())
            },
            0
        );
        let mut qk_k = MaybeUninit::<u64>::uninit();
        // SAFETY: `qk_k` is aligned and writable for one `u64`.
        let h_yq = unsafe {
            fire_qk_rope_rms_norm(h_q, h_k, h_cos, h_sin, 1e-6, 1.2, 0.8, 1, qk_k.as_mut_ptr())
        };
        assert_ne!(h_yq, 0);
        // SAFETY: `fire_qk_rope_rms_norm` initialized `qk_k` on success.
        let h_yk = unsafe { qk_k.assume_init() };
        assert_ne!(h_yk, 0);
        assert_eq!(get_tensor(h_yq).unwrap().dims(), &[1, 2, 2, 4]);
        assert_eq!(get_tensor(h_yk).unwrap().dims(), &[1, 2, 1, 4]);

        let fp8_in = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5, 0.25, -0.75];
        let h_fp8_in =
            insert_tensor(Tensor::from_f32(&fp8_in, &[2, 4], Device::Cpu).unwrap()).unwrap();
        let mut inv_slot = MaybeUninit::<u64>::uninit();
        let ps = inv_slot.as_mut_ptr();
        // SAFETY: Null pointer and invalid dtype codes are rejected cleanly.
        unsafe {
            assert_eq!(fire_fp8_quantize(h_fp8_in, 9, 0, ptr::null_mut()), 0);
            assert_eq!(fire_fp8_quantize(h_fp8_in, 99, 0, ps), 0);
            assert_eq!(fire_fp8_quantize(h_fp8_in, 0, 0, ps), 0);
        }
        // SAFETY: `ps` is aligned and writable for one `u64`.
        let h_q8 = unsafe { fire_fp8_quantize(h_fp8_in, 9, 0, ps) };
        assert_ne!(h_q8, 0);
        // SAFETY: `fire_fp8_quantize` initialized `inv_slot` on success.
        let h_s8 = unsafe { inv_slot.assume_init() };
        assert_ne!(h_s8, 0);
        assert_eq!(get_tensor(h_q8).unwrap().dims(), &[2, 4]);
        assert_eq!(get_tensor(h_q8).unwrap().dtype(), DType::F8E4M3Fn);
        assert_eq!(get_tensor(h_s8).unwrap().dims(), &[1]);
        assert_eq!(get_tensor(h_s8).unwrap().dtype(), DType::F32);

        // SAFETY: `ps` is aligned and writable for one `u64`.
        let h_q8_t = unsafe { fire_fp8_quantize(h_fp8_in, 10, 1, ps) };
        assert_ne!(h_q8_t, 0);
        // SAFETY: `fire_fp8_quantize` initialized `inv_slot` on success.
        let h_s8_t = unsafe { inv_slot.assume_init() };
        assert_ne!(h_s8_t, 0);
        assert_eq!(get_tensor(h_q8_t).unwrap().dims(), &[4, 2]);
        assert_eq!(get_tensor(h_q8_t).unwrap().dtype(), DType::F8E5M2);

        for h in [
            h_logits, h_targets, h_ce_mean, h_ce_none, h_ce_sum, h_ew, h_idx, h_emb_f16,
            h_emb_bf16, h_x, h_wq, h_wk, h_wv, h_q, h_k, h_cos, h_sin, h_yq, h_yk, h_fp8_in, h_q8,
            h_s8, h_q8_t, h_s8_t,
        ] {
            assert_eq!(fire_tensor_free(h), 0);
        }
    }

    #[test]
    fn test_fp8_linear_and_qkv_ffi() {
        let sin_handle = |dims: &[usize], seed: f64, scale: f64| {
            let t = Tensor::deterministic_sin(dims, seed, scale, Device::Cpu).unwrap();
            insert_tensor(t).unwrap()
        };

        let h_x_f32 = sin_handle(&[2, 4], 11.0, 0.5);
        let x_f16 = Tensor::deterministic_sin(&[2, 3, 4], 12.0, 0.5, Device::Cpu).unwrap();
        let h_x_f16 = insert_tensor(x_f16.to_dtype(DType::F16).unwrap()).unwrap();
        let h_w = sin_handle(&[5, 4], 13.0, 0.4);
        let h_b = sin_handle(&[5], 14.0, 0.2);

        let h_y_nobias = fire_fp8_linear(h_x_f32, h_w, 0, -1);
        assert_ne!(h_y_nobias, 0);
        let y_nobias = get_tensor(h_y_nobias).unwrap();
        assert_eq!(y_nobias.dims(), &[2, 5]);
        assert_eq!(y_nobias.dtype(), DType::F32);
        assert!(y_nobias.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

        let h_y_bias = fire_fp8_linear(h_x_f32, h_w, h_b, -1);
        assert_ne!(h_y_bias, 0);
        let y_bias = get_tensor(h_y_bias).unwrap();
        assert_eq!(y_bias.dims(), &[2, 5]);
        assert_eq!(y_bias.dtype(), DType::F32);
        assert!(y_bias.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

        let h_y_f16 = fire_fp8_linear(h_x_f16, h_w, h_b, -1);
        assert_ne!(h_y_f16, 0);
        let y_f16 = get_tensor(h_y_f16).unwrap();
        assert_eq!(y_f16.dims(), &[2, 3, 5]);
        assert_eq!(y_f16.dtype(), DType::F16);

        let h_y_f32_out = fire_fp8_linear(h_x_f16, h_w, h_b, 0);
        assert_ne!(h_y_f32_out, 0);
        let y_f32_out = get_tensor(h_y_f32_out).unwrap();
        assert_eq!(y_f32_out.dims(), &[2, 3, 5]);
        assert_eq!(y_f32_out.dtype(), DType::F32);
        assert!(y_f32_out
            .to_f32_vec()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));

        assert_eq!(fire_fp8_linear(h_x_f32, h_w, 0, 99), 0);
        assert_eq!(fire_fp8_linear(h_x_f32, h_w, 0, 3), 0);
        assert_eq!(fire_fp8_linear(0, h_w, 0, -1), 0);

        let h_xq = sin_handle(&[2, 3, 8], 21.0, 0.5);
        let h_wq = sin_handle(&[8, 8], 22.0, 0.4);
        let h_wk = sin_handle(&[8, 8], 23.0, 0.4);
        let h_wv = sin_handle(&[8, 8], 24.0, 0.4);
        let h_wk_gqa = sin_handle(&[4, 8], 25.0, 0.4);
        let h_wv_gqa = sin_handle(&[4, 8], 26.0, 0.4);

        let mut out_k = MaybeUninit::<u64>::uninit();
        let mut out_v = MaybeUninit::<u64>::uninit();
        let (pk, pv) = (out_k.as_mut_ptr(), out_v.as_mut_ptr());
        let null = ptr::null_mut();

        // SAFETY: Null/aliased output pointers are validated and rejected before dereferencing.
        unsafe {
            assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, null, pv), 0);
            assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, null), 0);
            assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, pk), 0);
            assert_eq!(fire_fp8_qkv_linear(0, h_wq, h_wk, h_wv, pk, pv), 0);
        }

        // SAFETY: `pk` and `pv` are non-null, disjoint, aligned, and writable for one `u64`.
        let h_qm = unsafe { fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, pv) };
        assert_ne!(h_qm, 0);
        // SAFETY: `fire_fp8_qkv_linear` initialized `out_k` and `out_v` on success.
        let (h_km, h_vm) = unsafe { (out_k.assume_init(), out_v.assume_init()) };
        assert_ne!(h_km, 0);
        assert_ne!(h_vm, 0);
        for h in [h_qm, h_km, h_vm] {
            let t = get_tensor(h).unwrap();
            assert_eq!(t.dims(), &[2, 3, 8]);
            assert_eq!(t.dtype(), DType::F32);
            assert!(t.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
        }

        // SAFETY: `pk` and `pv` are non-null, disjoint, aligned, and writable for one `u64`.
        let h_qg = unsafe { fire_fp8_qkv_linear(h_xq, h_wq, h_wk_gqa, h_wv_gqa, pk, pv) };
        assert_ne!(h_qg, 0);
        // SAFETY: `fire_fp8_qkv_linear` initialized `out_k` and `out_v` on success.
        let (h_kg, h_vg) = unsafe { (out_k.assume_init(), out_v.assume_init()) };
        assert_ne!(h_kg, 0);
        assert_ne!(h_vg, 0);
        assert_eq!(get_tensor(h_qg).unwrap().dims(), &[2, 3, 8]);
        assert_eq!(get_tensor(h_kg).unwrap().dims(), &[2, 3, 4]);
        assert_eq!(get_tensor(h_vg).unwrap().dims(), &[2, 3, 4]);
        for h in [h_qg, h_kg, h_vg] {
            let t = get_tensor(h).unwrap();
            assert_eq!(t.dtype(), DType::F32);
            assert!(t.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
        }

        let mut handles = Vec::new();
        handles.extend([h_x_f32, h_x_f16, h_w, h_b]);
        handles.extend([h_y_nobias, h_y_bias, h_y_f16, h_y_f32_out]);
        handles.extend([h_xq, h_wq, h_wk, h_wv, h_wk_gqa, h_wv_gqa]);
        handles.extend([h_qm, h_km, h_vm, h_qg, h_kg, h_vg]);
        for h in handles {
            assert_eq!(fire_tensor_free(h), 0);
        }
    }
}
