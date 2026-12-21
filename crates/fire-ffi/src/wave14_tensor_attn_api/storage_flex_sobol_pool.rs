//! MemoryFormat/storage mutators, FlexAttention & FlexBlockMask, SobolEngine, ConvTBC, and pools.

use std::os::raw::c_char;
use std::sync::{Arc, Mutex};

use fire_tensor::{
    binomial, conv_tbc, create_block_mask, flex_attention, flex_attention_with_lse,
    fractional_max_pool2d_with_indices, fractional_max_pool3d_with_indices, poisson, rrelu,
    threshold as tensor_threshold, FlexBlockMask, FlexScoreMod, SobolEngine, Tensor,
};
use fire_types::{DType, Device, FireError, FireResult, Generator, MemoryFormat};
use serde_json::json;

use super::{get_opt_tensor, FLEX_BLOCK_MASKS, SOBOL_ENGINES};
use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype,
    get_tensor, insert_tensor, read_slice, remove_tensor, update_tensor, validate_out_ptr,
    write_out_scalar,
};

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
