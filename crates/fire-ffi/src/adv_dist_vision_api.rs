//! Wave 9 C-ABI bindings for FSDP, DTensor/TP/SP, Pipeline/SyncBN/ShardedCheckpoints,
//! 4D/5D grid_sample/affine_grid, metric/NLL losses, 1D/3D pooling, 3D norms, and PackedSequence/prune.

use std::collections::BTreeMap;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Arc;

use fire_distributed::{
    all_gather_tp_region, consolidate_sharded_checkpoint, copy_to_tp_region, gather_from_tp_region,
    load_sharded_checkpoint, reduce_from_tp_region, reduce_scatter_tp_region,
    save_sharded_checkpoint, scatter_to_tp_region, DeviceMesh, SyncBatchNorm,
};
use fire_nn::{
    l1_unstructured, ln_structured, pack_padded_sequence, pad_packed_sequence, pad_sequence,
    random_unstructured, PackedSequence,
};
use fire_tensor::ops::metric_pool_ops::LossReduction;
use fire_tensor::ops::quant_grid_ops::{GridSampleMode, GridSamplePaddingMode};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Generator};
use serde_json::json;

use crate::handles::{
    catch_cstring, catch_handle, catch_status, decode_device, get_process_group, get_tensor,
    insert_process_group, insert_tensor, read_cstr, read_slice, remove_process_group,
    remove_tensor, write_slice,
};

// ---------------------------------------------------------------------------
// Internal Decoding & Pointer Helpers
// ---------------------------------------------------------------------------

fn validate_out_buf<T>(ptr: *mut T, len: usize, name: &str) -> FireResult<()> {
    if len == 0 {
        return Ok(());
    }
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output pointer for '{name}' with len {len}"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    let elem_size = std::mem::size_of::<T>();
    if !len
        .checked_mul(elem_size)
        .is_some_and(|b| b <= isize::MAX as usize)
    {
        return Err(FireError::InvalidArgument(format!(
            "Output buffer byte length overflow for '{name}' (len={len}, elem_size={elem_size})"
        )));
    }
    Ok(())
}

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

fn decode_grid_sample_mode(code: i32) -> FireResult<GridSampleMode> {
    match code {
        0 => Ok(GridSampleMode::Bilinear),
        1 => Ok(GridSampleMode::Nearest),
        2 => Ok(GridSampleMode::Bicubic),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown grid_sample mode code {code} (expected 0=Bilinear, 1=Nearest, 2=Bicubic)"
        ))),
    }
}

fn decode_grid_sample_padding_mode(code: i32) -> FireResult<GridSamplePaddingMode> {
    match code {
        0 => Ok(GridSamplePaddingMode::Zeros),
        1 => Ok(GridSamplePaddingMode::Border),
        2 => Ok(GridSamplePaddingMode::Reflection),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown grid_sample padding_mode code {code} (expected 0=Zeros, 1=Border, 2=Reflection)"
        ))),
    }
}

fn decode_reduction(code: i32) -> FireResult<LossReduction> {
    match code {
        0 => Ok(LossReduction::None),
        1 => Ok(LossReduction::Mean),
        2 => Ok(LossReduction::Sum),
        3 => Ok(LossReduction::BatchMean),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown loss reduction code {code} (expected 0=None, 1=Mean, 2=Sum, 3=BatchMean)"
        ))),
    }
}

/// Inserts `primary` and optionally `secondary` (when `out_slot` is `Some`), rolling back
/// `primary` if inserting `secondary` fails.
fn store_primary_and_opt_secondary(
    primary: Tensor,
    secondary: Tensor,
    out_slot: Option<&mut [u64]>,
) -> FireResult<u64> {
    let primary_h = insert_tensor(primary)?;
    if let Some(slot) = out_slot {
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

/// Inserts every tensor from `loaded` into the FFI registry (rolling back all inserts on error)
/// and serializes `{name: handle_u64, ...}` as JSON.
fn tensors_map_to_json(loaded: BTreeMap<String, Tensor>) -> FireResult<String> {
    let mut obj = serde_json::Map::with_capacity(loaded.len());
    let mut inserted_ids = Vec::with_capacity(loaded.len());
    for (name, tensor) in loaded {
        match insert_tensor(tensor) {
            Ok(id) => {
                inserted_ids.push(id);
                obj.insert(name, serde_json::Value::from(id));
            }
            Err(err) => {
                for prev in inserted_ids {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    }
    serde_json::to_string(&serde_json::Value::Object(obj))
        .map_err(|e| FireError::BackendError(format!("Failed to serialize tensor map: {e}")))
}

// ---------------------------------------------------------------------------
// Distributed 2D DeviceMesh, TP/SP Regions, SyncBatchNorm & Sharded Checkpoints — 11 symbols
// ---------------------------------------------------------------------------

/// Initializes an in-process 2D `[dp, tp]` `DeviceMesh` and writes `dp * tp` data-parallel
/// (`dim_group(0)`) and tensor-parallel (`dim_group(1)`) `ProcessGroup` handles into
/// `out_dp_pgs[0..dp*tp]` and `out_tp_pgs[0..dp*tp]`.
///
/// # Safety
/// `out_dp_pgs` and `out_tp_pgs` must each be non-null, aligned, and writable for `dp * tp` `u64`s.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_mesh_init_inproc_2d(
    dp: usize,
    tp: usize,
    out_dp_pgs: *mut u64,
    out_tp_pgs: *mut u64,
) -> i32 {
    catch_status(|| {
        if dp == 0 || tp == 0 {
            return Err(FireError::InvalidArgument(format!(
                "fire_dist_mesh_init_inproc_2d requires dp >= 1 and tp >= 1, got dp={dp}, tp={tp}"
            )));
        }
        let total = dp.checked_mul(tp).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "fire_dist_mesh_init_inproc_2d size overflow: {dp} * {tp}"
            ))
        })?;
        validate_out_buf(out_dp_pgs, total, "out_dp_pgs")?;
        validate_out_buf(out_tp_pgs, total, "out_tp_pgs")?;

        let meshes = DeviceMesh::init_inproc_2d(dp, tp)?;
        if meshes.len() != total {
            return Err(FireError::BackendError(format!(
                "DeviceMesh::init_inproc_2d returned {} meshes, expected {total}",
                meshes.len()
            )));
        }

        // Extract all `(dp_pg, tp_pg)` pairs before inserting any handles so rollback covers
        // every error path cleanly.
        let mut pg_pairs = Vec::with_capacity(total);
        for mesh in &meshes {
            let dp_pg = Arc::clone(mesh.dim_group(0)?);
            let tp_pg = Arc::clone(mesh.dim_group(1)?);
            pg_pairs.push((dp_pg, tp_pg));
        }

        let mut dp_handles = Vec::with_capacity(total);
        let mut tp_handles = Vec::with_capacity(total);
        for (dp_pg, tp_pg) in pg_pairs {
            let h_dp = match insert_process_group(dp_pg) {
                Ok(h) => h,
                Err(err) => {
                    for prev in dp_handles.into_iter().chain(tp_handles) {
                        let _ = remove_process_group(prev);
                    }
                    return Err(err);
                }
            };
            dp_handles.push(h_dp);
            let h_tp = match insert_process_group(tp_pg) {
                Ok(h) => h,
                Err(err) => {
                    for prev in dp_handles.into_iter().chain(tp_handles) {
                        let _ = remove_process_group(prev);
                    }
                    return Err(err);
                }
            };
            tp_handles.push(h_tp);
        }

        // SAFETY: Both output buffers were validated for `total` aligned writable `u64`s;
        // writing sequentially via `ptr::write` avoids holding simultaneous `&mut [u64]` slices.
        unsafe {
            for (idx, h_dp) in dp_handles.into_iter().enumerate() {
                std::ptr::write(out_dp_pgs.add(idx), h_dp);
            }
            for (idx, h_tp) in tp_handles.into_iter().enumerate() {
                std::ptr::write(out_tp_pgs.add(idx), h_tp);
            }
        }
        Ok(())
    })
}

/// Megatron `f` differentiable TP region copy (forward = identity, backward = `all_reduce(Sum)`).
#[no_mangle]
pub extern "C" fn fire_dist_copy_to_tp_region(pg: u64, x: u64) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(copy_to_tp_region(&tx, group)?)
    })
}

/// Megatron `g` differentiable TP region reduce (forward = `all_reduce(Sum)`, backward = identity).
#[no_mangle]
pub extern "C" fn fire_dist_reduce_from_tp_region(pg: u64, x: u64) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(reduce_from_tp_region(&tx, group)?)
    })
}

/// Differentiable gather from TP region along `dim` (forward = `all_gather`, backward = local slice).
#[no_mangle]
pub extern "C" fn fire_dist_gather_from_tp_region(pg: u64, x: u64, dim: usize) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(gather_from_tp_region(&tx, dim, group)?)
    })
}

/// Differentiable scatter into TP region along `dim` (forward = local slice, backward = `all_gather`).
#[no_mangle]
pub extern "C" fn fire_dist_scatter_to_tp_region(pg: u64, x: u64, dim: usize) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(scatter_to_tp_region(&tx, dim, group)?)
    })
}

/// Differentiable TP -> SP reduce-scatter along `dim` (forward = `reduce_scatter(Sum)`, backward = `all_gather`).
#[no_mangle]
pub extern "C" fn fire_dist_reduce_scatter_tp_region(pg: u64, x: u64, dim: usize) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(reduce_scatter_tp_region(&tx, dim, group)?)
    })
}

/// Differentiable SP -> TP all-gather along `dim` (forward = `all_gather`, backward = `reduce_scatter(Sum)`).
#[no_mangle]
pub extern "C" fn fire_dist_all_gather_tp_region(pg: u64, x: u64, dim: usize) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        insert_tensor(all_gather_tp_region(&tx, dim, group)?)
    })
}

/// Executes cross-rank `SyncBatchNorm` forward pass on `x` using optional `weight`, `bias`,
/// `running_mean`, and `running_var` (`0` = none).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_dist_sync_batch_norm_forward(
    pg: u64,
    x: u64,
    weight: u64,
    bias: u64,
    running_mean: u64,
    running_var: u64,
    training: i32,
    momentum: f32,
    eps: f32,
) -> u64 {
    catch_handle(|| {
        let group = get_process_group(pg)?;
        let tx = get_tensor(x)?;
        let tw = get_opt_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let trm = get_opt_tensor(running_mean)?;
        let trv = get_opt_tensor(running_var)?;

        let mut sbn = if tw.is_none() && tb.is_none() && trm.is_none() && trv.is_none() {
            if tx.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "SyncBatchNorm expects input with rank >= 2 ([N, C, ...]), got {}",
                    tx.shape()
                )));
            }
            SyncBatchNorm::new(
                tx.dims()[1],
                eps,
                momentum,
                false,
                false,
                group,
                tx.device(),
            )?
        } else {
            SyncBatchNorm::from_tensors(tw, tb, trm, trv, eps, momentum, group)?
        };

        if training != 0 {
            sbn.train(true);
        } else {
            sbn.eval();
        }
        insert_tensor(sbn.forward(&tx)?)
    })
}

/// Saves rank-local named tensors into a sharded Safetensors checkpoint directory across `pg`.
///
/// # Safety
/// - `dir_path` and each entry of `names[0..count]` must be valid NUL-terminated UTF-8 C strings.
/// - `names` and `tensors` must be valid for reads of `count` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_save_sharded_checkpoint(
    pg: u64,
    dir_path: *const c_char,
    names: *const *const c_char,
    tensors: *const u64,
    count: usize,
) -> i32 {
    catch_status(|| {
        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees valid NUL-terminated strings and readable slices of length `count`.
        let dir_str = unsafe { read_cstr(dir_path, "dir_path")? };
        let name_ptrs = unsafe { read_slice(names, count, "names")? };
        let tensor_ids = unsafe { read_slice(tensors, count, "tensors")? };

        let mut local_tensors = BTreeMap::new();
        for i in 0..count {
            // SAFETY: Caller guarantees `names[i]` is a valid NUL-terminated UTF-8 string.
            let name = unsafe { read_cstr(name_ptrs[i], "names[i]")? }.to_owned();
            let t = get_tensor(tensor_ids[i])?;
            local_tensors.insert(name, t);
        }
        save_sharded_checkpoint(Path::new(dir_str), &group, &local_tensors)?;
        Ok(())
    })
}

/// Loads this rank's Safetensors shard from `dir_path` onto `device` and returns a JSON map
/// `{name: handle_u64}` (must be freed with `fire_string_free`).
///
/// # Safety
/// `dir_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_load_sharded_checkpoint(
    pg: u64,
    dir_path: *const c_char,
    device: i32,
) -> *mut c_char {
    catch_cstring(|| {
        let group = get_process_group(pg)?;
        // SAFETY: Caller guarantees `dir_path` is a valid NUL-terminated UTF-8 C string.
        let dir_str = unsafe { read_cstr(dir_path, "dir_path")? };
        let dev = decode_device(device)?;
        let loaded = load_sharded_checkpoint(Path::new(dir_str), &group, dev)?;
        tensors_map_to_json(loaded)
    })
}

/// Consolidates all rank shards in `dir_path` into a single Safetensors file at `output_file`
/// and returns a JSON map `{name: handle_u64}` (must be freed with `fire_string_free`).
///
/// # Safety
/// `dir_path` and `output_file` must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn fire_dist_consolidate_sharded_checkpoint(
    dir_path: *const c_char,
    output_file: *const c_char,
    device: i32,
) -> *mut c_char {
    catch_cstring(|| {
        // SAFETY: Caller guarantees valid NUL-terminated UTF-8 C strings.
        let dir_str = unsafe { read_cstr(dir_path, "dir_path")? };
        let out_str = unsafe { read_cstr(output_file, "output_file")? };
        let dev = decode_device(device)?;
        let consolidated =
            consolidate_sharded_checkpoint(Path::new(dir_str), Path::new(out_str), dev)?;
        tensors_map_to_json(consolidated)
    })
}

// ---------------------------------------------------------------------------
// 4D/5D Spatial Grid Sampling (`affine_grid`, `grid_sample`) — 2 symbols
// ---------------------------------------------------------------------------

/// Generates a 2D (`[N, H, W, 2]`) or 3D (`[N, D, H, W, 3]`) sampling grid from affine matrices
/// `theta` and output `size[0..ndim]`.
///
/// # Safety
/// `size` must be valid for reads of `ndim` `usize` values when `ndim > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_affine_grid(
    theta: u64,
    size: *const usize,
    ndim: usize,
    align_corners: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `size` is readable for `ndim` elements; `read_slice` checks null & align.
        let size_slice = unsafe { read_slice(size, ndim, "size")? };
        let t = get_tensor(theta)?;
        insert_tensor(t.affine_grid(size_slice, align_corners != 0)?)
    })
}

/// Samples a 4D or 5D `input` using normalized `grid` coordinates.
///
/// - `mode`: `0=Bilinear, 1=Nearest, 2=Bicubic`
/// - `padding_mode`: `0=Zeros, 1=Border, 2=Reflection`
#[no_mangle]
pub extern "C" fn fire_grid_sample(
    input: u64,
    grid: u64,
    mode: i32,
    padding_mode: i32,
    align_corners: i32,
) -> u64 {
    catch_handle(|| {
        let m = decode_grid_sample_mode(mode)?;
        let pm = decode_grid_sample_padding_mode(padding_mode)?;
        let inp = get_tensor(input)?;
        let grd = get_tensor(grid)?;
        insert_tensor(inp.grid_sample(&grd, m, pm, align_corners != 0)?)
    })
}

// ---------------------------------------------------------------------------
// Metric, Ranking & NLL Losses — 7 symbols
// ---------------------------------------------------------------------------

/// Computes cosine similarity between `x1` and `x2` along `dim` with denominator floor `eps`.
#[no_mangle]
pub extern "C" fn fire_cosine_similarity(x1: u64, x2: u64, dim: isize, eps: f64) -> u64 {
    catch_handle(|| {
        let t1 = get_tensor(x1)?;
        let t2 = get_tensor(x2)?;
        insert_tensor(t1.cosine_similarity(&t2, dim, eps)?)
    })
}

/// Computes pairwise Lp distance `||x1 - x2 + eps||_p` reduced along the last dimension.
#[no_mangle]
pub extern "C" fn fire_pairwise_distance(x1: u64, x2: u64, p: f64, eps: f64, keepdim: i32) -> u64 {
    catch_handle(|| {
        let t1 = get_tensor(x1)?;
        let t2 = get_tensor(x2)?;
        insert_tensor(t1.pairwise_distance(&t2, p, eps, keepdim != 0)?)
    })
}

/// Computes triplet margin loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_triplet_margin_loss(
    anchor: u64,
    positive: u64,
    negative: u64,
    margin: f64,
    p: f64,
    eps: f64,
    swap: i32,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let red = decode_reduction(reduction)?;
        let ta = get_tensor(anchor)?;
        let tp = get_tensor(positive)?;
        let tn = get_tensor(negative)?;
        insert_tensor(ta.triplet_margin_loss(&tp, &tn, margin, p, eps, swap != 0, red)?)
    })
}

/// Computes margin ranking loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
pub extern "C" fn fire_margin_ranking_loss(
    x1: u64,
    x2: u64,
    target: u64,
    margin: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let red = decode_reduction(reduction)?;
        let t1 = get_tensor(x1)?;
        let t2 = get_tensor(x2)?;
        let tt = get_tensor(target)?;
        insert_tensor(t1.margin_ranking_loss(&t2, &tt, margin, red)?)
    })
}

/// Computes hinge embedding loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
pub extern "C" fn fire_hinge_embedding_loss(
    input: u64,
    target: u64,
    margin: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let red = decode_reduction(reduction)?;
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        insert_tensor(ti.hinge_embedding_loss(&tt, margin, red)?)
    })
}

/// Computes Poisson NLL loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
pub extern "C" fn fire_poisson_nll_loss(
    input: u64,
    target: u64,
    log_input: i32,
    full: i32,
    eps: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let red = decode_reduction(reduction)?;
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        insert_tensor(ti.poisson_nll_loss(&tt, log_input != 0, full != 0, eps, red)?)
    })
}

/// Computes Gaussian NLL loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
pub extern "C" fn fire_gaussian_nll_loss(
    input: u64,
    target: u64,
    var: u64,
    full: i32,
    eps: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let red = decode_reduction(reduction)?;
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let tv = get_tensor(var)?;
        insert_tensor(ti.gaussian_nll_loss(&tt, &tv, full != 0, eps, red)?)
    })
}

// ---------------------------------------------------------------------------
// 1D/3D Pooling & MaxUnpool2d — 9 symbols
// ---------------------------------------------------------------------------

/// Applies 1D max pooling (`stride == 0` defaults to `kernel_size`), writing argmax indices into
/// `*out_indices` when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_max_pool1d(
    x: u64,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    ceil_mode: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_indices` is null or writable for 1 `u64`.
        let out_slot = if out_indices.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_indices, 1, "out_indices")? })
        };
        let tx = get_tensor(x)?;
        let stride_opt = if stride == 0 { None } else { Some(stride) };
        let (vals, indices) =
            tx.max_pool1d_with_indices(kernel_size, stride_opt, padding, dilation, ceil_mode != 0)?;
        store_primary_and_opt_secondary(vals, indices, out_slot)
    })
}

/// Applies 1D average pooling (`stride == 0` defaults to `kernel_size`).
#[no_mangle]
pub extern "C" fn fire_avg_pool1d(
    x: u64,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    ceil_mode: i32,
    count_include_pad: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let stride_opt = if stride == 0 { None } else { Some(stride) };
        insert_tensor(tx.avg_pool1d(
            kernel_size,
            stride_opt,
            padding,
            ceil_mode != 0,
            count_include_pad != 0,
        )?)
    })
}

/// Applies 1D adaptive average pooling to `output_size`.
#[no_mangle]
pub extern "C" fn fire_adaptive_avg_pool1d(x: u64, output_size: usize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.adaptive_avg_pool1d(output_size)?))
}

/// Applies 1D adaptive max pooling to `output_size`, writing argmax indices into `*out_indices`
/// when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_adaptive_max_pool1d(
    x: u64,
    output_size: usize,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_indices` is null or writable for 1 `u64`.
        let out_slot = if out_indices.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_indices, 1, "out_indices")? })
        };
        let tx = get_tensor(x)?;
        let (vals, indices) = tx.adaptive_max_pool1d(output_size)?;
        store_primary_and_opt_secondary(vals, indices, out_slot)
    })
}

/// Applies 3D max pooling (`sd == 0 && sh == 0 && sw == 0` defaults to `[kd, kh, kw]`), writing
/// argmax indices into `*out_indices` when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_max_pool3d(
    x: u64,
    kd: usize,
    kh: usize,
    kw: usize,
    sd: usize,
    sh: usize,
    sw: usize,
    pd: usize,
    ph: usize,
    pw: usize,
    dd: usize,
    dh: usize,
    dw: usize,
    ceil_mode: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_indices` is null or writable for 1 `u64`.
        let out_slot = if out_indices.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_indices, 1, "out_indices")? })
        };
        let tx = get_tensor(x)?;
        let stride_opt = if sd == 0 && sh == 0 && sw == 0 {
            None
        } else {
            Some([sd, sh, sw])
        };
        let (vals, indices) = tx.max_pool3d_with_indices(
            [kd, kh, kw],
            stride_opt,
            [pd, ph, pw],
            [dd, dh, dw],
            ceil_mode != 0,
        )?;
        store_primary_and_opt_secondary(vals, indices, out_slot)
    })
}

/// Applies 3D average pooling (`sd == 0 && sh == 0 && sw == 0` defaults to `[kd, kh, kw]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_avg_pool3d(
    x: u64,
    kd: usize,
    kh: usize,
    kw: usize,
    sd: usize,
    sh: usize,
    sw: usize,
    pd: usize,
    ph: usize,
    pw: usize,
    ceil_mode: i32,
    count_include_pad: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let stride_opt = if sd == 0 && sh == 0 && sw == 0 {
            None
        } else {
            Some([sd, sh, sw])
        };
        insert_tensor(tx.avg_pool3d(
            [kd, kh, kw],
            stride_opt,
            [pd, ph, pw],
            ceil_mode != 0,
            count_include_pad != 0,
        )?)
    })
}

/// Applies 3D adaptive average pooling to `[od, oh, ow]`.
#[no_mangle]
pub extern "C" fn fire_adaptive_avg_pool3d(x: u64, od: usize, oh: usize, ow: usize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.adaptive_avg_pool3d([od, oh, ow])?))
}

/// Applies 3D adaptive max pooling to `[od, oh, ow]`, writing argmax indices into `*out_indices`
/// when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_adaptive_max_pool3d(
    x: u64,
    od: usize,
    oh: usize,
    ow: usize,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_indices` is null or writable for 1 `u64`.
        let out_slot = if out_indices.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_indices, 1, "out_indices")? })
        };
        let tx = get_tensor(x)?;
        let (vals, indices) = tx.adaptive_max_pool3d([od, oh, ow])?;
        store_primary_and_opt_secondary(vals, indices, out_slot)
    })
}

/// Partial inverse of 2D max pooling (`sh == 0 && sw == 0` defaults to `[kh, kw]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_max_unpool2d(
    x: u64,
    indices: u64,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    has_out_size: i32,
    out_h: usize,
    out_w: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tidx = get_tensor(indices)?;
        let stride_opt = if sh == 0 && sw == 0 {
            None
        } else {
            Some([sh, sw])
        };
        let out_size_opt = if has_out_size != 0 {
            Some([out_h, out_w])
        } else {
            None
        };
        insert_tensor(tx.max_unpool2d(&tidx, [kh, kw], stride_opt, [ph, pw], out_size_opt)?)
    })
}

// ---------------------------------------------------------------------------
// 3D Normalization, LRN, Channel Shuffle & Bilinear — 5 symbols
// ---------------------------------------------------------------------------

/// Functional 3D Batch Normalization over 5D `[N, C, D, H, W]` inputs (`0` = optional tensor omitted).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_batch_norm3d(
    x: u64,
    running_mean: u64,
    running_var: u64,
    weight: u64,
    bias: u64,
    training: i32,
    momentum: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let trm = get_opt_tensor(running_mean)?;
        let trv = get_opt_tensor(running_var)?;
        let tw = get_opt_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        insert_tensor(tx.batch_norm3d(
            trm.as_ref(),
            trv.as_ref(),
            tw.as_ref(),
            tb.as_ref(),
            training != 0,
            momentum,
            eps,
        )?)
    })
}

/// Functional 3D Instance Normalization over 4D/5D inputs (`0` = optional tensor omitted).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_instance_norm3d(
    x: u64,
    running_mean: u64,
    running_var: u64,
    weight: u64,
    bias: u64,
    use_input_stats: i32,
    momentum: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let trm = get_opt_tensor(running_mean)?;
        let trv = get_opt_tensor(running_var)?;
        let tw = get_opt_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        insert_tensor(tx.instance_norm3d(
            trm.as_ref(),
            trv.as_ref(),
            tw.as_ref(),
            tb.as_ref(),
            use_input_stats != 0,
            momentum,
            eps,
        )?)
    })
}

/// Applies Local Response Normalization across channels (`dim 1`) on inputs of rank `>= 3`.
#[no_mangle]
pub extern "C" fn fire_local_response_norm(
    x: u64,
    size: usize,
    alpha: f64,
    beta: f64,
    k: f64,
) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.local_response_norm(size, alpha, beta, k)?))
}

/// Shuffles channels across `groups` groups along channel dimension `1`.
#[no_mangle]
pub extern "C" fn fire_channel_shuffle(x: u64, groups: usize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.channel_shuffle(groups)?))
}

/// Applies bilinear transformation `x1^T W x2 [+ bias]` (`bias == 0` for none).
#[no_mangle]
pub extern "C" fn fire_bilinear(x1: u64, x2: u64, weight: u64, bias: u64) -> u64 {
    catch_handle(|| {
        let t1 = get_tensor(x1)?;
        let t2 = get_tensor(x2)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        insert_tensor(t1.bilinear(&t2, &tw, tb.as_ref())?)
    })
}

// ---------------------------------------------------------------------------
// PackedSequence Utilities & Weight Pruning — 6 symbols
// ---------------------------------------------------------------------------

/// Pads `count` variable-length sequence tensors `[L_i, *]` to equal length with `padding_value`.
///
/// # Safety
/// `tensors` must be valid for reads of `count` `u64` handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_pad_sequence(
    tensors: *const u64,
    count: usize,
    batch_first: i32,
    padding_value: f64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `count` elements; `read_slice` checks null & align.
        let ids = unsafe { read_slice(tensors, count, "tensors")? };
        let mut seqs = Vec::with_capacity(ids.len());
        for &id in ids {
            seqs.push(get_tensor(id)?);
        }
        insert_tensor(pad_sequence(&seqs, batch_first != 0, padding_value)?)
    })
}

/// Packs a padded batch of variable-length sequences and returns a JSON object
/// `{"data": handle_u64, "batch_sizes": [...], "sorted_indices": [...] | null, "unsorted_indices": [...] | null}`
/// (must be freed with `fire_string_free`).
///
/// # Safety
/// `lengths` must be valid for reads of `count` `usize` values when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_pack_padded_sequence(
    input: u64,
    lengths: *const usize,
    count: usize,
    batch_first: i32,
    enforce_sorted: i32,
) -> *mut c_char {
    catch_cstring(|| {
        // SAFETY: Caller guarantees `lengths` is readable for `count` elements.
        let len_slice = unsafe { read_slice(lengths, count, "lengths")? };
        let tx = get_tensor(input)?;
        let packed = pack_padded_sequence(&tx, len_slice, batch_first != 0, enforce_sorted != 0)?;
        let data_h = insert_tensor(packed.data)?;
        Ok(json!({
            "data": data_h,
            "batch_sizes": packed.batch_sizes,
            "sorted_indices": packed.sorted_indices,
            "unsorted_indices": packed.unsorted_indices,
        })
        .to_string())
    })
}

/// Unpacks a `PackedSequence` back into a padded tensor and per-sequence lengths, returning a JSON
/// object `{"padded": handle_u64, "lengths": [...]}` (must be freed with `fire_string_free`).
///
/// # Safety
/// - `batch_sizes` must be valid for reads of `num_steps` `usize` values when `num_steps > 0`.
/// - When `has_unsorted != 0`, `unsorted_indices` must be valid for reads of `batch_len` `usize` values.
/// - When `sorted_indices` is non-null and `batch_len > 0`, it must be valid for reads of `batch_len` `usize` values.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_pad_packed_sequence(
    data: u64,
    batch_sizes: *const usize,
    num_steps: usize,
    sorted_indices: *const usize,
    unsorted_indices: *const usize,
    batch_len: usize,
    has_unsorted: i32,
    batch_first: i32,
    padding_value: f64,
    has_total_length: i32,
    total_length: usize,
) -> *mut c_char {
    catch_cstring(|| {
        let td = get_tensor(data)?;
        // SAFETY: Caller guarantees slices match declared lengths; `read_slice` validates null & align.
        let bs = unsafe { read_slice(batch_sizes, num_steps, "batch_sizes")? }.to_vec();
        let unsorted_opt = if has_unsorted != 0 {
            Some(unsafe { read_slice(unsorted_indices, batch_len, "unsorted_indices")? }.to_vec())
        } else {
            None
        };
        let sorted_opt = if !sorted_indices.is_null() && (has_unsorted != 0 || batch_len > 0) {
            Some(unsafe { read_slice(sorted_indices, batch_len, "sorted_indices")? }.to_vec())
        } else {
            None
        };
        let total_len_opt = if has_total_length != 0 {
            Some(total_length)
        } else {
            None
        };
        let seq = PackedSequence {
            data: td,
            batch_sizes: bs,
            sorted_indices: sorted_opt,
            unsorted_indices: unsorted_opt,
        };
        let (padded, lengths) =
            pad_packed_sequence(&seq, batch_first != 0, padding_value, total_len_opt)?;
        let padded_h = insert_tensor(padded)?;
        Ok(json!({
            "padded": padded_h,
            "lengths": lengths,
        })
        .to_string())
    })
}

/// Applies L1 unstructured pruning to `weight`, optionally writing the binary mask tensor handle
/// into `*out_mask` when `out_mask` is non-null.
///
/// # Safety
/// `out_mask` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_prune_l1_unstructured(
    weight: u64,
    amount: f64,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_mask` is null or writable for 1 `u64`.
        let out_slot = if out_mask.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_mask, 1, "out_mask")? })
        };
        let tw = get_tensor(weight)?;
        let (pruned, state) = l1_unstructured(&tw, amount)?;
        store_primary_and_opt_secondary(pruned, state.mask, out_slot)
    })
}

/// Applies Ln structured pruning along `dim` to `weight`, optionally writing the binary mask tensor
/// handle into `*out_mask` when `out_mask` is non-null.
///
/// # Safety
/// `out_mask` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_prune_ln_structured(
    weight: u64,
    amount: f64,
    n: f64,
    dim: isize,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_mask` is null or writable for 1 `u64`.
        let out_slot = if out_mask.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_mask, 1, "out_mask")? })
        };
        let tw = get_tensor(weight)?;
        let (pruned, state) = ln_structured(&tw, amount, n, dim)?;
        store_primary_and_opt_secondary(pruned, state.mask, out_slot)
    })
}

/// Applies seeded random unstructured pruning to `weight`, optionally writing the binary mask
/// tensor handle into `*out_mask` when `out_mask` is non-null.
///
/// # Safety
/// `out_mask` must be null or an aligned, writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_prune_random_unstructured(
    weight: u64,
    amount: f64,
    seed: u64,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `out_mask` is null or writable for 1 `u64`.
        let out_slot = if out_mask.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_mask, 1, "out_mask")? })
        };
        let tw = get_tensor(weight)?;
        let mut rng = Generator::new(seed);
        let (pruned, state) = random_unstructured(&tw, amount, &mut rng)?;
        store_primary_and_opt_secondary(pruned, state.mask, out_slot)
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};
    use std::ptr;
    use std::thread;

    use fire_tensor::Tensor;
    use fire_types::Device;
    use serde_json::Value;

    use super::*;
    use crate::compile_api::fire_string_free;
    use crate::handles::{get_tensor, insert_tensor, remove_process_group, remove_tensor};

    fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
        let t = Tensor::from_f32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    fn take_json(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null());
        let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        unsafe { fire_string_free(ptr) };
        serde_json::from_str(&s).unwrap()
    }

    #[test]
    fn test_dist_mesh_tp_syncbn_and_sharded_ckpt_ffi() {
        let mut dp_pgs = [0u64; 2];
        let mut tp_pgs = [0u64; 2];
        assert_eq!(
            unsafe {
                fire_dist_mesh_init_inproc_2d(1, 2, dp_pgs.as_mut_ptr(), tp_pgs.as_mut_ptr())
            },
            0
        );
        assert!(dp_pgs.iter().all(|&h| h != 0));
        assert!(tp_pgs.iter().all(|&h| h != 0));
        assert_eq!(
            unsafe {
                fire_dist_mesh_init_inproc_2d(0, 2, dp_pgs.as_mut_ptr(), tp_pgs.as_mut_ptr())
            },
            -1
        );

        // Exercise all 6 TP/SP autograd collectives on 2 TP ranks in parallel threads.
        let tp0 = tp_pgs[0];
        let tp1 = tp_pgs[1];
        let t0 = thread::spawn(move || {
            let x = make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
            let c = fire_dist_copy_to_tp_region(tp0, x);
            let r = fire_dist_reduce_from_tp_region(tp0, c);
            let g = fire_dist_gather_from_tp_region(tp0, x, 1);
            let s = fire_dist_scatter_to_tp_region(tp0, g, 1);
            let rs = fire_dist_reduce_scatter_tp_region(tp0, g, 1);
            let ag = fire_dist_all_gather_tp_region(tp0, rs, 1);
            for h in [x, c, r, g, s, rs, ag] {
                assert_ne!(h, 0);
                let _ = remove_tensor(h);
            }
        });
        let t1 = thread::spawn(move || {
            let x = make_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);
            let c = fire_dist_copy_to_tp_region(tp1, x);
            let r = fire_dist_reduce_from_tp_region(tp1, c);
            let g = fire_dist_gather_from_tp_region(tp1, x, 1);
            let s = fire_dist_scatter_to_tp_region(tp1, g, 1);
            let rs = fire_dist_reduce_scatter_tp_region(tp1, g, 1);
            let ag = fire_dist_all_gather_tp_region(tp1, rs, 1);
            for h in [x, c, r, g, s, rs, ag] {
                assert_ne!(h, 0);
                let _ = remove_tensor(h);
            }
        });
        t0.join().unwrap();
        t1.join().unwrap();

        // SyncBatchNorm on 1-rank DP group (world_size = 1)
        let dp0 = dp_pgs[0];
        let sbn_x = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let sbn_w = make_f32(&[1.0, 1.0], &[2]);
        let sbn_b = make_f32(&[0.0, 0.0], &[2]);
        let sbn_rm = make_f32(&[0.0, 0.0], &[2]);
        let sbn_rv = make_f32(&[1.0, 1.0], &[2]);
        let sbn_y = fire_dist_sync_batch_norm_forward(
            dp0, sbn_x, sbn_w, sbn_b, sbn_rm, sbn_rv, 1, 0.1, 1e-5,
        );
        assert_ne!(sbn_y, 0);
        assert_eq!(get_tensor(sbn_y).unwrap().dims(), &[2, 2, 2]);

        // Sharded checkpoint save / load / consolidate roundtrip on dp0 (world_size = 1)
        let tmp_dir =
            std::env::temp_dir().join(format!("fire_ffi_sharded_ckpt_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let dir_c = CString::new(tmp_dir.to_str().unwrap()).unwrap();
        let out_file = tmp_dir.join("consolidated.safetensors");
        let out_c = CString::new(out_file.to_str().unwrap()).unwrap();
        let name_c = CString::new("w").unwrap();
        let name_ptrs = [name_c.as_ptr()];
        let tensor_hs = [sbn_w];
        assert_eq!(
            unsafe {
                fire_dist_save_sharded_checkpoint(
                    dp0,
                    dir_c.as_ptr(),
                    name_ptrs.as_ptr(),
                    tensor_hs.as_ptr(),
                    1,
                )
            },
            0
        );
        let loaded_json =
            take_json(unsafe { fire_dist_load_sharded_checkpoint(dp0, dir_c.as_ptr(), 0) });
        let loaded_w = loaded_json["w"].as_u64().unwrap();
        assert_ne!(loaded_w, 0);
        let cons_json = take_json(unsafe {
            fire_dist_consolidate_sharded_checkpoint(dir_c.as_ptr(), out_c.as_ptr(), 0)
        });
        let cons_w = cons_json["w"].as_u64().unwrap();
        assert_ne!(cons_w, 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        for h in [sbn_x, sbn_w, sbn_b, sbn_rm, sbn_rv, sbn_y, loaded_w, cons_w] {
            let _ = remove_tensor(h);
        }
        for pg in dp_pgs.into_iter().chain(tp_pgs) {
            let _ = remove_process_group(pg);
        }
    }

    #[test]
    fn test_grid_losses_pools_norms_packed_and_prune_ffi() {
        // affine_grid + grid_sample
        let theta = make_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[1, 2, 3]);
        let sz = [1usize, 1, 2, 2];
        let grid = unsafe { fire_affine_grid(theta, sz.as_ptr(), sz.len(), 0) };
        assert_ne!(grid, 0);
        let img = make_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let gs = fire_grid_sample(img, grid, 0, 0, 0);
        assert_ne!(gs, 0);
        assert_eq!(fire_grid_sample(img, grid, 99, 0, 0), 0);

        // Metrics & Losses
        let a = make_f32(&[1.0, 2.0, -1.0, 0.5, -1.5, 2.0], &[2, 3]);
        let p = make_f32(&[1.2, 1.8, -0.9, 0.4, -1.4, 2.1], &[2, 3]);
        let n = make_f32(&[-1.0, 0.2, 1.5, -0.8, 1.2, -0.5], &[2, 3]);
        let cs = fire_cosine_similarity(a, p, 1, 1e-8);
        let pd = fire_pairwise_distance(a, p, 2.0, 1e-6, 0);
        let tm = fire_triplet_margin_loss(a, p, n, 1.0, 2.0, 1e-6, 0, 1);
        let x1 = make_f32(&[0.5, -0.2, 1.0], &[3]);
        let x2 = make_f32(&[0.1, 0.4, 0.3], &[3]);
        let y_sign = make_f32(&[1.0, -1.0, 1.0], &[3]);
        let mr = fire_margin_ranking_loss(x1, x2, y_sign, 0.5, 1);
        let he = fire_hinge_embedding_loss(x1, y_sign, 1.0, 1);
        let pos_in = make_f32(&[0.5, 1.2, 2.0], &[3]);
        let pos_t = make_f32(&[1.0, 2.0, 1.5], &[3]);
        let var_t = make_f32(&[0.5, 0.8, 1.2], &[3]);
        let pnll = fire_poisson_nll_loss(pos_in, pos_t, 1, 1, 1e-8, 1);
        let gnll = fire_gaussian_nll_loss(pos_in, pos_t, var_t, 1, 1e-6, 1);
        for h in [cs, pd, tm, mr, he, pnll, gnll] {
            assert_ne!(h, 0);
        }

        // 1D/3D Pooling & MaxUnpool2d
        let x1d = make_f32(&[1.0, 4.0, 2.0, 8.0, 3.0, 5.0], &[1, 1, 6]);
        let mut idx1 = 0u64;
        let mp1 = unsafe { fire_max_pool1d(x1d, 2, 0, 0, 1, 0, &mut idx1) };
        let ap1 = fire_avg_pool1d(x1d, 2, 0, 0, 0, 1);
        let aap1 = fire_adaptive_avg_pool1d(x1d, 2);
        let mut aidx1 = 0u64;
        let amp1 = unsafe { fire_adaptive_max_pool1d(x1d, 2, &mut aidx1) };
        assert_ne!(mp1, 0);
        assert_ne!(idx1, 0);
        assert_ne!(ap1, 0);
        assert_ne!(aap1, 0);
        assert_ne!(amp1, 0);
        assert_ne!(aidx1, 0);

        let x3d = make_f32(&[1.0; 16], &[1, 2, 2, 2, 2]);
        let mut idx3 = 0u64;
        let mp3 = unsafe { fire_max_pool3d(x3d, 2, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, &mut idx3) };
        let ap3 = fire_avg_pool3d(x3d, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 1);
        let aap3 = fire_adaptive_avg_pool3d(x3d, 1, 1, 1);
        let mut aidx3 = 0u64;
        let amp3 = unsafe { fire_adaptive_max_pool3d(x3d, 1, 1, 1, &mut aidx3) };
        assert_ne!(mp3, 0);
        assert_ne!(idx3, 0);
        assert_ne!(ap3, 0);
        assert_ne!(aap3, 0);
        assert_ne!(amp3, 0);
        assert_ne!(aidx3, 0);

        let unpool_x = make_f32(&[5.0], &[1, 1, 1, 1]);
        let unpool_idx =
            insert_tensor(Tensor::from_i32(&[3], &[1, 1, 1, 1], Device::Cpu).unwrap()).unwrap();
        let unpooled = fire_max_unpool2d(unpool_x, unpool_idx, 2, 2, 0, 0, 0, 0, 0, 0, 0);
        assert_ne!(unpooled, 0);
        assert_eq!(get_tensor(unpooled).unwrap().dims(), &[1, 1, 2, 2]);

        // 3D Norms, LRN, Channel Shuffle, Bilinear
        let bn3 = fire_batch_norm3d(x3d, 0, 0, 0, 0, 1, 0.1, 1e-5);
        let in3 = fire_instance_norm3d(x3d, 0, 0, 0, 0, 1, 0.1, 1e-5);
        let lrn = fire_local_response_norm(x3d, 3, 1e-4, 0.75, 1.0);
        let cs_img = make_f32(&[1.0; 16], &[1, 4, 2, 2]);
        let shuf = fire_channel_shuffle(cs_img, 2);
        let bx1 = make_f32(&[1.0, 2.0], &[1, 2]);
        let bx2 = make_f32(&[3.0, 4.0, 5.0], &[1, 3]);
        let bw = make_f32(&[0.5; 12], &[2, 2, 3]);
        let bb = make_f32(&[0.1, -0.1], &[2]);
        let bilin = fire_bilinear(bx1, bx2, bw, bb);
        for h in [bn3, in3, lrn, shuf, bilin] {
            assert_ne!(h, 0);
        }

        // pad_sequence, pack_padded_sequence, pad_packed_sequence
        let s0 = make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let s1 = make_f32(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0], &[3, 2]);
        let seqs = [s0, s1];
        let padded = unsafe { fire_pad_sequence(seqs.as_ptr(), seqs.len(), 1, 0.0) };
        assert_ne!(padded, 0);
        let lens = [2usize, 3];
        let packed_j = take_json(unsafe {
            fire_pack_padded_sequence(padded, lens.as_ptr(), lens.len(), 1, 0)
        });
        let data_h = packed_j["data"].as_u64().unwrap();
        let bs: Vec<usize> = packed_j["batch_sizes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let s_idx: Vec<usize> = packed_j["sorted_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let u_idx: Vec<usize> = packed_j["unsorted_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let unpacked_j = take_json(unsafe {
            fire_pad_packed_sequence(
                data_h,
                bs.as_ptr(),
                bs.len(),
                s_idx.as_ptr(),
                u_idx.as_ptr(),
                u_idx.len(),
                1,
                1,
                0.0,
                0,
                0,
            )
        });
        let unpacked_h = unpacked_j["padded"].as_u64().unwrap();
        assert_eq!(get_tensor(unpacked_h).unwrap().dims(), &[2, 3, 2]);

        // Pruning (with & without out_mask)
        let pw = make_f32(&[0.1, -0.9, 0.5, -0.2, 0.8, -0.3], &[2, 3]);
        let (mut m1, mut m2, mut m3) = (0u64, 0u64, 0u64);
        let p1 = unsafe { fire_prune_l1_unstructured(pw, 0.5, &mut m1) };
        let p2 = unsafe { fire_prune_ln_structured(pw, 0.5, 2.0, 0, &mut m2) };
        let p3 = unsafe { fire_prune_random_unstructured(pw, 0.5, 42, &mut m3) };
        let p1_nomask = unsafe { fire_prune_l1_unstructured(pw, 0.5, ptr::null_mut()) };
        for h in [p1, m1, p2, m2, p3, m3, p1_nomask] {
            assert_ne!(h, 0);
        }

        for h in [
            theta, grid, img, gs, a, p, n, cs, pd, tm, x1, x2, y_sign, mr, he, pos_in, pos_t,
            var_t, pnll, gnll, x1d, mp1, idx1, ap1, aap1, amp1, aidx1, x3d, mp3, idx3, ap3, aap3,
            amp3, aidx3, unpool_x, unpool_idx, unpooled, bn3, in3, lrn, cs_img, shuf, bx1, bx2, bw,
            bb, bilin, s0, s1, padded, data_h, unpacked_h, pw, p1, m1, p2, m2, p3, m3, p1_nomask,
        ] {
            let _ = remove_tensor(h);
        }
    }
}
