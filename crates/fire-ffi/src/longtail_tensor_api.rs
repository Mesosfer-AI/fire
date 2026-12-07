//! Wave 13 C-ABI entrypoints for complementary integer dtypes (`I16`, `U16`, `U32`, `U64`),
//! pinned host memory & async device transfer, autograd `retain_grad` & post-accumulate grad
//! hooks, missing `Tensor.*` views/copies/predicates, view mutators (`*_`), extended in-place
//! tail ops, `ger` / `msort` / `renorm` / `hardshrink` / `linalg.matrix_sqrth`, MoE
//! `grouped_mm` / `scaled_grouped_mm`, fused `linear_cross_entropy`, extended
//! `max_pool2d_with_indices`, and `feature_alpha_dropout`.
//!
//! Note: `fire_kron(a: u64, b: u64) -> u64` is already exported by `crate::linalg_fft_api`
//! delegating to the same Wave 13 `fire_tensor::ops::linalg_full::kron` implementation.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use fire_backend::ReductionMode;
use fire_nn::{feature_alpha_dropout, LinearCrossEntropyLoss};
use fire_tensor::hooks::PostAccumulateGradHookFn;
use fire_tensor::{
    ger, grouped_mm, hardshrink, matrix_sqrth, msort, renorm, scaled_grouped_mm, Tensor,
};
use fire_types::{iinfo, FireError, FireResult};

use crate::handles::{
    catch_handle, catch_i32, catch_isize, catch_status, decode_device, decode_dtype, get_tensor,
    insert_hook, insert_tensor, read_slice, remove_tensor, update_tensor, validate_out_ptr,
    write_out_scalar, write_out_slice,
};

// ---------------------------------------------------------------------------
// Internal Helpers & Safe Callback Lifetime Guards
// ---------------------------------------------------------------------------

/// C callback invoked after a leaf tensor's gradient has been accumulated during `backward()`.
///
/// Receives a borrowed leaf tensor handle (valid only for the duration of the callback) and
/// opaque `ctx`. Returns `0` on success or non-zero to abort backward with `INVALID_ARGUMENT`.
pub type PostAccumulateGradCallback =
    unsafe extern "C" fn(leaf_handle: u64, ctx: *mut c_void) -> i32;

/// C destructor invoked once when a registered post-accumulate hook context is released.
pub type PostAccumulateDropCallback = unsafe extern "C" fn(ctx: *mut c_void);

struct ArmedPostAccumulateCtx {
    ctx: *mut c_void,
    free_ctx: Option<PostAccumulateDropCallback>,
    armed: Arc<AtomicBool>,
    ffi_hook_id: Arc<AtomicU64>,
}

// SAFETY: Opaque foreign context pointers are never dereferenced by Rust and are only forwarded
// back to caller-supplied C callbacks.
unsafe impl Send for ArmedPostAccumulateCtx {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for ArmedPostAccumulateCtx {}

impl Drop for ArmedPostAccumulateCtx {
    fn drop(&mut self) {
        let id = self.ffi_hook_id.swap(0, Ordering::AcqRel);
        if id != 0 {
            let _ = crate::handles::take_hook(id);
        }
        if self.armed.load(Ordering::Acquire) {
            if let Some(drop_fn) = self.free_ctx {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: Armed only after hook registration succeeded; invokes `drop_fn(ctx)` once.
                    unsafe { drop_fn(self.ctx) };
                }));
            }
        }
    }
}

struct TempTensorGuard(u64);

impl Drop for TempTensorGuard {
    fn drop(&mut self) {
        let _ = remove_tensor(self.0);
    }
}

#[inline]
fn i64_to_isize(v: i64, name: &str) -> FireResult<isize> {
    isize::try_from(v).map_err(|_| {
        FireError::InvalidArgument(format!("Dimension '{name}' ({v}) overflows isize"))
    })
}

fn decode_dims_i64(dims: &[i64], name: &str) -> FireResult<Vec<isize>> {
    dims.iter().map(|&d| i64_to_isize(d, name)).collect()
}

fn get_opt_tensor(handle: u64) -> FireResult<Option<Tensor>> {
    if handle == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(handle)?))
    }
}

fn insert_vec_atomic(tensors: Vec<Tensor>) -> FireResult<Vec<u64>> {
    let mut handles = Vec::with_capacity(tensors.len());
    for t in tensors {
        match insert_tensor(t) {
            Ok(h) => handles.push(h),
            Err(err) => {
                for prev in handles {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    }
    Ok(handles)
}

unsafe fn copy_typed_out<T: Copy>(
    vals: &[T],
    out: *mut T,
    cap: usize,
    label: &str,
) -> FireResult<isize> {
    if vals.len() > cap {
        return Err(FireError::InvalidArgument(format!(
            "{label}: output buffer cap {cap} too small for {} elements",
            vals.len()
        )));
    }
    let n = isize::try_from(vals.len()).map_err(|_| {
        FireError::InvalidArgument(format!("{label}: element count overflows isize"))
    })?;
    validate_out_ptr(out, vals.len(), "out")?;
    // SAFETY: Caller guarantees `out` is writable for `cap >= vals.len()` elements; non-null,
    // alignment, and byte-length bounds were validated by `validate_out_ptr`.
    unsafe { write_out_slice(out, vals) };
    Ok(n)
}

fn decode_scatter_reduce_str(reduce_code: i32) -> FireResult<&'static str> {
    match reduce_code {
        0 => Ok("sum"),
        1 => Ok("prod"),
        2 => Ok("mean"),
        3 => Ok("amax"),
        4 => Ok("amin"),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown scatter_reduce_ reduce_code {reduce_code} (expected 0=sum, 1=prod, 2=mean, 3=amax, 4=amin)"
        ))),
    }
}

fn decode_index_reduce_str(reduce_code: i32) -> FireResult<&'static str> {
    match reduce_code {
        0 => Ok("prod"),
        1 => Ok("mean"),
        2 => Ok("amax"),
        3 => Ok("amin"),
        4 => Ok("sum"),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown index_reduce_ reduce_code {reduce_code} (expected 0=prod, 1=mean, 2=amax, 3=amin, 4=sum)"
        ))),
    }
}

fn decode_lce_reduction(reduction_code: i32) -> FireResult<ReductionMode> {
    match reduction_code {
        0 => Ok(ReductionMode::Mean),
        1 => Ok(ReductionMode::Sum),
        2 => Ok(ReductionMode::None),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown linear_cross_entropy reduction_code {reduction_code} (expected 0=mean, 1=sum, 2=none)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. Complementary Integer DTypes & Full-Width `iinfo` (Group 31)
// ---------------------------------------------------------------------------

/// Returns `1` if `dtype_code` is a signed dtype (`DType::is_signed()`), `0` if unsigned/bool,
/// or `-1` on unknown dtype code.
#[no_mangle]
pub extern "C" fn fire_dtype_is_signed(dtype_code: i32) -> i32 {
    catch_i32(|| Ok(i32::from(decode_dtype(dtype_code)?.is_signed())))
}

/// Writes full-range integer numerical limits matching `torch.iinfo(dtype)` (including `uint64`
/// max `18446744073709551615`) into `out_bits`, `out_min`, `out_max`, and `out_is_signed`.
/// Returns `0` on success or `-1` on error (e.g. non-integer dtype or null output pointer).
///
/// # Safety
/// `out_bits`, `out_min`, `out_max`, and `out_is_signed` must be non-null, aligned, writable
/// pointers (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_iinfo_u64(
    dtype_code: i32,
    out_bits: *mut i32,
    out_min: *mut i64,
    out_max: *mut u64,
    out_is_signed: *mut i32,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_bits, 1, "out_bits")?;
        validate_out_ptr(out_min, 1, "out_min")?;
        validate_out_ptr(out_max, 1, "out_max")?;
        validate_out_ptr(out_is_signed, 1, "out_is_signed")?;

        let dt = decode_dtype(dtype_code)?;
        let info = iinfo(dt)?;
        let min_i64 = i64::try_from(info.min)
            .map_err(|_| FireError::InvalidArgument("fire_iinfo_u64: min overflows i64".into()))?;
        let max_u64 = u64::try_from(info.max)
            .map_err(|_| FireError::InvalidArgument("fire_iinfo_u64: max overflows u64".into()))?;
        let signed = i32::from(dt.is_signed());

        // SAFETY: All four output pointers were validated non-null and aligned above; caller
        // guarantees each is writable for one scalar of its type.
        unsafe {
            write_out_scalar(out_bits, i32::from(info.bits));
            write_out_scalar(out_min, min_i64);
            write_out_scalar(out_max, max_u64);
            write_out_scalar(out_is_signed, signed);
        }
        Ok(())
    })
}

/// Creates a contiguous `I16` tensor from host `i16` values on `device_code`.
///
/// # Safety
/// `data` must be readable for `len` `i16`s when `len > 0` and `dims` for `rank` `usize`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_i16(
    data: *const i16,
    len: usize,
    dims: *const usize,
    rank: usize,
    device_code: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device_code)?;
        // SAFETY: Caller guarantees `data` is readable for `len` elements when `len > 0`.
        let vals = unsafe { read_slice(data, len, "data")? };
        // SAFETY: Caller guarantees `dims` is readable for `rank` elements when `rank > 0`.
        let shape = unsafe { read_slice(dims, rank, "dims")? };
        insert_tensor(Tensor::from_i16(vals, shape, dev)?)
    })
}

/// Creates a contiguous `U16` tensor from host `u16` values on `device_code`.
///
/// # Safety
/// `data` must be readable for `len` `u16`s when `len > 0` and `dims` for `rank` `usize`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_u16(
    data: *const u16,
    len: usize,
    dims: *const usize,
    rank: usize,
    device_code: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device_code)?;
        // SAFETY: Caller guarantees `data` is readable for `len` elements when `len > 0`.
        let vals = unsafe { read_slice(data, len, "data")? };
        // SAFETY: Caller guarantees `dims` is readable for `rank` elements when `rank > 0`.
        let shape = unsafe { read_slice(dims, rank, "dims")? };
        insert_tensor(Tensor::from_u16(vals, shape, dev)?)
    })
}

/// Creates a contiguous `U32` tensor from host `u32` values on `device_code`.
///
/// # Safety
/// `data` must be readable for `len` `u32`s when `len > 0` and `dims` for `rank` `usize`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_u32(
    data: *const u32,
    len: usize,
    dims: *const usize,
    rank: usize,
    device_code: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device_code)?;
        // SAFETY: Caller guarantees `data` is readable for `len` elements when `len > 0`.
        let vals = unsafe { read_slice(data, len, "data")? };
        // SAFETY: Caller guarantees `dims` is readable for `rank` elements when `rank > 0`.
        let shape = unsafe { read_slice(dims, rank, "dims")? };
        insert_tensor(Tensor::from_u32(vals, shape, dev)?)
    })
}

/// Creates a contiguous `U64` tensor from host `u64` values on `device_code`.
///
/// # Safety
/// `data` must be readable for `len` `u64`s when `len > 0` and `dims` for `rank` `usize`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_u64(
    data: *const u64,
    len: usize,
    dims: *const usize,
    rank: usize,
    device_code: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device_code)?;
        // SAFETY: Caller guarantees `data` is readable for `len` elements when `len > 0`.
        let vals = unsafe { read_slice(data, len, "data")? };
        // SAFETY: Caller guarantees `dims` is readable for `rank` elements when `rank > 0`.
        let shape = unsafe { read_slice(dims, rank, "dims")? };
        insert_tensor(Tensor::from_u64(vals, shape, dev)?)
    })
}

/// Copies logical `I16` tensor values into `out[0..cap]`, returning elements written or `-1`.
///
/// # Safety
/// `out` must be aligned and writable for `cap` `i16` elements when tensor is non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_i16(handle: u64, out: *mut i16, cap: usize) -> isize {
    catch_isize(|| {
        let vals = get_tensor(handle)?.to_i16_vec()?;
        // SAFETY: Caller guarantees `out` is writable for `cap` `i16` elements.
        unsafe { copy_typed_out(&vals, out, cap, "fire_tensor_copy_i16") }
    })
}

/// Copies logical `U16` tensor values into `out[0..cap]`, returning elements written or `-1`.
///
/// # Safety
/// `out` must be aligned and writable for `cap` `u16` elements when tensor is non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_u16(handle: u64, out: *mut u16, cap: usize) -> isize {
    catch_isize(|| {
        let vals = get_tensor(handle)?.to_u16_vec()?;
        // SAFETY: Caller guarantees `out` is writable for `cap` `u16` elements.
        unsafe { copy_typed_out(&vals, out, cap, "fire_tensor_copy_u16") }
    })
}

/// Copies logical `U32` tensor values into `out[0..cap]`, returning elements written or `-1`.
///
/// # Safety
/// `out` must be aligned and writable for `cap` `u32` elements when tensor is non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_u32(handle: u64, out: *mut u32, cap: usize) -> isize {
    catch_isize(|| {
        let vals = get_tensor(handle)?.to_u32_vec()?;
        // SAFETY: Caller guarantees `out` is writable for `cap` `u32` elements.
        unsafe { copy_typed_out(&vals, out, cap, "fire_tensor_copy_u32") }
    })
}

/// Copies logical `U64` tensor values into `out[0..cap]`, returning elements written or `-1`.
///
/// # Safety
/// `out` must be aligned and writable for `cap` `u64` elements when tensor is non-empty.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_u64(handle: u64, out: *mut u64, cap: usize) -> isize {
    catch_isize(|| {
        let vals = get_tensor(handle)?.to_u64_vec()?;
        // SAFETY: Caller guarantees `out` is writable for `cap` `u64` elements.
        unsafe { copy_typed_out(&vals, out, cap, "fire_tensor_copy_u64") }
    })
}

/// Casts `handle` to `DType::I16` (`torch.Tensor.short()`).
#[no_mangle]
pub extern "C" fn fire_tensor_short(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.short()?))
}

// ---------------------------------------------------------------------------
// 2. Pinned Host Memory, Async Transfer & Autograd Hooks (Groups 32 & 34)
// ---------------------------------------------------------------------------

/// Returns `1` if `handle` resides in pinned CPU host memory, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_is_pinned(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.is_pinned())))
}

/// Returns a page-locked (pinned) CPU copy of `handle` (`torch.Tensor.pin_memory()`).
#[no_mangle]
pub extern "C" fn fire_tensor_pin_memory(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.pin_memory()?))
}

/// Transfers `handle` to `device_code`, using async pinned DMA when `non_blocking != 0`.
#[no_mangle]
pub extern "C" fn fire_tensor_to_device_async(
    handle: u64,
    device_code: i32,
    non_blocking: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device_code)?;
        insert_tensor(get_tensor(handle)?.to_device_async(dev, non_blocking != 0)?)
    })
}

/// Enables `.grad` retention on a non-leaf tensor during `backward()` (`torch.Tensor.retain_grad()`).
#[no_mangle]
pub extern "C" fn fire_tensor_retain_grad(handle: u64) -> i32 {
    catch_status(|| get_tensor(handle)?.retain_grad())
}

/// Returns `1` if `handle` retains its gradient during `backward()`, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_retains_grad(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.retains_grad())))
}

/// Registers a foreign post-accumulate gradient hook on leaf tensor `handle`, returning a
/// removable hook handle (`0` on error). Remove via `fire_hook_remove_and_free`.
///
/// `free_ctx(ctx)` is armed only after registration succeeds, preventing double-free on errors.
///
/// # Safety
/// - `cb` must be a valid function pointer callable whenever backward accumulates `.grad` on `handle`.
/// - `free_ctx`, if provided, must be safe to invoke once with `ctx` when the hook is released.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_register_post_accumulate_grad_hook(
    handle: u64,
    cb: Option<PostAccumulateGradCallback>,
    ctx: *mut c_void,
    free_ctx: Option<PostAccumulateDropCallback>,
) -> u64 {
    catch_handle(|| {
        let Some(hook_cb) = cb else {
            return Err(FireError::InvalidArgument(
                "fire_tensor_register_post_accumulate_grad_hook: null callback pointer".into(),
            ));
        };
        let t = get_tensor(handle)?;

        let armed = Arc::new(AtomicBool::new(false));
        let ffi_hook_id = Arc::new(AtomicU64::new(0));
        let shared_ctx = Arc::new(ArmedPostAccumulateCtx {
            ctx,
            free_ctx,
            armed: Arc::clone(&armed),
            ffi_hook_id: Arc::clone(&ffi_hook_id),
        });
        let cb_ctx = Arc::clone(&shared_ctx);

        let hook_fn: PostAccumulateGradHookFn = Arc::new(move |leaf: &Tensor| -> FireResult<()> {
            let leaf_h = insert_tensor(leaf.clone())?;
            let _guard = TempTensorGuard(leaf_h);
            // SAFETY: `hook_cb` was supplied by the caller; `leaf_h` is valid for this call
            // and `cb_ctx.ctx` stays live for the lifetime of this hook closure.
            let status = unsafe { hook_cb(leaf_h, cb_ctx.ctx) };
            drop(_guard);
            if status != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Post-accumulate grad hook returned non-zero status {status}"
                )));
            }
            Ok(())
        });

        let hook_handle = t.register_post_accumulate_grad_hook(hook_fn)?;
        match insert_hook(hook_handle) {
            Ok(id) => {
                ffi_hook_id.store(id, Ordering::Release);
                armed.store(true, Ordering::Release);
                drop(shared_ctx);
                Ok(id)
            }
            Err(err) => {
                hook_handle.remove();
                Err(err)
            }
        }
    })
}

// ---------------------------------------------------------------------------
// 3. Tensor Views, Copies & Predicates (Group 32)
// ---------------------------------------------------------------------------

/// Returns a zero-copy sliding-window view along `dim` (`torch.Tensor.unfold`).
#[no_mangle]
pub extern "C" fn fire_tensor_unfold_view(handle: u64, dim: i64, size: usize, step: usize) -> u64 {
    catch_handle(|| {
        let d = i64_to_isize(dim, "dim")?;
        insert_tensor(get_tensor(handle)?.unfold(d, size, step)?)
    })
}

/// Expands dimension `dim` into `sizes[0..num_sizes]` (supporting `-1` inference).
///
/// # Safety
/// `sizes` must be readable for `num_sizes` `i64`s when `num_sizes > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_unflatten(
    handle: u64,
    dim: i64,
    sizes: *const i64,
    num_sizes: usize,
) -> u64 {
    catch_handle(|| {
        let d = i64_to_isize(dim, "dim")?;
        // SAFETY: Caller guarantees `sizes` is readable for `num_sizes` elements when `num_sizes > 0`.
        let raw = unsafe { read_slice(sizes, num_sizes, "sizes")? };
        let parsed = decode_dims_i64(raw, "sizes")?;
        insert_tensor(get_tensor(handle)?.unflatten(d, &parsed)?)
    })
}

/// Sums `handle` down to `dims[0..rank]` (`torch.Tensor.sum_to_size`).
///
/// # Safety
/// `dims` must be readable for `rank` `usize`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_sum_to_size(
    handle: u64,
    dims: *const usize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `dims` is readable for `rank` elements when `rank > 0`.
        let target = unsafe { read_slice(dims, rank, "dims")? };
        insert_tensor(get_tensor(handle)?.sum_to_size(target)?)
    })
}

/// Splits `handle` along `dim` according to `split_sizes[0..num_splits]`, writing output tensor
/// handles into `out_handles[0..cap]` and returning the split count (or `-1` on error).
///
/// # Safety
/// - `split_sizes` must be readable for `num_splits` `usize`s when `num_splits > 0`.
/// - `out_handles` must be aligned and writable for `cap` `u64`s when `num_splits > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_split_with_sizes(
    handle: u64,
    split_sizes: *const usize,
    num_splits: usize,
    dim: i64,
    out_handles: *mut u64,
    cap: usize,
) -> isize {
    catch_isize(|| {
        let d = i64_to_isize(dim, "dim")?;
        // SAFETY: Caller guarantees `split_sizes` is readable for `num_splits` elements.
        let splits = unsafe { read_slice(split_sizes, num_splits, "split_sizes")? }.to_vec();
        let parts = get_tensor(handle)?.split_with_sizes(&splits, d)?;
        if parts.len() > cap {
            return Err(FireError::InvalidArgument(format!(
                "fire_tensor_split_with_sizes: output buffer cap {cap} < split count {}",
                parts.len()
            )));
        }
        let n = isize::try_from(parts.len()).map_err(|_| {
            FireError::InvalidArgument("fire_tensor_split_with_sizes: count overflows isize".into())
        })?;
        validate_out_ptr(out_handles, parts.len(), "out_handles")?;
        let handles = insert_vec_atomic(parts)?;
        // SAFETY: `out_handles` was validated non-null, aligned, and non-wrapping for `handles.len()`
        // `u64`s; caller guarantees writability for `cap >= handles.len()` elements.
        unsafe { write_out_slice(out_handles, &handles) };
        Ok(n)
    })
}

/// Returns a fresh contiguous copy of a narrowed slice along `dim` (`torch.Tensor.narrow_copy`).
#[no_mangle]
pub extern "C" fn fire_tensor_narrow_copy(
    handle: u64,
    dim: i64,
    start: usize,
    length: usize,
) -> u64 {
    catch_handle(|| {
        let d = i64_to_isize(dim, "dim")?;
        insert_tensor(get_tensor(handle)?.narrow_copy(d, start, length)?)
    })
}

/// Returns a fresh contiguous expanded copy matching signed `sizes[0..rank]` (`-1` keeps dim).
///
/// # Safety
/// `sizes` must be readable for `rank` `i64`s when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_expand_copy(
    handle: u64,
    sizes: *const i64,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `sizes` is readable for `rank` elements when `rank > 0`.
        let raw = unsafe { read_slice(sizes, rank, "sizes")? };
        let parsed = decode_dims_i64(raw, "sizes")?;
        insert_tensor(get_tensor(handle)?.expand_copy(&parsed)?)
    })
}

/// Returns `1` if `a` and `b` have identical shapes, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_is_same_size(a: u64, b: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(a)?.is_same_size(&get_tensor(b)?))))
}

/// Returns a `Bool` tensor indicating which elements of `handle` are real-valued (`torch.isreal`).
#[no_mangle]
pub extern "C" fn fire_tensor_isreal(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.isreal()?))
}

// ---------------------------------------------------------------------------
// 4. In-Place View Mutators (Group 32)
// ---------------------------------------------------------------------------

/// Mutates `handle` in-place via `squeeze_` (squeezing `dim` when `has_dim != 0`, or all 1-dims).
#[no_mangle]
pub extern "C" fn fire_tensor_squeeze_inplace(handle: u64, has_dim: i32, dim: i64) -> i32 {
    catch_status(|| {
        let d_opt = if has_dim != 0 {
            Some(i64_to_isize(dim, "dim")?)
        } else {
            None
        };
        update_tensor(handle, |t| t.squeeze_(d_opt))
    })
}

/// Mutates `handle` in-place via `unsqueeze_(dim)`.
#[no_mangle]
pub extern "C" fn fire_tensor_unsqueeze_inplace(handle: u64, dim: i64) -> i32 {
    catch_status(|| {
        let d = i64_to_isize(dim, "dim")?;
        update_tensor(handle, |t| t.unsqueeze_(d))
    })
}

/// Mutates `handle` in-place via `transpose_(dim0, dim1)`.
#[no_mangle]
pub extern "C" fn fire_tensor_transpose_inplace(handle: u64, dim0: i64, dim1: i64) -> i32 {
    catch_status(|| {
        let d0 = i64_to_isize(dim0, "dim0")?;
        let d1 = i64_to_isize(dim1, "dim1")?;
        update_tensor(handle, |t| t.transpose_(d0, d1))
    })
}

/// Mutates `handle` in-place via `t_()`.
#[no_mangle]
pub extern "C" fn fire_tensor_t_inplace(handle: u64) -> i32 {
    catch_status(|| update_tensor(handle, |t| t.t_()))
}

/// Mutates `handle` in-place via `swapaxes_(axis0, axis1)`.
#[no_mangle]
pub extern "C" fn fire_tensor_swapaxes_inplace(handle: u64, axis0: i64, axis1: i64) -> i32 {
    catch_status(|| {
        let a0 = i64_to_isize(axis0, "axis0")?;
        let a1 = i64_to_isize(axis1, "axis1")?;
        update_tensor(handle, |t| t.swapaxes_(a0, a1))
    })
}

/// Mutates `handle` in-place via `swapdims_(dim0, dim1)`.
#[no_mangle]
pub extern "C" fn fire_tensor_swapdims_inplace(handle: u64, dim0: i64, dim1: i64) -> i32 {
    catch_status(|| {
        let d0 = i64_to_isize(dim0, "dim0")?;
        let d1 = i64_to_isize(dim1, "dim1")?;
        update_tensor(handle, |t| t.swapdims_(d0, d1))
    })
}

// ---------------------------------------------------------------------------
// 5. Extended In-Place Value Mutators (Group 32)
// ---------------------------------------------------------------------------

/// Mutates `handle` in-place via `tril_(diagonal)`.
#[no_mangle]
pub extern "C" fn fire_tensor_tril_inplace(handle: u64, diagonal: i64) -> i32 {
    catch_status(|| get_tensor(handle)?.tril_(i64_to_isize(diagonal, "diagonal")?))
}

/// Mutates `handle` in-place via `triu_(diagonal)`.
#[no_mangle]
pub extern "C" fn fire_tensor_triu_inplace(handle: u64, diagonal: i64) -> i32 {
    catch_status(|| get_tensor(handle)?.triu_(i64_to_isize(diagonal, "diagonal")?))
}

/// Mutates `handle` in-place via `cumsum_(dim)`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumsum_inplace(handle: u64, dim: i64) -> i32 {
    catch_status(|| get_tensor(handle)?.cumsum_(i64_to_isize(dim, "dim")?))
}

/// Mutates `handle` in-place via `cumprod_(dim)`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumprod_inplace(handle: u64, dim: i64) -> i32 {
    catch_status(|| get_tensor(handle)?.cumprod_(i64_to_isize(dim, "dim")?))
}

/// Mutates `handle` in-place via `renorm_(p, dim, maxnorm)`.
#[no_mangle]
pub extern "C" fn fire_tensor_renorm_inplace(handle: u64, p: f64, dim: i64, maxnorm: f64) -> i32 {
    catch_status(|| get_tensor(handle)?.renorm_(p, i64_to_isize(dim, "dim")?, maxnorm))
}

/// Mutates `handle` in-place via `nan_to_num_(nan, posinf, neginf)`.
#[no_mangle]
pub extern "C" fn fire_tensor_nan_to_num_inplace(
    handle: u64,
    has_nan: i32,
    nan: f64,
    has_posinf: i32,
    posinf: f64,
    has_neginf: i32,
    neginf: f64,
) -> i32 {
    catch_status(|| {
        get_tensor(handle)?.nan_to_num_(
            (has_nan != 0).then_some(nan),
            (has_posinf != 0).then_some(posinf),
            (has_neginf != 0).then_some(neginf),
        )
    })
}

/// Mutates `handle` in-place via `masked_scatter_(mask, source)`.
#[no_mangle]
pub extern "C" fn fire_tensor_masked_scatter_inplace(handle: u64, mask: u64, source: u64) -> i32 {
    catch_status(|| get_tensor(handle)?.masked_scatter_(&get_tensor(mask)?, &get_tensor(source)?))
}

/// Mutates `handle` in-place via `scatter_reduce_(dim, index, src, reduce, include_self)`.
/// `reduce_code`: `0="sum", 1="prod", 2="mean", 3="amax", 4="amin"`.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter_reduce_inplace(
    handle: u64,
    dim: i64,
    index: u64,
    src: u64,
    reduce_code: i32,
    include_self: i32,
) -> i32 {
    catch_status(|| {
        let d = i64_to_isize(dim, "dim")?;
        let reduce = decode_scatter_reduce_str(reduce_code)?;
        get_tensor(handle)?.scatter_reduce_(
            d,
            &get_tensor(index)?,
            &get_tensor(src)?,
            reduce,
            include_self != 0,
        )
    })
}

/// Mutates `handle` in-place via `index_reduce_(dim, index, source, reduce, include_self)`.
/// `reduce_code`: `0="prod", 1="mean", 2="amax", 3="amin", 4="sum"`.
#[no_mangle]
pub extern "C" fn fire_tensor_index_reduce_inplace(
    handle: u64,
    dim: i64,
    index: u64,
    source: u64,
    reduce_code: i32,
    include_self: i32,
) -> i32 {
    catch_status(|| {
        let d = i64_to_isize(dim, "dim")?;
        let reduce = decode_index_reduce_str(reduce_code)?;
        get_tensor(handle)?.index_reduce_(
            d,
            &get_tensor(index)?,
            &get_tensor(source)?,
            reduce,
            include_self != 0,
        )
    })
}

/// Dispatches extended unary in-place ops on `handle`:
/// `0=bitwise_not_, 1=logical_not_, 2=logit_, 3=i0_, 4=erfinv_, 5=digamma_, 6=lgamma_, 7=polygamma_`.
#[no_mangle]
pub extern "C" fn fire_tensor_unary_ext_inplace(
    handle: u64,
    op_code: i32,
    has_param: i32,
    param_f64: f64,
    param_i64: i64,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        match op_code {
            0 => t.bitwise_not_(),
            1 => t.logical_not_(),
            2 => t.logit_((has_param != 0).then_some(param_f64)),
            3 => t.i0_(),
            4 => t.erfinv_(),
            5 => t.digamma_(),
            6 => t.lgamma_(),
            7 => t.polygamma_(param_i64),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown fire_tensor_unary_ext_inplace op_code {op_code} (expected 0..=7)"
            ))),
        }
    })
}

/// Dispatches extended binary in-place ops on `handle` with `other`:
/// `0=bitwise_and_, 1=bitwise_or_, 2=bitwise_xor_, 3=bitwise_left_shift_, 4=bitwise_right_shift_,`
/// `5=eq_, 6=ne_, 7=lt_, 8=le_, 9=gt_, 10=ge_, 11=logical_and_, 12=logical_or_, 13=logical_xor_,`
/// `14=atan2_, 15=fmod_, 16=remainder_, 17=copysign_, 18=nextafter_, 19=hypot_, 20=ldexp_, 21=xlogy_`.
#[no_mangle]
pub extern "C" fn fire_tensor_binary_ext_inplace(handle: u64, other: u64, op_code: i32) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        let o = get_tensor(other)?;
        match op_code {
            0 => t.bitwise_and_(&o),
            1 => t.bitwise_or_(&o),
            2 => t.bitwise_xor_(&o),
            3 => t.bitwise_left_shift_(&o),
            4 => t.bitwise_right_shift_(&o),
            5 => t.eq_(&o),
            6 => t.ne_(&o),
            7 => t.lt_(&o),
            8 => t.le_(&o),
            9 => t.gt_(&o),
            10 => t.ge_(&o),
            11 => t.logical_and_(&o),
            12 => t.logical_or_(&o),
            13 => t.logical_xor_(&o),
            14 => t.atan2_(&o),
            15 => t.fmod_(&o),
            16 => t.remainder_(&o),
            17 => t.copysign_(&o),
            18 => t.nextafter_(&o),
            19 => t.hypot_(&o),
            20 => t.ldexp_(&o),
            21 => t.xlogy_(&o),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown fire_tensor_binary_ext_inplace op_code {op_code} (expected 0..=21)"
            ))),
        }
    })
}

/// Dispatches extended scalar in-place ops on `handle`:
/// `0=bitwise_and_scalar_, 1=bitwise_or_scalar_, 2=bitwise_xor_scalar_,`
/// `3=bitwise_left_shift_scalar_, 4=bitwise_right_shift_scalar_,`
/// `5=eq_scalar_, 6=ne_scalar_, 7=lt_scalar_, 8=le_scalar_, 9=gt_scalar_, 10=ge_scalar_,`
/// `11=fmod_scalar_, 12=remainder_scalar_`.
#[no_mangle]
pub extern "C" fn fire_tensor_scalar_ext_inplace(
    handle: u64,
    op_code: i32,
    val_f64: f64,
    val_i64: i64,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        match op_code {
            0 => t.bitwise_and_scalar_(val_i64),
            1 => t.bitwise_or_scalar_(val_i64),
            2 => t.bitwise_xor_scalar_(val_i64),
            3 => t.bitwise_left_shift_scalar_(val_i64),
            4 => t.bitwise_right_shift_scalar_(val_i64),
            5 => t.eq_scalar_(val_f64),
            6 => t.ne_scalar_(val_f64),
            7 => t.lt_scalar_(val_f64),
            8 => t.le_scalar_(val_f64),
            9 => t.gt_scalar_(val_f64),
            10 => t.ge_scalar_(val_f64),
            11 => t.fmod_scalar_(val_f64),
            12 => t.remainder_scalar_(val_f64),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown fire_tensor_scalar_ext_inplace op_code {op_code} (expected 0..=12)"
            ))),
        }
    })
}

/// Dispatches extended BLAS in-place ops on `handle`:
/// `0=addmm_, 1=baddbmm_, 2=addmv_, 3=addbmm_, 4=addr_`.
#[no_mangle]
pub extern "C" fn fire_tensor_blas_ext_inplace(
    handle: u64,
    a: u64,
    b: u64,
    op_code: i32,
    beta: f64,
    alpha: f64,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        match op_code {
            0 => t.addmm_(&ta, &tb, beta, alpha),
            1 => t.baddbmm_(&ta, &tb, beta, alpha),
            2 => t.addmv_(&ta, &tb, beta, alpha),
            3 => t.addbmm_(&ta, &tb, beta, alpha),
            4 => t.addr_(&ta, &tb, beta, alpha),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown fire_tensor_blas_ext_inplace op_code {op_code} (expected 0..=4)"
            ))),
        }
    })
}

// ---------------------------------------------------------------------------
// 6. Wave 13 Ops: Math, Linalg, MoE Grouped GEMM, Fused LCE & NN (Groups 32–33)
// ---------------------------------------------------------------------------

/// Computes the outer product of two 1-D vectors (`torch.ger`).
#[no_mangle]
pub extern "C" fn fire_ger(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(ger(&get_tensor(a)?, &get_tensor(b)?)?))
}

/// Sorts elements along dimension 0 in ascending order (`torch.msort`).
#[no_mangle]
pub extern "C" fn fire_msort(x: u64) -> u64 {
    catch_handle(|| insert_tensor(msort(&get_tensor(x)?)?))
}

/// Renormalizes sub-tensors along `dim` whose `p`-norm exceeds `maxnorm` (`torch.renorm`).
#[no_mangle]
pub extern "C" fn fire_renorm(x: u64, p: f64, dim: i64, maxnorm: f64) -> u64 {
    catch_handle(|| {
        let d = i64_to_isize(dim, "dim")?;
        insert_tensor(renorm(&get_tensor(x)?, p, d, maxnorm)?)
    })
}

/// Applies elementwise hard shrinkage (`torch.nn.functional.hardshrink`).
#[no_mangle]
pub extern "C" fn fire_hardshrink(x: u64, lambd: f64) -> u64 {
    catch_handle(|| insert_tensor(hardshrink(&get_tensor(x)?, lambd)?))
}

/// Computes the Hermitian / symmetric PSD matrix square root (`torch.linalg.matrix_sqrth`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_sqrth(a: u64) -> u64 {
    catch_handle(|| insert_tensor(matrix_sqrth(&get_tensor(a)?)?))
}

/// Computes grouped matrix multiplication (`torch.nn.functional.grouped_mm`).
/// Pass `0` for optional `offs` / `bias`, and `< 0` for `out_dtype_code` to infer output dtype.
#[no_mangle]
pub extern "C" fn fire_grouped_mm(
    mat_a: u64,
    mat_b: u64,
    offs: u64,
    bias: u64,
    out_dtype_code: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(mat_a)?;
        let tb = get_tensor(mat_b)?;
        let toffs = get_opt_tensor(offs)?;
        let tbias = get_opt_tensor(bias)?;
        let out_dt = if out_dtype_code < 0 {
            None
        } else {
            Some(decode_dtype(out_dtype_code)?)
        };
        insert_tensor(grouped_mm(
            &ta,
            &tb,
            toffs.as_ref(),
            tbias.as_ref(),
            out_dt,
        )?)
    })
}

/// Computes scaled grouped matrix multiplication (`torch._scaled_grouped_mm`).
/// Pass `0` for optional `offs` / `bias`, and `< 0` for `out_dtype_code` to infer output dtype.
#[no_mangle]
pub extern "C" fn fire_scaled_grouped_mm(
    mat_a: u64,
    mat_b: u64,
    scale_a: u64,
    scale_b: u64,
    offs: u64,
    bias: u64,
    out_dtype_code: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(mat_a)?;
        let tb = get_tensor(mat_b)?;
        let tsa = get_tensor(scale_a)?;
        let tsb = get_tensor(scale_b)?;
        let toffs = get_opt_tensor(offs)?;
        let tbias = get_opt_tensor(bias)?;
        let out_dt = if out_dtype_code < 0 {
            None
        } else {
            Some(decode_dtype(out_dtype_code)?)
        };
        insert_tensor(scaled_grouped_mm(
            &ta,
            &tb,
            &tsa,
            &tsb,
            toffs.as_ref(),
            tbias.as_ref(),
            out_dt,
        )?)
    })
}

/// Computes memory-saving chunked `Linear + CrossEntropy` loss.
/// Pass `0` for optional `bias`, `has_ignore != 0` to apply `ignore_index`, and
/// `reduction_code`: `0=mean, 1=sum, 2=none`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_linear_cross_entropy(
    x: u64,
    weight: u64,
    bias: u64,
    targets: u64,
    has_ignore: i32,
    ignore_index: i64,
    label_smoothing: f64,
    reduction_code: i32,
    chunk_size: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let tt = get_tensor(targets)?;
        let reduction = decode_lce_reduction(reduction_code)?;
        let loss_mod = LinearCrossEntropyLoss::new(
            (has_ignore != 0).then_some(ignore_index),
            label_smoothing,
            reduction,
            chunk_size,
        )?;
        insert_tensor(loss_mod.forward(&tx, &tw, tb.as_ref(), &tt)?)
    })
}

/// Computes extended 2D max pooling with `dilation` and `ceil_mode`, writing the argmax index
/// tensor handle into `*out_indices` when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or an aligned, writable pointer to one `u64` (may be uninitialized).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_max_pool2d_with_indices(
    x: u64,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    ceil_mode: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        if !out_indices.is_null() {
            validate_out_ptr(out_indices, 1, "out_indices")?;
        }
        let (vals, idxs) = get_tensor(x)?.max_pool2d_ext(
            [kh, kw],
            [sh, sw],
            [ph, pw],
            [dh, dw],
            ceil_mode != 0,
        )?;
        let val_h = insert_tensor(vals)?;
        if !out_indices.is_null() {
            match insert_tensor(idxs) {
                Ok(idx_h) => {
                    // SAFETY: `out_indices` was validated non-null and aligned above; caller
                    // guarantees writability for one `u64`.
                    unsafe { write_out_scalar(out_indices, idx_h) };
                }
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    return Err(err);
                }
            }
        }
        Ok(val_h)
    })
}

/// Applies channel-wise self-normalizing SELU alpha dropout (`torch.nn.functional.feature_alpha_dropout`).
#[no_mangle]
pub extern "C" fn fire_feature_alpha_dropout(x: u64, p: f64, training: i32) -> u64 {
    catch_handle(|| insert_tensor(feature_alpha_dropout(&get_tensor(x)?, p, training != 0)?))
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use fire_types::DType;

    use super::*;
    use crate::high_priority_api::fire_hook_remove_and_free;
    use crate::tensor_api::{fire_tensor_free, fire_tensor_set_requires_grad};

    #[test]
    fn test_dtype_is_signed_and_iinfo_u64() {
        for code in 0..=16 {
            let signed = fire_dtype_is_signed(code);
            let expected = i32::from(!matches!(code, 5 | 6 | 14 | 15 | 16));
            assert_eq!(signed, expected, "dtype code {code}");
        }
        assert_eq!(fire_dtype_is_signed(99), -1);

        let mut bits = MaybeUninit::<i32>::uninit();
        let mut min_v = MaybeUninit::<i64>::uninit();
        let mut max_v = MaybeUninit::<u64>::uninit();
        let mut is_signed = MaybeUninit::<i32>::uninit();
        // SAFETY: Output pointers point to aligned writable `MaybeUninit` slots.
        let st = unsafe {
            fire_iinfo_u64(
                16,
                bits.as_mut_ptr(),
                min_v.as_mut_ptr(),
                max_v.as_mut_ptr(),
                is_signed.as_mut_ptr(),
            )
        };
        assert_eq!(st, 0);
        // SAFETY: `fire_iinfo_u64` returned 0 after writing all four output slots.
        unsafe {
            assert_eq!(bits.assume_init(), 64);
            assert_eq!(min_v.assume_init(), 0);
            assert_eq!(max_v.assume_init(), u64::MAX);
            assert_eq!(is_signed.assume_init(), 0);
        }

        // Non-integer dtype rejected cleanly.
        // SAFETY: Output pointers are valid writable slots.
        let st_err = unsafe {
            fire_iinfo_u64(
                0,
                bits.as_mut_ptr(),
                min_v.as_mut_ptr(),
                max_v.as_mut_ptr(),
                is_signed.as_mut_ptr(),
            )
        };
        assert_eq!(st_err, -1);
    }

    #[test]
    fn test_new_int_dtypes_from_copy_and_short() {
        let dims = [3usize];
        let i16_in = [i16::MIN, -7, i16::MAX];
        // SAFETY: `i16_in` and `dims` are valid readable arrays.
        let h_i16 = unsafe { fire_tensor_from_i16(i16_in.as_ptr(), 3, dims.as_ptr(), 1, 0) };
        assert_ne!(h_i16, 0);
        let mut i16_out = [MaybeUninit::<i16>::uninit(); 3];
        // SAFETY: `i16_out` has capacity 3 aligned `i16` elements.
        let n_i16 = unsafe { fire_tensor_copy_i16(h_i16, i16_out.as_mut_ptr().cast(), 3) };
        assert_eq!(n_i16, 3);
        // SAFETY: All 3 elements were initialized by `fire_tensor_copy_i16`.
        let i16_got: Vec<i16> = i16_out.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(i16_got, i16_in);
        assert_eq!(fire_tensor_free(h_i16), 0);

        let u64_in = [0u64, 1u64 << 60, u64::MAX];
        // SAFETY: `u64_in` and `dims` are valid readable arrays.
        let h_u64 = unsafe { fire_tensor_from_u64(u64_in.as_ptr(), 3, dims.as_ptr(), 1, 0) };
        assert_ne!(h_u64, 0);
        let mut u64_out = [MaybeUninit::<u64>::uninit(); 3];
        // SAFETY: `u64_out` has capacity 3 aligned `u64` elements.
        let n_u64 = unsafe { fire_tensor_copy_u64(h_u64, u64_out.as_mut_ptr().cast(), 3) };
        assert_eq!(n_u64, 3);
        // SAFETY: All 3 elements were initialized by `fire_tensor_copy_u64`.
        let u64_got: Vec<u64> = u64_out.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(u64_got, u64_in);

        let h_short = fire_tensor_short(h_u64);
        assert_ne!(h_short, 0);
        assert_eq!(get_tensor(h_short).unwrap().dtype(), DType::I16);
        assert_eq!(fire_tensor_free(h_u64), 0);
        assert_eq!(fire_tensor_free(h_short), 0);
    }

    unsafe extern "C" fn test_post_acc_cb(leaf_h: u64, ctx: *mut c_void) -> i32 {
        if leaf_h == 0 || ctx.is_null() {
            return -1;
        }
        // SAFETY: Test passes a valid `&AtomicUsize` pointer alive for the test duration.
        let calls = unsafe { &*(ctx as *const AtomicUsize) };
        calls.fetch_add(1, Ordering::SeqCst);
        let has_grad = get_tensor(leaf_h).ok().and_then(|t| t.grad()).is_some();
        if has_grad {
            0
        } else {
            1
        }
    }

    unsafe extern "C" fn test_free_ctx(ctx: *mut c_void) {
        if !ctx.is_null() {
            // SAFETY: Test passes a valid `&AtomicUsize` pointer alive for the test duration.
            let freed = unsafe { &*(ctx as *const AtomicUsize) };
            freed.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn test_retain_grad_post_accumulate_hook_and_view_mutators() {
        let t = Tensor::from_f32(&[2.0, -3.0], &[2], fire_types::Device::Cpu).unwrap();
        let hx = insert_tensor(t).unwrap();
        assert_eq!(fire_tensor_set_requires_grad(hx, 1), 0);

        let calls = AtomicUsize::new(0);
        let ctx_ptr = (&calls as *const AtomicUsize as *mut AtomicUsize).cast::<c_void>();
        // SAFETY: `test_post_acc_cb` and `ctx_ptr` remain valid throughout backward.
        let hook_h = unsafe {
            fire_tensor_register_post_accumulate_grad_hook(
                hx,
                Some(test_post_acc_cb),
                ctx_ptr,
                None,
            )
        };
        assert_ne!(hook_h, 0);

        let x = get_tensor(hx).unwrap();
        let y = x.mul(&x).unwrap();
        let hy = insert_tensor(y).unwrap();
        assert_eq!(fire_tensor_retains_grad(hy), 0);
        assert_eq!(fire_tensor_retain_grad(hy), 0);
        assert_eq!(fire_tensor_retains_grad(hy), 1);

        // Non-leaf hook registration fails and MUST NOT invoke `free_ctx`.
        let freed = AtomicUsize::new(0);
        let free_ptr = (&freed as *const AtomicUsize as *mut AtomicUsize).cast::<c_void>();
        // SAFETY: Valid callback & context pointers.
        let bad_hook = unsafe {
            fire_tensor_register_post_accumulate_grad_hook(
                hy,
                Some(test_post_acc_cb),
                free_ptr,
                Some(test_free_ctx),
            )
        };
        assert_eq!(bad_hook, 0);
        assert_eq!(freed.load(Ordering::SeqCst), 0);

        get_tensor(hy)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(get_tensor(hy).unwrap().grad().is_some());

        assert_eq!(fire_hook_remove_and_free(hook_h), 0);
        assert_eq!(fire_tensor_free(hy), 0);
        assert_eq!(fire_tensor_free(hx), 0);

        // View mutator updates handle in place.
        let hm = insert_tensor(
            Tensor::from_f32(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[2, 3],
                fire_types::Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fire_tensor_t_inplace(hm), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[3, 2]);
        assert_eq!(fire_tensor_unsqueeze_inplace(hm, 0), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[1, 3, 2]);
        assert_eq!(fire_tensor_squeeze_inplace(hm, 1, 0), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[3, 2]);
        assert_eq!(fire_tensor_transpose_inplace(hm, 0, 1), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[2, 3]);
        assert_eq!(fire_tensor_swapaxes_inplace(hm, 0, 1), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[3, 2]);
        assert_eq!(fire_tensor_swapdims_inplace(hm, 0, 1), 0);
        assert_eq!(get_tensor(hm).unwrap().dims(), &[2, 3]);
        assert_eq!(fire_tensor_free(hm), 0);
        assert_eq!(fire_tensor_t_inplace(hm), -1);
    }

    #[test]
    fn test_post_accumulate_hook_drop_reaps_registry_and_avoids_reentrant_deadlock() {
        let leaf = Tensor::from_f32(&[1.0, 2.0], &[2], fire_types::Device::Cpu).unwrap();
        let hx = insert_tensor(leaf).unwrap();
        assert_eq!(fire_tensor_set_requires_grad(hx, 1), 0);

        // Companion tensor freed from inside `free_ctx` during `fire_tensor_free(hx)` to verify
        // zero self-deadlock on `registry().tensors` and automatic `registry().hooks` cleanup.
        let companion =
            insert_tensor(Tensor::from_f32(&[7.0], &[1], fire_types::Device::Cpu).unwrap())
                .unwrap();
        struct DropReenterCtx {
            companion_handle: AtomicU64,
            freed_count: AtomicUsize,
        }
        unsafe extern "C" fn reentrant_free_ctx(ctx: *mut c_void) {
            if !ctx.is_null() {
                // SAFETY: `ctx` points to `drop_ctx` alive for the entire test.
                let state = unsafe { &*(ctx as *const DropReenterCtx) };
                state.freed_count.fetch_add(1, Ordering::SeqCst);
                let other = state.companion_handle.swap(0, Ordering::AcqRel);
                if other != 0 {
                    let _ = fire_tensor_free(other);
                }
            }
        }
        let drop_ctx = DropReenterCtx {
            companion_handle: AtomicU64::new(companion),
            freed_count: AtomicUsize::new(0),
        };
        let drop_ctx_ptr =
            (&drop_ctx as *const DropReenterCtx as *mut DropReenterCtx).cast::<c_void>();

        // SAFETY: Valid callback & destructor pointers kept alive past tensor drop.
        let hook_h = unsafe {
            fire_tensor_register_post_accumulate_grad_hook(
                hx,
                Some(test_post_acc_cb),
                drop_ctx_ptr,
                Some(reentrant_free_ctx),
            )
        };
        assert_ne!(hook_h, 0);

        // Free leaf WITHOUT calling `fire_hook_remove_and_free(hook_h)`:
        // - Must NOT deadlock when `reentrant_free_ctx` calls `fire_tensor_free(companion)`.
        // - Must remove `hook_h` from `registry().hooks` so no entry leaks.
        assert_eq!(fire_tensor_free(hx), 0);
        assert_eq!(drop_ctx.freed_count.load(Ordering::SeqCst), 1);
        assert_eq!(drop_ctx.companion_handle.load(Ordering::Acquire), 0);
        assert!(get_tensor(companion).is_err());
        assert!(crate::handles::take_hook(hook_h).unwrap().is_none());
    }

    #[test]
    fn test_wave13_ops_pin_memory_and_max_pool2d_with_indices() {
        let hx = insert_tensor(
            Tensor::from_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[1, 1, 2, 2],
                fire_types::Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fire_tensor_is_pinned(hx), 0);
        let hp = fire_tensor_pin_memory(hx);
        assert_ne!(hp, 0);
        assert_eq!(fire_tensor_is_pinned(hp), 1);
        assert_eq!(fire_tensor_free(hp), 0);

        let mut idx_h = MaybeUninit::<u64>::uninit();
        // SAFETY: `idx_h` is an aligned writable `MaybeUninit<u64>`.
        let val_h = unsafe {
            fire_max_pool2d_with_indices(hx, 2, 2, 2, 2, 0, 0, 1, 1, 0, idx_h.as_mut_ptr())
        };
        assert_ne!(val_h, 0);
        // SAFETY: `fire_max_pool2d_with_indices` wrote `idx_h` on success.
        let idx_h = unsafe { idx_h.assume_init() };
        assert_ne!(idx_h, 0);
        assert_eq!(get_tensor(val_h).unwrap().to_f32_vec().unwrap(), vec![4.0]);
        assert_eq!(get_tensor(idx_h).unwrap().to_i32_vec().unwrap(), vec![3]);
        assert_eq!(fire_tensor_free(val_h), 0);
        assert_eq!(fire_tensor_free(idx_h), 0);
        assert_eq!(fire_tensor_free(hx), 0);

        // Split with sizes on uninitialized out_handles buffer.
        let hs = insert_tensor(
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], fire_types::Device::Cpu).unwrap(),
        )
        .unwrap();
        let splits = [2usize, 0, 3];
        let mut out_hs = [MaybeUninit::<u64>::uninit(); 3];
        // SAFETY: `splits` is readable for 3 elements and `out_hs` is writable for 3 `u64`s.
        let n_parts = unsafe {
            fire_tensor_split_with_sizes(hs, splits.as_ptr(), 3, 0, out_hs.as_mut_ptr().cast(), 3)
        };
        assert_eq!(n_parts, 3);
        // SAFETY: All 3 handles were written by `fire_tensor_split_with_sizes`.
        for slot in &out_hs {
            let h = unsafe { slot.assume_init() };
            assert_ne!(h, 0);
            assert_eq!(fire_tensor_free(h), 0);
        }
        assert_eq!(fire_tensor_free(hs), 0);

        // Null pointer sanity check on `fire_iinfo_u64`.
        // SAFETY: Null pointers are explicitly validated and rejected by `fire_iinfo_u64`.
        assert_eq!(
            unsafe {
                fire_iinfo_u64(
                    13,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            -1
        );
    }
}
