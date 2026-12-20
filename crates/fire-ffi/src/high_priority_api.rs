//! Wave 7 High-Priority C-ABI entrypoints (`finfo`/`iinfo`, `empty_like`, extended math, scans,
//! transforms, views, `einsum`, set ops, scatter & advanced indexing, FP8 `scaled_mm` &
//! `Float8Linear`, higher-order autograd, tensor hooks, custom `Function`, `foreach_*`, and ROCm).

use std::ffi::c_void;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use fire_backend::rocm::{rocm_device_count, rocm_is_available};
use fire_nn::fp8_linear::Float8Linear;
use fire_tensor::autograd::grad_ext;
use fire_tensor::custom_fn::{
    apply_custom_function_multi_output, CustomMultiOutputBackwardCallback,
};
use fire_tensor::ops::foreach::{
    foreach_abs, foreach_abs_, foreach_add_list, foreach_add_list_, foreach_add_scalar,
    foreach_add_scalar_, foreach_clamp_max, foreach_clamp_max_, foreach_clamp_min,
    foreach_clamp_min_, foreach_copy_, foreach_div_list, foreach_div_list_, foreach_div_scalar,
    foreach_div_scalar_, foreach_lerp_list, foreach_lerp_list_, foreach_lerp_scalar,
    foreach_lerp_scalar_, foreach_mul_list, foreach_mul_list_, foreach_mul_scalar,
    foreach_mul_scalar_, foreach_neg, foreach_neg_, foreach_norm, foreach_reciprocal,
    foreach_reciprocal_, foreach_sqrt, foreach_sqrt_, foreach_sub_list, foreach_sub_list_,
    foreach_zero_,
};
use fire_tensor::Tensor;
use fire_types::{finfo, iinfo, DType, Device, FireError, FireResult};

use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_float8_linear, insert_hook, insert_tensor, read_cstr, read_slice, remove_float8_linear,
    remove_tensor, take_hook, take_tensor, with_float8_linear, write_slice,
};

/// C callback invoked when a registered tensor backward hook executes.
///
/// Receives a borrowed gradient tensor handle (valid only during the callback) and opaque `ctx`.
/// Returns `0` to leave the gradient unchanged, or an owned tensor handle transferred to Fire.
pub type TensorHookCallback = unsafe extern "C" fn(grad_handle: u64, ctx: *mut c_void) -> u64;

/// C callback invoked during backward of a custom `autograd.Function`.
///
/// Receives `n_out` borrowed gradient output handles in `grad_out_ptr[0..n_out]` and writes `n_in`
/// owned gradient input handles (or `0` for `None`) into `grad_in_out_ptr[0..n_in]`. Returns `0`
/// on success or non-zero on error.
pub type CustomBwdCallback = unsafe extern "C" fn(
    grad_out_ptr: *const u64,
    n_out: usize,
    grad_in_out_ptr: *mut u64,
    n_in: usize,
    ctx: *mut c_void,
) -> i32;

/// Sentinel returned by [`TensorHookCallback`] to signal a foreign exception and abort backward.
pub const HOOK_ERROR_SENTINEL: u64 = u64::MAX;

/// C destructor invoked once when an opaque foreign callback `ctx` is no longer referenced.
pub type DropCallback = unsafe extern "C" fn(ctx: *mut c_void);

struct ArmedCallbackCtx {
    ctx: *mut c_void,
    drop_cb: Option<DropCallback>,
    armed: Arc<AtomicBool>,
}

// SAFETY: Foreign callback context tokens (e.g. integer registry tokens cast to `*mut c_void`)
// are never dereferenced by Rust and are only passed back to the caller's C callbacks.
unsafe impl Send for ArmedCallbackCtx {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for ArmedCallbackCtx {}

impl Drop for ArmedCallbackCtx {
    fn drop(&mut self) {
        if self.armed.load(Ordering::Acquire) {
            if let Some(drop_fn) = self.drop_cb {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: Armed only after registration succeeded; invokes `drop_fn(ctx)` once.
                    unsafe { drop_fn(self.ctx) };
                }));
            }
        }
    }
}

struct TempHandleGuard(Vec<u64>);

impl Drop for TempHandleGuard {
    fn drop(&mut self) {
        for h in self.0.drain(..) {
            let _ = remove_tensor(h);
        }
    }
}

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

fn extract_scalar_f32(t: &Tensor, name: &str) -> FireResult<f32> {
    if t.numel() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{name} must be a 1-element scalar tensor, got shape {}",
            t.shape()
        )));
    }
    if t.device() == Device::Meta {
        return Ok(1.0f32);
    }
    t.item_f32()
}

// ---------------------------------------------------------------------------
// ROCm Runtime Discovery Probes
// ---------------------------------------------------------------------------

/// Returns `1` if a live ROCm HIP runtime and at least one AMD GPU are available, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_rocm_is_available() -> i32 {
    catch_i32(|| Ok(i32::from(rocm_is_available())))
}

/// Returns the number of discovered ROCm devices (`0` if unavailable), or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_rocm_device_count() -> i64 {
    catch_i64(|| Ok(rocm_device_count() as i64))
}

// ---------------------------------------------------------------------------
// Numeric Limits (`finfo` / `iinfo`), `empty_like`, FP8 `scaled_mm` & `Float8Linear`
// ---------------------------------------------------------------------------

/// Writes floating-point limits matching `torch.finfo(dtype)` into the output pointers.
///
/// # Safety
/// All `out_*` pointers must be non-null and writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_finfo(
    dtype_code: i32,
    out_bits: *mut i32,
    out_eps: *mut f64,
    out_max: *mut f64,
    out_min: *mut f64,
    out_tiny: *mut f64,
    out_smallest_normal: *mut f64,
    out_resolution: *mut f64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees output pointers are writable; `write_slice` rejects null.
        let bits_slot = unsafe { write_slice(out_bits, 1, "out_bits")? };
        // SAFETY: See above.
        let eps_slot = unsafe { write_slice(out_eps, 1, "out_eps")? };
        // SAFETY: See above.
        let max_slot = unsafe { write_slice(out_max, 1, "out_max")? };
        // SAFETY: See above.
        let min_slot = unsafe { write_slice(out_min, 1, "out_min")? };
        // SAFETY: See above.
        let tiny_slot = unsafe { write_slice(out_tiny, 1, "out_tiny")? };
        // SAFETY: See above.
        let sn_slot = unsafe { write_slice(out_smallest_normal, 1, "out_smallest_normal")? };
        // SAFETY: See above.
        let res_slot = unsafe { write_slice(out_resolution, 1, "out_resolution")? };

        let dt = decode_dtype(dtype_code)?;
        let info = finfo(dt)?;
        bits_slot[0] = i32::from(info.bits);
        eps_slot[0] = info.eps;
        max_slot[0] = info.max;
        min_slot[0] = info.min;
        tiny_slot[0] = info.tiny;
        sn_slot[0] = info.smallest_normal;
        res_slot[0] = info.resolution;
        Ok(())
    })
}

/// Writes integer limits matching `torch.iinfo(dtype)` into the output pointers.
///
/// # Safety
/// All `out_*` pointers must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn fire_iinfo(
    dtype_code: i32,
    out_bits: *mut i32,
    out_min: *mut i64,
    out_max: *mut i64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees output pointers are writable; `write_slice` rejects null.
        let bits_slot = unsafe { write_slice(out_bits, 1, "out_bits")? };
        // SAFETY: See above.
        let min_slot = unsafe { write_slice(out_min, 1, "out_min")? };
        // SAFETY: See above.
        let max_slot = unsafe { write_slice(out_max, 1, "out_max")? };

        let dt = decode_dtype(dtype_code)?;
        let info = iinfo(dt)?;
        let min_i64 = i64::try_from(info.min)
            .map_err(|_| FireError::InvalidArgument("iinfo min overflows i64".into()))?;
        let max_i64 = i64::try_from(info.max)
            .map_err(|_| FireError::InvalidArgument("iinfo max overflows i64".into()))?;
        bits_slot[0] = i32::from(info.bits);
        min_slot[0] = min_i64;
        max_slot[0] = max_i64;
        Ok(())
    })
}

/// Allocates a contiguous tensor matching `handle`'s shape, with optional `dtype` / `device`
/// overrides (pass `< 0` to inherit from `handle`).
#[no_mangle]
pub extern "C" fn fire_tensor_empty_like(handle: u64, dtype_code: i32, device_code: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let dt_opt = if dtype_code < 0 {
            None
        } else {
            Some(decode_dtype(dtype_code)?)
        };
        let dev_opt = if device_code < 0 {
            None
        } else {
            Some(decode_device(device_code)?)
        };
        insert_tensor(t.empty_like(dt_opt, dev_opt)?)
    })
}

/// Executes FP8 scaled matrix multiplication `((a * scale_a) @ (b * scale_b)) + bias`.
///
/// `scale_a` and `scale_b` are 1-element scalar tensor handles; `bias == 0` disables bias.
#[no_mangle]
pub extern "C" fn fire_scaled_mm(
    a: u64,
    b: u64,
    scale_a: u64,
    scale_b: u64,
    bias: u64,
    out_dtype: i32,
    use_fast_accum: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let tsa = get_tensor(scale_a)?;
        let tsb = get_tensor(scale_b)?;
        let bias_opt = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        let dt = decode_dtype(out_dtype)?;
        let out = if matches!(ta.device(), Device::Cuda(_))
            && tb.device() == ta.device()
            && tsa.device() == ta.device()
            && tsb.device() == ta.device()
            && tsa.dtype() == DType::F32
            && tsb.dtype() == DType::F32
            && tsa.numel() == 1
            && tsb.numel() == 1
            && bias_opt
                .as_ref()
                .is_none_or(|bi| bi.device() == ta.device())
        {
            ta.scaled_mm_device_scales(&tb, &tsa, &tsb, bias_opt.as_ref(), dt, use_fast_accum != 0)?
        } else {
            let sa = extract_scalar_f32(&tsa, "scale_a")?;
            let sb = extract_scalar_f32(&tsb, "scale_b")?;
            Tensor::scaled_mm(&ta, &tb, sa, sb, bias_opt.as_ref(), dt, use_fast_accum != 0)?
        };
        insert_tensor(out)
    })
}

/// Creates a new `Float8Linear` module with deterministic initialization on `device`.
#[no_mangle]
pub extern "C" fn fire_float8_linear_new(
    in_f: usize,
    out_f: usize,
    has_bias: i32,
    seed: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let fl = Float8Linear::new(in_f, out_f, has_bias != 0, seed, dev)?;
        insert_float8_linear(fl)
    })
}

/// Constructs a `Float8Linear` sharing existing `weight` and optional `bias` (`0` = none) tensors.
#[no_mangle]
pub extern "C" fn fire_float8_linear_from_linear(weight: u64, bias: u64) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        let fl = Float8Linear::from_tensors(tw, tb)?;
        insert_float8_linear(fl)
    })
}

/// Runs dynamic FP8 forward projection through a `Float8Linear` handle.
#[no_mangle]
pub extern "C" fn fire_float8_linear_forward(fl: u64, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = with_float8_linear(fl, |lin| lin.forward(&tx))?;
        insert_tensor(out)
    })
}

/// Returns a new tensor handle aliasing `fl`'s master weight tensor.
#[no_mangle]
pub extern "C" fn fire_float8_linear_weight(fl: u64) -> u64 {
    catch_handle(|| {
        let w = with_float8_linear(fl, |lin| Ok(lin.weight().clone()))?;
        insert_tensor(w)
    })
}

/// Returns a new tensor handle aliasing `fl`'s optional bias tensor, or `0` with no error if absent.
#[no_mangle]
pub extern "C" fn fire_float8_linear_bias(fl: u64) -> u64 {
    catch_handle(|| {
        let b_opt = with_float8_linear(fl, |lin| Ok(lin.bias().cloned()))?;
        match b_opt {
            Some(b) => insert_tensor(b),
            None => Ok(0),
        }
    })
}

/// Releases a `Float8Linear` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_float8_linear_free(fl: u64) -> i32 {
    catch_status(|| remove_float8_linear(fl))
}

// ---------------------------------------------------------------------------
// Extended Unary, Binary, Ternary Math & `nan_to_num`
// ---------------------------------------------------------------------------

/// Executes a Wave 7 High-Priority differentiable unary math operation.
///
/// Op codes: `0=asin, 1=acos, 2=atan, 3=sinh, 4=cosh, 5=erf, 6=erfc, 7=expm1, 8=log1p, 9=floor,
/// 10=ceil, 11=round, 12=trunc, 13=sign`.
#[no_mangle]
pub extern "C" fn fire_tensor_unary_hp(op_code: i32, handle: u64) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let out = match op_code {
            0 => t.asin()?,
            1 => t.acos()?,
            2 => t.atan()?,
            3 => t.sinh()?,
            4 => t.cosh()?,
            5 => t.erf()?,
            6 => t.erfc()?,
            7 => t.expm1()?,
            8 => t.log1p()?,
            9 => t.floor()?,
            10 => t.ceil()?,
            11 => t.round()?,
            12 => t.trunc()?,
            13 => t.sign()?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown HP unary op code {op_code} (expected 0..=13)"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Elementwise `atan2(y, x)` matching `torch.atan2`.
#[no_mangle]
pub extern "C" fn fire_tensor_atan2(y: u64, x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(y)?.atan2(&get_tensor(x)?)?))
}

/// Elementwise C-style floating-point remainder `fmod(a, b)` matching `torch.fmod`.
#[no_mangle]
pub extern "C" fn fire_tensor_fmod(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.fmod(&get_tensor(b)?)?))
}

/// Elementwise Python-style floored remainder `remainder(a, b)` matching `torch.remainder`.
#[no_mangle]
pub extern "C" fn fire_tensor_remainder(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.remainder(&get_tensor(b)?)?))
}

/// Out-of-place scalar linear interpolation `lerp(start, end, weight)`.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_scalar(start: u64, end: u64, weight: f64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(start)?.lerp_scalar(&get_tensor(end)?, weight)?))
}

/// Out-of-place tensor-weighted linear interpolation `lerp(start, end, weight)`.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_tensor(start: u64, end: u64, weight: u64) -> u64 {
    catch_handle(|| {
        let ts = get_tensor(start)?;
        let te = get_tensor(end)?;
        let tw = get_tensor(weight)?;
        insert_tensor(ts.lerp_tensor(&te, &tw)?)
    })
}

/// In-place scalar linear interpolation `start.lerp_(end, weight)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_scalar_(start: u64, end: u64, weight: f64) -> i32 {
    catch_status(|| get_tensor(start)?.lerp_scalar_(&get_tensor(end)?, weight))
}

/// In-place tensor-weighted linear interpolation `start.lerp_(end, weight)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_lerp_tensor_(start: u64, end: u64, weight: u64) -> i32 {
    catch_status(|| {
        let ts = get_tensor(start)?;
        let te = get_tensor(end)?;
        let tw = get_tensor(weight)?;
        ts.lerp_tensor_(&te, &tw)
    })
}

/// Replaces `NaN`, `+Inf`, and `-Inf` with custom or dtype-default values (`torch.nan_to_num`).
#[no_mangle]
pub extern "C" fn fire_tensor_nan_to_num(
    handle: u64,
    has_nan: i32,
    nan: f64,
    has_posinf: i32,
    posinf: f64,
    has_neginf: i32,
    neginf: f64,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        if !t.dtype().is_floating_point() {
            return insert_tensor(t.nan_to_num(0.0, 0.0, 0.0)?);
        }
        let limits = finfo(t.dtype())?;
        let nan_v = if has_nan != 0 { nan } else { 0.0 };
        let pos_v = if has_posinf != 0 { posinf } else { limits.max };
        let neg_v = if has_neginf != 0 { neginf } else { limits.min };
        insert_tensor(t.nan_to_num(nan_v, pos_v, neg_v)?)
    })
}

// ---------------------------------------------------------------------------
// Scans, Transforms, Views, General `einsum`, and Set Ops
// ---------------------------------------------------------------------------

/// Cumulative sum along `dim` matching `torch.cumsum`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumsum(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.cumsum(dim)?))
}

/// Cumulative product along `dim` matching `torch.cumprod`.
#[no_mangle]
pub extern "C" fn fire_tensor_cumprod(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.cumprod(dim)?))
}

/// Circularly shifts elements along `dims[0..n_dims]` (or flattened if `n_dims == 0`).
///
/// # Safety
/// - `shifts` must be readable for `n_shifts` elements when `n_shifts > 0`.
/// - `dims` must be readable for `n_dims` elements when `n_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_roll(
    handle: u64,
    shifts: *const isize,
    n_shifts: usize,
    dims: *const isize,
    n_dims: usize,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `shifts` is readable for `n_shifts` elements; `read_slice` checks null.
        let shift_slice = unsafe { read_slice(shifts, n_shifts, "shifts")? };
        let dims_opt = if n_dims == 0 {
            None
        } else {
            // SAFETY: `n_dims > 0`; `read_slice` validates non-null.
            Some(unsafe { read_slice(dims, n_dims, "dims")? })
        };
        insert_tensor(t.roll(shift_slice, dims_opt)?)
    })
}

/// Reverses elements along dimensions `dims[0..n_dims]` matching `torch.flip`.
///
/// # Safety
/// `dims` must be readable for `n_dims` elements when `n_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_flip(handle: u64, dims: *const isize, n_dims: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `dims` is readable for `n_dims` elements; `read_slice` checks null.
        let dim_slice = unsafe { read_slice(dims, n_dims, "dims")? };
        insert_tensor(t.flip(dim_slice)?)
    })
}

/// Repeats `handle` along each dimension according to `repeats[0..n]` matching `Tensor.repeat`.
///
/// # Safety
/// `repeats` must be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_repeat(handle: u64, repeats: *const usize, n: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `repeats` is readable for `n` elements; `read_slice` checks null.
        let rep_slice = unsafe { read_slice(repeats, n, "repeats")? };
        insert_tensor(t.repeat(rep_slice)?)
    })
}

/// Tiles `handle` according to `reps[0..n]` matching `torch.tile`.
///
/// # Safety
/// `reps` must be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_tile(handle: u64, reps: *const usize, n: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `reps` is readable for `n` elements; `read_slice` checks null.
        let rep_slice = unsafe { read_slice(reps, n, "reps")? };
        insert_tensor(t.tile(rep_slice)?)
    })
}

/// Moves dimensions at `src[0..n]` to positions `dst[0..n]` (zero-copy view) matching `torch.movedim`.
///
/// # Safety
/// `src` and `dst` must each be readable for `n` elements when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_movedim(
    handle: u64,
    src: *const isize,
    dst: *const isize,
    n: usize,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        // SAFETY: Caller guarantees `src` and `dst` are readable for `n` elements; `read_slice` checks null.
        let src_slice = unsafe { read_slice(src, n, "src")? };
        // SAFETY: See above.
        let dst_slice = unsafe { read_slice(dst, n, "dst")? };
        insert_tensor(t.movedim(src_slice, dst_slice)?)
    })
}

/// Extracts a 1D diagonal from a 2D matrix or builds a 2D diagonal matrix from a 1D vector.
#[no_mangle]
pub extern "C" fn fire_tensor_diag(handle: u64, diagonal: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.diag(diagonal)?))
}

/// Returns a zero-copy strided view of the `(dim1, dim2)` diagonal at `offset`.
#[no_mangle]
pub extern "C" fn fire_tensor_diagonal(
    handle: u64,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.diagonal(offset, dim1, dim2)?))
}

/// Computes the sum of the main diagonal of a 2D matrix matching `torch.trace`.
#[no_mangle]
pub extern "C" fn fire_tensor_trace(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.trace()?))
}

/// Evaluates general differentiable Einstein summation matching `torch.einsum`.
///
/// # Safety
/// - `eq` must be a valid NUL-terminated UTF-8 C string.
/// - `ops` must be readable for `n_ops` handles when `n_ops > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_einsum(eq: *const c_char, ops: *const u64, n_ops: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `eq` is a valid NUL-terminated UTF-8 string; `read_cstr` checks null.
        let equation = unsafe { read_cstr(eq, "eq")? };
        // SAFETY: Caller guarantees `ops` is readable for `n_ops` handles; `read_slice` checks null.
        let tensors = unsafe { collect_tensors(ops, n_ops, "ops")? };
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(Tensor::einsum(equation, &refs)?)
    })
}

/// One-hot encodes integer class indices into an `I64` tensor (`num_classes == -1` infers `max + 1`).
#[no_mangle]
pub extern "C" fn fire_tensor_one_hot(handle: u64, num_classes: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.one_hot(num_classes)?))
}

/// Returns a 2D `I64` tensor `[N, ndim]` of coordinates of all nonzero elements.
#[no_mangle]
pub extern "C" fn fire_tensor_nonzero(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.nonzero()?))
}

/// Computes unique elements of `handle`, optionally writing `inverse` and `counts` handles.
///
/// # Safety
/// - When `return_inverse != 0`, `out_inv` must be non-null and writable.
/// - When `return_counts != 0`, `out_cnt` must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_unique(
    handle: u64,
    sorted: i32,
    return_inverse: i32,
    return_counts: i32,
    out_inv: *mut u64,
    out_cnt: *mut u64,
) -> u64 {
    catch_handle(|| {
        let want_inv = return_inverse != 0;
        let want_cnt = return_counts != 0;
        if want_inv && out_inv.is_null() {
            return Err(FireError::InvalidArgument(
                "fire_tensor_unique: null out_inv pointer with return_inverse != 0".into(),
            ));
        }
        if want_cnt && out_cnt.is_null() {
            return Err(FireError::InvalidArgument(
                "fire_tensor_unique: null out_cnt pointer with return_counts != 0".into(),
            ));
        }

        let (vals, inv_opt, cnt_opt) =
            get_tensor(handle)?.unique(sorted != 0, want_inv, want_cnt)?;
        let val_h = insert_tensor(vals)?;

        let inv_h = if let Some(inv_t) = inv_opt {
            match insert_tensor(inv_t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    return Err(err);
                }
            }
        } else {
            None
        };

        let cnt_h = if let Some(cnt_t) = cnt_opt {
            match insert_tensor(cnt_t) {
                Ok(h) => Some(h),
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    if let Some(ih) = inv_h {
                        let _ = remove_tensor(ih);
                    }
                    return Err(err);
                }
            }
        } else {
            None
        };

        if let Some(ih) = inv_h {
            // SAFETY: `want_inv` is true and `out_inv` was validated non-null above.
            let slot = unsafe { write_slice(out_inv, 1, "out_inv")? };
            slot[0] = ih;
        }
        if let Some(ch) = cnt_h {
            // SAFETY: `want_cnt` is true and `out_cnt` was validated non-null above.
            let slot = unsafe { write_slice(out_cnt, 1, "out_cnt")? };
            slot[0] = ch;
        }
        Ok(val_h)
    })
}

/// Counts frequency of each non-negative integer in 1D tensor `handle` (`weights == 0` for none).
#[no_mangle]
pub extern "C" fn fire_tensor_bincount(handle: u64, weights: u64, minlength: usize) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let w_opt = if weights == 0 {
            None
        } else {
            Some(get_tensor(weights)?)
        };
        insert_tensor(t.bincount(w_opt.as_ref(), minlength)?)
    })
}

// ---------------------------------------------------------------------------
// Scatter, `take_along_dim`, `index_add`/`copy`/`fill`, & Multi-Tensor Advanced Indexing
// ---------------------------------------------------------------------------

/// Out-of-place `x.scatter(dim, index, src)`.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter(x: u64, dim: isize, index: u64, src: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(src)?;
        insert_tensor(tx.scatter(dim, &ti, &ts)?)
    })
}

/// In-place `x.scatter_(dim, index, src)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter_(x: u64, dim: isize, index: u64, src: u64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(src)?;
        tx.scatter_(dim, &ti, &ts)
    })
}

/// Out-of-place `x.scatter(dim, index, value)` with a scalar fill value.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter_scalar(x: u64, dim: isize, index: u64, value: f64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        insert_tensor(tx.scatter_scalar(dim, &ti, value)?)
    })
}

/// In-place `x.scatter_(dim, index, value)` with a scalar fill value, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter_scalar_(x: u64, dim: isize, index: u64, value: f64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        tx.scatter_scalar_(dim, &ti, value)
    })
}

/// In-place `x.scatter_add_(dim, index, src)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_scatter_add_(x: u64, dim: isize, index: u64, src: u64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(src)?;
        tx.scatter_add_(dim, &ti, &ts)
    })
}

/// Gathers values along `dim` with broadcasting and negative index normalization.
#[no_mangle]
pub extern "C" fn fire_tensor_take_along_dim(x: u64, indices: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(indices)?;
        insert_tensor(tx.take_along_dim(&ti, dim)?)
    })
}

/// Out-of-place `x.index_add(dim, index, source, alpha)`.
#[no_mangle]
pub extern "C" fn fire_tensor_index_add(
    x: u64,
    dim: isize,
    index: u64,
    source: u64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(source)?;
        insert_tensor(tx.index_add(dim, &ti, &ts, alpha)?)
    })
}

/// In-place `x.index_add_(dim, index, source, alpha)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_index_add_(
    x: u64,
    dim: isize,
    index: u64,
    source: u64,
    alpha: f64,
) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(source)?;
        tx.index_add_(dim, &ti, &ts, alpha)
    })
}

/// Out-of-place `x.index_copy(dim, index, source)`.
#[no_mangle]
pub extern "C" fn fire_tensor_index_copy(x: u64, dim: isize, index: u64, source: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(source)?;
        insert_tensor(tx.index_copy(dim, &ti, &ts)?)
    })
}

/// In-place `x.index_copy_(dim, index, source)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_index_copy_(x: u64, dim: isize, index: u64, source: u64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(source)?;
        tx.index_copy_(dim, &ti, &ts)
    })
}

/// Out-of-place `x.index_fill(dim, index, value)`.
#[no_mangle]
pub extern "C" fn fire_tensor_index_fill(x: u64, dim: isize, index: u64, value: f64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        insert_tensor(tx.index_fill(dim, &ti, value)?)
    })
}

/// In-place `x.index_fill_(dim, index, value)`, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_index_fill_(x: u64, dim: isize, index: u64, value: f64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        tx.index_fill_(dim, &ti, value)
    })
}

/// Multi-tensor broadcast advanced indexing `x[indices[0], ..., indices[n_idx - 1]]`.
///
/// # Safety
/// `indices` must be readable for `n_idx` handles when `n_idx > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_adv_index(x: u64, indices: *const u64, n_idx: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        // SAFETY: Caller guarantees `indices` is readable for `n_idx` handles; `read_slice` checks null.
        let idxs = unsafe { collect_tensors(indices, n_idx, "indices")? };
        insert_tensor(tx.adv_index(&idxs)?)
    })
}

/// Out-of-place multi-tensor advanced index assignment `x.index_put(indices, values, accumulate)`.
///
/// # Safety
/// `indices` must be readable for `n_idx` handles when `n_idx > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_adv_index_put(
    x: u64,
    indices: *const u64,
    n_idx: usize,
    values: u64,
    accumulate: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        // SAFETY: Caller guarantees `indices` is readable for `n_idx` handles; `read_slice` checks null.
        let idxs = unsafe { collect_tensors(indices, n_idx, "indices")? };
        let tv = get_tensor(values)?;
        insert_tensor(tx.adv_index_put(&idxs, &tv, accumulate != 0)?)
    })
}

/// In-place multi-tensor advanced index assignment `x.index_put_(indices, values, accumulate)`.
///
/// # Safety
/// `indices` must be readable for `n_idx` handles when `n_idx > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_adv_index_put_(
    x: u64,
    indices: *const u64,
    n_idx: usize,
    values: u64,
    accumulate: i32,
) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        // SAFETY: Caller guarantees `indices` is readable for `n_idx` handles; `read_slice` checks null.
        let idxs = unsafe { collect_tensors(indices, n_idx, "indices")? };
        let tv = get_tensor(values)?;
        tx.adv_index_put_(&idxs, &tv, accumulate != 0)
    })
}

// ---------------------------------------------------------------------------
// Higher-Order Autograd (`grad_ext`, `backward_ext`), Tensor Hooks & Custom `Function`
// ---------------------------------------------------------------------------

/// Computes gradients of `outputs[0..n_out]` w.r.t. `inputs[0..n_in]` with higher-order
/// `create_graph` support, writing handles (or `0` when unused and `allow_unused != 0`) into
/// `out_grads[0..n_in]`.
///
/// # Safety
/// - `outputs` must be readable for `n_out` handles when `n_out > 0`.
/// - `inputs` must be readable for `n_in` handles when `n_in > 0`.
/// - `grad_outs` must be readable for `n_grad_out` handles when `n_grad_out > 0`.
/// - `out_grads` must be writable for `n_in` handles when `n_in > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_autograd_grad_ext(
    outputs: *const u64,
    n_out: usize,
    inputs: *const u64,
    n_in: usize,
    grad_outs: *const u64,
    n_grad_out: usize,
    retain_graph: i32,
    create_graph: i32,
    allow_unused: i32,
    out_grads: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `outputs`, `inputs`, and `out_grads` are valid for their lengths.
        let outs = unsafe { collect_tensors(outputs, n_out, "outputs")? };
        // SAFETY: See above.
        let ins = unsafe { collect_tensors(inputs, n_in, "inputs")? };
        // SAFETY: See above.
        let out_slots = unsafe { write_slice(out_grads, n_in, "out_grads")? };

        let grad_outs_opt = if n_grad_out == 0 {
            None
        } else {
            if n_grad_out != n_out {
                return Err(FireError::InvalidArgument(format!(
                    "fire_autograd_grad_ext: expected {n_out} grad_outputs for {n_out} outputs, got {n_grad_out}"
                )));
            }
            // SAFETY: `n_grad_out > 0`; `read_slice` validates non-null.
            let gout_ids = unsafe { read_slice(grad_outs, n_grad_out, "grad_outs")? };
            let mut resolved = Vec::with_capacity(n_grad_out);
            for (i, (out_t, &gh)) in outs.iter().zip(gout_ids).enumerate() {
                if gh == 0 {
                    if out_t.numel() != 1 {
                        return Err(FireError::InvalidArgument(format!(
                            "grad can be implicitly created only for scalar outputs (output {i} has shape {})",
                            out_t.shape()
                        )));
                    }
                    resolved.push(Tensor::ones(out_t.dims(), out_t.dtype(), out_t.device())?);
                } else {
                    resolved.push(get_tensor(gh)?);
                }
            }
            Some(resolved)
        };

        let results = grad_ext(
            &outs,
            &ins,
            grad_outs_opt.as_deref(),
            retain_graph != 0,
            create_graph != 0,
            allow_unused != 0,
        )?;

        let mut inserted = Vec::with_capacity(results.len());
        for (idx, maybe_g) in results.into_iter().enumerate() {
            match maybe_g {
                None => out_slots[idx] = 0,
                Some(g) => match insert_tensor(g) {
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
                },
            }
        }
        Ok(())
    })
}

/// Runs reverse-mode autograd from `handle` with optional seed `grad_handle` (`0` for implicit
/// scalar ones), `retain_graph`, and higher-order `create_graph`.
#[no_mangle]
pub extern "C" fn fire_tensor_backward_ext(
    handle: u64,
    grad_handle: u64,
    retain_graph: i32,
    create_graph: i32,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        let grad_opt = if grad_handle == 0 {
            None
        } else {
            Some(get_tensor(grad_handle)?)
        };
        t.backward_with_options(grad_opt, retain_graph != 0, create_graph != 0)
    })
}

/// Registers a foreign backward gradient hook on `handle`, returning an opaque hook handle (`0` on
/// error). `drop_cb(ctx)` is invoked automatically when the hook is removed or garbage-collected.
///
/// # Safety
/// - `cb` must be a valid function pointer callable whenever backward runs on `handle`.
/// - `drop_cb`, if provided, must be safe to call once with `ctx` when the hook is dropped.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_register_hook(
    handle: u64,
    cb: Option<TensorHookCallback>,
    ctx: *mut c_void,
    drop_cb: Option<DropCallback>,
) -> u64 {
    catch_handle(|| {
        let Some(hook_cb) = cb else {
            return Err(FireError::InvalidArgument(
                "fire_tensor_register_hook: null callback pointer".into(),
            ));
        };
        let t = get_tensor(handle)?;
        if !t.requires_grad() {
            return Err(FireError::InvalidArgument(
                "cannot register a hook on a tensor that doesn't require gradient".into(),
            ));
        }

        let armed = Arc::new(AtomicBool::new(false));
        let shared_ctx = Arc::new(ArmedCallbackCtx {
            ctx,
            drop_cb,
            armed: Arc::clone(&armed),
        });
        let cb_ctx = Arc::clone(&shared_ctx);
        let hook_handle = t.register_hook(move |grad: &Tensor| -> FireResult<Option<Tensor>> {
            let grad_h = insert_tensor(grad.clone())?;
            let _guard = TempHandleGuard(vec![grad_h]);
            // SAFETY: `hook_cb` was supplied by the caller; `grad_h` is valid for the duration of
            // the call and `cb_ctx.ctx` stays alive for the lifetime of this hook closure.
            let new_h = unsafe { hook_cb(grad_h, cb_ctx.ctx) };
            drop(_guard);
            if new_h == 0 {
                Ok(None)
            } else if new_h == HOOK_ERROR_SENTINEL {
                Err(FireError::InvalidArgument(
                    "Python tensor hook raised an exception".into(),
                ))
            } else {
                Ok(Some(take_tensor(new_h)?))
            }
        })?;

        match insert_hook(hook_handle) {
            Ok(id) => {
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

/// Unregisters a previously registered tensor hook and releases its FFI handle.
#[no_mangle]
pub extern "C" fn fire_hook_remove_and_free(hook_handle: u64) -> i32 {
    catch_status(|| {
        if let Some(h) = take_hook(hook_handle)? {
            h.remove();
        }
        Ok(())
    })
}

/// Attaches a single shared multi-output foreign autograd `Function` backward node to
/// `outputs[0..n_out]` tracking `inputs[0..n_in]`, writing the tracked output tensor handles into
/// `out_handles[0..n_out]`.
///
/// Even when `n_out > 1`, `bwd_cb` is invoked **at most once** per backward pass with the exact
/// gradient handles (`0` for `None` unused outputs — never fabricating fake zeros). `drop_cb(ctx)`
/// is armed ONLY upon returning `0`, guaranteeing deterministic non-double-free error ownership.
///
/// # Safety
/// - `inputs` must be readable for `n_in` handles when `n_in > 0`.
/// - `outputs` must be readable for `n_out` handles when `n_out > 0`.
/// - `out_handles` must be writable for `n_out` handles when `n_out > 0`.
/// - `bwd_cb` and optional `drop_cb` must remain valid while any returned output tensor (or its
///   autograd graph) is alive.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_autograd_apply_custom(
    inputs: *const u64,
    n_in: usize,
    outputs: *const u64,
    n_out: usize,
    bwd_cb: Option<CustomBwdCallback>,
    ctx: *mut c_void,
    drop_cb: Option<DropCallback>,
    out_handles: *mut u64,
) -> i32 {
    catch_status(|| {
        let Some(backward_fn) = bwd_cb else {
            return Err(FireError::InvalidArgument(
                "fire_autograd_apply_custom: null backward callback pointer".into(),
            ));
        };
        if n_out == 0 {
            return Err(FireError::InvalidArgument(
                "fire_autograd_apply_custom requires n_out >= 1".into(),
            ));
        }
        // SAFETY: Caller guarantees `inputs`, `outputs`, and `out_handles` are valid for their lengths.
        let in_tensors = unsafe { collect_tensors(inputs, n_in, "inputs")? };
        // SAFETY: See above.
        let out_tensors = unsafe { collect_tensors(outputs, n_out, "outputs")? };
        // SAFETY: See above.
        let out_slots = unsafe { write_slice(out_handles, n_out, "out_handles")? };

        let armed = Arc::new(AtomicBool::new(false));
        let shared_ctx = Arc::new(ArmedCallbackCtx {
            ctx,
            drop_cb,
            armed: Arc::clone(&armed),
        });
        let cb_ctx = Arc::clone(&shared_ctx);
        let cb: CustomMultiOutputBackwardCallback = Arc::new(
            move |_saved: &[Tensor],
                  grad_outputs: &[Option<Tensor>]|
                  -> FireResult<Vec<Option<Tensor>>> {
                let mut grad_out_handles = Vec::with_capacity(grad_outputs.len());
                let mut guard = TempHandleGuard(Vec::with_capacity(grad_outputs.len()));
                for maybe_g in grad_outputs {
                    match maybe_g {
                        Some(g) => {
                            let h = insert_tensor(g.clone())?;
                            guard.0.push(h);
                            grad_out_handles.push(h);
                        }
                        None => grad_out_handles.push(0),
                    }
                }

                let mut grad_in_handles = vec![0u64; n_in];
                // SAFETY: `grad_out_handles` has `grad_outputs.len()` entries (`0` for `None`),
                // `grad_in_handles` is writable for `n_in` handles, and `cb_ctx.ctx` stays alive.
                let rc = unsafe {
                    backward_fn(
                        grad_out_handles.as_ptr(),
                        grad_out_handles.len(),
                        grad_in_handles.as_mut_ptr(),
                        n_in,
                        cb_ctx.ctx,
                    )
                };
                drop(guard);

                if rc != 0 {
                    for &h in &grad_in_handles {
                        if h != 0 {
                            let _ = remove_tensor(h);
                        }
                    }
                    return Err(FireError::BackendError(
                        "Custom autograd.Function backward callback failed".into(),
                    ));
                }

                let mut grads = Vec::with_capacity(n_in);
                for (i, &h) in grad_in_handles.iter().enumerate() {
                    if h == 0 {
                        grads.push(None);
                    } else {
                        match take_tensor(h) {
                            Ok(t) => grads.push(Some(t)),
                            Err(err) => {
                                for &rem in &grad_in_handles[i + 1..] {
                                    if rem != 0 {
                                        let _ = remove_tensor(rem);
                                    }
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                Ok(grads)
            },
        );

        let tracked = apply_custom_function_multi_output(&in_tensors, &out_tensors, &[], cb)?;
        store_tensor_list(tracked, out_slots)?;
        armed.store(true, Ordering::Release);
        drop(shared_ctx);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Foreach Multi-Tensor Operations (`_foreach_*` / `_foreach_*_`)
// ---------------------------------------------------------------------------

/// Multi-tensor scalar binary operation (`0=add, 1=sub, 2=mul, 3=div`).
///
/// When `inplace == 0`, writes `n` new tensor handles into `out[0..n]`. When `inplace != 0`,
/// mutates `tensors[0..n]` in place with atomic pre-validation and ignores `out`.
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_scalar(
    op_code: i32,
    tensors: *const u64,
    n: usize,
    scalar: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles; `read_slice` checks null.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_add_scalar_(&ts, scalar),
                1 => foreach_add_scalar_(&ts, -scalar),
                2 => foreach_mul_scalar_(&ts, scalar),
                3 => foreach_div_scalar_(&ts, scalar),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach scalar op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_add_scalar(&ts, scalar)?,
                1 => foreach_add_scalar(&ts, -scalar)?,
                2 => foreach_mul_scalar(&ts, scalar)?,
                3 => foreach_div_scalar(&ts, scalar)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach scalar op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                    )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor list binary operation (`0=add, 1=sub, 2=mul, 3=div`) with `alpha` for `add`/`sub`.
///
/// # Safety
/// - `a` and `b` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_list(
    op_code: i32,
    a: *const u64,
    b: *const u64,
    n: usize,
    alpha: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `a` and `b` are readable for `n` handles; `read_slice` checks null.
        let ta = unsafe { collect_tensors(a, n, "a")? };
        // SAFETY: See above.
        let tb = unsafe { collect_tensors(b, n, "b")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_add_list_(&ta, &tb, alpha),
                1 => foreach_sub_list_(&ta, &tb, alpha),
                2 => foreach_mul_list_(&ta, &tb),
                3 => foreach_div_list_(&ta, &tb),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach list op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_add_list(&ta, &tb, alpha)?,
                1 => foreach_sub_list(&ta, &tb, alpha)?,
                2 => foreach_mul_list(&ta, &tb)?,
                3 => foreach_div_list(&ta, &tb)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                    "Unknown foreach list op code {op_code} (expected 0=add, 1=sub, 2=mul, 3=div)"
                )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor scalar linear interpolation (`_foreach_lerp` / `_foreach_lerp_`).
///
/// # Safety
/// - `start` and `end` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_lerp_scalar(
    start: *const u64,
    end: *const u64,
    n: usize,
    weight: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `start` and `end` are readable for `n` handles.
        let ts = unsafe { collect_tensors(start, n, "start")? };
        // SAFETY: See above.
        let te = unsafe { collect_tensors(end, n, "end")? };
        if inplace != 0 {
            foreach_lerp_scalar_(&ts, &te, weight)
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = foreach_lerp_scalar(&ts, &te, weight)?;
            store_tensor_list(res, out_slots)
        }
    })
}

/// Multi-tensor tensor-weighted linear interpolation (`_foreach_lerp` / `_foreach_lerp_`).
///
/// # Safety
/// - `start`, `end`, and `weights` must each be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_lerp_list(
    start: *const u64,
    end: *const u64,
    weights: *const u64,
    n: usize,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `start`, `end`, and `weights` are readable for `n` handles.
        let ts = unsafe { collect_tensors(start, n, "start")? };
        // SAFETY: See above.
        let te = unsafe { collect_tensors(end, n, "end")? };
        // SAFETY: See above.
        let tw = unsafe { collect_tensors(weights, n, "weights")? };
        if inplace != 0 {
            foreach_lerp_list_(&ts, &te, &tw)
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = foreach_lerp_list(&ts, &te, &tw)?;
            store_tensor_list(res, out_slots)
        }
    })
}

/// In-place multi-tensor copy `_foreach_copy_(dst, src)` with atomic pre-validation.
///
/// # Safety
/// `dst` and `src` must each be readable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_copy_(dst: *const u64, src: *const u64, n: usize) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `dst` and `src` are readable for `n` handles.
        let td = unsafe { collect_tensors(dst, n, "dst")? };
        // SAFETY: See above.
        let ts = unsafe { collect_tensors(src, n, "src")? };
        foreach_copy_(&td, &ts)
    })
}

/// In-place multi-tensor zero-fill `_foreach_zero_(tensors)`.
///
/// # Safety
/// `tensors` must be readable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_zero_(tensors: *const u64, n: usize) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        foreach_zero_(&ts)
    })
}

/// Multi-tensor unary operation (`0=neg, 1=abs, 2=sqrt, 3=reciprocal, 4=clamp_min, 5=clamp_max`).
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - When `inplace == 0` and `n > 0`, `out` must be non-null and writable for `n` handles.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_unary(
    op_code: i32,
    tensors: *const u64,
    n: usize,
    bound: f64,
    inplace: i32,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        if inplace != 0 {
            match op_code {
                0 => foreach_neg_(&ts),
                1 => foreach_abs_(&ts),
                2 => foreach_sqrt_(&ts),
                3 => foreach_reciprocal_(&ts),
                4 => foreach_clamp_min_(&ts, bound),
                5 => foreach_clamp_max_(&ts, bound),
                _ => Err(FireError::InvalidArgument(format!(
                    "Unknown foreach unary op code {op_code} (expected 0..=5)"
                ))),
            }
        } else {
            // SAFETY: Caller guarantees `out` is writable for `n` handles when `n > 0`.
            let out_slots = unsafe { write_slice(out, n, "out")? };
            let res = match op_code {
                0 => foreach_neg(&ts)?,
                1 => foreach_abs(&ts)?,
                2 => foreach_sqrt(&ts)?,
                3 => foreach_reciprocal(&ts)?,
                4 => foreach_clamp_min(&ts, bound)?,
                5 => foreach_clamp_max(&ts, bound)?,
                _ => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown foreach unary op code {op_code} (expected 0..=5)"
                    )))
                }
            };
            store_tensor_list(res, out_slots)
        }
    })
}

/// Computes per-tensor Lp / Inf vector norms `_foreach_norm(tensors, ord)` into `out[0..n]`.
///
/// # Safety
/// - `tensors` must be readable for `n` handles when `n > 0`.
/// - `out` must be writable for `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_foreach_norm(
    tensors: *const u64,
    n: usize,
    ord: f64,
    out: *mut u64,
) -> i32 {
    catch_status(|| {
        // SAFETY: Caller guarantees `tensors` is readable and `out` is writable for `n` handles.
        let ts = unsafe { collect_tensors(tensors, n, "tensors")? };
        // SAFETY: See above.
        let out_slots = unsafe { write_slice(out, n, "out")? };
        let res = foreach_norm(&ts, ord)?;
        store_tensor_list(res, out_slots)
    })
}
