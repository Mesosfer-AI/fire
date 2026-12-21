//! FP8 `scaled_mm` & `Float8Linear`, scatter/advanced indexing, higher-order autograd, and hooks.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use fire_nn::fp8_linear::Float8Linear;
use fire_tensor::autograd::grad_ext;
use fire_tensor::custom_fn::{
    apply_custom_function_multi_output, CustomMultiOutputBackwardCallback,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use super::{collect_tensors, store_tensor_list};
use crate::handles::{
    catch_handle, catch_status, decode_device, decode_dtype, get_tensor, insert_float8_linear,
    insert_hook, insert_tensor, read_slice, remove_float8_linear, remove_tensor, take_hook,
    take_tensor, with_float8_linear, write_slice,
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
