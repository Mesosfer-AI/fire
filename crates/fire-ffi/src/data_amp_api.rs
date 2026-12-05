//! C-ABI exports for AMP (`autocast`, `GradScaler`) and native streaming `TokenBatchLoader`.

use std::cell::RefCell;

use fire_data::TokenBatchLoader;
use fire_tensor::{is_autocast_enabled, AutocastGuard, GradScaler, GradScalerConfig, Tensor};
use fire_types::FireError;

use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_data_loader, insert_grad_scaler, insert_tensor, read_slice, remove_data_loader,
    remove_grad_scaler, remove_tensor, with_adamw_mut, with_data_loader_mut, with_grad_scaler_mut,
    with_muon_mut, with_sgd_mut, write_slice,
};

thread_local! {
    static AUTOCAST_GUARDS: RefCell<Vec<AutocastGuard>> = const { RefCell::new(Vec::new()) };
}

unsafe fn collect_params(params: *const u64, num_params: usize) -> Result<Vec<Tensor>, FireError> {
    let ids = read_slice(params, num_params, "params")?;
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Dynamic Loss Scaler (`GradScaler`)
// ---------------------------------------------------------------------------

/// Allocates a dynamic `GradScaler` handle for mixed-precision training.
#[no_mangle]
pub extern "C" fn fire_grad_scaler_new(
    init_scale: f64,
    growth_factor: f64,
    backoff_factor: f64,
    growth_interval: usize,
    enabled: i32,
) -> u64 {
    catch_handle(|| {
        let cfg = GradScalerConfig {
            init_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
            enabled: enabled != 0,
        };
        insert_grad_scaler(GradScaler::new(cfg)?)
    })
}

/// Multiplies scalar `loss` by the scaler's current scale factor.
#[no_mangle]
pub extern "C" fn fire_grad_scaler_scale(handle: u64, loss: u64) -> u64 {
    catch_handle(|| {
        let tloss = get_tensor(loss)?;
        let scaled = with_grad_scaler_mut(handle, |e| e.scaler.scale(&tloss))?;
        insert_tensor(scaled)
    })
}

/// Unscales gradients across `params` in place and checks for `Inf`/`NaN`.
///
/// Returns `1` if any non-finite gradient was detected, `0` if finite, or `-1` on error.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_grad_scaler_unscale_grads(
    scaler_h: u64,
    params: *const u64,
    num_params: usize,
) -> i32 {
    catch_i32(|| {
        let list = collect_params(params, num_params)?;
        let found_inf = with_grad_scaler_mut(scaler_h, |e| {
            let inf = e.scaler.unscale_grads(&list)?;
            if inf {
                e.found_inf = true;
            }
            Ok(e.found_inf)
        })?;
        Ok(i32::from(found_inf))
    })
}

/// Returns `1` if the `GradScaler` recorded `Inf`/`NaN` gradients in the current step, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_grad_scaler_found_inf(scaler_h: u64) -> i32 {
    catch_i32(|| {
        with_grad_scaler_mut(scaler_h, |e| {
            Ok(i32::from(e.found_inf || e.scaler.is_found_inf()))
        })
    })
}

/// Unscales gradients across `params` and steps an `AdamW` handle if all gradients are finite.
///
/// Returns `1` if the optimizer stepped, `0` if skipped due to `Inf`/`NaN`, or `-1` on error.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_grad_scaler_unscale_step_adamw(
    scaler: u64,
    opt: u64,
    params: *const u64,
    num_params: usize,
) -> i32 {
    catch_i32(|| {
        let list = collect_params(params, num_params)?;
        let stepped = with_grad_scaler_mut(scaler, |e| {
            let ok = e
                .scaler
                .step_with(&list, || with_adamw_mut(opt, |o| o.step()))?;
            if e.scaler.is_enabled() && !ok {
                e.found_inf = true;
            }
            Ok(ok)
        })?;
        Ok(i32::from(stepped))
    })
}

/// Unscales gradients across `params` and steps an `Sgd` handle if all gradients are finite.
///
/// Returns `1` if the optimizer stepped, `0` if skipped due to `Inf`/`NaN`, or `-1` on error.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_grad_scaler_unscale_step_sgd(
    scaler: u64,
    opt: u64,
    params: *const u64,
    num_params: usize,
) -> i32 {
    catch_i32(|| {
        let list = collect_params(params, num_params)?;
        let stepped = with_grad_scaler_mut(scaler, |e| {
            let ok = e
                .scaler
                .step_with(&list, || with_sgd_mut(opt, |o| o.step()))?;
            if e.scaler.is_enabled() && !ok {
                e.found_inf = true;
            }
            Ok(ok)
        })?;
        Ok(i32::from(stepped))
    })
}

/// Unscales gradients across `params` and steps a `Muon` handle if all gradients are finite.
///
/// Returns `1` if the optimizer stepped, `0` if skipped due to `Inf`/`NaN`, or `-1` on error.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_grad_scaler_unscale_step_muon(
    scaler: u64,
    opt: u64,
    params: *const u64,
    num_params: usize,
) -> i32 {
    catch_i32(|| {
        let list = collect_params(params, num_params)?;
        let stepped = with_grad_scaler_mut(scaler, |e| {
            let ok = e
                .scaler
                .step_with(&list, || with_muon_mut(opt, |o| o.step()))?;
            if e.scaler.is_enabled() && !ok {
                e.found_inf = true;
            }
            Ok(ok)
        })?;
        Ok(i32::from(stepped))
    })
}

/// Updates the dynamic loss scale factor for the next iteration.
#[no_mangle]
pub extern "C" fn fire_grad_scaler_update(handle: u64) -> i32 {
    catch_status(|| {
        with_grad_scaler_mut(handle, |e| {
            e.scaler.update();
            e.found_inf = false;
            Ok(())
        })
    })
}

/// Writes the current dynamic scale factor into `out_scale`.
///
/// # Safety
/// `out_scale` must be a valid non-null writable pointer to an `f64`.
#[no_mangle]
pub unsafe extern "C" fn fire_grad_scaler_get_scale(handle: u64, out_scale: *mut f64) -> i32 {
    catch_status(|| {
        let slot = write_slice(out_scale, 1, "out_scale")?;
        let scale = with_grad_scaler_mut(handle, |e| Ok(e.scaler.get_scale()))?;
        slot[0] = scale;
        Ok(())
    })
}

/// Releases a `GradScaler` handle.
#[no_mangle]
pub extern "C" fn fire_grad_scaler_free(handle: u64) -> i32 {
    catch_status(|| remove_grad_scaler(handle))
}

// ---------------------------------------------------------------------------
// Thread-Local AMP `autocast`
// ---------------------------------------------------------------------------

/// Enters a nested thread-local AMP `autocast` scope (`enabled == 0` pushes a disabled guard).
#[no_mangle]
pub extern "C" fn fire_autocast_enter(dtype: i32, enabled: i32) -> i32 {
    catch_status(|| {
        let guard = if enabled != 0 {
            AutocastGuard::new(decode_dtype(dtype)?)?
        } else {
            AutocastGuard::disabled()
        };
        AUTOCAST_GUARDS.with(|stack| stack.borrow_mut().push(guard));
        Ok(())
    })
}

/// Exits the innermost thread-local AMP `autocast` scope.
#[no_mangle]
pub extern "C" fn fire_autocast_exit() -> i32 {
    catch_status(|| {
        AUTOCAST_GUARDS.with(|stack| {
            stack.borrow_mut().pop();
        });
        Ok(())
    })
}

/// Returns `1` if thread-local AMP `autocast` is active, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_autocast_is_enabled() -> i32 {
    catch_i32(|| Ok(i32::from(is_autocast_enabled())))
}

// ---------------------------------------------------------------------------
// Native Causal LLM `TokenBatchLoader`
// ---------------------------------------------------------------------------

/// Allocates a `TokenBatchLoader` from a flat `i32` token stream.
///
/// # Safety
/// `tokens` must be valid for reads of `num_tokens` elements when `num_tokens > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_token_loader_new(
    tokens: *const i32,
    num_tokens: usize,
    batch_size: usize,
    seq_len: usize,
    drop_last: i32,
    shuffle: i32,
    seed: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let toks = read_slice(tokens, num_tokens, "tokens")?.to_vec();
        let dev = decode_device(device)?;
        insert_data_loader(TokenBatchLoader::from_tokens(
            toks,
            batch_size,
            seq_len,
            drop_last != 0,
            shuffle != 0,
            seed,
            dev,
        )?)
    })
}

/// Returns the total number of mini-batches in the current epoch.
#[no_mangle]
pub extern "C" fn fire_token_loader_num_batches(handle: u64) -> i64 {
    catch_i64(|| with_data_loader_mut(handle, |l| Ok(l.num_batches() as i64)))
}

/// Fetches the next `(inputs, targets)` `[B, T]` batch, writing handles into `out_inputs`/`out_targets`.
///
/// Returns `1` if a batch was produced, `0` if the epoch is exhausted, or `-1` on error.
///
/// # Safety
/// `out_inputs` and `out_targets` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_token_loader_next_batch(
    handle: u64,
    out_inputs: *mut u64,
    out_targets: *mut u64,
) -> i32 {
    catch_i32(|| {
        let in_slot = write_slice(out_inputs, 1, "out_inputs")?;
        let tgt_slot = write_slice(out_targets, 1, "out_targets")?;
        let maybe_batch = with_data_loader_mut(handle, |l| l.next_batch())?;
        let Some((x, y)) = maybe_batch else {
            in_slot[0] = 0;
            tgt_slot[0] = 0;
            return Ok(0);
        };
        let x_h = insert_tensor(x)?;
        match insert_tensor(y) {
            Ok(y_h) => {
                in_slot[0] = x_h;
                tgt_slot[0] = y_h;
                Ok(1)
            }
            Err(err) => {
                let _ = remove_tensor(x_h);
                Err(err)
            }
        }
    })
}

/// Resets the `TokenBatchLoader` epoch cursor back to the beginning.
#[no_mangle]
pub extern "C" fn fire_token_loader_reset(handle: u64) -> i32 {
    catch_status(|| {
        with_data_loader_mut(handle, |l| {
            l.reset();
            Ok(())
        })
    })
}

/// Releases a `TokenBatchLoader` handle.
#[no_mangle]
pub extern "C" fn fire_token_loader_free(handle: u64) -> i32 {
    catch_status(|| remove_data_loader(handle))
}
