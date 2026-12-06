//! C-ABI exports for RoPE, BatchNorm2d, GroupNorm, KVCache, Muon, SGD Nesterov, and gradient clipping.

use fire_nn::conv_norm::{batch_norm2d_fn, group_norm_fn};
use fire_nn::rope_kv::apply_rotary_emb;
use fire_nn::KVCache;
use fire_optim::{clip_grad_norm_, clip_grad_value_, AdjustLrFn, Muon, MuonConfig, Sgd};
use fire_tensor::Tensor;
use fire_types::FireError;

use crate::handles::{
    catch_handle, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_kv_cache, insert_muon, insert_sgd, insert_tensor, read_slice, remove_kv_cache,
    remove_muon, remove_tensor, with_kv_cache_mut, with_muon_mut, write_slice,
};

unsafe fn collect_params(params: *const u64, num_params: usize) -> Result<Vec<Tensor>, FireError> {
    let ids = read_slice(params, num_params, "params")?;
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

fn decode_adjust_lr_fn(code: i32) -> Result<AdjustLrFn, FireError> {
    match code {
        0 => Ok(AdjustLrFn::Original),
        1 => Ok(AdjustLrFn::MatchRmsAdamW),
        2 => Ok(AdjustLrFn::SpectralUnclamped),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown Muon adjust_lr_fn code {code} (expected 0=original, 1=match_rms_adamw, 2=spectral_unclamped)"
        ))),
    }
}

/// Applies half-split Rotary Positional Embedding (RoPE) to 4D `[B, H, T, D]` tensor `x`.
#[no_mangle]
pub extern "C" fn fire_apply_rope(x: u64, theta: f64, offset: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(apply_rotary_emb(&tx, theta as f32, offset)?)
    })
}

/// Applies functional 2D Batch Normalization (`running_mean == 0`, `running_var == 0`,
/// `weight == 0`, or `bias == 0` for none).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_batch_norm2d(
    x: u64,
    running_mean: u64,
    running_var: u64,
    weight: u64,
    bias: u64,
    training: i32,
    momentum: f32,
    eps: f32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let trm = if running_mean == 0 {
            None
        } else {
            Some(get_tensor(running_mean)?)
        };
        let trv = if running_var == 0 {
            None
        } else {
            Some(get_tensor(running_var)?)
        };
        let tw = if weight == 0 {
            None
        } else {
            Some(get_tensor(weight)?)
        };
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        let is_training = training != 0;
        let out = match (trm.as_ref(), trv.as_ref()) {
            (Some(rm), Some(rv)) => batch_norm2d_fn(
                &tx,
                rm,
                rv,
                tw.as_ref(),
                tb.as_ref(),
                is_training,
                momentum,
                eps,
            )?,
            (rm_opt, rv_opt) => {
                let &[n, c, h, w] = tx.dims() else {
                    return Err(FireError::ShapeMismatch(format!(
                        "batch_norm2d_fn expects 4D input [N, C, H, W], got {}",
                        tx.shape()
                    )));
                };
                let spatial = h.checked_mul(w).ok_or_else(|| {
                    FireError::InvalidArgument("batch_norm2d_fn: H * W overflow".into())
                })?;
                let flat = tx.reshape(&[n, c, spatial])?;
                let normed = flat.batch_norm1d(
                    rm_opt,
                    rv_opt,
                    tw.as_ref(),
                    tb.as_ref(),
                    is_training,
                    f64::from(momentum),
                    f64::from(eps),
                )?;
                normed.reshape(&[n, c, h, w])?
            }
        };
        insert_tensor(out)
    })
}

/// Applies functional Group Normalization (`weight == 0` / `bias == 0` for none).
#[no_mangle]
pub extern "C" fn fire_group_norm(
    x: u64,
    num_groups: usize,
    weight: u64,
    bias: u64,
    eps: f32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = if weight == 0 {
            None
        } else {
            Some(get_tensor(weight)?)
        };
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        insert_tensor(group_norm_fn(
            &tx,
            num_groups,
            tw.as_ref(),
            tb.as_ref(),
            eps,
        )?)
    })
}

// ---------------------------------------------------------------------------
// Preallocated Multi-Layer KVCache
// ---------------------------------------------------------------------------

/// Allocates a preallocated multi-layer autoregressive `KVCache` handle.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_kv_cache_new(
    n_layers: usize,
    batch_size: usize,
    n_kv_head: usize,
    max_seq_len: usize,
    head_dim: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_kv_cache(KVCache::new(
            n_layers,
            batch_size,
            n_kv_head,
            max_seq_len,
            head_dim,
            dt,
            dev,
        )?)
    })
}

/// Writes `k` and `v` into `layer_idx`, returning the `k` prefix view handle and writing `v` to `out_v`.
///
/// # Safety
/// `out_v` must be a valid non-null writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_kv_cache_update(
    handle: u64,
    layer_idx: usize,
    k: u64,
    v: u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        let out_slot = write_slice(out_v, 1, "out_v")?;
        let tk = get_tensor(k)?;
        let tv = get_tensor(v)?;
        let (k_view, v_view) = with_kv_cache_mut(handle, |c| c.update(layer_idx, &tk, &tv))?;
        let k_h = insert_tensor(k_view)?;
        match insert_tensor(v_view) {
            Ok(v_h) => {
                out_slot[0] = v_h;
                Ok(k_h)
            }
            Err(err) => {
                let _ = remove_tensor(k_h);
                Err(err)
            }
        }
    })
}

/// Advances the `KVCache` sequence cursor by `delta` tokens.
#[no_mangle]
pub extern "C" fn fire_kv_cache_advance(handle: u64, delta: usize) -> i32 {
    catch_status(|| with_kv_cache_mut(handle, |c| c.advance(delta)))
}

/// Returns the number of cached tokens currently stored in the `KVCache`.
#[no_mangle]
pub extern "C" fn fire_kv_cache_seq_len(handle: u64) -> i64 {
    catch_i64(|| with_kv_cache_mut(handle, |c| Ok(c.seq_len() as i64)))
}

/// Resets the `KVCache` sequence cursor back to 0 without reallocating buffers.
#[no_mangle]
pub extern "C" fn fire_kv_cache_reset(handle: u64) -> i32 {
    catch_status(|| {
        with_kv_cache_mut(handle, |c| {
            c.reset();
            Ok(())
        })
    })
}

/// Releases a `KVCache` handle.
#[no_mangle]
pub extern "C" fn fire_kv_cache_free(handle: u64) -> i32 {
    catch_status(|| remove_kv_cache(handle))
}

// ---------------------------------------------------------------------------
// Optimizers (`Muon`, extended `Sgd` with Nesterov) & Gradient Clipping
// ---------------------------------------------------------------------------

/// Creates a `Muon` optimizer handle over 2D parameter tensors.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_muon_new(
    params: *const u64,
    num_params: usize,
    lr: f32,
    weight_decay: f32,
    momentum: f32,
    nesterov: i32,
    ns_steps: usize,
    eps: f32,
    adjust_lr_code: i32,
) -> u64 {
    catch_handle(|| {
        let list = collect_params(params, num_params)?;
        let adjust_lr_fn = decode_adjust_lr_fn(adjust_lr_code)?;
        let cfg = MuonConfig {
            lr: f64::from(lr),
            weight_decay: f64::from(weight_decay),
            momentum: f64::from(momentum),
            nesterov: nesterov != 0,
            eps: f64::from(eps),
            ns_steps,
            adjust_lr_fn,
            ..MuonConfig::default()
        };
        insert_muon(Muon::new(list, cfg)?)
    })
}

/// Executes one `Muon` parameter update step.
#[no_mangle]
pub extern "C" fn fire_muon_step(handle: u64) -> i32 {
    catch_status(|| with_muon_mut(handle, |opt| opt.step()))
}

/// Clears gradients on all parameters tracked by a `Muon` optimizer.
#[no_mangle]
pub extern "C" fn fire_muon_zero_grad(handle: u64) -> i32 {
    catch_status(|| {
        with_muon_mut(handle, |opt| {
            opt.zero_grad();
            Ok(())
        })
    })
}

/// Updates the learning rate on a `Muon` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_muon_set_lr(handle: u64, lr: f32) -> i32 {
    catch_status(|| {
        with_muon_mut(handle, |opt| {
            opt.set_lr(f64::from(lr));
            Ok(())
        })
    })
}

/// Returns total physical bytes consumed by a `Muon` optimizer's momentum state, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_muon_state_bytes(handle: u64) -> i64 {
    catch_i64(|| with_muon_mut(handle, |opt| Ok(opt.state_bytes() as i64)))
}

/// Releases a `Muon` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_muon_free(handle: u64) -> i32 {
    catch_status(|| remove_muon(handle))
}

/// Creates an `Sgd` optimizer handle with explicit `nesterov` momentum flag.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sgd_new_ext(
    params: *const u64,
    num_params: usize,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
    nesterov: i32,
) -> u64 {
    catch_handle(|| {
        let list = collect_params(params, num_params)?;
        insert_sgd(Sgd::new_with_nesterov(
            list,
            lr,
            momentum,
            weight_decay,
            nesterov != 0,
        )?)
    })
}

/// Clips global `norm_type`-norm of gradients across `params[0..num_params]` in place,
/// writing the pre-clipping total norm to `out_total_norm` (when non-null).
///
/// # Safety
/// `params` must be valid for `num_params` reads when `num_params > 0`; `out_total_norm` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn fire_clip_grad_norm_ext(
    params: *const u64,
    num_params: usize,
    max_norm: f64,
    norm_type: f64,
    out_total_norm: *mut f64,
) -> i32 {
    catch_status(|| {
        let list = collect_params(params, num_params)?;
        let total = clip_grad_norm_(&list, max_norm, norm_type)?;
        if !out_total_norm.is_null() {
            let slot = write_slice(out_total_norm, 1, "out_total_norm")?;
            slot[0] = total;
        }
        Ok(())
    })
}

/// Clips parameter gradients elementwise to `[-clip_value, +clip_value]` in place.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_clip_grad_value(
    params: *const u64,
    num_params: usize,
    clip_value: f64,
) -> i32 {
    catch_status(|| {
        let list = collect_params(params, num_params)?;
        clip_grad_value_(&list, clip_value)
    })
}
