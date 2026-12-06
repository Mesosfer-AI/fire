//! Wave 9 C-ABI bindings for `fire-func` transforms, low-bit INT4/NF4 quantization,
//! PTQ/QAT FakeQuantize & observers, and LoRA/DoRA adapters.

use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_func::{
    grad_and_value, hessian, jacfwd, jacrev, jvp, stack_module_state, vjp, vmap_functional_call,
    vmap_grad,
};
use fire_nn::{
    DoRALinear, DynamicQuantizedLinear, HistogramObserver, Int4Linear, Linear, MinMaxObserver,
    Nf4Linear, PerChannelMinMaxObserver,
};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{
    catch_handle, catch_i64, catch_status, decode_device, decode_dtype, get_tensor,
    insert_int4_linear, insert_nf4_linear, insert_tensor, remove_int4_linear, remove_nf4_linear,
    remove_tensor, with_int4_linear, with_nf4_linear,
};

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn validate_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output pointer for '{name}'"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    Ok(())
}

fn validate_opt_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        Ok(())
    } else {
        validate_out_ptr(ptr, name)
    }
}

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

/// Inserts two tensors atomically, removing the first handle if inserting the second fails.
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

/// Inserts three tensors atomically, rolling back any prior inserts on error.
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

// ---------------------------------------------------------------------------
// Functional Transforms (`fire-func`) — 8 symbols
// ---------------------------------------------------------------------------

/// Computes forward-mode JVP of `DualTensor::linear(x, w, bias)` using `fire_func::jvp`.
///
/// If `vw == 0`, uses a zero tangent matching `w`. If `bias == 0`, computes without bias;
/// otherwise uses `bias` and `vbias` (or a zero tangent matching `bias` when `vbias == 0`).
/// Writes the resulting primal and tangent tensor handles into `*out_primal` and `*out_tangent`.
///
/// # Safety
/// `out_primal` and `out_tangent` must be non-null, aligned, and writable for one `u64` each.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_func_jvp_linear(
    x: u64,
    v: u64,
    w: u64,
    vw: u64,
    bias: u64,
    vbias: u64,
    out_primal: *mut u64,
    out_tangent: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_primal, "out_primal")?;
        validate_out_ptr(out_tangent, "out_tangent")?;

        let tx = get_tensor(x)?;
        let tv = get_tensor(v)?;
        let tw = get_tensor(w)?;
        let tvw = if vw == 0 {
            tw.zeros_like()?
        } else {
            get_tensor(vw)?
        };

        let (primal, tangent) = if bias == 0 {
            jvp(|args| args[0].linear(&args[1], None), &[tx, tw], &[tv, tvw])?
        } else {
            let tb = get_tensor(bias)?;
            let tvb = if vbias == 0 {
                tb.zeros_like()?
            } else {
                get_tensor(vbias)?
            };
            jvp(
                |args| args[0].linear(&args[1], Some(&args[2])),
                &[tx, tw, tb],
                &[tv, tvw, tvb],
            )?
        };

        let (ph, th) = insert_tensor_pair(primal, tangent)?;
        // SAFETY: Both pointers were validated as non-null and aligned; writing sequentially via
        // `ptr::write` avoids holding simultaneous `&mut` references to potentially aliased memory.
        unsafe {
            std::ptr::write(out_primal, ph);
            std::ptr::write(out_tangent, th);
        }
        Ok(())
    })
}

/// Computes reverse-mode VJP of `x @ w^T [+ bias]` using `fire_func::vjp` and applies `cotangent`.
///
/// Writes `primal`, `gx`, and `gw` tensor handles into `*out_primal`, `*out_gx`, and `*out_gw`.
/// When `bias == 0`, writes `0` into `*out_gb` if `out_gb` is non-null. When `bias != 0` and
/// `out_gb` is non-null, writes the `gb` tensor handle into `*out_gb`.
///
/// # Safety
/// - `out_primal`, `out_gx`, and `out_gw` must be non-null, aligned, and writable `u64` pointers.
/// - `out_gb` must be null or an aligned, writable `u64` pointer.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_func_vjp_linear(
    x: u64,
    w: u64,
    bias: u64,
    cotangent: u64,
    out_primal: *mut u64,
    out_gx: *mut u64,
    out_gw: *mut u64,
    out_gb: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_primal, "out_primal")?;
        validate_out_ptr(out_gx, "out_gx")?;
        validate_out_ptr(out_gw, "out_gw")?;
        validate_opt_out_ptr(out_gb, "out_gb")?;

        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        let tct = get_tensor(cotangent)?;

        if bias == 0 {
            let (primal, vjp_fn) = vjp(|args| args[0].matmul(&args[1].t()?), &[tx, tw])?;
            let grads = vjp_fn.apply(&tct)?;
            let mut it = grads.into_iter();
            let gx = it.next().ok_or_else(|| {
                FireError::BackendError("fire_func_vjp_linear: missing gx from vjp".into())
            })?;
            let gw = it.next().ok_or_else(|| {
                FireError::BackendError("fire_func_vjp_linear: missing gw from vjp".into())
            })?;
            let (ph, gxh, gwh) = insert_tensor_triple(primal, gx, gw)?;
            // SAFETY: Output pointers were validated as non-null/aligned (or null for `out_gb`);
            // sequential `ptr::write` prevents simultaneous mutable aliasing.
            unsafe {
                std::ptr::write(out_primal, ph);
                std::ptr::write(out_gx, gxh);
                std::ptr::write(out_gw, gwh);
                if !out_gb.is_null() {
                    std::ptr::write(out_gb, 0);
                }
            }
        } else {
            let tb = get_tensor(bias)?;
            let (primal, vjp_fn) = vjp(
                |args| args[0].matmul(&args[1].t()?)?.add(&args[2]),
                &[tx, tw, tb],
            )?;
            let grads = vjp_fn.apply(&tct)?;
            let mut it = grads.into_iter();
            let gx = it.next().ok_or_else(|| {
                FireError::BackendError("fire_func_vjp_linear: missing gx from vjp".into())
            })?;
            let gw = it.next().ok_or_else(|| {
                FireError::BackendError("fire_func_vjp_linear: missing gw from vjp".into())
            })?;
            let gb = it.next().ok_or_else(|| {
                FireError::BackendError("fire_func_vjp_linear: missing gb from vjp".into())
            })?;
            let (ph, gxh, gwh) = insert_tensor_triple(primal, gx, gw)?;
            let gbh = if out_gb.is_null() {
                None
            } else {
                match insert_tensor(gb) {
                    Ok(h) => Some(h),
                    Err(err) => {
                        let _ = remove_tensor(ph);
                        let _ = remove_tensor(gxh);
                        let _ = remove_tensor(gwh);
                        return Err(err);
                    }
                }
            };
            // SAFETY: Output pointers were validated as non-null/aligned (or null for `out_gb`);
            // sequential `ptr::write` prevents simultaneous mutable aliasing.
            unsafe {
                std::ptr::write(out_primal, ph);
                std::ptr::write(out_gx, gxh);
                std::ptr::write(out_gw, gwh);
                if let Some(h) = gbh {
                    std::ptr::write(out_gb, h);
                }
            }
        }
        Ok(())
    })
}

/// Computes `(value, grad_w, [grad_b])` of scalar MSE `((x @ w^T [+ b]) - y)^2.mean()` with respect
/// to `[w]` (when `b == 0`) or `[w, b]` (when `b != 0`) via `fire_func::grad_and_value`.
///
/// When `b == 0`, writes `0` into `*out_gb` if `out_gb` is non-null.
///
/// # Safety
/// - `out_val` and `out_gw` must be non-null, aligned, and writable `u64` pointers.
/// - `out_gb` must be null or an aligned, writable `u64` pointer.
#[no_mangle]
pub unsafe extern "C" fn fire_func_grad_linear_mse(
    x: u64,
    y: u64,
    w: u64,
    b: u64,
    out_val: *mut u64,
    out_gw: *mut u64,
    out_gb: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_val, "out_val")?;
        validate_out_ptr(out_gw, "out_gw")?;
        validate_opt_out_ptr(out_gb, "out_gb")?;

        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        let tw = get_tensor(w)?;

        match get_opt_tensor(b)? {
            None => {
                let (grads, val) = grad_and_value(
                    |args| {
                        let pred = args[1].matmul(&args[0].t()?)?;
                        pred.sub(&args[2])?.square()?.mean_dims(&[], false)
                    },
                    &[0],
                    &[tw, tx, ty],
                )?;
                let gw = grads.into_iter().next().ok_or_else(|| {
                    FireError::BackendError("fire_func_grad_linear_mse: missing gw".into())
                })?;
                let (vh, gwh) = insert_tensor_pair(val, gw)?;
                // SAFETY: Validated non-null/aligned output pointers; sequential `ptr::write`.
                unsafe {
                    std::ptr::write(out_val, vh);
                    std::ptr::write(out_gw, gwh);
                    if !out_gb.is_null() {
                        std::ptr::write(out_gb, 0);
                    }
                }
            }
            Some(tb) => {
                let (grads, val) = grad_and_value(
                    |args| {
                        let pred = args[2].matmul(&args[0].t()?)?.add(&args[1])?;
                        pred.sub(&args[3])?.square()?.mean_dims(&[], false)
                    },
                    &[0, 1],
                    &[tw, tb, tx, ty],
                )?;
                let mut it = grads.into_iter();
                let gw = it.next().ok_or_else(|| {
                    FireError::BackendError("fire_func_grad_linear_mse: missing gw".into())
                })?;
                let gb = it.next().ok_or_else(|| {
                    FireError::BackendError("fire_func_grad_linear_mse: missing gb".into())
                })?;
                let (vh, gwh) = insert_tensor_pair(val, gw)?;
                let gbh = if out_gb.is_null() {
                    None
                } else {
                    match insert_tensor(gb) {
                        Ok(h) => Some(h),
                        Err(err) => {
                            let _ = remove_tensor(vh);
                            let _ = remove_tensor(gwh);
                            return Err(err);
                        }
                    }
                };
                // SAFETY: Validated non-null/aligned output pointers; sequential `ptr::write`.
                unsafe {
                    std::ptr::write(out_val, vh);
                    std::ptr::write(out_gw, gwh);
                    if let Some(h) = gbh {
                        std::ptr::write(out_gb, h);
                    }
                }
            }
        }
        Ok(())
    })
}

/// Computes exact per-sample gradients of `mse_linear(w, [b], x_i, y_i)` via `fire_func::vmap_grad`
/// (`b == 0` differentiates with respect to `[w]` only and writes `0` into `*out_gb` if non-null).
///
/// # Safety
/// - `out_gw` must be a non-null, aligned, writable `u64` pointer.
/// - `out_gb` must be null or an aligned, writable `u64` pointer.
#[no_mangle]
pub unsafe extern "C" fn fire_func_vmap_per_sample_grad_linear_mse(
    xs: u64,
    ys: u64,
    w: u64,
    b: u64,
    out_gw: *mut u64,
    out_gb: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_gw, "out_gw")?;
        validate_opt_out_ptr(out_gb, "out_gb")?;

        let txs = get_tensor(xs)?;
        let tys = get_tensor(ys)?;
        let tw = get_tensor(w)?;

        match get_opt_tensor(b)? {
            None => {
                let per_sample = vmap_grad(
                    |args| {
                        let pred = args[1].matmul(&args[0].t()?)?;
                        pred.sub(&args[2])?.square()?.mean_dims(&[], false)
                    },
                    &[0],
                    &[None, Some(0), Some(0)],
                    0,
                    &[tw, txs, tys],
                )?;
                let gw = per_sample.into_iter().next().ok_or_else(|| {
                    FireError::BackendError(
                        "fire_func_vmap_per_sample_grad_linear_mse: missing gw".into(),
                    )
                })?;
                let gwh = insert_tensor(gw)?;
                // SAFETY: Validated non-null/aligned output pointers; sequential `ptr::write`.
                unsafe {
                    std::ptr::write(out_gw, gwh);
                    if !out_gb.is_null() {
                        std::ptr::write(out_gb, 0);
                    }
                }
            }
            Some(tb) => {
                let per_sample = vmap_grad(
                    |args| {
                        let pred = args[2].matmul(&args[0].t()?)?.add(&args[1])?;
                        pred.sub(&args[3])?.square()?.mean_dims(&[], false)
                    },
                    &[0, 1],
                    &[None, None, Some(0), Some(0)],
                    0,
                    &[tw, tb, txs, tys],
                )?;
                let mut it = per_sample.into_iter();
                let gw = it.next().ok_or_else(|| {
                    FireError::BackendError(
                        "fire_func_vmap_per_sample_grad_linear_mse: missing gw".into(),
                    )
                })?;
                let gb = it.next().ok_or_else(|| {
                    FireError::BackendError(
                        "fire_func_vmap_per_sample_grad_linear_mse: missing gb".into(),
                    )
                })?;
                let gwh = insert_tensor(gw)?;
                let gbh = if out_gb.is_null() {
                    None
                } else {
                    match insert_tensor(gb) {
                        Ok(h) => Some(h),
                        Err(err) => {
                            let _ = remove_tensor(gwh);
                            return Err(err);
                        }
                    }
                };
                // SAFETY: Validated non-null/aligned output pointers; sequential `ptr::write`.
                unsafe {
                    std::ptr::write(out_gw, gwh);
                    if let Some(h) = gbh {
                        std::ptr::write(out_gb, h);
                    }
                }
            }
        }
        Ok(())
    })
}

/// Computes reverse-mode Jacobian via `fire_func::jacrev` of `tanh(w @ t) + 0.5 * t[:m]^2`
/// with respect to `x`.
#[no_mangle]
pub extern "C" fn fire_func_jacrev_tanh_linear(x: u64, w: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        if tw.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fire_func_jacrev_tanh_linear expects 2D weight [m, n], got {}",
                tw.shape()
            )));
        }
        let m = tw.dims()[0];
        let jr = jacrev(
            |args| {
                let t = &args[0];
                let wt = &args[1];
                let half = Tensor::full_with_dtype(&[1], 0.5, t.dtype(), t.device())?;
                wt.matmul(t)?
                    .tanh()?
                    .add(&t.narrow(0, 0, m)?.square()?.mul(&half)?)
            },
            0,
            &[tx, tw],
        )?;
        insert_tensor(jr)
    })
}

/// Computes forward-mode Jacobian via `fire_func::jacfwd` of `tanh(w @ t) + 0.5 * t[:m]^2`
/// with respect to `x`.
#[no_mangle]
pub extern "C" fn fire_func_jacfwd_tanh_linear(x: u64, w: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        if tw.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fire_func_jacfwd_tanh_linear expects 2D weight [m, n], got {}",
                tw.shape()
            )));
        }
        let m = tw.dims()[0];
        let jf = jacfwd(
            |args| {
                let t = &args[0];
                let wt = &args[1];
                wt.matmul(t)?
                    .tanh()?
                    .add(&t.narrow(0, 0, m)?.square()?.mul_scalar(0.5)?)
            },
            0,
            &[tx, tw],
        )?;
        insert_tensor(jf)
    })
}

/// Computes exact Hessian via `fire_func::hessian` of `sum(sin(t) * t^2)` with respect to `x`.
#[no_mangle]
pub extern "C" fn fire_func_hessian_sin_sq(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let h = hessian(
            |args| {
                let t = &args[0];
                t.sin()?.mul(&t.mul(t)?)?.sum_all()
            },
            0,
            std::slice::from_ref(&tx),
        )?;
        insert_tensor(h)
    })
}

/// Builds `K` `fire_nn::Linear` models from `weights [K, Out, In]` and optional `biases [K, Out]`
/// (`biases == 0` for none), stacks their state via `fire_func::stack_module_state`, and evaluates
/// the ensemble via `fire_func::vmap_functional_call`, returning `[K, B, Out]`.
#[no_mangle]
pub extern "C" fn fire_func_ensemble_linear(xs: u64, weights: u64, biases: u64) -> u64 {
    catch_handle(|| {
        let txs = get_tensor(xs)?;
        let tw = get_tensor(weights)?;
        let tb_opt = get_opt_tensor(biases)?;

        if tw.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "fire_func_ensemble_linear expects 3D weights [K, Out, In], got {}",
                tw.shape()
            )));
        }
        let k = tw.dims()[0];
        let out_f = tw.dims()[1];
        if k == 0 {
            return Err(FireError::InvalidArgument(
                "fire_func_ensemble_linear requires K >= 1".into(),
            ));
        }

        let b_slices = match tb_opt {
            Some(ref tb) => {
                if tb.rank() != 2 || tb.dims()[0] != k || tb.dims()[1] != out_f {
                    return Err(FireError::ShapeMismatch(format!(
                        "fire_func_ensemble_linear expects 2D biases [{k}, {out_f}], got {}",
                        tb.shape()
                    )));
                }
                Some(tb.unbind(0)?)
            }
            None => None,
        };

        let w_slices = tw.unbind(0)?;
        let mut models = Vec::with_capacity(k);
        for (idx, w_k) in w_slices.into_iter().enumerate() {
            let b_k = b_slices.as_ref().map(|bs| bs[idx].clone());
            models.push(Linear::from_tensors(w_k, b_k)?);
        }

        let model_refs: Vec<&Linear> = models.iter().collect();
        let (stacked_params, stacked_buffers) = stack_module_state(&model_refs)?;
        let first_model = models.first().ok_or_else(|| {
            FireError::InvalidArgument("fire_func_ensemble_linear requires K >= 1".into())
        })?;
        let out = vmap_functional_call(
            first_model,
            &stacked_params,
            &stacked_buffers,
            &txs,
            None,
            0,
        )?;
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Low-Bit INT4 / NF4 & FakeQuantize Tensor Ops — 6 symbols
// ---------------------------------------------------------------------------

/// Dequantizes packed INT4 weights `w_packed` into `[out_features, in_features]` of `out_dtype`.
#[no_mangle]
pub extern "C" fn fire_int4_dequant(
    w_packed: u64,
    scales: u64,
    zeros: u64,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out_dtype: i32,
) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(w_packed)?;
        let ts = get_tensor(scales)?;
        let tz = get_opt_tensor(zeros)?;
        let dt = decode_dtype(out_dtype)?;
        let out = tw.int4_dequant(&ts, tz.as_ref(), out_features, in_features, group_size, dt)?;
        insert_tensor(out)
    })
}

/// Executes fused weight-only INT4 linear projection `x @ dequant(w_packed)^T [+ bias]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_int4_linear(
    x: u64,
    w_packed: u64,
    scales: u64,
    zeros: u64,
    bias: u64,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w_packed)?;
        let ts = get_tensor(scales)?;
        let tz = get_opt_tensor(zeros)?;
        let tb = get_opt_tensor(bias)?;
        let out = tx.int4_linear(
            &tw,
            &ts,
            tz.as_ref(),
            tb.as_ref(),
            out_features,
            in_features,
            group_size,
        )?;
        insert_tensor(out)
    })
}

/// Dequantizes packed QLoRA NF4 weights `w_packed` into `[out_features, in_features]` of `out_dtype`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_nf4_dequant(
    w_packed: u64,
    absmax: u64,
    dq_scales: u64,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    out_dtype: i32,
) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(w_packed)?;
        let ta = get_tensor(absmax)?;
        let tdq = get_opt_tensor(dq_scales)?;
        let dt = decode_dtype(out_dtype)?;
        let out = tw.nf4_dequant(
            &ta,
            tdq.as_ref(),
            out_features,
            in_features,
            block_size,
            dq_block_size,
            dt,
        )?;
        insert_tensor(out)
    })
}

/// Executes fused weight-only QLoRA NF4 linear projection `x @ dequant_nf4(w_packed)^T [+ bias]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_nf4_linear(
    x: u64,
    w_packed: u64,
    absmax: u64,
    dq_scales: u64,
    bias: u64,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w_packed)?;
        let ta = get_tensor(absmax)?;
        let tdq = get_opt_tensor(dq_scales)?;
        let tb = get_opt_tensor(bias)?;
        let out = tx.nf4_linear(
            &tw,
            &ta,
            tdq.as_ref(),
            tb.as_ref(),
            out_features,
            in_features,
            block_size,
            dq_block_size,
        )?;
        insert_tensor(out)
    })
}

/// Applies per-tensor affine fake quantization with Straight-Through Estimator (STE) gradients.
#[no_mangle]
pub extern "C" fn fire_fake_quantize_per_tensor(
    x: u64,
    scale: f64,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = tx.fake_quantize_per_tensor_affine(scale, zero_point, quant_min, quant_max)?;
        insert_tensor(out)
    })
}

/// Applies per-channel affine fake quantization along `axis` with STE gradients.
#[no_mangle]
pub extern "C" fn fire_fake_quantize_per_channel(
    x: u64,
    scale: u64,
    zero_point: u64,
    axis: isize,
    quant_min: i32,
    quant_max: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ts = get_tensor(scale)?;
        let tz = get_tensor(zero_point)?;
        let out = tx.fake_quantize_per_channel_affine(&ts, &tz, axis, quant_min, quant_max)?;
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Opaque `Int4Linear` Handle API — 6 symbols
// ---------------------------------------------------------------------------

/// Quantizes `weight [out_features, in_features]` and optional `bias` (`0` = none) into an opaque
/// group-wise `Int4Linear` handle.
#[no_mangle]
pub extern "C" fn fire_int4_linear_create(
    weight: u64,
    bias: u64,
    group_size: usize,
    symmetric: i32,
) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let lin = Int4Linear::quantize_from_tensors(&tw, tb.as_ref(), group_size, symmetric != 0)?;
        insert_int4_linear(lin)
    })
}

/// Runs forward projection through an `Int4Linear` handle.
#[no_mangle]
pub extern "C" fn fire_int4_linear_forward(handle: u64, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = with_int4_linear(handle, |lin| lin.forward(&tx))?;
        insert_tensor(out)
    })
}

/// Dequantizes an `Int4Linear`'s packed weights into a dense tensor of `dtype`.
#[no_mangle]
pub extern "C" fn fire_int4_linear_dequantize(handle: u64, dtype: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let w = with_int4_linear(handle, |lin| lin.dequantize_weight(dt))?;
        insert_tensor(w)
    })
}

/// Returns total packed weight storage bytes of an `Int4Linear` handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_int4_linear_weight_bytes(handle: u64) -> i64 {
    catch_i64(|| {
        with_int4_linear(handle, |lin| {
            i64::try_from(lin.weight_bytes()).map_err(|_| {
                FireError::InvalidArgument("Int4Linear weight_bytes overflows i64".into())
            })
        })
    })
}

/// Copies an `Int4Linear` handle onto `device`, returning a new `Int4Linear` handle.
#[no_mangle]
pub extern "C" fn fire_int4_linear_to_device(handle: u64, device: i32) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let moved = with_int4_linear(handle, |lin| lin.to_device(dev))?;
        insert_int4_linear(moved)
    })
}

/// Releases an `Int4Linear` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_int4_linear_free(handle: u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _ = remove_int4_linear(handle);
    }));
}

// ---------------------------------------------------------------------------
// Opaque `Nf4Linear` Handle API — 6 symbols
// ---------------------------------------------------------------------------

/// Quantizes `weight [out_features, in_features]` and optional `bias` (`0` = none) into an opaque
/// QLoRA `Nf4Linear` handle with optional double quantization.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_create(
    weight: u64,
    bias: u64,
    block_size: usize,
    double_quant: i32,
    dq_block_size: usize,
) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let lin = Nf4Linear::quantize_from_tensors(
            &tw,
            tb.as_ref(),
            block_size,
            double_quant != 0,
            dq_block_size,
        )?;
        insert_nf4_linear(lin)
    })
}

/// Runs forward projection through an `Nf4Linear` handle.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_forward(handle: u64, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = with_nf4_linear(handle, |lin| lin.forward(&tx))?;
        insert_tensor(out)
    })
}

/// Dequantizes an `Nf4Linear`'s packed weights into a dense tensor of `dtype`.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_dequantize(handle: u64, dtype: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let w = with_nf4_linear(handle, |lin| lin.dequantize_weight(dt))?;
        insert_tensor(w)
    })
}

/// Returns total packed weight storage bytes of an `Nf4Linear` handle, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_weight_bytes(handle: u64) -> i64 {
    catch_i64(|| {
        with_nf4_linear(handle, |lin| {
            i64::try_from(lin.weight_bytes()).map_err(|_| {
                FireError::InvalidArgument("Nf4Linear weight_bytes overflows i64".into())
            })
        })
    })
}

/// Copies an `Nf4Linear` handle onto `device`, returning a new `Nf4Linear` handle.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_to_device(handle: u64, device: i32) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let moved = with_nf4_linear(handle, |lin| lin.to_device(dev))?;
        insert_nf4_linear(moved)
    })
}

/// Releases an `Nf4Linear` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_nf4_linear_free(handle: u64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _ = remove_nf4_linear(handle);
    }));
}

// ---------------------------------------------------------------------------
// PTQ Observers, DynamicQuantizedLinear & DoRA — 5 symbols
// ---------------------------------------------------------------------------

/// Runs `MinMaxObserver` over `x` and writes `(scale, zero_point)` into `*out_scale` and `*out_zp`.
///
/// # Safety
/// `out_scale` and `out_zp` must be non-null, aligned, and writable pointers.
#[no_mangle]
pub unsafe extern "C" fn fire_minmax_observer_qparams(
    x: u64,
    quant_min: i32,
    quant_max: i32,
    symmetric: i32,
    eps: f64,
    out_scale: *mut f64,
    out_zp: *mut i32,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_scale, "out_scale")?;
        validate_out_ptr(out_zp, "out_zp")?;

        let tx = get_tensor(x)?;
        let mut obs = MinMaxObserver::new(quant_min, quant_max, symmetric != 0, eps)?;
        obs.observe(&tx)?;
        let (scale, zp) = obs.calculate_qparams()?;
        // SAFETY: Output pointers were validated as non-null and aligned; sequential `ptr::write`.
        unsafe {
            std::ptr::write(out_scale, scale);
            std::ptr::write(out_zp, zp);
        }
        Ok(())
    })
}

/// Runs `PerChannelMinMaxObserver` along `ch_axis` over `x` and writes per-channel `(scale, zp)`
/// tensor handles into `*out_scale` and `*out_zp`.
///
/// # Safety
/// `out_scale` and `out_zp` must be non-null, aligned, and writable `u64` pointers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_per_channel_observer_qparams(
    x: u64,
    ch_axis: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: i32,
    eps: f64,
    out_scale: *mut u64,
    out_zp: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_scale, "out_scale")?;
        validate_out_ptr(out_zp, "out_zp")?;

        let tx = get_tensor(x)?;
        let mut obs =
            PerChannelMinMaxObserver::new(ch_axis, quant_min, quant_max, symmetric != 0, eps)?;
        obs.observe(&tx)?;
        let (scales_t, zps_t) = obs.calculate_qparams()?;
        let (sh, zh) = insert_tensor_pair(scales_t, zps_t)?;
        // SAFETY: Output pointers were validated as non-null and aligned; sequential `ptr::write`.
        unsafe {
            std::ptr::write(out_scale, sh);
            std::ptr::write(out_zp, zh);
        }
        Ok(())
    })
}

/// Runs `HistogramObserver` over `x` with `bins` buckets and writes L2-optimal `(scale, zp)` into
/// `*out_scale` and `*out_zp`.
///
/// # Safety
/// `out_scale` and `out_zp` must be non-null, aligned, and writable pointers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_histogram_observer_qparams(
    x: u64,
    bins: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: i32,
    eps: f64,
    out_scale: *mut f64,
    out_zp: *mut i32,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_scale, "out_scale")?;
        validate_out_ptr(out_zp, "out_zp")?;

        let tx = get_tensor(x)?;
        let mut obs = HistogramObserver::new(bins, quant_min, quant_max, symmetric != 0, eps)?;
        obs.observe(&tx)?;
        let (scale, zp) = obs.calculate_qparams()?;
        // SAFETY: Output pointers were validated as non-null and aligned; sequential `ptr::write`.
        unsafe {
            std::ptr::write(out_scale, scale);
            std::ptr::write(out_zp, zp);
        }
        Ok(())
    })
}

/// Executes `DynamicQuantizedLinear` (per-channel Int8 weights + dynamic per-tensor uint8
/// activation fake-quantization) on `x`, `weight`, and optional `bias` (`0` = none).
#[no_mangle]
pub extern "C" fn fire_dynamic_quantized_linear_forward(x: u64, weight: u64, bias: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let base = Linear::from_tensors(tw, tb)?;
        let dyn_lin = DynamicQuantizedLinear::from_linear(&base)?;
        insert_tensor(dyn_lin.forward(&tx)?)
    })
}

/// Executes differentiable Weight-Decomposed Low-Rank Adaptation (`DoRALinear`) forward pass.
#[no_mangle]
pub extern "C" fn fire_dora_linear_forward(
    x: u64,
    weight: u64,
    bias: u64,
    lora_a: u64,
    lora_b: u64,
    magnitude: u64,
    alpha: f32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let ta = get_tensor(lora_a)?;
        let tlb = get_tensor(lora_b)?;
        let tm = get_tensor(magnitude)?;
        let dora = DoRALinear::from_tensors(tw, tb, ta, tlb, tm, alpha)?;
        insert_tensor(dora.forward(&tx)?)
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::ptr;

    use fire_tensor::Tensor;
    use fire_types::Device;

    use super::*;
    use crate::handles::{get_tensor, insert_tensor, remove_tensor};

    fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
        let t = Tensor::from_f32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    fn make_f64(vals: &[f64], shape: &[usize]) -> u64 {
        let t = Tensor::from_f64(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    #[test]
    fn test_func_transforms_ffi_all() {
        let x = make_f64(&[0.5, -0.4, 1.1, -0.9, 0.2, 0.8], &[2, 3]);
        let v = make_f64(&[0.3, -0.2, 0.7, -0.5, 0.4, 0.1], &[2, 3]);
        let w = make_f64(&[0.2, -0.6, 0.4, 0.8, 0.1, -0.3], &[2, 3]);
        let vw = make_f64(&[0.1, 0.2, -0.1, 0.0, 0.3, -0.2], &[2, 3]);
        let b = make_f64(&[0.1, -0.2], &[2]);
        let vb = make_f64(&[0.05, -0.05], &[2]);

        let (mut p_h, mut t_h) = (0u64, 0u64);
        assert_eq!(
            unsafe { fire_func_jvp_linear(x, v, w, vw, b, vb, &mut p_h, &mut t_h) },
            0
        );
        assert_ne!(p_h, 0);
        assert_ne!(t_h, 0);
        assert_eq!(get_tensor(p_h).unwrap().dims(), &[2, 2]);
        assert_eq!(get_tensor(t_h).unwrap().dims(), &[2, 2]);

        // Zero tangent for bias & no-bias paths + null pointer check
        let (mut p2, mut t2) = (0u64, 0u64);
        assert_eq!(
            unsafe { fire_func_jvp_linear(x, v, w, 0, 0, 0, &mut p2, &mut t2) },
            0
        );
        assert_eq!(
            unsafe { fire_func_jvp_linear(x, v, w, 0, 0, 0, ptr::null_mut(), &mut t2) },
            -1
        );

        let ct = make_f64(&[1.0, -0.5, 0.25, 0.75], &[2, 2]);
        let (mut vp, mut gx, mut gw, mut gb) = (0u64, 0u64, 0u64, 0u64);
        assert_eq!(
            unsafe { fire_func_vjp_linear(x, w, b, ct, &mut vp, &mut gx, &mut gw, &mut gb) },
            0
        );
        assert_ne!(vp, 0);
        assert_ne!(gx, 0);
        assert_ne!(gw, 0);
        assert_ne!(gb, 0);

        let mut gb_zero = 99u64;
        assert_eq!(
            unsafe { fire_func_vjp_linear(x, w, 0, ct, &mut vp, &mut gx, &mut gw, &mut gb_zero) },
            0
        );
        assert_eq!(gb_zero, 0);

        let y = make_f64(&[0.3, -0.1, 0.4, 0.2], &[2, 2]);
        let (mut val_h, mut gw_m, mut gb_m) = (0u64, 0u64, 0u64);
        assert_eq!(
            unsafe { fire_func_grad_linear_mse(x, y, w, b, &mut val_h, &mut gw_m, &mut gb_m) },
            0
        );
        assert_eq!(get_tensor(val_h).unwrap().rank(), 0);
        assert_eq!(get_tensor(gw_m).unwrap().dims(), &[2, 3]);
        assert_eq!(get_tensor(gb_m).unwrap().dims(), &[2]);

        // Optional bias == 0 path for grad_linear_mse & vmap_per_sample_grad_linear_mse
        let (mut val_nb, mut gw_nb, mut gb_nb) = (0u64, 0u64, 77u64);
        assert_eq!(
            unsafe { fire_func_grad_linear_mse(x, y, w, 0, &mut val_nb, &mut gw_nb, &mut gb_nb) },
            0
        );
        assert_eq!(get_tensor(val_nb).unwrap().rank(), 0);
        assert_eq!(get_tensor(gw_nb).unwrap().dims(), &[2, 3]);
        assert_eq!(gb_nb, 0);

        let (mut ps_gw, mut ps_gb) = (0u64, 0u64);
        assert_eq!(
            unsafe {
                fire_func_vmap_per_sample_grad_linear_mse(x, y, w, b, &mut ps_gw, &mut ps_gb)
            },
            0
        );
        assert_eq!(get_tensor(ps_gw).unwrap().dims(), &[2, 2, 3]);
        assert_eq!(get_tensor(ps_gb).unwrap().dims(), &[2, 2]);

        let (mut ps_gw_nb, mut ps_gb_nb) = (0u64, 88u64);
        assert_eq!(
            unsafe {
                fire_func_vmap_per_sample_grad_linear_mse(x, y, w, 0, &mut ps_gw_nb, &mut ps_gb_nb)
            },
            0
        );
        assert_eq!(get_tensor(ps_gw_nb).unwrap().dims(), &[2, 2, 3]);
        assert_eq!(ps_gb_nb, 0);

        let x1d = make_f64(&[0.4, -0.7, 1.1, -0.3], &[4]);
        let w2d = make_f64(
            &[
                0.2, -0.5, 0.8, 0.3, -0.6, 0.4, -0.2, 0.9, 0.5, 0.1, -0.7, 0.6,
            ],
            &[3, 4],
        );
        let jr = fire_func_jacrev_tanh_linear(x1d, w2d);
        let jf = fire_func_jacfwd_tanh_linear(x1d, w2d);
        assert_ne!(jr, 0);
        assert_ne!(jf, 0);
        let jr_v = get_tensor(jr).unwrap().to_f64_vec().unwrap();
        let jf_v = get_tensor(jf).unwrap().to_f64_vec().unwrap();
        for (a, b_val) in jr_v.iter().zip(&jf_v) {
            assert!((a - b_val).abs() < 1e-11);
        }

        let hh = fire_func_hessian_sin_sq(x1d);
        assert_ne!(hh, 0);
        assert_eq!(get_tensor(hh).unwrap().dims(), &[4, 4]);

        let ens_x = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let ens_w = make_f32(&[0.5; 12], &[2, 2, 3]);
        let ens_b = make_f32(&[0.1, 0.2, 0.3, 0.4], &[2, 2]);
        let ens_out = fire_func_ensemble_linear(ens_x, ens_w, ens_b);
        assert_ne!(ens_out, 0);
        assert_eq!(get_tensor(ens_out).unwrap().dims(), &[2, 2, 2]);

        for h in [
            x, v, w, vw, b, vb, p_h, t_h, p2, t2, ct, vp, gx, gw, gb, y, val_h, gw_m, gb_m, val_nb,
            gw_nb, ps_gw, ps_gb, ps_gw_nb, x1d, w2d, jr, jf, hh, ens_x, ens_w, ens_b, ens_out,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_quant_observers_and_dora_ffi_all() {
        let w = make_f32(
            &[
                0.5, -0.3, 0.8, -0.1, 0.2, 0.6, -0.4, 0.9, -0.7, 0.1, 0.4, -0.2, 0.3, -0.5, 0.7,
                0.2,
            ],
            &[4, 4],
        );
        let b = make_f32(&[0.1, -0.2, 0.3, -0.4], &[4]);
        let x = make_f32(&[1.0, -0.5, 0.25, 0.75, -0.2, 0.4, 0.6, -0.3], &[2, 4]);

        // Int4Linear handle lifecycle
        let i4 = fire_int4_linear_create(w, b, 4, 1);
        assert_ne!(i4, 0);
        assert!(fire_int4_linear_weight_bytes(i4) > 0);
        let i4_y = fire_int4_linear_forward(i4, x);
        assert_ne!(i4_y, 0);
        assert_eq!(get_tensor(i4_y).unwrap().dims(), &[2, 4]);
        let i4_dq = fire_int4_linear_dequantize(i4, 0);
        assert_ne!(i4_dq, 0);
        assert_eq!(get_tensor(i4_dq).unwrap().dims(), &[4, 4]);
        let i4_cpu = fire_int4_linear_to_device(i4, 0);
        assert_ne!(i4_cpu, 0);
        fire_int4_linear_free(i4_cpu);
        fire_int4_linear_free(i4);

        // Functional int4_dequant / int4_linear
        let i4_mod =
            Int4Linear::quantize_from_tensors(&get_tensor(w).unwrap(), None, 4, true).unwrap();
        let wp_h = insert_tensor(i4_mod.weight_packed().clone()).unwrap();
        let sc_h = insert_tensor(i4_mod.scales().clone()).unwrap();
        let dq4 = fire_int4_dequant(wp_h, sc_h, 0, 4, 4, 4, 0);
        let lin4 = fire_int4_linear(x, wp_h, sc_h, 0, b, 4, 4, 4);
        assert_ne!(dq4, 0);
        assert_ne!(lin4, 0);

        // Nf4Linear handle lifecycle + functional nf4_dequant / nf4_linear
        let nf4 = fire_nf4_linear_create(w, b, 4, 1, 2);
        assert_ne!(nf4, 0);
        assert!(fire_nf4_linear_weight_bytes(nf4) > 0);
        let nf4_y = fire_nf4_linear_forward(nf4, x);
        assert_ne!(nf4_y, 0);
        let nf4_dq = fire_nf4_linear_dequantize(nf4, 0);
        assert_ne!(nf4_dq, 0);
        let nf4_cpu = fire_nf4_linear_to_device(nf4, 0);
        assert_ne!(nf4_cpu, 0);
        fire_nf4_linear_free(nf4_cpu);
        fire_nf4_linear_free(nf4);

        let nf4_mod =
            Nf4Linear::quantize_from_tensors(&get_tensor(w).unwrap(), None, 4, false, 4).unwrap();
        let nwp_h = insert_tensor(nf4_mod.weight_packed().clone()).unwrap();
        let am_h = insert_tensor(nf4_mod.absmax().clone()).unwrap();
        let dq_nf4 = fire_nf4_dequant(nwp_h, am_h, 0, 4, 4, 4, 4, 0);
        let lin_nf4 = fire_nf4_linear(x, nwp_h, am_h, 0, b, 4, 4, 4, 4);
        assert_ne!(dq_nf4, 0);
        assert_ne!(lin_nf4, 0);

        // FakeQuantize + Observers
        let fq_t = fire_fake_quantize_per_tensor(x, 0.1, 0, -128, 127);
        assert_ne!(fq_t, 0);
        let (mut obs_s, mut obs_z) = (0.0f64, 0i32);
        assert_eq!(
            unsafe { fire_minmax_observer_qparams(x, -128, 127, 1, 1e-7, &mut obs_s, &mut obs_z) },
            0
        );
        assert!(obs_s > 0.0);
        let (mut pc_s, mut pc_z) = (0u64, 0u64);
        assert_eq!(
            unsafe {
                fire_per_channel_observer_qparams(w, 0, -128, 127, 1, 1e-7, &mut pc_s, &mut pc_z)
            },
            0
        );
        assert_ne!(pc_s, 0);
        assert_ne!(pc_z, 0);
        let fq_pc = fire_fake_quantize_per_channel(w, pc_s, pc_z, 0, -128, 127);
        assert_ne!(fq_pc, 0);
        let (mut h_s, mut h_z) = (0.0f64, 0i32);
        assert_eq!(
            unsafe { fire_histogram_observer_qparams(x, 16, 0, 255, 0, 1e-7, &mut h_s, &mut h_z) },
            0
        );
        assert!(h_s > 0.0);

        // DynamicQuantizedLinear & DoRALinear
        let dyn_y = fire_dynamic_quantized_linear_forward(x, w, b);
        assert_ne!(dyn_y, 0);
        let la = make_f32(&[0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.1], &[2, 4]);
        let lb = make_f32(&[0.2, 0.1, -0.1, 0.3, 0.0, -0.2, 0.4, -0.1], &[4, 2]);
        let mag = make_f32(&[1.0, 1.0, 1.0, 1.0], &[4]);
        let dora_y = fire_dora_linear_forward(x, w, b, la, lb, mag, 2.0);
        assert_ne!(dora_y, 0);
        assert_eq!(get_tensor(dora_y).unwrap().dims(), &[2, 4]);

        for h in [
            w, b, x, i4_y, i4_dq, wp_h, sc_h, dq4, lin4, nf4_y, nf4_dq, nwp_h, am_h, dq_nf4,
            lin_nf4, fq_t, pc_s, pc_z, fq_pc, dyn_y, la, lb, mag, dora_y,
        ] {
            let _ = remove_tensor(h);
        }
    }
}
