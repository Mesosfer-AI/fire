//! C-ABI differentiable tensor ops, INT8 quantized linear, optimizers, and Safetensors I/O.

use std::cell::RefCell;
use std::os::raw::c_char;
use std::path::Path;

use fire_backend::{
    cuda_device_count, cuda_is_available, CrossEntropyOpts, ReductionMode, SdpaOpts,
};
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_nn::{Int8Linear, Linear};
use fire_optim::{AdamW, AdamW8bit, AdamWConfig, Sgd};
use fire_tensor::{is_inference_mode, InferenceModeGuard, Tensor};
use fire_types::FireError;

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, get_tensor,
    insert_adamw, insert_adamw8bit, insert_int8_linear, insert_sgd, insert_tensor, read_cstr,
    read_slice, remove_adamw, remove_adamw8bit, remove_int8_linear, remove_sgd, remove_tensor,
    validate_out_ptr, with_adamw8bit_mut, with_adamw_mut, with_int8_linear, with_sgd_mut,
    write_out_scalar, write_slice,
};

thread_local! {
    static INFERENCE_GUARDS: RefCell<Vec<InferenceModeGuard>> = const { RefCell::new(Vec::new()) };
}

fn decode_reduction_mode(code: i32) -> Result<ReductionMode, FireError> {
    match code {
        0 => Ok(ReductionMode::None),
        1 => Ok(ReductionMode::Mean),
        2 => Ok(ReductionMode::Sum),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown reduction mode code {code} (expected 0=none, 1=mean, 2=sum)"
        ))),
    }
}

/// Executes a differentiable unary tensor operation.
///
/// Op codes: `0=Neg, 1=Abs, 2=Exp, 3=Log, 4=Sqrt, 5=Rsqrt, 6=Silu, 7=Gelu, 8=Relu, 9=Tanh, 10=Sigmoid`.
#[no_mangle]
pub extern "C" fn fire_op_unary(op_code: i32, x: u64) -> u64 {
    catch_handle(|| {
        let t = get_tensor(x)?;
        let out = match op_code {
            0 => t.neg()?,
            1 => t.abs()?,
            2 => t.exp()?,
            3 => t.log()?,
            4 => t.sqrt()?,
            5 => t.rsqrt()?,
            6 => t.silu()?,
            7 => t.gelu()?,
            8 => t.relu()?,
            9 => t.tanh()?,
            10 => t.sigmoid()?,
            11 => t.sin()?,
            12 => t.cos()?,
            13 => t.square()?,
            14 => t.reciprocal()?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown unary op code {op_code}"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Executes a broadcasting binary tensor operation.
///
/// Op codes: `0=Add, 1=Sub, 2=Mul, 3=Div, 4=Maximum, 5=Minimum`.
#[no_mangle]
pub extern "C" fn fire_op_binary(op_code: i32, a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => ta.add(&tb)?,
            1 => ta.sub(&tb)?,
            2 => ta.mul(&tb)?,
            3 => ta.div(&tb)?,
            4 => ta.maximum(&tb)?,
            5 => ta.minimum(&tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown binary op code {op_code}"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Executes a reduction along `dim` (`0=Sum, 1=Mean, 2=Var, 3=Max`).
#[no_mangle]
pub extern "C" fn fire_op_reduce(op_code: i32, x: u64, dim: isize, keepdim: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(x)?;
        let kd = keepdim != 0;
        let out = match op_code {
            0 => t.sum_dim(dim, kd)?,
            1 => t.mean_dim(dim, kd)?,
            2 => t.var_dim(dim, kd)?,
            3 => t.max_dim(dim, kd)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown reduce op code {op_code}"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Computes global maximum over all elements into a 0-D scalar tensor (`torch.max(x)`).
#[no_mangle]
pub extern "C" fn fire_op_max_all(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.max_all()?))
}

/// Computes global minimum over all elements into a 0-D scalar tensor (`torch.min(x)`).
#[no_mangle]
pub extern "C" fn fire_op_min_all(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.min_all()?))
}

/// Computes `argmax` along `dim`, returning an `I64` index tensor.
#[no_mangle]
pub extern "C" fn fire_op_argmax(x: u64, dim: isize, keepdim: i32) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.argmax_dim(dim, keepdim != 0)?))
}

/// Computes `softmax` (`log == 0`) or `log_softmax` (`log != 0`) along `dim`.
#[no_mangle]
pub extern "C" fn fire_op_softmax(x: u64, dim: isize, log: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(x)?;
        let out = if log != 0 {
            t.log_softmax(dim)?
        } else {
            t.softmax(dim)?
        };
        insert_tensor(out)
    })
}

/// Computes 2D or 3D batched matrix multiplication `a @ b`.
#[no_mangle]
pub extern "C" fn fire_op_matmul(a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(ta.matmul(&tb)?)
    })
}

/// Multiplies CUDA FP16 matrices into FP32.
#[no_mangle]
pub extern "C" fn fire_op_matmul_fp32_out(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.matmul_fp32_out(&get_tensor(b)?)?))
}

/// Applies a CUDA FP16 linear transform with FP32 master weight gradients.
#[no_mangle]
pub extern "C" fn fire_op_linear_fp32_grad(x: u64, weight: u64, fp32_out: i32) -> u64 {
    catch_handle(|| {
        insert_tensor(get_tensor(x)?.linear_fp32_grad(&get_tensor(weight)?, fp32_out != 0)?)
    })
}

/// Computes RMS normalization over the last dimension.
#[no_mangle]
pub extern "C" fn fire_op_rms_norm(x: u64, weight: u64, eps: f32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        insert_tensor(tx.rms_norm(&tw, eps)?)
    })
}

/// Computes LayerNorm over the last dimension.
#[no_mangle]
pub extern "C" fn fire_op_layer_norm(x: u64, weight: u64, bias: u64, eps: f32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_tensor(bias)?;
        insert_tensor(tx.layer_norm(&tw, &tb, eps)?)
    })
}

/// Computes mean cross-entropy loss from `logits [N, V]` and `targets [N] (I32)`.
#[no_mangle]
pub extern "C" fn fire_op_cross_entropy(logits: u64, targets: u64) -> u64 {
    catch_handle(|| {
        let tl = get_tensor(logits)?;
        let tt = get_tensor(targets)?;
        insert_tensor(tl.cross_entropy(&tt)?)
    })
}

/// Computes scaled dot-product attention `SDPA(q, k, v, is_causal)`.
#[no_mangle]
pub extern "C" fn fire_op_sdpa(q: u64, k: u64, v: u64, is_causal: i32) -> u64 {
    catch_handle(|| {
        let tq = get_tensor(q)?;
        let tk = get_tensor(k)?;
        let tv = get_tensor(v)?;
        insert_tensor(tq.sdpa(&tk, &tv, is_causal != 0)?)
    })
}

/// Computes embedding table lookup `weight[indices]`.
#[no_mangle]
pub extern "C" fn fire_op_embedding(weight: u64, indices: u64) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let ti = get_tensor(indices)?;
        insert_tensor(tw.embedding(&ti)?)
    })
}

/// Quantizes a float32 linear weight (and optional bias handle, `0` for none) into `Int8Linear`.
#[no_mangle]
pub extern "C" fn fire_int8_linear_quantize(weight: u64, bias: u64) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        let linear = Linear::from_tensors(tw, tb)?;
        let q = Int8Linear::quantize_from_linear(&linear)?;
        insert_int8_linear(q)
    })
}

/// Runs forward inference through an `Int8Linear` layer.
#[no_mangle]
pub extern "C" fn fire_int8_linear_forward(handle: u64, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = with_int8_linear(handle, |lin| lin.forward(&tx))?;
        insert_tensor(out)
    })
}

/// Returns quantized weight + scale storage bytes held by an `Int8Linear` handle.
#[no_mangle]
pub extern "C" fn fire_int8_linear_weight_bytes(handle: u64) -> i64 {
    catch_i64(|| with_int8_linear(handle, |lin| Ok(lin.weight_bytes() as i64)))
}

/// Releases an `Int8Linear` handle.
#[no_mangle]
pub extern "C" fn fire_int8_linear_free(handle: u64) -> i32 {
    catch_status(|| remove_int8_linear(handle))
}

unsafe fn collect_params(params: *const u64, num_params: usize) -> Result<Vec<Tensor>, FireError> {
    let ids = read_slice(params, num_params, "params")?;
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

/// Creates a decoupled FP32 `AdamW` optimizer over the provided parameter tensor handles.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_adamw_new(
    params: *const u64,
    num_params: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> u64 {
    catch_handle(|| {
        let list = collect_params(params, num_params)?;
        let cfg = AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        };
        insert_adamw(AdamW::new(list, cfg))
    })
}

/// Executes one `AdamW` parameter update step.
#[no_mangle]
pub extern "C" fn fire_adamw_step(handle: u64) -> i32 {
    catch_status(|| with_adamw_mut(handle, |opt| opt.step()))
}

/// Executes one `AdamW` parameter update step with fused gradient scaling `grad_scale`.
#[no_mangle]
pub extern "C" fn fire_adamw_step_scaled(handle: u64, grad_scale: f32) -> i32 {
    catch_status(|| with_adamw_mut(handle, |opt| opt.step_scaled(grad_scale)))
}

/// Exports per-parameter `AdamW` state (`step`, `exp_avg`, `exp_avg_sq`) for `param_idx` in group 0.
///
/// Writes `0` to `out_exp_avg` or `out_exp_avg_sq` when the corresponding moment buffer is absent.
///
/// # Safety
/// `out_step`, `out_exp_avg`, and `out_exp_avg_sq` must each be valid non-null aligned writable
/// pointers to a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_adamw_get_param_state(
    handle: u64,
    param_idx: usize,
    out_step: *mut u64,
    out_exp_avg: *mut u64,
    out_exp_avg_sq: *mut u64,
) -> i32 {
    catch_status(|| {
        validate_out_ptr(out_step, 1, "out_step")?;
        validate_out_ptr(out_exp_avg, 1, "out_exp_avg")?;
        validate_out_ptr(out_exp_avg_sq, 1, "out_exp_avg_sq")?;

        let (step, exp_avg, exp_avg_sq) =
            with_adamw_mut(handle, |opt| opt.get_param_state(0, param_idx))?;

        let m_handle = match exp_avg {
            Some(t) => insert_tensor(t)?,
            None => 0,
        };
        let v_handle = match exp_avg_sq {
            Some(t) => match insert_tensor(t) {
                Ok(h) => h,
                Err(err) => {
                    if m_handle != 0 {
                        let _ = remove_tensor(m_handle);
                    }
                    return Err(err);
                }
            },
            None => 0,
        };

        // SAFETY: All three pointers were validated by `validate_out_ptr` for one `u64` write.
        unsafe {
            write_out_scalar(out_step, step);
            write_out_scalar(out_exp_avg, m_handle);
            write_out_scalar(out_exp_avg_sq, v_handle);
        }
        Ok(())
    })
}

/// Restores per-parameter `AdamW` state (`step`, optional `exp_avg`/`exp_avg_sq` handles where `0`
/// means `None`) and group 0 hyperparameters for `param_idx`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_adamw_set_param_state(
    handle: u64,
    param_idx: usize,
    step: u64,
    exp_avg: u64,
    exp_avg_sq: u64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> i32 {
    catch_status(|| {
        let m_tensor = if exp_avg == 0 {
            None
        } else {
            Some(get_tensor(exp_avg)?)
        };
        let v_tensor = if exp_avg_sq == 0 {
            None
        } else {
            Some(get_tensor(exp_avg_sq)?)
        };
        let cfg = AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        };
        with_adamw_mut(handle, |opt| {
            opt.set_param_state(0, param_idx, step, m_tensor, v_tensor, cfg)
        })
    })
}

/// Attempts the packed CUDA FP32 AdamW update used in the NanoChat trial.
/// Returns 1 on update, 0 if ineligible, and -1 on error.
#[no_mangle]
pub extern "C" fn fire_adamw_f32_cuda_step(
    param: u64,
    grad: u64,
    first: u64,
    second: u64,
    decay_multiplier: f32,
    first_lerp_weight: f32,
    second_lerp_weight: f32,
    bias_correction2: f32,
    epsilon: f32,
    negative_step_size: f32,
) -> i32 {
    catch_i32(|| {
        let applied = get_tensor(param)?.try_adamw_f32_cuda_(
            &get_tensor(grad)?,
            &get_tensor(first)?,
            &get_tensor(second)?,
            [
                decay_multiplier,
                first_lerp_weight,
                second_lerp_weight,
                bias_correction2,
                epsilon,
                negative_step_size,
            ],
        )?;
        Ok(i32::from(applied))
    })
}

/// Attempts a batched packed CUDA FP32 AdamW update across `count` parameter sets.
///
/// `handles_ptr` contains `4 * count` tensor handles (`[param, grad, first, second]` per item)
/// and `coeffs_ptr` contains `7 * count` FP32 scalars
/// (`[decay, first_weight, second_weight, bias2, eps, neg_step, grad_scale]` per item).
/// Returns 1 on update, 0 if ineligible or empty, and -1 on error.
///
/// # Safety
/// `handles_ptr` must be valid for `4 * count` `u64` reads and `coeffs_ptr` for `7 * count` `f32`
/// reads when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_adamw_f32_cuda_multi_step(
    handles_ptr: *const u64,
    coeffs_ptr: *const f32,
    count: usize,
) -> i32 {
    catch_i32(|| {
        if count == 0 {
            return Ok(0);
        }
        let handle_len = count.checked_mul(4).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "fire_adamw_f32_cuda_multi_step: count {count} overflows handles length"
            ))
        })?;
        let coeff_len = count.checked_mul(7).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "fire_adamw_f32_cuda_multi_step: count {count} overflows coeffs length"
            ))
        })?;
        // SAFETY: Caller guarantees `handles_ptr` has `4 * count` valid `u64` reads and
        // `coeffs_ptr` has `7 * count` valid `f32` reads.
        let handles = unsafe { read_slice(handles_ptr, handle_len, "handles_ptr")? };
        let coeffs = unsafe { read_slice(coeffs_ptr, coeff_len, "coeffs_ptr")? };
        let mut owned = Vec::with_capacity(count);
        for i in 0..count {
            let h = &handles[i * 4..i * 4 + 4];
            let c = &coeffs[i * 7..i * 7 + 7];
            owned.push((
                get_tensor(h[0])?,
                get_tensor(h[1])?,
                get_tensor(h[2])?,
                get_tensor(h[3])?,
                [c[0], c[1], c[2], c[3], c[4], c[5], c[6]],
            ));
        }
        let refs: Vec<(&Tensor, &Tensor, &Tensor, &Tensor, [f32; 7])> = owned
            .iter()
            .map(|(p, g, m, v, c)| (p, g, m, v, *c))
            .collect();
        let applied = Tensor::try_adamw_f32_multi_cuda_(&refs)?;
        Ok(i32::from(applied))
    })
}

/// Clears gradients on all parameters tracked by an `AdamW` optimizer.
#[no_mangle]
pub extern "C" fn fire_adamw_zero_grad(handle: u64) -> i32 {
    catch_status(|| {
        with_adamw_mut(handle, |opt| {
            opt.zero_grad();
            Ok(())
        })
    })
}

/// Returns total optimizer state bytes held by an `AdamW` handle.
#[no_mangle]
pub extern "C" fn fire_adamw_state_bytes(handle: u64) -> i64 {
    catch_i64(|| with_adamw_mut(handle, |opt| Ok(opt.state_bytes() as i64)))
}

/// Releases an `AdamW` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_adamw_free(handle: u64) -> i32 {
    catch_status(|| remove_adamw(handle))
}

/// Creates a block-wise quantized 8-bit `AdamW8bit` optimizer over parameter tensor handles.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_adamw8bit_new(
    params: *const u64,
    num_params: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> u64 {
    catch_handle(|| {
        let list = collect_params(params, num_params)?;
        let cfg = AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
        };
        insert_adamw8bit(AdamW8bit::new(list, cfg))
    })
}

/// Executes one `AdamW8bit` parameter update step.
#[no_mangle]
pub extern "C" fn fire_adamw8bit_step(handle: u64) -> i32 {
    catch_status(|| with_adamw8bit_mut(handle, |opt| opt.step()))
}

/// Clears gradients on all parameters tracked by an `AdamW8bit` optimizer.
#[no_mangle]
pub extern "C" fn fire_adamw8bit_zero_grad(handle: u64) -> i32 {
    catch_status(|| {
        with_adamw8bit_mut(handle, |opt| {
            opt.zero_grad();
            Ok(())
        })
    })
}

/// Returns total quantized state bytes held by an `AdamW8bit` handle.
#[no_mangle]
pub extern "C" fn fire_adamw8bit_state_bytes(handle: u64) -> i64 {
    catch_i64(|| with_adamw8bit_mut(handle, |opt| Ok(opt.state_bytes() as i64)))
}

/// Releases an `AdamW8bit` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_adamw8bit_free(handle: u64) -> i32 {
    catch_status(|| remove_adamw8bit(handle))
}

/// Creates an `Sgd` optimizer over the provided parameter tensor handles.
///
/// # Safety
/// `params` must be valid for reads of `num_params` handles when `num_params > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sgd_new(
    params: *const u64,
    num_params: usize,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
) -> u64 {
    catch_handle(|| {
        let list = collect_params(params, num_params)?;
        insert_sgd(Sgd::new(list, lr, momentum, weight_decay))
    })
}

/// Executes one `Sgd` parameter update step.
#[no_mangle]
pub extern "C" fn fire_sgd_step(handle: u64) -> i32 {
    catch_status(|| with_sgd_mut(handle, |opt| opt.step()))
}

/// Clears gradients on all parameters tracked by an `Sgd` optimizer.
#[no_mangle]
pub extern "C" fn fire_sgd_zero_grad(handle: u64) -> i32 {
    catch_status(|| {
        with_sgd_mut(handle, |opt| {
            opt.zero_grad();
            Ok(())
        })
    })
}

/// Releases an `Sgd` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_sgd_free(handle: u64) -> i32 {
    catch_status(|| remove_sgd(handle))
}

/// Saves named tensor handles to a `.safetensors` file on disk.
///
/// # Safety
/// `path` and each entry of `names[0..count]` must be valid NUL-terminated C strings, and `handles` must be valid for reads of `count` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_safetensors_save(
    path: *const c_char,
    names: *const *const c_char,
    handles: *const u64,
    count: usize,
) -> i32 {
    catch_status(|| {
        let path_str = read_cstr(path, "path")?;
        let name_ptrs = read_slice(names, count, "names")?;
        let handle_ids = read_slice(handles, count, "handles")?;

        let mut owned: Vec<(String, Tensor)> = Vec::with_capacity(count);
        for i in 0..count {
            let name = read_cstr(name_ptrs[i], "names[i]")?.to_owned();
            let tensor = get_tensor(handle_ids[i])?;
            owned.push((name, tensor));
        }
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
        save_safetensors(Path::new(path_str), &refs)
    })
}

/// Loads tensors from a `.safetensors` file into the registry and returns a JSON map `{name: handle}`.
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_safetensors_load_json(
    path: *const c_char,
    device: i32,
) -> *mut c_char {
    catch_cstring(|| {
        let path_str = read_cstr(path, "path")?;
        let dev = decode_device(device)?;
        let loaded = load_safetensors(Path::new(path_str), dev)?;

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
    })
}

// ---------------------------------------------------------------------------
// Extended Math, Linalg, Multi-Reduce, Conv/Pool/Pad, Loss/Norm, SDPA & Mode
// ---------------------------------------------------------------------------

/// Computes elementwise `sin(x)`.
#[no_mangle]
pub extern "C" fn fire_sin(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.sin()?))
}

/// Computes elementwise `cos(x)`.
#[no_mangle]
pub extern "C" fn fire_cos(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.cos()?))
}

/// Return the FP32 residual handle and write the normalized FP16 handle.
///
/// # Safety
/// `out_norm` must point to a writable u64.
#[no_mangle]
pub unsafe extern "C" fn fire_residual_rms768(
    x: u64,
    branch: u64,
    eps: f32,
    out_norm: *mut u64,
) -> u64 {
    catch_handle(|| {
        let slot = write_slice(out_norm, 1, "out_norm")?;
        let (sum, norm) = get_tensor(x)?.residual_rms768(&get_tensor(branch)?, eps)?;
        let handle = insert_tensor(sum)?;
        match insert_tensor(norm) {
            Ok(h) => slot[0] = h,
            Err(err) => {
                let _ = remove_tensor(handle);
                return Err(err);
            }
        }
        Ok(handle)
    })
}

/// Mix FP32 residual streams and write the normalized FP16 handle.
///
/// # Safety
/// `out_norm` must point to one writable u64.
#[no_mangle]
pub unsafe extern "C" fn fire_mix_rms768(
    x: u64,
    branch: u64,
    a: u64,
    b: u64,
    eps: f32,
    out_norm: *mut u64,
) -> u64 {
    catch_handle(|| {
        let slot = write_slice(out_norm, 1, "out_norm")?;
        let (sum, norm) = get_tensor(x)?.mix_rms768(
            &get_tensor(branch)?,
            &get_tensor(a)?,
            &get_tensor(b)?,
            eps,
        )?;
        let handle = insert_tensor(sum)?;
        match insert_tensor(norm) {
            Ok(h) => slot[0] = h,
            Err(err) => {
                let _ = remove_tensor(handle);
                return Err(err);
            }
        }
        Ok(handle)
    })
}

/// Restore the MLP projection at scale four while adding the residual.
#[no_mangle]
pub extern "C" fn fire_mlp_residual4(x: u64, projection: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.mlp_residual4(&get_tensor(projection)?)?))
}

/// Fused cast and NanoChat softcap on CUDA FP16 logits.
#[no_mangle]
pub extern "C" fn fire_softcap15(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.softcap15()?))
}

/// Computes (ReLU(x) / 2)^2 on CUDA FP16/BF16/FP32 tensors.
#[no_mangle]
pub extern "C" fn fire_scaled_relu2(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.scaled_relu2()?))
}

/// Computes ReLU(x)^2 on CUDA FP16/BF16/FP32 tensors.
#[no_mangle]
pub extern "C" fn fire_relu2(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.relu2()?))
}

/// Computes `v + (scale * sigmoid(gate)).unsqueeze(-1) * ve` on CUDA FP16/BF16/FP32 tensors.
#[no_mangle]
pub extern "C" fn fire_sigmoid_gated_add(v: u64, ve: u64, gate: u64, scale: f32) -> u64 {
    catch_handle(|| {
        insert_tensor(get_tensor(v)?.sigmoid_gated_add(
            &get_tensor(ve)?,
            &get_tensor(gate)?,
            scale,
        )?)
    })
}

/// Fused half-split RoPE + unweighted RMSNorm + scalar scale (`scale * rms_norm(rope(x))`).
#[no_mangle]
pub extern "C" fn fire_rope_rms_norm(
    x: u64,
    cos: u64,
    sin: u64,
    eps: f32,
    scale: f32,
    conj: i32,
) -> u64 {
    catch_handle(|| {
        insert_tensor(get_tensor(x)?.rope_rms_norm(
            &get_tensor(cos)?,
            &get_tensor(sin)?,
            eps,
            scale,
            conj != 0,
        )?)
    })
}

/// Computes elementwise `x * x`.
#[no_mangle]
pub extern "C" fn fire_square(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.square()?))
}

/// Computes elementwise `1 / x`.
#[no_mangle]
pub extern "C" fn fire_reciprocal(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.reciprocal()?))
}

/// Clamps tensor elements into `[min, max]` with optional lower/upper bounds.
#[no_mangle]
pub extern "C" fn fire_clamp(
    x: u64,
    has_min: i32,
    min_val: f64,
    has_max: i32,
    max_val: f64,
) -> u64 {
    catch_handle(|| {
        let lo = if has_min != 0 { Some(min_val) } else { None };
        let hi = if has_max != 0 { Some(max_val) } else { None };
        insert_tensor(get_tensor(x)?.clamp(lo, hi)?)
    })
}

/// Computes `beta * bias + alpha * (mat1 @ mat2)`.
#[no_mangle]
pub extern "C" fn fire_addmm(bias: u64, mat1: u64, mat2: u64, beta: f64, alpha: f64) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(bias)?;
        let m1 = get_tensor(mat1)?;
        let m2 = get_tensor(mat2)?;
        insert_tensor(tb.addmm(&m1, &m2, beta, alpha)?)
    })
}

/// Computes 1D outer product `outer(a, b) -> [M, N]`.
#[no_mangle]
pub extern "C" fn fire_outer(a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(ta.outer(&tb)?)
    })
}

/// Reduces tensor by sum across `dims[0..num_dims]` (empty `dims` reduces all axes).
///
/// # Safety
/// `dims` must be valid for reads of `num_dims` elements when `num_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sum_dims(
    x: u64,
    dims: *const isize,
    num_dims: usize,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ds = read_slice(dims, num_dims, "dims")?;
        insert_tensor(get_tensor(x)?.sum_dims(ds, keepdim != 0)?)
    })
}

/// Reduces tensor by mean across `dims[0..num_dims]` (empty `dims` reduces all axes).
///
/// # Safety
/// `dims` must be valid for reads of `num_dims` elements when `num_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_mean_dims(
    x: u64,
    dims: *const isize,
    num_dims: usize,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ds = read_slice(dims, num_dims, "dims")?;
        insert_tensor(get_tensor(x)?.mean_dims(ds, keepdim != 0)?)
    })
}

/// Computes variance across `dims[0..num_dims]` with Bessel `correction`.
///
/// # Safety
/// `dims` must be valid for reads of `num_dims` elements when `num_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_var_ext(
    x: u64,
    dims: *const isize,
    num_dims: usize,
    correction: usize,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ds = read_slice(dims, num_dims, "dims")?;
        insert_tensor(get_tensor(x)?.var_ext(ds, correction, keepdim != 0)?)
    })
}

/// Computes `(values, indices) = x.min(dim, keepdim)`, writing the index handle into `out_indices`.
///
/// # Safety
/// `out_indices` must be null or a valid writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_min_dim(
    x: u64,
    dim: isize,
    keepdim: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        let (vals, idxs) = get_tensor(x)?.min_dim(dim, keepdim != 0)?;
        insert_pair(vals, idxs, out_indices)
    })
}

/// Computes `(values, indices) = x.max(dim, keepdim)`, writing the index handle into `out_indices`.
///
/// # Safety
/// `out_indices` must be null or a valid writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_max_dim(
    x: u64,
    dim: isize,
    keepdim: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        let (vals, idxs) = get_tensor(x)?.max_dim_with_indices(dim, keepdim != 0)?;
        insert_pair(vals, idxs, out_indices)
    })
}

/// Inserts `vals` and (when `out_indices` is non-null) `idxs`, releasing `vals` if the second
/// insert fails.
///
/// # Safety
/// `out_indices` must be null or a valid writable pointer to a `u64`.
unsafe fn insert_pair(
    vals: Tensor,
    idxs: Tensor,
    out_indices: *mut u64,
) -> fire_types::FireResult<u64> {
    if !out_indices.is_null() {
        validate_out_ptr(out_indices, 1, "out_indices")?;
    }
    let val_h = insert_tensor(vals)?;
    if !out_indices.is_null() {
        match insert_tensor(idxs) {
            Ok(idx_h) => write_out_scalar(out_indices, idx_h),
            Err(err) => {
                let _ = remove_tensor(val_h);
                return Err(err);
            }
        }
    }
    Ok(val_h)
}

/// Computes `argmin` along `dim`, returning an `I64` index tensor.
#[no_mangle]
pub extern "C" fn fire_argmin(x: u64, dim: isize, keepdim: i32) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.argmin(dim, keepdim != 0)?))
}

/// Computes Lp / Inf vector norm across `dims[0..num_dims]` (empty `dims` reduces all axes).
///
/// # Safety
/// `dims` must be valid for reads of `num_dims` elements when `num_dims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_vector_norm(
    x: u64,
    ord: f64,
    dims: *const isize,
    num_dims: usize,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ds = read_slice(dims, num_dims, "dims")?;
        insert_tensor(get_tensor(x)?.vector_norm(ord, ds, keepdim != 0)?)
    })
}

/// Computes 1D convolution (`bias == 0` for no bias).
#[no_mangle]
pub extern "C" fn fire_conv1d(
    x: u64,
    weight: u64,
    bias: u64,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        insert_tensor(tx.conv1d(&tw, tb.as_ref(), stride, padding, dilation, groups)?)
    })
}

/// Computes 2D convolution (`bias == 0` for no bias).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_conv2d(
    x: u64,
    weight: u64,
    bias: u64,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        insert_tensor(tx.conv2d(
            &tw,
            tb.as_ref(),
            [stride_h, stride_w],
            [pad_h, pad_w],
            [dil_h, dil_w],
            groups,
        )?)
    })
}

/// Computes 2D max pooling, optionally writing the argmax index tensor handle to `out_indices`.
///
/// # Safety
/// `out_indices` must be null or a valid writable pointer to a `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_max_pool2d(
    x: u64,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        let (vals, idxs) = get_tensor(x)?.max_pool2d([kh, kw], [sh, sw], [ph, pw])?;
        let val_h = insert_tensor(vals)?;
        if !out_indices.is_null() {
            let slot = write_slice(out_indices, 1, "out_indices")?;
            match insert_tensor(idxs) {
                Ok(idx_h) => slot[0] = idx_h,
                Err(err) => {
                    let _ = remove_tensor(val_h);
                    return Err(err);
                }
            }
        }
        Ok(val_h)
    })
}

/// Computes 2D average pooling.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_avg_pool2d(
    x: u64,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    count_include_pad: i32,
) -> u64 {
    catch_handle(|| {
        insert_tensor(get_tensor(x)?.avg_pool2d(
            [kh, kw],
            [sh, sw],
            [ph, pw],
            count_include_pad != 0,
        )?)
    })
}

/// Pads `x` using PyTorch last-dim-first constant padding `pad[0..pad_len]` with fill `value`.
///
/// # Safety
/// `pad` must be valid for reads of `pad_len` elements when `pad_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_pad(x: u64, pad: *const isize, pad_len: usize, value: f64) -> u64 {
    catch_handle(|| {
        let ps = read_slice(pad, pad_len, "pad")?;
        insert_tensor(get_tensor(x)?.pad(ps, value)?)
    })
}

/// Computes RMS normalization over the trailing dimension with optional `weight` (`0` = parameterless).
#[no_mangle]
pub extern "C" fn fire_rms_norm_opt(x: u64, weight: u64, eps: f32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = if weight == 0 {
            None
        } else {
            Some(get_tensor(weight)?)
        };
        insert_tensor(tx.rms_norm_opt(tw.as_ref(), eps)?)
    })
}

/// Computes scaled dot-product attention with GQA, sliding-window, and custom scale support.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_sdpa_ext(
    q: u64,
    k: u64,
    v: u64,
    is_causal: i32,
    enable_gqa: i32,
    has_window: i32,
    window_size: usize,
    has_scale: i32,
    scale: f32,
) -> u64 {
    catch_handle(|| {
        let tq = get_tensor(q)?;
        let tk = get_tensor(k)?;
        let tv = get_tensor(v)?;
        let opts = SdpaOpts {
            is_causal: is_causal != 0,
            enable_gqa: enable_gqa != 0,
            window_size: if has_window != 0 {
                Some(window_size)
            } else {
                None
            },
            scale: if has_scale != 0 { Some(scale) } else { None },
        };
        insert_tensor(tq.sdpa_ext(&tk, &tv, opts)?)
    })
}

/// Computes extended cross-entropy (`reduction`: `0=none, 1=mean, 2=sum`).
#[no_mangle]
pub extern "C" fn fire_cross_entropy_ext(
    logits: u64,
    targets: u64,
    ignore_index: i64,
    reduction: i32,
    label_smoothing: f32,
) -> u64 {
    catch_handle(|| {
        let tl = get_tensor(logits)?;
        let tt = get_tensor(targets)?;
        let opts = CrossEntropyOpts {
            ignore_index,
            reduction: decode_reduction_mode(reduction)?,
            label_smoothing,
        };
        insert_tensor(tl.cross_entropy_ext(&tt, opts)?)
    })
}

/// Computes chunked fused linear + cross-entropy (`bias == 0` for no bias).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_fused_linear_cross_entropy(
    x: u64,
    weight: u64,
    bias: u64,
    targets: u64,
    ignore_index: i64,
    reduction: i32,
    label_smoothing: f32,
    chunk_size: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = if bias == 0 {
            None
        } else {
            Some(get_tensor(bias)?)
        };
        let tt = get_tensor(targets)?;
        let opts = CrossEntropyOpts {
            ignore_index,
            reduction: decode_reduction_mode(reduction)?,
            label_smoothing,
        };
        insert_tensor(tx.fused_linear_cross_entropy(&tw, tb.as_ref(), &tt, opts, chunk_size)?)
    })
}

/// Runs reverse-mode automatic differentiation with optional `retain_graph`.
#[no_mangle]
pub extern "C" fn fire_backward_ext(handle: u64, retain_graph: i32) -> i32 {
    catch_status(|| get_tensor(handle)?.backward_ext(retain_graph != 0))
}

/// Enters an inference-mode scope on the current thread (nestable with `fire_inference_mode_exit`).
#[no_mangle]
pub extern "C" fn fire_inference_mode_enter() -> i32 {
    catch_status(|| {
        INFERENCE_GUARDS.with(|stack| stack.borrow_mut().push(InferenceModeGuard::new()));
        Ok(())
    })
}

/// Exits the innermost inference-mode scope on the current thread.
#[no_mangle]
pub extern "C" fn fire_inference_mode_exit() -> i32 {
    catch_status(|| {
        INFERENCE_GUARDS.with(|stack| {
            stack.borrow_mut().pop();
        });
        Ok(())
    })
}

/// Returns `1` if inference mode is currently active on this thread, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_is_inference_mode() -> i32 {
    catch_i32(|| Ok(i32::from(is_inference_mode())))
}

/// Returns `1` if a live CUDA driver and at least one CUDA device are available, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_cuda_is_available() -> i32 {
    catch_i32(|| Ok(i32::from(cuda_is_available())))
}

/// Returns the number of discovered CUDA devices (`0` if CUDA is unavailable).
#[no_mangle]
pub extern "C" fn fire_cuda_device_count() -> i64 {
    catch_i64(|| Ok(cuda_device_count() as i64))
}

/// Updates the learning rate of an `AdamW` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_adamw_set_lr(handle: u64, lr: f32) -> i32 {
    catch_status(|| {
        with_adamw_mut(handle, |opt| {
            opt.set_lr(lr);
            Ok(())
        })
    })
}

/// Updates the learning rate of an `Sgd` optimizer handle.
#[no_mangle]
pub extern "C" fn fire_sgd_set_lr(handle: u64, lr: f32) -> i32 {
    catch_status(|| {
        with_sgd_mut(handle, |opt| {
            opt.set_lr(lr);
            Ok(())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::Device;

    #[test]
    fn adamw_f32_cuda_multi_step_ffi_guards_and_cpu_ineligible() {
        // SAFETY: Zero-count call does not dereference pointers.
        assert_eq!(
            unsafe { fire_adamw_f32_cuda_multi_step(std::ptr::null(), std::ptr::null(), 0) },
            0
        );

        let coeffs = [0.998f32, 0.2, 0.01, 0.09, 1e-8, -0.01, 1.0];
        // SAFETY: Null handle pointer with count == 1 is rejected before reading.
        assert_eq!(
            unsafe { fire_adamw_f32_cuda_multi_step(std::ptr::null(), coeffs.as_ptr(), 1) },
            -1
        );

        let p = insert_tensor(Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu).expect("p"))
            .expect("h_p");
        let g = insert_tensor(Tensor::from_f32(&[0.5, -0.5], &[2], Device::Cpu).expect("g"))
            .expect("h_g");
        let m = insert_tensor(Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu).expect("m"))
            .expect("h_m");
        let v = insert_tensor(Tensor::from_f32(&[0.0, 0.0], &[2], Device::Cpu).expect("v"))
            .expect("h_v");
        let handles = [p, g, m, v];

        // SAFETY: Valid 4-handle and 7-coeff buffers; CPU tensors are ineligible -> returns 0.
        assert_eq!(
            unsafe { fire_adamw_f32_cuda_multi_step(handles.as_ptr(), coeffs.as_ptr(), 1) },
            0
        );
        // SAFETY: Null coeffs pointer with count == 1 is rejected -> returns -1.
        assert_eq!(
            unsafe { fire_adamw_f32_cuda_multi_step(handles.as_ptr(), std::ptr::null(), 1) },
            -1
        );
        for h in handles {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn adamw_step_scaled_and_param_state_ffi_guards_and_roundtrip() {
        let p = Tensor::from_f32(&[2.0, -4.0], &[2], Device::Cpu).expect("p");
        p.set_grad(Some(
            Tensor::from_f32(&[4.0, -8.0], &[2], Device::Cpu).expect("g"),
        ));
        let p_h = insert_tensor(p.clone()).expect("p_h");
        let params = [p_h];
        // SAFETY: `params` points to 1 valid tensor handle.
        let opt_h = unsafe { fire_adamw_new(params.as_ptr(), 1, 0.1, 0.9, 0.999, 1e-8, 0.01) };
        assert_ne!(opt_h, 0);

        let mut step_out = 99u64;
        let mut m_out = 99u64;
        let mut v_out = 99u64;
        // SAFETY: Null output pointers are rejected before dereferencing.
        assert_eq!(
            unsafe {
                fire_adamw_get_param_state(opt_h, 0, std::ptr::null_mut(), &mut m_out, &mut v_out)
            },
            -1
        );
        // SAFETY: Null output pointers are rejected before dereferencing.
        assert_eq!(
            unsafe {
                fire_adamw_get_param_state(
                    opt_h,
                    0,
                    &mut step_out,
                    std::ptr::null_mut(),
                    &mut v_out,
                )
            },
            -1
        );
        // SAFETY: Null output pointers are rejected before dereferencing.
        assert_eq!(
            unsafe {
                fire_adamw_get_param_state(
                    opt_h,
                    0,
                    &mut step_out,
                    &mut m_out,
                    std::ptr::null_mut(),
                )
            },
            -1
        );

        assert_eq!(fire_adamw_step_scaled(opt_h, f32::NAN), -1);
        assert_eq!(fire_adamw_step_scaled(opt_h, 0.25), 0);

        // SAFETY: All three output pointers are valid writable aligned `u64` pointers.
        assert_eq!(
            unsafe { fire_adamw_get_param_state(opt_h, 0, &mut step_out, &mut m_out, &mut v_out) },
            0
        );
        assert_eq!(step_out, 1);
        assert_ne!(m_out, 0);
        assert_ne!(v_out, 0);
        let m_vals = get_tensor(m_out).expect("m").to_f32_vec().expect("m vec");
        let v_vals = get_tensor(v_out).expect("v").to_f32_vec().expect("v vec");

        let p2_h = insert_tensor(Tensor::from_f32(&[2.0, -4.0], &[2], Device::Cpu).expect("p2"))
            .expect("p2_h");
        let params2 = [p2_h];
        // SAFETY: `params2` points to 1 valid tensor handle.
        let opt2_h = unsafe { fire_adamw_new(params2.as_ptr(), 1, 0.1, 0.9, 0.999, 1e-8, 0.01) };
        assert_ne!(opt2_h, 0);
        assert_eq!(
            fire_adamw_set_param_state(opt2_h, 0, 7, m_out, v_out, 0.05, 0.85, 0.99, 1e-6, 0.02),
            0
        );

        let mut step2 = 0u64;
        let mut m2_out = 0u64;
        let mut v2_out = 0u64;
        // SAFETY: All three output pointers are valid writable aligned `u64` pointers.
        assert_eq!(
            unsafe { fire_adamw_get_param_state(opt2_h, 0, &mut step2, &mut m2_out, &mut v2_out) },
            0
        );
        assert_eq!(step2, 7);
        assert_eq!(
            get_tensor(m2_out)
                .expect("m2")
                .to_f32_vec()
                .expect("m2 vec"),
            m_vals
        );
        assert_eq!(
            get_tensor(v2_out)
                .expect("v2")
                .to_f32_vec()
                .expect("v2 vec"),
            v_vals
        );

        // Zero handles reset moments to None.
        assert_eq!(
            fire_adamw_set_param_state(opt2_h, 0, 0, 0, 0, 0.05, 0.85, 0.99, 1e-6, 0.02),
            0
        );
        let mut step3 = 99u64;
        let mut m3_out = 99u64;
        let mut v3_out = 99u64;
        // SAFETY: All three output pointers are valid writable aligned `u64` pointers.
        assert_eq!(
            unsafe { fire_adamw_get_param_state(opt2_h, 0, &mut step3, &mut m3_out, &mut v3_out) },
            0
        );
        assert_eq!((step3, m3_out, v3_out), (0, 0, 0));

        let _ = fire_adamw_free(opt_h);
        let _ = fire_adamw_free(opt2_h);
        for h in [p_h, p2_h, m_out, v_out, m2_out, v2_out] {
            let _ = remove_tensor(h);
        }
    }
}
