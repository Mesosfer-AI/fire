//! C-ABI differentiable tensor ops, INT8 quantized linear, optimizers, and Safetensors I/O.

use std::os::raw::c_char;
use std::path::Path;

use fire_backend::{run_binary, BinaryOp};
use fire_nn::safetensors::{load_safetensors, save_safetensors};
use fire_nn::{Int8Linear, Linear};
use fire_optim::{AdamW, AdamW8bit, AdamWConfig, Sgd};
use fire_tensor::Tensor;
use fire_types::{FireError, Shape};

use crate::handles::{
    catch_cstring, catch_handle, catch_i64, catch_status, decode_device, get_tensor, insert_adamw,
    insert_adamw8bit, insert_int8_linear, insert_sgd, insert_tensor, read_cstr, read_slice,
    remove_adamw, remove_adamw8bit, remove_int8_linear, remove_sgd, remove_tensor,
    with_adamw8bit_mut, with_adamw_mut, with_int8_linear, with_sgd_mut,
};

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
            4 | 5 => {
                let bop = if op_code == 4 {
                    BinaryOp::Maximum
                } else {
                    BinaryOp::Minimum
                };
                let out_shape = Shape::broadcast(ta.shape(), tb.shape())?;
                let tb_safe = if ta.storage_id() == tb.storage_id() {
                    Tensor::from_bytes(&tb.to_bytes()?, tb.dims(), tb.dtype(), tb.device())?
                } else {
                    tb
                };
                let buf =
                    ta.with_view(|va| tb_safe.with_view(|vb| run_binary(bop, va, vb, &out_shape)))?;
                Tensor::from_storage_buffer(buf, out_shape, ta.dtype())
            }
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

/// Computes `argmax` along `dim`, returning an `I32` index tensor.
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
