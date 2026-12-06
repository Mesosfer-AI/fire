//! C-ABI FFI bindings for Wave 8 losses, activations, non-constant padding, spatial vision layers,
//! gradient value clipping, adaptive optimizers, and SWA/EMA `AveragedModel`.

use fire_optim::{
    clip_grad_value_, Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig,
    Adam, AdamConfig, AveragedModel, NAdam, NAdamConfig, RAdam, RAdamConfig, RMSprop,
    RMSpropConfig,
};
use fire_tensor::ops::activations::{
    celu, elu, glu, hardsigmoid, hardswish, hardtanh, leaky_relu, logsigmoid, mish, pad_with_mode,
    prelu, selu, softplus, softsign, PadMode,
};
use fire_tensor::ops::losses_ext::{
    binary_cross_entropy, binary_cross_entropy_with_logits, cosine_embedding_loss, ctc_loss,
    huber_loss, kl_div, l1_loss, mse_loss, nll_loss, smooth_l1_loss, LossReduction,
};
use fire_tensor::ops::spatial_ext::{
    adaptive_avg_pool2d, adaptive_max_pool2d, batch_norm1d, conv3d, conv_transpose1d,
    conv_transpose2d, conv_transpose3d, embedding_bag, fold_col2im, instance_norm, interpolate,
    pixel_shuffle, pixel_unshuffle, unfold_im2col, Conv3dParams, ConvTranspose1dParams,
    ConvTranspose2dParams, ConvTranspose3dParams, EmbeddingBagMode, InterpolateMode,
};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::handles::{
    catch_handle, catch_status, get_tensor, insert_adadelta, insert_adafactor, insert_adagrad,
    insert_adam, insert_averaged_model, insert_nadam, insert_radam, insert_rmsprop, insert_tensor,
    read_slice, remove_adadelta, remove_adafactor, remove_adagrad, remove_adam,
    remove_averaged_model, remove_nadam, remove_radam, remove_rmsprop, remove_tensor,
    with_adadelta_mut, with_adafactor_mut, with_adagrad_mut, with_adam_mut, with_averaged_model,
    with_averaged_model_mut, with_nadam_mut, with_radam_mut, with_rmsprop_mut, write_slice,
};

// ---------------------------------------------------------------------------
// Internal Decoding & Pointer Helpers
// ---------------------------------------------------------------------------

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

unsafe fn collect_params(params: *const u64, len: usize) -> FireResult<Vec<Tensor>> {
    let ids = unsafe { read_slice(params, len, "params")? };
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

unsafe fn read_array2(ptr: *const usize, name: &str) -> FireResult<[usize; 2]> {
    let s = unsafe { read_slice(ptr, 2, name)? };
    Ok([s[0], s[1]])
}

unsafe fn read_array3(ptr: *const usize, name: &str) -> FireResult<[usize; 3]> {
    let s = unsafe { read_slice(ptr, 3, name)? };
    Ok([s[0], s[1], s[2]])
}

fn decode_pad_mode(code: i32) -> FireResult<PadMode> {
    match code {
        0 => Ok(PadMode::Constant),
        1 => Ok(PadMode::Reflect),
        2 => Ok(PadMode::Replicate),
        3 => Ok(PadMode::Circular),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown pad mode code {code} (expected 0=Constant, 1=Reflect, 2=Replicate, 3=Circular)"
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

fn decode_interpolate_mode(code: i32) -> FireResult<InterpolateMode> {
    match code {
        0 => Ok(InterpolateMode::Nearest),
        1 => Ok(InterpolateMode::Linear),
        2 => Ok(InterpolateMode::Bilinear),
        3 => Ok(InterpolateMode::Bicubic),
        4 => Ok(InterpolateMode::Trilinear),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown interpolate mode code {code} (expected 0=Nearest, 1=Linear, 2=Bilinear, 3=Bicubic, 4=Trilinear)"
        ))),
    }
}

fn decode_align_corners(code: i32) -> FireResult<Option<bool>> {
    match code {
        -1 => Ok(None),
        0 => Ok(Some(false)),
        1 => Ok(Some(true)),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown align_corners code {code} (expected -1=None, 0=false, 1=true)"
        ))),
    }
}

fn decode_embedding_bag_mode(code: i32) -> FireResult<EmbeddingBagMode> {
    match code {
        0 => Ok(EmbeddingBagMode::Sum),
        1 => Ok(EmbeddingBagMode::Mean),
        2 => Ok(EmbeddingBagMode::Max),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown embedding_bag mode code {code} (expected 0=Sum, 1=Mean, 2=Max)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Extended Activations & Non-Constant Padding
// ---------------------------------------------------------------------------

/// Applies a Wave 8 extended activation (`0=leaky_relu, 1=elu, 2=selu, 3=celu, 4=mish,
/// 5=hardswish, 6=hardsigmoid, 7=hardtanh, 8=softplus, 9=softsign, 10=logsigmoid`).
#[no_mangle]
pub extern "C" fn fire_tensor_ext_activation(op_code: i32, x: u64, p0: f64, p1: f64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => leaky_relu(&tx, p0)?,
            1 => elu(&tx, p0)?,
            2 => selu(&tx)?,
            3 => celu(&tx, p0)?,
            4 => mish(&tx)?,
            5 => hardswish(&tx)?,
            6 => hardsigmoid(&tx)?,
            7 => hardtanh(&tx, p0, p1)?,
            8 => softplus(&tx, p0, p1)?,
            9 => softsign(&tx)?,
            10 => logsigmoid(&tx)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown ext_activation op_code {op_code} (expected 0..=10)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Applies Parametric ReLU (`prelu`) elementwise on `x` with learnable `weight`.
#[no_mangle]
pub extern "C" fn fire_tensor_prelu(x: u64, weight: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        insert_tensor(prelu(&tx, &tw)?)
    })
}

/// Applies Gated Linear Unit (`glu`) along `dim`.
#[no_mangle]
pub extern "C" fn fire_tensor_glu(x: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(glu(&tx, dim)?)
    })
}

/// Pads `x` with PyTorch last-dim-first `pad[0..pad_len]` using `mode_code`
/// (`0=Constant, 1=Reflect, 2=Replicate, 3=Circular`) and fill `value`.
///
/// # Safety
/// `pad` must be valid for reads of `pad_len` elements when `pad_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_pad_mode(
    x: u64,
    pad: *const isize,
    pad_len: usize,
    mode_code: i32,
    value: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let pad_slice = unsafe { read_slice(pad, pad_len, "pad")? };
        let mode = decode_pad_mode(mode_code)?;
        insert_tensor(pad_with_mode(&tx, pad_slice, mode, value)?)
    })
}

// ---------------------------------------------------------------------------
// Extended Losses
// ---------------------------------------------------------------------------

/// Computes Mean Squared Error loss (`reduction`: `0=None, 1=Mean, 2=Sum, 3=BatchMean`).
#[no_mangle]
pub extern "C" fn fire_loss_mse(input: u64, target: u64, reduction: i32) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(mse_loss(&ti, &tt, red)?)
    })
}

/// Computes L1 (mean absolute error) loss.
#[no_mangle]
pub extern "C" fn fire_loss_l1(input: u64, target: u64, reduction: i32) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(l1_loss(&ti, &tt, red)?)
    })
}

/// Computes Smooth L1 loss with transition threshold `beta`.
#[no_mangle]
pub extern "C" fn fire_loss_smooth_l1(input: u64, target: u64, beta: f64, reduction: i32) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(smooth_l1_loss(&ti, &tt, beta, red)?)
    })
}

/// Computes Huber loss with threshold `delta`.
#[no_mangle]
pub extern "C" fn fire_loss_huber(input: u64, target: u64, delta: f64, reduction: i32) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(huber_loss(&ti, &tt, delta, red)?)
    })
}

/// Computes numerically stable Binary Cross-Entropy with Logits (`weight`/`pos_weight == 0` for `None`).
#[no_mangle]
pub extern "C" fn fire_loss_bce_with_logits(
    input: u64,
    target: u64,
    weight: u64,
    pos_weight: u64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let tw = get_opt_tensor(weight)?;
        let tpw = get_opt_tensor(pos_weight)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(binary_cross_entropy_with_logits(
            &ti,
            &tt,
            tw.as_ref(),
            tpw.as_ref(),
            red,
        )?)
    })
}

/// Computes Binary Cross-Entropy loss on probabilities (`weight == 0` for `None`).
#[no_mangle]
pub extern "C" fn fire_loss_bce(input: u64, target: u64, weight: u64, reduction: i32) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let tw = get_opt_tensor(weight)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(binary_cross_entropy(&ti, &tt, tw.as_ref(), red)?)
    })
}

/// Computes Negative Log-Likelihood loss (`weight == 0` for `None`).
#[no_mangle]
pub extern "C" fn fire_loss_nll(
    input: u64,
    target: u64,
    weight: u64,
    ignore_index: i64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let tw = get_opt_tensor(weight)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(nll_loss(&ti, &tt, tw.as_ref(), ignore_index, red)?)
    })
}

/// Computes Kullback-Leibler divergence loss.
#[no_mangle]
pub extern "C" fn fire_loss_kl_div(
    input: u64,
    target: u64,
    reduction: i32,
    log_target: i32,
) -> u64 {
    catch_handle(|| {
        let ti = get_tensor(input)?;
        let tt = get_tensor(target)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(kl_div(&ti, &tt, red, log_target != 0)?)
    })
}

/// Computes Cosine Embedding loss over `(x1, x2, y)` with `margin`.
#[no_mangle]
pub extern "C" fn fire_loss_cosine_embedding(
    x1: u64,
    x2: u64,
    y: u64,
    margin: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let tx1 = get_tensor(x1)?;
        let tx2 = get_tensor(x2)?;
        let ty = get_tensor(y)?;
        let red = decode_reduction(reduction)?;
        insert_tensor(cosine_embedding_loss(&tx1, &tx2, &ty, margin, red)?)
    })
}

/// Computes Connectionist Temporal Classification (`ctc_loss`).
///
/// # Safety
/// `input_lengths` and `target_lengths` must be valid for reads of `batch_size` elements when `batch_size > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_loss_ctc(
    log_probs: u64,
    targets: u64,
    input_lengths: *const usize,
    target_lengths: *const usize,
    batch_size: usize,
    blank: usize,
    reduction: i32,
    zero_infinity: i32,
) -> u64 {
    catch_handle(|| {
        let tlp = get_tensor(log_probs)?;
        let ttgt = get_tensor(targets)?;
        let in_lens = unsafe { read_slice(input_lengths, batch_size, "input_lengths")? };
        let tgt_lens = unsafe { read_slice(target_lengths, batch_size, "target_lengths")? };
        let red = decode_reduction(reduction)?;
        insert_tensor(ctc_loss(
            &tlp,
            &ttgt,
            in_lens,
            tgt_lens,
            blank,
            red,
            zero_infinity != 0,
        )?)
    })
}

// ---------------------------------------------------------------------------
// Extended Spatial Vision & Sequence Ops
// ---------------------------------------------------------------------------

/// Computes 3D convolution (`bias == 0` for `None`).
///
/// # Safety
/// `stride`, `padding`, and `dilation` must each be valid for reads of 3 `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_conv3d(
    x: u64,
    w: u64,
    bias: u64,
    stride: *const usize,
    padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        let tb = get_opt_tensor(bias)?;
        let params = Conv3dParams {
            stride: unsafe { read_array3(stride, "stride")? },
            padding: unsafe { read_array3(padding, "padding")? },
            dilation: unsafe { read_array3(dilation, "dilation")? },
            groups,
        };
        insert_tensor(conv3d(&tx, &tw, tb.as_ref(), params)?)
    })
}

/// Computes 1D transposed convolution (`bias == 0` for `None`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_conv_transpose1d(
    x: u64,
    w: u64,
    bias: u64,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        let tb = get_opt_tensor(bias)?;
        let params = ConvTranspose1dParams {
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        insert_tensor(conv_transpose1d(&tx, &tw, tb.as_ref(), params)?)
    })
}

/// Computes 2D transposed convolution (`bias == 0` for `None`).
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be valid for reads of 2 `usize` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_conv_transpose2d(
    x: u64,
    w: u64,
    bias: u64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        let tb = get_opt_tensor(bias)?;
        let params = ConvTranspose2dParams {
            stride: unsafe { read_array2(stride, "stride")? },
            padding: unsafe { read_array2(padding, "padding")? },
            output_padding: unsafe { read_array2(output_padding, "output_padding")? },
            dilation: unsafe { read_array2(dilation, "dilation")? },
            groups,
        };
        insert_tensor(conv_transpose2d(&tx, &tw, tb.as_ref(), params)?)
    })
}

/// Computes 3D transposed convolution (`bias == 0` for `None`).
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be valid for reads of 3 `usize` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_conv_transpose3d(
    x: u64,
    w: u64,
    bias: u64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(w)?;
        let tb = get_opt_tensor(bias)?;
        let params = ConvTranspose3dParams {
            stride: unsafe { read_array3(stride, "stride")? },
            padding: unsafe { read_array3(padding, "padding")? },
            output_padding: unsafe { read_array3(output_padding, "output_padding")? },
            dilation: unsafe { read_array3(dilation, "dilation")? },
            groups,
        };
        insert_tensor(conv_transpose3d(&tx, &tw, tb.as_ref(), params)?)
    })
}

/// Computes 2D adaptive average pooling targeting `[out_h, out_w]`.
#[no_mangle]
pub extern "C" fn fire_adaptive_avg_pool2d(x: u64, out_h: usize, out_w: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(adaptive_avg_pool2d(&tx, [out_h, out_w])?)
    })
}

/// Computes 2D adaptive max pooling targeting `[out_h, out_w]`, writing the `indices` tensor handle
/// into `*out_indices` when `out_indices` is non-null.
///
/// # Safety
/// `out_indices` must be null or a valid writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_adaptive_max_pool2d(
    x: u64,
    out_h: usize,
    out_w: usize,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        let out_slot = if out_indices.is_null() {
            None
        } else {
            Some(unsafe { write_slice(out_indices, 1, "out_indices")? })
        };
        let tx = get_tensor(x)?;
        let (vals, indices) = adaptive_max_pool2d(&tx, [out_h, out_w])?;
        let val_h = insert_tensor(vals)?;
        if let Some(slot) = out_slot {
            match insert_tensor(indices) {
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

/// Resamples `x` to spatial `size[0..size_len]` using `mode_code`
/// (`0=Nearest, 1=Linear, 2=Bilinear, 3=Bicubic, 4=Trilinear`) and `align_corners`
/// (`-1=None, 0=Some(false), 1=Some(true)`).
///
/// # Safety
/// `size` must be valid for reads of `size_len` elements when `size_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_interpolate(
    x: u64,
    size: *const usize,
    size_len: usize,
    mode_code: i32,
    align_corners: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let sz = unsafe { read_slice(size, size_len, "size")? };
        let size_opt = if sz.is_empty() { None } else { Some(sz) };
        let mode = decode_interpolate_mode(mode_code)?;
        let ac = decode_align_corners(align_corners)?;
        insert_tensor(interpolate(&tx, size_opt, None, mode, ac)?)
    })
}

/// Extracts sliding 2D local blocks (`im2col`), matching `torch.nn.functional.unfold`.
///
/// # Safety
/// `kernel`, `stride`, `padding`, and `dilation` must each be valid for reads of 2 `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_unfold(
    x: u64,
    kernel: *const usize,
    stride: *const usize,
    padding: *const usize,
    dilation: *const usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let k = unsafe { read_array2(kernel, "kernel")? };
        let st = unsafe { read_array2(stride, "stride")? };
        let pd = unsafe { read_array2(padding, "padding")? };
        let dl = unsafe { read_array2(dilation, "dilation")? };
        insert_tensor(unfold_im2col(&tx, k, dl, pd, st)?)
    })
}

/// Combines sliding 2D local blocks (`col2im`), matching `torch.nn.functional.fold`.
///
/// # Safety
/// `output_size`, `kernel`, `stride`, `padding`, and `dilation` must each be valid for reads of 2 `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_fold(
    x: u64,
    output_size: *const usize,
    kernel: *const usize,
    stride: *const usize,
    padding: *const usize,
    dilation: *const usize,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out_sz = unsafe { read_array2(output_size, "output_size")? };
        let k = unsafe { read_array2(kernel, "kernel")? };
        let st = unsafe { read_array2(stride, "stride")? };
        let pd = unsafe { read_array2(padding, "padding")? };
        let dl = unsafe { read_array2(dilation, "dilation")? };
        insert_tensor(fold_col2im(&tx, out_sz, k, dl, pd, st)?)
    })
}

/// Rearranges `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]`.
#[no_mangle]
pub extern "C" fn fire_pixel_shuffle(x: u64, upscale_factor: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(pixel_shuffle(&tx, upscale_factor)?)
    })
}

/// Rearranges `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]`.
#[no_mangle]
pub extern "C" fn fire_pixel_unshuffle(x: u64, downscale_factor: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(pixel_unshuffle(&tx, downscale_factor)?)
    })
}

/// Functional 1D Batch Normalization over `[N, C]` or `[N, C, L]` (optional handles `0` => `None`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_batch_norm1d(
    x: u64,
    weight: u64,
    bias: u64,
    running_mean: u64,
    running_var: u64,
    training: i32,
    momentum: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_opt_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let trm = get_opt_tensor(running_mean)?;
        let trv = get_opt_tensor(running_var)?;
        insert_tensor(batch_norm1d(
            &tx,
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

/// Functional Instance Normalization over `[N, C, ...]` (optional handles `0` => `None`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_instance_norm(
    x: u64,
    weight: u64,
    bias: u64,
    running_mean: u64,
    running_var: u64,
    use_input_stats: i32,
    momentum: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_opt_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let trm = get_opt_tensor(running_mean)?;
        let trv = get_opt_tensor(running_var)?;
        insert_tensor(instance_norm(
            &tx,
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

/// Functional `embedding_bag` (`mode_code`: `0=Sum, 1=Mean, 2=Max`; `offsets == 0` / `per_sample_weights == 0` => `None`; `padding_idx < 0` => `None`).
#[no_mangle]
pub extern "C" fn fire_embedding_bag(
    weight: u64,
    indices: u64,
    offsets: u64,
    mode_code: i32,
    per_sample_weights: u64,
    padding_idx: i64,
) -> u64 {
    catch_handle(|| {
        let tw = get_tensor(weight)?;
        let tidx = get_tensor(indices)?;
        let toff = get_opt_tensor(offsets)?;
        let tpsw = get_opt_tensor(per_sample_weights)?;
        let mode = decode_embedding_bag_mode(mode_code)?;
        let pad = (padding_idx >= 0).then_some(padding_idx);
        insert_tensor(embedding_bag(
            &tw,
            &tidx,
            toff.as_ref(),
            mode,
            tpsw.as_ref(),
            pad,
        )?)
    })
}

// ---------------------------------------------------------------------------
// Gradient Clipping & Adaptive Optimizers (Group 8)
// ---------------------------------------------------------------------------

/// Clips parameter gradients elementwise in-place to `[-clip_value, +clip_value]`.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_clip_grad_value_(
    params: *const u64,
    len: usize,
    clip_value: f64,
) -> i32 {
    catch_status(|| {
        let list = unsafe { collect_params(params, len)? };
        clip_grad_value_(&list, clip_value)
    })
}

macro_rules! define_optimizer_lifecycle_ffi {
    (
        with_mut: $with_mut:ident,
        remove: $remove:ident,
        step: $step_fn:ident,
        zero_grad: $zero_fn:ident,
        set_lr: $set_lr_fn:ident,
        free: $free_fn:ident $(,)?
    ) => {
        #[no_mangle]
        pub extern "C" fn $step_fn(opt: u64) -> i32 {
            catch_status(|| $with_mut(opt, |o| o.step()))
        }

        #[no_mangle]
        pub extern "C" fn $zero_fn(opt: u64) -> i32 {
            catch_status(|| {
                $with_mut(opt, |o| {
                    o.zero_grad();
                    Ok(())
                })
            })
        }

        #[no_mangle]
        pub extern "C" fn $set_lr_fn(opt: u64, lr: f64) -> i32 {
            catch_status(|| {
                $with_mut(opt, |o| {
                    o.set_lr(lr);
                    Ok(())
                })
            })
        }

        #[no_mangle]
        pub extern "C" fn $free_fn(opt: u64) -> i32 {
            catch_status(|| $remove(opt))
        }
    };
}

/// Creates a device-resident `Adam` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_adam_new(
    params: *const u64,
    len: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    amsgrad: i32,
    maximize: i32,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = AdamConfig {
            lr,
            betas: (beta1, beta2),
            eps,
            weight_decay,
            amsgrad: amsgrad != 0,
            maximize: maximize != 0,
        };
        insert_adam(Adam::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_adam_mut,
    remove: remove_adam,
    step: fire_adam_step,
    zero_grad: fire_adam_zero_grad,
    set_lr: fire_adam_set_lr,
    free: fire_adam_free,
}

/// Creates a device-resident `RMSprop` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_rmsprop_new(
    params: *const u64,
    len: usize,
    lr: f64,
    alpha: f64,
    eps: f64,
    weight_decay: f64,
    momentum: f64,
    centered: i32,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = RMSpropConfig {
            lr,
            alpha,
            eps,
            weight_decay,
            momentum,
            centered: centered != 0,
        };
        insert_rmsprop(RMSprop::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_rmsprop_mut,
    remove: remove_rmsprop,
    step: fire_rmsprop_step,
    zero_grad: fire_rmsprop_zero_grad,
    set_lr: fire_rmsprop_set_lr,
    free: fire_rmsprop_free,
}

/// Creates a device-resident `Adagrad` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_adagrad_new(
    params: *const u64,
    len: usize,
    lr: f64,
    lr_decay: f64,
    weight_decay: f64,
    init_acc: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = AdagradConfig {
            lr,
            lr_decay,
            weight_decay,
            initial_accumulator_value: init_acc,
            eps,
        };
        insert_adagrad(Adagrad::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_adagrad_mut,
    remove: remove_adagrad,
    step: fire_adagrad_step,
    zero_grad: fire_adagrad_zero_grad,
    set_lr: fire_adagrad_set_lr,
    free: fire_adagrad_free,
}

/// Creates a device-resident `Adadelta` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_adadelta_new(
    params: *const u64,
    len: usize,
    lr: f64,
    rho: f64,
    eps: f64,
    weight_decay: f64,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = AdadeltaConfig {
            lr,
            rho,
            eps,
            weight_decay,
        };
        insert_adadelta(Adadelta::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_adadelta_mut,
    remove: remove_adadelta,
    step: fire_adadelta_step,
    zero_grad: fire_adadelta_zero_grad,
    set_lr: fire_adadelta_set_lr,
    free: fire_adadelta_free,
}

/// Creates a device-resident `NAdam` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_nadam_new(
    params: *const u64,
    len: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    momentum_decay: f64,
    decoupled_wd: i32,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = NAdamConfig {
            lr,
            betas: (beta1, beta2),
            eps,
            weight_decay,
            momentum_decay,
            decoupled_weight_decay: decoupled_wd != 0,
        };
        insert_nadam(NAdam::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_nadam_mut,
    remove: remove_nadam,
    step: fire_nadam_step,
    zero_grad: fire_nadam_zero_grad,
    set_lr: fire_nadam_set_lr,
    free: fire_nadam_free,
}

/// Creates a device-resident `RAdam` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_radam_new(
    params: *const u64,
    len: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    decoupled_wd: i32,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = RAdamConfig {
            lr,
            betas: (beta1, beta2),
            eps,
            weight_decay,
            decoupled_weight_decay: decoupled_wd != 0,
        };
        insert_radam(RAdam::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_radam_mut,
    remove: remove_radam,
    step: fire_radam_step,
    zero_grad: fire_radam_zero_grad,
    set_lr: fire_radam_set_lr,
    free: fire_radam_free,
}

/// Creates a device-resident `Adafactor` optimizer handle.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_adafactor_new(
    params: *const u64,
    len: usize,
    lr: f64,
    beta2_decay: f64,
    eps1: f64,
    eps2: f64,
    d: f64,
    weight_decay: f64,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let cfg = AdafactorConfig {
            lr,
            beta2_decay,
            eps: (eps1, eps2),
            d,
            weight_decay,
        };
        insert_adafactor(Adafactor::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_adafactor_mut,
    remove: remove_adafactor,
    step: fire_adafactor_step,
    zero_grad: fire_adafactor_zero_grad,
    set_lr: fire_adafactor_set_lr,
    free: fire_adafactor_free,
}

// ---------------------------------------------------------------------------
// SWA / EMA AveragedModel
// ---------------------------------------------------------------------------

/// Creates an `AveragedModel` handle (`is_ema != 0` uses EMA with `decay`; otherwise SWA).
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_averaged_model_new(
    params: *const u64,
    len: usize,
    is_ema: i32,
    decay: f64,
) -> u64 {
    catch_handle(|| {
        let list = unsafe { collect_params(params, len)? };
        let model = if is_ema != 0 {
            AveragedModel::ema(&list, decay)?
        } else {
            AveragedModel::swa(&list)?
        };
        insert_averaged_model(model)
    })
}

/// Updates an `AveragedModel` handle from current model parameter handles.
///
/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_averaged_model_update(
    avg: u64,
    params: *const u64,
    len: usize,
) -> i32 {
    catch_status(|| {
        let list = unsafe { collect_params(params, len)? };
        with_averaged_model_mut(avg, |m| m.update_parameters(&list))
    })
}

/// Copies averaged parameters out into destination parameter handles in-place.
///
/// # Safety
/// `dst_params` must be valid for reads of `len` handles when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_averaged_model_copy_to(
    avg: u64,
    dst_params: *const u64,
    len: usize,
) -> i32 {
    catch_status(|| {
        let list = unsafe { collect_params(dst_params, len)? };
        with_averaged_model(avg, |m| m.copy_to(&list))
    })
}

/// Returns a cloned tensor handle for averaged parameter slot `idx`.
#[no_mangle]
pub extern "C" fn fire_averaged_model_get_param(avg: u64, idx: usize) -> u64 {
    catch_handle(|| {
        let param = with_averaged_model(avg, |m| {
            m.averaged_parameters().get(idx).cloned().ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "AveragedModel parameter index {idx} out of bounds (len={})",
                    m.averaged_parameters().len()
                ))
            })
        })?;
        insert_tensor(param)
    })
}

/// Releases an `AveragedModel` handle.
#[no_mangle]
pub extern "C" fn fire_averaged_model_free(avg: u64) -> i32 {
    catch_status(|| remove_averaged_model(avg))
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use fire_types::Device;

    use super::*;

    fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
        let t = Tensor::from_f32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    fn make_i32(vals: &[i32], shape: &[usize]) -> u64 {
        let t = Tensor::from_i32(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    #[test]
    fn test_activations_losses_and_spatial_ffi() {
        let x = make_f32(&[-1.0, 0.5, 2.0, -0.25], &[2, 2]);
        for code in 0..=10 {
            let h = fire_tensor_ext_activation(code, x, 0.2, 2.0);
            assert_ne!(h, 0, "ext_activation code {code} failed");
            let _ = remove_tensor(h);
        }
        assert_eq!(fire_tensor_ext_activation(99, x, 0.0, 0.0), 0);

        let pw = make_f32(&[0.25], &[1]);
        let pr = fire_tensor_prelu(x, pw);
        assert_ne!(pr, 0);
        let gl = fire_tensor_glu(x, -1);
        assert_ne!(gl, 0);
        let pad = [1isize, 1];
        let pm = unsafe { fire_tensor_pad_mode(x, pad.as_ptr(), 2, 1, 0.0) };
        assert_ne!(pm, 0);
        assert_eq!(get_tensor(pm).unwrap().dims(), &[2, 4]);

        // Losses
        let t = make_f32(&[0.2, 0.8, 0.4, 0.6], &[2, 2]);
        let p = make_f32(&[0.3, 0.7, 0.5, 0.5], &[2, 2]);
        for h in [
            fire_loss_mse(x, t, 1),
            fire_loss_l1(x, t, 1),
            fire_loss_smooth_l1(x, t, 1.0, 1),
            fire_loss_huber(x, t, 1.0, 1),
            fire_loss_bce_with_logits(x, t, 0, 0, 1),
            fire_loss_bce(p, t, 0, 1),
            fire_loss_kl_div(x, p, 3, 0),
        ] {
            assert_ne!(h, 0);
            let _ = remove_tensor(h);
        }
        let nll_tgt = make_i32(&[0, 1], &[2]);
        let nll_h = fire_loss_nll(x, nll_tgt, 0, -100, 1);
        assert_ne!(nll_h, 0);
        let cos_y = make_f32(&[1.0, -1.0], &[2]);
        let cos_h = fire_loss_cosine_embedding(x, t, cos_y, 0.0, 1);
        assert_ne!(cos_h, 0);

        let ctc_lp = make_f32(&[-0.5; 12], &[4, 1, 3]);
        let ctc_tgt = make_i32(&[1, 2], &[2]);
        let in_l = [4usize];
        let tgt_l = [2usize];
        let ctc_h =
            unsafe { fire_loss_ctc(ctc_lp, ctc_tgt, in_l.as_ptr(), tgt_l.as_ptr(), 1, 0, 1, 0) };
        assert_ne!(ctc_h, 0);

        // Spatial ops
        let img = make_f32(&[1.0; 16], &[1, 1, 4, 4]);
        let aavg = fire_adaptive_avg_pool2d(img, 2, 2);
        let mut idx_h = 0u64;
        let amax = unsafe { fire_adaptive_max_pool2d(img, 2, 2, &mut idx_h) };
        assert_ne!(aavg, 0);
        assert_ne!(amax, 0);
        assert_ne!(idx_h, 0);
        let sz = [6usize, 6];
        let interp = unsafe { fire_interpolate(img, sz.as_ptr(), 2, 2, 0) };
        assert_eq!(get_tensor(interp).unwrap().dims(), &[1, 1, 6, 6]);

        let k2 = [2usize, 2];
        let s2 = [2usize, 2];
        let p2 = [0usize, 0];
        let d2 = [1usize, 1];
        let unf = unsafe { fire_unfold(img, k2.as_ptr(), s2.as_ptr(), p2.as_ptr(), d2.as_ptr()) };
        assert_ne!(unf, 0);
        let out_sz = [4usize, 4];
        let fld = unsafe {
            fire_fold(
                unf,
                out_sz.as_ptr(),
                k2.as_ptr(),
                s2.as_ptr(),
                p2.as_ptr(),
                d2.as_ptr(),
            )
        };
        assert_eq!(get_tensor(fld).unwrap().dims(), &[1, 1, 4, 4]);

        let ps_in = make_f32(&[1.0; 16], &[1, 4, 2, 2]);
        let ps = fire_pixel_shuffle(ps_in, 2);
        assert_eq!(get_tensor(ps).unwrap().dims(), &[1, 1, 4, 4]);
        let pus = fire_pixel_unshuffle(ps, 2);
        assert_eq!(get_tensor(pus).unwrap().dims(), &[1, 4, 2, 2]);

        let bn_x = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 2, 2]);
        let bn_h = fire_batch_norm1d(bn_x, 0, 0, 0, 0, 1, 0.1, 1e-5);
        assert_ne!(bn_h, 0);
        let in_h = fire_instance_norm(bn_x, 0, 0, 0, 0, 1, 0.1, 1e-5);
        assert_ne!(in_h, 0);

        let eb_w = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let eb_idx = make_i32(&[0, 1, 2], &[3]);
        let eb_off = make_i32(&[0, 2], &[2]);
        let eb_h = fire_embedding_bag(eb_w, eb_idx, eb_off, 1, 0, -1);
        assert_eq!(get_tensor(eb_h).unwrap().dims(), &[2, 2]);

        // Null pointer rejected safely
        assert_eq!(
            unsafe { fire_unfold(img, ptr::null(), s2.as_ptr(), p2.as_ptr(), d2.as_ptr()) },
            0
        );

        for h in [
            x, pw, pr, gl, pm, t, p, nll_tgt, nll_h, cos_y, cos_h, ctc_lp, ctc_tgt, ctc_h, img,
            aavg, amax, idx_h, interp, unf, fld, ps_in, ps, pus, bn_x, bn_h, in_h, eb_w, eb_idx,
            eb_off, eb_h,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_optimizers_clip_and_averaged_model_ffi() {
        let make_param = || {
            let p = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)
                .unwrap()
                .with_requires_grad(true);
            p.set_grad(Some(
                Tensor::from_f32(&[5.0, -4.0], &[2], Device::Cpu).unwrap(),
            ));
            insert_tensor(p).unwrap()
        };

        let p_clip = make_param();
        assert_eq!(unsafe { fire_clip_grad_value_(&p_clip, 1, 1.5) }, 0);
        let clipped = get_tensor(p_clip)
            .unwrap()
            .grad()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(clipped, vec![1.5, -1.5]);
        let _ = remove_tensor(p_clip);

        // Exercise all 7 adaptive optimizers
        let p0 = make_param();
        let o0 = unsafe { fire_adam_new(&p0, 1, 0.1, 0.9, 0.999, 1e-8, 0.0, 1, 0) };
        assert_eq!(fire_adam_step(o0), 0);
        assert_eq!(fire_adam_set_lr(o0, 0.05), 0);
        assert_eq!(fire_adam_zero_grad(o0), 0);
        assert_eq!(fire_adam_free(o0), 0);

        let p1 = make_param();
        let o1 = unsafe { fire_rmsprop_new(&p1, 1, 0.1, 0.99, 1e-8, 0.0, 0.1, 1) };
        assert_eq!(fire_rmsprop_step(o1), 0);
        assert_eq!(fire_rmsprop_set_lr(o1, 0.05), 0);
        assert_eq!(fire_rmsprop_zero_grad(o1), 0);
        assert_eq!(fire_rmsprop_free(o1), 0);

        let p2 = make_param();
        let o2 = unsafe { fire_adagrad_new(&p2, 1, 0.1, 0.0, 0.0, 0.0, 1e-10) };
        assert_eq!(fire_adagrad_step(o2), 0);
        assert_eq!(fire_adagrad_set_lr(o2, 0.05), 0);
        assert_eq!(fire_adagrad_zero_grad(o2), 0);
        assert_eq!(fire_adagrad_free(o2), 0);

        let p3 = make_param();
        let o3 = unsafe { fire_adadelta_new(&p3, 1, 1.0, 0.9, 1e-6, 0.0) };
        assert_eq!(fire_adadelta_step(o3), 0);
        assert_eq!(fire_adadelta_set_lr(o3, 0.5), 0);
        assert_eq!(fire_adadelta_zero_grad(o3), 0);
        assert_eq!(fire_adadelta_free(o3), 0);

        let p4 = make_param();
        let o4 = unsafe { fire_nadam_new(&p4, 1, 0.01, 0.9, 0.999, 1e-8, 0.0, 0.004, 0) };
        assert_eq!(fire_nadam_step(o4), 0);
        assert_eq!(fire_nadam_set_lr(o4, 0.005), 0);
        assert_eq!(fire_nadam_zero_grad(o4), 0);
        assert_eq!(fire_nadam_free(o4), 0);

        let p5 = make_param();
        let o5 = unsafe { fire_radam_new(&p5, 1, 0.01, 0.9, 0.999, 1e-8, 0.0, 0) };
        assert_eq!(fire_radam_step(o5), 0);
        assert_eq!(fire_radam_set_lr(o5, 0.005), 0);
        assert_eq!(fire_radam_zero_grad(o5), 0);
        assert_eq!(fire_radam_free(o5), 0);

        let p6 = make_param();
        let o6 = unsafe { fire_adafactor_new(&p6, 1, 0.01, -0.8, 1e-30, 1e-3, 1.0, 0.0) };
        assert_eq!(fire_adafactor_step(o6), 0);
        assert_eq!(fire_adafactor_set_lr(o6, 0.005), 0);
        assert_eq!(fire_adafactor_zero_grad(o6), 0);
        assert_eq!(fire_adafactor_free(o6), 0);

        // AveragedModel (EMA)
        let a0 = make_f32(&[1.0, 2.0], &[2]);
        let a1 = make_f32(&[3.0, 6.0], &[2]);
        let dst = make_f32(&[0.0, 0.0], &[2]);
        let avg = unsafe { fire_averaged_model_new(&a0, 1, 1, 0.5) };
        assert_ne!(avg, 0);
        assert_eq!(unsafe { fire_averaged_model_update(avg, &a0, 1) }, 0);
        assert_eq!(unsafe { fire_averaged_model_update(avg, &a1, 1) }, 0);
        let got = fire_averaged_model_get_param(avg, 0);
        assert_eq!(
            get_tensor(got).unwrap().to_f32_vec().unwrap(),
            vec![2.0, 4.0]
        );
        assert_eq!(unsafe { fire_averaged_model_copy_to(avg, &dst, 1) }, 0);
        assert_eq!(
            get_tensor(dst).unwrap().to_f32_vec().unwrap(),
            vec![2.0, 4.0]
        );
        assert_eq!(fire_averaged_model_free(avg), 0);

        for h in [p0, p1, p2, p3, p4, p5, p6, a0, a1, dst, got] {
            let _ = remove_tensor(h);
        }
    }
}
