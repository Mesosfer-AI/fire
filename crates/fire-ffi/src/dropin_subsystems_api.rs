//! Wave 11 C-ABI entrypoints for Group 26B `nn` drop-in layers, optimizers (`Adamax`, `ASGD`,
//! `Rprop`, `SparseAdam`), bijective transforms & extended distributions, and sparse CSC /
//! `spdiags` / `spsolve` / `sparse_sum` / `sparse_softmax` operations.

use std::os::raw::c_char;

use fire_distributions::{
    AbsTransform, AffineTransform, AnyTransform, Binomial, Cauchy, Chi2, ComposeTransform,
    Distribution, ExpTransform, Geometric, HalfCauchy, HalfNormal, IdentityTransform, Independent,
    LKJCholesky, LogNormal, LogisticNormal, LowerCholeskyTransform, MixtureSameFamily, Multinomial,
    NegativeBinomial, Normal, OneHotCategorical, Pareto, Poisson, PowerTransform, RelaxedBernoulli,
    RelaxedOneHotCategorical, ReshapeTransform, SigmoidTransform, SoftplusTransform,
    StickBreakingTransform, StudentT, TanhTransform, Transform, TransformedDistribution, VonMises,
    Weibull, Wishart,
};
use fire_nn::dropin_layers::{
    alpha_dropout, dropout1d, dropout2d, dropout3d, fractional_max_pool2d, fractional_max_pool3d,
    hardshrink, lp_pool1d, lp_pool2d, lp_pool3d, max_unpool1d, max_unpool3d, multi_margin_loss,
    multilabel_margin_loss, multilabel_soft_margin_loss, normalize_lp, pad3d_mode, relu6, rrelu,
    soft_margin_loss, softmin, softshrink, tanhshrink, threshold, CrossEntropyLoss, ReductionMode,
};
use fire_optim::{
    ASGDConfig, Adamax, AdamaxConfig, Rprop, RpropConfig, SparseAdam, SparseAdamConfig, ASGD,
};
use fire_sparse::{
    sparse_log_softmax, sparse_softmax, sparse_sum, spdiags, spsolve, spsolve_csc, SparseCscTensor,
};
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult, Shape};
use serde_json::json;

use crate::handles::{
    catch_cstring, catch_handle, catch_status, get_tensor, insert_adamax, insert_asgd,
    insert_rprop, insert_sparse_adam, insert_sparse_coo, insert_sparse_csc, insert_sparse_csr,
    insert_tensor, insert_transform, read_cstr, read_slice, remove_adamax, remove_asgd,
    remove_rprop, remove_sparse_adam, remove_sparse_csc, remove_tensor, remove_transform,
    with_adam_mut, with_adamax_mut, with_adamw8bit_mut, with_adamw_mut, with_asgd_mut,
    with_distribution, with_muon_mut, with_nadam_mut, with_radam_mut, with_rmsprop_mut,
    with_rprop_mut, with_sgd_mut, with_sparse_adam_mut, with_sparse_coo, with_sparse_csc,
    with_sparse_csr, with_transform, write_slice,
};
use crate::indexing_api::with_gen_or_default;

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

/// # Safety
/// `params` must be valid for reads of `len` handles when `len > 0`.
unsafe fn collect_params(params: *const u64, len: usize) -> FireResult<Vec<Tensor>> {
    // SAFETY: Caller guarantees `params` is readable for `len` `u64` handles when `len > 0`.
    let ids = unsafe { read_slice(params, len, "params")? };
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

/// # Safety
/// `ptr` must be valid for reads of 2 `usize` elements.
unsafe fn read_array2(ptr: *const usize, name: &str) -> FireResult<[usize; 2]> {
    // SAFETY: Caller guarantees `ptr` is readable for 2 `usize` elements.
    let s = unsafe { read_slice(ptr, 2, name)? };
    Ok([s[0], s[1]])
}

/// # Safety
/// `ptr` must be valid for reads of 3 `usize` elements.
unsafe fn read_array3(ptr: *const usize, name: &str) -> FireResult<[usize; 3]> {
    // SAFETY: Caller guarantees `ptr` is readable for 3 `usize` elements.
    let s = unsafe { read_slice(ptr, 3, name)? };
    Ok([s[0], s[1], s[2]])
}

/// Inserts `primary` and (when `out_secondary` is non-null) `secondary` atomically, rolling back
/// `primary` if inserting or writing `secondary` fails.
///
/// # Safety
/// `out_secondary` must be null or valid and aligned for writing a single `u64`.
unsafe fn store_primary_and_opt_secondary(
    primary: Tensor,
    secondary: Tensor,
    out_secondary: *mut u64,
    name: &str,
) -> FireResult<u64> {
    let primary_h = insert_tensor(primary)?;
    if !out_secondary.is_null() {
        // SAFETY: Caller guarantees non-null `out_secondary` is writable for one `u64`;
        // `write_slice` validates alignment before dereferencing.
        let slot = match unsafe { write_slice(out_secondary, 1, name) } {
            Ok(s) => s,
            Err(err) => {
                let _ = remove_tensor(primary_h);
                return Err(err);
            }
        };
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

fn decode_reduction_mode(code: i32) -> FireResult<ReductionMode> {
    match code {
        0 => Ok(ReductionMode::None),
        1 => Ok(ReductionMode::Mean),
        2 => Ok(ReductionMode::Sum),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown reduction code {code} (expected 0=None, 1=Mean, 2=Sum)"
        ))),
    }
}

fn eval_distribution<D: Distribution>(
    dist: &D,
    op_code: i32,
    value: u64,
    sample_shape: &[usize],
    gen_handle: u64,
) -> FireResult<Tensor> {
    match op_code {
        0 => {
            let v = get_tensor(value)?;
            dist.log_prob(&v)
        }
        1 => with_gen_or_default(gen_handle, |rng| dist.sample(sample_shape, rng)),
        2 => with_gen_or_default(gen_handle, |rng| dist.rsample(sample_shape, rng)),
        3 => dist.entropy(),
        4 => dist.mean(),
        5 => dist.variance(),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown distribution op_code {op_code} (expected 0=log_prob, 1=sample, 2=rsample, 3=entropy, 4=mean, 5=variance)"
        ))),
    }
}

fn decode_scalar_or_pair_param(
    t1: u64,
    t2: u64,
    extra_i64: i64,
    extra_f64: f64,
) -> FireResult<(Tensor, Tensor)> {
    if t2 != 0 {
        Ok((get_tensor(t1)?, get_tensor(t2)?))
    } else {
        let p = get_tensor(t1)?;
        let scalar_val = if extra_f64 != 0.0 {
            extra_f64
        } else {
            extra_i64 as f64
        };
        let s = Tensor::full_with_dtype(&[], scalar_val, p.dtype(), p.device())?;
        Ok((s, p))
    }
}

// ---------------------------------------------------------------------------
// 1. NN Drop-in Activations, Pooling, Unpooling, 3D Padding & Margin Losses (Symbols 1-6)
// ---------------------------------------------------------------------------

/// Dispatches Wave 11 NN drop-in activations, channel/alpha dropouts, and `L_p` normalization:
/// `0=relu6, 1=rrelu, 2=hardshrink, 3=softshrink, 4=tanhshrink, 5=threshold, 6=softmin,`
/// `7=dropout1d, 8=dropout2d, 9=dropout3d, 10=alpha_dropout, 11=normalize_lp`.
#[no_mangle]
pub extern "C" fn fire_nn_dropin_act(
    op_code: i32,
    x: u64,
    p1: f64,
    p2: f64,
    dim: isize,
    training: i32,
    gen_handle: u64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let train = training != 0;
        let out = match op_code {
            0 => relu6(&tx)?,
            1 => with_gen_or_default(gen_handle, |rng| rrelu(&tx, p1, p2, train, Some(rng)))?,
            2 => hardshrink(&tx, p1)?,
            3 => softshrink(&tx, p1)?,
            4 => tanhshrink(&tx)?,
            5 => threshold(&tx, p1, p2)?,
            6 => softmin(&tx, dim)?,
            7 => with_gen_or_default(gen_handle, |rng| dropout1d(&tx, p1, train, Some(rng)))?,
            8 => with_gen_or_default(gen_handle, |rng| dropout2d(&tx, p1, train, Some(rng)))?,
            9 => with_gen_or_default(gen_handle, |rng| dropout3d(&tx, p1, train, Some(rng)))?,
            10 => with_gen_or_default(gen_handle, |rng| alpha_dropout(&tx, p1, train, Some(rng)))?,
            11 => normalize_lp(&tx, p1, dim, p2)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_nn_dropin_act op_code {op_code} (expected 0..=11)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes 1D, 2D, or 3D `L_p` power-average pooling (`torch.nn.functional.lp_pool{1,2,3}d`).
///
/// # Safety
/// - `kernel` must be valid for reads of `ndim` `usize` elements (`ndim` in `{1, 2, 3}`).
/// - When `has_stride != 0`, `stride` must be valid for reads of `ndim` `usize` elements.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_lp_pool(
    ndim: i32,
    x: u64,
    norm_type: f64,
    kernel: *const usize,
    stride: *const usize,
    has_stride: i32,
    ceil_mode: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let cm = ceil_mode != 0;
        let out = match ndim {
            1 => {
                // SAFETY: Caller guarantees `kernel` is readable for 1 `usize`.
                let k = unsafe { read_slice(kernel, 1, "kernel")? }[0];
                let s = if has_stride != 0 {
                    // SAFETY: Caller guarantees `stride` is readable for 1 `usize` when `has_stride != 0`.
                    Some(unsafe { read_slice(stride, 1, "stride")? }[0])
                } else {
                    None
                };
                lp_pool1d(&tx, norm_type, k, s, cm)?
            }
            2 => {
                // SAFETY: Caller guarantees `kernel` is readable for 2 `usize`s.
                let k = unsafe { read_array2(kernel, "kernel")? };
                let s = if has_stride != 0 {
                    // SAFETY: Caller guarantees `stride` is readable for 2 `usize`s when `has_stride != 0`.
                    Some(unsafe { read_array2(stride, "stride")? })
                } else {
                    None
                };
                lp_pool2d(&tx, norm_type, k, s, cm)?
            }
            3 => {
                // SAFETY: Caller guarantees `kernel` is readable for 3 `usize`s.
                let k = unsafe { read_array3(kernel, "kernel")? };
                let s = if has_stride != 0 {
                    // SAFETY: Caller guarantees `stride` is readable for 3 `usize`s when `has_stride != 0`.
                    Some(unsafe { read_array3(stride, "stride")? })
                } else {
                    None
                };
                lp_pool3d(&tx, norm_type, k, s, cm)?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_nn_lp_pool: unsupported ndim {ndim} (expected 1, 2, or 3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes 2D or 3D fractional max pooling (`torch.nn.functional.fractional_max_pool{2,3}d`),
/// writing the indices tensor handle to `out_indices` when non-null.
///
/// # Safety
/// - `kernel` and `output_size` must each be valid for reads of `ndim` `usize` elements (`ndim` in `{2, 3}`).
/// - `out_indices` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_fractional_max_pool(
    ndim: i32,
    x: u64,
    kernel: *const usize,
    output_size: *const usize,
    rand_samples: u64,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let rs = get_opt_tensor(rand_samples)?;
        let (out, idx) = match ndim {
            2 => {
                // SAFETY: Caller guarantees `kernel` and `output_size` are readable for 2 `usize`s.
                let k = unsafe { read_array2(kernel, "kernel")? };
                // SAFETY: Caller guarantees `output_size` is readable for 2 `usize`s.
                let os = unsafe { read_array2(output_size, "output_size")? };
                fractional_max_pool2d(&tx, k, os, rs.as_ref())?
            }
            3 => {
                // SAFETY: Caller guarantees `kernel` and `output_size` are readable for 3 `usize`s.
                let k = unsafe { read_array3(kernel, "kernel")? };
                // SAFETY: Caller guarantees `output_size` is readable for 3 `usize`s.
                let os = unsafe { read_array3(output_size, "output_size")? };
                fractional_max_pool3d(&tx, k, os, rs.as_ref())?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_nn_fractional_max_pool: unsupported ndim {ndim} (expected 2 or 3)"
                )));
            }
        };
        // SAFETY: Caller guarantees `out_indices` is null or valid for writing a `u64`.
        unsafe { store_primary_and_opt_secondary(out, idx, out_indices, "out_indices") }
    })
}

/// Computes 1D, 2D, or 3D partial inverse of max pooling (`torch.nn.functional.max_unpool{1,2,3}d`).
///
/// # Safety
/// - `kernel` and `padding` must each be valid for reads of `ndim` `usize` elements (`ndim` in `{1, 2, 3}`).
/// - `stride` must be null (defaulting to `kernel`) or valid for reads of `ndim` `usize` elements.
/// - `output_size_len` must be `0` (omitted) or equal to `ndim`; when `output_size_len > 0`,
///   `output_size` must be non-null and valid for reads of `output_size_len` `usize` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_nn_max_unpool_nd(
    ndim: i32,
    x: u64,
    indices: u64,
    kernel: *const usize,
    stride: *const usize,
    padding: *const usize,
    output_size: *const usize,
    output_size_len: usize,
) -> u64 {
    catch_handle(|| {
        let ndim_usize: usize = match ndim {
            1 => 1,
            2 => 2,
            3 => 3,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_nn_max_unpool_nd: unsupported ndim {ndim} (expected 1, 2, or 3)"
                )));
            }
        };
        if output_size_len != 0 && output_size_len != ndim_usize {
            return Err(FireError::InvalidArgument(format!(
                "fire_nn_max_unpool_nd: output_size_len ({output_size_len}) must be 0 or match ndim ({ndim_usize})"
            )));
        }
        let os_slice = if output_size_len > 0 {
            // SAFETY: Caller guarantees `output_size` is readable for `output_size_len` `usize`
            // elements; `read_slice` validates non-null, alignment, and length bounds before
            // calling `std::slice::from_raw_parts(output_size, output_size_len)`.
            Some(unsafe { read_slice(output_size, output_size_len, "output_size")? })
        } else {
            None
        };
        let tx = get_tensor(x)?;
        let tidx = get_tensor(indices)?;
        let out = match ndim_usize {
            1 => {
                // SAFETY: Caller guarantees `kernel` is readable for 1 `usize`.
                let k = unsafe { read_slice(kernel, 1, "kernel")? }[0];
                let s = if stride.is_null() {
                    None
                } else {
                    // SAFETY: Caller guarantees non-null `stride` is readable for 1 `usize`.
                    Some(unsafe { read_slice(stride, 1, "stride")? }[0])
                };
                // SAFETY: Caller guarantees `padding` is readable for 1 `usize`.
                let p = unsafe { read_slice(padding, 1, "padding")? }[0];
                let os = match os_slice {
                    None => None,
                    Some(&[d0]) => Some(d0),
                    Some(_) => {
                        return Err(FireError::InvalidArgument(
                            "fire_nn_max_unpool_nd: output_size length mismatch for 1D".into(),
                        ));
                    }
                };
                max_unpool1d(&tx, &tidx, k, s, p, os)?
            }
            2 => {
                // SAFETY: Caller guarantees `kernel` is readable for 2 `usize`s.
                let k = unsafe { read_array2(kernel, "kernel")? };
                let s = if stride.is_null() {
                    None
                } else {
                    // SAFETY: Caller guarantees non-null `stride` is readable for 2 `usize`s.
                    Some(unsafe { read_array2(stride, "stride")? })
                };
                // SAFETY: Caller guarantees `padding` is readable for 2 `usize`s.
                let p = unsafe { read_array2(padding, "padding")? };
                let os = match os_slice {
                    None => None,
                    Some(&[d0, d1]) => Some([d0, d1]),
                    Some(_) => {
                        return Err(FireError::InvalidArgument(
                            "fire_nn_max_unpool_nd: output_size length mismatch for 2D".into(),
                        ));
                    }
                };
                tx.max_unpool2d(&tidx, k, s, p, os)?
            }
            3 => {
                // SAFETY: Caller guarantees `kernel` is readable for 3 `usize`s.
                let k = unsafe { read_array3(kernel, "kernel")? };
                let s = if stride.is_null() {
                    None
                } else {
                    // SAFETY: Caller guarantees non-null `stride` is readable for 3 `usize`s.
                    Some(unsafe { read_array3(stride, "stride")? })
                };
                // SAFETY: Caller guarantees `padding` is readable for 3 `usize`s.
                let p = unsafe { read_array3(padding, "padding")? };
                let os = match os_slice {
                    None => None,
                    Some(&[d0, d1, d2]) => Some([d0, d1, d2]),
                    Some(_) => {
                        return Err(FireError::InvalidArgument(
                            "fire_nn_max_unpool_nd: output_size length mismatch for 3D".into(),
                        ));
                    }
                };
                max_unpool3d(&tx, &tidx, k, s, p, os)?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "fire_nn_max_unpool_nd: unsupported ndim {ndim} (expected 1, 2, or 3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Applies 3D padding (`pad = [left, right, top, bottom, front, back]`) with mode
/// `"constant"`, `"reflect"`, `"replicate"`, or `"circular"`.
///
/// # Safety
/// - `pad` must be valid for reads of 6 `isize` elements.
/// - `mode` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_pad3d_mode(
    x: u64,
    pad: *const isize,
    mode: *const c_char,
    value: f64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        // SAFETY: Caller guarantees `pad` is readable for 6 `isize` elements.
        let ps = unsafe { read_slice(pad, 6, "pad")? };
        let pad6 = [ps[0], ps[1], ps[2], ps[3], ps[4], ps[5]];
        // SAFETY: Caller guarantees `mode` is a valid NUL-terminated UTF-8 C string.
        let mode_str = unsafe { read_cstr(mode, "mode")? };
        insert_tensor(pad3d_mode(&tx, pad6, mode_str, value)?)
    })
}

/// Dispatches Wave 11 margin losses (`0=soft_margin, 1=multi_margin, 2=multilabel_margin,
/// 3=multilabel_soft_margin`; `reduction: 0=None, 1=Mean, 2=Sum`).
#[no_mangle]
pub extern "C" fn fire_nn_margin_loss(
    kind_code: i32,
    x: u64,
    y: u64,
    weight: u64,
    p: usize,
    margin: f64,
    reduction: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        let tw = get_opt_tensor(weight)?;
        let red = decode_reduction_mode(reduction)?;
        let out = match kind_code {
            0 => soft_margin_loss(&tx, &ty, red)?,
            1 => multi_margin_loss(&tx, &ty, p, margin, tw.as_ref(), red)?,
            2 => multilabel_margin_loss(&tx, &ty, red)?,
            3 => multilabel_soft_margin_loss(&tx, &ty, tw.as_ref(), red)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_nn_margin_loss kind_code {kind_code} (expected 0..=3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes weighted / multi-dimensional cross-entropy loss (`torch.nn.CrossEntropyLoss`),
/// supporting optional class `weight` (`0` = none), `ignore_index`, `reduction`
/// (`0=None, 1=Mean, 2=Sum`, matching `fire_cross_entropy_ext`), and `label_smoothing`.
#[no_mangle]
pub extern "C" fn fire_nn_cross_entropy_weighted(
    logits: u64,
    target: u64,
    weight: u64,
    ignore_index: i64,
    reduction: i32,
    label_smoothing: f64,
) -> u64 {
    catch_handle(|| {
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "CrossEntropyLoss label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
            )));
        }
        let tl = get_tensor(logits)?;
        let tt = get_tensor(target)?;
        let tw = get_opt_tensor(weight)?;
        let red = decode_reduction_mode(reduction)?;
        let loss = CrossEntropyLoss::new(tw, ignore_index, red, label_smoothing as f32)?;
        insert_tensor(loss.forward(&tl, &tt)?)
    })
}

// ---------------------------------------------------------------------------
// 2. Wave 11 Native Optimizers: Adamax, ASGD, Rprop, SparseAdam (Symbols 7-26)
// ---------------------------------------------------------------------------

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

/// Creates a device-resident `Adamax` optimizer handle (`torch.optim.Adamax`).
///
/// # Safety
/// `params` must be valid for reads of `n` handles when `n > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_adamax_new(
    params: *const u64,
    n: usize,
    lr: f64,
    b1: f64,
    b2: f64,
    eps: f64,
    wd: f64,
    maximize: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `params` is readable for `n` handles when `n > 0`.
        let list = unsafe { collect_params(params, n)? };
        let cfg = AdamaxConfig {
            lr,
            betas: (b1, b2),
            eps,
            weight_decay: wd,
            maximize: maximize != 0,
        };
        insert_adamax(Adamax::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_adamax_mut,
    remove: remove_adamax,
    step: fire_adamax_step,
    zero_grad: fire_adamax_zero_grad,
    set_lr: fire_adamax_set_lr,
    free: fire_adamax_free,
}

/// Creates a device-resident `ASGD` optimizer handle (`torch.optim.ASGD`).
///
/// # Safety
/// `params` must be valid for reads of `n` handles when `n > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_asgd_new(
    params: *const u64,
    n: usize,
    lr: f64,
    lambd: f64,
    alpha: f64,
    t0: f64,
    wd: f64,
    maximize: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `params` is readable for `n` handles when `n > 0`.
        let list = unsafe { collect_params(params, n)? };
        let cfg = ASGDConfig {
            lr,
            lambd,
            alpha,
            t0,
            weight_decay: wd,
            maximize: maximize != 0,
        };
        insert_asgd(ASGD::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_asgd_mut,
    remove: remove_asgd,
    step: fire_asgd_step,
    zero_grad: fire_asgd_zero_grad,
    set_lr: fire_asgd_set_lr,
    free: fire_asgd_free,
}

/// Creates a device-resident `Rprop` optimizer handle (`torch.optim.Rprop`).
///
/// # Safety
/// `params` must be valid for reads of `n` handles when `n > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_rprop_new(
    params: *const u64,
    n: usize,
    lr: f64,
    eta_min: f64,
    eta_plus: f64,
    step_min: f64,
    step_max: f64,
    maximize: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `params` is readable for `n` handles when `n > 0`.
        let list = unsafe { collect_params(params, n)? };
        let cfg = RpropConfig {
            lr,
            etas: (eta_min, eta_plus),
            step_sizes: (step_min, step_max),
            maximize: maximize != 0,
        };
        insert_rprop(Rprop::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_rprop_mut,
    remove: remove_rprop,
    step: fire_rprop_step,
    zero_grad: fire_rprop_zero_grad,
    set_lr: fire_rprop_set_lr,
    free: fire_rprop_free,
}

/// Creates a device-resident `SparseAdam` optimizer handle (`torch.optim.SparseAdam`).
///
/// # Safety
/// `params` must be valid for reads of `n` handles when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sparse_adam_new(
    params: *const u64,
    n: usize,
    lr: f64,
    b1: f64,
    b2: f64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `params` is readable for `n` handles when `n > 0`.
        let list = unsafe { collect_params(params, n)? };
        let cfg = SparseAdamConfig {
            lr,
            betas: (b1, b2),
            eps,
            maximize: false,
        };
        insert_sparse_adam(SparseAdam::new(list, cfg)?)
    })
}

define_optimizer_lifecycle_ffi! {
    with_mut: with_sparse_adam_mut,
    remove: remove_sparse_adam,
    step: fire_sparse_adam_step,
    zero_grad: fire_sparse_adam_zero_grad,
    set_lr: fire_sparse_adam_set_lr,
    free: fire_sparse_adam_free,
}

/// Dynamically updates momentum or `beta1` on any native optimizer handle
/// (used by `CyclicLR(cycle_momentum=True)`).
///
/// `kind` mapping:
/// `0=Sgd, 1=AdamW, 2=AdamW8bit, 3=Muon, 4=Adam, 5=RMSprop, 6=NAdam, 7=RAdam, 8=Adamax, 9=SparseAdam`.
#[no_mangle]
pub extern "C" fn fire_optim_set_momentum(kind: i32, opt: u64, value: f64) -> i32 {
    catch_status(|| match kind {
        0 => with_sgd_mut(opt, |o| o.set_momentum(value)),
        1 => with_adamw_mut(opt, |o| o.set_beta1(value)),
        2 => with_adamw8bit_mut(opt, |o| o.set_beta1(value)),
        3 => with_muon_mut(opt, |o| o.set_momentum(value)),
        4 => with_adam_mut(opt, |o| o.set_beta1(value)),
        5 => with_rmsprop_mut(opt, |o| o.set_momentum(value)),
        6 => with_nadam_mut(opt, |o| o.set_beta1(value)),
        7 => with_radam_mut(opt, |o| o.set_beta1(value)),
        8 => with_adamax_mut(opt, |o| o.set_beta1(value)),
        9 => with_sparse_adam_mut(opt, |o| o.set_beta1(value)),
        _ => Err(FireError::InvalidArgument(format!(
            "Unsupported optimizer momentum kind {kind}"
        ))),
    })
}

// ---------------------------------------------------------------------------
// 3. Bijective Transforms, TransformedDistribution & Extended Distributions (Symbols 27-33)
// ---------------------------------------------------------------------------

/// Creates an `AnyTransform` handle:
/// `0=identity, 1=affine, 2=exp, 3=power, 4=sigmoid, 5=tanh, 6=softplus, 7=abs, 8=reshape,`
/// `9=stick_breaking, 10=lower_cholesky, 11=compose`.
///
/// # Safety
/// - For `kind_code == 8` (`reshape`), `shape_in` and `shape_out` must be valid for reads of
///   `rank_in` and `rank_out` elements respectively when those lengths are non-zero.
/// - For `kind_code == 11` (`compose`), `parts` must be valid for reads of `n_parts` handles
///   when `n_parts > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_transform_new(
    kind_code: i32,
    t1: u64,
    t2: u64,
    event_dim: usize,
    shape_in: *const usize,
    rank_in: usize,
    shape_out: *const usize,
    rank_out: usize,
    parts: *const u64,
    n_parts: usize,
) -> u64 {
    catch_handle(|| {
        let tr = match kind_code {
            0 => AnyTransform::Identity(IdentityTransform),
            1 => {
                let loc = get_tensor(t1)?;
                let scale = get_tensor(t2)?;
                AnyTransform::Affine(AffineTransform::new(loc, scale, event_dim)?)
            }
            2 => AnyTransform::Exp(ExpTransform),
            3 => {
                let exponent = get_tensor(t1)?;
                AnyTransform::Power(PowerTransform::new(exponent)?)
            }
            4 => AnyTransform::Sigmoid(SigmoidTransform),
            5 => AnyTransform::Tanh(TanhTransform),
            6 => AnyTransform::Softplus(SoftplusTransform),
            7 => AnyTransform::Abs(AbsTransform),
            8 => {
                // SAFETY: Caller guarantees `shape_in` is readable for `rank_in` elements when `rank_in > 0`.
                let sin = unsafe { read_slice(shape_in, rank_in, "shape_in")? };
                // SAFETY: Caller guarantees `shape_out` is readable for `rank_out` elements when `rank_out > 0`.
                let sout = unsafe { read_slice(shape_out, rank_out, "shape_out")? };
                AnyTransform::Reshape(ReshapeTransform::new(sin.to_vec(), sout.to_vec())?)
            }
            9 => AnyTransform::StickBreaking(StickBreakingTransform),
            10 => AnyTransform::LowerCholesky(LowerCholeskyTransform),
            11 => {
                // SAFETY: Caller guarantees `parts` is readable for `n_parts` handles when `n_parts > 0`.
                let ids = unsafe { read_slice(parts, n_parts, "parts")? };
                let mut list = Vec::with_capacity(ids.len());
                for &id in ids {
                    list.push(with_transform(id, |t| Ok(t.clone()))?);
                }
                AnyTransform::Compose(ComposeTransform::new(list))
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_transform_new kind_code {kind_code} (expected 0..=11)"
                )));
            }
        };
        insert_transform(tr)
    })
}

/// Evaluates forward transform `y = f(x)` on a transform handle.
#[no_mangle]
pub extern "C" fn fire_transform_call(handle: u64, x: u64) -> u64 {
    catch_handle(|| {
        let tr = with_transform(handle, |t| Ok(t.clone()))?;
        let tx = get_tensor(x)?;
        insert_tensor(tr.call(&tx)?)
    })
}

/// Evaluates inverse transform `x = f^{-1}(y)` on a transform handle.
#[no_mangle]
pub extern "C" fn fire_transform_inv(handle: u64, y: u64) -> u64 {
    catch_handle(|| {
        let tr = with_transform(handle, |t| Ok(t.clone()))?;
        let ty = get_tensor(y)?;
        insert_tensor(tr.inv(&ty)?)
    })
}

/// Evaluates `log |det(dy/dx)|` on a transform handle.
#[no_mangle]
pub extern "C" fn fire_transform_ladj(handle: u64, x: u64, y: u64) -> u64 {
    catch_handle(|| {
        let tr = with_transform(handle, |t| Ok(t.clone()))?;
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        insert_tensor(tr.log_abs_det_jacobian(&tx, &ty)?)
    })
}

/// Releases an `AnyTransform` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_transform_free(handle: u64) -> i32 {
    catch_status(|| remove_transform(handle))
}

/// Evaluates a `TransformedDistribution` (`0=log_prob, 1=sample, 2=rsample`) formed by pushing
/// `base_dist` through `transforms[0..n_transforms]`.
///
/// # Safety
/// - `transforms` must be valid for reads of `n_transforms` handles when `n_transforms > 0`.
/// - For `op_code` in `{1, 2}`, `sample_shape` must be valid for reads of `sample_rank` elements
///   when `sample_rank > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_transformed_dist_eval(
    base_dist: u64,
    transforms: *const u64,
    n_transforms: usize,
    op_code: i32,
    value: u64,
    sample_shape: *const usize,
    sample_rank: usize,
    gen_handle: u64,
) -> u64 {
    catch_handle(|| {
        let base = with_distribution(base_dist, |d| Ok(d.clone()))?;
        // SAFETY: Caller guarantees `transforms` is readable for `n_transforms` handles when `n_transforms > 0`.
        let t_ids = unsafe { read_slice(transforms, n_transforms, "transforms")? };
        let mut trs = Vec::with_capacity(t_ids.len());
        for &tid in t_ids {
            trs.push(with_transform(tid, |t| Ok(t.clone()))?);
        }
        let dist = TransformedDistribution::new(base, trs)?;
        let out = match op_code {
            0 => {
                let v = get_tensor(value)?;
                dist.log_prob(&v)?
            }
            1 => {
                // SAFETY: Caller guarantees `sample_shape` is readable for `sample_rank` elements when `sample_rank > 0`.
                let shape = unsafe { read_slice(sample_shape, sample_rank, "sample_shape")? };
                with_gen_or_default(gen_handle, |rng| dist.sample(shape, rng))?
            }
            2 => {
                // SAFETY: Caller guarantees `sample_shape` is readable for `sample_rank` elements when `sample_rank > 0`.
                let shape = unsafe { read_slice(sample_shape, sample_rank, "sample_shape")? };
                with_gen_or_default(gen_handle, |rng| dist.rsample(shape, rng))?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_transformed_dist_eval op_code {op_code} (expected 0=log_prob, 1=sample, 2=rsample)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates any of the 22 Wave 11 extended distributions (`op_code: 0=log_prob, 1=sample,
/// 2=rsample, 3=entropy, 4=mean, 5=variance`; `kind_code: 0=log_normal, 1=logistic_normal,
/// 2=student_t, 3=chi2, 4=cauchy, 5=half_normal, 6=half_cauchy, 7=pareto, 8=weibull,
/// 9=von_mises, 10=poisson, 11=geometric, 12=binomial, 13=negative_binomial, 14=multinomial,
/// 15=wishart, 16=lkj_cholesky, 17=one_hot_categorical, 18=relaxed_bernoulli,
/// 19=relaxed_one_hot_categorical, 20=independent_base, 21=mixture_normal`).
///
/// # Safety
/// For `op_code` in `{1, 2}`, `sample_shape` must be valid for reads of `sample_rank` elements
/// when `sample_rank > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_extended_dist_eval(
    kind_code: i32,
    op_code: i32,
    t1: u64,
    t2: u64,
    t3: u64,
    extra_i64: i64,
    extra_f64: f64,
    use_logits: i32,
    value: u64,
    sample_shape: *const usize,
    sample_rank: usize,
    gen_handle: u64,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op_code == 1 || op_code == 2 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_rank` elements when `sample_rank > 0`.
            unsafe { read_slice(sample_shape, sample_rank, "sample_shape")? }
        } else {
            &[]
        };
        let logits = use_logits != 0;

        let out = match kind_code {
            0 => {
                let d = LogNormal::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            1 => {
                let d = LogisticNormal::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            2 => {
                let df = get_tensor(t1)?;
                let d = if t2 == 0 && t3 == 0 {
                    StudentT::from_df(df)?
                } else {
                    let loc = if t2 != 0 {
                        get_tensor(t2)?
                    } else {
                        Tensor::zeros_like(&df)?
                    };
                    let scale = if t3 != 0 {
                        get_tensor(t3)?
                    } else {
                        Tensor::ones_like(&df)?
                    };
                    StudentT::new(df, loc, scale)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            3 => {
                let d = Chi2::new(get_tensor(t1)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            4 => {
                let d = Cauchy::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            5 => {
                let d = HalfNormal::new(get_tensor(t1)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            6 => {
                let d = HalfCauchy::new(get_tensor(t1)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            7 => {
                let d = Pareto::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            8 => {
                let d = Weibull::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            9 => {
                let d = VonMises::new(get_tensor(t1)?, get_tensor(t2)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            10 => {
                let d = Poisson::new(get_tensor(t1)?)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            11 => {
                let p = get_tensor(t1)?;
                let d = if logits {
                    Geometric::from_logits(p)?
                } else {
                    Geometric::from_probs(p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            12 => {
                let (tc, p) = decode_scalar_or_pair_param(t1, t2, extra_i64, extra_f64)?;
                let d = if logits {
                    Binomial::from_logits(tc, p)?
                } else {
                    Binomial::from_probs(tc, p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            13 => {
                let (tc, p) = decode_scalar_or_pair_param(t1, t2, extra_i64, extra_f64)?;
                let d = if logits {
                    NegativeBinomial::from_logits(tc, p)?
                } else {
                    NegativeBinomial::from_probs(tc, p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            14 => {
                let tc = usize::try_from(extra_i64).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "Multinomial total_count must be non-negative, got {extra_i64}"
                    ))
                })?;
                let p = get_tensor(t1)?;
                let d = if logits {
                    Multinomial::from_logits(tc, p)?
                } else {
                    Multinomial::from_probs(tc, p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            15 => {
                let df = get_tensor(t1)?;
                let mat = get_tensor(t2)?;
                let d = if logits {
                    Wishart::from_scale_tril(df, mat)?
                } else {
                    Wishart::from_covariance_matrix(df, mat)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            16 => {
                let dim = usize::try_from(extra_i64).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "LKJCholesky dim must be non-negative, got {extra_i64}"
                    ))
                })?;
                let conc = if t1 != 0 {
                    get_tensor(t1)?
                } else {
                    Tensor::from_f64(&[extra_f64], &[], Device::Cpu)?
                };
                let d = LKJCholesky::new(dim, conc)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            17 => {
                let p = get_tensor(t1)?;
                let d = if logits {
                    OneHotCategorical::from_logits(p)?
                } else {
                    OneHotCategorical::from_probs(p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            18 => {
                let (temp, p) = decode_scalar_or_pair_param(t1, t2, extra_i64, extra_f64)?;
                let d = if logits {
                    RelaxedBernoulli::from_logits(temp, p)?
                } else {
                    RelaxedBernoulli::from_probs(temp, p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            19 => {
                let (temp, p) = decode_scalar_or_pair_param(t1, t2, extra_i64, extra_f64)?;
                let d = if logits {
                    RelaxedOneHotCategorical::from_logits(temp, p)?
                } else {
                    RelaxedOneHotCategorical::from_probs(temp, p)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            20 => {
                let base = with_distribution(t1, |d| Ok(d.clone()))?;
                let reinterp = usize::try_from(extra_i64).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "Independent reinterpreted_batch_ndims must be non-negative, got {extra_i64}"
                    ))
                })?;
                let d = Independent::new(base, reinterp)?;
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            21 => {
                let mix_param = get_tensor(t1)?;
                let comp = Normal::new(get_tensor(t2)?, get_tensor(t3)?)?;
                let d = if logits {
                    MixtureSameFamily::from_logits(mix_param, comp)?
                } else {
                    MixtureSameFamily::from_probs(mix_param, comp)?
                };
                eval_distribution(&d, op_code, value, shape, gen_handle)?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_extended_dist_eval kind_code {kind_code} (expected 0..=21)"
                )));
            }
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// 4. Sparse CSC, spdiags, spsolve, sparse_sum & sparse_softmax (Symbols 34-44)
// ---------------------------------------------------------------------------

/// Creates a 2D `SparseCscTensor` handle from `(ccol_indices, row_indices, values, rows, cols)`.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_new(
    ccol: u64,
    row: u64,
    values: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let ccol_t = get_tensor(ccol)?;
        let row_t = get_tensor(row)?;
        let val_t = get_tensor(values)?;
        let sh = Shape::try_new(&[rows, cols])?;
        insert_sparse_csc(SparseCscTensor::new(ccol_t, row_t, val_t, sh)?)
    })
}

/// Converts a 2D dense tensor handle into a `SparseCscTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_from_dense(dense: u64) -> u64 {
    catch_handle(|| {
        let t = get_tensor(dense)?;
        insert_sparse_csc(SparseCscTensor::from_dense(&t)?)
    })
}

/// Converts a `SparseCooTensor` handle into a `SparseCscTensor` handle without dense
/// materialization, preserving explicit stored zeros and autograd gradients.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_from_coo(coo_handle: u64) -> u64 {
    catch_handle(|| {
        let coo = with_sparse_coo(coo_handle, |s| Ok(s.clone()))?;
        insert_sparse_csc(SparseCscTensor::from_coo(&coo)?)
    })
}

/// Converts a `SparseCsrTensor` handle into a `SparseCscTensor` handle in `O(rows + cols + nnz)`
/// time, preserving explicit stored zeros and autograd gradients.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_from_csr(csr_handle: u64) -> u64 {
    catch_handle(|| {
        let csr = with_sparse_csr(csr_handle, |s| Ok(s.clone()))?;
        insert_sparse_csc(SparseCscTensor::from_csr(&csr)?)
    })
}

/// Converts a `SparseCscTensor` handle to a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_to_dense(handle: u64) -> u64 {
    catch_handle(|| {
        let csc = with_sparse_csc(handle, |s| Ok(s.clone()))?;
        insert_tensor(csc.to_dense()?)
    })
}

/// Converts a `SparseCscTensor` handle to a `SparseCooTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_to_coo(handle: u64) -> u64 {
    catch_handle(|| {
        let csc = with_sparse_csc(handle, |s| Ok(s.clone()))?;
        insert_sparse_coo(csc.to_coo()?)
    })
}

/// Converts a `SparseCscTensor` handle to a `SparseCsrTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_to_csr(handle: u64) -> u64 {
    catch_handle(|| {
        let csc = with_sparse_csc(handle, |s| Ok(s.clone()))?;
        insert_sparse_csr(csc.to_csr()?)
    })
}

/// Returns a heap-allocated JSON string describing a `SparseCscTensor` handle:
/// `{"ccol_indices": u64, "row_indices": u64, "values": u64, "shape": [r, c], "nnz": usize}`
/// (must be freed with `fire_string_free`).
#[no_mangle]
pub extern "C" fn fire_sparse_csc_props_json(handle: u64) -> *mut c_char {
    catch_cstring(|| {
        let (ccol, row, vals, dims, nnz) = with_sparse_csc(handle, |s| {
            Ok((
                s.ccol_indices().clone(),
                s.row_indices().clone(),
                s.values().clone(),
                s.shape().dims().to_vec(),
                s.nnz(),
            ))
        })?;
        let ccol_h = insert_tensor(ccol)?;
        let row_h = match insert_tensor(row) {
            Ok(h) => h,
            Err(err) => {
                let _ = remove_tensor(ccol_h);
                return Err(err);
            }
        };
        let vals_h = match insert_tensor(vals) {
            Ok(h) => h,
            Err(err) => {
                let _ = remove_tensor(ccol_h);
                let _ = remove_tensor(row_h);
                return Err(err);
            }
        };
        Ok(json!({
            "ccol_indices": ccol_h,
            "row_indices": row_h,
            "values": vals_h,
            "shape": dims,
            "nnz": nnz,
        })
        .to_string())
    })
}

/// Releases a `SparseCscTensor` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_sparse_csc_free(handle: u64) -> i32 {
    catch_status(|| remove_sparse_csc(handle))
}

/// Constructs a 2D `SparseCooTensor` handle from diagonal bands (`torch.sparse.spdiags`).
#[no_mangle]
pub extern "C" fn fire_sparse_spdiags(
    diagonals: u64,
    offsets: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let diag = get_tensor(diagonals)?;
        let off = get_tensor(offsets)?;
        insert_sparse_coo(spdiags(&diag, &off, &[rows, cols])?)
    })
}

/// Solves sparse linear system `A x = b` where `sparse_handle` is a `SparseCscTensor`
/// (`is_csc != 0`) or `SparseCsrTensor` (`is_csc == 0`).
#[no_mangle]
pub extern "C" fn fire_sparse_spsolve(sparse_handle: u64, is_csc: i32, b: u64) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(b)?;
        let out = if is_csc != 0 {
            let csc = with_sparse_csc(sparse_handle, |s| Ok(s.clone()))?;
            spsolve_csc(&csc, &tb)?
        } else {
            let csr = with_sparse_csr(sparse_handle, |s| Ok(s.clone()))?;
            spsolve(&csr, &tb)?
        };
        insert_tensor(out)
    })
}

/// Reduces a `SparseCooTensor` handle by summation (`torch.sparse.sum`).
///
/// # Safety
/// When `has_dims != 0`, `dims` must be valid for reads of `ndims` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_sparse_sum(
    coo_handle: u64,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
) -> u64 {
    catch_handle(|| {
        let coo = with_sparse_coo(coo_handle, |s| Ok(s.clone()))?;
        let dim_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        insert_tensor(sparse_sum(&coo, dim_opt)?)
    })
}

/// Applies sparse softmax (`log == 0`) or log-softmax (`log != 0`) along `dim` on a
/// `SparseCooTensor` handle, returning a new `SparseCooTensor` handle.
#[no_mangle]
pub extern "C" fn fire_sparse_softmax(coo_handle: u64, dim: isize, log: i32) -> u64 {
    catch_handle(|| {
        let coo = with_sparse_coo(coo_handle, |s| Ok(s.clone()))?;
        let out = if log != 0 {
            sparse_log_softmax(&coo, dim)?
        } else {
            sparse_softmax(&coo, dim)?
        };
        insert_sparse_coo(out)
    })
}
