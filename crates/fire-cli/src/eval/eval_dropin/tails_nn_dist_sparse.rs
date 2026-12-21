//! Wave 11 special/FFT/masked tails, NN/optimizer, and distribution/sparse handlers.

use fire_backend::ReductionMode;
use fire_distributions::{
    AffineTransform, AnyTransform, Binomial, Cauchy, Chi2, Distribution, ExpTransform, Geometric,
    HalfCauchy, HalfNormal, Independent, LogNormal, MixtureSameFamily, NegativeBinomial, Normal,
    Pareto, Poisson, StudentT, TransformedDistribution, VonMises, Weibull,
};
use fire_optim::{
    ASGDConfig, Adamax, AdamaxConfig, AnyScheduler, ChainedScheduler, ConstantLR,
    CosineAnnealingWarmRestarts, CyclicLR, ExponentialLR, LinearLR, MultiplicativeLR, Rprop,
    RpropConfig, SequentialLR, ASGD,
};
use fire_sparse::{
    sparse_softmax, spdiags, spsolve, SparseCooTensor, SparseCscTensor, SparseCsrTensor,
};
use fire_tensor::masked::MaskedTensor;
use fire_tensor::ops::complex_fft::FftNorm;
use fire_tensor::ops::special_fft_masked_dropin::{
    airy_ai, chebyshev_polynomial_v, chebyshev_polynomial_w, hfft2, hfftn, ihfft2, ihfftn,
    masked_logaddexp, masked_median, modified_bessel_i0, modified_bessel_i1, modified_bessel_k0,
    modified_bessel_k1, scaled_modified_bessel_k0, scaled_modified_bessel_k1,
    shifted_chebyshev_polynomial_t, shifted_chebyshev_polynomial_u, shifted_chebyshev_polynomial_v,
    shifted_chebyshev_polynomial_w, signal_window_general_cosine, signal_window_general_hamming,
    signal_window_nuttall, spherical_bessel_j0,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, parse_shape, req_field, req_isize, req_str};
use super::{
    canon_complex, canon_f64, canon_float_vec, make_typed_tensor, opt_str, parse_nonneg_usize,
    parse_signed_array, req_f64, require_grad, to_bool_values, validate_dim, weighted_backward,
};

fn parse_usize_fixed<const N: usize>(val: &Value, name: &str) -> FireResult<[usize; N]> {
    if let Some(n) = val.as_i64() {
        let u = parse_nonneg_usize(
            isize::try_from(n)
                .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of range")))?,
            name,
        )?;
        return Ok([u; N]);
    }
    let arr = val.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "Field '{name}' must be a non-negative integer or {N}-element array"
        ))
    })?;
    if arr.len() != N {
        return Err(FireError::InvalidArgument(format!(
            "Field '{name}' expected {N} elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0usize; N];
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{name}' elements must be integers"))
        })?;
        *slot = parse_nonneg_usize(
            isize::try_from(n)
                .map_err(|_| FireError::InvalidArgument(format!("Field '{name}' out of range")))?,
            name,
        )?;
    }
    Ok(out)
}

fn parse_opt_usize_fixed<const N: usize>(
    payload: &Value,
    key: &str,
) -> FireResult<Option<[usize; N]>> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(parse_usize_fixed::<N>(v, key)?)),
    }
}

fn parse_fft_norm(name: &str) -> FireResult<FftNorm> {
    match name {
        "backward" => Ok(FftNorm::Backward),
        "forward" => Ok(FftNorm::Forward),
        "ortho" => Ok(FftNorm::Ortho),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported FFT norm '{other}'"
        ))),
    }
}

fn parse_reduction_mode(name: &str) -> FireResult<ReductionMode> {
    match name {
        "none" => Ok(ReductionMode::None),
        "mean" => Ok(ReductionMode::Mean),
        "sum" => Ok(ReductionMode::Sum),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported reduction mode '{other}'"
        ))),
    }
}

fn parse_scalar_or_tensor(val: &Value, like_dtype: DType, device: Device) -> FireResult<Tensor> {
    if val.is_object() {
        return make_typed_tensor(val, device);
    }
    let num = val.as_f64().ok_or_else(|| {
        FireError::InvalidArgument("Expected scalar number or tensor spec".into())
    })?;
    Tensor::full_with_dtype(&[], num, like_dtype, device)
}

pub(super) fn eval_dropin_tails_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    match fn_name {
        "modified_bessel_i0"
        | "modified_bessel_i1"
        | "modified_bessel_k0"
        | "modified_bessel_k1"
        | "scaled_modified_bessel_k0"
        | "scaled_modified_bessel_k1"
        | "spherical_bessel_j0"
        | "airy_ai" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let out = match fn_name {
                "modified_bessel_i0" => modified_bessel_i0(&x)?,
                "modified_bessel_i1" => modified_bessel_i1(&x)?,
                "modified_bessel_k0" => modified_bessel_k0(&x)?,
                "modified_bessel_k1" => modified_bessel_k1(&x)?,
                "scaled_modified_bessel_k0" => scaled_modified_bessel_k0(&x)?,
                "scaled_modified_bessel_k1" => scaled_modified_bessel_k1(&x)?,
                "spherical_bessel_j0" => spherical_bessel_j0(&x)?,
                _ => airy_ai(&x)?,
            };
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "chebyshev_v"
        | "chebyshev_w"
        | "shifted_chebyshev_t"
        | "shifted_chebyshev_u"
        | "shifted_chebyshev_v"
        | "shifted_chebyshev_w" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let n = make_typed_tensor(req_field(payload, "n")?, device)?.to_dtype(DType::I64)?;
            let out = match fn_name {
                "chebyshev_v" => chebyshev_polynomial_v(&x, &n)?,
                "chebyshev_w" => chebyshev_polynomial_w(&x, &n)?,
                "shifted_chebyshev_t" => shifted_chebyshev_polynomial_t(&x, &n)?,
                "shifted_chebyshev_u" => shifted_chebyshev_polynomial_u(&x, &n)?,
                "shifted_chebyshev_v" => shifted_chebyshev_polynomial_v(&x, &n)?,
                _ => shifted_chebyshev_polynomial_w(&x, &n)?,
            };
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "nuttall" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let sym = opt_bool(payload, "sym", true)?;
            let out = signal_window_nuttall(m_raw as usize, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "general_cosine" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let a_arr = req_field(payload, "a")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'a' must be a list of numbers".into())
            })?;
            let mut a_vals = Vec::with_capacity(a_arr.len());
            for item in a_arr {
                a_vals.push(item.as_f64().ok_or_else(|| {
                    FireError::InvalidArgument("Field 'a' elements must be numbers".into())
                })?);
            }
            let sym = opt_bool(payload, "sym", true)?;
            let out =
                signal_window_general_cosine(m_raw as usize, &a_vals, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "general_hamming" => {
            let m_raw = req_isize(payload, "m")?;
            if m_raw < 0 {
                return Err(FireError::InvalidArgument(
                    "window length must be non-negative".into(),
                ));
            }
            let alpha = opt_f64(payload, "alpha", 0.54)?;
            let sym = opt_bool(payload, "sym", true)?;
            let out =
                signal_window_general_hamming(m_raw as usize, alpha, sym, DType::F32, device)?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        "hfft2" | "ihfft2" | "hfftn" | "ihfftn" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let norm = parse_fft_norm(opt_str(payload, "norm", "backward")?)?;
            let s_vec = match payload.get("s") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_shape(v)?),
            };
            let out = match fn_name {
                "hfft2" | "ihfft2" => {
                    let s2 = match s_vec {
                        None => None,
                        Some(ref v) if v.len() == 2 => Some([v[0], v[1]]),
                        Some(ref v) => {
                            return Err(FireError::InvalidArgument(format!(
                                "{fn_name}: 's' must have 2 elements, got {}",
                                v.len()
                            )))
                        }
                    };
                    if fn_name == "hfft2" {
                        hfft2(&x, s2, None, norm)?
                    } else {
                        ihfft2(&x, s2, None, norm)?
                    }
                }
                "hfftn" => hfftn(&x, s_vec.as_deref(), None, norm)?,
                _ => ihfftn(&x, s_vec.as_deref(), None, norm)?,
            };
            if out.dtype().is_complex() {
                let (re, im) = canon_complex(&out)?;
                Ok(json!({ "shape": out.dims(), "real": re, "imag": im }))
            } else {
                Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
            }
        }
        "masked_median" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let m =
                make_typed_tensor(req_field(payload, "mask")?, device)?.to_dtype(DType::Bool)?;
            let dim = validate_dim(req_isize(payload, "dim")?, x.rank())? as isize;
            let keepdim = opt_bool(payload, "keepdim", false)?;
            let mt = masked_median(&x, &m, Some(dim), keepdim)?;
            let zeros = Tensor::zeros_like(mt.data())?;
            let safe_vals = Tensor::where_cond(mt.mask(), mt.data(), &zeros)?;
            Ok(json!({
                "shape": mt.data().dims(),
                "values": canon_float_vec(&safe_vals)?,
                "mask": to_bool_values(mt.mask())?,
            }))
        }
        "masked_logaddexp" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            let ma =
                make_typed_tensor(req_field(payload, "mask_a")?, device)?.to_dtype(DType::Bool)?;
            let b = make_typed_tensor(req_field(payload, "b")?, device)?;
            let mb =
                make_typed_tensor(req_field(payload, "mask_b")?, device)?.to_dtype(DType::Bool)?;
            let mta = MaskedTensor::new(a, ma)?;
            let mtb = MaskedTensor::new(b, mb)?;
            let mt = masked_logaddexp(&mta, &mtb)?;
            let zeros = Tensor::zeros_like(mt.data())?;
            let safe_vals = Tensor::where_cond(mt.mask(), mt.data(), &zeros)?;
            Ok(json!({
                "shape": mt.data().dims(),
                "values": canon_float_vec(&safe_vals)?,
                "mask": to_bool_values(mt.mask())?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_tails_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_dropin_nn_optim_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = if matches!(fn_name, "adamax_step" | "asgd_step" | "rprop_step") {
        false
    } else {
        opt_bool(payload, "grad", false)?
    };

    match fn_name {
        "adamax_step" | "asgd_step" | "rprop_step" => {
            let p0 =
                make_typed_tensor(req_field(payload, "param")?, device)?.with_requires_grad(true);
            let g0 = make_typed_tensor(req_field(payload, "grad")?, device)?.contiguous()?;
            let steps = parse_nonneg_usize(opt_isize(payload, "steps", 3)?, "steps")?;
            let lr = opt_f64(payload, "lr", 0.05)?;
            let weight_decay = opt_f64(payload, "weight_decay", 0.0)?;
            match fn_name {
                "adamax_step" => {
                    let mut opt = Adamax::new(
                        vec![p0.clone()],
                        AdamaxConfig {
                            lr,
                            betas: (0.9, 0.999),
                            eps: 1e-8,
                            weight_decay,
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
                "asgd_step" => {
                    let mut opt = ASGD::new(
                        vec![p0.clone()],
                        ASGDConfig {
                            lr,
                            lambd: 1e-4,
                            alpha: 0.75,
                            t0: 1.0,
                            weight_decay,
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
                _ => {
                    let mut opt = Rprop::new(
                        vec![p0.clone()],
                        RpropConfig {
                            lr,
                            etas: (0.5, 1.2),
                            step_sizes: (1e-6, 50.0),
                            maximize: false,
                        },
                    )?;
                    for _ in 0..steps {
                        opt.zero_grad();
                        p0.set_grad(Some(g0.clone()));
                        opt.step()?;
                    }
                }
            }
            return Ok(json!({ "shape": p0.dims(), "values": canon_float_vec(&p0)? }));
        }
        "constant_lr"
        | "multiplicative_lr"
        | "cosine_warm_restarts"
        | "cyclic_lr"
        | "sequential_lr"
        | "chained_scheduler" => {
            let lr = opt_f64(payload, "lr", 0.1)?;
            let n_steps = parse_nonneg_usize(opt_isize(payload, "steps", 6)?, "steps")?;
            let mut lrs = Vec::with_capacity(n_steps + 1);
            match fn_name {
                "constant_lr" => {
                    let factor = opt_f64(payload, "factor", 0.5)?;
                    let total_iters =
                        parse_nonneg_usize(opt_isize(payload, "total_iters", 3)?, "total_iters")?;
                    let mut sched = ConstantLR::new(lr, factor, total_iters)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "multiplicative_lr" => {
                    let fac = opt_f64(payload, "factor", 0.8)?;
                    let mut sched = MultiplicativeLR::new(lr, move |_| fac)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "cosine_warm_restarts" => {
                    let t_0 = parse_nonneg_usize(opt_isize(payload, "t_0", 3)?, "t_0")?;
                    let t_mult = parse_nonneg_usize(opt_isize(payload, "t_mult", 1)?, "t_mult")?;
                    let eta_min = opt_f64(payload, "eta_min", 0.001)?;
                    let mut sched = CosineAnnealingWarmRestarts::new(lr, t_0, t_mult, eta_min)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "cyclic_lr" => {
                    let mut sched = CyclicLR::new(0.01, 0.1, 2, None, "triangular", 1.0)?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                "sequential_lr" => {
                    let s1 = AnyScheduler::Linear(LinearLR::new(lr, 0.2, 1.0, 3));
                    let s2 = AnyScheduler::Constant(ConstantLR::new(lr, 0.5, 3)?);
                    let mut sched = SequentialLR::new(vec![s1, s2], vec![3])?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
                _ => {
                    let s1 = AnyScheduler::Constant(ConstantLR::new(lr, 0.5, 3)?);
                    let s2 = AnyScheduler::Exponential(ExponentialLR::new(lr, 0.9));
                    let mut sched = ChainedScheduler::new(vec![s1, s2])?;
                    lrs.push(canon_f64(sched.get_last_lr())?);
                    for _ in 0..n_steps {
                        lrs.push(canon_f64(sched.step())?);
                    }
                }
            }
            return Ok(json!({ "lrs": lrs }));
        }
        _ => {}
    }

    let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(need_grad);
    let out = match fn_name {
        "relu6" => fire_nn::relu6(&x)?,
        "hardshrink" => fire_nn::hardshrink(&x, opt_f64(payload, "lambd", 0.5)?)?,
        "softshrink" => fire_nn::softshrink(&x, opt_f64(payload, "lambd", 0.5)?)?,
        "tanhshrink" => fire_nn::tanhshrink(&x)?,
        "threshold" => {
            let th = req_f64(payload, "threshold")?;
            let val = req_f64(payload, "value")?;
            fire_nn::threshold(&x, th, val)?
        }
        "softmin" => fire_nn::softmin(&x, opt_isize(payload, "dim", -1)?)?,
        "normalize_lp" => fire_nn::normalize_lp(
            &x,
            opt_f64(payload, "p", 2.0)?,
            opt_isize(payload, "dim", 1)?,
            opt_f64(payload, "eps", 1e-12)?,
        )?,
        "lp_pool1d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let [k] = parse_usize_fixed::<1>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<1>(payload, "stride")?.map(|[v]| v);
            fire_nn::lp_pool1d(&x, norm_type, k, s, false)?
        }
        "lp_pool2d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let k = parse_usize_fixed::<2>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<2>(payload, "stride")?;
            fire_nn::lp_pool2d(&x, norm_type, k, s, false)?
        }
        "lp_pool3d" => {
            let norm_type = opt_f64(payload, "norm_type", 2.0)?;
            let k = parse_usize_fixed::<3>(req_field(payload, "kernel_size")?, "kernel_size")?;
            let s = parse_opt_usize_fixed::<3>(payload, "stride")?;
            fire_nn::lp_pool3d(&x, norm_type, k, s, false)?
        }
        "pad3d_modes" => {
            let pad_vec = parse_signed_array(req_field(payload, "pad")?, "pad")?;
            if pad_vec.len() != 6 {
                return Err(FireError::InvalidArgument(format!(
                    "pad3d_modes requires 6 padding values, got {}",
                    pad_vec.len()
                )));
            }
            let pad = [
                pad_vec[0], pad_vec[1], pad_vec[2], pad_vec[3], pad_vec[4], pad_vec[5],
            ];
            let mode = opt_str(payload, "mode", "constant")?;
            let value = opt_f64(payload, "value", 0.0)?;
            fire_nn::pad3d_mode(&x, pad, mode, value)?
        }
        "max_unpool1d" => {
            let k = parse_nonneg_usize(req_isize(payload, "kernel_size")?, "kernel_size")?;
            let (pooled, idx) = x.max_pool1d_with_indices(k, None, 0, 1, false)?;
            let out_len = x.dims().last().copied().ok_or_else(|| {
                FireError::ShapeMismatch("max_unpool1d: input cannot be 0-D".into())
            })?;
            fire_nn::max_unpool1d(&pooled, &idx, k, None, 0, Some(out_len))?
        }
        "soft_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::soft_margin_loss(&x, &y, red)?
        }
        "multi_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?.to_dtype(DType::I64)?;
            let p = parse_nonneg_usize(opt_isize(payload, "p", 1)?, "p")?;
            let margin = opt_f64(payload, "margin", 1.0)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multi_margin_loss(&x, &y, p, margin, None, red)?
        }
        "multilabel_soft_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multilabel_soft_margin_loss(&x, &y, None, red)?
        }
        "multilabel_margin_loss" => {
            let y = make_typed_tensor(req_field(payload, "y")?, device)?.to_dtype(DType::I64)?;
            let red = parse_reduction_mode(opt_str(payload, "reduction", "mean")?)?;
            fire_nn::multilabel_margin_loss(&x, &y, red)?
        }
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown dropin_nn_optim_ops fn: {other}"
            )))
        }
    };

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_float_vec(&out)?));
    if need_grad {
        weighted_backward(&out)?;
        res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
    }
    Ok(Value::Object(res))
}

pub(super) fn eval_dropin_dist_sparse_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let need_grad = opt_bool(payload, "grad", false)?;

    match fn_name {
        "transformed_dist" => {
            let loc = make_typed_tensor(req_field(payload, "loc")?, device)?
                .with_requires_grad(need_grad);
            let scale = make_typed_tensor(req_field(payload, "scale")?, device)?
                .with_requires_grad(need_grad);
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            let base = Normal::new(loc.clone(), scale.clone())?;
            let aff_loc = Tensor::full_with_dtype(&[], 1.0, loc.dtype(), device)?;
            let aff_scale = Tensor::full_with_dtype(&[], 2.0, loc.dtype(), device)?;
            let td = TransformedDistribution::new(
                base,
                vec![
                    AnyTransform::Affine(AffineTransform::new(aff_loc, aff_scale, 0)?),
                    AnyTransform::Exp(ExpTransform),
                ],
            )?;
            let lp = td.log_prob(&val)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(lp.dims()));
            res.insert("values".into(), json!(canon_float_vec(&lp)?));
            if need_grad {
                weighted_backward(&lp)?;
                res.insert("grad_loc".into(), json!(require_grad(&loc, "loc")?));
                res.insert("grad_scale".into(), json!(require_grad(&scale, "scale")?));
            }
            Ok(Value::Object(res))
        }
        "dist_log_prob" => {
            let kind = req_str(payload, "kind")?;
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            let lp = match kind {
                "student_t" => {
                    let df = make_typed_tensor(req_field(payload, "df")?, device)?;
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    StudentT::new(df, loc, scale)?.log_prob(&val)?
                }
                "log_normal" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    LogNormal::new(loc, scale)?.log_prob(&val)?
                }
                "cauchy" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    Cauchy::new(loc, scale)?.log_prob(&val)?
                }
                "half_normal" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    HalfNormal::new(scale)?.log_prob(&val)?
                }
                "half_cauchy" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    HalfCauchy::new(scale)?.log_prob(&val)?
                }
                "pareto" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    let alpha = make_typed_tensor(req_field(payload, "alpha")?, device)?;
                    Pareto::new(scale, alpha)?.log_prob(&val)?
                }
                "weibull" => {
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    let conc = make_typed_tensor(req_field(payload, "concentration")?, device)?;
                    Weibull::new(scale, conc)?.log_prob(&val)?
                }
                "chi2" => {
                    let df = make_typed_tensor(req_field(payload, "df")?, device)?;
                    Chi2::new(df)?.log_prob(&val)?
                }
                "poisson" => {
                    let rate = make_typed_tensor(req_field(payload, "rate")?, device)?;
                    Poisson::new(rate)?.log_prob(&val)?
                }
                "geometric" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    Geometric::from_probs(probs)?.log_prob(&val)?
                }
                "binomial" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    let tc = parse_scalar_or_tensor(
                        req_field(payload, "total_count")?,
                        probs.dtype(),
                        device,
                    )?;
                    Binomial::from_probs(tc, probs)?.log_prob(&val)?
                }
                "negative_binomial" => {
                    let probs = make_typed_tensor(req_field(payload, "probs")?, device)?;
                    let tc = parse_scalar_or_tensor(
                        req_field(payload, "total_count")?,
                        probs.dtype(),
                        device,
                    )?;
                    NegativeBinomial::from_probs(tc, probs)?.log_prob(&val)?
                }
                "von_mises" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let conc = make_typed_tensor(req_field(payload, "concentration")?, device)?;
                    VonMises::new(loc, conc)?.log_prob(&val)?
                }
                "independent_normal" => {
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    Independent::new(Normal::new(loc, scale)?, 1)?.log_prob(&val)?
                }
                "mixture_normal" => {
                    let mix_probs = make_typed_tensor(req_field(payload, "mix_probs")?, device)?;
                    let loc = make_typed_tensor(req_field(payload, "loc")?, device)?;
                    let scale = make_typed_tensor(req_field(payload, "scale")?, device)?;
                    MixtureSameFamily::from_probs(mix_probs, Normal::new(loc, scale)?)?
                        .log_prob(&val)?
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown distribution kind: {other}"
                    )))
                }
            };
            Ok(json!({ "shape": lp.dims(), "values": canon_float_vec(&lp)? }))
        }
        "csc_to_dense" => {
            let ccol = make_typed_tensor(req_field(payload, "ccol_indices")?, device)?
                .to_dtype(DType::I64)?;
            let row = make_typed_tensor(req_field(payload, "row_indices")?, device)?
                .to_dtype(DType::I64)?;
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            let csc = SparseCscTensor::new(ccol, row, vals, Shape::try_new(&size)?)?;
            let dense = csc.to_dense()?;
            Ok(json!({ "shape": dense.dims(), "values": canon_float_vec(&dense)? }))
        }
        "spdiags" => {
            let diags = make_typed_tensor(req_field(payload, "diagonals")?, device)?;
            let offs =
                make_typed_tensor(req_field(payload, "offsets")?, device)?.to_dtype(DType::I64)?;
            let shape = parse_shape(req_field(payload, "target_shape")?)?;
            let sp = spdiags(&diags, &offs, &shape)?;
            let dense = sp.to_dense()?;
            Ok(json!({ "shape": dense.dims(), "values": canon_float_vec(&dense)? }))
        }
        "spsolve" => {
            let a_dense =
                make_typed_tensor(req_field(payload, "a")?, device)?.with_requires_grad(need_grad);
            let b =
                make_typed_tensor(req_field(payload, "b")?, device)?.with_requires_grad(need_grad);
            let a_csr = SparseCsrTensor::from_dense(&a_dense)?;
            let x = spsolve(&a_csr, &b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(x.dims()));
            res.insert("values".into(), json!(canon_float_vec(&x)?));
            if need_grad {
                weighted_backward(&x)?;
                res.insert("grad_b".into(), json!(require_grad(&b, "b")?));
            }
            Ok(Value::Object(res))
        }
        "sparse_softmax" => {
            let idx =
                make_typed_tensor(req_field(payload, "indices")?, device)?.to_dtype(DType::I64)?;
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let size = parse_shape(req_field(payload, "size")?)?;
            let dim = opt_isize(payload, "dim", 1)?;
            let coo = SparseCooTensor::new(idx, vals, Shape::try_new(&size)?)?.coalesce()?;
            let out = sparse_softmax(&coo, dim)?.to_dense()?;
            Ok(json!({ "shape": out.dims(), "values": canon_float_vec(&out)? }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown dropin_dist_sparse_ops fn: {other}"
        ))),
    }
}
