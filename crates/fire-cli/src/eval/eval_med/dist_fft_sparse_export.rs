//! Wave 8 distributions, complex FFT, sparse/nested, and profiler/export/ONNX handlers.

use fire_backend::{BinaryOp, UnaryOp};
use fire_compile::{GraphBuilder, SymDim};
use fire_distributions::{
    gumbel_softmax_with_noise, kl_divergence, AnyDistribution, Bernoulli, Beta, Categorical,
    Dirichlet, Distribution, Exponential, Gamma, Gumbel, Laplace, MultivariateNormal, Normal,
    Uniform,
};
use fire_export::{
    export_onnx_bytes, inspect_onnx_bytes, record_function, DimConstraint, ExportedProgram,
    ProfileSession, ProfilerConfig, TensorSpec, DEFAULT_ONNX_OPSET,
};
use fire_sparse::{
    sparse_mm_csr, varlen_sdpa_seqs_with_layout, NestedTensor, SparseCooTensor, SparseCsrTensor,
    VarlenAttentionLayout,
};
use fire_tensor::ops::complex_fft::{
    blackman_window, complex, complex_add, complex_div, complex_mul, complex_sub, fft, fft2,
    fftfreq, fftshift, hamming_window, hann_window, ifft, ifftshift, irfft, irfft2, istft, rfft,
    rfft2, rfftfreq, stft, FftNorm, StftPadMode,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Value};

use super::super::{
    canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, parse_shape, parse_signed_shape,
    req_field, req_str,
};
use super::{
    opt_str, opt_tensor, opt_usize, parse_tensor_list, parse_usize_vec, req_i64, req_usize,
    require_grad, weighted_backward, weighted_loss, weighted_or_scalar_backward,
};

fn weighted_complex_backward(out: &Tensor) -> FireResult<()> {
    let numel = out.numel();
    let mut wr = Vec::with_capacity(numel);
    let mut wi = Vec::with_capacity(numel);
    for i in 0..numel {
        wr.push(((i + 1) as f64 * 0.37 + 77.0 * 1.13).sin() as f32);
        wi.push(((i + 1) as f64 * 0.29 + 31.0 * 0.71).cos() as f32);
    }
    let w_re = Tensor::from_f32(&wr, out.dims(), out.device())?;
    let w_im = Tensor::from_f32(&wi, out.dims(), out.device())?;
    let loss = out
        .real()?
        .mul(&w_re)?
        .add(&out.imag()?.mul(&w_im)?)?
        .sum_dims(&[], false)?;
    loss.backward()
}

fn opt_some_usize(obj: &Value, key: &str) -> FireResult<Option<usize>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                FireError::InvalidArgument(format!("Field '{key}' must be an integer"))
            })?;
            let u = usize::try_from(n).map_err(|_| {
                FireError::InvalidArgument(format!("Field '{key}' must be non-negative, got {n}"))
            })?;
            Ok(Some(u))
        }
    }
}

fn parse_i32_vec(val: &Value, key: &str) -> FireResult<Vec<i32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let n = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be integers"))
        })?;
        out.push(i32::try_from(n).map_err(|_| {
            FireError::InvalidArgument(format!("Field '{key}' element {n} overflows i32"))
        })?);
    }
    Ok(out)
}

fn parse_f32_vec(val: &Value, key: &str) -> FireResult<Vec<f32>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be numbers"))
        })?;
        out.push(f as f32);
    }
    Ok(out)
}

fn build_distribution(
    dist_name: &str,
    p: &Value,
    device: Device,
    req_grad: bool,
) -> FireResult<(AnyDistribution, Vec<Tensor>)> {
    let mut plist = Vec::new();
    match dist_name {
        "categorical" => {
            if let Some(logits_spec) = p.get("logits") {
                let t = make_tensor(logits_spec, device, false)?.with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Categorical(Categorical::from_logits(t)?),
                    plist,
                ))
            } else {
                let t = make_tensor(req_field(p, "probs")?, device, false)?
                    .with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Categorical(Categorical::from_probs(t)?),
                    plist,
                ))
            }
        }
        "bernoulli" => {
            if let Some(logits_spec) = p.get("logits") {
                let t = make_tensor(logits_spec, device, false)?.with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((
                    AnyDistribution::Bernoulli(Bernoulli::from_logits(t)?),
                    plist,
                ))
            } else {
                let t = make_tensor(req_field(p, "probs")?, device, false)?
                    .with_requires_grad(req_grad);
                plist.push(t.clone());
                Ok((AnyDistribution::Bernoulli(Bernoulli::from_probs(t)?), plist))
            }
        }
        "normal" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Normal(Normal::new(loc, scale)?), plist))
        }
        "uniform" => {
            let low =
                make_tensor(req_field(p, "low")?, device, false)?.with_requires_grad(req_grad);
            let high =
                make_tensor(req_field(p, "high")?, device, false)?.with_requires_grad(req_grad);
            plist.push(low.clone());
            plist.push(high.clone());
            Ok((AnyDistribution::Uniform(Uniform::new(low, high)?), plist))
        }
        "exponential" => {
            let rate =
                make_tensor(req_field(p, "rate")?, device, false)?.with_requires_grad(req_grad);
            plist.push(rate.clone());
            Ok((AnyDistribution::Exponential(Exponential::new(rate)?), plist))
        }
        "laplace" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Laplace(Laplace::new(loc, scale)?), plist))
        }
        "gumbel" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let scale =
                make_tensor(req_field(p, "scale")?, device, false)?.with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(scale.clone());
            Ok((AnyDistribution::Gumbel(Gumbel::new(loc, scale)?), plist))
        }
        "gamma" => {
            let c = make_tensor(req_field(p, "concentration")?, device, false)?
                .with_requires_grad(req_grad);
            let r = make_tensor(req_field(p, "rate")?, device, false)?.with_requires_grad(req_grad);
            plist.push(c.clone());
            plist.push(r.clone());
            Ok((AnyDistribution::Gamma(Gamma::new(c, r)?), plist))
        }
        "beta" => {
            let c1 = make_tensor(req_field(p, "concentration1")?, device, false)?
                .with_requires_grad(req_grad);
            let c0 = make_tensor(req_field(p, "concentration0")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(c1.clone());
            plist.push(c0.clone());
            Ok((AnyDistribution::Beta(Beta::new(c1, c0)?), plist))
        }
        "dirichlet" => {
            let c = make_tensor(req_field(p, "concentration")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(c.clone());
            Ok((AnyDistribution::Dirichlet(Dirichlet::new(c)?), plist))
        }
        "multivariate_normal" => {
            let loc =
                make_tensor(req_field(p, "loc")?, device, false)?.with_requires_grad(req_grad);
            let cov = make_tensor(req_field(p, "covariance_matrix")?, device, false)?
                .with_requires_grad(req_grad);
            plist.push(loc.clone());
            plist.push(cov.clone());
            Ok((
                AnyDistribution::MultivariateNormal(MultivariateNormal::from_covariance_matrix(
                    loc, cov,
                )?),
                plist,
            ))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown distribution: {other}"
        ))),
    }
}

fn dist_cdf(d: &AnyDistribution, val: &Tensor) -> FireResult<Tensor> {
    match d {
        AnyDistribution::Normal(x) => x.cdf(val),
        AnyDistribution::Uniform(x) => x.cdf(val),
        AnyDistribution::Exponential(x) => x.cdf(val),
        AnyDistribution::Laplace(x) => x.cdf(val),
        AnyDistribution::Gumbel(x) => x.cdf(val),
        other => Err(FireError::InvalidArgument(format!(
            "{} does not implement cdf",
            other.type_name()
        ))),
    }
}

fn dist_icdf(d: &AnyDistribution, val: &Tensor) -> FireResult<Tensor> {
    match d {
        AnyDistribution::Normal(x) => x.icdf(val),
        AnyDistribution::Uniform(x) => x.icdf(val),
        AnyDistribution::Exponential(x) => x.icdf(val),
        AnyDistribution::Laplace(x) => x.icdf(val),
        AnyDistribution::Gumbel(x) => x.icdf(val),
        other => Err(FireError::InvalidArgument(format!(
            "{} does not implement icdf",
            other.type_name()
        ))),
    }
}

pub(super) fn eval_distributions_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "stats_logprob")?;

    if fn_name == "gumbel_softmax" {
        let logits =
            make_tensor(req_field(payload, "logits")?, device, false)?.with_requires_grad(true);
        let gumbels = make_tensor(req_field(payload, "gumbels")?, device, false)?;
        let tau = opt_f64(payload, "tau", 1.0)?;
        let hard = opt_bool(payload, "hard", false)?;
        let dim = opt_isize(payload, "dim", -1)?;
        let out = gumbel_softmax_with_noise(&logits, &gumbels, tau, hard, dim)?;
        weighted_backward(&out)?;
        return Ok(json!({
            "shape": out.dims(),
            "values": canon_tensor(&out)?,
            "grad_logits": require_grad(&logits, "logits")?,
        }));
    }

    let dist_name = req_str(payload, "dist")?;

    if fn_name == "kl" {
        let (p_dist, _) = build_distribution(dist_name, req_field(payload, "p")?, device, false)?;
        let (q_dist, _) = build_distribution(dist_name, req_field(payload, "q")?, device, false)?;
        let out = kl_divergence(&p_dist, &q_dist)?;
        return Ok(json!({
            "shape": out.dims(),
            "values": canon_tensor(&out)?,
        }));
    }

    if fn_name == "stats_logprob" {
        let backward = opt_bool(payload, "backward", false)?;
        let (dist_obj, plist) =
            build_distribution(dist_name, req_field(payload, "params")?, device, backward)?;
        let val = make_tensor(
            req_field(payload, "value")?,
            device,
            dist_name == "categorical",
        )?;
        let (lp, ent, mean_opt, var_opt) = match &dist_obj {
            AnyDistribution::Categorical(d) => (d.log_prob(&val)?, d.entropy()?, None, None),
            AnyDistribution::Bernoulli(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Normal(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Uniform(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Exponential(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Laplace(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Gumbel(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Gamma(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Beta(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::Dirichlet(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
            AnyDistribution::MultivariateNormal(d) => (
                d.log_prob(&val)?,
                d.entropy()?,
                Some(d.mean()?),
                Some(d.variance()?),
            ),
        };

        let mut res = Map::new();
        res.insert("log_prob".into(), json!(canon_tensor(&lp)?));
        res.insert("entropy".into(), json!(canon_tensor(&ent)?));
        if let Some(m) = mean_opt {
            res.insert("mean".into(), json!(canon_tensor(&m)?));
        }
        if let Some(v) = var_opt {
            res.insert("variance".into(), json!(canon_tensor(&v)?));
        }
        if let Some(cdf_at) = opt_tensor(payload, "cdf_at", device, false)? {
            res.insert(
                "cdf".into(),
                json!(canon_tensor(&dist_cdf(&dist_obj, &cdf_at)?)?),
            );
        }
        if let Some(icdf_at) = opt_tensor(payload, "icdf_at", device, false)? {
            res.insert(
                "icdf".into(),
                json!(canon_tensor(&dist_icdf(&dist_obj, &icdf_at)?)?),
            );
        }
        if backward {
            weighted_or_scalar_backward(&lp)?;
            let mut grads = Vec::with_capacity(plist.len());
            for (i, p) in plist.iter().enumerate() {
                grads.push(require_grad(p, &format!("param[{i}]"))?);
            }
            res.insert("grad_params".into(), json!(grads));
        }
        return Ok(Value::Object(res));
    }

    Err(FireError::InvalidArgument(format!(
        "Unknown med_distributions_ops fn: {fn_name}"
    )))
}

fn parse_fft_norm(name: &str) -> FireResult<FftNorm> {
    match name {
        "backward" => Ok(FftNorm::Backward),
        "ortho" => Ok(FftNorm::Ortho),
        "forward" => Ok(FftNorm::Forward),
        other => Err(FireError::InvalidArgument(format!(
            "Unknown fft norm: {other}"
        ))),
    }
}

pub(super) fn eval_complex_fft_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;
    let norm = parse_fft_norm(opt_str(payload, "norm", "backward")?)?;

    match fn_name {
        "complex_arith" => {
            let a_re = make_tensor(req_field(payload, "a_re")?, device, false)?
                .with_requires_grad(backward);
            let a_im = make_tensor(req_field(payload, "a_im")?, device, false)?
                .with_requires_grad(backward);
            let a = complex(&a_re, &a_im)?;
            let subop = req_str(payload, "subop")?;
            match subop {
                "add" | "sub" | "mul" | "div" => {
                    let b_re = make_tensor(req_field(payload, "b_re")?, device, false)?;
                    let b_im = make_tensor(req_field(payload, "b_im")?, device, false)?;
                    let b = complex(&b_re, &b_im)?;
                    let out = match subop {
                        "add" => complex_add(&a, &b)?,
                        "sub" => complex_sub(&a, &b)?,
                        "mul" => complex_mul(&a, &b)?,
                        "div" => complex_div(&a, &b)?,
                        _ => unreachable!(),
                    };
                    let mut res = Map::new();
                    res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                    res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                    if backward {
                        weighted_complex_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                "conj" => {
                    let out = a.conj()?;
                    let mut res = Map::new();
                    res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                    res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                    if backward {
                        weighted_complex_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                "abs" | "angle" => {
                    let out = if subop == "abs" {
                        a.complex_abs()?
                    } else {
                        a.angle()?
                    };
                    let mut res = Map::new();
                    res.insert("values".into(), json!(canon_tensor(&out)?));
                    if backward {
                        weighted_backward(&out)?;
                        res.insert("grad_a_re".into(), json!(require_grad(&a_re, "a_re")?));
                        res.insert("grad_a_im".into(), json!(require_grad(&a_im, "a_im")?));
                    }
                    Ok(Value::Object(res))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown complex_arith subop: {other}"
                ))),
            }
        }
        "fft" | "ifft" => {
            let re =
                make_tensor(req_field(payload, "re")?, device, false)?.with_requires_grad(backward);
            let im =
                make_tensor(req_field(payload, "im")?, device, false)?.with_requires_grad(backward);
            let x = complex(&re, &im)?;
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = if fn_name == "fft" {
                fft(&x, n, dim, norm)?
            } else {
                ifft(&x, n, dim, norm)?
            };
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
            res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
            if backward {
                weighted_complex_backward(&out)?;
                res.insert("grad_re".into(), json!(require_grad(&re, "re")?));
                res.insert("grad_im".into(), json!(require_grad(&im, "im")?));
            }
            Ok(Value::Object(res))
        }
        "rfft" => {
            let x =
                make_tensor(req_field(payload, "x")?, device, false)?.with_requires_grad(backward);
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = rfft(&x, n, dim, norm)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
            res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
            if backward {
                weighted_complex_backward(&out)?;
                res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(res))
        }
        "irfft" => {
            let re =
                make_tensor(req_field(payload, "re")?, device, false)?.with_requires_grad(backward);
            let im =
                make_tensor(req_field(payload, "im")?, device, false)?.with_requires_grad(backward);
            let x = complex(&re, &im)?;
            let n = opt_some_usize(payload, "n")?;
            let dim = opt_isize(payload, "dim", -1)?;
            let out = irfft(&x, n, dim, norm)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert("grad_re".into(), json!(require_grad(&re, "re")?));
                res.insert("grad_im".into(), json!(require_grad(&im, "im")?));
            }
            Ok(Value::Object(res))
        }
        "fft2" | "rfft2" | "irfft2" => {
            let s = match payload.get("s") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let vec = parse_usize_vec(v, "s")?;
                    if vec.len() != 2 {
                        return Err(FireError::InvalidArgument(format!(
                            "Field 's' expected 2 elements, got {}",
                            vec.len()
                        )));
                    }
                    Some([vec[0], vec[1]])
                }
            };
            if fn_name == "fft2" {
                let x = complex(
                    &make_tensor(req_field(payload, "re")?, device, false)?,
                    &make_tensor(req_field(payload, "im")?, device, false)?,
                )?;
                let out = fft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "re": canon_tensor(&out.real()?)?,
                    "im": canon_tensor(&out.imag()?)?,
                }))
            } else if fn_name == "rfft2" {
                let x = make_tensor(req_field(payload, "x")?, device, false)?;
                let out = rfft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "re": canon_tensor(&out.real()?)?,
                    "im": canon_tensor(&out.imag()?)?,
                }))
            } else {
                let x = complex(
                    &make_tensor(req_field(payload, "re")?, device, false)?,
                    &make_tensor(req_field(payload, "im")?, device, false)?,
                )?;
                let out = irfft2(&x, s, None, norm)?;
                Ok(json!({
                    "shape": out.dims(),
                    "values": canon_tensor(&out)?,
                }))
            }
        }
        "fftshift" | "ifftshift" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let dims = match payload.get("dims") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_signed_shape(v)?),
            };
            let out = if fn_name == "fftshift" {
                fftshift(&x, dims.as_deref())?
            } else {
                ifftshift(&x, dims.as_deref())?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "fftfreq" | "rfftfreq" => {
            let n_i64 = req_i64(payload, "n")?;
            if n_i64 <= 0 {
                return Err(FireError::InvalidArgument("n must be > 0".into()));
            }
            let d = opt_f64(payload, "d", 1.0)?;
            let out = if fn_name == "fftfreq" {
                fftfreq(n_i64 as usize, d, DType::F32, device)?
            } else {
                rfftfreq(n_i64 as usize, d, DType::F32, device)?
            };
            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
            }))
        }
        "stft" | "istft" => {
            let n_fft = req_usize(payload, "n_fft")?;
            let hop = req_usize(payload, "hop_length")?;
            let win_len = opt_usize(payload, "win_length", n_fft)?;
            let window = match opt_str(payload, "window", "hann")? {
                "hann" => hann_window(win_len, true, DType::F32, device)?,
                "hamming" => hamming_window(win_len, true, 0.54, 0.46, DType::F32, device)?,
                "blackman" => blackman_window(win_len, true, DType::F32, device)?,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown stft window: {other}"
                    )))
                }
            };
            let center = opt_bool(payload, "center", true)?;
            let normalized = opt_bool(payload, "normalized", false)?;
            if fn_name == "stft" {
                let x = make_tensor(req_field(payload, "x")?, device, false)?
                    .with_requires_grad(backward);
                let out = stft(
                    &x,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    StftPadMode::Reflect,
                    normalized,
                    None,
                    true,
                )?;
                let mut res = Map::new();
                res.insert("shape".into(), json!(out.dims()));
                res.insert("re".into(), json!(canon_tensor(&out.real()?)?));
                res.insert("im".into(), json!(canon_tensor(&out.imag()?)?));
                if backward {
                    weighted_complex_backward(&out)?;
                    res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
                }
                Ok(Value::Object(res))
            } else {
                let x_sig = make_tensor(req_field(payload, "x")?, device, false)?;
                let sig_len = x_sig
                    .dims()
                    .last()
                    .copied()
                    .ok_or_else(|| FireError::ShapeMismatch("istft x cannot be 0D".into()))?;
                let spec = stft(
                    &x_sig,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    StftPadMode::Reflect,
                    normalized,
                    None,
                    true,
                )?;
                let rec = istft(
                    &spec,
                    n_fft,
                    Some(hop),
                    Some(win_len),
                    Some(&window),
                    center,
                    normalized,
                    None,
                    Some(sig_len),
                )?;
                Ok(json!({
                    "shape": rec.dims(),
                    "values": canon_tensor(&rec)?,
                }))
            }
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_complex_fft_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_sparse_nested_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    match fn_name {
        "sparse_coo_coalesce_dense" => {
            let rows = parse_i32_vec(req_field(payload, "rows")?, "rows")?;
            let cols = parse_i32_vec(req_field(payload, "cols")?, "cols")?;
            let vals = parse_f32_vec(req_field(payload, "values")?, "values")?;
            let shape_dims = parse_shape(req_field(payload, "shape")?)?;
            if rows.len() != cols.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "rows len ({}) != cols len ({})",
                    rows.len(),
                    cols.len()
                )));
            }
            let nnz = rows.len();
            let mut idx_flat = Vec::with_capacity(nnz * 2);
            idx_flat.extend_from_slice(&rows);
            idx_flat.extend_from_slice(&cols);
            let indices = Tensor::from_i32(&idx_flat, &[2, nnz], device)?;
            let values = Tensor::from_f32(&vals, &[vals.len()], device)?;
            let sp =
                SparseCooTensor::new(indices, values, Shape::try_new(&shape_dims)?)?.coalesce()?;
            let out_rows = sp.indices().select(0, 0)?.to_i32_vec()?;
            let out_cols = sp.indices().select(0, 1)?.to_i32_vec()?;
            let dense = sp.to_dense()?;
            Ok(json!({
                "nnz": sp.nnz(),
                "rows": out_rows,
                "cols": out_cols,
                "values": canon_tensor(sp.values())?,
                "dense": canon_tensor(&dense)?,
            }))
        }
        "sparse_csr_spmm" => {
            let crow = parse_i32_vec(req_field(payload, "crow")?, "crow")?;
            let col = parse_i32_vec(req_field(payload, "col")?, "col")?;
            let vals = parse_f32_vec(req_field(payload, "values")?, "values")?;
            let shape_dims = parse_shape(req_field(payload, "shape")?)?;
            let crow_t = Tensor::from_i32(&crow, &[crow.len()], device)?;
            let col_t = Tensor::from_i32(&col, &[col.len()], device)?;
            let vals_t =
                Tensor::from_f32(&vals, &[vals.len()], device)?.with_requires_grad(backward);
            let dense_b = make_tensor(req_field(payload, "dense_b")?, device, false)?
                .with_requires_grad(backward);
            let sp =
                SparseCsrTensor::new(crow_t, col_t, vals_t.clone(), Shape::try_new(&shape_dims)?)?;
            let out = sparse_mm_csr(&sp, &dense_b)?;
            let mut res = Map::new();
            res.insert("shape".into(), json!(out.dims()));
            res.insert("values".into(), json!(canon_tensor(&out)?));
            if backward {
                weighted_backward(&out)?;
                res.insert(
                    "grad_values".into(),
                    json!(require_grad(&vals_t, "values")?),
                );
                res.insert("grad_b".into(), json!(require_grad(&dense_b, "dense_b")?));
            }
            Ok(Value::Object(res))
        }
        "nested_to_padded" => {
            let seqs = parse_tensor_list(payload, "seqs", device, false)?;
            let pad_val = opt_f64(payload, "padding_value", 0.0)?;
            let nt = NestedTensor::from_tensors(&seqs)?;
            let padded = nt.to_padded_tensor(pad_val, None)?;
            Ok(json!({
                "lengths": nt.lengths(),
                "padded_shape": padded.dims(),
                "padded_values": canon_tensor(&padded)?,
            }))
        }
        "nested_varlen_sdpa" => {
            let q_seqs: Vec<Tensor> = parse_tensor_list(payload, "q_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let k_seqs: Vec<Tensor> = parse_tensor_list(payload, "k_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let v_seqs: Vec<Tensor> = parse_tensor_list(payload, "v_seqs", device, false)?
                .into_iter()
                .map(|t| t.with_requires_grad(backward))
                .collect();
            let is_causal = opt_bool(payload, "is_causal", false)?;
            let outs = varlen_sdpa_seqs_with_layout(
                &q_seqs,
                &k_seqs,
                &v_seqs,
                is_causal,
                None,
                false,
                VarlenAttentionLayout::HeadSeqDim,
            )?;
            let mut out_vals = Vec::with_capacity(outs.len());
            for o in &outs {
                out_vals.push(canon_tensor(o)?);
            }
            let mut res = Map::new();
            res.insert("outputs".into(), json!(out_vals));
            if backward {
                let mut total: Option<Tensor> = None;
                for o in &outs {
                    let wl = weighted_loss(o)?;
                    total = Some(match total {
                        None => wl,
                        Some(acc) => acc.add(&wl)?,
                    });
                }
                if let Some(loss) = total {
                    loss.backward()?;
                }
                let mut grad_q = Vec::with_capacity(q_seqs.len());
                for (i, q) in q_seqs.iter().enumerate() {
                    grad_q.push(require_grad(q, &format!("q_seqs[{i}]"))?);
                }
                res.insert("grad_q".into(), json!(grad_q));
            }
            Ok(Value::Object(res))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_sparse_nested_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_profiler_export_onnx_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    if fn_name != "export_and_onnx_mlp" {
        return Err(FireError::InvalidArgument(format!(
            "Unknown med_profiler_export_onnx_ops fn: {fn_name}"
        )));
    }

    let x_ex = make_tensor(req_field(payload, "x_example")?, device, false)?;
    let x_dyn = make_tensor(req_field(payload, "x_dynamic")?, device, false)?;
    let w1 = make_tensor(req_field(payload, "w1")?, device, false)?;
    let b1 = make_tensor(req_field(payload, "b1")?, device, false)?;
    let w2 = make_tensor(req_field(payload, "w2")?, device, false)?;
    let b2 = make_tensor(req_field(payload, "b2")?, device, false)?;
    let min_batch = opt_usize(payload, "min_batch", 1)?;
    let max_batch = opt_usize(payload, "max_batch", 8)?;

    if x_ex.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "x_example must be 2D, got {}",
            x_ex.shape()
        )));
    }
    let in_features = x_ex.dims()[1];

    let mut gb = GraphBuilder::new();
    let vx = gb.input(x_ex.shape().clone(), x_ex.dtype());
    let vw1 = gb.input(w1.shape().clone(), w1.dtype());
    let vb1 = gb.input(b1.shape().clone(), b1.dtype());
    let vw2 = gb.input(w2.shape().clone(), w2.dtype());
    let vb2 = gb.input(b2.shape().clone(), b2.dtype());
    let vw1_t = gb.transpose(vw1, 0, 1)?;
    let h1 = gb.matmul(vx, vw1_t)?;
    let h1_b = gb.binary(BinaryOp::Add, h1, vb1)?;
    let h = gb.unary(UnaryOp::Relu, h1_b);
    let vw2_t = gb.transpose(vw2, 0, 1)?;
    let h2 = gb.matmul(h, vw2_t)?;
    let out_id = gb.binary(BinaryOp::Add, h2, vb2)?;
    let ir = gb.finish(out_id)?;

    let prog = ExportedProgram::export_program(
        ir,
        vec![
            ("w1".to_string(), w1),
            ("b1".to_string(), b1),
            ("w2".to_string(), w2),
            ("b2".to_string(), b2),
        ],
        vec![TensorSpec {
            name: "x".to_string(),
            shape: vec![
                SymDim::Symbolic("B".to_string()),
                SymDim::Static(in_features),
            ],
            dtype: x_ex.dtype(),
        }],
        vec![DimConstraint {
            input_index: 0,
            dim: 0,
            name: "B".to_string(),
            min: min_batch,
            max: max_batch,
        }],
    )?;

    let mut prof = ProfileSession::start(ProfilerConfig::new())?;
    let outs = {
        let _scope = record_function("mlp_forward");
        prog.run(&[x_dyn])?
    };
    prof.stop();
    let has_events = !prof.events().is_empty();

    let out = outs
        .into_iter()
        .next()
        .ok_or_else(|| FireError::BackendError("ExportedProgram returned no outputs".into()))?;

    let onnx_bytes = export_onnx_bytes(&prog, DEFAULT_ONNX_OPSET)?;
    let summary = inspect_onnx_bytes(&onnx_bytes)?;

    let has_matmul_or_gemm = summary
        .op_types
        .iter()
        .any(|op| op == "MatMul" || op == "Gemm");
    let has_relu = summary.op_types.iter().any(|op| op == "Relu");

    Ok(json!({
        "dynamic_shape": out.dims(),
        "dynamic_values": canon_tensor(&out)?,
        "ir_version": summary.ir_version,
        "opset": summary.opset_version,
        "num_initializers": summary.num_initializers,
        "has_matmul_or_gemm": has_matmul_or_gemm,
        "has_relu": has_relu,
        "profile_has_events": has_events,
    }))
}
