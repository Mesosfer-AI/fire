//! Wave 10 complex linear algebra and masked tensor handlers.

use fire_tensor::masked::{
    masked_amax, masked_amin, masked_cumprod, masked_cumsum, masked_log_softmax, masked_logsumexp,
    masked_mean, masked_norm, masked_normalize, masked_prod, masked_softmax, masked_softmin,
    masked_std, masked_sum, masked_tensor, masked_var,
};
use fire_tensor::ops::complex_fft::{complex, imag, real};
use fire_tensor::ops::linalg_complex::{eig, eigvals};
use fire_tensor::ops::linalg_full::{MatrixNormOrd, QrMode};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};
use serde_json::{json, Map, Value};

use super::super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, req_field, req_str,
};
use super::{
    make_complex_tensor, make_typed_tensor, parse_nonneg_usize, require_grad, validate_dim,
    weighted_backward,
};

fn canon_f64(v: f64) -> FireResult<f64> {
    if !v.is_finite() {
        return Err(FireError::BackendError(format!(
            "Non-finite output float encountered: {v}"
        )));
    }
    let r = (v * 1000.0).round_ties_even() / 1000.0;
    Ok(if r.abs() < 1e-6 { 0.0 } else { r })
}

fn canon_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re_raw = real(t)?.to_f64_vec()?;
    let im_raw = imag(t)?.to_f64_vec()?;
    let mut re = Vec::with_capacity(re_raw.len());
    let mut im = Vec::with_capacity(im_raw.len());
    for v in re_raw {
        re.push(canon_f64(v)?);
    }
    for v in im_raw {
        im.push(canon_f64(v)?);
    }
    Ok((re, im))
}

fn canon_complex_json(t: &Tensor) -> FireResult<Value> {
    let (re, im) = canon_complex_parts(t)?;
    Ok(json!({ "real": re, "imag": im }))
}

fn round4_key(v: f64) -> f64 {
    let r = (v * 10_000.0).round_ties_even() / 10_000.0;
    if r.abs() < 1e-9 {
        0.0
    } else {
        r
    }
}

fn sorted_complex_parts(t: &Tensor) -> FireResult<(Vec<f64>, Vec<f64>)> {
    let re_raw = real(t)?.to_f64_vec()?;
    let im_raw = imag(t)?.to_f64_vec()?;
    let mut pairs: Vec<(f64, f64)> = re_raw.into_iter().zip(im_raw).collect();
    pairs.sort_by(|a, b| {
        round4_key(a.0)
            .total_cmp(&round4_key(b.0))
            .then_with(|| round4_key(a.1).total_cmp(&round4_key(b.1)))
    });
    let mut re = Vec::with_capacity(pairs.len());
    let mut im = Vec::with_capacity(pairs.len());
    for (r, i) in pairs {
        re.push(canon_f64(r)?);
        im.push(canon_f64(i)?);
    }
    Ok((re, im))
}

fn real_to_complex(t: &Tensor) -> FireResult<Tensor> {
    if t.dtype().is_complex() {
        return Ok(t.clone());
    }
    let zeros = Tensor::zeros(t.dims(), t.dtype(), t.device())?;
    complex(t, &zeros)
}

fn complex_eye(n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
    let real_dt = dtype.real_dtype();
    let re = Tensor::ones(&[n], real_dt, device)?.diag(0)?;
    let im = Tensor::zeros(&[n, n], real_dt, device)?;
    complex(&re, &im)
}

fn complex_max_abs(t: &Tensor) -> FireResult<f64> {
    if t.numel() == 0 {
        return Ok(0.0);
    }
    let vals = t.abs()?.to_f64_vec()?;
    let mut max_v = 0.0_f64;
    for v in vals {
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        if v > max_v {
            max_v = v;
        }
    }
    Ok(max_v)
}

pub(super) fn eval_comp_complex_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "eig" | "eigvals" => {
            let a = make_typed_tensor(req_field(payload, "a")?, device)?;
            if a.rank() < 2 || a.dims()[a.rank() - 1] != a.dims()[a.rank() - 2] {
                return Err(FireError::ShapeMismatch(
                    "eig requires square matrix with rank >= 2".into(),
                ));
            }
            if fn_name == "eigvals" {
                let w = eigvals(&a)?;
                let (re, im) = sorted_complex_parts(&w)?;
                return Ok(json!({
                    "shape": w.dims(),
                    "real": re,
                    "imag": im,
                }));
            }
            let (w, v) = eig(&a)?;
            let a_c = real_to_complex(&a)?;
            let lhs = a_c.matmul(&v)?;
            let rhs = v.mul(&w.unsqueeze(-2)?)?;
            let residual = if a.numel() > 0 {
                complex_max_abs(&lhs.sub(&rhs)?)?
            } else {
                0.0
            };
            let (re, im) = sorted_complex_parts(&w)?;
            Ok(json!({
                "w_shape": w.dims(),
                "v_shape": v.dims(),
                "eigvals": {
                    "real": re,
                    "imag": im,
                },
                "residual_ok": residual < 1e-3,
            }))
        }
        "complex_matmul" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let b = make_complex_tensor(req_field(payload, "b")?, device)?;
            let out = a.matmul(&b)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_cholesky" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let upper = opt_bool(payload, "upper", false)?;
            let out = a.cholesky(upper)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_solve" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let b = make_complex_tensor(req_field(payload, "b")?, device)?;
            let out = a.solve(&b)?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_inv" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let out = a.inv()?;
            let (re, im) = canon_complex_parts(&out)?;
            Ok(json!({
                "shape": out.dims(),
                "real": re,
                "imag": im,
            }))
        }
        "complex_det_slogdet" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let d = a.det()?;
            let (sign, logabs) = a.slogdet()?;
            Ok(json!({
                "det": canon_complex_json(&d)?,
                "sign": canon_complex_json(&sign)?,
                "logabsdet": canon_tensor(&logabs)?,
            }))
        }
        "complex_qr" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (q, r) = a.qr(QrMode::Reduced)?;
            let rec_err = complex_max_abs(&q.matmul(&r)?.sub(&a)?)?;
            let qh_q = q.conj()?.transpose(-2, -1)?.matmul(&q)?;
            let k = q.dims()[q.rank() - 1];
            let eye = complex_eye(k, q.dtype(), device)?.expand(qh_q.dims())?;
            let ortho_err = complex_max_abs(&qh_q.sub(&eye)?)?;
            Ok(json!({
                "q_shape": q.dims(),
                "r_shape": r.dims(),
                "recon_ok": rec_err < 1e-3,
                "unitary_ok": ortho_err < 1e-3,
            }))
        }
        "complex_svd" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (u, s, vh) = a.svd(false)?;
            let s_c = real_to_complex(&s)?;
            let rec = u.mul(&s_c.unsqueeze(-2)?)?.matmul(&vh)?;
            let rec_err = complex_max_abs(&rec.sub(&a)?)?;
            Ok(json!({
                "u_shape": u.dims(),
                "s_shape": s.dims(),
                "vh_shape": vh.dims(),
                "singular_values": canon_tensor(&s)?,
                "recon_ok": rec_err < 1e-3,
            }))
        }
        "complex_eigh" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let (w, v) = a.eigh('L')?;
            let w_c = real_to_complex(&w)?;
            let lhs = a.matmul(&v)?;
            let rhs = v.mul(&w_c.unsqueeze(-2)?)?;
            let rec_err = complex_max_abs(&lhs.sub(&rhs)?)?;
            Ok(json!({
                "w_shape": w.dims(),
                "v_shape": v.dims(),
                "eigenvalues": canon_tensor(&w)?,
                "recon_ok": rec_err < 1e-3,
            }))
        }
        "complex_pinv_norm" => {
            let a = make_complex_tensor(req_field(payload, "a")?, device)?;
            let pinv = a.pinv(None, None, None)?;
            let fnorm = a.matrix_norm(MatrixNormOrd::Fro, (-2, -1), false)?;
            let cond_val = a.cond(None)?;
            Ok(json!({
                "pinv": canon_complex_json(&pinv)?,
                "fro_norm": canon_tensor(&fnorm)?,
                "cond": canon_tensor(&cond_val)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown comp_complex_linalg_ops fn: {other}"
        ))),
    }
}

pub(super) fn eval_comp_masked_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let mut x = make_tensor(req_field(payload, "x")?, device, false)?.to_dtype(DType::F32)?;
    let mask = make_tensor(req_field(payload, "mask")?, device, false)?.to_dtype(DType::Bool)?;
    if x.shape() != mask.shape() {
        let _ = Shape::broadcast(x.shape(), mask.shape())?;
    }
    let dim = validate_dim(opt_isize(payload, "dim", -1)?, x.rank())? as isize;
    let keepdim = opt_bool(payload, "keepdim", false)?;
    let need_grad = opt_bool(payload, "grad", false)?;
    if need_grad {
        x = x.detach().with_requires_grad(true);
    }

    if fn_name == "masked_tensor_add_sum" {
        let y = make_tensor(req_field(payload, "y")?, device, false)?.to_dtype(DType::F32)?;
        let mask2 =
            make_tensor(req_field(payload, "mask2")?, device, false)?.to_dtype(DType::Bool)?;
        let mt1 = masked_tensor(x, mask)?;
        let mt2 = masked_tensor(y, mask2)?;
        let out_mt = mt1.add(&mt2)?.sum(&[dim], false)?;
        return Ok(json!({
            "shape": out_mt.data().dims(),
            "data": canon_tensor(out_mt.data())?,
            "mask": out_mt.mask().to_bool_vec()?,
        }));
    }

    let out = match fn_name {
        "sum" => masked_sum(&x, &[dim], keepdim, Some(&mask))?,
        "prod" => masked_prod(&x, &[dim], keepdim, Some(&mask))?,
        "mean" => masked_mean(&x, &[dim], keepdim, Some(&mask))?,
        "amax" => masked_amax(&x, &[dim], keepdim, Some(&mask))?,
        "amin" => masked_amin(&x, &[dim], keepdim, Some(&mask))?,
        "logsumexp" => masked_logsumexp(&x, &[dim], keepdim, Some(&mask))?,
        "var" => {
            let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
            masked_var(&x, &[dim], corr, keepdim, Some(&mask))?
        }
        "std" => {
            let corr = parse_nonneg_usize(opt_isize(payload, "correction", 1)?, "correction")?;
            masked_std(&x, &[dim], corr, keepdim, Some(&mask))?
        }
        "norm" => {
            let ord_v = opt_f64(payload, "ord", 2.0)?;
            masked_norm(&x, ord_v, &[dim], keepdim, Some(&mask))?
        }
        "softmax" => masked_softmax(&x, dim, Some(&mask))?,
        "log_softmax" => masked_log_softmax(&x, dim, Some(&mask))?,
        "softmin" => masked_softmin(&x, dim, Some(&mask))?,
        "normalize" => {
            let ord_v = opt_f64(payload, "ord", 2.0)?;
            masked_normalize(&x, ord_v, dim, 1e-12, Some(&mask))?
        }
        "cumsum" => masked_cumsum(&x, dim, Some(&mask))?,
        "cumprod" => masked_cumprod(&x, dim, Some(&mask))?,
        other => {
            return Err(FireError::InvalidArgument(format!(
                "Unknown comp_masked_ops fn: {other}"
            )));
        }
    };

    if opt_bool(payload, "check_nonfinite", false)? {
        let flat = out.to_f32_vec()?;
        let is_nan: Vec<bool> = flat.iter().map(|v| v.is_nan()).collect();
        let is_neg_inf: Vec<bool> = flat.iter().map(|v| v.is_infinite() && *v < 0.0).collect();
        let is_pos_inf: Vec<bool> = flat.iter().map(|v| v.is_infinite() && *v > 0.0).collect();
        let finite_values: Vec<f64> = flat
            .iter()
            .map(|&v| if v.is_finite() { canon_f32(v) } else { 0.0 })
            .collect();
        return Ok(json!({
            "shape": out.dims(),
            "is_nan": is_nan,
            "is_neg_inf": is_neg_inf,
            "is_pos_inf": is_pos_inf,
            "finite_values": finite_values,
        }));
    }

    let mut res = Map::new();
    res.insert("shape".into(), json!(out.dims()));
    res.insert("values".into(), json!(canon_tensor(&out)?));
    if need_grad {
        weighted_backward(&out)?;
        res.insert("grad_x".into(), json!(require_grad(&x, "x")?));
    }
    Ok(Value::Object(res))
}
